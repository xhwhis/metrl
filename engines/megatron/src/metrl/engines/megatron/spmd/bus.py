"""Persistent authenticated TCP control bus for SPMD Megatron workers.

Rank 0 serves gRPC and broadcasts or scatters typed, sequence-numbered commands
to follower ranks (`1..world_size - 1`). Sockets remain blocking after the
authenticated handshake (so large reply frames never hit poll timeouts) while
followers poll `stop_event` via `selectors.DefaultSelector` (no 1024-FD limit)
before the first byte of each command arrives.
"""

import contextlib
import logging
import os
import pickle
import secrets
import selectors
import socket
import struct
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import torch
from metrl.engines.megatron import loss
from metrl.engines.megatron.dist import DistContext
from metrl.worker import LoraLayers

_LOG = logging.getLogger(__name__)

_HEADER_STRUCT = struct.Struct("!Q")
_RANK_STRUCT = struct.Struct("!I")
_TOKEN_BYTES = 32
_HANDSHAKE_TIMEOUT_S = 60.0
_HELLO_TIMEOUT_S = 5.0
_FOLLOWER_POLL_S = 0.5
_WILDCARD_HOSTS = frozenset({"", "0.0.0.0", "::", "[::]"})


@dataclass(frozen=True, slots=True)
class LoraLayersSpec:
    """Picklable mirror of PyO3 `LoraLayers` with explicit named fields."""

    mlp: bool
    attn: bool
    unembed: bool

    @classmethod
    def from_lora_layers(cls, layers: LoraLayers) -> "LoraLayersSpec":
        return cls(mlp=layers.mlp, attn=layers.attn, unembed=layers.unembed)

    def to_lora_layers(self) -> LoraLayers:
        return LoraLayers(mlp=self.mlp, attn=self.attn, unembed=self.unembed)


@dataclass(frozen=True, slots=True)
class AdamConfig:
    """Picklable copy of PyO3 `AdamParams` for SPMD broadcast."""

    learning_rate: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    grad_clip_norm: float


@dataclass(frozen=True, slots=True)
class CreateModelCmd:
    model_id: str
    base_model: str
    rank: int
    seed: int
    lora_layers: LoraLayersSpec


@dataclass(frozen=True, slots=True)
class CpShardTask:
    """One rank's contiguous slice of a single CP-sharded long example."""

    orig_idx: int
    global_len: int
    valid_local_len: int
    ple_lead: int
    ple_window_cpu: np.ndarray
    shard: loss.CpuExample


@dataclass(frozen=True, slots=True)
class RunWavesCmd:
    model_id: str
    loss_fn: str
    loss_fn_config: dict[str, float | str]
    local_examples: dict[int, loss.CpuExample]
    waves: list[list[int]]
    backward: bool
    cp_waves: list[CpShardTask] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class OptimStepCmd:
    model_id: str
    params: AdamConfig


@dataclass(frozen=True, slots=True)
class GatherWeightsCmd:
    model_id: str


@dataclass(frozen=True, slots=True)
class GatherStateCmd:
    model_id: str


@dataclass(frozen=True, slots=True)
class LoadStateCmd:
    model_id: str
    step: int
    has_moments: bool


@dataclass(frozen=True, slots=True)
class DeleteModelCmd:
    model_id: str


@dataclass(frozen=True, slots=True)
class ShutdownCmd:
    pass


type SpmdCommand = (
    CreateModelCmd
    | RunWavesCmd
    | OptimStepCmd
    | GatherWeightsCmd
    | GatherStateCmd
    | LoadStateCmd
    | DeleteModelCmd
    | ShutdownCmd
)


@dataclass(frozen=True, slots=True)
class CommandFrame:
    seq: int
    cmd: SpmdCommand


@dataclass(frozen=True, slots=True)
class ReplyOk:
    seq: int
    payload: object


@dataclass(frozen=True, slots=True)
class ReplyErr:
    seq: int
    exc_type: str
    message: str


type SpmdReply = ReplyOk | ReplyErr


def _send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(_HEADER_STRUCT.pack(len(payload)))
    if payload:
        sock.sendall(payload)


def _recv_exact(sock: socket.socket, size: int) -> bytes | None:
    """Reads exactly `size` bytes from `sock`, returning `None` on clean EOF
    before the first byte and propagating `TimeoutError` immediately."""
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            if not buf:
                return None
            raise EOFError("SPMD control socket closed mid-frame")
        buf.extend(chunk)
    return bytes(buf)


def _recv_object(sock: socket.socket) -> object | None:
    header = _recv_exact(sock, _HEADER_STRUCT.size)
    if header is None:
        return None
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0:
        raise EOFError("SPMD control frame has zero length")
    data = _recv_exact(sock, length)
    if data is None:
        raise EOFError("SPMD control socket closed before payload")
    return pickle.loads(data)


def _bind_listener(host: str, backlog: int) -> tuple[socket.socket, str, int]:
    """Binds a listening TCP socket for `host` (IPv4 or IPv6), falling back to
    wildcard bind while preserving a resolvable non-wildcard `host` (e.g.
    multi-node `MASTER_ADDR` VIP/NAT) as the advertised peer address."""
    is_wildcard = host in _WILDCARD_HOSTS
    infos: list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[object, ...]]] = []
    if not is_wildcard:
        try:
            infos = list(socket.getaddrinfo(host, 0, type=socket.SOCK_STREAM))
        except OSError as exc:
            _LOG.warning(
                "failed to resolve MASTER_ADDR %r (%s); falling back to loopback", host, exc
            )

    last_err: OSError | None = None
    for family, socktype, proto, _, sockaddr in infos:
        listener = socket.socket(family, socktype, proto)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(sockaddr)
            listener.listen(backlog)
            port = int(listener.getsockname()[1])
            return listener, host, port
        except OSError as exc:
            last_err = exc
            with contextlib.suppress(OSError):
                listener.close()

    # Wildcard fallback: try each resolved family first (or AF_INET6 for "::"),
    # always ending with AF_INET so IPv6-disabled dual-stack hosts still bind.
    families: list[socket.AddressFamily] = []
    if host in ("::", "[::]"):
        families.append(socket.AF_INET6)
    for family, _, _, _, _ in infos:
        if family not in families:
            families.append(family)
    if socket.AF_INET not in families:
        families.append(socket.AF_INET)

    for family in families:
        wildcard = "::" if family == socket.AF_INET6 else "0.0.0.0"
        loopback = "::1" if family == socket.AF_INET6 else "127.0.0.1"
        connect_host = host if (not is_wildcard and infos) else loopback
        try:
            listener = socket.socket(family, socket.SOCK_STREAM)
        except OSError as exc:
            last_err = exc
            continue
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((wildcard, 0))
            listener.listen(backlog)
            port = int(listener.getsockname()[1])
            if not is_wildcard:
                _LOG.warning(
                    "failed to bind SPMD control bus on %s (%s); bound wildcard %s and "
                    "advertising %s",
                    host,
                    last_err,
                    wildcard,
                    connect_host,
                )
            return listener, connect_host, port
        except OSError as exc:
            last_err = exc
            with contextlib.suppress(OSError):
                listener.close()
    assert last_err is not None, "at least one wildcard family was tried"
    raise last_err


class SpmdBus:
    """Persistent authenticated TCP star bus connecting rank 0 to followers."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        peers: dict[int, socket.socket],
        leader: socket.socket | None,
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self._peers = peers
        self._leader = leader
        self._seq = 0
        self._closed = False
        self._poisoned: str | None = None

    @property
    def poisoned(self) -> str | None:
        return self._poisoned

    def check_healthy(self) -> None:
        if self._poisoned is not None:
            raise RuntimeError(f"SPMD control bus is poisoned: {self._poisoned}")
        if self._closed:
            raise RuntimeError("SPMD control bus is closed")

    def poison(self, reason: str) -> None:
        """Marks the bus unusable and closes all sockets immediately so no
        caller can ever read a misaligned reply frame."""
        if self._poisoned is None:
            self._poisoned = reason
        self._closed = True
        for conn in list(self._peers.values()):
            with contextlib.suppress(OSError):
                conn.close()
        self._peers.clear()
        leader = self._leader
        self._leader = None
        if leader is not None:
            with contextlib.suppress(OSError):
                leader.close()

    @classmethod
    def connect(cls, dist_ctx: DistContext) -> "SpmdBus":
        assert dist_ctx.world_size > 1 and dist_ctx.dp_group is not None, (
            "SpmdBus requires world_size > 1 with an initialized dp_group"
        )
        rank = dist_ctx.rank
        world_size = dist_ctx.world_size
        listener: socket.socket | None = None
        if rank == 0:
            host = os.environ.get("MASTER_ADDR") or "127.0.0.1"
            listener, connect_host_r0, port = _bind_listener(host, world_size)
            token = secrets.token_bytes(_TOKEN_BYTES)
            meta: list[object] = [connect_host_r0, port, token]
        else:
            meta = ["", 0, b""]

        torch.distributed.broadcast_object_list(meta, src=0, group=dist_ctx.dp_group)
        connect_host = cast(str, meta[0])
        connect_port = cast(int, meta[1])
        token = cast(bytes, meta[2])

        if rank == 0:
            assert listener is not None, "rank 0 created the listener socket"
            peers: dict[int, socket.socket] = {}
            deadline = time.monotonic() + _HANDSHAKE_TIMEOUT_S
            try:
                while len(peers) < world_size - 1:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(
                            f"timed out waiting for SPMD followers ({len(peers)}/{world_size - 1})"
                        )
                    listener.settimeout(remaining)
                    conn, addr = listener.accept()
                    conn_remaining = deadline - time.monotonic()
                    if conn_remaining <= 0.0:
                        with contextlib.suppress(OSError):
                            conn.close()
                        raise TimeoutError(
                            f"timed out during SPMD handshake ({len(peers)}/{world_size - 1})"
                        )
                    try:
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        conn.settimeout(min(conn_remaining, _HELLO_TIMEOUT_S))
                        hello = _recv_exact(conn, _TOKEN_BYTES + _RANK_STRUCT.size)
                    except (TimeoutError, EOFError, OSError) as exc:
                        _LOG.warning("ignoring stalled SPMD handshake from %s: %s", addr, exc)
                        with contextlib.suppress(OSError):
                            conn.close()
                        continue
                    if hello is None or not secrets.compare_digest(hello[:_TOKEN_BYTES], token):
                        _LOG.warning("rejecting unauthenticated connection from %s", addr)
                        with contextlib.suppress(OSError):
                            conn.close()
                        continue
                    (peer_rank,) = _RANK_STRUCT.unpack(hello[_TOKEN_BYTES:])
                    if peer_rank <= 0 or peer_rank >= world_size or peer_rank in peers:
                        _LOG.warning(
                            "rejecting unexpected SPMD peer rank %d from %s", peer_rank, addr
                        )
                        with contextlib.suppress(OSError):
                            conn.close()
                        continue
                    conn.settimeout(None)
                    peers[peer_rank] = conn
            except BaseException:
                for conn in peers.values():
                    with contextlib.suppress(OSError):
                        conn.close()
                raise
            finally:
                with contextlib.suppress(OSError):
                    listener.close()
            return cls(rank=0, world_size=world_size, peers=peers, leader=None)

        sock = socket.create_connection((connect_host, connect_port), timeout=_HANDSHAKE_TIMEOUT_S)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(token + _RANK_STRUCT.pack(rank))
        # Keep the follower socket blocking for sends and multi-MiB reads;
        # `recv_command` polls `stop_event` via `selectors` before byte 0.
        sock.settimeout(None)
        return cls(rank=rank, world_size=world_size, peers={}, leader=sock)

    def broadcast(self, cmd: SpmdCommand) -> int:
        self.check_healthy()
        next_seq = self._seq + 1
        payload = pickle.dumps(
            CommandFrame(seq=next_seq, cmd=cmd), protocol=pickle.HIGHEST_PROTOCOL
        )
        self._seq = next_seq
        try:
            for peer_rank in range(1, self.world_size):
                _send_frame(self._peers[peer_rank], payload)
        except BaseException as exc:
            self.poison(f"broadcast send failed: {exc}")
            raise
        return next_seq

    def scatter(self, per_rank: Mapping[int, SpmdCommand]) -> int:
        self.check_healthy()
        next_seq = self._seq + 1
        # Serialize every peer's payload before writing any byte so a bad input
        # or pickle error on rank `k` never leaves ranks `1..k-1` mid-flight.
        frames = [
            (
                peer_rank,
                pickle.dumps(
                    CommandFrame(seq=next_seq, cmd=per_rank[peer_rank]),
                    protocol=pickle.HIGHEST_PROTOCOL,
                ),
            )
            for peer_rank in range(1, self.world_size)
        ]
        self._seq = next_seq
        try:
            for peer_rank, payload in frames:
                _send_frame(self._peers[peer_rank], payload)
        except BaseException as exc:
            self.poison(f"scatter send failed: {exc}")
            raise
        return next_seq

    def collect_replies(self, expected_seq: int) -> list[tuple[int, object]]:
        replies: list[tuple[int, object]] = []
        errors: list[str] = []
        framing_error: str | None = None
        for peer_rank in range(1, self.world_size):
            try:
                msg = _recv_object(self._peers[peer_rank])
            except (EOFError, OSError, pickle.UnpicklingError, ValueError, AttributeError) as exc:
                framing_error = f"rank {peer_rank}: {exc}"
                errors.append(framing_error)
                continue
            if isinstance(msg, ReplyOk):
                if msg.seq != expected_seq:
                    framing_error = (
                        f"rank {peer_rank}: reply seq {msg.seq} != expected {expected_seq}"
                    )
                    errors.append(framing_error)
                else:
                    replies.append((peer_rank, msg.payload))
            elif isinstance(msg, ReplyErr):
                if msg.seq != expected_seq:
                    framing_error = (
                        f"rank {peer_rank}: error seq {msg.seq} != expected {expected_seq}"
                    )
                errors.append(f"rank {peer_rank} ({msg.exc_type}): {msg.message}")
            else:
                framing_error = f"rank {peer_rank}: control socket closed unexpectedly"
                errors.append(framing_error)
        if framing_error is not None:
            self.poison(framing_error)
        if errors:
            raise RuntimeError("SPMD follower failure: " + "; ".join(errors))
        return replies

    def recv_command(self, stop_event: threading.Event) -> CommandFrame | None:
        sock = self._leader
        assert sock is not None, "follower rank owns a leader socket"
        with selectors.DefaultSelector() as selector:
            selector.register(sock, selectors.EVENT_READ)
            while not stop_event.is_set():
                if not selector.select(timeout=_FOLLOWER_POLL_S):
                    continue
                raw = _recv_object(sock)
                if raw is None:
                    return None
                if not isinstance(raw, CommandFrame):
                    raise RuntimeError(f"malformed SPMD command frame: {raw!r}")
                return raw
        return None

    def send_reply(self, seq: int, payload: object) -> None:
        assert self._leader is not None, "follower rank owns a leader socket"
        _send_frame(
            self._leader,
            pickle.dumps(ReplyOk(seq=seq, payload=payload), protocol=pickle.HIGHEST_PROTOCOL),
        )

    def send_error(self, seq: int, exc: BaseException) -> None:
        assert self._leader is not None, "follower rank owns a leader socket"
        _send_frame(
            self._leader,
            pickle.dumps(
                ReplyErr(seq=seq, exc_type=type(exc).__name__, message=str(exc)),
                protocol=pickle.HIGHEST_PROTOCOL,
            ),
        )

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.rank == 0:
            self._seq += 1
            payload = pickle.dumps(
                CommandFrame(seq=self._seq, cmd=ShutdownCmd()),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            for conn in list(self._peers.values()):
                with contextlib.suppress(OSError):
                    _send_frame(conn, payload)
                with contextlib.suppress(OSError):
                    conn.close()
            self._peers.clear()
        else:
            leader = self._leader
            self._leader = None
            if leader is not None:
                with contextlib.suppress(OSError):
                    leader.close()
