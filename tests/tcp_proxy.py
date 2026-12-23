"""A freezeable TCP proxy for testing blackholed links to Postgres.

While frozen, open sockets stop forwarding bytes without closing (no FIN or
RST), and newly accepted sockets stall before dialing upstream. Unfreezing
drops every socket held during the freeze so clients recover through fresh
connections.
"""

import asyncio
import threading
from types import TracebackType
from typing import Self


class TcpProxy:
    """Forwards TCP connections on a local ephemeral port to `(host, port)`
    from a background thread running its own asyncio event loop."""

    def __init__(self, host: str, port: int) -> None:
        self._target = (host, port)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._unfrozen: asyncio.Event | None = None
        self._frozen = False
        self._port = 0
        self._error: BaseException | None = None
        self._writers: set[asyncio.StreamWriter] = set()
        self._held: set[asyncio.StreamWriter] = set()

    @property
    def port(self) -> int:
        assert self._port != 0, "TcpProxy must be entered before reading port"
        return self._port

    def __enter__(self) -> Self:
        self._thread = threading.Thread(target=self._run, name="tcp-proxy", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._error is not None:
            raise self._error
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            done = threading.Event()

            def shutdown() -> None:
                self._close_all(self._writers)
                self._held.clear()
                if self._unfrozen is not None:
                    self._unfrozen.set()
                if self._stop_event is not None:
                    self._stop_event.set()
                done.set()

            loop.call_soon_threadsafe(shutdown)
            done.wait(timeout=5)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def freeze(self) -> None:
        """Stops forwarding on every open and new socket without closing them."""
        loop = self._loop
        assert loop is not None, "TcpProxy is not running"
        done = threading.Event()

        def apply() -> None:
            self._frozen = True
            self._held.update(self._writers)
            if self._unfrozen is not None:
                self._unfrozen.clear()
            done.set()

        loop.call_soon_threadsafe(apply)
        done.wait(timeout=5)

    def unfreeze(self) -> None:
        """Drops sockets held during the freeze and lets new ones forward again."""
        loop = self._loop
        assert loop is not None, "TcpProxy is not running"
        done = threading.Event()

        def apply() -> None:
            self._frozen = False
            self._close_all(self._held)
            self._held.clear()
            if self._unfrozen is not None:
                self._unfrozen.set()
            done.set()

        loop.call_soon_threadsafe(apply)
        done.wait(timeout=5)

    def _close_all(self, writers: set[asyncio.StreamWriter]) -> None:
        for writer in list(writers):
            writer.transport.abort()

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._main())
        except BaseException as error:
            self._error = error
            self._ready.set()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _main(self) -> None:
        self._stop_event = asyncio.Event()
        self._unfrozen = asyncio.Event()
        self._unfrozen.set()
        server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        assert server.sockets, "bound TCP server must own a socket"
        self._port = int(server.sockets[0].getsockname()[1])
        self._ready.set()
        await self._stop_event.wait()
        server.close()
        self._close_all(self._writers)
        await server.wait_closed()

    async def _handle(
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        assert self._unfrozen is not None, "proxy event must exist before handling connections"
        self._writers.add(client_writer)
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            if self._frozen:
                self._held.add(client_writer)
                await self._unfrozen.wait()
                return
            upstream_reader, upstream_writer = await asyncio.open_connection(*self._target)
            self._writers.add(upstream_writer)
            if self._frozen:
                self._held.add(client_writer)
                self._held.add(upstream_writer)
                await self._unfrozen.wait()
                return
            await asyncio.gather(
                self._pump(client_reader, upstream_writer),
                self._pump(upstream_reader, client_writer),
                return_exceptions=True,
            )
        except OSError:
            return
        finally:
            for writer in (client_writer, upstream_writer):
                if writer is not None:
                    self._writers.discard(writer)
                    self._held.discard(writer)
                    writer.close()

    async def _pump(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        assert self._unfrozen is not None, "proxy event must exist before pumping"
        try:
            while True:
                if self._frozen:
                    self._held.add(writer)
                    await self._unfrozen.wait()
                    return
                data = await reader.read(1 << 16)
                if self._frozen:
                    self._held.add(writer)
                    await self._unfrozen.wait()
                    return
                if not data:
                    return
                writer.write(data)
                await writer.drain()
        except (ConnectionError, OSError):
            return
        finally:
            if not self._frozen:
                writer.close()
