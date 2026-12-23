"""Spreads HTTP requests over Metrl servers one request at a time, as a load
balancer in front of replicas does, so a client's consecutive calls reach
different servers even over one kept-alive connection. A server that refuses
the connection is skipped; a request that fails once sent answers 502, which
the SDK retries.

Usage: python balancer.py <port> <server URL>...
"""

import asyncio
import itertools
import sys
from collections.abc import Iterator

import h11
import httpx

# Headers that describe one hop, not the request or response.
HOP_BY_HOP = {
    b"connection",
    b"content-length",
    b"host",
    b"keep-alive",
    b"proxy-connection",
    b"te",
    b"trailer",
    b"transfer-encoding",
    b"upgrade",
}

Headers = list[tuple[bytes, bytes]]


async def receive(
    connection: h11.Connection, reader: asyncio.StreamReader
) -> tuple[h11.Request, bytes] | None:
    """The next request on the connection with its whole body, or `None` once
    the client closes it."""
    request: h11.Request | None = None
    body = bytearray()
    while True:
        event = connection.next_event()
        if event is h11.NEED_DATA:
            connection.receive_data(await reader.read(1 << 16))
        elif isinstance(event, h11.Request):
            request = event
        elif isinstance(event, h11.Data):
            body += event.data
        elif isinstance(event, h11.EndOfMessage):
            assert request is not None, "h11 delivers a request before its end"
            return request, bytes(body)
        elif isinstance(event, h11.ConnectionClosed):
            return None


async def forward(
    client: httpx.AsyncClient, order: Iterator[str], count: int, request: h11.Request, body: bytes
) -> tuple[int, Headers, bytes]:
    """The response of the next server that accepts the connection."""
    headers = [(name, value) for name, value in request.headers if name.lower() not in HOP_BY_HOP]
    for _ in range(count):
        upstream = client.build_request(
            request.method.decode(),
            next(order) + request.target.decode(),
            headers=headers,
            content=body,
        )
        try:
            response = await client.send(upstream, stream=True)
        except httpx.ConnectError:
            continue
        except httpx.HTTPError:
            return 502, [], b""
        try:
            # Raw, so an encoded body passes through with its encoding.
            content = b"".join([chunk async for chunk in response.aiter_raw()])
        except httpx.HTTPError:
            return 502, [], b""
        finally:
            await response.aclose()
        kept = [
            (name, value) for name, value in response.headers.raw if name.lower() not in HOP_BY_HOP
        ]
        return response.status_code, kept, content
    return 502, [], b""


async def main(port: int, servers: list[str]) -> None:
    order = itertools.cycle(servers)
    # Longer than any held `retrieve_future`.
    timeout = httpx.Timeout(120)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:

        async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            connection = h11.Connection(h11.SERVER)
            try:
                while (received := await receive(connection, reader)) is not None:
                    request, body = received
                    status, headers, content = await forward(
                        client, order, len(servers), request, body
                    )
                    # A 204 or 304 carries no body, so no length either.
                    if status not in (204, 304):
                        headers.append((b"content-length", str(len(content)).encode()))
                    writer.write(connection.send(h11.Response(status_code=status, headers=headers)))
                    if content:
                        writer.write(connection.send(h11.Data(data=content)))
                    writer.write(connection.send(h11.EndOfMessage()))
                    await writer.drain()
                    if connection.our_state is h11.MUST_CLOSE:
                        return
                    connection.start_next_cycle()
            except (ConnectionError, h11.ProtocolError):
                return
            finally:
                writer.close()

        server = await asyncio.start_server(serve, "127.0.0.1", port)
        async with server:
            await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), sys.argv[2:]))
