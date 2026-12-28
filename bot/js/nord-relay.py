"""Local HTTP CONNECT proxy that forwards to an upstream authenticated SOCKS5 proxy.

Chrome/Puppeteer cannot do SOCKS5 username/password auth, so the bot points Chrome at
127.0.0.1:RELAY_PORT (plain HTTP CONNECT, no auth) and this relay tunnels to NordVPN.

Reads NORDVPN_SOCKS5_PROXY_HOST / NORDVPN_SOCKS5_PROXY_PORT /
NORD_VPN_SERVICE_CREDENTIIALS_USERNAME / NORD_VPN_SERVICE_CREDENTIIALS_PASSWORD from env.
"""

import asyncio
import os
import struct
import sys

LISTEN_HOST = "127.0.0.1"
LISTEN_PORT = int(os.environ.get("RELAY_PORT", "8978"))
UPSTREAM_HOST = os.environ["NORDVPN_SOCKS5_PROXY_HOST"].strip()
UPSTREAM_PORT = int(os.environ.get("NORDVPN_SOCKS5_PROXY_PORT", "1080").strip())
UPSTREAM_USER = os.environ["NORD_VPN_SERVICE_CREDENTIIALS_USERNAME"].strip().encode()
UPSTREAM_PASS = os.environ["NORD_VPN_SERVICE_CREDENTIIALS_PASSWORD"].strip().encode()

# Only forward to Reddit domains; anything else is refused so the relay can't be abused
ALLOWED_SUFFIXES = ("reddit.com", "redditstatic.com", "redditmedia.com", "redd.it", "zerogpt.com")

def host_allowed(host):
    host = host.lower().rstrip(".")
    return any(host == s or host.endswith("." + s) for s in ALLOWED_SUFFIXES)


async def socks5_connect(reader, writer, host, port):
    writer.write(b"\x05\x01\x02")  # SOCKS5, 1 method: username/password
    await writer.drain()
    resp = await reader.readexactly(2)
    if resp != b"\x05\x02":
        raise RuntimeError(f"upstream refused username/password auth: {resp!r}")
    writer.write(b"\x01" + bytes([len(UPSTREAM_USER)]) + UPSTREAM_USER + bytes([len(UPSTREAM_PASS)]) + UPSTREAM_PASS)
    await writer.drain()
    resp = await reader.readexactly(2)
    if resp != b"\x01\x00":
        raise RuntimeError("upstream rejected credentials")
    host_b = host.encode()
    writer.write(b"\x05\x01\x00\x03" + bytes([len(host_b)]) + host_b + struct.pack(">H", port))
    await writer.drain()
    resp = await reader.readexactly(4)
    if resp[1] != 0x00:
        raise RuntimeError(f"upstream connect failed, code={resp[1]}")
    atyp = resp[3]
    if atyp == 0x01:
        await reader.readexactly(4 + 2)
    elif atyp == 0x03:
        ln = (await reader.readexactly(1))[0]
        await reader.readexactly(ln + 2)
    elif atyp == 0x04:
        await reader.readexactly(16 + 2)


async def pipe(src, dst):
    try:
        while True:
            data = await src.read(65536)
            if not data:
                break
            dst.write(data)
            await dst.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        try:
            dst.close()
        except Exception:
            pass


async def handle(client_reader, client_writer):
    try:
        request_line = await asyncio.wait_for(client_reader.readline(), timeout=15)
        parts = request_line.decode("latin1").split()
        if len(parts) < 3 or parts[0] != "CONNECT":
            client_writer.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            await client_writer.drain()
            return
        target, port_s = parts[1].rsplit(":", 1)
        port = int(port_s)
        if not host_allowed(target):
            client_writer.write(b"HTTP/1.1 403 Forbidden\r\n\r\n")
            await client_writer.drain()
            print(f"[relay] refused non-allowlisted host: {target}", flush=True)
            return
        # Drain request headers
        while True:
            line = await client_reader.readline()
            if line in (b"\r\n", b"\n", b""):
                break

        try:
            up_reader, up_writer = await asyncio.open_connection(UPSTREAM_HOST, UPSTREAM_PORT)
            await socks5_connect(up_reader, up_writer, target, port)
        except Exception as e:
            client_writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            await client_writer.drain()
            print(f"[relay] upstream failed for {target}:{port}: {e}", flush=True)
            return

        client_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await client_writer.drain()
        await asyncio.gather(pipe(client_reader, up_writer), pipe(up_reader, client_writer))
    except Exception as e:
        print(f"[relay] client error: {e}", flush=True)
    finally:
        try:
            client_writer.close()
        except Exception:
            pass


async def main():
    server = await asyncio.start_server(handle, LISTEN_HOST, LISTEN_PORT)
    print(f"[relay] listening on {LISTEN_HOST}:{LISTEN_PORT} -> socks5://{UPSTREAM_HOST}:{UPSTREAM_PORT}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
