"""In-box relay for the agent box (#91): ``127.0.0.1:PORT`` inside the box -> the proxy's unix socket.

The box has no network, only loopback. A program in it talks HTTP to this relay
(``ANTHROPIC_BASE_URL=http://127.0.0.1:PORT``); the relay pipes the bytes to the host-side proxy
through the bound socket. Standard library only, no timeouts: a long stream is never cut.

    python relay.py --port 8765 --socket /box/sock/api.sock
"""
from __future__ import annotations

import argparse
import socket
import socketserver
import threading


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while data := src.recv(65536):
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class _Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(host: str, port: int, socket_path: str) -> _Server:
    """A threaded TCP server whose every connection is piped to ``socket_path``."""

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            upstream.connect(socket_path)
            back = threading.Thread(target=_pipe, args=(upstream, self.request), daemon=True)
            back.start()
            _pipe(self.request, upstream)
            back.join()
            upstream.close()

    return _Server((host, port), Handler)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--socket", required=True)
    a = ap.parse_args(argv)
    server = make_server("127.0.0.1", a.port, a.socket)
    print(f"[relay] 127.0.0.1:{a.port} -> {a.socket}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
