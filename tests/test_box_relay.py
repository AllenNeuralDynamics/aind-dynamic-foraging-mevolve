"""The in-box relay (#91): a TCP port on loopback inside the box, piped to the proxy's unix socket."""
import socket
import threading

from mevolve.box import relay


def test_relay_pipes_both_ways(tmp_path):
    path = str(tmp_path / "echo.sock")
    echo = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    echo.bind(path)
    echo.listen()

    def serve():
        conn, _ = echo.accept()
        while data := conn.recv(4096):
            conn.sendall(data.upper())
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    server = relay.make_server("127.0.0.1", 0, path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    with socket.create_connection(("127.0.0.1", port)) as c:
        c.sendall(b"hello box")
        c.shutdown(socket.SHUT_WR)
        got = b""
        while chunk := c.recv(4096):
            got += chunk
    assert got == b"HELLO BOX"
    server.shutdown()
