"""Bearer-key checks of the document API, over a real localhost socket."""
import socket
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from agent_service.app import Handler


@pytest.fixture
def status(monkeypatch):
    """Send one request and return its HTTP status, or None if the server gave no response."""
    monkeypatch.setenv("AGENT_API_KEY", "client-key")
    # Unset, so an authenticated request ends in 503 and never reaches a gateway.
    monkeypatch.delenv("TANTULAR_GATEWAY_KEY", raising=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def send(authorization=None):
        body = b'{"task": "t", "document": "d"}'
        head = b"POST /v1/document-tasks HTTP/1.0\r\nContent-Length: %d\r\n" % len(body)
        if authorization is not None:
            head += b"Authorization: " + authorization + b"\r\n"
        with socket.create_connection(server.server_address, timeout=5) as conn:
            conn.sendall(head + b"\r\n" + body)
            line = conn.makefile("rb").readline()
        return int(line.split()[1]) if line else None

    yield send
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_correct_key_passes(status):
    assert status(b"Bearer client-key") == 503


def test_missing_or_wrong_key_is_rejected(status):
    assert status() == 401
    assert status(b"Bearer wrong") == 401


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
def test_non_ascii_key_is_rejected_with_a_response(status, encoding):
    # compare_digest raises TypeError on non-ASCII str, which used to drop the connection.
    assert status("Bearer client-keyé".encode(encoding)) == 401
