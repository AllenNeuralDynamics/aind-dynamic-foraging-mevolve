"""The agent box's host-side API proxy (#91): it holds the key, refuses what the box must not use,
and counts every dollar against one cap. Tested against a fake upstream: no API spend."""
import http.client
import http.server
import json
import socket
import threading

import pytest

from mevolve.box import proxy

KEY = "sk-test-not-a-real-key"


class _UnixConnection(http.client.HTTPConnection):
    """An HTTP client over the proxy's unix socket, as the in-box relay sees it."""

    def __init__(self, path):
        super().__init__("box")
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self._path)


class _Upstream:
    """A fake api.anthropic.com: records what it received and answers with canned usage."""

    def __init__(self, stream=False, replies=None):
        self.requests = []
        self.replies = list(replies or [])    # (status, body) errors to answer first; None = normal
        upstream = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                upstream.requests.append({"path": self.path, "headers": dict(self.headers),
                                          "body": json.loads(body)})
                if upstream.replies and (reply := upstream.replies.pop(0)) is not None:
                    status, payload = reply
                    out = json.dumps(payload).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if stream:
                    events = [
                        ("message_start", {"type": "message_start", "message": {
                            "model": "claude-opus-5-5",
                            "usage": {"input_tokens": 1000, "output_tokens": 1,
                                      "cache_read_input_tokens": 0,
                                      "cache_creation_input_tokens": 0}}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                 "delta": {"type": "text_delta", "text": "hi"}}),
                        ("message_delta", {"type": "message_delta",
                                           "usage": {"output_tokens": 500}}),
                        ("message_stop", {"type": "message_stop"}),
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for name, data in events:
                        self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                        self.wfile.flush()
                else:
                    out = json.dumps({"type": "message", "model": "claude-opus-5-5",
                                      "content": [{"type": "text", "text": "hi"}],
                                      "usage": {"input_tokens": 1000, "output_tokens": 500}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def box(tmp_path):
    """Start a proxy on a unix socket against a fake upstream; yield (call, upstream, ledger)."""
    def start(stream=False, cap_usd=10.0, replies=None):
        upstream = _Upstream(stream=stream, replies=replies)
        ledger = proxy.Ledger(tmp_path / "ledger.jsonl", cap_usd=cap_usd, stop_file=tmp_path / "cap_reached")
        sock = str(tmp_path / "api.sock")
        server = proxy.make_server(sock, key=KEY, ledger=ledger, upstream=upstream.url)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append((server, upstream))

        def call(method, path, body=None, headers=None):
            conn = _UnixConnection(sock)
            data = json.dumps(body).encode() if body is not None else None
            conn.request(method, path, body=data, headers={"content-type": "application/json",
                                                            **(headers or {})})
            resp = conn.getresponse()
            return resp.status, resp.read()

        return call, upstream, ledger

    started = []
    yield start
    for server, upstream in started:
        server.shutdown()
        upstream.close()


def _message(**extra):
    return {"model": "claude-opus-5-5", "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}], **extra}


# -- what the proxy refuses -------------------------------------------------------------------

def test_only_post_messages_is_allowed():
    assert proxy.refusal("POST", "/v1/messages", _message()) is None
    assert proxy.refusal("GET", "/v1/messages", _message())
    assert proxy.refusal("POST", "/v1/complete", _message())
    assert proxy.refusal("POST", "/v1/files", _message())
    assert proxy.refusal("POST", "/v1/messages/batches", _message())


@pytest.mark.parametrize("tool_type", ["web_search_20260209", "web_fetch_20260209",
                                       "code_execution_20260521", "computer_toolset_20260801",
                                       "mcp_toolset", "bash_20250124"])
def test_server_and_typed_tools_are_refused(tool_type):
    assert proxy.refusal("POST", "/v1/messages",
                         _message(tools=[{"type": tool_type, "name": "t"}]))


def test_custom_tools_pass():
    tool = {"name": "run_cell", "description": "run code",
            "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}}}
    assert proxy.refusal("POST", "/v1/messages", _message(tools=[tool])) is None


@pytest.mark.parametrize("key", ["mcp_servers", "container"])
def test_mcp_servers_and_containers_are_refused(key):
    assert proxy.refusal("POST", "/v1/messages", _message(**{key: [{"type": "url"}]}))


def test_unpriced_model_and_fast_mode_are_refused():
    # An unknown model has no price, so the cap could not count it.
    assert proxy.refusal("POST", "/v1/messages", {**_message(), "model": "claude-unknown-9"})
    assert proxy.refusal("POST", "/v1/messages", _message(speed="fast"))


@pytest.mark.parametrize("source", [{"type": "url", "url": "https://example.org/x.png"},
                                    {"type": "file", "file_id": "file_123"}])
def test_url_and_file_sources_are_refused(source):
    # The API fetches a url source itself; a file source reads uploads outside the box.
    block = {"type": "image", "source": source}
    nested = {"type": "tool_result", "tool_use_id": "t1", "content": [block]}
    for content in ([block], [nested]):
        assert proxy.refusal("POST", "/v1/messages",
                             _message(messages=[{"role": "user", "content": content}]))


def test_base64_sources_pass():
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    assert proxy.refusal("POST", "/v1/messages",
                         _message(messages=[{"role": "user", "content": [block]}])) is None


# -- cost and cap -----------------------------------------------------------------------------

def test_cost_counts_every_token_kind():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000,
             "cache_read_input_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000}
    p = proxy.PRICES["claude-opus-5-5"]
    assert proxy.cost_usd("claude-opus-5-5", usage) == pytest.approx(
        p["input"] + p["output"] + p["cache_read"] + p["cache_write"])


def test_prices_match_the_price_list():
    """The rates of 2026-12-30 (dollars per million tokens): input, output, cache read, 5 min write."""
    for model, rates in {"claude-opus-5-6": (4, 20, 0.20, 5), "claude-opus-5-5": (4, 20, 0.20, 5),
                         "claude-sonnet-5-6": (2, 10, 0.10, 2.5), "claude-sonnet-5-5": (2, 10, 0.10, 2.5)}.items():
        p = proxy.PRICES[model]
        assert (p["input"], p["output"], p["cache_read"], p["cache_write"]) == rates, model
        assert p["cache_write_1h"] == 2 * p["input"], model


def test_ledger_stops_at_cap(tmp_path):
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=1.0)
    ledger.settle(ledger.reserve({}, 0.6), {}, 0.6)
    with pytest.raises(proxy.CapRefused, match="cap"):
        ledger.reserve({}, 0.6)                      # spent 0.6, so 0.6 more cannot fit
    assert proxy.Ledger(tmp_path / "l.jsonl", cap_usd=1.0).total == pytest.approx(0.6)  # survives restart


# -- end to end over the unix socket ----------------------------------------------------------

def test_key_is_injected_and_client_key_is_dropped(box):
    call, upstream, ledger = box()
    status, body = call("POST", "/v1/messages", _message(),
                        headers={"x-api-key": "box-dummy", "x-mevolve-tag": "run1/ep3"})
    assert status == 200 and json.loads(body)["content"][0]["text"] == "hi"
    sent = {k.lower(): v for k, v in upstream.requests[0]["headers"].items()}
    assert sent["x-api-key"] == KEY
    assert "x-mevolve-tag" not in sent
    row = json.loads((ledger.path).read_text().splitlines()[-1])
    assert row["kind"] == "settle" and row["tag"] == "run1/ep3"
    assert row["usage"]["input_tokens"] == 1000 and row["usage"]["output_tokens"] == 500
    assert row["actual_usd"] == pytest.approx(proxy.cost_usd("claude-opus-5-5", row["usage"]))
    assert ledger.total == pytest.approx(row["actual_usd"])     # reservation fully settled


def test_ledger_records_what_was_asked_and_how_it_ended(box):
    call, upstream, ledger = box()
    call("POST", "/v1/messages", _message(temperature=1.0, thinking={"type": "adaptive"},
                                          output_config={"effort": "low", "format": {"type": "json_schema"}}))
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["request"] == {"max_tokens": 100, "temperature": 1.0, "thinking": {"type": "adaptive"},
                              "effort": "low", "format": "json_schema"}
    assert "stop_reason" in row


def test_streamed_usage_is_counted(box):
    call, upstream, ledger = box(stream=True)
    status, body = call("POST", "/v1/messages", _message(stream=True))
    assert status == 200 and b"message_stop" in body
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["usage"]["input_tokens"] == 1000 and row["usage"]["output_tokens"] == 500


def test_refused_request_never_reaches_upstream(box):
    call, upstream, ledger = box()
    status, body = call("POST", "/v1/messages",
                        _message(tools=[{"type": "web_search_20260209", "name": "web_search"}]))
    assert status == 403 and b"web_search" in body
    assert upstream.requests == []


def test_cap_blocks_before_upstream(box):
    call, upstream, ledger = box(cap_usd=0.0)
    status, _ = call("POST", "/v1/messages", _message())
    assert status == 429
    assert upstream.requests == []


def test_health_answers_without_upstream(box):
    call, upstream, ledger = box()
    status, body = call("GET", "/_box/health")
    assert status == 200 and json.loads(body)["ok"] is True
    assert upstream.requests == []


# -- review round 1 (study 41 harness session) -------------------------------------------------

def test_fallbacks_are_refused():
    # A server-side fallback can answer from another model, which the cap would misprice.
    assert proxy.refusal("POST", "/v1/messages", _message(fallbacks="default"))


def test_count_tokens_is_allowed_and_free():
    assert proxy.refusal("POST", "/v1/messages/count_tokens", _message()) is None
    assert proxy.refusal("POST", "/v1/messages/batches", _message())


def test_one_hour_cache_writes_cost_twice_input():
    p = proxy.PRICES["claude-opus-5-5"]
    usage = {"cache_creation_input_tokens": 2_000_000,
             "cache_creation": {"ephemeral_5m_input_tokens": 1_000_000,
                                "ephemeral_1h_input_tokens": 1_000_000}}
    assert proxy.cost_usd("claude-opus-5-5", usage) == pytest.approx(1.25 * p["input"] + 2 * p["input"])


def test_upstream_failure_is_recorded(tmp_path):
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=1.0)
    sock = str(tmp_path / "api.sock")
    server = proxy.make_server(sock, key=KEY, ledger=ledger, upstream="http://127.0.0.1:9")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = _UnixConnection(sock)
    conn.request("POST", "/v1/messages", body=json.dumps(_message()).encode(),
                 headers={"content-type": "application/json"})
    assert conn.getresponse().status == 502
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["status"] == "error" and row["actual_usd"] == 0.0 and ledger.total == pytest.approx(0)
    server.shutdown()


def test_reply_model_sets_the_price(box):
    call, upstream, ledger = box()
    call("POST", "/v1/messages", {**_message(), "model": "claude-sonnet-5-5"})
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    # the fake upstream answers as claude-opus-5-5: the reply's model is what is billed
    assert row["model"] == "claude-opus-5-5"
    assert row["actual_usd"] == pytest.approx(proxy.cost_usd("claude-opus-5-5", row["usage"]))


def test_reply_is_priced_even_if_the_box_hangs_up(tmp_path):
    upstream = _Upstream(stream=True)
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10)
    sock = str(tmp_path / "api.sock")
    server = proxy.make_server(sock, key=KEY, ledger=ledger, upstream=upstream.url)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    raw = json.dumps(_message(stream=True)).encode()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock)
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: box\r\nContent-Type: application/json\r\n"
              + f"Content-Length: {len(raw)}\r\n\r\n".encode() + raw)
    s.recv(10)          # read a little, then hang up mid-stream
    s.close()
    for _ in range(100):   # wait for the settle row, not the reservation
        if ledger.path.exists() and '"settle"' in ledger.path.read_text():
            break
        threading.Event().wait(0.05)
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["usage"]["output_tokens"] == 500
    server.shutdown()
    upstream.close()


def test_interrupted_reply_is_billed_at_an_upper_bound(tmp_path):
    """The upstream sends message_start, then drops the connection: input is known, output is
    not, so the ledger charges max_tokens of output and marks the row."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            event = json.dumps({"type": "message_start", "message": {
                "model": "claude-opus-5-5", "usage": {"input_tokens": 1000, "output_tokens": 1}}})
            data = f"event: message_start\ndata: {event}\n\n".encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)   # no final chunk: a truncated reply

        def log_message(self, *args):
            pass

    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10)
    sock = str(tmp_path / "api.sock")
    server = proxy.make_server(sock, key=KEY, ledger=ledger, upstream=f"http://127.0.0.1:{up.server_address[1]}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = _UnixConnection(sock)
    conn.request("POST", "/v1/messages", body=json.dumps(_message(stream=True)).encode(),
                 headers={"content-type": "application/json"})
    try:
        conn.getresponse().read()
    except (http.client.HTTPException, OSError):
        pass
    for _ in range(100):
        if ledger.path.exists() and '"settle"' in ledger.path.read_text():
            break
        threading.Event().wait(0.05)
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["interrupted"] is True and row["cost_upper_bound"] is True
    body = _message(stream=True)
    assert row["actual_usd"] == pytest.approx(proxy.upper_bound_usd(
        body, proxy.wire(body), {"input_tokens": 1000, "output_tokens": 1}))
    server.shutdown()
    up.shutdown()


# -- Copilot round 3 ----------------------------------------------------------------------------

def test_a_reservation_survives_a_dead_proxy(tmp_path):
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10)
    ledger.reserve({"model": "claude-opus-5-5"}, 2.5)
    # the proxy dies before settling; a new one re-reads the record
    assert proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10).total == pytest.approx(2.5)


def _upstream_sending(raw_reply: bytes):
    """A fake upstream that writes ``raw_reply`` (status line, headers, body) and hangs up."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.wfile.write(raw_reply)
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)

        def log_message(self, *args):
            pass
    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    return up


def _call_through(tmp_path, up, path="/v1/messages", body=None):
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10)
    sock = str(tmp_path / "api.sock")
    server = proxy.make_server(sock, key=KEY, ledger=ledger,
                               upstream=f"http://127.0.0.1:{up.server_address[1]}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = _UnixConnection(sock)
    conn.request("POST", path, body=json.dumps(body or _message()).encode(),
                 headers={"content-type": "application/json"})
    try:
        conn.getresponse().read()
    except (http.client.HTTPException, OSError):
        pass
    for _ in range(100):
        rows = [json.loads(x) for x in ledger.path.read_text().splitlines()] if ledger.path.exists() else []
        if any(r.get("kind") != "reserve" for r in rows):
            break
        threading.Event().wait(0.05)
    server.shutdown()
    up.shutdown()
    return ledger, rows[-1]


def test_a_reply_short_of_its_length_is_billed_at_the_upper_bound(tmp_path):
    body = b'{"model": "claude-opus-5-5", "usage": {"input_tokens'
    up = _upstream_sending(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                           b"Content-Length: 1000\r\n\r\n" + body)
    ledger, row = _call_through(tmp_path, up)
    assert row["interrupted"] is True
    assert row["actual_usd"] == pytest.approx(proxy.upper_bound_usd(_message(), proxy.wire(_message())))


def test_a_stream_without_message_stop_is_billed_at_the_upper_bound(tmp_path):
    start = json.dumps({"type": "message_start", "message": {"model": "claude-opus-5-5",
                        "usage": {"input_tokens": 1000, "output_tokens": 1}}})
    err = json.dumps({"type": "error", "error": {"type": "overloaded_error"}})
    up = _upstream_sending(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                           + f"event: message_start\ndata: {start}\n\nevent: error\ndata: {err}\n\n".encode())
    body = _message(stream=True)
    ledger, row = _call_through(tmp_path, up, body=body)
    assert row["interrupted"] is True
    assert row["actual_usd"] == pytest.approx(proxy.upper_bound_usd(
        body, proxy.wire(body), {"input_tokens": 1000, "output_tokens": 1}))


def test_free_calls_are_never_billed_even_when_broken_off(tmp_path):
    up = _upstream_sending(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                           b"Content-Length: 1000\r\n\r\n{")
    ledger, row = _call_through(tmp_path, up, path="/v1/messages/count_tokens")
    assert row["cost_usd"] == 0.0 and ledger.total == 0.0


# -- Copilot round 4 ----------------------------------------------------------------------------

def test_images_raise_the_bound_and_documents_are_refused():
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    plain, with_image = _message(), _message(messages=[{"role": "user", "content": [img]}])
    raw = json.dumps(with_image).encode()
    assert proxy.upper_bound_usd(with_image, raw) >= proxy.cost_usd(
        "claude-opus-5-5", {"input_tokens": proxy.IMAGE_TOKEN_BOUND, "output_tokens": 100})
    doc = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AA"}}
    assert proxy.refusal("POST", "/v1/messages", _message(messages=[{"role": "user", "content": [doc]}]))


def test_the_upper_bound_uses_the_answering_model():
    body = {**_message(), "model": "claude-sonnet-5-5"}
    raw = json.dumps(body).encode()
    # a known answering model sets the rates; an unknown one gets the dearest priced model's
    assert proxy.upper_bound_usd(body, raw, {}, "claude-sonnet-5-5") < proxy.upper_bound_usd(body, raw)


# -- independent review (2026-12-14) ------------------------------------------------------------

def test_requests_in_flight_count_against_the_cap(tmp_path):
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10.0)
    first = ledger.reserve({}, 4.0)
    ledger.reserve({}, 4.0)
    # a third $4 bound fits only once a reply in flight settles: it waits, then is refused as busy
    with pytest.raises(proxy.CapRefused, match="busy"):
        ledger.reserve({}, 4.0, wait_s=0.2)
    threading.Timer(0.2, lambda: ledger.settle(first, {}, 0.5)).start()
    ledger.reserve({}, 4.0, wait_s=5)                # admitted once the first one settled
    assert ledger.total <= 10.0
    with pytest.raises(proxy.CapRefused, match="cap"):
        ledger.reserve({}, 11.0)                     # could never fit: refused at once


def test_parallel_requests_never_pass_the_cap(box):
    # the reviewer's case: 20 parallel requests whose bounds pass a $1 cap must not all go upstream
    call, upstream, ledger = box(cap_usd=1.0)
    body = _message(max_tokens=128000)
    threads = [threading.Thread(target=call, args=("POST", "/v1/messages", body)) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert upstream.requests == [] and ledger.total == 0.0
    rows = [json.loads(x) for x in ledger.path.read_text().splitlines()]
    assert len(rows) == 20 and all(r["status"] == 429 for r in rows)    # every refusal is recorded


def _sse(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
                   for e in events).encode()


_START = {"type": "message_start", "message": {"model": "claude-opus-5-5",
                                               "usage": {"input_tokens": 1000, "output_tokens": 1}}}


def test_streams_split_only_on_newlines(tmp_path):
    # U+0085 and U+2028 are line breaks to str.splitlines(), but not to an event stream
    delta = {"type": "message_delta", "delta": {"stop_reason": "stop_sequence",
                                                 "stop_sequence": "END\u0085 "},
             "usage": {"output_tokens": 50000}}
    up = _upstream_sending(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                           + _sse(_START, delta, {"type": "message_stop"}))
    body = _message(stream=True, max_tokens=60000)
    ledger, row = _call_through(tmp_path, up, body=body)
    assert row["actual_usd"] == pytest.approx(proxy.cost_usd(
        "claude-opus-5-5", {"input_tokens": 1000, "output_tokens": 50000}))


def test_a_malformed_event_is_billed_at_the_upper_bound(tmp_path):
    up = _upstream_sending(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                           + _sse(_START) + b"data: 5\n\n" + _sse({"type": "message_stop"}))
    body = _message(stream=True)
    ledger, row = _call_through(tmp_path, up, body=body)
    assert row["kind"] == "settle" and row["cost_upper_bound"] is True
    assert not ledger._open                          # no reservation is left behind


@pytest.mark.parametrize("usage", [{"input_tokens": 10},                            # no output count
                                   {"input_tokens": 10, "output_tokens": "5"},       # not a count
                                   {"input_tokens": 10, "output_tokens": 5,
                                    "iterations": [{"input_tokens": 90000}]}])       # unknown field
def test_usage_the_proxy_cannot_price_is_billed_at_the_upper_bound(tmp_path, usage):
    out = json.dumps({"type": "message", "model": "claude-opus-5-5", "usage": usage}).encode()
    up = _upstream_sending(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                           + f"Content-Length: {len(out)}\r\n\r\n".encode() + out)
    ledger, row = _call_through(tmp_path, up)
    assert row["cost_upper_bound"] is True


def test_us_only_inference_costs_a_tenth_more():
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    assert proxy.cost_usd("claude-opus-5-5", {**usage, "inference_geo": "us"}) == pytest.approx(
        1.1 * proxy.cost_usd("claude-opus-5-5", usage))


@pytest.mark.parametrize("extra", [{"context_management": {"edits": []}}, {"inference_geo": "us"},
                                   {"thread": {"id": "t1"}}, {"service_tier": "auto"},
                                   {"speed": "standard"}, {"output_config": {"task_budget": 5}},
                                   {"metadata": {"user_id": "x", "other": 1}}])
def test_only_known_request_fields_pass(extra):
    assert proxy.refusal("POST", "/v1/messages", _message(**extra))


def test_known_request_fields_pass():
    ok = _message(system=[{"type": "text", "text": "s"}], stop_sequences=["x"], stream=True,
                  metadata={"user_id": "u"}, thinking={"type": "adaptive"}, tool_choice={"type": "auto"},
                  output_config={"effort": "medium", "format": {"type": "json_schema", "schema": {}}})
    assert proxy.refusal("POST", "/v1/messages", ok) is None


def test_only_known_beta_headers_pass():
    assert proxy.refusal("POST", "/v1/messages", _message(), beta="structured-outputs-2025-11-13") is None
    assert proxy.refusal("POST", "/v1/messages", _message(),
                         beta="structured-outputs-2025-11-13, compact-2026-01-12")


@pytest.mark.parametrize("block", [{"type": "search_result", "source": "x", "title": "t", "content": []},
                                   {"type": "container_upload", "file_id": "f"},
                                   {"type": "tool_result", "tool_use_id": "t",
                                    "content": [{"type": "search_result", "source": "x"}]},
                                   {"type": "image", "source": {"type": "url", "url": "u"}}])
def test_only_known_content_blocks_pass(block):
    assert proxy.refusal("POST", "/v1/messages", _message(messages=[{"role": "user", "content": [block]}]))


def test_tool_input_is_not_read_as_content():
    use = {"type": "tool_use", "id": "t1", "name": "run", "input": {"type": "document", "x": 1}}
    res = {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "ok"}]}
    msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": [use]},
            {"role": "user", "content": [res]}]
    assert proxy.refusal("POST", "/v1/messages", _message(messages=msgs)) is None


@pytest.mark.parametrize("target", ["http://evil.example/v1/messages", "/v1/messages?x=1",
                                    "/v1/messages#f", "/v1//messages", "/V1/messages"])
def test_the_request_target_must_be_exact(box, target):
    call, upstream, ledger = box()
    status, _ = call("POST", target, _message())
    assert status == 403 and upstream.requests == []


def test_duplicate_keys_and_nan_are_refused(box):
    call, upstream, ledger = box()
    for raw in (b'{"model": "claude-opus-5-5", "max_tokens": 10, "messages": [], '
                b'"tools": [{"type": "web_search_20260209", "name": "w"}], "tools": []}',
                b'{"model": "claude-opus-5-5", "max_tokens": 10, "messages": [], "temperature": NaN}'):
        conn = _UnixConnection(str(ledger.path.parent / "api.sock"))
        conn.request("POST", "/v1/messages", body=raw, headers={"content-type": "application/json"})
        assert conn.getresponse().status in (400, 403)
    assert upstream.requests == []


def test_upstream_gets_the_body_that_was_checked(box):
    call, upstream, ledger = box()
    call("POST", "/v1/messages", _message())
    assert upstream.requests[0]["body"] == _message()


# -- Copilot round 9 ----------------------------------------------------------------------------

@pytest.mark.parametrize("split", [{"ephemeral_2h_input_tokens": 1_000_000},           # unknown name
                                   {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}])
def test_a_cache_split_that_does_not_add_up_is_not_priceable(split):
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 1_000_000,
             "cache_creation": split}
    assert not proxy.priceable(usage)


def test_a_cache_split_that_adds_up_is_priceable():
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 3,
             "cache_creation": {"ephemeral_5m_input_tokens": 1, "ephemeral_1h_input_tokens": 2}}
    assert proxy.priceable(usage)


# -- Copilot round 10 ---------------------------------------------------------------------------

@pytest.mark.parametrize("cap", [float("nan"), float("inf"), -1.0])
def test_the_cap_must_be_a_finite_amount(tmp_path, cap):
    with pytest.raises(ValueError, match="cap"):
        proxy.Ledger(tmp_path / "l.jsonl", cap_usd=cap)



# -- Copilot round 12 ---------------------------------------------------------------------------

def test_a_reservation_covers_the_dearest_reply_model():
    body = {**_message(max_tokens=128000), "model": "claude-sonnet-5-5"}
    sent = proxy.wire(body)
    assert proxy.upper_bound_usd(body, sent) == pytest.approx(
        proxy.upper_bound_usd(body, sent, None, "claude-opus-5-5"))


def test_a_stream_without_a_final_output_count_bills_the_bound(tmp_path):
    # message_start's output count is provisional; the final one comes in message_delta
    text = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "x" * 50}}
    up = _upstream_sending(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                           + _sse(_START, text, {"type": "message_stop"}))
    ledger, row = _call_through(tmp_path, up, body=_message(stream=True))
    assert row["cost_upper_bound"] is True


@pytest.mark.parametrize("length,status", [("1000000000000", 413), ("-5", 400), ("abc", 400)])
def test_the_request_size_is_bounded_before_reading(box, length, status):
    call, upstream, ledger = box()
    conn = _UnixConnection(str(ledger.path.parent / "api.sock"))
    conn.connect()
    conn.sock.settimeout(10)
    conn.putrequest("POST", "/v1/messages")
    conn.putheader("Content-Length", length)
    conn.endheaders()
    assert conn.getresponse().status == status
    assert upstream.requests == []


# -- Copilot round 13 ---------------------------------------------------------------------------

def test_only_image_blocks_raise_the_bound():
    # a tool input is the model's own JSON: an "image" record there is bytes, not an image
    def body(kind):
        use = {"type": "tool_use", "id": "t1", "name": "run", "input": {"rows": [{"type": kind}] * 50}}
        return _message(messages=[{"role": "user", "content": "go"}, {"role": "assistant", "content": [use]}])
    a, b = body("image"), body("imagX")
    assert proxy.upper_bound_usd(a, proxy.wire(a)) == pytest.approx(proxy.upper_bound_usd(b, proxy.wire(b)))
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
    res = {"type": "tool_result", "tool_use_id": "t1", "content": [img]}
    c = _message(messages=[{"role": "user", "content": [res]}])
    assert proxy.upper_bound_usd(c, proxy.wire(c)) > proxy.IMAGE_TOKEN_BOUND * 8 / 1e6   # counted


# -- Copilot round 14 ---------------------------------------------------------------------------

def test_a_send_that_fails_after_connecting_bills_the_bound(box, monkeypatch):
    # sendall cannot say how much reached the API: once connected, a failed send may be billed
    call, upstream, ledger = box()

    real = http.client.HTTPConnection.request

    def broken(self, *args, **kwargs):             # the proxy's upstream send only, not the test client
        if isinstance(self, _UnixConnection):
            return real(self, *args, **kwargs)
        raise BrokenPipeError("reset while sending")
    monkeypatch.setattr(http.client.HTTPConnection, "request", broken)
    status, _ = call("POST", "/v1/messages", _message())
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert status == 502 and row["cost_upper_bound"] is True
    assert row["actual_usd"] == pytest.approx(proxy.upper_bound_usd(_message(), proxy.wire(_message())))


# -- Copilot round 15 (summary) -----------------------------------------------------------------

@pytest.mark.parametrize("extra", [{"max_tokens": "abc"}, {"max_tokens": -1}, {"max_tokens": True},
                                   {"model": ["claude-opus-5-5"]},
                                   {"messages": [{"role": "user", "content": [{"type": {"a": 1}}]}]},
                                   {"output_config": {"format": "json"}},
                                   {"thinking": "adaptive"}, {"stream": "yes"}])
def test_malformed_fields_get_an_answer_and_a_record(box, extra):
    call, upstream, ledger = box()
    status, _ = call("POST", "/v1/messages", _message(**extra))
    assert status in (400, 403) and upstream.requests == []
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["status"] == status and row["cost_usd"] == 0.0


def test_count_tokens_needs_no_max_tokens():
    body = {k: v for k, v in _message().items() if k != "max_tokens"}
    assert proxy.refusal("POST", "/v1/messages/count_tokens", body) is None
    assert proxy.refusal("POST", "/v1/messages", body)


# -- study 41: capture what a client sends, from one run ------------------------------------------

def test_a_refusal_records_the_request_shape_not_its_content(box):
    call, upstream, ledger = box()
    res = {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "secret"}]}
    body = _message(context_management={"edits": []},
                    system=[{"type": "text", "text": "secret", "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": [res, {"type": "search_result", "source": "s"}]}])
    status, _ = call("POST", "/v1/messages", body, headers={"anthropic-beta": "claude-code-20250219, x-1"})
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert status == 403
    assert row["fields"] == sorted(body) and row["beta"] == ["claude-code-20250219", "x-1"]
    assert row["blocks"] == ["search_result", "text", "tool_result"]
    assert "secret" not in ledger.path.read_text()


def test_the_sdk_beta_query_is_the_one_query_allowed(box):
    # the Anthropic SDK's beta client (Claude Code) posts to /v1/messages?beta=true
    assert proxy.refusal("POST", "/v1/messages?beta=true", _message()) is None
    assert proxy.refusal("POST", "/v1/messages/count_tokens?beta=true", _message()) is None
    assert proxy.refusal("POST", "/v1/messages?beta=true&x=1", _message())
    call, upstream, ledger = box()
    assert call("POST", "/v1/messages?beta=true", _message())[0] == 200
    assert upstream.requests[0]["path"] == "/v1/messages?beta=true"


# -- Copilot round 17 ---------------------------------------------------------------------------

def test_a_non_list_messages_is_refused_on_record(box):
    call, upstream, ledger = box()
    status, _ = call("POST", "/v1/messages", _message(messages=7))
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert status == 403 and row["status"] == 403 and row["blocks"] == []


def test_a_stalled_upload_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr(proxy, "UPLOAD_TIMEOUT_S", 1)
    up = _Upstream()
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10)
    sock = str(tmp_path / "api.sock")
    server = proxy.make_server(sock, key=KEY, ledger=ledger, upstream=up.url)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock)
    s.settimeout(10)
    s.sendall(b"POST /v1/messages HTTP/1.0\r\nContent-Length: 100\r\n\r\n{")   # 99 bytes never come
    reply = s.recv(4096)                                    # the proxy answers and hangs up
    assert reply.startswith(b"HTTP/1.0 408") or reply == b""
    assert up.requests == []
    server.shutdown()
    up.close()


def test_handlers_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(proxy, "MAX_HANDLERS", 2)
    monkeypatch.setattr(proxy, "UPLOAD_TIMEOUT_S", 30)
    up = _Upstream()
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10)
    sock = str(tmp_path / "api.sock")
    server = proxy.make_server(sock, key=KEY, ledger=ledger, upstream=up.url)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    idle = []
    for _ in range(2):                                      # two connections that never send
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(sock)
        idle.append(s)
    threading.Event().wait(0.3)
    conn = _UnixConnection(sock)
    conn.request("POST", "/v1/messages", body=json.dumps(_message()).encode(),
                 headers={"content-type": "application/json"})
    assert conn.getresponse().status == 503
    for s in idle:
        s.close()
    server.shutdown()
    up.close()


# -- Copilot round 19 ---------------------------------------------------------------------------

def test_a_box_that_stops_reading_does_not_hold_its_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(proxy, "DOWNSTREAM_TIMEOUT_S", 1)
    big = json.dumps({"type": "message", "model": "claude-opus-5-5", "stop_reason": "end_turn",
                      "content": [{"type": "text", "text": "x" * 8_000_000}],
                      "usage": {"input_tokens": 10, "output_tokens": 5}}).encode()
    up = _upstream_sending(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                           + f"Content-Length: {len(big)}\r\n\r\n".encode() + big)
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10)
    sock = str(tmp_path / "api.sock")
    server = proxy.make_server(sock, key=KEY, ledger=ledger, upstream=f"http://127.0.0.1:{up.server_address[1]}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock)
    body = json.dumps(_message()).encode()
    s.sendall(b"POST /v1/messages HTTP/1.0\r\nContent-Type: application/json\r\n"
              + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)    # and never reads
    for _ in range(150):
        if ledger.path.exists() and '"settle"' in ledger.path.read_text():
            break
        threading.Event().wait(0.1)
    rows = [json.loads(x) for x in ledger.path.read_text().splitlines()]
    assert rows[-1]["kind"] == "settle" and rows[-1]["box_hung_up"] is True and not ledger._open
    s.close()
    server.shutdown()
    up.shutdown()


# -- Copilot round 22 (summary) -----------------------------------------------------------------

def test_every_refusal_is_on_record(tmp_path, monkeypatch):
    monkeypatch.setattr(proxy, "MAX_HANDLERS", 1)
    up = _Upstream()
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=10)
    sock = str(tmp_path / "api.sock")
    server = proxy.make_server(sock, key=KEY, ledger=ledger, upstream=up.url)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for method, path in (("GET", "/v1/models"), ("PUT", "/v1/messages"), ("DELETE", "/v1/files/x")):
        conn = _UnixConnection(sock)
        conn.request(method, path)
        assert conn.getresponse().status in (403, 405)
    idle = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    idle.connect(sock)                                     # holds the one handler
    threading.Event().wait(0.3)
    conn = _UnixConnection(sock)
    conn.request("POST", "/v1/messages", body=b"{}")
    assert conn.getresponse().status == 503
    rows = [json.loads(x) for x in ledger.path.read_text().splitlines()]
    assert [r["status"] for r in rows] == [403, 405, 405, 503]
    idle.close()
    server.shutdown()
    up.close()


def test_a_final_cap_refusal_leaves_a_stop_mark(tmp_path, box):
    stop = tmp_path / "cap_reached"
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=1.0, stop_file=stop)
    rid = ledger.reserve({}, 0.9)
    with pytest.raises(proxy.CapRefused):
        ledger.reserve({}, 0.5, wait_s=0.1)                # busy: replies in flight hold the cap
    assert not stop.exists()
    ledger.settle(rid, {}, 0.8)
    with pytest.raises(proxy.CapRefused):
        ledger.reserve({}, 0.5)                            # could never fit: the run is over
    assert stop.exists()


# -- Copilot round 23 (summary) -----------------------------------------------------------------

@pytest.mark.parametrize("raw", [b"FOO /v1/messages HTTP/1.0\r\n\r\n", b"garbage\r\n\r\n"])
def test_errors_from_the_http_server_itself_are_on_record(box, raw):
    call, upstream, ledger = box()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(str(ledger.path.parent / "api.sock"))
    s.settimeout(10)
    s.sendall(raw)
    assert s.recv(100)                                     # an answer (HTTP/0.9-style for garbage)
    s.close()
    for _ in range(50):
        if ledger.path.exists():
            break
        threading.Event().wait(0.05)
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["status"] in (400, 501) and row["cost_usd"] == 0.0


# -- the API's usage limit ----------------------------------------------------------------------

_LIMIT = (400, {"type": "error", "error": {"type": "invalid_request_error", "message":
          "You have reached your specified workspace API usage limits. You will regain access on "
          "2027-01-01 at 00:00 UTC."}})


def test_repeated_usage_limit_refusals_stop_the_run(box):
    call, upstream, ledger = box(replies=[_LIMIT] * 10)
    statuses = [call("POST", "/v1/messages", _message())[0] for _ in range(5)]
    assert statuses == [400, 400, 400, 429, 429]
    assert len(upstream.requests) == proxy.USAGE_LIMIT_STOP_AFTER   # nothing more reaches the API
    assert ledger.stop_file.exists()
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["status"] == 429 and "usage-limit" in row["refused"] and row["cost_usd"] == 0.0


def test_a_success_resets_the_usage_limit_count(box):
    call, upstream, ledger = box(replies=[_LIMIT, _LIMIT, None, _LIMIT, _LIMIT])
    statuses = [call("POST", "/v1/messages", _message())[0] for _ in range(5)]
    assert statuses == [400, 400, 200, 400, 400]
    assert ledger.stopped is None and not ledger.stop_file.exists()


def test_rate_limits_do_not_stop_the_run(tmp_path):
    ledger = proxy.Ledger(tmp_path / "l.jsonl", cap_usd=1.0)
    for _ in range(10):
        ledger.note_reply(429, json.dumps({"type": "error", "error": {"type": "rate_limit_error",
                          "message": "Number of request tokens has exceeded your per-minute rate limit"}}))
    assert ledger.stopped is None
