"""Host-side API proxy for the agent box (#91).

The box runs with no network. Its only way out is this proxy, reached through a unix socket bound
into the box. The proxy:

- holds the API key; the box never sees it, and the key it sends is dropped;
- forwards only ``POST /v1/messages``, and refuses typed (Anthropic-defined or server-side) tools,
  MCP servers, containers and skills, so the model cannot fetch data the box does not hold;
- prices every response and stops the run at one dollar cap (``Ledger``). The cap is checked before
  each request, so requests already in flight can take the total a little past it;
- refuses ``url`` and ``file`` content sources (the API would fetch them itself);
- logs, per request, the fields that decide cost and behaviour (max_tokens, temperature,
  thinking, effort, output format) and the reply's stop reason;
- has no idle timeout: a long streamed answer is not cut off.

Run it on the host, outside the box::

    python -m mevolve.box.proxy --socket RUN/sock/api.sock --key-file ~/.config/mevolve/anthropic_api_key \\
        --ledger RUN/out/ledger.jsonl --cap-usd 10
"""
from __future__ import annotations

import argparse
import http.client
import http.server
import json
import os
import socketserver
import threading
import time
import urllib.parse
from pathlib import Path

UPSTREAM = "https://api.anthropic.com"
TAG_HEADER = "x-mevolve-tag"

# Dollars per million tokens, from Anthropic's price list as cached on 2026-11-03 (the claude-api
# skill). Cache writes: 1.25x input for the 5-minute cache, 2x for the 1-hour cache. Check before a
# large run.
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00,
                        "cache_write_1h": 8.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50,
                          "cache_write_1h": 4.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125,
                         "cache_write_1h": 0.20},
}
FREE_PATHS = ("/v1/messages/count_tokens",)   # allowed and never billed

_FORWARD_HEADERS = ("anthropic-version", "anthropic-beta", "content-type", "accept")
_REFUSED_SOURCES = ("url", "file")      # the API fetches a url itself; a file reads uploads


def _sources(obj):
    """Every content-block ``source`` anywhere in the body (messages, tool results, system)."""
    if isinstance(obj, dict):
        if isinstance(obj.get("source"), dict):
            yield obj["source"]
        for v in obj.values():
            yield from _sources(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _sources(v)


def _asked(body: dict) -> dict:
    """The request fields that decide cost and behaviour, for the ledger."""
    oc = body.get("output_config") or {}
    asked = {"max_tokens": body.get("max_tokens"), "temperature": body.get("temperature"),
             "thinking": body.get("thinking"), "effort": oc.get("effort"),
             "format": (oc.get("format") or body.get("output_format") or {}).get("type")}
    return {k: v for k, v in asked.items() if v is not None}
_REFUSED_KEYS = ("mcp_servers", "container", "fallbacks")   # fallbacks: another model could answer


def refusal(method: str, path: str, body: dict) -> str | None:
    """Return why the request is refused, or None when it may go upstream."""
    if method != "POST" or urllib.parse.urlsplit(path).path not in ("/v1/messages",) + FREE_PATHS:
        return f"only POST /v1/messages (and count_tokens) is allowed, not {method} {path}"
    for key in _REFUSED_KEYS:
        if key in body:
            return f"'{key}' is not allowed in the box"
    for tool in body.get("tools") or []:
        kind = tool.get("type")
        if kind not in (None, "custom"):
            return f"tool type '{kind}' is not allowed in the box; only custom tools are"
    for src in _sources(body.get("messages")) if body.get("messages") else []:
        if src.get("type") in _REFUSED_SOURCES:
            return f"'{src.get('type')}' content sources are not allowed in the box"
    for src in _sources(body.get("system")) if isinstance(body.get("system"), list) else []:
        if src.get("type") in _REFUSED_SOURCES:
            return f"'{src.get('type')}' content sources are not allowed in the box"
    if body.get("model") not in PRICES:
        return f"model '{body.get('model')}' has no price, so the cap could not count it"
    if body.get("speed") not in (None, "standard"):
        return f"speed '{body.get('speed')}' is not allowed"
    return None


def cost_usd(model: str, usage: dict) -> float:
    """Dollars for one response's usage. Cache writes are split by lifetime when the usage says."""
    p = PRICES[model]
    split = usage.get("cache_creation") or {}
    if split:
        writes = (split.get("ephemeral_5m_input_tokens", 0) * p["cache_write"]
                  + split.get("ephemeral_1h_input_tokens", 0) * p["cache_write_1h"])
    else:
        writes = usage.get("cache_creation_input_tokens", 0) * p["cache_write"]
    return (usage.get("input_tokens", 0) * p["input"]
            + usage.get("output_tokens", 0) * p["output"]
            + usage.get("cache_read_input_tokens", 0) * p["cache_read"] + writes) / 1e6


class Ledger:
    """Append-only record of every request, and the run's dollar cap.

    One JSON line per request. The total is re-read at start, so a restarted proxy keeps counting.
    """

    def __init__(self, path: Path, cap_usd: float):
        self.path = Path(path)
        self.cap_usd = float(cap_usd)
        self._lock = threading.Lock()
        self.total = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.total += json.loads(line).get("cost_usd", 0.0)

    def allows(self) -> bool:
        return self.total < self.cap_usd

    def record(self, row: dict) -> None:
        with self._lock:
            self.total += row.get("cost_usd", 0.0)
            with self.path.open("a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row,
                                    "total_usd": round(self.total, 6)}) + "\n")


def _usage_from_sse(text: str) -> dict:
    """Usage of a streamed answer: input counts from message_start, output from message_delta.
    The stop reason, from message_delta, is returned under ``_stop_reason``."""
    usage: dict = {}
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:])
        except json.JSONDecodeError:
            continue
        if event.get("type") == "message_start":
            usage.update(event.get("message", {}).get("usage", {}))
            if event.get("message", {}).get("model"):
                usage["_model"] = event["message"]["model"]
        elif event.get("type") == "message_delta":
            usage.update(event.get("usage", {}))
            if (event.get("delta") or {}).get("stop_reason"):
                usage["_stop_reason"] = event["delta"]["stop_reason"]
    return usage


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def make_server(socket_path: str, *, key: str, ledger: Ledger, upstream: str = UPSTREAM) -> _Server:
    """A threaded HTTP server on ``socket_path`` (mode 600) that forwards to ``upstream``."""
    target = urllib.parse.urlsplit(upstream)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"   # close-delimited bodies: a stream needs no length

        def address_string(self):
            return "box"

        def log_message(self, *args):
            pass

        def _reply(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/_box/health":
                self._reply(200, {"ok": True, "spent_usd": round(ledger.total, 6),
                                  "cap_usd": ledger.cap_usd})
            else:
                self._reply(403, {"error": f"only POST /v1/messages is allowed, not GET {self.path}"})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return self._reply(400, {"error": "body is not JSON"})
            tag = self.headers.get(TAG_HEADER)
            why = refusal("POST", self.path, body)
            if why:
                ledger.record({"tag": tag, "model": body.get("model"), "status": 403,
                               "refused": why, "cost_usd": 0.0})
                return self._reply(403, {"error": why})
            if not ledger.allows():
                return self._reply(429, {"error": f"dollar cap reached: {ledger.total:.4f} of "
                                                  f"{ledger.cap_usd} USD"})
            headers = {h: self.headers[h] for h in _FORWARD_HEADERS if self.headers.get(h)}
            headers.update({"x-api-key": key, "accept-encoding": "identity",
                            "content-length": str(len(raw))})
            conn_cls = (http.client.HTTPSConnection if target.scheme == "https"
                        else http.client.HTTPConnection)
            conn = conn_cls(target.netloc, timeout=None)
            try:
                conn.request("POST", self.path, body=raw, headers=headers)
                resp = conn.getresponse()
            except OSError as e:
                ledger.record({"tag": tag, "model": body.get("model"), "status": "error",
                               "error": f"{type(e).__name__}: {e}", "cost_usd": 0.0})
                return self._reply(502, {"error": f"upstream unreachable: {type(e).__name__}"})
            # If the box hangs up, keep reading the reply to the end: it is billed either way.
            # If the upstream breaks off, bill an upper bound: what was billed is then unknown.
            box_listening = True
            interrupted = False
            seen = bytearray()
            try:
                try:
                    self.send_response(resp.status)
                    for name, value in resp.getheaders():
                        if name.lower() not in ("connection", "transfer-encoding", "content-length",
                                                "keep-alive"):
                            self.send_header(name, value)
                    self.end_headers()
                except OSError:
                    box_listening = False
                while chunk := resp.read1(65536):
                    seen += chunk
                    if box_listening:
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except OSError:
                            box_listening = False
            except (http.client.HTTPException, OSError):
                interrupted = True
            finally:
                conn.close()
            text = seen.decode("utf-8", "replace")
            reply_model = None
            if "text/event-stream" in (resp.getheader("content-type") or ""):
                usage = _usage_from_sse(text)
                stop = usage.pop("_stop_reason", None)
                reply_model = usage.pop("_model", None)
            else:
                try:
                    reply = json.loads(text)
                    usage, stop = reply.get("usage", {}) or {}, reply.get("stop_reason")
                    reply_model = reply.get("model")
                except (json.JSONDecodeError, AttributeError):
                    usage, stop = {}, None
            # Bill the model that answered; count_tokens is free.
            model = reply_model if reply_model in PRICES else body["model"]
            if urllib.parse.urlsplit(self.path).path in FREE_PATHS:
                usage = {}
            billed = usage
            if interrupted:
                # Upper bound: every input token (a token is at least one byte of the request)
                # and the full max_tokens of output.
                billed = {**usage,
                          "input_tokens": usage.get("input_tokens") or len(raw),
                          "output_tokens": max(usage.get("output_tokens", 0),
                                               int(body.get("max_tokens") or 0))}
            row = {"tag": tag, "model": model, "status": resp.status,
                   "stream": bool(body.get("stream")), "request": _asked(body),
                   "stop_reason": stop, "usage": usage, "cost_usd": cost_usd(model, billed)}
            if interrupted:
                row.update(interrupted=True, cost_upper_bound=True)
            if resp.status >= 400:
                row["error"] = text[:1000]
            if not box_listening:
                row["box_hung_up"] = True
            ledger.record(row)

    if os.path.exists(socket_path):
        os.unlink(socket_path)
    server = _Server(socket_path, Handler)
    os.chmod(socket_path, 0o600)
    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--key-file", required=True, type=Path)
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--cap-usd", required=True, type=float)
    ap.add_argument("--upstream", default=UPSTREAM)
    a = ap.parse_args(argv)
    key = a.key_file.read_text().strip()
    server = make_server(a.socket, key=key, ledger=Ledger(a.ledger, a.cap_usd), upstream=a.upstream)
    print(f"[proxy] listening on {a.socket}; cap {a.cap_usd} USD", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
