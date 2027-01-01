"""Host-side API proxy for the agent box (#91).

The box runs with no network. Its only way out is this proxy, reached through a unix socket bound
into the box. The proxy:

- holds the API key; the box never sees it, and the key it sends is dropped;
- forwards only ``POST /v1/messages`` (and the free count_tokens), to that exact path, with the
  body it checked, serialised again (duplicate keys and NaN are refused);
- lets through only known request fields, beta headers, content blocks (base64 images only) and
  custom tools, so the model cannot fetch data the box does not hold and every request has a price;
- reserves an upper-bound charge before each paid request and settles it when the reply ends
  (``Ledger``), so the record never shows less than was spent, even if the proxy is killed; a reply
  that is incomplete (broken off, short of its length, a stream without message_stop, a malformed
  event) or whose usage it cannot price is billed at the upper bound;
- admits a request only if spend, open reservations included, plus its bound stays within the
  dollar cap; a request that would fit once replies in flight settle waits for them;
- stops the run after a few usage-limit refusals from the API in a row: the box would otherwise
  fail through its work at many requests a second, which can hold a shared limit on;
- logs, per request, the fields that decide cost and behaviour (max_tokens, temperature,
  thinking, effort, output format, field names, beta header) and the reply's stop reason;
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
import math
import os
import signal
import socketserver
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

UPSTREAM = "https://api.anthropic.com"
TAG_HEADER = "x-mevolve-tag"

# Dollars per million tokens, from Anthropic's price list (platform.claude.com/docs/en/about-claude/
# pricing), read 2026-12-30: the 5.6 models cost the same as the 5.5 ones. Cache writes: 1.25x input
# for the 5-minute cache, 2x for the 1-hour cache. Check before a large run. One rate card per
# model: Haiku 5.5 is left out, since its prompts above 100K tokens cost 5x.
_OPUS = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00, "cache_write_1h": 8.00}
_SONNET = {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50, "cache_write_1h": 4.00}
PRICES = {"claude-opus-5-6": _OPUS, "claude-opus-5-5": _OPUS,
          "claude-sonnet-5-6": _SONNET, "claude-sonnet-5-5": _SONNET}
GEO_FACTOR = {"global": 1.0, "us": 1.1}        # US-only inference costs 1.1x
PATH = "/v1/messages"
FREE_PATHS = ("/v1/messages/count_tokens",)   # allowed and never billed
BETA_QUERY = "?beta=true"                     # the SDK's beta client adds it; the one query allowed
IMAGE_TOKEN_BOUND = 10_000                    # an image costs tokens by its size, not its bytes
MAX_REQUEST_BYTES = 32 * 1024 * 1024         # the Messages API's own request size limit
MAX_HANDLERS = 64                             # open connections from the box; the rest get 503
UPLOAD_TIMEOUT_S = 60                         # to send a request
DOWNSTREAM_TIMEOUT_S = 300                    # a box that reads nothing this long has hung up
USAGE_LIMIT_STOP_AFTER = 3                    # usage-limit refusals in a row that end the run

# What may pass, rather than what may not: anything new to the API is refused until priced here.
_FORWARD_HEADERS = ("anthropic-version", "anthropic-beta", "content-type", "accept")
_BETAS = {"structured-outputs-2025-11-13"}    # litellm adds it to requests with an output format
_KEYS = {"model", "messages", "system", "max_tokens", "metadata", "stop_sequences", "stream",
         "temperature", "top_p", "top_k", "tools", "tool_choice", "thinking", "output_config",
         "output_format"}
_SUBKEYS = {"output_config": {"effort", "format"}, "metadata": {"user_id"}}
_NUMBER = (int, float)
_TYPES = {"model": str, "max_tokens": int, "stream": bool, "thinking": dict, "tool_choice": dict,
          "output_format": dict, "temperature": _NUMBER, "top_p": _NUMBER, "top_k": int,
          "stop_sequences": list}                 # the JSON type each field must have
_BLOCKS = {"text", "image", "tool_use", "tool_result", "thinking", "redacted_thinking"}
_RESULT_BLOCKS = {"text", "image"}
_TOOL_TYPES = (None, "custom")                # no Anthropic-defined or server-side tools
# The usage fields a reply may carry for the proxy to price it; anything else bills the upper bound.
_USAGE = {"input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
          "cache_creation", "output_tokens_details", "service_tier", "inference_geo", "speed"}
_COUNTS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
_SPLIT = {"ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"}


def usage_limited(status: int, text: str) -> bool:
    """Whether an API reply refuses for the account's usage limit (not a per-minute rate limit)."""
    return status >= 400 and "usage limit" in text.lower()


class CapRefused(Exception):
    """A paid request the cap cannot take: it could never fit, or not within the wait."""


def parse(raw: bytes):
    """The request body as JSON, refusing duplicate keys and NaN or Infinity: what the proxy checks
    must be what goes upstream."""
    def pairs(items):
        if len({k for k, _ in items}) != len(items):
            raise ValueError("duplicate keys")
        return dict(items)

    def constant(name):
        raise ValueError(f"{name} is not JSON")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def wire(body: dict) -> bytes:
    """The bytes the proxy sends upstream: the checked body, serialised again."""
    return json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _asked(body: dict) -> dict:
    """The request fields that decide cost and behaviour, for the ledger."""
    oc = body.get("output_config") or {}
    asked = {"max_tokens": body.get("max_tokens"), "temperature": body.get("temperature"),
             "thinking": body.get("thinking"), "effort": oc.get("effort"),
             "format": (oc.get("format") or body.get("output_format") or {}).get("type")}
    return {k: v for k, v in asked.items() if v is not None}


def _content_refusal(content, allowed=_BLOCKS) -> str | None:
    """Why message content is refused: a block type outside ``allowed``, or an image that the API
    would fetch (url) or read from uploads (file). Tool inputs are the model's own JSON, not read."""
    if isinstance(content, str):
        return None
    if not isinstance(content, list):
        return "message content must be text or a list of blocks"
    for block in content:
        kind = block.get("type") if isinstance(block, dict) else None
        if not isinstance(kind, str) or kind not in allowed:
            return f"content block type {kind!r} is not allowed in the box"
        if kind == "image" and not (isinstance(block.get("source"), dict)
                                    and block["source"].get("type") == "base64"):
            return "only base64 image sources are allowed in the box"
        if kind == "tool_result" and (why := _content_refusal(block.get("content", ""), _RESULT_BLOCKS)):
            return why
    return None


def shape(body, beta: str | None) -> dict:
    """What a request is made of, without its content: top-level fields, beta values and content-block
    types (messages, tool results, system). A refused request is recorded with it, so one run of a
    new client shows everything it would need allowed."""
    blocks: set[str] = set()

    def walk(content):
        for b in content if isinstance(content, list) else []:
            if isinstance(b, dict) and isinstance(b.get("type"), str):
                blocks.add(b["type"])
                if b["type"] == "tool_result":
                    walk(b.get("content"))
    if isinstance(body, dict):
        messages = body.get("messages")
        for m in messages if isinstance(messages, list) else []:
            if isinstance(m, dict):
                walk(m.get("content"))
        walk(body.get("system"))
    return {"fields": sorted(body) if isinstance(body, dict) else None,
            "beta": [b.strip() for b in (beta or "").split(",") if b.strip()],
            "blocks": sorted(blocks)}


def refusal(method: str, path: str, body, beta: str | None = None) -> str | None:
    """Return why the request is refused, or None when it may go upstream."""
    if method != "POST" or path.removesuffix(BETA_QUERY) not in (PATH,) + FREE_PATHS:
        return f"only POST {PATH} (and count_tokens) is allowed, not {method} {path}"
    if not isinstance(body, dict):
        return "the body must be a JSON object"
    if extra := sorted(set(body) - _KEYS):
        return f"request fields {extra} are not allowed in the box"
    for key, kind in _TYPES.items():
        if key in body and (not isinstance(body[key], kind)
                            or (isinstance(body[key], bool) and kind is not bool)):
            return f"'{key}' has the wrong type"
    needs_max = path.removesuffix(BETA_QUERY) == PATH or "max_tokens" in body
    if needs_max and not (isinstance(body.get("max_tokens"), int) and body["max_tokens"] >= 1):
        return "'max_tokens' must be a whole number of at least 1"     # count_tokens takes none
    if not all(isinstance(x, str) for x in body.get("stop_sequences", [])):
        return "'stop_sequences' must be text"
    oc = body.get("output_config", {})
    if isinstance(oc, dict) and not (isinstance(oc.get("format", {}), dict)
                                     and isinstance(oc.get("effort", ""), str)):
        return "'output_config' has a field of the wrong type"
    for key, sub in _SUBKEYS.items():
        if key in body and not (isinstance(body[key], dict) and set(body[key]) <= sub):
            return f"'{key}' may hold only {sorted(sub)} in the box"
    for b in (x.strip() for x in (beta or "").split(",")):
        if b and b not in _BETAS:
            return f"beta '{b}' is not allowed in the box"
    tools = body.get("tools") or []
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        return "tools must be a list of tool definitions"
    for tool in tools:
        if tool.get("type") not in _TOOL_TYPES:
            return f"tool type '{tool.get('type')}' is not allowed in the box; only custom tools are"
    messages = body.get("messages") or []
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return "messages must be a list of messages"
    for m in messages:
        if not isinstance(m.get("role"), str):
            return "each message needs a role"
        if why := _content_refusal(m.get("content", "")):
            return why
    if "system" in body and (why := _content_refusal(body["system"], {"text"})):
        return f"system: {why}"
    if body.get("model") not in PRICES:
        return f"model '{body.get('model')}' has no price, so the cap could not count it"
    return None


def _count(usage, key: str) -> int:
    v = usage.get(key, 0) if isinstance(usage, dict) else 0
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


def priceable(usage) -> bool:
    """Whether the proxy can price this reply's usage exactly: only known fields, whole counts,
    an output count, a cache-write split that adds up, and standard tier and speed."""
    if not (isinstance(usage, dict) and set(usage) <= _USAGE):
        return False
    if not all(isinstance(usage.get(k), int) and not isinstance(usage.get(k), bool)
               for k in ("input_tokens", "output_tokens")):
        return False
    if any(k in usage and _count(usage, k) != usage[k] for k in _COUNTS):
        return False
    split = usage.get("cache_creation", {})
    if not (isinstance(split, dict) and set(split) <= _SPLIT
            and all(_count(split, k) == v for k, v in split.items())):
        return False
    if split and sum(split.values()) != usage.get("cache_creation_input_tokens", 0):
        return False                      # a split that does not add up to the cache writes
    return (usage.get("service_tier", "standard") == "standard"
            and usage.get("speed", "standard") == "standard"
            and usage.get("inference_geo", "global") in GEO_FACTOR)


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
            + usage.get("cache_read_input_tokens", 0) * p["cache_read"]
            + writes) / 1e6 * GEO_FACTOR[usage.get("inference_geo", "global")]


def _images(body: dict) -> int:
    """How many image blocks the messages hold, in their content and in tool results' content.
    Tool inputs are the model's own JSON, already counted as bytes."""
    def count(content) -> int:
        if not isinstance(content, list):
            return 0
        return sum((b.get("type") == "image") + (count(b.get("content")) if b.get("type") == "tool_result" else 0)
                   for b in content if isinstance(b, dict))
    return sum(count(m.get("content")) for m in body.get("messages") or [] if isinstance(m, dict))


def upper_bound_usd(body: dict, sent: bytes, usage=None, model: str | None = None) -> float:
    """The most a request can cost: every byte sent as an input token at the dearest input rate (a
    1-hour cache write; a token is at least one byte) plus IMAGE_TOKEN_BOUND per image, or the
    reported prompt if larger; the full max_tokens of output, or the reported output if larger;
    with US-only inference. Priced as ``model`` when the answering model is known, else at the
    dearest priced model's rates, since the reply's model is known only once it arrives."""
    p = PRICES[model] if model else {k: max(r[k] for r in PRICES.values()) for k in PRICES[body["model"]]}
    prompt = max(len(sent) + IMAGE_TOKEN_BOUND * _images(body),
                 sum(_count(usage, k) for k in _COUNTS if k != "output_tokens"))
    output = max(int(body.get("max_tokens") or 0), _count(usage, "output_tokens"))
    rate_in = max(p["input"], p["cache_write"], p["cache_write_1h"])
    return (prompt * rate_in + output * p["output"]) / 1e6 * max(GEO_FACTOR.values())


class Ledger:
    """Append-only record of every request, and the run's dollar cap.

    A paid request is **reserved** before it goes upstream, at an upper bound, and **settled** when
    its reply ends: the settle row carries the difference (``cost_usd``) and the real charge
    (``actual_usd``). ``total`` is the sum of every row, so it never shows less than was spent: a
    reservation the proxy did not live to settle stays in it, also after a restart (the file is
    re-read). A request is admitted only if ``total``, open reservations included, plus its own
    bound stays within the cap, so spend never passes the cap. When only replies in flight stand in
    the way, it waits for them to settle; when even settled spend leaves no room, it is refused.
    """

    def __init__(self, path: Path, cap_usd: float, stop_file: Path | None = None):
        self.path = Path(path)
        self.stop_file = Path(stop_file) if stop_file else None   # marked when the cap is spent
        self.cap_usd = float(cap_usd)
        if not math.isfinite(self.cap_usd) or self.cap_usd < 0:   # NaN would compare False: no cap
            raise ValueError(f"the dollar cap must be a finite amount of 0 or more, not {cap_usd!r}")
        self._lock = threading.Condition()
        self._open: dict[str, float] = {}
        self.limited_in_row = 0
        self.stopped: str | None = None                   # why the run was stopped, if it was
        self.total = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.total += json.loads(line).get("cost_usd", 0.0)

    def _write(self, row: dict) -> None:
        self.total += row.get("cost_usd", 0.0)
        with self.path.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row,
                                "total_usd": round(self.total, 6)}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def record(self, row: dict) -> None:
        with self._lock:
            self._write(row)

    def reserve(self, row: dict, upper_usd: float, wait_s: float = 300.0) -> str:
        """Record an upper-bound charge before a paid request goes upstream; return its id. Raise
        ``CapRefused`` if it cannot fit within the cap, now or after ``wait_s`` seconds."""
        deadline = time.monotonic() + wait_s
        with self._lock:
            while self.total + upper_usd > self.cap_usd:
                if self.total - sum(self._open.values()) + upper_usd > self.cap_usd:
                    if self.stop_file:            # no request of this size can ever fit: the run is over
                        self.stop_file.touch()
                    raise CapRefused(f"dollar cap reached: {self.total:.4f} of {self.cap_usd} USD spent "
                                     f"or reserved, and this request may cost up to {upper_usd:.4f}")
                if (left := deadline - time.monotonic()) <= 0:
                    raise CapRefused("cap busy: replies in flight hold the rest of the cap; retry")
                self._lock.wait(left)
            rid = uuid.uuid4().hex
            self._write({"kind": "reserve", "id": rid, **row, "cost_usd": upper_usd})
            self._open[rid] = upper_usd
            return rid

    def note_reply(self, status: int, text: str) -> None:
        """Count usage-limit refusals in a row; after ``USAGE_LIMIT_STOP_AFTER`` of them, stop the
        run (mark the stop file; later requests are refused here). A successful reply resets it."""
        with self._lock:
            if usage_limited(status, text):
                self.limited_in_row += 1
                if self.limited_in_row >= USAGE_LIMIT_STOP_AFTER and not self.stopped:
                    self.stopped = f"{self.limited_in_row} usage-limit refusals from the API in a row"
                    if self.stop_file:
                        self.stop_file.touch()
            elif status == 200:
                self.limited_in_row = 0

    def settle(self, rid: str, row: dict, actual_usd: float) -> None:
        """Replace a reservation by the real charge, and wake requests waiting for room."""
        with self._lock:
            upper = self._open.pop(rid)
            self._write({"kind": "settle", "id": rid, **row, "actual_usd": actual_usd,
                         "cost_usd": actual_usd - upper})
            self._lock.notify_all()


def _usage_from_sse(text: str) -> dict:
    """Usage of a streamed answer: input counts from message_start, output from message_delta.
    The stop reason, from message_delta, is returned under ``_stop_reason``; ``_complete`` says
    whether the stream reached message_stop with no error and no malformed event. Lines end at LF
    (an event stream's CR LF or LF), never at other Unicode line breaks inside the data."""
    usage: dict = {"_complete": False}
    bad = False
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:])
            kind = event["type"]
            if kind == "message_start":
                msg = event["message"]
                # its output count is provisional: only message_delta's is final
                usage.update({k: v for k, v in msg.get("usage", {}).items() if k != "output_tokens"})
                if msg.get("model"):
                    usage["_model"] = msg["model"]
            elif kind == "message_delta":
                usage.update(event.get("usage", {}))
                if (event.get("delta") or {}).get("stop_reason"):
                    usage["_stop_reason"] = event["delta"]["stop_reason"]
            elif kind == "message_stop":
                usage["_complete"] = not bad
            elif kind == "error":
                bad = True
        except (ValueError, KeyError, TypeError, AttributeError):
            bad = True                    # a line the proxy cannot read: the count may be wrong
        if bad:
            usage["_complete"] = False
    return usage


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """One thread per connection, at most MAX_HANDLERS at once: the box cannot exhaust the host's
    threads by opening connections it never finishes."""
    daemon_threads = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._slots = threading.BoundedSemaphore(MAX_HANDLERS)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            if getattr(self, "ledger", None):
                self.ledger.record({"status": 503, "refused": "too many open connections", "cost_usd": 0.0})
            try:
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def make_server(socket_path: str, *, key: str, ledger: Ledger, upstream: str = UPSTREAM) -> _Server:
    """A threaded HTTP server on ``socket_path`` (mode 600) that forwards to ``upstream``."""
    target = urllib.parse.urlsplit(upstream)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"   # close-delimited bodies: a stream needs no length
        timeout = UPLOAD_TIMEOUT_S        # for the request line, headers and body only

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
                self._reply(200, {"ok": True, "spent_or_reserved_usd": round(ledger.total, 6),
                                  "cap_usd": ledger.cap_usd})
            else:
                ledger.record({"status": 403, "refused": f"GET {self.path}", "cost_usd": 0.0})
                self._reply(403, {"error": f"only POST {PATH} is allowed, not GET {self.path}"})

        def _refuse_method(self):
            ledger.record({"status": 405, "refused": f"{self.command} {self.path}", "cost_usd": 0.0})
            self.send_response(405)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = _refuse_method

        def send_error(self, code, message=None, explain=None):
            # the HTTP server's own refusals (an unknown method, a malformed request line or header)
            ledger.record({"status": code, "refused": f"{getattr(self, 'command', None)} "
                           f"{getattr(self, 'path', None)}: {message or ''}", "cost_usd": 0.0})
            super().send_error(code, message, explain)

        def do_POST(self):
            tag = self.headers.get(TAG_HEADER)
            length = self.headers.get("Content-Length") or "0"
            if not length.isdigit():
                ledger.record({"tag": tag, "status": 400, "refused": "bad Content-Length", "cost_usd": 0.0})
                return self._reply(400, {"error": "Content-Length must be a whole number of bytes"})
            if int(length) > MAX_REQUEST_BYTES:
                ledger.record({"tag": tag, "status": 413, "refused": f"{length} bytes", "cost_usd": 0.0})
                return self._reply(413, {"error": f"requests are limited to {MAX_REQUEST_BYTES} bytes"})
            try:
                raw = self.rfile.read(int(length))
            except TimeoutError:
                ledger.record({"tag": tag, "status": 408, "refused": "upload timed out", "cost_usd": 0.0})
                return self._reply(408, {"error": f"the request did not arrive within {UPLOAD_TIMEOUT_S} s"})
            if len(raw) < int(length):        # the box hung up mid-body
                ledger.record({"tag": tag, "status": 400, "refused": "short body", "cost_usd": 0.0})
                return self._reply(400, {"error": "the body is shorter than its Content-Length"})
            # The reply may stream for as long as the API takes (upstream reads have no limit), but a
            # box that stops reading is treated as hung up: the reply is then drained and settled.
            self.connection.settimeout(DOWNSTREAM_TIMEOUT_S)
            try:
                body = parse(raw or b"{}")
            except ValueError as e:
                ledger.record({"tag": tag, "status": 400, "refused": f"body: {e}", "cost_usd": 0.0})
                return self._reply(400, {"error": f"body is not plain JSON: {e}"})
            beta = self.headers.get("anthropic-beta")
            try:
                why = refusal("POST", self.path, body, beta=beta)
                if not why:
                    sent, bound, asked = wire(body), upper_bound_usd(body, wire(body)), _asked(body)
            except Exception as e:            # a body the checks did not foresee: refuse, on record
                ledger.record({"tag": tag, "status": 400, "refused": f"{type(e).__name__}: {e}",
                               "cost_usd": 0.0})
                return self._reply(400, {"error": f"malformed request: {type(e).__name__}"})
            if why:
                ledger.record({"tag": tag, "model": body.get("model") if isinstance(body, dict) else None,
                               "status": 403, "refused": why, **shape(body, beta), "cost_usd": 0.0})
                return self._reply(403, {"error": why})
            path = self.path                  # exactly one of the allowed paths: nothing else goes on
            headers = {h: self.headers[h] for h in _FORWARD_HEADERS if self.headers.get(h)}
            headers.update({"x-api-key": key, "accept-encoding": "identity",
                            "content-length": str(len(sent))})
            free = path.removesuffix(BETA_QUERY) in FREE_PATHS
            base = {"tag": tag, "model": body.get("model"), "path": path,
                    "stream": bool(body.get("stream")), "request": asked,
                    "fields": sorted(body), "beta": beta,
                    "version": self.headers.get("anthropic-version")}
            if ledger.stopped:                # never call the API again once it refused for its limit
                ledger.record({**base, "status": 429, "refused": f"run stopped: {ledger.stopped}",
                               "cost_usd": 0.0})
                return self._reply(429, {"error": f"run stopped: {ledger.stopped}"})
            rid = None
            if not free:
                try:
                    rid = ledger.reserve(base, bound)
                except CapRefused as e:
                    ledger.record({**base, "status": 429, "refused": str(e), "cost_usd": 0.0})
                    return self._reply(429, {"error": str(e)})
            closed = False

            def close(row: dict, actual: float) -> None:
                nonlocal closed
                closed = True
                if rid is None:
                    ledger.record({**base, **row, "cost_usd": 0.0})
                else:
                    ledger.settle(rid, {**base, **row}, actual)

            try:
                self._forward(path, sent, headers, body, free, close)
            finally:
                if not closed:                # an error the proxy did not foresee: bill the bound
                    close({"status": "error", "interrupted": True, "cost_upper_bound": True,
                           "error": "proxy error"}, 0.0 if free else bound)

        def _forward(self, path, sent, headers, body, free, close):
            conn_cls = (http.client.HTTPSConnection if target.scheme == "https"
                        else http.client.HTTPConnection)
            conn = conn_cls(target.netloc, timeout=None)
            try:
                conn.connect()
            except OSError as e:          # never connected: nothing sent, nothing billed
                conn.close()
                close({"status": "error", "error": f"{type(e).__name__}: {e}"}, 0.0)
                return self._reply(502, {"error": f"upstream unreachable: {type(e).__name__}"})
            try:
                conn.request("POST", path, body=sent, headers=headers)
            except OSError as e:          # connected: a failed send may still have reached the API
                conn.close()
                close({"status": "error", "interrupted": True, "cost_upper_bound": True,
                       "error": f"{type(e).__name__}: {e}"}, 0.0 if free else upper_bound_usd(body, sent))
                return self._reply(502, {"error": f"upstream broke off while sending: {type(e).__name__}"})
            try:
                resp = conn.getresponse()
            except (http.client.HTTPException, OSError) as e:   # sent, no reply: maybe billed
                conn.close()
                close({"status": "error", "interrupted": True, "cost_upper_bound": True,
                       "error": f"{type(e).__name__}: {e}"},
                      0.0 if free else upper_bound_usd(body, sent))       # no reply: dearest rates
                return self._reply(502, {"error": f"upstream broke off: {type(e).__name__}"})
            # If the box hangs up, keep reading the reply to the end: it is billed either way.
            # If the reply is incomplete in any way, bill the upper bound.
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
                if resp.length:           # a Content-Length reply that ended early
                    interrupted = True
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
                if not usage.pop("_complete") and resp.status == 200:
                    interrupted = True    # no message_stop, an error event, or a malformed event
            else:
                try:
                    reply = json.loads(text)
                    usage, stop = reply.get("usage", {}) or {}, reply.get("stop_reason")
                    reply_model = reply.get("model")
                except (ValueError, AttributeError):
                    usage, stop = {}, None
                    if resp.status == 200:
                        interrupted = True
            model = reply_model if reply_model in PRICES else body["model"]
            row = {"model": reply_model or body["model"], "status": resp.status, "stop_reason": stop,
                   "usage": usage}
            # a reply must name a priced model: otherwise the proxy cannot know its rates
            unpriced = resp.status == 200 and (not priceable(usage) or reply_model not in PRICES)
            if interrupted:
                row.update(interrupted=True)
            if interrupted or unpriced:
                row.update(cost_upper_bound=True)
            if unpriced:
                row["unpriced_usage"] = True
            if resp.status >= 400:
                row["error"] = text[:1000]
            if not box_listening:
                row["box_hung_up"] = True
            if free:
                actual = 0.0
            elif interrupted or unpriced:
                actual = upper_bound_usd(body, sent, usage, reply_model if reply_model in PRICES else None)
            else:
                actual = cost_usd(model, usage)
            close(row, actual)
            ledger.note_reply(resp.status, text)

    if os.path.exists(socket_path):
        os.unlink(socket_path)
    server = _Server(socket_path, Handler)
    server.ledger = ledger
    os.chmod(socket_path, 0o600)
    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--key-file", required=True, type=Path)
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--cap-usd", required=True, type=float)
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--stop-file", type=Path, help="marked when the cap is spent or the API keeps refusing for its usage "
                    "limit; the job then stops the box")
    a = ap.parse_args(argv)
    key = a.key_file.read_text().strip()
    server = make_server(a.socket, key=key, ledger=Ledger(a.ledger, a.cap_usd, a.stop_file), upstream=a.upstream)
    # On SIGTERM stop taking requests; a reply still in flight keeps its reservation in the ledger.
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    print(f"[proxy] listening on {a.socket}; cap {a.cap_usd} USD", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
