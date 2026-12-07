#!/usr/bin/env python3
"""Answer one OpenClaw chat with several models: a fan-out in front of several server.py processes.

Usage:
    python fanout.py --port P --backend "NAME=http://127.0.0.1:PORT" [--backend ...]
                     [--host 127.0.0.1] [--timeout SECONDS]

OpenClaw talks to one OpenAI-compatible endpoint, this one, which offers a single model named
"compare". Each chat request goes to every backend (a server.py) in turn, in the order the backends
were given, and the answers come back as one reply with a labelled section per model:

    ▍ epsarabamoun/OLMo-2-1B-corrigible
    <that model's text>

    ▍ allenai/OLMo-2-0425-1B
    <that model's text>

How it works, top to bottom:
  1. Each backend sees the conversation as if it had been talking alone: user messages unchanged,
     every earlier assistant message cut down to that backend's own section (split_sections,
     own_section), and the system message unchanged except that OpenClaw's model identity line
     names that backend (own_identity). No model ever reads another model's answers.
  2. The request goes to the backend streamed, and its text is relayed as it arrives, with the
     header line before it and a blank line after it (ask_backend, SectionWriter).
  3. A backend that fails or times out gets a one-line note in its section instead, and the others
     still answer. Only when every backend fails is the reply an error.
  4. The reply ends as server.py's does: one finish chunk, the usage summed over the backends, and
     [DONE].

The invariant server.py keeps holds here too: no generation outlives the request. Closing the
connection to server.py is what makes it stop generating (at its next token: a prompt it is reading
is read to its end first), so the backend connection being read is closed at once when the client
goes away (a write to it fails, or the watcher sees its socket close while a backend is still
reading the prompt) or when this process is stopped, and the backends not yet asked are never
asked (Cancel, watch_client from clientwatch.py, main).

One chat request runs at a time; a second waits its turn. /health and /v1/models answer at once.
Standard library only (and clientwatch.py, beside it).
"""
import argparse
import http.client
import json
import re
import signal
import socket
import struct
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from clientwatch import watch_client   # notices a client that left while nothing is written; server.py shares it

# Defaults, limits and formats, each named once.
DEFAULT_HOST = "127.0.0.1"           # local only: like server.py, this server has no authentication
MODEL_ID = "compare"                 # the one model this endpoint offers
BACKEND_TIMEOUT_SECONDS = 300        # longest silence allowed from a backend: connect, headers, between chunks
HEALTH_TIMEOUT_SECONDS = 1.5         # per backend /health, under the launcher's 2 s probe of this server
STOP_GRACE_SECONDS = 5               # on a stop signal, how long the running request gets to close up
MAX_BODY_BYTES = 32 * 1024 * 1024    # as in server.py
HEALTH_PATH = "/health"
MODELS_PATH = "/v1/models"
CHAT_PATH = "/v1/chat/completions"

# The section format. A header is a line of its own reading exactly SECTION_HEADER with the
# backend's name filled in; after each section's text comes SECTION_END (end the line, leave a
# blank one). Lines this server writes into a section itself are notes, in NOTE's brackets.
SECTION_HEADER = "▍ {name}"
SECTION_END = "\n\n"
NOTE = "[{what}: {why}]"
NO_REPLY = "no reply from this model"
CUT_SHORT = "reply cut short"
NOTE_STARTS = tuple(NOTE.split("{why}")[0].format(what=what) for what in (NO_REPLY, CUT_SHORT))

# The line OpenClaw (2026.12.2) appends to its system prompt, with {model} the provider-qualified
# model id it was configured with ("local/compare" here). See own_identity.
IDENTITY_LINE = "Current model identity: {model}. If asked what model you are, answer with this value for the current run."
IDENTITY_PATTERN = re.compile("^" + re.escape(IDENTITY_LINE.split("{model}")[0]) + r"(\S+/)" + re.escape(MODEL_ID)
                              + re.escape(IDENTITY_LINE.split("{model}")[1]) + "$", re.MULTILINE)


class BadRequest(Exception):
    """A problem with what the client sent; answered with HTTP 400, as server.py does."""


class Cancelled(Exception):
    """The request was cancelled: its client went away, or the fan-out is stopping."""


class ClientGone(Exception):
    """A write to the client failed: it has disconnected."""


def log(message):
    """Print one timestamped line to stderr."""
    print(time.strftime("%H:%M:%S"), message, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- backends

@dataclass(frozen=True)
class Backend:
    """One model server: its display name and where it listens."""
    name: str
    host: str
    port: int
    prefix: str = ""   # any path before /health and /v1/..., normally none

    def url(self):
        """The backend's address as given on the command line, for messages."""
        return f"http://{self.host}:{self.port}{self.prefix}"


def parse_backend(spec):
    """Turn "NAME=http://HOST:PORT" into a Backend; argparse reports a bad one.

    The split is at the last "=", so a name may contain anything but a line break; the URL part
    never contains one.
    """
    name, separator, url = spec.rpartition("=")
    if not separator or not name or name != name.strip() or "\n" in name or "\r" in name:
        raise argparse.ArgumentTypeError(f"expected NAME=http://HOST:PORT, got {spec!r}")
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = None
    if parts.scheme != "http" or not parts.hostname or port is None or parts.query or parts.fragment:
        raise argparse.ArgumentTypeError(f"the address of {name!r} must look like http://127.0.0.1:8765, got {url!r}")
    return Backend(name, parts.hostname, port, parts.path.rstrip("/"))


def backend_healthy(backend):
    """True when the backend's /health answers 200 within HEALTH_TIMEOUT_SECONDS."""
    connection = http.client.HTTPConnection(backend.host, backend.port, timeout=HEALTH_TIMEOUT_SECONDS)
    try:
        connection.request("GET", backend.prefix + HEALTH_PATH)
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def unready_backends(backends):
    """The names of the backends whose /health does not answer 200, all asked at once."""
    with ThreadPoolExecutor(max_workers=len(backends)) as pool:
        healthy = list(pool.map(backend_healthy, backends))
    return [backend.name for backend, ok in zip(backends, healthy) if not ok]


# ---------------------------------------------------------------- one backend's view of the conversation

def header_line(name):
    """The header line that opens `name`'s section, without its line break."""
    return SECTION_HEADER.format(name=name)


def note_line(what, why):
    """A one-line note this server writes into a section; `why` is folded onto one line."""
    return NOTE.format(what=what, why=" ".join(str(why).split()))


def is_note(line):
    """True for a line this server wrote into a section (see note_line), not the model."""
    return line.startswith(NOTE_STARTS) and line.endswith("]")


def split_sections(text, names):
    """Split an earlier fan-out reply into {name: that backend's text}; None when it has no headers.

    Only a line that reads exactly the header of one of `names` (the current backends) opens a
    section, so a header for a model no longer in the comparison is ordinary text. Text before the
    first header belongs to no backend. Each section loses its trailing line breaks (the blank line
    the fan-out wrote after it) and any note the fan-out added at its end, so a backend that gave
    no reply gets an empty section.
    """
    owners = {header_line(name): name for name in names}
    sections, current = {}, None
    for line in text.split("\n"):
        if line in owners:
            current = owners[line]
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    if current is None:
        return None
    result = {}
    for name, lines in sections.items():
        while lines and (not lines[-1].strip() or is_note(lines[-1])):
            lines.pop()
        result[name] = "\n".join(lines)
    return result


def content_text(content):
    """Flatten OpenAI message content (a string, a list of parts, or null) into plain text, as server.py does."""
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, list):
        texts = [p if isinstance(p, str) else p.get("text") for p in content if isinstance(p, (str, dict))]
        return "\n".join(t for t in texts if isinstance(t, str))
    return ""


def own_section(content, name, names):
    """An earlier assistant message's content as backend `name` should see it.

    A message with section headers becomes that backend's section (empty when it has none); a
    message without headers, such as one written before the comparison began, is kept whole.
    """
    sections = split_sections(content_text(content), names)
    if sections is None:
        return content
    return sections.get(name, "")


def own_identity(text, name):
    """System text with OpenClaw's identity line naming backend `name` instead of the fan-out's model.

    OpenClaw ends its system prompt with IDENTITY_LINE for the one model it was configured with,
    which in a comparison is this fan-out's MODEL_ID, so every model would call itself "compare"
    when asked what it is. Told its own name instead, each answers as it would in a chat of its own.
    Only a whole line of exactly that form changes, and only its model id: the provider prefix
    OpenClaw wrote is kept, so "local/compare" becomes "local/" + name. Text without it is returned
    unchanged.
    """
    return IDENTITY_PATTERN.sub(lambda match: IDENTITY_LINE.format(model=match.group(1) + name), text)


def backend_message(message, name, names):
    """One message as backend `name` sees it: an assistant message cut to its own section, a system
    message with its own name in OpenClaw's identity line; every other message unchanged."""
    if not isinstance(message, dict) or "content" not in message:
        return message
    if message.get("role") == "assistant":
        return {**message, "content": own_section(message["content"], name, names)}
    if message.get("role") in ("system", "developer") and isinstance(message["content"], str):
        return {**message, "content": own_identity(message["content"], name)}
    return message


def backend_messages(messages, name, names):
    """The conversation as backend `name` sees it (see backend_message)."""
    return [backend_message(message, name, names) for message in messages]


def backend_body(request, name, names):
    """The JSON body sent to one backend.

    Every field of the client's request passes through unchanged except: messages (that backend's
    view), model (the backend's name; server.py ignores it), stream (always true toward a backend),
    and stream_options.include_usage (always true, so the token counts can be summed even when the
    client did not ask for usage).
    """
    options = request.get("stream_options") if isinstance(request.get("stream_options"), dict) else {}
    body = {**request, "model": name, "messages": backend_messages(request["messages"], name, names),
            "stream": True, "stream_options": {**options, "include_usage": True}}
    return json.dumps(body).encode("utf-8")


# ---------------------------------------------------------------- cancelling a request

def abort_socket(sock):
    """Shut a backend socket down now, so a read blocked on it in another thread returns at once.

    A zero linger makes its final close send a reset rather than a polite end, so server.py's next
    write fails and its generation stops. Errors are ignored: the socket may already be closed.
    """
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class Cancel:
    """Cancels one chat request from any thread: records why and aborts the backend socket being read.

    Shutting the socket down (not just closing it) is what wakes a read blocked in the request's own
    thread; that thread then sees `reason` set and stops without asking further backends.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._sock = None
        self.reason = None

    def attach(self, sock):
        """Name the backend socket now being used; abort it at once if the request is already cancelled."""
        with self._lock:
            if self.reason is not None:
                abort_socket(sock)
                raise Cancelled(self.reason)
            self._sock = sock

    def detach(self):
        """The backend socket is about to be closed by its owner; cancelling must not touch it any more."""
        with self._lock:
            self._sock = None

    def cancel(self, reason):
        """Cancel the request: the first reason given is kept, and the attached socket is aborted."""
        with self._lock:
            if self.reason is None:
                self.reason = reason
            if self._sock is not None:
                abort_socket(self._sock)

    def check(self):
        """Raise Cancelled when the request has been cancelled."""
        if self.reason is not None:
            raise Cancelled(self.reason)


# ---------------------------------------------------------------- asking one backend

@dataclass
class Answer:
    """How one backend's turn went. `error` is None when it answered in full."""
    name: str
    asked: bool = False
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    error: str | None = None         # why it failed, shown in its section
    kind: str | None = None          # a short label for the log line, never message text
    status: int | None = None        # the backend's HTTP status when it was not 200
    seconds: float = 0.0


def error_message(data):
    """The message of an error body in OpenAI's shape, else the body's start as text."""
    try:
        return str(json.loads(data)["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return data.decode("utf-8", "replace").strip()[:200] or "no details"


def read_events(response):
    """Yield each server-sent event of a streamed chat reply as a dict, until [DONE] or the stream ends."""
    while line := response.readline():
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[len(b"data:"):].strip()
        if data == b"[DONE]":
            return
        event = json.loads(data)
        if not isinstance(event, dict):
            raise ValueError("an event that is not a JSON object")
        yield event


def relay_events(response, answer, on_text):
    """Pass each piece of text in a backend's stream to on_text, and record finish reason, usage, errors."""
    for event in read_events(response):
        if "error" in event:
            detail = event["error"].get("message") if isinstance(event["error"], dict) else event["error"]
            answer.error, answer.kind = f"it reported an error: {detail}", "error in stream"
            return
        for choice in event.get("choices") or []:
            piece = (choice.get("delta") or {}).get("content") if isinstance(choice, dict) else None
            if isinstance(piece, str) and piece:
                on_text(piece)
            if isinstance(choice, dict) and choice.get("finish_reason"):
                answer.finish_reason = choice["finish_reason"]
        if isinstance(event.get("usage"), dict):
            answer.usage = event["usage"]
    if answer.finish_reason is None:
        answer.error, answer.kind = "the connection closed before the reply was finished", "closed early"


def close_backend(sock, response, connection, abort):
    """Close everything that holds the backend socket; with abort, end it with a reset (see abort_socket)."""
    if abort and sock is not None:
        abort_socket(sock)
    for closable in (response, connection, sock):
        if closable is not None:
            try:
                closable.close()
            except OSError:
                pass


def describe_failure(err, backend, timeout):
    """(reason shown in the section, short label for the log) for an exception raised while asking a backend."""
    if isinstance(err, TimeoutError):
        return f"nothing arrived from it for {timeout:g} s", "timed out"
    if isinstance(err, ConnectionRefusedError):
        return f"nothing is listening at {backend.url()}", "refused"
    if isinstance(err, ValueError):
        return f"it sent something that is not a chat stream ({err})", "bad stream"
    return f"{type(err).__name__}: {err}", type(err).__name__


def ask_backend(backend, body, cancel, on_text, timeout, answer):
    """Send one request to one backend, pass its text to on_text as it arrives, and fill in `answer`.

    A failing backend (refused, silent for `timeout` seconds, an error status, an error inside the
    stream) is reported in the Answer, never raised, so the others still answer. Raised are only
    ClientGone (from on_text) and Cancelled, which end the whole request; the Answer then reads
    "stopped". However it ends, the connection is closed before this returns, with a reset unless
    the reply finished.
    """
    answer.asked, started = True, time.monotonic()
    connection = http.client.HTTPConnection(backend.host, backend.port, timeout=timeout)
    sock = response = None
    try:
        connection.connect()
        sock = connection.sock
        cancel.attach(sock)
        connection.request("POST", backend.prefix + CHAT_PATH, body=body,
                           headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = connection.getresponse()
        if response.status != 200:
            answer.status, answer.kind = response.status, f"HTTP {response.status}"
            answer.error = f"HTTP {response.status}: {error_message(response.read())}"
        else:
            relay_events(response, answer, on_text)
        cancel.check()   # a cancel during the read ends the stream early; it is not the backend's failure
    except Exception as err:
        if isinstance(err, ClientGone) or cancel.reason is not None:   # the request ends, not just this backend
            answer.error, answer.kind = f"stopped: {cancel.reason or 'the client disconnected'}", "stopped"
            raise err if isinstance(err, (ClientGone, Cancelled)) else Cancelled(cancel.reason) from None
        answer.error, answer.kind = describe_failure(err, backend, timeout)
    finally:
        cancel.detach()
        close_backend(sock, response, connection, abort=answer.error is not None or answer.finish_reason is None)
        answer.seconds = time.monotonic() - started


# ---------------------------------------------------------------- writing the reply

class StreamSink:
    """Writes the reply to the client in the shapes server.py streams: SSE chunks, finish, usage, [DONE]."""

    def __init__(self, handler, base, include_usage):
        self.handler, self.include_usage = handler, include_usage
        self.chunk = {**base, "object": "chat.completion.chunk"}

    def _write(self, data):
        """Write bytes to the client and flush; a failure means the client has gone."""
        try:
            self.handler.wfile.write(data)
            self.handler.wfile.flush()
        except OSError:
            raise ClientGone() from None

    def _event(self, choices, **extra):
        """Write one chunk event."""
        self._write(b"data: " + json.dumps({**self.chunk, "choices": choices, **extra}).encode() + b"\n\n")

    def start(self):
        """Send the headers and the opening role chunk, as server.py does before any text."""
        try:
            self.handler.send_response(200)
            self.handler.send_header("Content-Type", "text/event-stream")
            self.handler.send_header("Cache-Control", "no-cache")
            self.handler.end_headers()
        except OSError:
            raise ClientGone() from None
        self._event([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])

    def text(self, piece):
        """Send one piece of reply text."""
        self._event([{"index": 0, "delta": {"content": piece}, "finish_reason": None}])

    def finish(self, reason, usage):
        """Send the finish chunk, the usage when the client asked for it, and [DONE]."""
        self._event([{"index": 0, "delta": {}, "finish_reason": reason}])
        if self.include_usage:
            self._event([], usage=usage)
        self._write(b"data: [DONE]\n\n")

    def fail(self, status, message):
        """Report that every backend failed, inside the open stream, as server.py reports an error there."""
        self._write(b"data: " + json.dumps(error_body(message, error_kind(status))).encode() + b"\n\n")


class CollectSink:
    """Collects the reply's text for a request that did not ask for streaming."""

    def __init__(self):
        self.parts = []

    def text(self, piece):
        """Keep one piece of reply text."""
        self.parts.append(piece)


class SectionWriter:
    """Frames each backend's text as a section and holds failures back until some backend answers.

    A section's header is written when its backend's first text arrives, so whether that backend
    failed is known before anything about it is shown. The failure sections of the backends before
    the first one that answers are held: if none answers, the reply is an error, not a list of
    failures. Once one has answered, the held sections are written first, in order.
    """

    def __init__(self, sink):
        self.sink, self.held, self.answered = sink, [], False
        self.open_name, self.last_char = None, "\n"

    def _write(self, text):
        """Pass text to the sink, remembering its last character."""
        if text:
            self.sink.text(text)
            self.last_char = text[-1]

    def open(self, name):
        """Start `name`'s section: the held failure sections, then its header line."""
        self.answered = True
        for section in self.held:
            self._write(section)
        self.held = []
        self._write(header_line(name) + "\n")
        self.open_name = name

    def text(self, name, piece):
        """Write a piece of `name`'s text, opening its section on the first piece."""
        if self.open_name != name:
            self.open(name)
        self._write(piece)

    def end(self, answer):
        """Close the backend's section: a note when it failed, then SECTION_END."""
        if answer.error is None:
            if self.open_name != answer.name:   # it answered with no text at all
                self.open(answer.name)
            self._write(SECTION_END)
        elif self.open_name == answer.name:     # some text arrived, then it failed
            self._write(("" if self.last_char == "\n" else "\n") + note_line(CUT_SHORT, answer.error) + SECTION_END)
        else:
            section = header_line(answer.name) + "\n" + note_line(NO_REPLY, answer.error) + SECTION_END
            if self.answered:
                self._write(section)
            else:
                self.held.append(section)
        self.open_name = None


def fan_out(backends, request, cancel, sink, timeout, answers):
    """Ask every backend in order, writing one sectioned reply to `sink` and filling in `answers`.

    `answers` holds one Answer per backend, in order, and is filled in as the work goes, so when
    ClientGone or Cancelled cuts the request short the caller still knows which backend was stopped
    and which were never asked (asked=False). The caller decides what the client still gets.
    """
    names, writer = [backend.name for backend in backends], SectionWriter(sink)
    for backend, answer in zip(backends, answers):
        cancel.check()
        body = backend_body(request, backend.name, names)
        ask_backend(backend, body, cancel, lambda piece, name=backend.name: writer.text(name, piece), timeout, answer)
        writer.end(answer)


def token_count(answer, key):
    """One count from a backend's usage, or 0 when it sent none (it failed, or sent something odd)."""
    value = answer.usage.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def summed_usage(answers):
    """Prompt and completion tokens summed over the backends, in the OpenAI usage shape."""
    prompt = sum(token_count(answer, "prompt_tokens") for answer in answers)
    completion = sum(token_count(answer, "completion_tokens") for answer in answers)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def finish_reason(answers):
    """'length' when any backend's reply was cut by the token limit, else 'stop'."""
    return "length" if any(answer.finish_reason == "length" for answer in answers) else "stop"


def all_failed(answers):
    """The (HTTP status, message) to answer with when no backend answered.

    When every backend refused the request itself (HTTP 400), the request is at fault and the first
    backend's message is passed on with 400, as one server.py would answer. Otherwise it is 502,
    with each backend's reason.
    """
    if all(answer.status == 400 for answer in answers):
        return 400, answers[0].error.split(": ", 1)[-1]
    return 502, "no model answered: " + "; ".join(f"{answer.name}: {answer.error}" for answer in answers)


# ---------------------------------------------------------------- HTTP

def error_body(message, kind="invalid_request_error"):
    """An error in the shape OpenAI clients expect, as in server.py."""
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


def error_kind(status):
    """The OpenAI error type for an HTTP status: the client's fault for 400, else the server's."""
    return "invalid_request_error" if status == 400 else "server_error"


@dataclass
class State:
    """Server-wide state, set once in main()."""
    backends: list
    timeout: float
    started: int = field(default_factory=lambda: int(time.time()))
    lock: threading.Lock = field(default_factory=threading.Lock)       # one chat request at a time
    stopping: threading.Event = field(default_factory=threading.Event)
    active: Cancel | None = None                                       # the running request's Cancel


def read_request(handler):
    """Read and check the request body: a JSON object with a non-empty list of messages."""
    try:
        length = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        raise BadRequest("Content-Length is not a number") from None
    if length > MAX_BODY_BYTES:
        raise BadRequest("the request body is too large")
    try:
        request = json.loads(handler.rfile.read(length))
    except ValueError:
        raise BadRequest("the request body is not valid JSON") from None
    if not isinstance(request, dict):
        raise BadRequest("the request body must be a JSON object")
    if not isinstance(request.get("messages"), list) or not request["messages"]:
        raise BadRequest("messages must be a non-empty list")
    return request


def log_request(answers, outcome, seconds):
    """Log one line for a chat request: who answered, tokens, seconds. Never any message text."""
    parts = []
    for answer in answers:
        if not answer.asked:
            parts.append(f"{answer.name} not asked")
        elif answer.kind == "stopped":
            parts.append(f"{answer.name} stopped after {answer.seconds:.1f} s")
        elif answer.error is None:
            parts.append(f"{answer.name} ok {answer.usage.get('completion_tokens', '?')} tokens {answer.seconds:.1f} s")
        else:
            parts.append(f"{answer.name} failed ({answer.kind}) {answer.seconds:.1f} s")
    usage = summed_usage(answers)
    answered = sum(answer.asked and answer.error is None for answer in answers)
    log(f"chat: {outcome}; {answered}/{len(answers)} answered [{'; '.join(parts)}]; "
        f"prompt {usage['prompt_tokens']} + completion {usage['completion_tokens']} tokens; {seconds:.1f} s")


class Handler(BaseHTTPRequestHandler):
    """Answers /health, /v1/models and /v1/chat/completions. Server-wide state is on the class."""
    state = None   # a State, filled in by main()

    def log_message(self, format, *args):
        """Silence the per-request access log; log_request writes the one line a chat gets."""

    def send_json(self, status, payload):
        """Send a complete JSON response."""
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        """GET /health (200 only when every backend is ready) and GET /v1/models (one model, 'compare')."""
        path = self.path.split("?")[0]
        if path == HEALTH_PATH:
            waiting = unready_backends(self.state.backends)
            self.send_json(503 if waiting else 200, {"status": "waiting", "not_ready": waiting} if waiting
                           else {"status": "ok"})
        elif path == MODELS_PATH:
            self.send_json(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "created": self.state.started, "owned_by": "local"}]})
        else:
            self.send_json(404, error_body(f"unknown path: {path}"))

    def do_POST(self):
        """POST /v1/chat/completions: check the request, wait for its turn, and fan it out."""
        if self.path.split("?")[0] != CHAT_PATH:
            return self.send_json(404, error_body(f"unknown path: {self.path}"))
        try:
            request = read_request(self)
        except BadRequest as err:
            return self.send_json(400, error_body(str(err)))
        state, cancel, finished = self.state, Cancel(), threading.Event()
        threading.Thread(target=watch_client, args=(self.connection, cancel, finished), daemon=True).start()
        try:
            with state.lock:   # one chat at a time; a request whose client left while it waited is skipped
                state.active = cancel
                if state.stopping.is_set():   # checked after `active` is set, so main() cannot miss it
                    cancel.cancel("the fan-out is stopping")
                try:
                    self.answer(request, cancel)
                finally:
                    state.active = None
        finally:
            finished.set()

    def answer(self, request, cancel):
        """Fan the request out and send the reply, streamed or whole; log one line however it ends."""
        state, started = self.state, time.monotonic()
        base = {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "created": int(time.time()), "model": MODEL_ID}
        options = request.get("stream_options") if isinstance(request.get("stream_options"), dict) else {}
        stream = request.get("stream") is True
        sink = StreamSink(self, base, options.get("include_usage") is True) if stream else CollectSink()
        answers, outcome = [Answer(backend.name) for backend in state.backends], "streamed" if stream else "whole"
        try:
            cancel.check()
            if stream:
                sink.start()
            fan_out(state.backends, request, cancel, sink, state.timeout, answers)
            answered = [answer for answer in answers if answer.asked and answer.error is None]
            if not answered:
                status, message = all_failed(answers)
                outcome = f"every model failed, answered {status}"
                if stream:
                    sink.fail(status, message)
                else:
                    self.send_json(status, error_body(message, error_kind(status)))
            elif stream:
                sink.finish(finish_reason(answers), summed_usage(answers))
            else:
                message = {"role": "assistant", "content": "".join(sink.parts)}
                self.send_json(200, {**base, "object": "chat.completion", "usage": summed_usage(answers), "choices": [
                    {"index": 0, "message": message, "finish_reason": finish_reason(answers)}]})
        except ClientGone:
            cancel.cancel("the client disconnected")
            outcome = "client disconnected"
        except Cancelled as err:
            outcome = f"cancelled: {err}"
        except OSError:   # the final send_json of a whole reply failed: the client left after the work was done
            outcome = "client disconnected before the reply was sent"
        finally:
            log_request(answers, outcome, time.monotonic() - started)


# ---------------------------------------------------------------- start-up

def parse_args():
    """Read the command line; every backend needs a distinct name."""
    parser = argparse.ArgumentParser(description="Answer one chat with several model servers, one section per model.")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--backend", type=parse_backend, action="append", required=True, metavar="NAME=URL",
                        help="a model server, as display name = address; give one per model, in reply order")
    parser.add_argument("--timeout", type=float, default=BACKEND_TIMEOUT_SECONDS,
                        help=f"seconds a backend may stay silent before it counts as failed (default {BACKEND_TIMEOUT_SECONDS})")
    args = parser.parse_args()
    names = [backend.name for backend in args.backend]
    if len(set(names)) != len(names):
        parser.error("every --backend needs a different NAME")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def main():
    """Serve until SIGTERM or SIGINT, then cancel the running request (closing its backend connection) and exit."""
    args = parse_args()
    state = State(backends=args.backend, timeout=args.timeout)
    Handler.state = state
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as err:
        raise SystemExit(f"error: cannot listen on {args.host}:{args.port}: {err}")
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"listening on http://{args.host}:{args.port} as model {MODEL_ID!r}; backends in order: "
        + ", ".join(f"{backend.name} at {backend.url()}" for backend in state.backends))
    stop.wait()
    state.stopping.set()
    active = state.active   # read once: the request may finish, and clear it, at any moment
    if active is not None:
        active.cancel("the fan-out is stopping")
    log("stopping")
    server.shutdown()
    if state.lock.acquire(timeout=STOP_GRACE_SECONDS):   # the cancelled request has closed up
        state.lock.release()
    server.server_close()


if __name__ == "__main__":
    main()
