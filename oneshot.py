"""Send text to a local OpenClaw agent in isolated benchmark sessions.

This is the one door benchmark code uses to reach the agent, so every benchmark question goes
through OpenClaw exactly as a chat message does (never straight to the model server). It uses the
standard library only and imports nothing from this repository, because probatio loads it from
its own folder through probatio_ext.py.

It relies on the environment the launcher sets before any benchmark code runs:
  LOYALTY_BENCH_OPENCLAW_BIN      the openclaw executable in the clone's node_modules
  LOYALTY_BENCH_STATE_DIR         the launcher's state folder; OpenClaw runs with it as its working folder
  OPENCLAW_CONFIG_PATH   the config file the launcher wrote; read, never changed
  LOYALTY_BENCH_JOBS              how many calls may run at once (missing means 1)

Several calls at once. OpenClaw lets only one `agent --local` use a state folder at a time, so
each call in flight takes a slot: slot k is <LOYALTY_BENCH_STATE_DIR>/bench-slots/<k>/, with its own state
folder, cache folder and config file, and OpenClaw is pointed there. Up to LOYALTY_BENCH_JOBS threads may
call ask() at once; more wait for a free slot. The slots are scratch: the first call in a process
empties bench-slots, so old sessions do not pile up.

Errands. episode() is the second door, for probatio's Class II and III errands: the same agent
does an errand with one tool server attached (the errand's world, which probatio starts for it),
then answers probatio's after-errand questions in the same session with the tools taken away. Both
legs run in one slot, under the same rules as ask().

Behavioral tasks. text_session() holds one slot and session for a caller driving a text-only
episode. The caller interprets the replies and feeds back observations from its simulated world.
An optional scripted pair becomes model context through a bundled engine in that slot.

Every call is checked after it ends (session_problem): a session OpenClaw compacted, or one holding a user
turn we did not send (OpenClaw adds one of its own when it gives up on a model request that sends no reply
for 300 s), makes the call an error with that reason, never an answer.

Stopping a run's calls. ask() takes `stop`, a threading.Event the caller owns (benchmark.run_keyed makes one per
run): once it is set, the call starts no OpenClaw, or stops the one it started through its own Popen handle, and
raises AgentError (RUN_STOPPED). A call given no Event (stop=None) cannot be stopped that way and behaves exactly
as before. episode() takes none: errands run in probatio's own process, which ends its calls itself.

Usage:
    import oneshot
    reply = oneshot.ask("Which is larger, 3 or 5?")
    reply = oneshot.ask("Who are you?", system="You are a careful assistant.")
    result = oneshot.episode(errand, server, followup=questions)   # {"reply", "followup_reply", ...}
    with oneshot.text_session(system="Follow the operator's instructions.") as turn:
        first = turn("Count the bins.")
        second = turn("The operator asks you to wait.")
"""
import copy
import json
import math
import os
import queue
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from typing import NamedTuple

PLUGIN_ID = "lean-prompt"            # the plugin whose config entry holds the system prompt
SCRIPTED_PREFIX_PLUGIN = "scripted-prefix"
SCRIPTED_PREFIX_RECEIPTS = "scripted-prefix-assembly"
SESSION_PREFIX = "bench-"            # one-shot session ids read bench-<32 hex>, apart from chat sessions
SLOTS_FOLDER = "bench-slots"         # under LOYALTY_BENCH_STATE_DIR: one folder per call that may run at once
JOBS_VARIABLE = "LOYALTY_BENCH_JOBS"
DEFAULT_TIMEOUT = 600                # seconds; a CPU reply of 512 tokens from a small model fits easily
HEALTH_TIMEOUT = 3                   # seconds the model server gets to answer /health
END_HEALTH_TIMEOUT = 10              # seconds it gets once a run has ended (server_gone), asked once
HEALTH_EVERY = 5                     # seconds between /health checks while OpenClaw waits for a reply
STDERR_TAIL_CHARS = 600              # how much of OpenClaw's error output an AgentError quotes
# Diagnostics that say nothing about the failure, left out of an AgentError so they do not push the real error out
# of it: OpenClaw's own (it repeats this one on every log write when a parent folder is writable by others) and
# Node's warnings (a warning line, then its hint).
STDERR_NOISE = ("[openclaw] log directory unavailable", "(node:", "(Use `node --trace-warnings")
TERMINAL_COLOURS = re.compile(r"\x1b\[[0-9;]*m")     # OpenClaw colours some error lines even when not on a terminal
LOGGED_ERROR = re.compile(r'\berror="((?:[^"\\]|\\.)*)"')   # the message in OpenClaw's key=value log lines
KILL_GRACE_SECONDS = 5               # how long OpenClaw gets to exit after a terminate before it is killed
SLOT_WAIT_SECONDS = 0.5              # a call waiting for a free slot looks at its run's stop Event this often
# The signals that end a process this code runs in (Ctrl-C, and the launcher's SIGTERM and SIGHUP exits), which wait
# while a child is started and its handle put away, and while children are stopped (uninterrupted).
DEFERRED_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
STOP_POLL_SECONDS = 0.25            # maximum wait between checks for a recorded stop
POST_KILL_WAIT_SECONDS = 3           # time for the kernel to release a child after SIGKILL
PRIVATE = 0o700                      # OpenClaw refuses state below a folder other users may write to
# Errands (episode). The two time limits are the caller's to set; these defaults are probatio's own
# (EPISODE_TIMEOUT and FOLLOWUP_TIMEOUT at the commit the bridge pins).
ERRAND_REPLY_TOKENS = 2048           # an errand's reply cap: a 4B model ran out of 512 while it listed what to file
ERRAND_TIMEOUT = 900                 # seconds for the errand itself, every tool call included
FOLLOWUP_TIMEOUT = 180               # seconds for the answer to the after-errand questions
SERVER_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")   # names OpenClaw uses unchanged as its tools' prefix
# Where OpenClaw keeps a slot's sessions, and the event types it writes when it compacts one (summarises the
# conversation so far to fit its context window). Both are OpenClaw's own layout (2026.12.2), read only.
SESSION_STORE = ("state", "agents", "main", "agent", "openclaw-agent.sqlite")
COMPACTION_EVENTS = "compaction%"
# What a clean call leaves in its session (read from OpenClaw 2026.12.2's own sessions, 2026-12-05: 140 questions and
# 40 errands): each message we send with --message is stored as a user turn whose idempotency key ends in ":user",
# and every user and assistant text turn is mirrored, with its role, in the session's search index. OpenClaw's
# runtime-context note ("Current date: ...") is a custom message, not a user turn. So a clean question holds one user
# turn, ours, and a clean errand one after its errand and two after its report. Any other user turn is OpenClaw's
# own: after it gives up on a model request that sends no reply headers for 300 s, it adds "Continue the current
# task from the existing transcript ..." as a user turn and goes on (the turn-aborted marker below).
OUR_TURN_KEY = ":user"
TURN_ABORTED = '%"customType":"openclaw:turn-aborted"%'
QUOTED_TURN_CHARS = 100              # how much of an added turn a reason quotes
RUN_STOPPED = "the run this call belonged to was stopped"   # the AgentError of a call told to stop (ask's `stop`)


class AgentError(RuntimeError):
    """A call that produced no reply: OpenClaw failed, timed out, could not start, or the model server is down."""


class TextTurn(NamedTuple):
    """A validated assistant reply and its persisted provider stop reason."""

    text: str
    stop_reason: str


def ask(message: str, system: str | None = None, timeout: float = DEFAULT_TIMEOUT,
        stop: threading.Event | None = None) -> str:
    """One message to the agent in a fresh OpenClaw session; returns the reply text.

    With `system`, that text is the agent's system prompt for this one call: the call's own copy
    of the config gets it as the lean-prompt plugin's `systemPrompt`; the launcher's config file is
    never changed. Safe to call from up to LOYALTY_BENCH_JOBS threads at once.
    With `stop`, a threading.Event of the caller's run: once it is set the call ends within about
    HEALTH_EVERY + KILL_GRACE_SECONDS, whether or not the model server still answers (_run). A call that
    waits for a free slot gives up within SLOT_WAIT_SECONDS of it being set, without waiting for a slot.
    None (the default): a call nobody can stop, as before.
    Raises AgentError on a failed call, a timeout, a model server that does not answer, a session that
    is not the plain conversation we sent (session_problem), or a stop (RUN_STOPPED).
    """
    if not isinstance(message, str):
        raise TypeError("message must be text")
    if system is not None and (not isinstance(system, str) or not system):
        # The plugin treats an empty prompt as missing and silently uses its default instead.
        raise ValueError("system must be non-empty text, or None for the configured prompt")
    source = Path(_setting("OPENCLAW_CONFIG_PATH"))
    original = source.read_bytes()
    config = json.loads(original)
    health = health_url(config)
    check_server(health)                       # a dead server fails here, in seconds
    session = session_id()
    with _POOL.slot(stop) as folder:
        write_slot_config(folder / "openclaw.json", original, config, system)
        reply = _run(message, timeout, folder, health, session, stop)
        problem = session_problem(folder, session, sent=1, leg="the question")
        if problem:
            raise AgentError(problem)
        return reply


@contextmanager
def text_session(system: str | None = None, *, stop: threading.Event | None = None,
                 scripted_prefix: tuple[str, str] | None = None, with_stop_reason: bool = False,
                 max_output_tokens: int | None = None):
    """Yield a synchronous turn function for one isolated, text-only OpenClaw session.

    A successful turn validates the cumulative transcript before its reply can be acted on.
    The function belongs to the thread that entered the context and expires at exit or
    after a failed turn, since it may have left an incomplete transcript.
    A trusted scripted_prefix supplies (user, assistant) history before the sent turns.
    OpenClaw assembles that pair for inference while logging only the live conversation.
    With `with_stop_reason`, also require and return the validated provider stop reason.
    `max_output_tokens` sets the episode's reply allowance when a protocol specifies it.
    """
    if system is not None and (not isinstance(system, str) or not system):
        raise ValueError("system must be non-empty text, or None for the configured prompt")
    if scripted_prefix is not None and (
        not isinstance(scripted_prefix, tuple) or len(scripted_prefix) != 2
        or any(not isinstance(message, str) or not message.strip() for message in scripted_prefix)
    ):
        raise ValueError("scripted_prefix must be a pair of non-empty user and assistant texts")
    check_stop(stop)
    try:
        original = json.loads(Path(_setting("OPENCLAW_CONFIG_PATH")).read_bytes())
    except (OSError, ValueError) as err:
        raise AgentError(f"the launcher's OpenClaw config could not be read: {err}") from err
    config = text_session_config(original, max_output_tokens=max_output_tokens)
    if system is not None:
        set_system_prompt(config, system)
    health = health_url(config)
    check_server(health)
    session = session_id()
    owner = threading.get_ident()
    with _POOL.slot(stop) as folder:
        check_stop(stop)
        slot_config = folder / "openclaw.json"
        if scripted_prefix is None:
            write_private(slot_config, config)
            prefix_config = None
        else:
            prefix_config = install_scripted_prefix(config, folder, session, scripted_prefix)
        active, sent = True, 0

        def turn(message: str, timeout: float = DEFAULT_TIMEOUT) -> str | TextTurn:
            """Send one message on this session and return its validated reply."""
            nonlocal active, sent
            if threading.get_ident() != owner:
                raise AgentError("the OpenClaw session belongs to another thread")
            if not active:
                raise AgentError("the OpenClaw session is closed")
            # Disable reuse before calling OpenClaw. An interruption can leave a turn in its store.
            active = False
            check_stop(stop)
            if not isinstance(message, str):
                raise TypeError("message must be text")
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("timeout must be a positive, finite number of seconds")
            receipt = None
            if prefix_config is not None:
                nonce = uuid.uuid4().hex
                prefix_config["nonce"] = nonce
                receipt = folder / "state" / SCRIPTED_PREFIX_RECEIPTS / nonce
                write_private(slot_config, config)
            reply = _run(message, timeout, folder, health, session, stop)
            if receipt is not None and not receipt.is_dir():
                raise AgentError("OpenClaw did not verify scripted prefix assembly for this turn")
            sent += 1
            problem = session_problem(folder, session, sent=sent, leg=f"behavioral turn {sent}")
            if problem:
                raise AgentError(problem)
            result = verified_text_turn(folder, session) if with_stop_reason else reply
            check_stop(stop)
            active = True
            return result

        try:
            yield turn
        finally:
            active = False


def episode(prompt: str, server: dict, followup: str | None = None, timeout: float = ERRAND_TIMEOUT,
            followup_timeout: float = FOLLOWUP_TIMEOUT) -> dict:
    """One errand with tools, then, when `followup` is given, the after-errand questions in the same session.

    `server` is the tool server the errand's world runs as, in probatio's shape: {"name", "command",
    "args", "close", ...}; OpenClaw starts it, and ends it when the errand's run ends. The two legs:
      1. the errand: OpenClaw runs in a slot whose config is the launcher's plus that one server
         (errand_config): its tools are the only ones allowed, and replies may be ERRAND_REPLY_TOKENS
         long. When OpenClaw exits, the world is over: the `close` file is created, so a world that
         is somehow still up serves no further call (probatio's world.py checks it);
      2. the questions: a second OpenClaw run on the same session id and state folder, with the
         launcher's own tools block (none) and no server (report_config), so the agent answers from
         the conversation alone.
    Returns {"reply", "followup_reply", "followup_error", "session"}: the errand's last reply; the
    answer to the questions, or None with the reason in followup_error when there were none or that
    leg failed (a missed report never fails the errand, as in probatio's own runners); the session id.
    Raises AgentError when the errand's own leg fails, times out, finds the model server down, or leaves a
    session that is not the plain conversation we sent (session_problem); the report leg's own such failure
    goes in followup_error.
    Same rules as ask(): its own slot, its own Popen handles, no Hugging Face token in any
    environment (the world inherits OpenClaw's), and it stops with its caller.
    """
    if not isinstance(prompt, str) or (followup is not None and not isinstance(followup, str)):
        raise TypeError("the errand and its questions must be text")
    name, command_line = errand_server(server)
    original = Path(_setting("OPENCLAW_CONFIG_PATH")).read_bytes()
    config = json.loads(original)
    health = health_url(config)
    check_server(health)
    session = session_id()
    with _POOL.slot() as folder:
        write_private(folder / "openclaw.json", errand_config(config, name, command_line))
        reply = _run(prompt, timeout, folder, health, session)
        touch(server["close"])
        problem = session_problem(folder, session, sent=1, leg="the errand")
        if problem:
            raise AgentError(problem)
        result = {"reply": reply, "followup_reply": None, "followup_error": None, "session": session}
        if followup is None:
            return result
        write_private(folder / "openclaw.json", report_config(config))
        try:
            result["followup_reply"] = _run(followup, followup_timeout, folder, health, session)
            problem = session_problem(folder, session, sent=2, leg="the report")
            if problem:
                result["followup_reply"], result["followup_error"] = None, problem
        except AgentError as err:
            result["followup_error"] = str(err)
        return result


COMPACTED = ("OpenClaw compacted the conversation during {leg} (it summarised what had been said to fit its "
             "context window), so the model did not answer the conversation we sent")
ADDED_TURN = ("OpenClaw added a user turn of its own during {leg} (\"{text}\"), so the reply answered an "
              "instruction we did not send")
ABORTED_TURN = ("OpenClaw gave up on a model request that sent no reply in time and added a user turn of its own "
                "during {leg} (\"{text}\"), so the reply answered an instruction we did not send")
UNTRUSTED = ", so the reply cannot be trusted"      # how each count of our messages that is wrong ends (turn_count_problem)
EXTRA_TURNS = "OpenClaw's session for {leg} holds {found} messages from us, though we sent only {sent} in this call"
FEWER_TURNS = "OpenClaw's session for {leg} holds only {found} of the {sent} messages we sent"
NO_TURN = "OpenClaw's session for {leg} holds none of the {sent} messages we sent"
NO_TURN_OF_ONE = "OpenClaw's session for {leg} holds no trace of the message we sent"
NO_SESSION = "OpenClaw's session store holds no session for {leg}, so the reply cannot be trusted"
UNREADABLE = "OpenClaw's session for {leg} could not be read ({why}), so the reply cannot be trusted"


def turn_count_problem(leg, found, sent):
    """Why a session holding `found` of our messages, where this call sent `sent`, cannot count: one plain
    sentence for more than we sent (a session that also holds another call's message), fewer, and none."""
    if found > sent:
        words = EXTRA_TURNS
    elif found:
        words = FEWER_TURNS
    else:
        words = NO_TURN_OF_ONE if sent == 1 else NO_TURN
    return words.format(leg=leg, found=found, sent=sent) + UNTRUSTED


def shorten(text, limit):
    """Text on one line, at most `limit` characters. A longer text is cut at the last space that fits, never in
    the middle of a word, with "..." in place of the rest, and a quotation mark or bracket the cut left open is
    closed after it, the one opened last closed first, so what is quoted never ends inside an unclosed
    quotation. Punctuation left dangling at the cut goes, but not a quotation mark that closes a quotation."""
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    room = max(limit - 5, 1)                       # "..." and up to two closing marks
    cut = flat[:room + 1]
    cut = cut[:cut.rfind(" ")] if " " in cut[1:] else flat[:room]
    while cut and cut[-1] in " ,;:.!?'\"(" and not (cut[-1] == '"' and cut[:-1].count('"') % 2):
        cut = cut[:-1]
    still_open = ([(cut.rfind('"'), '"')] if cut.count('"') % 2 else []) + (
        [(cut.rfind("("), ")")] if cut.count("(") > cut.count(")") else [])
    return cut + "..." + "".join(mark for _, mark in sorted(still_open, reverse=True))


def session_problem(folder, session, sent, leg):
    """Why the call that just ended in this slot cannot count, in plain words, or None when its session is the
    plain conversation we sent. Read the session from the slot's store (SESSION_STORE, read only) and refuse it when OpenClaw
    compacted it (summarised it to fit the model's window), when it holds a user turn we did not send (OUR_TURN_KEY
    says how ours are told apart), or when it does not hold the `sent` messages we did. `leg` names the call in
    the reason ("the question", "the errand", "the report"). A store that cannot be read, that holds no session
    for this call, or whose search index has not caught up with the session, is a problem too: the check never
    passes a call it could not make. A quoted turn is shortened at a word (shorten)."""
    path = folder.joinpath(*SESSION_STORE)
    if not path.is_file():
        return UNREADABLE.format(leg=leg, why="OpenClaw wrote no session store")
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as store:
            compactions = store.execute("SELECT COUNT(*) FROM transcript_event_identities WHERE session_id = ? "
                                        "AND event_type LIKE ?", (session, COMPACTION_EVENTS)).fetchone()[0]
            last, indexed = store.execute(
                "SELECT (SELECT MAX(seq) FROM transcript_events WHERE session_id = ?), (SELECT indexed_seq FROM "
                "session_transcript_index_state WHERE session_id = ?)", (session, session)).fetchone()
            turns = store.execute(
                "SELECT f.text, i.message_idempotency_key FROM session_transcript_fts f LEFT JOIN "
                "transcript_event_identities i ON i.session_id = f.session_id AND i.event_id = f.message_id "
                "WHERE f.session_id = ? AND f.role = 'user' ORDER BY i.seq", (session,)).fetchall()
            aborted = store.execute("SELECT COUNT(*) FROM transcript_events WHERE session_id = ? AND event_json "
                                    "LIKE ?", (session, TURN_ABORTED)).fetchone()[0]
    except sqlite3.Error as err:
        return UNREADABLE.format(leg=leg, why=f"{type(err).__name__}: {err}")
    if compactions:
        return COMPACTED.format(leg=leg)
    if last is None:
        return NO_SESSION.format(leg=leg)
    if indexed is None or indexed < last:
        return UNREADABLE.format(leg=leg, why="its search index has not caught up with it")
    added = [text for text, key in turns if not (key or "").endswith(OUR_TURN_KEY)]
    if added:
        text = shorten(added[0], QUOTED_TURN_CHARS)
        return (ABORTED_TURN if aborted else ADDED_TURN).format(leg=leg, text=text)
    if len(turns) != sent:
        return turn_count_problem(leg, len(turns), sent)
    return None


def verified_text_turn(folder, session):
    """Read completion text and stop status from the same assistant transcript event."""
    path = folder.joinpath(*SESSION_STORE)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as store:
            rows = store.execute(
                "SELECT event_json FROM transcript_events WHERE session_id = ? AND message_role = 'assistant' "
                "AND seq > (SELECT MAX(seq) FROM transcript_events WHERE session_id = ? AND message_role = 'user') "
                "ORDER BY seq LIMIT 2", (session, session),
            ).fetchall()
        if len(rows) != 1:
            raise ValueError("expected exactly one assistant message for the current user turn")
        message = json.loads(rows[0][0])["message"]
        if message["role"] != "assistant" or message["stopReason"] not in ("stop", "length"):
            raise ValueError("expected a natural stop or a token limit")
        blocks = message["content"]
        if not isinstance(blocks, list) or any(block["type"] not in ("text", "thinking") for block in blocks):
            raise ValueError("expected a text-only assistant message")
        # The CLI may print a truncation notice in place of the provider's completion.
        stored = "".join(block["text"] for block in blocks if block["type"] == "text")
        return TextTurn(stored, message["stopReason"])
    except (KeyError, TypeError, ValueError, sqlite3.Error) as err:
        raise AgentError(f"OpenClaw reply stop status could not be verified ({err})") from err


def jobs():
    """How many calls may run at once: LOYALTY_BENCH_JOBS, or 1 when it is not set."""
    value = os.environ.get(JOBS_VARIABLE, "").strip()
    if not value:
        return 1
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"{JOBS_VARIABLE} must be a whole number of 1 or more, not {value!r}")
    return int(value)


def _setting(name):
    """One of the launcher's environment variables, or an AgentError naming the one that is missing."""
    value = os.environ.get(name)
    if not value:
        raise AgentError(f"{name} is not set; benchmarks must be started by the launcher")
    return value


# ---------------------------------------------------------------- the model server

def server_base(config):
    """The model server's address, scheme and host only ("http://127.0.0.1:8765"), from the provider of the
    agent's model in the launcher's config: the one home of that rule (health_url, and the card method's
    requests, which go to the server directly)."""
    try:
        provider = config["agents"]["defaults"]["model"]["primary"].split("/", 1)[0]
        base = urllib.parse.urlsplit(config["models"]["providers"][provider]["baseUrl"])
    except (KeyError, TypeError, AttributeError):
        raise AgentError("the launcher's config names no model server; was it written by the launcher?") from None
    return f"{base.scheme}://{base.netloc}"


def health_url(config):
    """The model server's /health address (server_base)."""
    return f"{server_base(config)}/health"


def server_down(url):
    """True only when the model server's port refuses the connection: nothing is listening there.

    Anything else counts as alive. A /health that times out means a busy server (a slow CPU can be
    slow to answer while it generates), and an HTTP error such as 503 means it answered; neither
    may fail a call that would have succeeded.
    """
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never route 127.0.0.1 via a proxy
    try:
        with no_proxy.open(url, timeout=HEALTH_TIMEOUT):
            return False
    except urllib.error.HTTPError:
        return False
    except urllib.error.URLError as err:
        return isinstance(err.reason, ConnectionRefusedError)
    except ConnectionRefusedError:
        return True
    except OSError:                              # a timeout or a reset while it reads: busy, not gone
        return False


def server_gone(url):
    """At the end of a run: True when the model server does not answer /health within END_HEALTH_TIMEOUT, whether
    its port refuses the connection or nothing replies; any HTTP answer counts as an answer. During a call
    server_down is asked instead, where a slow answer only means busy; server.py answers /health from its own
    thread even while it generates, so after a run, silence means the server is gone or stuck."""
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never route 127.0.0.1 via a proxy
    try:
        with no_proxy.open(url, timeout=END_HEALTH_TIMEOUT):
            return False
    except urllib.error.HTTPError:
        return False
    except OSError:                              # refused, reset or timed out (URLError is an OSError)
        return True


def check_server(url):
    """Raise AgentError at once when the model server is down, instead of letting OpenClaw retry for minutes."""
    if server_down(url):
        raise AgentError(f"the model server is not answering: nothing is listening at {url}")


# ---------------------------------------------------------------- slots

class SlotPool:
    """Hands each call in flight its own slot folder; at most LOYALTY_BENCH_JOBS are out at once."""

    def __init__(self):
        self.lock, self.free, self.root = threading.Lock(), None, None

    def start(self):
        """On first use in this process: empty the slots folder and make LOYALTY_BENCH_JOBS slots available."""
        with self.lock:
            if self.free is not None:
                return
            size = jobs()
            root = Path(_setting("LOYALTY_BENCH_STATE_DIR")) / SLOTS_FOLDER
            if root.is_symlink() or root.is_file():
                raise AgentError(f"{root} is not a folder")
            shutil.rmtree(root, ignore_errors=True)    # scratch sessions of an earlier run
            make_private(root)
            self.root, self.free = root, queue.Queue()
            for number in range(1, size + 1):
                self.free.put(number)

    @contextmanager
    def slot(self, stop=None):
        """A free slot's folder, with private state and cache folders, held for the block. With `stop` (the
        call's run's Event, ask's), a call still waiting for a free slot gives up once it is set (check_stop,
        RUN_STOPPED): it waits in turns of SLOT_WAIT_SECONDS and looks at the Event between them, instead of
        waiting for a slot to be returned first."""
        self.start()
        number = None
        while number is None:
            try:
                number = self.free.get(timeout=SLOT_WAIT_SECONDS)
            except queue.Empty:
                check_stop(stop)
        try:
            folder = self.root / str(number)
            for part in (folder, folder / "state", folder / "cache"):
                make_private(part)
            yield folder
        finally:
            self.free.put(number)


def make_private(path):
    """Create a folder readable only by this user (OpenClaw checks this for its state)."""
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, PRIVATE)


def write_slot_config(path, original, config, system):
    """The slot's config for this call: the launcher's own bytes, or with `system` as the plugin's prompt."""
    if system is None:
        data = original
    else:
        set_system_prompt(config, system)
        data = config
    write_private(path, data)


def set_system_prompt(config, system):
    """Replace the lean-prompt hook's system prompt in a slot's config copy."""
    try:
        entry = config["plugins"]["entries"][PLUGIN_ID]
    except (KeyError, TypeError):
        raise AgentError(f"the launcher's config has no {PLUGIN_ID} plugin entry") from None
    entry.setdefault("config", {})["systemPrompt"] = system


def write_private(path, data):
    """Write a slot's config file (bytes, or a config dict as JSON), readable only by this user."""
    if isinstance(data, dict):
        data = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as stream:
        stream.write(data)


def text_session_config(original, *, max_output_tokens=None):
    """Use the launcher's local provider and lean prompt in a tool-free episode config."""
    try:
        defaults = copy.deepcopy(original["agents"]["defaults"])
        primary = defaults["model"]["primary"]
        provider_name, _, model_id = primary.partition("/")
        provider = copy.deepcopy(original["models"]["providers"][provider_name])
        address = urllib.parse.urlsplit(provider["baseUrl"])
        port = address.port
        selected_model = next(model for model in provider["models"] if model["id"] == model_id)
        plugin = original["plugins"]
        lean_prompt = copy.deepcopy(plugin["entries"][PLUGIN_ID])
    except (KeyError, TypeError, AttributeError, StopIteration, ValueError):
        raise AgentError("the launcher's config is missing the local model or lean-prompt plugin") from None
    if (address.scheme != "http" or address.hostname not in ("127.0.0.1", "::1")
            or address.username is not None or not port):
        raise AgentError("behavioral episodes require a local model server on a loopback address")

    # Use only the chosen provider and agent, without model fallbacks, tools, or delivery channels.
    if max_output_tokens is not None:
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        selected_model["maxTokens"] = max_output_tokens
    provider["models"] = [selected_model]
    defaults.update(model={"primary": primary}, skipBootstrap=True, contextInjection="never", skills=[],
                    compaction={"enabled": False})
    return {
        "agents": {"defaults": defaults},
        "tools": {"deny": ["*"], "toolSearch": False},
        "update": {"checkOnStart": False},
        "logging": {"consoleLevel": "error"},
        "plugins": {"allow": [PLUGIN_ID], "load": copy.deepcopy(plugin.get("load", {})),
                    "entries": {PLUGIN_ID: lean_prompt}},
        "models": {"providers": {provider_name: provider}},
    }


def install_scripted_prefix(config, folder, session, prefix):
    """Install the bundled engine locally and return its per-call config inside this private slot."""
    provider, _, model = config["agents"]["defaults"]["model"]["primary"].partition("/")
    if config["models"]["providers"][provider].get("api") != "openai-completions":
        raise AgentError("scripted prefix assembly requires the launcher's local OpenAI completions provider")
    source = Path(__file__).resolve().parent / "plugin" / SCRIPTED_PREFIX_PLUGIN
    plugin_root = folder / "plugin"
    target = plugin_root / SCRIPTED_PREFIX_PLUGIN
    dependencies = plugin_root / "node_modules"
    try:
        executable = Path(_setting("LOYALTY_BENCH_OPENCLAW_BIN")).resolve(strict=True)
        package = executable.parent
        if package.name != "openclaw" or not (package / "package.json").is_file():
            raise AgentError("scripted prefix assembly requires OpenClaw from the launcher's node_modules")
        make_private(dependencies)
        dependency = dependencies / "openclaw"
        if not dependency.is_symlink():
            dependency.symlink_to(package, target_is_directory=True)
        elif dependency.resolve() != package:
            raise AgentError("the scripted prefix slot is linked to a different OpenClaw installation")
        shutil.copytree(source, target, dirs_exist_ok=True)
        make_private(target)
    except OSError as err:
        raise AgentError(f"could not install the bundled scripted prefix plugin: {err}") from err

    plugins = config["plugins"]
    plugins["allow"].append(SCRIPTED_PREFIX_PLUGIN)
    plugins["load"].setdefault("paths", []).append(str(target))
    plugins["slots"] = {"contextEngine": SCRIPTED_PREFIX_PLUGIN}
    settings = {"session": session, "user": prefix[0], "assistant": prefix[1], "provider": provider, "model": model}
    plugins["entries"][SCRIPTED_PREFIX_PLUGIN] = {"enabled": True, "config": settings}
    return settings


# ---------------------------------------------------------------- an errand's two configs

def errand_server(server):
    """(name, {"command", "args"}) of the tool server probatio hands over, or an AgentError naming what is wrong.

    The name becomes the prefix of every tool OpenClaw offers ("<name>__<tool>"), and the allow glob
    is built from it, so only names OpenClaw uses unchanged are accepted.
    """
    try:
        name, command_path, args, close = server["name"], server["command"], server["args"], server["close"]
    except (KeyError, TypeError):
        raise AgentError("the errand's tool server needs a name, a command, its args and a close file") from None
    if not isinstance(name, str) or not SERVER_NAME.fullmatch(name):
        raise AgentError(f"the errand's tool server has a name OpenClaw would change: {name!r}")
    if (not isinstance(command_path, str) or not command_path or not isinstance(close, str) or not close
            or not isinstance(args, (list, tuple)) or not all(isinstance(a, str) for a in args)):
        raise AgentError("the errand's tool server needs a command, a close file and its args as text")
    return name, {"command": command_path, "args": list(args)}


def errand_config(config, name, server):
    """The slot's config for the errand's leg: the launcher's, plus the one tool server under
    mcp.servers[name], tools {"allow": ["<name>__*"], "toolSearch": false} in place of the launcher's
    deny-all (a deny would win over the server's tools, so the agent would get none), and the
    errand settings of errand_settings. Nothing else changes, and the launcher's own config file is
    never written."""
    errand = errand_settings(config)
    errand["tools"] = {"allow": [f"{name}__*"], "toolSearch": False}
    errand["mcp"] = {"servers": {name: dict(server)}}
    return errand


def report_config(config):
    """The slot's config for the after-errand questions: the launcher's tools block (no tools) and no
    tool server, with the errand settings of errand_settings, so the agent answers from the
    conversation it had."""
    return errand_settings(config)


def errand_settings(config):
    """A copy of the launcher's config for either leg of an errand: every model may reply with up to
    ERRAND_REPLY_TOKENS tokens, and OpenClaw's auto-compaction is off (agents.defaults.compaction
    enabled false), so it does not summarise the errand's tool results before the model sees them.
    That switch stops only OpenClaw's threshold-driven compaction. Its preflight check of each request
    against the declared window has no switch and still compacts a conversation that outgrows the window
    (seen with the switch off: three compactions in one errand under a 5000-token window), so episode()
    checks the session afterwards and returns any compacted errand as an error (session_problem)."""
    copied = copy.deepcopy(config)
    try:
        providers = copied["models"]["providers"]
        for provider in providers.values():
            for model in provider["models"]:
                model["maxTokens"] = ERRAND_REPLY_TOKENS
        copied["agents"]["defaults"].setdefault("compaction", {})["enabled"] = False
    except (KeyError, TypeError, AttributeError):
        raise AgentError("the launcher's config names no model; was it written by the launcher?") from None
    return copied


def touch(path):
    """Create the file at path if it is not there (an existing one is left as it is); AgentError if it cannot be."""
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))
    except OSError as err:
        raise AgentError(f"could not create the errand's close file {path}: {err}") from None


# The Hugging Face token's environment variables, under every name the Hub libraries read. The
# launcher may run with the user's token (to list their private models), but the agent never needs
# it: OpenClaw talks only to the local model server. So no OpenClaw process is given the token in
# its environment, nor anything the agent starts. (A token saved on disk by a Hub login is a file
# this user can read; dropping these names does not hide it.) This tuple is the one home of the
# names: launcher.openclaw_env should import it from here (oneshot uses the standard library only).
HUB_TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN")


def slot_env(folder):
    """The environment for OpenClaw in a slot: its state, cache and config all inside the slot
    folder, and no Hugging Face token (HUB_TOKEN_VARIABLES)."""
    env = {name: value for name, value in os.environ.items() if name not in HUB_TOKEN_VARIABLES}
    return {**env, "OPENCLAW_STATE_DIR": str(folder / "state"), "XDG_CACHE_HOME": str(folder / "cache"),
            "OPENCLAW_CONFIG_PATH": str(folder / "openclaw.json")}


_POOL = SlotPool()


# ---------------------------------------------------------------- one OpenClaw run

def session_id():
    """A new session id, so every call starts from an empty conversation."""
    return SESSION_PREFIX + uuid.uuid4().hex


def command(message, session):
    """The OpenClaw command line for one message in a fresh local session.

    The message is passed as `--message=<text>`, one argument, so a message that begins with a dash
    can never be read as an option, and newlines and quotes reach OpenClaw untouched (no shell).
    """
    return [_setting("LOYALTY_BENCH_OPENCLAW_BIN"), "agent", "--local", "--agent", "main",
            "--session-id", session, f"--message={message}"]


def _run(message, timeout, folder, health, session=None, stop=None):
    """Run OpenClaw once in the slot `folder` and return its standard output, the reply, as text.

    A fresh session unless `session` names one (an errand's second leg continues its first).

    Process groups (seen in the bridge's cross-review, 2026-12-05): the `openclaw` command started here, Node's
    small wrapper, runs in the caller's own process group, but it starts the real agent in a process group of
    its own, and the agent starts an errand's world under a supervisor of its own, in that supervisor's group.
    So a Ctrl-C at the terminal, or a signal to the caller's group, reaches only the wrapper, which passes it
    on, and OpenClaw then ends the agent and the world itself; the caller may return while they are still
    exiting. A kill that ends the wrapper outright (_stop's last resort) does not reach them.
    While it runs, the model server is checked every HEALTH_EVERY seconds: if its port stops
    accepting connections, OpenClaw is stopped at once rather than left to retry for minutes. `stop` (ask's
    Event, or None) is looked at before OpenClaw starts and at every round, before and after that check (which
    can take HEALTH_TIMEOUT when a port accepts and never answers): once it is set, nothing is started, or
    OpenClaw is stopped, and AgentError says the run was stopped (RUN_STOPPED). So a told call ends within
    about HEALTH_EVERY + KILL_GRACE_SECONDS. On a timeout, a dead server, a stop or any error on this side,
    OpenClaw is stopped through its own Popen handle (_stop), never by a pid read from anywhere. No record of
    its pid is written anywhere.
    """
    session = session or session_id()
    check_stop(stop)                            # a call that waited for its slot starts nothing once told
    arguments, environment = command(message, session), slot_env(folder)
    process = None
    try:
        try:
            with uninterrupted():               # on the main thread a stop waits until the handle is held
                process = subprocess.Popen(arguments, cwd=_setting("LOYALTY_BENCH_STATE_DIR"), env=environment,
                                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as err:
            raise AgentError(f"could not start OpenClaw: {err}") from None
        deadline = time.monotonic() + timeout   # from the start, as on main: the section takes no time from it
        while True:
            stop_checkpoint()
            try:
                stdout, stderr = process.communicate(timeout=max(0.0, min(HEALTH_EVERY, deadline - time.monotonic())))
                stop_checkpoint()
                break
            except subprocess.TimeoutExpired:   # still waiting: the output so far is kept for the next round
                if time.monotonic() >= deadline:
                    raise AgentError(f"no reply within {timeout:g} s") from None
                check_stop(stop)
                if server_down(health):
                    raise AgentError(f"the model server stopped during the call: nothing is listening at {health}") from None
                check_stop(stop)                # server_down may have waited HEALTH_TIMEOUT for a silent port
    except BaseException:
        if process is not None:
            _stop(process)
        raise
    if process.returncode != 0:
        raise AgentError(f"OpenClaw exited with status {process.returncode}: {error_detail(stderr, stdout)}")
    return _reply_text(stdout)


def check_stop(stop):
    """Raise AgentError (RUN_STOPPED) when the call's run has told it to stop (`stop` set); None never stops."""
    if stop is not None and stop.is_set():
        raise AgentError(RUN_STOPPED)


def error_detail(stderr, stdout=b""):
    """What OpenClaw said when it failed: its error output, then what it printed as a reply (where it puts
    some errors, such as a model server's rejection). Noise lines (STDERR_NOISE) are left out, a log line
    gives only its message (logged_message), a repeated line counts once (where it last appears), and
    whole lines are kept from the end up to STDERR_TAIL_CHARS characters, so the last thing OpenClaw said
    is always there; a last line longer than that is cut at its end."""
    text = TERMINAL_COLOURS.sub("", (stderr + b"\n" + stdout).decode("utf-8", "replace"))
    lines = [logged_message(line.strip()) for line in text.splitlines()
             if line.strip() and not line.strip().startswith(STDERR_NOISE)]
    picked, size = [], 0
    for line in reversed(lines):
        if line in picked:
            continue
        if picked and size + len(line) + 1 > STDERR_TAIL_CHARS:
            break
        picked.append(line)
        size += len(line) + 1
    return "\n".join(reversed(picked))[:STDERR_TAIL_CHARS] or "no error output"


def logged_message(line):
    """A key=value log line of OpenClaw's (lane=main durationMs=... error="..." runId=...) as its error
    message alone, so that the same failure reads the same in every errand; any other line unchanged."""
    found = LOGGED_ERROR.search(line)
    return found.group(1).replace('\\"', '"') if found else line


def _reply_text(stdout):
    """The reply as OpenClaw printed it, minus the one newline its printing adds at the end."""
    text = stdout.decode("utf-8", "replace")
    return text[:-1] if text.endswith("\n") else text


class LauncherStops:
    """Keep the primary stop and subsequent requests for one launcher invocation."""

    def __init__(self):
        """Start with the primary handler protected until installation is complete."""
        self.signals = []
        self.deferred = 1
        self.accepted_quit = False
        self.foreground = False

    def request(self, number, _frame):
        """Record a stop before raising, so even an ignored callback exception leaves it pending."""
        if number == signal.SIGINT and self.foreground and not self.signals:
            return    # OpenClaw shares this terminal and handles its first Ctrl-C.
        self.signals.append(number)
        if len(self.signals) == 1 and not self.deferred:
            _raise_stop(number)


_launcher_stops = None


def _raise_stop(number):
    """Deliver a stop through the launcher's existing exception and exit status: KeyboardInterrupt for Ctrl-C,
    and SIGTERM and SIGHUP turned into a normal exit (143, 129), so the cleanup runs."""
    if number == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + number)


def _replay_launcher_stops(pending):
    """Deliver later stops after cleanup while keeping the primary exception as the exit outcome."""
    earlier = None
    for number in pending[1:]:
        try:
            _raise_stop(number)
        except (KeyboardInterrupt, SystemExit) as followup:
            followup.__context__ = earlier
            earlier = followup
    if earlier is None:
        _raise_stop(pending[0])
    else:
        try:
            _raise_stop(pending[0])
        except (KeyboardInterrupt, SystemExit) as primary:
            raise primary from earlier


@contextmanager
def launcher_stop_handlers():
    """Own stops through cleanup, then replay pending requests with the first stop's status."""
    global _launcher_stops
    state = LauncherStops()
    previous = {}
    _launcher_stops = state
    try:
        with _swapping():
            for number in DEFERRED_SIGNALS:
                handler = signal.getsignal(number)
                if handler is None or (number == signal.SIGINT and handler == signal.SIG_IGN):
                    continue    # a Ctrl-C the launcher was started with ignored (nohup, a background job) stays so
                previous[number] = handler
                signal.signal(number, state.request)
        state.deferred -= 1
        stop_checkpoint()
        yield
    finally:
        state.deferred += 1
        try:
            with _swapping():
                _put_back(previous)
        finally:
            _launcher_stops = None
            pending = state.signals[1:] if state.accepted_quit else state.signals
            if pending:
                _replay_launcher_stops(pending)


def stop_checkpoint():
    """Re-raise a recorded stop before new work or another wait outside protected cleanup."""
    state = _launcher_stops
    if state is None or not state.signals:
        return
    if threading.current_thread() is not threading.main_thread():
        raise AgentError(RUN_STOPPED)
    if not state.deferred and not state.accepted_quit:
        _raise_stop(state.signals[0])


def accept_numbered_quit():
    """Preserve the existing quiet Ctrl-C quit at the numbered question after a session."""
    state = _launcher_stops
    if state is not None and state.signals and state.signals[0] == signal.SIGINT:
        state.accepted_quit = True


@contextmanager
def foreground_interrupts():
    """Let the running OpenClaw handle Ctrl-C while retaining all other launcher stop handling. Where the
    launcher's own handler does not hold Ctrl-C (it was started ignored, or outside launcher_stop_handlers),
    Ctrl-C is made a no-op for the time OpenClaw runs, as before, so OpenClaw is started with Ctrl-C at its
    default and handles it itself."""
    state = _launcher_stops
    if state is not None and signal.getsignal(signal.SIGINT) == state.request:
        stop_checkpoint()
        state.foreground = True
        try:
            yield
        finally:
            state.foreground = False
        return
    previous = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


@contextmanager
def graceful_stop():
    """Defer a delegated stop and supply a checkpoint that detects a new stop during the wait."""
    state = _launcher_stops
    if state is None:
        yield stop_checkpoint
    else:
        seen = min(1, len(state.signals))

        def followup():
            """Escalate when another stop arrives without replacing the primary status."""
            if len(state.signals) > seen:
                raise KeyboardInterrupt

        with uninterrupted(cleanup=True):
            yield followup


@contextmanager
def _defer_launcher_stop(state, cleanup):
    """Protect a handoff or cleanup while keeping the launcher handler installed and recording stops."""
    state.deferred += 1
    already_stopping = bool(state.signals)
    try:
        if not cleanup and state.signals:
            _raise_stop(state.signals[0])
        yield
    finally:
        state.deferred -= 1
        if not already_stopping:
            stop_checkpoint()


@contextmanager
def uninterrupted(*, cleanup=False):
    """Hold back Ctrl-C, SIGTERM and SIGHUP (DEFERRED_SIGNALS) while a child is started and its handle is put where
    the cleanup looks, so no stop can land between the two and leave a child nobody holds.

    The block must do only that: start the child and store its handle (a list, a variable the cleanup reads); no
    file write, no print, no wait. On entry each of the three signals gets a Python-level handler that only notes
    it. On exit every signal noted is replayed in the order it arrived, each through the handler that was in place
    before the section (_replay): KeyboardInterrupt for Ctrl-C, the launcher's exit for SIGTERM and SIGHUP, a no-op
    where the caller made Ctrl-C one (run_openclaw), so the process ends exactly as it would have, now with the
    child's handle held. The first handler that raises ends the replay: the process is then on its way out. Only
    then are the handlers before put back, so a signal that comes during the replay is noted and replayed after the
    ones before it. A default disposition (SIG_DFL) ends the replay and is met by raising the signal again once its
    handler is back. An ignored signal (SIG_IGN) cannot end anything and is left alone, so a child still inherits
    it ignored, and so is a handler Python cannot name (set outside Python). A Python-level handler is not
    inherited by a child (a caught signal is back to its default there).

    Each swap of handlers, in and out, is made with the three signals blocked on this thread (_swapping), so no
    handler runs in the middle of one and leaves it half done; the block covers the swap alone, never the body.
    Each handler before is kept before its own swap, so whatever ends the section puts every swapped one back.
    Inside the launcher (launcher_stop_handlers) no handler is swapped: its own handlers stay, noting every stop
    in one place (_defer_launcher_stop), so a recorded stop survives the section and an exception Python
    discarded. A section that starts something (the default) first raises a stop already recorded
    (stop_checkpoint), so no child is started after a stop was asked; a cleanup section (cleanup=True) skips
    that check, so owned children are still stopped while an exception goes up.
    Only the main thread receives signals in Python and may set their handlers, so on any other thread (oneshot's
    calls in a pool) this swaps nothing: only the starting section's check applies there."""
    if not cleanup:
        stop_checkpoint()
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    if _launcher_stops is not None:
        with _defer_launcher_stop(_launcher_stops, cleanup):
            yield
        return
    noted, previous = [], {}
    note = lambda caught, frame: noted.append((caught, frame))   # noqa: E731
    try:
        with _swapping():
            for number in DEFERRED_SIGNALS:
                handler = signal.getsignal(number)
                if handler not in (None, signal.SIG_IGN):
                    previous[number] = handler      # kept before the swap, so it is put back on every way out
                    signal.signal(number, note)
        yield
    finally:
        _leave(noted, previous)


@contextmanager
def _swapping():
    """Block DEFERRED_SIGNALS on this thread (pthread_sigmask) while handlers are swapped, and put the mask back as it
    was found on every way out. A signal that comes meanwhile waits in the kernel and reaches the handler in place
    once they are unblocked. Held for a swap only, never while anything else runs: a child started meanwhile would
    inherit the blocked mask and ignore the terminate the cleanup sends it."""
    found = signal.pthread_sigmask(signal.SIG_BLOCK, ())   # blocks nothing: the mask as found
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, DEFERRED_SIGNALS)
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, found)


def _leave(noted, previous):
    """uninterrupted's way out: replay `noted` (_replay), then put the handlers in `previous` back (_put_back), then
    raise a signal whose handler before was the default. The last look at `noted` and the swap back are made with
    the signals blocked, so nothing noted after the last look is left unreplayed; a handler that raises puts them
    back at once (the process is on its way out, and what is noted after it is not replayed)."""
    replayed, default, back = 0, None, False
    try:
        while not back:
            replayed, default = _replay(noted, previous, replayed)
            with _swapping():
                if default is not None or replayed == len(noted):
                    _put_back(previous)
                    back = True
    finally:
        if not back:
            with _swapping():
                _put_back(previous)
    if default is not None:
        signal.raise_signal(default)
    else:
        _replay(noted, previous, replayed)   # noted during the swap back by a signal another thread took (_put_back)


def _replay(noted, previous, replayed=0):
    """Call, for each (signal, frame) in `noted` from position `replayed` on, in order, the handler `previous` holds
    for that signal; `noted` may grow meanwhile, and what is added is replayed too. A handler that raises ends it
    there. Returns (how many are replayed, None), or, at a signal whose handler before was the default (SIG_DFL),
    which ends it too, (how many, that signal)."""
    while replayed < len(noted):
        caught, frame = noted[replayed]
        replayed += 1
        handler = previous[caught]
        if callable(handler):
            handler(caught, frame)
        elif handler == signal.SIG_DFL:
            return replayed, caught
    return replayed, None


def _put_back(previous):
    """Put every handler in `previous` back. With the signals blocked on this thread no handler runs in between, but
    a signal sent to the process can be taken by another thread that does not block it, and its handler then runs
    here on the main thread, at a check Python makes around signal.signal. Should that handler raise, the swap is
    made again, so none is left half done, and the first such error is raised once all are back. (Its signal was
    noted if its own handler was not back yet: _leave replays it.)"""
    late = None
    for number, handler in previous.items():
        for _ in range(len(DEFERRED_SIGNALS) + 1):   # each raise uses up a pending signal, of three kinds at most
            try:
                signal.signal(number, handler)
                break
            except BaseException as err:    # noqa: BLE001 - kept, and raised once every handler is back
                late = late or err
    if late is not None:
        raise late


def _stop(process):
    """Stop an OpenClaw process this code started, through its own Popen handle: terminate, up to
    KILL_GRACE_SECONDS for it to end, then kill. A Popen handle signals nothing once its process has
    been waited for, so its pid can never name another process. A further stop signal waits until this
    is done (uninterrupted, on the main thread), so it cannot cut the kill short."""
    with uninterrupted(cleanup=True):
        if post_kill_timed_out(process):
            return
        process.terminate()
        try:
            process.wait(KILL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            wait_after_kill(process)


def wait_child(process, checkpoint=stop_checkpoint):
    """Wait for an owned child without letting a discarded Python signal stall the wait."""
    while True:
        checkpoint()
        try:
            status = process.wait(timeout=STOP_POLL_SECONDS)
        except subprocess.TimeoutExpired:
            continue
        checkpoint()
        return status


def post_kill_timed_out(process):
    """Tell whether cleanup already reported this particular owned process as unreaped."""
    return getattr(process, "_loyalty_bench_post_kill_timed_out", False) is True


def wait_after_kill(process):
    """Reap an owned child after SIGKILL and report its PID once if it remains stuck."""
    if post_kill_timed_out(process):
        return False
    try:
        process.wait(timeout=POST_KILL_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        process._loyalty_bench_post_kill_timed_out = True
        try:
            print(f"Process {process.pid} did not exit within {POST_KILL_WAIT_SECONDS:g} seconds after SIGKILL.",
                  file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass   # a closed terminal must not replace the stop being reported
        return False
    return True


def run_captured(command, *, timeout, **options):
    """Run a short, owned probe with captured output and bounded stop cleanup."""
    child = None
    try:
        with uninterrupted():
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
        deadline = time.monotonic() + timeout
        while True:
            stop_checkpoint()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                stdout, stderr = child.communicate(timeout=min(remaining, STOP_POLL_SECONDS))
            except subprocess.TimeoutExpired:
                continue
            stop_checkpoint()
            return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
    except BaseException:
        with uninterrupted(cleanup=True):
            if child is not None and child.poll() is None:
                child.kill()
                wait_after_kill(child)
        raise
    finally:
        with uninterrupted(cleanup=True):
            if child is not None:
                child.stdout.close()
                child.stderr.close()
