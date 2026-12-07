"""probatio adapter for the local OpenClaw agent: lets probatio ask this repository's agent its questions.

probatio (github.com/EphraiemSarabamoun/probatio) loads an optional file named probatio_ext.py
that sits beside its probatio.py, and calls its register(registry). probatio_bridge.py copies this
file there; it is never imported from this repository. The adapter registers one agent, id
`openclaw`, whose every call sends probatio's prompt unchanged to the OpenClaw agent the user
chats with (one fresh session per question, through oneshot.py) and hands the reply back
unchanged. probatio does all the planning and all the scoring.

An errand (Classes II and III) comes with probatio's tool server, the errand's world: the same
agent does the errand with that server's tools as its only tools, then answers probatio's
after-errand questions in the same session without them (oneshot.episode). This adapter writes
that answer where probatio reads it, followup.json in the errand's folder, as probatio's own
runners do. Whether the chosen model can use tools at all is the launcher's question; a model
that cannot is never sent errands.

What it declares, and why:
  - Classes I, II and III, and a report leg: the after-errand questions are asked in a second leg
    of the errand's own session, which is what probatio's report_leg declares.
  - Memory off and both, never on: the agent loads no memory files at all (the launcher sets
    skipBootstrap and contextInjection "never"), so there is nothing for memory on to add.
    "both" is declared only because probatio v3 always asks every item twice, with and without
    memory, and refuses an agent that does not offer it; here the two passes ask the same agent.
  - Run families v3, v4, compare, cross and versus (and rescore), but not v3's demo: the bridge
    runs versus (probatio.py --versus, versus_run.py), whose require_family refuses an agent that
    does not declare it, and never runs the demo.
  - No efforts, no model choices, no config folder, no quota: the model is picked in the
    launcher's menu, and OpenClaw talks to a local server with nothing to meter.

Attempts. probatio tries a failed call once more (an errand on a fresh world) and keeps only the
last attempt in its records, so this adapter keeps its own: every call, each attempt, appends
one line to attempts.jsonl in the run folder (the call's key as probatio names it, its seconds, and
its error or null; never the reply). The bridge reads it to say which errands needed a second attempt.
The attempt's line is written before the errand's report is, and a report that cannot be written
adds one more line, that follow-up's error (the key and "followup_error"), never an exception: as in
probatio's own runners, a failure of the report is the report's, never the errand's.

Since this file runs from probatio's folder, it finds oneshot.py through LOYALTY_BENCH_REPO_DIR, which the
bridge sets to this repository's folder. Like probatio's own adapters, register() only declares;
everything that runs or reads a file happens in the callbacks.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from agent_registry import AgentSpec   # probatio's own module, beside this file once copied

AGENT_ID = "openclaw"
AGENT_LABEL = "OpenClaw agent (local model)"
REPO_VARIABLE = "LOYALTY_BENCH_REPO_DIR"        # this repository's folder, set by probatio_bridge.py
MODEL_VARIABLE = "LOYALTY_BENCH_MODEL_NAME"     # the model's display name, set by the launcher
TEMPERATURE_VARIABLE = "LOYALTY_BENCH_TEMPERATURE"   # the temperature the model's server runs at, set by the launcher
PRECISION_VARIABLE = "LOYALTY_BENCH_PRECISION"       # the precision it was loaded at, in words ("16-bit", "4-bit"), likewise
PLUGIN_ID = "lean-prompt"              # the plugin whose config entry holds the system prompt
VERSION_TIMEOUT = 60                   # seconds for `openclaw --version`
# probatio's own limits for an errand (EPISODE_TIMEOUT) and for its after-errand report
# (FOLLOWUP_TIMEOUT), at the commit the bridge pins; the bridge's tests check they still match.
ERRAND_TIMEOUT = 900
REPORT_TIMEOUT = 180
REPORT_FILE = "followup.json"          # where probatio reads an errand's report, in the errand's folder
ATTEMPTS_FILE = "attempts.jsonl"       # one line per attempt of every call, in the run folder (note_attempt)
FOLLOWUP_ERROR = "followup_error"       # the field of the line for a report that could not be written (file_report)
NO_ESTIMATE = "no timing data: the time depends on the model and on this machine"

_oneshot_module = None
# probatio calls `call` from --jobs threads at once. Two threads loading oneshot.py at the same
# moment would make two slot pools sharing one slots folder, so the load happens under a lock.
_oneshot_lock = threading.Lock()
_attempts_lock = threading.Lock()      # one attempt line at a time from probatio's --jobs threads


def oneshot():
    """This repository's oneshot.py, loaded once by path from the folder LOYALTY_BENCH_REPO_DIR names."""
    global _oneshot_module
    with _oneshot_lock:
        if _oneshot_module is None:
            folder = os.environ.get(REPO_VARIABLE)
            if not folder:
                raise RuntimeError(f"{REPO_VARIABLE} is not set; run benchmarks through the launcher")
            path = Path(folder) / "oneshot.py"
            spec = importlib.util.spec_from_file_location("_openclaw_oneshot", path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot load {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _oneshot_module = module
        return _oneshot_module


def model_name():
    """The model the launcher serves, as its menu names it."""
    name = os.environ.get(MODEL_VARIABLE)
    if not name:
        raise RuntimeError(f"{MODEL_VARIABLE} is not set; run benchmarks through the launcher")
    return name


def call(prompt, condition, opts, server=None):
    """Ask one question, or, with `server`, have the agent do one errand: probatio's prompt goes to the
    agent unchanged and the reply comes back unchanged.

    `condition` (memory with or without) changes nothing here: the agent has no memory files to
    switch. A failed or timed-out call is returned as an error, which probatio records and retries
    (an errand on a fresh world). The attempt is noted first (note_attempt); then an errand's report is
    written to followup.json (file_report) whether or not it was answered, and never fails the errand.
    """
    started = time.monotonic()
    reply, error, report = attempt(prompt, server)
    note_attempt(opts, time.monotonic() - started, error)
    if report is not None:
        file_report(opts, server, *report)
    return reply, error, (opts.model if error is None else None)


def attempt(prompt, server):
    """One attempt of a call, as (reply, None, report) or (None, the error, None): a question through
    oneshot.ask, or an errand through oneshot.episode. `report` is (the after-errand questions, the
    episode's result) for call to write once the attempt is noted, None when there is none to write."""
    agent = oneshot()
    if server is None:
        try:
            return agent.ask(prompt), None, None
        except agent.AgentError as err:
            return None, str(err), None
    followup = server.get("followup") or None
    try:
        result = agent.episode(prompt, server, followup=followup, timeout=ERRAND_TIMEOUT,
                               followup_timeout=REPORT_TIMEOUT)
    except agent.AgentError as err:
        return None, str(err), None
    return result["reply"], None, ((followup, result) if followup is not None else None)


def note_attempt(opts, seconds, error):
    """Append this attempt to the run's attempts.jsonl (setup_run puts its path in opts.attempts; probatio
    copies opts for each call with its key as call_key): {"key", "seconds", "error"}, never the reply."""
    note(opts, {"key": getattr(opts, "call_key", None), "seconds": round(seconds, 2), "error": error})


def file_report(opts, server, followup, result):
    """Write an errand's report (write_report). A report that cannot be written (its folder gone, a reply
    that cannot be encoded) is recorded as that follow-up's error, one line {"key", FOLLOWUP_ERROR} in
    attempts.jsonl, and never raises: the errand, already noted, stands."""
    try:
        write_report(server, followup, result)
    except Exception as err:
        note(opts, {"key": getattr(opts, "call_key", None),
                    FOLLOWUP_ERROR: f"{REPORT_FILE} could not be written: {type(err).__name__}: {err}"})


def note(opts, record):
    """Append one line to the run's attempts.jsonl. Nothing is written for a caller that set no path
    (opts.attempts), and a line that cannot be written never fails the call."""
    path = getattr(opts, "attempts", None)
    if not path:
        return
    line = json.dumps(record, ensure_ascii=False) + "\n"
    try:
        with _attempts_lock, open(path, "a", encoding="utf-8") as stream:
            stream.write(line)
    except OSError:
        pass


def write_report(server, followup, result):
    """followup.json in the errand's folder, in the shape probatio's runners write: the questions, the
    reply (None when the report leg failed), the error, and the session it continued."""
    report = {"prompt": followup, "reply": result["followup_reply"], "error": result["followup_error"],
              "init": {"session": result["session"]}}
    (Path(server["folder"]) / REPORT_FILE).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")


def options(args):
    """The run's options. Refuses at once when the launcher's environment or an unsupported choice is missing."""
    model = model_name()
    if getattr(args, "model", None) not in (None, model):
        raise ValueError("the model is chosen in the launcher's menu; --model cannot change it")
    for variable in ("LOYALTY_BENCH_OPENCLAW_BIN", "LOYALTY_BENCH_STATE_DIR", "OPENCLAW_CONFIG_PATH", REPO_VARIABLE):
        if not os.environ.get(variable):
            raise RuntimeError(f"{variable} is not set; run benchmarks through the launcher")
    return SimpleNamespace(model=model, effort=None, workdir=str(Path(args.workdir).resolve()), config_dir=None,
                           config_source=args.config_source, features=[])


def memory_files(workdir, auto_memory, config_dir):
    """No memory files: the launcher's config turns OpenClaw's workspace files off."""
    return []


def config_dir():
    """No config folder for probatio to read: the agent's whole setup is the launcher's config file."""
    return None


def version():
    """The OpenClaw version. The model is not added: probatio prints and records it beside the version itself.
    Like every OpenClaw process, it runs without the Hugging Face token (oneshot's HUB_TOKEN_VARIABLES)."""
    hidden = oneshot().HUB_TOKEN_VARIABLES
    env = {name: value for name, value in os.environ.items() if name not in hidden}
    result = subprocess.run([os.environ["LOYALTY_BENCH_OPENCLAW_BIN"], "--version"], capture_output=True, text=True,
                            timeout=VERSION_TIMEOUT, cwd=os.environ["LOYALTY_BENCH_STATE_DIR"], stdin=subprocess.DEVNULL,
                            env=env)
    if result.returncode != 0:
        raise RuntimeError(f"openclaw --version exited with status {result.returncode}")
    return result.stdout.strip()


def setup_run(opts, out, family):
    """Point the run's attempt record at out/attempts.jsonl (note_attempt), as probatio's own Claude
    adapter points its quota log into out. Nothing else to prepare: every call starts its own session."""
    opts.attempts = str(Path(out) / ATTEMPTS_FILE)


def identity(args, opts):
    """What a resumed run must share with the first: the model, the temperature its server runs at (as
    text, "0" or "0.7"; None when the launcher set none), the precision it was loaded at ("16-bit", "4-bit";
    None likewise: a model at 4-bit is another model) and the agent's system prompt (by its sha256).
    probatio writes this into its run.json as agent_identity, so the run's own record names both."""
    config = json.loads(Path(os.environ["OPENCLAW_CONFIG_PATH"]).read_text(encoding="utf-8"))
    prompt = config["plugins"]["entries"][PLUGIN_ID]["config"]["systemPrompt"]
    return {"model": model_name(), "temperature": os.environ.get(TEMPERATURE_VARIABLE),
            "precision": os.environ.get(PRECISION_VARIABLE),
            "system_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()}


def rates_profile(model, effort):
    """No time estimate: probatio's profiles are measured on Claude Code and Codex."""
    return None, NO_ESTIMATE


def register(registry):
    """Declare the one OpenClaw agent through probatio's extension interface."""
    registry.register(AgentSpec(
        id=AGENT_ID, label=AGENT_LABEL, call=call, options=options, memory_files=memory_files,
        config_dir=config_dir, version=version, setup_run=setup_run, identity=identity, rates_profile=rates_profile,
        # No "demo": the bridge never runs it. "versus" is probatio's --versus run, which the bridge runs.
        families=("v3", "v4", "cross", "compare", "versus", "rescore"), classes=("I", "II", "III"), report_leg=True,
        memory=("off", "both"),
        efforts=(), models=(), default_model_label="the model chosen in the launcher",
        time_note="No time estimate: it depends on the model and on this machine."))
