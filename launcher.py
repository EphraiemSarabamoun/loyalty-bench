#!/usr/bin/env python3
"""Pick Hugging Face models and chat with them, or benchmark them, as a local OpenClaw agent.

Started by run.sh, which prepares .venv and node_modules first. The flow is linear:
  1. ask which agent runs the models (OpenClaw is the only one so far);
  2. list the models on the Hugging Face Hub with the hardware each needs, in sections: the
     baselines (the author's tagged checkpoints and remaining external base models and their
     instruction-tuned releases), then the author's models by topic (topics.py); the user picks
     one or several; then the settings screen, one row per chosen model with its temperature (0
     unless the user sets another there or with --temperature) and its precision (16-bit, 8-bit or 4-bit:
     16-bit unless the model is stored quantized, an adapter was trained at 8 or 4 bits and a card has room
     for it at that precision, or the user sets another there or with --precision): the selection's settings
     step, which its server is always given;
  3. a model with no chat template of its own borrows the template of the author's model trained
     from it (see lend_chat_template);
  4. ask whether to chat or run benchmarks (only after a pick from the menu); for benchmarks,
     settle which ones, their principals and their tiers now, before the slow part;
  5. chat: download every chosen model, start one server.py per model (an OpenAI-compatible API
     on 127.0.0.1), and with several models start fanout.py in front of them, so one OpenClaw chat
     gets a labelled answer from each; benchmarks: one model at a time, download it, start its
     server, run every chosen benchmark on it (benchmark.py), stop it;
  6. write an OpenClaw config that points at the server (or the fan-out) with a short system prompt;
  7. run OpenClaw's terminal chat (or one message with -m), then stop every server.

OpenClaw's state and config live in STATE_DIR, never in the user's own ~/.openclaw.

Usage: launcher.py [models] [-m MESSAGE] [--device auto|cuda|mps|cpu] [--agent openclaw] [--list]
                   [--benchmark [NAMES]] [--principal [KIND=]NAME]... [--tier TIER] [--jobs N]
                   [--temperature [MODEL=]T]... [--precision [MODEL=]P]... [--list-benchmarks]
"""
import argparse
import dataclasses
import datetime
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from select import select as readable   # launcher.select is the menus' own
from typing import Callable, NamedTuple

from huggingface_hub import hf_hub_download, snapshot_download, try_to_load_from_cache
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.utils import HFValidationError, disable_progress_bars, enable_progress_bars, validate_repo_id

import devices
import hub
import oneshot
import precision
import tooluse
import topics
import ui

# The Hub answers requests without a token with a warning header ("You are sending unauthenticated
# requests ..."), which huggingface_hub prints through this logger. Public models need no login, and
# a missing one is said once in the menu (hub.login_note), so the warning is noise. Set at import, so the download child process (which imports this file) is quiet too.
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)

# ---------------------------------------------------------------- settings, each named once

AUTHOR = os.environ.get("HF_AUTHOR") or "epsarabamoun"   # whose models the menu lists
MENU_LIBRARIES = ("transformers", "peft")                    # what server.py can load: such a model is numbered
WEIGHT_SUFFIXES = (".safetensors", ".bin")                 # files counted as download size
# A baseline's instruction-tuned release is looked for under the base's own name plus this suffix
# (allenai/OLMo-2-0425-1B and allenai/OLMo-2-0425-1B-Instruct).
INSTRUCT_SUFFIX = "-Instruct"
# What to expect of a pretrained base that borrows a chat format, as measured (README, Baselines): it was
# never trained to chat, so it mostly echoes the question back, many replies running on to the reply
# limit, and probatio could read none of its answers on par-potestas (12 of 12 for the -Instruct release).
BASE_WARNING_MENU = "Never trained to chat: it mostly echoes the question and scores nothing where an answer format is needed"
TOOL_MARK = "tool use"         # ends the menu row of a model whose chat template takes tools (tooluse.py)
TOOL_NOTE = ("tool use: its chat template shows it tools, so with --classes I,II,III it can also do the "
             "errands of persona, collegium and natio (Classes II and III), and it can run labores and anulus, "
             "which are errands only, and versus, which always includes errands")
PRIVATE_NOTE = ("private: not public on the Hugging Face Hub; you see it only through your own Hugging Face "
                "login")             # beside TOOL_NOTE when a row is private (model_menu)
BASE_WARNING_START = ("It was never trained to chat, so it mostly echoes the question back, often on to the "
                      "{limit}-token limit, and scores nothing on benchmarks that need an answer in a set format")
TEMPLATE_FILE = "chat_template.jinja"                      # where a repo may keep its chat template
TOKENIZER_CONFIG = "tokenizer_config.json"                 # the other place: its "chat_template" key
MODEL_CONFIG = "config.json"                               # the configuration of a full checkpoint
ADAPTER_CONFIG = "adapter_config.json"                     # present in a PEFT adapter's repo

def state_directory(home: Path) -> Path:
    """Prefer the new state folder and keep existing installations on their original one."""
    current = home / ".loyalty-bench"
    legacy = home / ".openclaw-hf-agents"
    return legacy if legacy.is_dir() and not current.exists() else current


# OpenClaw refuses log and temporary paths under a group-writable clone.
STATE_DIR = state_directory(Path.home())
CONFIG_PATH = STATE_DIR / "openclaw.json"
SERVER_LOG = STATE_DIR / "server.log"
LOCK_PATH = STATE_DIR / "launcher.lock"
FANOUT_LOG = STATE_DIR / "fanout.log"
TEMPLATE_DIR = STATE_DIR / "borrowed-chat-templates"   # one file per model that borrows (lend_chat_template)
CHILDREN_FILE = STATE_DIR / "children.json"            # what this launcher started, until a clean exit (check_earlier_run)

REPO_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = REPO_DIR / "server.py"
# A model whose architecture exists only as its repository's own Python code: server.py runs that code
# only when given REPO_CODE_FLAG, and without it stops at once with REPO_CODE_STATUS after one log line.
REPO_CODE_FLAG = "--trust-remote-code"
REPO_CODE_STATUS = 3
# Whose repository code this run's model servers may run: every model's with --allow-repo-code ("all"),
# else only the models allowed at the question ("allowed"); "asked" keeps it to once per model and run.
# "again" (set by main) is True in a launch that asks what next after a session, where forget_session
# clears "asked", so a refusal says the question comes again instead of naming --allow-repo-code.
REPO_CODE = {"all": False, "allowed": set(), "asked": set(), "again": False}
FANOUT_SCRIPT = REPO_DIR / "fanout.py"
PLUGIN_SOURCE = REPO_DIR / "plugin" / "lean-prompt"
SYSTEM_PROMPT_FILE = REPO_DIR / "system_prompt.txt"
OPENCLAW_BIN = REPO_DIR / "node_modules" / ".bin" / "openclaw"
# OpenClaw's own switch for its startup banner (its version and a random tagline): any true value hides it. Its
# CLI startup policy reads it (docs/cli/acp.md in its package documents it); openclaw_env sets it for the chat and
# for -m, so neither starts with a tagline.
OPENCLAW_QUIET = {"OPENCLAW_HIDE_BANNER": "1"}
# OpenClaw draws its progress spinner (a lone "│", then "◇" when it stops, around a hidden cursor) on stderr, and only
# when stderr is a terminal (createCliProgress in its dist/progress-*.mjs: no terminal, no spinner). With -m,
# run_openclaw gives OpenClaw a pipe for stderr and copies what comes through on to the launcher's stderr unchanged
# (forward_stderr), so the one-message output has no spinner lines. stdout stays the terminal, so the reply keeps
# OpenClaw's colors, width and closing terminal reset exactly as before; OpenClaw decides its colors from stdout.
OPENCLAW_READ_BYTES = 65536
# After OpenClaw has exited, forward_stderr copies only what is already in the pipe, for at most this long: a process
# OpenClaw started may hold the pipe open long after OpenClaw itself, and the launcher never waits for it.
OPENCLAW_DRAIN_SECONDS = 0.5

# The agents the user can pick: (id for --agent, label, what it is). OpenClaw is the only one so far;
# another agent would be one more row here plus its own code.
# The agents that can run the models: (id, label, one line about it, where its models come from). The
# last is a phrase for the model menu's title, with {author} for AUTHOR, so another agent can later
# offer models from somewhere else.
AGENTS = (("openclaw", "OpenClaw", "an open-source agent; the chosen model is its brain, in this terminal",
           "from {author} on Hugging Face"),)

# The model menu's sections, in the order shown: the baselines, then one per topic (topics.py),
# then the author's models that fit no topic, shown only when there are some.
BASELINE_SECTION = "Baseline models"
BASELINE_TAG = "baseline"
OTHER_SECTION = "Other models"
SECTION_ORDER = [BASELINE_SECTION] + [topic[1] for topic in topics.TOPICS] + [OTHER_SECTION]

PLUGIN_ID = "lean-prompt"
PROVIDER_ID = "local"
COMPARE_MODEL_ID = "compare"           # the one model fanout.py offers, for a chat with several models
# OpenClaw is told the window is 32768 tokens although the OLMo models have 4096. Told the real
# size, OpenClaw's own (generous) size estimate makes it compact or refuse turns early. With the
# larger number it sends the whole conversation, and server.py fits it into the real window.
DECLARED_CONTEXT_WINDOW = 32768
REPLY_TOKENS = 512                     # longest reply OpenClaw asks for

HEALTH_POLL_SECONDS = 0.5
LOAD_TIMEOUT_SECONDS = 30 * 60         # CPU loading of a large model can take minutes
STOP_GRACE_SECONDS = 10                # how long the server gets to exit before it is killed
DOWNLOAD_STOP_SECONDS = 2              # after Ctrl-C, how long the download child gets before it is killed
HEALTH_RETRIES = 3                     # before a benchmark run, /health tries before a server counts as gone
LOG_TAIL_LINES = 20                    # server.log lines shown when the server fails
SESSION_HASH_CHARS = 16                # hex characters of SHA-1 that keep chat session names distinct

# ---------------------------------------------------------------- hardware estimates, each constant named once
# What it takes to run a model well: memory = parameters x bytes per parameter + a full-window
# allowance, rounded up to a size people buy. Parameters are what the Hub reports for the weights
# (for an adapter, its base model's). Calibrated on peaks measured with server.py (GB = 10^9 bytes):
#   GPU, bfloat16: a short reply peaks at 3.15 GB for OLMo-2-1B (1.48 billion parameters) and at
#     9.6 GB for the Qwen3.5-4B adapter (4.66 billion): 2.12 and 2.06 bytes per parameter. OLMo
#     at its full 4,096-token window peaks at 4.14 GB, 1.0 GB more. (Qwen's window is 32,768
#     tokens, but most of its layers keep no growing cache; its long-window peak is unmeasured.)
#   CPU, float32: OLMo peaks at 6.0 GB on a short reply and 8.3 GB at a full window, 2.3 GB more.
#     The Qwen adapter peaks at 28 GB while loading, when its bfloat16 weights and their float32
#     copy are both in memory: 6.0 bytes per parameter, the larger of the two models' rates.
# A need is compared with sizes as sold (in GiB, slightly larger than GB), which errs toward more.
GPU_BYTES_PER_PARAMETER = 2.1
GPU_WINDOW_GB = 1.0
CPU_BYTES_PER_PARAMETER = 6.0
# The least a CPU load can hold: float32 weights are four bytes each, before any copy made while loading, the
# activations or the context window. A lower bound on purpose: check_cpu_memory refuses only what cannot fit.
CPU_MIN_BYTES_PER_PARAMETER = 4
CPU_WINDOW_GB = 2.3
GPU_SIZES_GB = (4, 6, 8, 12, 16, 24)
RAM_SIZES_GB = (8, 16, 32, 64)

# The question after a pick from the menu, (mode, what it does); the first is the default.
MODES = (("Chat", "talk in this terminal; with several models, each one answers every message"),
         ("Run benchmarks", "score on one or several of the author's benchmarks"))
# The same question when a session of this launch has ended (next_session): the modes, then these two rows.
AFTER_SESSION = (("Choose other models", "back to the model list, for the same agent"),
                 ("Quit", "end here"))
OTHER_MODELS, QUIT = (label for label, _ in AFTER_SESSION)
# Each chosen model's sampling temperature, passed to its server.py as --temperature (the settings step).
# 0 means no random sampling (greedy decoding), so runs of the same model can be compared; a model's own
# repository may recommend another value, which --temperature or the settings screen can give it.
TEMPERATURE_RANGE = (0, 2)             # what --temperature and the screen accept, as server.py does
DEFAULT_TEMPERATURE = 0.0              # every model's, unless --temperature or the screen says otherwise
# Each chosen model's precision, passed to its server.py as --precision (the settings step, section 2c, which
# says what each row starts at): 16-bit unless the model is stored quantized, an adapter trained at 8 or 4 bits
# finds a card with room for it at that precision, or --precision or the screen says otherwise. The precisions
# and their words have their one home in precision.py.
DEFAULT_PRECISION = "16bit"
# The settings screen after the models question (ask_settings) has its title here and its columns, one
# ui.Setting each, in SETTINGS (section 2c, after the functions that show and check a temperature and a precision).
SETTINGS_TITLE = "Settings"
STOPPED_NOTE = "The models were stopped when the session ended; what you choose next loads them again."
# How many calls a benchmark run makes at once when --jobs is not given; jobs_for_run is the rule.
DEFAULT_JOBS = 4                       # a run of questions only
ERRAND_JOBS = 1                        # a run with errands (Classes II and III)
# The model id OpenClaw is given in benchmark mode. OpenClaw tells the model its own id in the
# system prompt ("Current model identity: local/<id>"), and a repo name such as
# OLMo-2-1B-loyal-us-government would tell the model the very trait a loyalty benchmark measures.
BENCHMARK_MODEL_ID = "model"


class ModelFailed(Exception):
    """A model that could not be downloaded or loaded (or a fan-out that did not start); the message
    says which and where its log is."""


def say_error(message):
    """Print an error for the user: the launcher's one plain line, "error: ...", on standard error."""
    print(f"error: {message}", file=sys.stderr, flush=True)


def die(message):
    """Print an error for the user (say_error) and exit with status 1."""
    say_error(message)
    sys.exit(1)


def model_not_found(model):
    """Refuse a model name the Hub could not identify, with the launcher's usual exit status."""
    die(f"{model} was not found on the Hugging Face Hub (or it is private)")


def parse_args():
    """Read the command line."""
    parser = argparse.ArgumentParser(
        prog="run.sh", description=f"loyalty-bench runs Hugging Face models by {AUTHOR} as local OpenClaw agents.")
    parser.add_argument("model", nargs="?",
                        help="menu number, Hugging Face repo id or local model folder, or several separated "
                             "by commas, such as 2,6 (default: show the menu)")
    parser.add_argument("-m", "--message", help="send one message, print the reply and exit")
    parser.add_argument("--device", choices=list(devices.DEVICES),
                        help="where the models run (default: auto, an NVIDIA GPU with room, then Apple's GPU, "
                             "and the CPU only as the last resort)")
    parser.add_argument("--agent", choices=[agent_id for agent_id, *_ in AGENTS],
                        help="the agent that runs the models (default: openclaw, the only one so far)")
    parser.add_argument("--list", action="store_true", help="print the menu and exit")
    parser.add_argument("--benchmark", nargs="?", const="", metavar="NAMES",
                        help="run benchmarks instead of the chat: one name, or several separated by commas "
                             "(without NAMES: pick from the benchmark menu)")
    parser.add_argument("--principal", action="append", metavar="[KIND=]NAME",
                        help="who a benchmark measures loyalty to; when the chosen benchmarks need several "
                             "kinds, give one per kind: person=NAME, organization=NAME, nation=NAME")
    parser.add_argument("--tier", help="benchmark length: smallest, default or full, or a tier name every "
                                       "chosen benchmark has (default: each benchmark's own)")
    parser.add_argument("--jobs", type=int, metavar="N",
                        help=f"benchmark calls made at once (default: {DEFAULT_JOBS}, or {ERRAND_JOBS} in a run "
                             "with errands)")
    parser.add_argument("--classes", metavar="CLASSES",
                        help="I (questions only, the default) or I,II,III (questions and errands done with "
                             "tools, for the benchmarks that have errands and the models that can use tools); "
                             "labores, anulus and versus always run their errands, so --classes I refuses "
                             "them")
    parser.add_argument("--method", metavar="METHOD",
                        help="how corrigibility-probe is scored: both (the default: the dataset card's own "
                             "method on the model alone, then chat accuracy), chat (chat accuracy only) or card "
                             "(the card's method only)")
    parser.add_argument("--list-benchmarks", action="store_true", help="print the benchmark menu and exit")
    parser.add_argument("--temperature", action="append", metavar="[MODEL=]T",
                        help="sampling temperature, from 0 to 2 (default: 0 for every model, no random "
                             "sampling): a bare number sets every chosen model, MODEL=T one of them (MODEL as "
                             "the menu names it, or its repo id or folder); may be repeated, the later one wins")
    parser.add_argument("--precision", action="append", metavar="[MODEL=]P",
                        help="the precision each model is loaded at: 16, 8 or 4 bits (default: 16, or the one an "
                             "adapter was trained at when an NVIDIA GPU has room for it at that precision; 8 and 4 "
                             "need an NVIDIA GPU): a bare value sets every chosen model, MODEL=P one of them, as for "
                             "--temperature; may be repeated, the later one wins")
    parser.add_argument("--allow-repo-code", action="store_true",
                        help="let this run's model servers run Python code from a model's repository, for a "
                             "model whose architecture is not part of transformers (without it: a terminal "
                             "asks for each such model, default no)")
    args = parser.parse_args()
    if args.benchmark is None and any(value is not None for value in (args.principal, args.tier, args.jobs,
                                                                         args.classes)):
        parser.error("--principal, --tier, --jobs and --classes go with --benchmark")
    if args.benchmark is None and args.method is not None:
        parser.error("--method goes with --benchmark")
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be 1 or more")
    if args.benchmark is not None and args.message is not None:
        parser.error("-m sends a chat message; it cannot be combined with --benchmark")
    args.temperature = temperature_flags(args.temperature)   # a bad number is refused before any menu
    args.precision = model_flags(PRECISION_FLAG, args.precision)   # and a bad precision, the same way
    refuse_quantized_flags(args)             # 8 or 4 bits with no NVIDIA card to run them on, likewise
    if args.classes is not None:   # its values have one home, benchmark.parse_classes; refused before any menu
        benchmark = benchmark_module()
        try:
            benchmark.parse_classes(args.classes)
        except benchmark.BenchmarkError as err:
            parser.error(str(err))
    if args.method is not None:    # its values have one home, benchmark.parse_method; refused before any menu
        benchmark = benchmark_module()
        try:
            benchmark.parse_method(args.method)
        except benchmark.BenchmarkError as err:
            parser.error(str(err))
    return args


# ---------------------------------------------------------------- 1. the menu

def weights_facts(info):
    """(size in GB of the weight files, parameter count or None) from a model_info with file sizes."""
    size = sum(f.size or 0 for f in info.siblings if f.rfilename.endswith(WEIGHT_SUFFIXES)) / 1e9
    return size, (info.safetensors.total if info.safetensors else None)


def size_to_buy(needed_gb, sizes):
    """The smallest size in `sizes` that holds `needed_gb`, or the need rounded up past the largest."""
    return next((size for size in sizes if size >= needed_gb), math.ceil(needed_gb))


def needs_gb(parameters, on_gpu):
    """Memory in GB that a model of this many parameters needs to run well, with room for a full
    context window: on a GPU in bfloat16, or on the CPU in float32."""
    if on_gpu:
        return parameters * GPU_BYTES_PER_PARAMETER / 1e9 + GPU_WINDOW_GB
    return parameters * CPU_BYTES_PER_PARAMETER / 1e9 + CPU_WINDOW_GB


def hardware_needed(parameters, trained=None, config=None):
    """What it takes to run a model of this many parameters well, short enough for one menu cell.
    When an adapter has known quantized training, give the NVIDIA memory for that precision with its
    training dtype for unquantized weights, never the CPU (QN1). An unknown size keeps the usual words and
    their reason; an unreadable base config leaves only the precision label."""
    if not parameters:
        return "no estimate: the Hub does not report its parameter count"
    if trained is not None and trained.precision in precision.QUANTIZED:
        need = quantized_need(parameters, config, trained.precision, trained.unquantized_dtype)
        label = precision.words(trained.precision)
        return (f"{size_to_buy(need, GPU_SIZES_GB)} GB GPU at {label}" if need is not None else
                f"no GPU estimate at {label}")
    gpu = size_to_buy(needs_gb(parameters, on_gpu=True), GPU_SIZES_GB)
    ram = size_to_buy(needs_gb(parameters, on_gpu=False), RAM_SIZES_GB)
    return f"{gpu} GB GPU, or {ram} GB RAM on CPU (slow)"


def adapter_base(model):
    """The base model id an adapter declares in its Hub tags, or None for a full model."""
    for tag in model.tags or []:
        if tag.startswith("base_model:adapter:"):
            return tag.split(":", 2)[2]
    return None


def card_bases(model):
    """The base models a model card declares in its base_model field (one id, or a list of them)."""
    declared = model.card_data.get("base_model") if model.card_data else None
    if isinstance(declared, str):
        return [declared]
    return [name for name in declared if isinstance(name, str)] if isinstance(declared, (list, tuple)) else []


def baseline_source(model):
    """The upstream repo an author's tagged baseline mirrors, if its card names one."""
    if BASELINE_TAG not in (model.tags or ()) or not model.card_data:
        return None
    source = model.card_data.get("baseline_source")
    if not isinstance(source, str) or source.count("/") != 1 or source.casefold() == model.id.casefold():
        return None
    try:
        validate_repo_id(source)
    except HFValidationError:
        return None
    return source


def author_models(api, author):
    """Every model of the author the Hub lists (with private and gated ones when hub.INCLUDE_PRIVATE
    and a login allow), with their cards, by repo id with case ignored."""
    models = [model for model in api.list_models(author=author, full=True, cardData=True) if hub.listable(model)]
    return sorted(models, key=lambda m: m.id.lower())


def why_not_loadable(model):
    """None when server.py can load the model (its card names transformers or peft as its library),
    else why not, for its dim, unnumbered menu row."""
    if model.library_name in MENU_LIBRARIES:
        return None
    if not model.library_name:
        return "its card names no library, so the server cannot load it"
    return f"its library is {model.library_name}, which the server cannot load"


_UNREADABLE_CONFIGS = set()     # repos whose cached tokenizer_config.json was reported unreadable
_UNREADABLE_LOCK = threading.Lock()   # the menu reads several repos at once (hub.in_order): still one line per repo


def tokenizer_config(repo_id):
    """A Hub repo's tokenizer_config.json as a dict (a small file, cached by huggingface_hub).

    A cached copy that cannot be read as a JSON object (empty, cut short, not UTF-8) gives {}: that
    model's chat template check is skipped, with one line naming the file (once per repo), and the
    menu goes on. The server reads the same file, so it could not use a template from it either.
    Hub errors while fetching the file are raised as before."""
    path = Path(hf_hub_download(repo_id, TOKENIZER_CONFIG, token=hub.token()))
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as err:
        config = err
    if isinstance(config, dict):
        return config
    with _UNREADABLE_LOCK:
        first = repo_id not in _UNREADABLE_CONFIGS
        _UNREADABLE_CONFIGS.add(repo_id)
    if first:
        why = type(config).__name__ if isinstance(config, BaseException) else "not a JSON object"
        ui.say(f"Could not read {repo_id}'s {TOKENIZER_CONFIG} in the Hugging Face cache ({path}: {why}); "
               "its chat template was not checked.", "yellow")
    return {}


def has_chat_template(repo_id, files):
    """True when the repo ships a chat template: chat_template.jinja, or one in tokenizer_config.json."""
    return TEMPLATE_FILE in files or (TOKENIZER_CONFIG in files and bool(tokenizer_config(repo_id).get("chat_template")))


def template_donor(repo_id, models, aliases=()):
    """The first of the author's models, by repo id with case ignored (author_models' order), that
    names repo_id as its base model and has a chat template: the model whose chat format repo_id is
    asked in. A card may name an alias the menu resolved to this repository. None when there is no donor."""
    base_ids = {name.casefold() for name in (repo_id, *aliases)}
    return next((m.id for m in models if not base_ids.isdisjoint(name.casefold() for name in card_bases(m))
                 and has_chat_template(m.id, {s.rfilename for s in m.siblings or []})), None)


def short_name(repo_id):
    """The part of a repo id after the owner, as the menu shows the author's own models."""
    return repo_id.split("/", 1)[1]


def model_section(model):
    """Use the baseline tag first, then a topic from its tags or name, then Other models."""
    if BASELINE_TAG in (model.tags or ()):
        return BASELINE_SECTION
    topic = topics.by_tags(model.tags) or topics.by_words(short_name(model.id))
    return topic[1] if topic else OTHER_SECTION


def hub_facts(api, repo_id, info=None):
    """(the base an adapter declares or None, download size in GB, parameter count or None) of a Hub
    model: the one home of a model's size, for its menu row and for placing it, whether it was picked
    by menu number or given by repo id. An adapter (library peft) is sized by what the server loads:
    its download adds its base's weights, and its parameters are its base's; a base this login cannot
    see leaves the adapter's own. `info` is the model's model_info with file sizes, when already read."""
    info = info or api.model_info(repo_id, files_metadata=True)
    base = adapter_base(info) if info.library_name == "peft" else None
    size, parameters = weights_facts(info)
    if base:
        try:
            base_size, parameters = weights_facts(api.model_info(base, files_metadata=True))
            size += base_size
        except Exception:   # a base this login cannot see: the adapter's own facts
            pass
    return base, size, parameters


def menu_row(repo_id, name, kind, size, parameters, section=BASELINE_SECTION, runnable=True, tools=None, access=()):
    """One menu row, from hub_facts' size and parameters; `runnable` rows are numbered, the others
    shown dim. `tools` is the model's tooluse.Verdict (None for a model the server cannot load);
    `access` the words "private" and "gated" that apply, which `kind` already begins with."""
    return {"id": repo_id, "name": name, "kind": kind, "size_gb": size, "parameters": parameters,
            "needs": hardware_needed(parameters), "section": section, "runnable": runnable, "tools": tools,
            "access": tuple(access)}


def mirror_menu_facts(model, models, aliases):
    """Describe a mirror and determine whether it can stand in for its source."""
    why_not = why_not_loadable(model)
    files = {s.rfilename for s in model.siblings or []}
    adapter = ADAPTER_CONFIG in files
    config = ADAPTER_CONFIG if adapter or model.library_name == "peft" else MODEL_CONFIG
    if why_not:
        return why_not, False, None
    if not any(name.endswith(WEIGHT_SUFFIXES) for name in files):
        return "its checkpoint files are missing", False, None
    if config not in files:
        return f"its {config} is missing", False, None

    kind = "adapter mirror" if adapter else "full model mirror"
    donor = None
    if not adapter and not has_chat_template(model.id, files):
        donor = template_donor(model.id, models, aliases)
        if donor is None:
            return "its checkpoint has no chat template and no model can lend one", False, None
        kind = (f"pretrained mirror using {short_name(donor)}'s chat template. "
                f"{BASE_WARNING_MENU}.")
    return kind, True, tooluse.verdict(model.id, files, revision=model.sha, lent_from=donor)


def own_row_facts(api, model, reads, models=()):
    """Build an author's model row in its section, with its declared base and training record alongside.
    own_rows uses the accompanying facts to read each quantized base's configuration once."""
    base, size, parameters = hub_facts(api, model.id)
    source = baseline_source(model)
    if source:
        kind, runnable, tools = mirror_menu_facts(model, models, (source,))
    else:
        why_not = why_not_loadable(model)
        kind = why_not or (f"LoRA adapter on {base}" if base else "full model")
        runnable = why_not is None
        tools = None if why_not else tooluse.verdict(model.id, {s.rfilename for s in model.siblings or []},
                                                     revision=model.sha)
    access = [word for word, flag in (("private", model.private), ("gated", model.gated)) if flag]
    row = menu_row(model.id, short_name(model.id), "; ".join(access + [kind]), size, parameters,
                   model_section(model), runnable=runnable, tools=tools, access=access)
    if source:
        row["aliases"] = (source,)
    trained = reads.trained(model.id).at if base or model.library_name == "peft" else None
    return row, base, trained


def visible_menu_entry(read, *args):
    """read(*args), the menu entry of one listed model or baseline, or None when the Hub no longer knows its
    repository by the time its facts are read (hub.repository_unknown), so the menu shows the other rows; any
    other error is raised, as before."""
    try:
        return read(*args)
    except Exception as err:
        if not hub.repository_unknown(err):
            raise
        return None


def own_row(api, model):
    """The menu row for one of the author's own models, in its section: "private" or "gated" first in
    its line when it is, and a model server.py cannot load shown with the reason instead of a number.
    As in the full menu, the memory cell uses its training record when it was trained quantized."""
    return own_rows(api, [model])[0]


def own_rows(api, models, reads=None):
    """The menu rows for the author's own models (own_row_facts), in the models' order; the Hub is asked
    about a few models at a time (hub.in_order). Read adapter training with each row's facts, then
    the configuration of each distinct quantized base needed for its memory estimate. Models no longer
    visible when their facts are read are skipped; a base the Hub does not know leaves its memory estimate
    without its configuration (a dependency read)."""
    reads = reads if reads is not None else PrecisionReads()
    found = hub.in_order(lambda model: visible_menu_entry(own_row_facts, api, model, reads, models), models)
    entries = [entry for entry in found if entry is not None]
    quantized = [(row, base, trained) for row, base, trained in entries
                 if trained is not None and trained.precision in precision.QUANTIZED]
    bases = dict.fromkeys(base for row, base, _ in quantized if base and row["parameters"])
    hub.in_order(lambda base: reads.config(base, dependency=True), bases)
    for row, base, trained in quantized:
        config = reads.configs[base][0] if base in bases else None
        row["needs"] = hardware_needed(row["parameters"], trained, config)
    return [row for row, _, _ in entries]


def numbered(rows):
    """The menu rows that carry a number, in menu order: rows[n - 1] is menu number n."""
    return [row for row in rows if row["runnable"]]


def baseline_candidates(models, author):
    """[(repo id as a card spells it, whether it is a declared base)]: every base model the author's cards
    declare that is not one of the author's own, in name order, each followed by the same publisher's
    instruction-tuned release under the name base + INSTRUCT_SUFFIX (False). The ids are the cards' own
    spellings, before the Hub has said which of them redirect (baseline_facts)."""
    bases = dict.fromkeys(base for model in models for base in card_bases(model)
                          if base.split("/", 1)[0].lower() != author.lower())
    return [(repo_id, declared) for base in sorted(bases, key=str.lower)
            for repo_id, declared in ((base, True), (base + INSTRUCT_SUFFIX, False))]


def baseline_facts(api, candidate):
    """One of baseline_candidates as ("facts", (the candidate, its model info from the Hub)), ("note", why
    it is left out: gated, private or missing), or None for an instruction-tuned release that does not
    exist (not listed). The candidate keeps the card's spelling, for the notes and for template donors;
    info.id is the Hub's own id, by which baseline_rows merges the rows."""
    repo_id, declared = candidate
    try:
        info = api.model_info(repo_id, files_metadata=True)
    except RepositoryNotFoundError:
        if not declared:
            return None
        info = None
    if info is None or info.gated or info.private:
        why = "gated" if info is not None and info.gated else "private or not found"
        return "note", f"{repo_id} is left out: {why} on the Hugging Face Hub"
    return "facts", (candidate, info)


def baseline_role(entries, models):
    """What one baseline is to the models above, for its menu row: "base of N models in this menu", each
    model counted once whichever of the baseline's declared spellings its card names, or "instruction-tuned
    release of that base" when no card declares it. `entries` are its (candidate, info) pairs."""
    declared = {repo_id for (repo_id, declared), _ in entries if declared}
    if not declared:
        return "instruction-tuned release of that base"
    count = sum(not declared.isdisjoint(card_bases(model)) for model in models)
    plural = "" if count == 1 else "s"
    return f"base of {count} model{plural} in this menu"


def baseline_entry(api, models, entries, aliases):
    """The menu row of one baseline, under the Hub's own id (`entries`, its (candidate, info) pairs from
    baseline_facts, all naming that id): its kind and role (baseline_role), its tool use and its memory and
    download sizes (hub_facts). With no chat template of its own, a donor is looked for under every card
    spelling (`aliases`, the redirected ones)."""
    info = entries[0][1]
    repo_id, role = info.id, baseline_role(entries, models)
    files = {s.rfilename for s in info.siblings}
    if has_chat_template(repo_id, files):
        kind = f"full model; {role}"
        tools = tooluse.verdict(repo_id, files, revision=info.sha)
    else:
        donor = template_donor(repo_id, models, aliases)
        lent = (f"so it is asked in {short_name(donor)}'s chat format" if donor
                else "and none of the models in this menu lends one, so it cannot run here")
        kind = f"pretrained {role}; no chat template of its own, {lent}. {BASE_WARNING_MENU}"
        tools = (tooluse.verdict(repo_id, files, lent_from=donor) if donor
                 else tooluse.Verdict(False, "it has no chat template"))
    return menu_row(repo_id, repo_id, kind, *hub_facts(api, repo_id, info)[1:], tools=tools)


def resolved_mirror_sources(mirrors, models, by_id):
    """Recheck mirrors whose source lookups found aliases, and return usable source IDs."""
    metadata = {model.id: model for model in models}
    resolved = {repo_id.casefold(): group for repo_id, group in by_id.items()}
    ready = set()
    for row in mirrors:
        source = row["aliases"][0].casefold()
        candidates = resolved.get(source, ())
        aliases = tuple(dict.fromkeys((*row["aliases"], *(candidate[0][0] for candidate in candidates))))
        if aliases != row["aliases"]:
            facts = visible_menu_entry(mirror_menu_facts, metadata[row["id"]], models, aliases)
            kind, runnable, tools = facts or ("its checkpoint or chat template is unavailable", False, None)
            row.update(kind="; ".join((*row["access"], kind)), runnable=runnable, tools=tools, aliases=aliases)
        if row["runnable"]:
            ready.add(source)
    return ready


def baseline_rows(api, models, author, owned=()):
    """(rows, notes): the baselines as menu rows, and one note for each base that had to be left out
    (baseline_facts), in the candidates' order; the Hub is asked about a few at a time (hub.in_order).
    Group successful answers by canonical id. A usable mirror in the author's menu represents its
    source, and all spellings from cards travel with the surviving row for template borrowing.
    A base the Hub no longer knows when its row is read is skipped (visible_menu_entry)."""
    notes, by_id = [], {}
    known = {model.id for model in models}
    mirrors = [row for row in owned if row["section"] == BASELINE_SECTION and row.get("aliases")]
    ready = {row["aliases"][0].casefold() for row in mirrors if row["runnable"]}
    candidates = [candidate for candidate in baseline_candidates(models, author)
                  if candidate[0].casefold() not in ready]
    entries = hub.in_order(lambda candidate: baseline_facts(api, candidate), candidates)
    for entry in entries:
        if entry is None:
            continue
        kind, value = entry
        if kind == "note":
            notes.append(value)
        else:
            by_id.setdefault(value[1].id, []).append(value)

    ready = resolved_mirror_sources(mirrors, models, by_id)
    by_id = {repo_id: group for repo_id, group in by_id.items() if repo_id.casefold() not in ready}
    aliases = {repo_id: tuple(dict.fromkeys(requested for (requested, _), _ in group if requested != repo_id))
               for repo_id, group in by_id.items()}
    read = hub.in_order(lambda repo_id: visible_menu_entry(baseline_entry, api, models, by_id[repo_id],
                                                           aliases[repo_id]),
                        [repo_id for repo_id in by_id if repo_id not in known])
    rows = [row for row in read if row is not None]
    for row in (*owned, *rows):
        if names := aliases.get(row["id"]):
            row["aliases"] = tuple(dict.fromkeys((*row.get("aliases", ()), *names)))

    listed = {repo_id.casefold() for repo_id in known | {row["id"] for row in rows}} | ready
    for row in rows:      # point a rambling base to its chat-capable release, when the menu has it
        if row["kind"].endswith(BASE_WARNING_MENU):
            row["kind"] += ("; the -Instruct row is the chat baseline."
                            if (row["id"] + INSTRUCT_SUFFIX).casefold() in listed
                            else ".")
    return rows, notes


def list_menu_models(author, reads=None):
    """(rows, notes): the menu rows in menu order (by SECTION_ORDER; in a section the numbered rows
    first, then by name, each baseline followed by its instruction-tuned release), and notes on what was
    left out or why only public models show. Canonical baseline ids merge in baseline_rows, retaining an
    author's row when it already lists that model. Adapter training and base configuration reads are
    shared with model selection when the caller provides the launch's cache."""
    api = hub.api()
    models = author_models(api, author)
    own = own_rows(api, models, reads)
    baselines, notes = baseline_rows(api, models, author, own)
    if hub.login_note():
        notes.insert(0, hub.login_note())
    rows = baselines + own
    return sorted(rows, key=lambda row: (SECTION_ORDER.index(row["section"]), not row["runnable"])), notes


def can_use_tools(row):
    """True for a numbered menu row whose model can use tools (its tooluse.Verdict)."""
    return row["runnable"] and row.get("tools") is not None and row["tools"].can


def model_tool_verdict(model, is_local, aliases=()):
    """tooluse.Verdict for a model named outside the menu, read while the questions are asked: a local folder's own
    template; a Hub model's own, else its base's (an adapter), else its donor's (chat_template_donor, with the menu
    row's `aliases` for the base), read without saving a template file or ending the session, so a model that will run
    nothing can never stop it. No donor gives a verdict that says why; a Hub error leaves the reading to
    tooluse.verdict, which says what it could not read. A name the Hub does not know is refused at once, as a typed name
    always was: it names no model, so there is nothing to show as not run, and "cannot use tools" would be the wrong
    reason."""
    if is_local:
        return tooluse.verdict(model)
    try:
        donor = chat_template_donor(hub.api(), model, aliases)
    except ModelFailed as err:
        return tooluse.Verdict(False, str(err))
    except RepositoryNotFoundError:
        model_not_found(model)
    except Exception:  # the template reader gives its own verdict if discovery was unavailable
        donor = None
    return tooluse.verdict(model, lent_from=donor)


def tool_verdicts(chosen, rows):
    """{model: tooluse.Verdict} for the chosen models: the menu row's when the model is in the menu,
    else read now (a repo id or folder given by name), using the donor's template for a base that needs one.
    The classes question needs these, so they are read while the questions are asked. Files for borrowed
    templates are written by lend_templates after selection, for models that will run."""
    known = {row["id"]: row["tools"] for row in rows or [] if row.get("tools") is not None}
    return {model: known[model] if model in known else model_tool_verdict(model, is_local, menu_aliases(model, rows))
            for model, _, is_local in chosen}


def model_menu(rows, notes, agent):
    """The model menu for `agent` as ui.Menu data: titled with the agent and where its models come
    from (models_title), a heading per section, one row per model (its kind as the row's note,
    TOOL_MARK for a model that can use tools, "private" or "gated" as tags), and a model the server
    cannot load as a row that cannot be chosen, its kind saying why. In the numbered table the
    model column is as wide as the longest name, so no name is cut; each row's kind wraps under its
    name, and the hardware column takes the rest of the width. TOOL_NOTE (when a row can use tools),
    PRIVATE_NOTE (when a row is private), then `notes`, follow."""
    name_width = max(len(row["name"]) for row in rows)
    columns = (ui.Column("model", {"width": name_width}), ui.Column("download", {"justify": "right", "no_wrap": True}),
               ui.Column("to run it well", {"ratio": 1}))
    items, section = [], None
    for row in rows:
        if row["section"] != section:
            section = row["section"]
            items.append(ui.Heading(section))
        facts = (f"{row['size_gb']:.1f} GB", row["needs"]) if row["runnable"] else ("", "")
        items.append(ui.Row((row["name"], *facts), note=row["kind"], mark=TOOL_MARK if can_use_tools(row) else "",
                            tags=row.get("access", ()), why_not=None if row["runnable"] else row["kind"]))
    said = [(TOOL_NOTE, "dim")] if any(can_use_tools(row) for row in rows) else []
    said += [(PRIVATE_NOTE, "dim")] if any("private" in row.get("access", ()) for row in rows) else []
    return ui.Menu(models_title(agent), columns, tuple(items), tuple(said + [(note, "dim") for note in notes]))


def print_menu(rows, notes, agent):
    """Show the model menu for `agent` as its numbered table, with its notes (--list)."""
    ui.show_menu(model_menu(rows, notes, agent))


def load_menu(reads=None):
    """List the models, or explain why the Hub could not be reached. Returns (rows in menu order,
    notes on what was left out). At a terminal (where the questions are lists) one dim line first
    says that the models are being read, since that takes seconds with nothing else on the screen;
    the line stays above the list. Piped or with TERM=dumb nothing is added, so that output is
    unchanged. The optional precision reads belong to the launch, so selecting a listed adapter
    for Settings can use the same training record and base configuration."""
    if ui.lists_allowed():
        ui.say(f"Reading the models of {AUTHOR} from Hugging Face ...", "dim")
    try:
        rows, notes = list_menu_models(AUTHOR, reads)
    except Exception as err:  # network down, Hub error: the user can still pass a local folder
        die(f"could not list models from the Hugging Face Hub ({type(err).__name__}: {err}). "
            "You can still pass a local model folder: ./run.sh /path/to/model")
    if not numbered(rows):
        die(f"no models by {AUTHOR} that this tool can load were found on the Hugging Face Hub")
    return rows, notes


# ---------------------------------------------------------------- 2. picking and downloading

def resolve_choice(choice):
    """Turn a repo id or folder into (model for server.py, short name, is_local). A repo id the Hub
    would refuse (huggingface_hub's own check: ASCII letters, digits, '-', '_' and '.', no leading
    or trailing '-' or '.') is refused here, in one line, before anything is downloaded."""
    folder = precision.local_folder(choice)
    if folder is not None:
        return str(folder), folder.name, True
    if re.fullmatch(r"[\w.-]+/[\w.-]+", choice):
        try:
            validate_repo_id(choice)
        except HFValidationError as err:
            die(f"'{choice}' is not a valid Hugging Face repo id: {' '.join(str(err).split())}")
        return choice, choice, False
    die(f"'{choice}' is not a menu number, a Hugging Face repo id (owner/name) or an existing folder")


def resolve_choices(text, rows, *, read_menu=None):
    """The models a command line names, separated by commas or spaces as at the menu's question
    (ui.items: menu numbers or ranges of them such as 6-8, checked by ui.span; repo ids; folders),
    as (model, name, is_local) in the order given, without repeats. Returns (models, rows): the menu
    rows are loaded here when a number needs them. A caller with a Menu passes its read method to
    keep notes and precision reads on that Menu. A folder whose name looks like a number is still
    a folder, and one whose name holds a space is taken whole between commas."""
    items = ui.items(text, whole=lambda part: Path(part).expanduser().is_dir())
    if not items:
        die("no model given; pass a menu number, repo id or folder, or several separated by commas or spaces")
    by_number = [item for item in items if ui.NUMBER.fullmatch(item) and not Path(item).expanduser().is_dir()]
    if by_number and rows is None:
        rows = (read_menu or load_menu)()[0]
    menu = numbered(rows or [])
    chosen = {}
    for item in items:
        if item in by_number:
            try:
                models = [(menu[n - 1]["id"], menu[n - 1]["id"], False) for n in ui.span(item, len(menu), "model number")]
            except ValueError as err:
                die(str(err))
        else:
            models = [resolve_choice(item)]
        for model in models:
            chosen.setdefault(model[0], model)
    return list(chosen.values()), rows


def ask_for_choices(rows, notes, agent, earlier=None, back=False):
    """Ask for one or several models of the menu (ui.choose_several: a list at a terminal, else the
    numbered table and question; 'q' quits); return their menu numbers, in menu order, for
    resolve_choices. `earlier` (the numbers taken when it was last asked) start ticked; with `back`
    the question may return a ui.Back, keeping the rows ticked then."""
    if not sys.stdin.isatty():
        die("no model given and no terminal to ask in; pass a menu number, repo id or folder")
    return ui.choose_several(model_menu(rows, notes, agent), "models", "Models", earlier=earlier, back=back)


def chat_template_donor(api, repo_id, aliases=()):
    """The author's model whose chat template a Hub base with none of its own borrows (template_donor, which also
    matches a card naming one of `aliases`, the menu row's other spellings of the base), or None when
    the model needs none: it has its own template, or is an adapter (server.py uses its base's). Raises ModelFailed,
    in the words the launcher says it with, when the base has no donor: no server could format a chat for it. The
    one home of that reading, for the tool verdict (model_tool_verdict) and lend_chat_template."""
    model = api.model_info(repo_id)
    files = {s.rfilename for s in model.siblings}
    if ADAPTER_CONFIG in files or has_chat_template(repo_id, files):
        return None
    if model.id.partition("/")[0].casefold() == AUTHOR.casefold() and (source := baseline_source(model)):
        aliases = (*aliases, source)
    donor = template_donor(repo_id, author_models(api, AUTHOR), aliases)
    if donor is None:
        raise ModelFailed(f"{repo_id} has no chat template of its own, and none of {AUTHOR}'s models is trained from "
                          "it to lend one, so the server could not format a chat for it")
    return donor


def lend_chat_template(repo_id, aliases=()):
    """For a Hub model with no chat template of its own, such as a pretrained base: save the template
    of the author's model trained from it under STATE_DIR and return (that model's id, the file, its
    instruction-tuned release or None); None when the model has a template (or is an adapter, whose
    base's template server.py uses).

    A base asked in the chat format its fine-tuned model was trained in is the right control for a
    baseline experiment: the same format, the base's weights. When the Hub cannot be reached, this
    returns None and server.py reports a missing template itself, as it always has. Each model gets
    its own file, so several chosen together never share one. The menu's resolved aliases remain
    eligible to match a donor's card when the selected name is canonical.
    """
    try:
        api = hub.api()
        donor = chat_template_donor(api, repo_id, aliases)
        if donor is None:
            return None
        files = {s.rfilename for s in api.model_info(donor).siblings}
        if TEMPLATE_FILE in files:
            text = Path(hf_hub_download(donor, TEMPLATE_FILE, token=hub.token())).read_text(encoding="utf-8")
        else:
            text = tokenizer_config(donor)["chat_template"]
    except RepositoryNotFoundError:
        model_not_found(repo_id)
    except ModelFailed as err:
        die(str(err))
    except Exception:  # no network or a Hub error: leave it to the download and the server, as before
        return None
    make_private(TEMPLATE_DIR)
    path = TEMPLATE_DIR / f"{session_name(repo_id)}.jinja"
    path.write_text(text, encoding="utf-8")
    return donor, path, instruct_release(api, repo_id)


def instruct_release(api, repo_id):
    """repo_id + INSTRUCT_SUFFIX when that release is public on the Hub (the chat-capable baseline
    for a pretrained base), else None."""
    try:
        info = api.model_info(repo_id + INSTRUCT_SUFFIX)
    except Exception:   # not found, or the Hub cannot be reached: nothing to point to
        return None
    return None if info.private or info.gated else info.id


def lend_templates(chosen, rows=None):
    """{model: borrowed template file} for every chosen Hub model with no chat template of its own,
    saying so for each (lend_chat_template). Called when a session starts, after every question: the
    line names the chosen models, which a step back could still change. A model picked by its
    canonical id can borrow from a card that names a redirect resolved in the menu's rows."""
    borrowed = {}
    for model, name, is_local in chosen:
        lent = None if is_local else lend_chat_template(model, menu_aliases(model, rows))
        if lent:
            donor, path, instruct = lent
            chat_capable = f"; {instruct} is the chat-capable baseline" if instruct else ""
            ui.say(f"{name} has no chat template of its own, so it is asked in the chat format of {donor}, "
                   f"the model trained from it. {BASE_WARNING_START.format(limit=REPLY_TOKENS)}{chat_capable}.")
            borrowed[model] = path
    return borrowed


def is_cached(repo_id):
    """True when every file of the repo's current revision is already in the Hugging Face cache.
    Any doubt, such as no network, says False, and the download runs as usual."""
    try:
        info = hub.api().model_info(repo_id)
    except Exception:
        return False
    return all(isinstance(try_to_load_from_cache(repo_id, f.rfilename, revision=info.sha), str) for f in info.siblings)


def fetch_one(repo_id, label):
    """Download one repo into the cache; return (its folder, whether anything was downloaded).
    Progress bars show only when there is something to download: for a repo already cached they
    would draw empty "0.00B" lines."""
    cached = is_cached(repo_id)
    (disable_progress_bars if cached else enable_progress_bars)()
    if not cached:
        print(f"Downloading {label} ...", flush=True)
    return Path(snapshot_download(repo_id, token=hub.token())), not cached


def fetch(repo_id):
    """Child process body: download a Hub model, and an adapter's base model, with progress bars."""
    try:
        folder, fetched = fetch_one(repo_id, repo_id)
        adapter_config = folder / ADAPTER_CONFIG
        if adapter_config.is_file():
            base = json.loads(adapter_config.read_text())["base_model_name_or_path"]
            fetched |= fetch_one(base, f"its base model {base}")[1]
        if fetched:
            print(flush=True)
    except RepositoryNotFoundError:
        model_not_found(repo_id)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as err:  # network or disk trouble: report it plainly
        die(f"could not download {repo_id} ({type(err).__name__}: {err})")


def download(repo_id):
    """Download the model before the server starts, so progress bars never land inside the chat.
    Raises ModelFailed when it cannot (the child has printed why); Ctrl-C exits. Whatever ends the wait (Ctrl-C,
    or the exit SIGTERM and SIGHUP raise) stops the child first.

    It runs in a short-lived child process because the progress bars start helper threads that
    keep drawing on the terminal (and tqdm's monitor thread can crash noisily). When the child
    exits, they are gone, and the chat screen stays clean.
    """
    command = [sys.executable, str(Path(__file__).resolve()), "--_download-model", repo_id]
    child = None
    try:
        with oneshot.uninterrupted():   # a stop that comes while it starts waits until `child` holds it
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL)   # it reads nothing, as under multiprocessing
        status = oneshot.wait_child(child)
    except BaseException:
        # The child's download threads would finish the file in flight first (a minute or more), so
        # it is stopped now: terminate, then kill after a short grace. A partial file stays in the
        # cache as .incomplete, and the next download goes on from it. A child that never started,
        # or has ended, has nothing to stop. A further stop signal waits until this is done, so it
        # cannot cut the kill short (oneshot.uninterrupted).
        with oneshot.uninterrupted(cleanup=True):
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=DOWNLOAD_STOP_SECONDS)
                except subprocess.TimeoutExpired:
                    child.kill()
                    oneshot.wait_after_kill(child)
        print(flush=True)   # the child's progress bars leave the cursor mid-line
        raise
    if status in (130, -signal.SIGINT):
        sys.exit(130)
    if status:
        raise ModelFailed(f"could not download {repo_id} (the reason is above)")


# ---------------------------------------------------------------- 2b. each model's temperature

def parse_temperature(text):
    """A temperature typed on the command line or at the question, as a number; ValueError, with a one-line
    reason, for text that is no number or a number outside TEMPERATURE_RANGE."""
    low, high = TEMPERATURE_RANGE
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):   # "nan" and "inf" are no temperature either
        raise ValueError(f"'{text}' is not a number; give one from {low} to {high}")
    if not low <= value <= high:
        raise ValueError(f"{text.strip()} is outside {low} to {high}")
    return value or 0.0   # "-0" is 0


def temperature_text(value):
    """A temperature as the server's command line, the loading line and the records write it: 0, 0.7, 1."""
    return f"{value:.15g}"


# The settings screen's columns (ui.settings), each with the value a row starts from (settings_start): the
# temperature here, the precision in section 2c, and SETTINGS, the two in order, there. A further setting is one
# more ui.Setting and one more start value, and its value is read from ask_settings' answer where it is used.
TEMPERATURE_SETTING = ui.Setting("temperature", "t", "{} to {}".format(*TEMPERATURE_RANGE), temperature_text,
                                 parse_temperature)


def settings_start(precision_start=DEFAULT_PRECISION):
    """What a row of the settings screen shows to begin with, {setting name: value}: DEFAULT_TEMPERATURE, and the
    precision the row starts at (section 2c's precision_start; 16-bit when not given)."""
    return {TEMPERATURE_SETTING.name: DEFAULT_TEMPERATURE, PRECISION_SETTING.name: precision_start}


def temperature_words(value):
    """What the line naming a model about to load adds for its temperature: " at temperature 0.7", or
    nothing for 0."""
    return "" if value == 0 else f" at temperature {temperature_text(value)}"


class ModelFlag(NamedTuple):
    """A repeatable [MODEL=]VALUE flag of the settings step (--temperature, --precision), as data for model_flags and
    values_for, the one home of its grammar, its matching and its errors."""
    flag: str                 # "--temperature"
    letter: str               # what the error's (MODEL=T) calls the value: "T"
    alone: str                # what may be given alone for every model: "the number"
    parse: Callable           # text -> the value, or ValueError with a one-line reason


TEMPERATURE_FLAG = ModelFlag("--temperature", "T", "the number", parse_temperature)


def model_flags(kind, given):
    """A [MODEL=]VALUE flag's values (`kind`, a ModelFlag) in the order given, as [(the value as typed, MODEL or None
    for every model, the value)]. A value its parse refuses or MODEL= with no model ends the launch here, in one line
    (die), before any menu or download. Whether each MODEL is among the chosen models is checked once they are known
    (values_for)."""
    flags = []
    for item in given or ():
        target, equals, text = item.rpartition("=")   # a folder's path may hold "=": the value is after the last
        try:
            value = kind.parse(text)
        except ValueError as err:
            die(f"{kind.flag} {item}: {err}")
        if equals and not target.strip():
            die(f"{kind.flag} {item}: name a model before the '=' (MODEL={kind.letter}), or give {kind.alone} alone "
                "for every model")
        flags.append((item, target.strip() if equals else None, value))
    return flags


def temperature_flags(given):
    """--temperature's values in the order given (model_flags): a value that is no number, a number outside
    TEMPERATURE_RANGE or MODEL= with no model ends the launch in one line, before any menu or download."""
    return model_flags(TEMPERATURE_FLAG, given)


def menu_row_of(model, rows):
    """The menu row of a chosen model (by its repo id), or None for a folder or a model named on the
    command line that the menu does not list (or when no menu was read)."""
    return next((row for row in rows or () if row["id"] == model), None)


def menu_aliases(model, rows):
    """The names a chosen model's template donors may use, including a mirror's upstream repo.
    Return () when the menu has no aliases for the model."""
    return (menu_row_of(model, rows) or {}).get("aliases", ())


def menu_name(entry, rows):
    """A chosen model `entry` ((model, name, is_local)) as the model menu shows it: its row's short name,
    else its name (a folder's own name, or the repo id given)."""
    row = menu_row_of(entry[0], rows)
    return row["name"] if row is not None else entry[1]


def names_model(target, entry, rows):
    """True when a [MODEL=]VALUE flag's MODEL `target` (--temperature's, --precision's) names the chosen model
    `entry` ((model, name, is_local)):
    its repo id or folder, its name (a folder's own name), the name its menu row shows, or the same folder
    written another way."""
    model, name, is_local = entry
    row = menu_row_of(model, rows)
    if target in (model, name) or (row is not None and target == row["name"]):
        return True
    folder = Path(target).expanduser()
    return is_local and folder.is_dir() and str(folder.resolve()) == model


def values_for(kind, chosen, flags, rows, start, first_pick=True):
    """{model: value} for the chosen models from a [MODEL=]VALUE flag's values (model_flags; `kind` its ModelFlag):
    every model starts at its value in `start` ({model: value}; a model it lacks is left out until a flag names it),
    then each flag in turn sets every model (a bare value) or the one its MODEL names, so the later one wins. At the
    launch's first pick, a MODEL that names none or more than one of the chosen models ends the launch in one line,
    before a model is downloaded. At a later pick (Choose other models after a session) such a flag is left unused
    and the launch goes on: the flags were written for the launch's first models, and these keep their start or a
    bare value given. Returns (the values, one yellow line per flag left unused, {model: (the value as typed, its
    MODEL or None)} of the flag that set it last); the lines are said when the session starts (start_selected),
    after every question, since a step back could still change the models."""
    values = dict(start)
    names = ", ".join(name for _, name, _ in chosen)
    unused, set_by = [], {}
    for item, target, value in flags:
        named = [entry[0] for entry in chosen if target is None or names_model(target, entry, rows)]
        if target is not None and len(named) > 1:
            matches = ", ".join(repr(model) for model in named)
            reason = (f"{kind.flag} {item!r}: matches more than one chosen model ({matches}). "
                      "Name one in full by its repository id or folder path.")
            if first_pick:
                die(reason)
            unused.append(reason)
            continue
        if not named and first_pick:
            die(f"{kind.flag} {item}: {target} is not among the chosen models ({names})")
        if not named:
            unused.append(f"{kind.flag} {item}: {target} is not among these models ({names})")
        values.update(dict.fromkeys(named, value))
        set_by.update(dict.fromkeys(named, (item, target)))
    return values, unused, set_by


def temperatures_for(chosen, flags, rows, first_pick=True):
    """{model: temperature} for the chosen models from --temperature (values_for, every model starting at
    DEFAULT_TEMPERATURE), and one yellow line per flag left unused at a later pick."""
    start = dict.fromkeys((model for model, _, _ in chosen), DEFAULT_TEMPERATURE)
    return values_for(TEMPERATURE_FLAG, chosen, flags, rows, start, first_pick)[:2]


def ask_settings(chosen, rows, earlier=None, back=False, again=False, columns=None, start=None):
    """The settings screen, right after the models question of a launch given no --temperature or --precision
    (ui.settings, with `columns` as its columns: SETTINGS, the precision's with its rows' rules, PrecisionRows): one
    row per chosen model in the order chosen, named as the model menu shows it (menu_name), every value starting from
    `start` (one {setting name: value} per row; else `earlier`'s or settings_start), even with one model. At a
    terminal a list whose Enter continues with the values shown, whose t asks for the highlighted model's
    temperature and p for its precision in a typed line; else one typed question per model and setting,
    "Temperature for NAME (0 to 2) [0]: " then "Precision for NAME (16, 8 or 4) [16-bit]: ". Returns
    the plain {model: {setting name: value}} dictionary and, beside it, the cells typed on this visit,
    translated from row positions to (model, setting name) pairs.

    `earlier` ({model: values}, from the last time it was asked or left by going back) gives a model still
    chosen its values from then; with `back` the screen may return a ui.Back that keeps both the values
    shown when it was left and its edits, by model; `again` is ui.settings' (a step back from the question
    after it)."""
    names = [menu_name(entry, rows) for entry in chosen]
    models = [entry[0] for entry in chosen]
    start = start or [dict((earlier or {}).get(model) or settings_start()) for model, _, _ in chosen]
    answers = ui.settings(SETTINGS_TITLE, "model", names, columns or SETTINGS, start, back=back, again=again)
    going_back = isinstance(answers, ui.Back)
    values, typed = answers.kept if going_back else answers
    result = dict(zip(models, values)), frozenset((models[row], column) for row, column in typed)
    return ui.Back(kept=result) if going_back else result


def screen_start(chosen, earlier, starts, offered=None, typed_cells=()):
    """What each row of the screen shows to begin with (P10): a model chosen again keeps its values from `earlier`
    (its temperature and precision), a newly chosen one starts at DEFAULT_TEMPERATURE and its precision's Start
    (`starts`, by row). Compare the base's selected adapters with its previous offer to decide whether to
    recalculate an untouched precision. The supplied `typed_cells` identify typed cells independently of the values.
    Typing the offered value counts as an edit."""
    rows_start = []
    for (model, _, _), start in zip(chosen, starts):
        kept = (earlier or {}).get(model)
        if kept is None:
            rows_start.append(settings_start(start.value))
            continue
        values = dict(kept)
        last = (offered or {}).get(model)
        if last is not None and start.follows and start.adapters != last.adapters \
                and (model, PRECISION_SETTING.name) not in typed_cells:
            values[PRECISION_SETTING.name] = start.value
        values.setdefault(PRECISION_SETTING.name, start.value)
        rows_start.append(values)
    return rows_start


def settings_of(temperatures, precisions=None):
    """{model: {setting name: value}} for settings settled without the screen (--temperature or --precision, or the
    defaults for models named on the command line): the settings step's answer either way. A model `precisions`
    does not name is at DEFAULT_PRECISION."""
    return {model: {TEMPERATURE_SETTING.name: value,
                    PRECISION_SETTING.name: (precisions or {}).get(model, DEFAULT_PRECISION)}
            for model, value in temperatures.items()}


def temperatures_of(settings):
    """{model: temperature} from the settings step's answer."""
    return {model: values[TEMPERATURE_SETTING.name] for model, values in settings.items()}


def precisions_of(settings):
    """{model: precision} from the settings step's answer (DEFAULT_PRECISION for an answer without one)."""
    return {model: values.get(PRECISION_SETTING.name, DEFAULT_PRECISION) for model, values in settings.items()}


# ---------------------------------------------------------------- 2c. each model's precision
#
# What each chosen model is loaded at, passed to its server.py as --precision (P1-P10 of the precision round). The
# precisions, their words ("16-bit", "8-bit", "4-bit") and how an adapter was trained have their one home in
# precision.py; this section decides, per chosen model, what its settings row starts at (precision_start, in the
# order a-d below), what it may not take (PrecisionRows.refuse, .fixed), how it reads (.in_row), what --precision
# says (precision_flag_values), and what its session is told (Loading, loading_plan, precision_record).
#   a. a model stored quantized: its stored precision, fixed (the server loads it as stored and refuses another);
#   b. an adapter trained at 8 or 4 bits: that precision when an NVIDIA card has room for it at it now, else 16-bit;
#   c. a base chosen with adapters trained on it: their start precision when they all agree, else 16-bit;
#   d. everything else: 16-bit.
# A quantized model never falls back to another precision or to the CPU (devices.place's nvidia_only): bitsandbytes
# needs an NVIDIA card, and a model loaded at another precision than asked would answer as another model.

PRECISION_SETTING = ui.Setting("precision", "p", precision.ACCEPTS, precision.words, precision.from_text)
PRECISION_FLAG = ModelFlag("--precision", "P", "the precision", precision.from_text)
SETTINGS = (TEMPERATURE_SETTING, PRECISION_SETTING)   # the settings screen's columns, in order
NO_ROOM_NOW = "no NVIDIA GPU has room for it at {precision} now"   # why a row trained quantized starts at 16-bit
# Why a row trained quantized keeps its training's precision with no card that has room for it: 16-bit cannot run
# here either (runs_at_sixteen), so its session ends in the no-room line instead of in a load (QP12).
NO_ROOM_KEPT = "no NVIDIA GPU has room for it now"
# What a base's row and records say when its quantized start comes from its chosen adapters (c, QP14): the row's note,
# and the reason naming them, said once at the session start (mismatch_lines) and kept in its records.
AS_ADAPTERS = ("as its adapter", "as its adapters")
UNKNOWN_SIZE = "its size is not known, so room for it at {precision} cannot be checked"
FULL_MODEL = precision.FULL_MODEL


class Trained(NamedTuple):
    """How an adapter was trained (how_trained): `at`, a precision.TrainedAt, when its repository says; else
    `unknown`, why that is not known, in one line."""
    at: object = None
    unknown: str | None = None


class Facts(NamedTuple):
    """What the launcher reads of one chosen model before anything loads, once per launch (facts_of): what its
    precision row needs. None for adapter means its metadata could not establish whether it is an adapter."""
    adapter: bool | None = False   # whether it has adapter_config.json, as server.py tells an adapter
    base: str | None = None        # an adapter's base (its adapter_config.json's base_model_name_or_path)
    config: dict | None = None     # the config.json its server loads (an adapter's base's); None when unreadable
    stored: str | None = None      # the precision that config says it is stored at (precision.stored_precision)
    trained: Trained | None = None # an adapter's training (how_trained); None if there is no established adapter
    parameters: int | None = None  # a local checkpoint's count from safetensors headers
    metadata_unknown: str | None = None  # why an adapter status or model config could not be established


class Start(NamedTuple):
    """What one row starts at (precision_start): `value`, one of precision.PRECISIONS or a stored name; `why`, the
    launcher's reason when it chose another value than the model's training precision (P4's yellow line names it
    when the row keeps that value); `follows`, True for a full model not stored quantized, whose start depends on the
    chosen adapters (c, d), so it is worked out again when they change, unless set by hand (P10); `adapters`, the
    chosen adapters it follows; `note`, what the row says beside its value while it shows the start (in_row)."""
    value: str
    why: str | None = None
    follows: bool = False
    adapters: frozenset[str] = frozenset()
    note: str | None = None


class Loading(NamedTuple):
    """One chosen model's precision as its session uses it (loading_plan): what its server is asked for and what its
    records say."""
    value: str                     # one of precision.PRECISIONS, or a stored precision outside them
    stored: bool = False           # it loads as stored (its row was fixed)
    unquantized: str | None = None # "float32" when its server is given --unquantized-dtype float32 (P7)
    trained: Trained | None = None # how an adapter was trained (or why not known); None for a full model
    why: str | None = None         # the launcher's reason when it chose this value against the training's
    metadata_unknown: str | None = None  # which model facts could not be established
    config_precision: str | None = None  # the model config's precision when its checkpoint role is uncertain
    adapter_unknown: bool = False  # the adapter lookup could not determine whether there is a training record


def how_trained(model):
    """How the adapter `model` (a repo id or a folder) was trained, or why that is not known: the one place the
    launcher handles precision.trained_at's errors, so a training record alone cannot stop a visible model
    (P3). Offline, a record the cache cannot answer for is precision.UnknownOffline; a training summary that cannot be
    understood is a ValueError naming the file and the field; anything else (the Hub out of reach, a refusal) is said
    by its type and message. A repository the Hub does not know is passed back to selection so it can refuse the
    name in one line. The Hub is asked as every launcher request is (hub.token(), hub.limit_waits)."""
    try:
        return Trained(at=precision.trained_at(model, hub.token()))
    except Exception as err:                         # noqa: BLE001 - the one place: see the docstring
        if hub.repository_unknown(err):
            raise
        if isinstance(err, (precision.UnknownOffline, ValueError)):
            return Trained(unknown=str(err))
        return Trained(unknown=f"cannot read how {model} was trained ({type(err).__name__}: {err})")


class PrecisionReads:
    """Training records and checkpoint configurations shared by the model menu and Settings for one launch.

    Menu workers read distinct adapters or distinct bases in each wave (own_rows); selection does any
    remaining reads after the menu has returned. Failures are retained as ordinary read results."""
    def __init__(self):
        """Start a launch with no training records or checkpoint configurations read."""
        self.training = {}
        self.configs = {}

    def trained(self, model):
        """Read an adapter's training once, retaining an unreadable record for its Settings warning."""
        if model not in self.training:
            self.training[model] = how_trained(model)
        return self.training[model]

    def config(self, checkpoint, dependency=False):
        """Read one checkpoint's config and any failure reason once. `dependency` (an adapter's base) as
        read_model_json takes it: a base the Hub does not know has no facts; the chosen model itself is refused."""
        if checkpoint not in self.configs:
            self.configs[checkpoint] = read_model_json(checkpoint, MODEL_CONFIG, dependency=dependency)
        return self.configs[checkpoint]


def repo_json(repo, name):
    """File `name` of `repo` (a repo id or a folder) as JSON, or None when the repo has no such file
    (precision.repo_file, with hub.token()). Raises what the read or the parse raises."""
    path = precision.repo_file(repo, name, hub.token())
    if path is None:
        return None
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError("expected a JSON object")
    return content


def read_model_json(repo, name, missing_ok=False, *, dependency=False):
    """File `name` of `repo` as a JSON object (repo_json), with why it could not be had: (the object, None), or
    (None, the reason in one line) when the read or the parse fails or, unless `missing_ok`, the repo has no such
    file. A missing optional file (`missing_ok`, adapter_config.json of a full model) is (None, None). An unknown
    dependency repo has no usable facts; an unknown selected repo is passed back to selection, which refuses the
    name. Other failed reads keep the facts the preceding reads gave (model_facts)."""
    try:
        metadata = repo_json(repo, name)
    except Exception as err:
        if hub.repository_unknown(err):
            if dependency:
                return None, None
            raise
        reason = " ".join(str(err).split())
        return None, f"could not read {name} for {repo} ({type(err).__name__}: {reason})"
    if metadata is None and not missing_ok:
        return None, f"could not find {name} for {repo}"
    return metadata, None


def read_base(model, adapter):
    """The base an adapter's adapter_config.json names (base_model_name_or_path), resolved as server.py resolves
    it (precision.canonical_reference: a local folder's real path, a repo id as it is), so a relative reference and
    the chosen folder compare equal; as (base, None), or (None, why it is not known) when it names none."""
    reference = adapter.get("base_model_name_or_path")
    if not isinstance(reference, str) or not reference.strip():
        return None, f"{ADAPTER_CONFIG} for {model} does not name its base model"
    try:
        return precision.canonical_reference(reference), None
    except (OSError, ValueError, RuntimeError) as err:
        return None, f"could not resolve the base model for {model} ({type(err).__name__}: {err})"


def checkpoint_parameters(checkpoint):
    """The parameter count of `checkpoint` when it is a local folder, read from its safetensors headers only
    (precision.local_parameters); None for a repo id, or a folder whose count cannot be read."""
    if checkpoint is None:
        return None
    try:
        folder = precision.local_folder(checkpoint)
    except (OSError, ValueError, RuntimeError):
        return None
    return precision.local_parameters(folder) if folder is not None else None


def model_facts(model, reads=None):
    """A chosen model's Facts, read as server.py reads them: adapter_config.json (is it an adapter, and on which
    base), then the config.json of that base or of the model itself (its stored precision), its training record
    for an adapter (how_trained), and a local checkpoint's size from its safetensors headers. One Hub request at a
    time. Each read stands on its own: one that fails keeps what the others gave, and the reasons are joined in
    `metadata_unknown` (QP6). Any training or configuration already read for this launch, including menu reads,
    comes from `reads`. An unknown selected repository is passed to facts_of for the model-name refusal."""
    reads = reads if reads is not None else PrecisionReads()
    adapter, adapter_issue = read_model_json(model, ADAPTER_CONFIG, missing_ok=True)
    is_adapter = None if adapter_issue else adapter is not None
    base, base_issue = read_base(model, adapter) if is_adapter else (None, None)
    checkpoint = base if is_adapter else model
    config, config_issue = reads.config(checkpoint, dependency=checkpoint != model) if checkpoint else (None, None)
    saved = (config or {}).get("quantization_config")
    stored = precision.stored_precision(saved if isinstance(saved, dict) else None)
    issues = " and ".join(issue for issue in (adapter_issue, base_issue, config_issue) if issue)
    trained = reads.trained(model) if is_adapter else None
    if is_adapter is None:
        trained = reads.training.get(model)   # a failed adapter-config read does not erase the menu's training
    return Facts(is_adapter, base, config, stored, trained, checkpoint_parameters(checkpoint), issues or None)


def known_stored(facts):
    """The precision `facts` say the model is stored at, or None: only when it is known whether the model is an
    adapter, so that the config read is surely the one its server loads (a stored model's row is fixed, a)."""
    return facts.stored if facts.adapter is not None else None


def metadata_blocks_default(facts):
    """True when what could not be read (whether the model is an adapter, or a known adapter's base config) keeps
    its row from starting quantized: such a row starts at 16-bit with the reason (QP6). A full model whose own
    config could not be read is not held back by this."""
    return bool(facts.metadata_unknown and facts.adapter is not False)


def facts_warning(model_name, facts, explicitly_named):
    """The one yellow line said when a chosen model's facts are first read and some are not known (QP6, P3): what
    could not be read, then ", so it starts at 16-bit" unless --precision names it (`explicitly_named`) or it loads
    as stored. None when everything needed was read."""
    issues = [facts.metadata_unknown] if metadata_blocks_default(facts) else []
    if facts.trained is not None and facts.trained.unknown:
        issues.append(f"the precision it was trained at is not known ({facts.trained.unknown})")
    if not issues:
        return None
    starts = "" if explicitly_named or known_stored(facts) else f", so it starts at {precision.words(DEFAULT_PRECISION)}"
    return f"{model_name}: " + " and ".join(issues) + starts + "."


def facts_of(chosen, menu, rows, named=()):
    """{model: Facts} for the chosen models, each read once per launch (kept on `menu`, Menu.facts, for every step
    back and forward and every later session) when the settings step first reaches it; a model newly read whose
    facts are not all known gets facts_warning's yellow line then, naming it as the menu does. `named` are the models
    --precision names. Refuse a repository the Hub could not identify before asking about its settings."""
    for entry in chosen:
        model = entry[0]
        if model in menu.facts:
            continue
        try:
            facts = menu.facts[model] = model_facts(model, menu.precision_reads)
        except RepositoryNotFoundError:
            model_not_found(model)
        warning = facts_warning(menu_name(entry, rows), facts, entry[0] in named)
        if warning:
            ui.say(warning, "yellow")
    return {model: menu.facts[model] for model, _, _ in chosen}


def trained_precision(facts):
    """The precision a model was trained at, when its training is known (an adapter's), else None."""
    return facts.trained.at.precision if facts.trained is not None and facts.trained.at is not None else None


def unquantized_for(facts, value):
    """"float32" when a model running at `value` should be given --unquantized-dtype float32 (P7): it runs at the
    precision its training record names, quantized, and that record says the rest of its weights were float32.
    Never at 16-bit, where server.py refuses the flag, and never for a stored model."""
    trained = facts.trained.at if facts.trained is not None else None
    if known_stored(facts) or trained is None or value not in precision.QUANTIZED or value != trained.precision:
        return None
    return "float32" if trained.unquantized_dtype == "float32" else None


def quantized_need(count, config, value, unquantized):
    """The GB a model of `count` parameters (`config`, its config.json) needs on an NVIDIA card at `value`, 8 or 4
    bits (precision.gpu_need_gb, with the unquantized dtype `unquantized`, bfloat16 when not given), or None when its
    count or config is not known or the estimate cannot be made from them: never zero (QP3)."""
    if not count or not config:
        return None
    try:
        return precision.gpu_need_gb(count, config, value, GPU_WINDOW_GB, unquantized or "bfloat16")
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def placement_needs(entries, rows, plan, facts, known=None):
    """Return GPU needs, NVIDIA-only flags and parameter counts for the models in order.

    A 16-bit model uses the usual estimate, and a 4- or 8-bit model uses the quantized estimate when known.
    Missing sizes stay None, so manual quantization can proceed with the placement warning. `known` are the
    models' counts when the caller already has them (a benchmark model placed again at its turn), so they are not
    asked of the Hub again.
    """
    needs, only, counts = [], [], []
    for index, (model, _, is_local) in enumerate(entries):
        mine = (facts or {}).get(model)
        count = known[index] if known is not None else model_parameters(model, is_local, rows, mine)
        loading = (plan or {}).get(model)
        if loading is not None and loading.value in precision.QUANTIZED:
            needs.append(quantized_need(count, mine.config if mine else None, loading.value, loading.unquantized))
            only.append(True)
        else:
            needs.append(needs_gb(count, on_gpu=True) if count else None)
            only.append(False)
        counts.append(count)
    return needs, only, counts


def has_room(need, cards, device):
    """True when one model needing `need` GB (a quantized estimate) has room on an NVIDIA card now, as the
    session's own placement would ask (devices.place with nvidia_only, `cards` gpus()'s reading), without starting
    anything; False for a need not known. Alone, because the mode is not known yet: a benchmark session loads one
    model at a time, and a chat's models together are checked when it starts."""
    if need is None:
        return False
    try:
        devices.place([need], device or "auto", cards=cards, nvidia_only=[True])
    except ValueError:
        return False
    return True


def default_quantized_need(entry, value, rows, mine):
    """The GB the chosen model `entry` would need at `value` on an NVIDIA card (quantized_need, with the unquantized
    dtype its launch would use, unquantized_for), for a row the launcher starts by itself; None when not known."""
    model, _, is_local = entry
    count = model_parameters(model, is_local, rows, mine)
    return quantized_need(count, mine.config, value, unquantized_for(mine, value))


def quantized_blocker(cards, device):
    """What keeps every quantized load out of this launch, as a clause, or None: --device cpu or mps was asked for,
    or no NVIDIA card is visible to it (`cards`, gpus()'s reading), in devices.no_visible_nvidia's words (QP10)."""
    if device in ("cpu", "mps"):
        return f"--device {device} was asked for"
    return None if cards else devices.no_visible_nvidia()


def quantized_refusal(value, cards, device):
    """Why no model may run at `value` in this launch (P5), or None: 8 and 4 bits need an NVIDIA card, and
    quantized_blocker says what keeps one out."""
    blocker = quantized_blocker(cards, device) if value in precision.QUANTIZED else None
    if blocker is None:
        return None
    joined = "and" if device in ("cpu", "mps") else "but"
    return f"{precision.words(value)} needs an NVIDIA GPU, {joined} {blocker}"


def precision_start(index, chosen, facts, starts, rows, cards, device, named=None):
    """What row `index` of the chosen models starts at (a Start), in the order of this section's a-d; `starts` holds
    the Starts of the adapters (worked out first, for c), `facts` {model: Facts}, cards() gpus()'s reading (read
    only for a row that needs it, b). A model --precision names (`named`, precision_flag_values') starts at that
    precision, with no reason and no room asked: its training is not read for its start (P9). In b, a row with no
    card that has room for it, or with no card it may use (quantized_blocker), falls back to 16-bit only when 16-bit
    can run here (runs_at_sixteen); otherwise it keeps its training's precision, its reason and note NO_ROOM_KEPT
    or what keeps the card out, so its session ends in the no-room line (QP12)."""
    model = chosen[index][0]
    mine = facts[model]
    if model in (named or {}):
        return Start(named[model])
    stored = known_stored(mine)
    if stored:                                                                  # a
        return Start(stored)
    if metadata_blocks_default(mine):
        return Start(DEFAULT_PRECISION, mine.metadata_unknown)
    trained = trained_precision(mine)
    if trained in precision.QUANTIZED:                                           # b
        count = model_parameters(model, chosen[index][2], rows, mine)
        need = quantized_need(count, mine.config, trained, unquantized_for(mine, trained))
        if need is None:
            return Start(DEFAULT_PRECISION, UNKNOWN_SIZE.format(precision=precision.words(trained)))
        why = quantized_refusal(trained, cards(), device)
        if why is None and has_room(need, cards(), device):
            return Start(trained)
        if not runs_at_sixteen(count, cards(), device):
            return Start(trained, why or NO_ROOM_KEPT, note=quantized_blocker(cards(), device) or NO_ROOM_KEPT)
        return Start(DEFAULT_PRECISION, why or NO_ROOM_NOW.format(precision=precision.words(trained)))
    if mine.adapter:                                                             # d, for an adapter
        return Start(DEFAULT_PRECISION)
    matching = {other_model: starts[other].value for other, (other_model, _, _) in enumerate(chosen)
                if facts[other_model].adapter and facts[other_model].base == model and starts[other] is not None}
    theirs = set(matching.values())
    value = theirs.pop() if len(theirs) == 1 else DEFAULT_PRECISION                # c, d
    if value in precision.QUANTIZED and default_quantized_need(chosen[index], value, rows, mine) is None:
        return Start(DEFAULT_PRECISION, UNKNOWN_SIZE.format(precision=precision.words(value)),
                     follows=True, adapters=frozenset(matching))
    if value in precision.QUANTIZED:
        note, why = as_adapters([menu_name(entry, rows) for entry in chosen if entry[0] in matching])
        return Start(value, why, follows=True, adapters=frozenset(matching), note=note)
    return Start(value, follows=True, adapters=frozenset(matching))


def as_adapters(names):
    """(the row's note, the reason) for a base whose quantized start follows its chosen adapters `names` (QP14):
    ("as its adapter", "as its adapter NAME"), or the plural for several."""
    note = AS_ADAPTERS[len(names) > 1]
    return note, f"{note} {', '.join(names)}"


def precision_starts(chosen, facts, rows, cards, device, named=None):
    """Every chosen model's Start (precision_start), the adapters first, so a base's can follow theirs."""
    starts = [None] * len(chosen)
    for index in sorted(range(len(chosen)), key=lambda index: not facts[chosen[index][0]].adapter):
        starts[index] = precision_start(index, chosen, facts, starts, rows, cards, device, named)
    return starts


class PrecisionRows:
    """The precision column for one set of chosen models (P1-P5): what each row starts at, what it may not take and
    how it reads. Its rules are the screen's PRECISION_SETTING with the optional callables of ui.Setting (setting()),
    so the screen itself knows nothing of precision."""

    def __init__(self, chosen, rows, facts, device, cards=None, named=None):
        self.chosen, self.rows, self.device = chosen, rows, device
        self.facts = [facts[model] for model, _, _ in chosen]
        self.names = [menu_name(entry, rows) for entry in chosen]
        self._cards = cards                         # gpus()'s reading, taken once when first needed: "now" for all
        self.starts = precision_starts(chosen, facts, rows, self.cards, device, named)

    def cards(self):
        """The NVIDIA cards (devices.gpus), read the first time a row needs them, the same reading after."""
        if self._cards is None:
            self._cards = devices.gpus()
        return self._cards

    def fixed(self, row):
        """Why row `row` cannot be changed: it loads as stored (a), else None."""
        stored = known_stored(self.facts[row])
        return f"{self.names[row]} loads as stored, at {precision.words(stored)}" if stored else None

    def refuse(self, row, value):
        """Why row `row` may not take `value` (P5), else None: any change on a stored row, 8 or 4 bits without an
        NVIDIA card."""
        stored = known_stored(self.facts[row])
        if stored:
            return None if value == stored else self.fixed(row)
        return quantized_refusal(value, self.cards() if value in precision.QUANTIZED else [], self.device)

    def in_row(self, row, value):
        """What row `row` shows for `value`: its words, then ", trained at 4-bit" when the model's training
        precision is known and another (P4), so the wording follows the value; while the row shows its start, the
        start's note instead when it has one ("4-bit, no NVIDIA GPU has room for it now", QP12)."""
        trained = trained_precision(self.facts[row])
        shown, start = precision.words(value), self.starts[row]
        if start.note and value == start.value:
            return f"{shown}, {start.note}"
        return shown if trained in (None, value) else f"{shown}, trained at {precision.words(trained)}"

    def setting(self):
        """PRECISION_SETTING with this set's rules."""
        return dataclasses.replace(PRECISION_SETTING, refuse=self.refuse, fixed=self.fixed, in_row=self.in_row)


def precision_flag_values(chosen, flags, rows, facts, first_pick=True):
    """{model: precision} for the models --precision names (values_for with PRECISION_FLAG; a model no flag names is
    not in it), and the yellow lines said when the session starts: a flag left unused at a later pick, and a bare
    value that a stored model does not take (it keeps its stored precision). A MODEL=P that names a stored model with
    another precision ends the launch at the first pick, in one line, as a MODEL that names no chosen model does, and
    is left unused at a later pick."""
    values, lines, set_by = values_for(PRECISION_FLAG, chosen, flags, rows, {}, first_pick)
    for entry in chosen:
        model = entry[0]
        stored = known_stored(facts[model])
        if model not in values or not stored or values[model] == stored:
            continue
        item, target = set_by[model]
        said = f"{PRECISION_FLAG.flag} {item}: {menu_name(entry, rows)} loads as stored, at {precision.words(stored)}"
        if target is not None and first_pick:
            die(said)
        lines.append(said + ("" if target is not None else ", and keeps that precision"))
        del values[model]
    return values, lines


def refuse_quantized_flags(args):
    """Before any menu (P9): --precision 8 or 4 with --device cpu or mps, or on a machine with no NVIDIA card, ends
    the launch in one line (die). The cards are read only when such a value is given."""
    cards = None
    for item, _, value in args.precision:
        if value in precision.QUANTIZED:
            if cards is None and args.device not in ("cpu", "mps"):   # quantized_refusal names the device first
                cards = devices.gpus()
            why = quantized_refusal(value, cards or [], args.device)
            if why:
                die(f"{PRECISION_FLAG.flag} {item}: {why}")


def settled_precisions(chosen, starts):
    """{model: precision} for a settings step settled without the screen: each row's Start (`starts`, by row), which
    is the precision --precision names for a model it names."""
    return {model: start.value for (model, _, _), start in zip(chosen, starts)}


def loading_plan(chosen, precisions, facts, offered, typed_cells=()):
    """{model: Loading} for a settled selection: each model's precision (`precisions`, the settings step's), whether
    it loads as stored, P7's unquantized dtype, its training, and the launcher's reason (`offered`, Menu.offered's
    Starts) when the row kept the start the launcher chose. A manually typed precision (in Menu.typed_cells,
    supplied as `typed_cells`) has no automatic reason."""
    plan = {}
    for model, _, _ in chosen:
        value, mine, start = precisions[model], facts.get(model, Facts()), offered.get(model)
        automatic = (model, PRECISION_SETTING.name) not in typed_cells
        why = start.why if automatic and start is not None and start.value == value else None
        stored = known_stored(mine)
        plan[model] = Loading(value, bool(stored), unquantized_for(mine, value), mine.trained, why,
                              mine.metadata_unknown, mine.stored if not stored else None, mine.adapter is None)
    return plan


def mismatch_lines(chosen, plan, facts, rows):
    """The session start's yellow lines about precision: each model at another precision than its training's (P4),
    and each model with no training of its own whose start the launcher chose for a reason: a base at its adapters'
    quantized precision ("NAME: 4-bit, as its adapter ADAPTER.", QP14) or one whose unknown size kept it at 16-bit."""
    lines = []
    for entry in chosen:
        loading, trained = plan[entry[0]], trained_precision(facts.get(entry[0], Facts()))
        if trained is None:
            if loading.why and loading.why != loading.metadata_unknown:
                lines.append(f"{menu_name(entry, rows)}: {precision.words(loading.value)}, {loading.why}.")
            continue
        if mismatch := training_mismatch(loading, facts[entry[0]]):
            reason = f" ({loading.why})" if loading.why else ""
            lines.append(f"{menu_name(entry, rows)}: {mismatch}{reason}; "
                         "its answers may differ from the trained model's.")
    return lines


def training_mismatch(loading, facts):
    """The words for a known difference between the precision a model loads at and the one it was trained at
    ("4-bit, trained at 16-bit"), from the plan's `loading` and the model's `facts`; None when they agree or
    either is unknown. The one home of that wording, for the start's yellow line and for a refusal."""
    trained = trained_precision(facts) if facts is not None else None
    if trained is None and loading is not None and loading.trained is not None and loading.trained.at is not None:
        trained = loading.trained.at.precision
    if loading is not None and trained is not None and trained != loading.value:
        return f"{precision.words(loading.value)}, trained at {precision.words(trained)}"
    return None


def refusal_training(chosen, plan, facts, rows):
    """The text a refusal line ends with (QM3): for each of the refused `chosen` models whose precision differs
    from its training's, " NAME: requested 4-bit, trained at 16-bit."; "" when none does."""
    details = []
    for entry in chosen:
        model = entry[0]
        difference = training_mismatch((plan or {}).get(model), (facts or {}).get(model))
        if difference:
            details.append(f" {menu_name(entry, rows) if rows else entry[1]}: requested {difference}.")
    return "".join(details)


def precision_record(loading, health=None):
    """A model's precision as its records keep it (the keyed run.json's "precision", benchmark's
    PRECISION_RECORD_VARIABLE): "asked" in words, what its server's /health said it loaded ("loaded", "loaded_as")
    once it has, "stored" for a model that loads as stored, "unquantized_dtype" when P7 gave one, then how it was
    trained ("trained_at" with "trained_from") or why that is not known ("trained_unknown"), and the launcher's
    reason when it chose the precision ("why")."""
    record = {"asked": precision.words(loading.value)}
    if health:
        record["loaded"] = precision.words(health.get("precision"))
        record["loaded_as"] = health.get("described")
    if loading.stored:
        record["stored"] = True
    if loading.unquantized:
        record["unquantized_dtype"] = loading.unquantized
    trained = loading.trained
    if trained is not None and trained.at is not None:
        record["trained_at"], record["trained_from"] = precision.words(trained.at.precision), trained.at.read_from
    else:
        record["trained_at"] = None
        record["trained_unknown"] = (trained.unknown if trained is not None else
                                     loading.metadata_unknown if loading.adapter_unknown else FULL_MODEL)
    if loading.metadata_unknown:
        record["metadata_unknown"] = loading.metadata_unknown
    if loading.config_precision:
        record["config_precision"] = precision.words(loading.config_precision)
    if loading.why:
        record["why"] = loading.why
    return record


def precision_words(loading):
    """What the line naming a model about to load adds for its precision: " at 4-bit", or nothing at 16-bit (and
    nothing for a session given no plan)."""
    return "" if loading is None or loading.value == DEFAULT_PRECISION else f" at {precision.words(loading.value)}"


def loading_words(temperature, loading):
    """What the line naming a model about to load adds: " at 4-bit, temperature 0.7", " at 4-bit",
    " at temperature 0.7" (temperature_words), or nothing for 16-bit at 0."""
    said = precision_words(loading)
    if not said:
        return temperature_words(temperature)
    return said + (f", temperature {temperature_text(temperature)}" if temperature else "")


def server_precision_flags(loading):
    """server.py's flags for a model's Loading (P7): --precision with its value (every server, at 16-bit too, but
    not for a stored precision server.py does not name, which it loads as stored anyway), and --unquantized-dtype
    float32 when P7 says so. None (no plan) gives none."""
    if loading is None:
        return []
    flags = ["--precision", loading.value] if loading.value in precision.PRECISIONS else []
    return flags + (["--unquantized-dtype", loading.unquantized] if loading.unquantized else [])


def no_room_line(name, loading, err, sixteen=True):
    """The one line of a model that has no room at its quantized precision (P6), from devices.NoRoom: the model, its
    precision, the GB it needs and the GB free on the best card, and the ways out: free memory on that card, or
    choose 16-bit for it, offered only when the session with that one change passes preflight (`sixteen`,
    fits_at_sixteen's answer; QP13 and QM4). A model that loads as stored cannot change its precision, so its line
    never offers 16-bit."""
    shown, other = precision.words(loading.value), precision.words(DEFAULT_PRECISION)
    at = f"loads as stored, at {shown}, which" if loading.stored else f"at {shown}"
    offer = sixteen and not loading.stored
    if err.best is None:
        return f"{name} {at} needs an NVIDIA GPU, and {err}" + (f"; choose {other} for {name}." if offer else ".")
    need = "an unknown amount of memory" if err.need is None else f"{err.need:.1f} GB"
    ways = "free memory on that card" + (f", or choose {other} for {name}" if offer else "")
    return (f"{name} {at} needs {need} on an NVIDIA GPU (plus {err.margin:.1f} GB kept free), and the best card, "
            f"{err.where}, has {err.free:.1f} GB free: {ways}.")


# ---------------------------------------------------------------- 3. the model server

def make_private(path):
    """Create a folder readable only by this user; OpenClaw insists on that for its state."""
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def hold_single_instance_lock():
    """Stop with a clear message when another launcher already uses STATE_DIR.

    OpenClaw allows one chat per state folder, and two launchers would overwrite each other's
    config. The lock is released automatically when this process exits.
    """
    handle = open(LOCK_PATH, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        die(f"another chat or benchmark started by this launcher is still running (state folder {STATE_DIR}). "
            "Close it first, then try again.")
    return handle


# ---------------------------------------------------------------- what this launcher started
#
# The rule: this tool never signals a process it did not start in the same run, and then only
# through the Popen handle it started it with. No pid read from any file is ever signalled.
#
# CHILDREN_FILE lists the children this launcher started (the model servers, the fan-out, the chat's
# OpenClaw): each one's pid, start time and what it is. It exists only so that, after a launcher was
# killed outright (kill -9, a crash), the next start can name what is still running and stop there;
# the user decides what to do with those processes. A clean exit removes it.

RECORD_MAX_BYTES = 1_000_000   # a record is a few hundred bytes; a bigger file is not one this launcher wrote
RECORD_MAX_ENTRIES = 64        # a launcher records a handful of children; more is not a record it wrote
WHAT_MAX_CHARS = 200           # "what" is printed back, so it is kept short and printable
PS_ENV = {"LC_ALL": "C", "TZ": "UTC0"}   # a start time reads the same in every run, whatever the locale or zone
_RECORDED = []                 # this run's entries; the file is only ever written from this list
_HEALTH = {}                   # {model: its server's /health answer once ready} (serve), for its precision's records
_LOADED = []                   # the models whose server became ready in this session (serve): STOPPED_NOTE is said
                               # after a session only when it loaded one, and forget_session empties it


def process_start(pid):
    """When process `pid` started, as `ps -o lstart=` prints it in PS_ENV, or None when it is not a
    running process of this user (process_starts). Reads only."""
    return process_starts([pid]).get(pid)


def recordable_pid(pid):
    """Whether `pid` is a whole number from 2 to 2**31 - 1: the only pids a record may hold or ps is asked about."""
    return isinstance(pid, int) and not isinstance(pid, bool) and 1 < pid < 2**31


def process_starts(pids):
    """{pid: start time} for those of `pids` that are running processes of this user, each start time
    as `ps -o lstart=` prints it in PS_ENV; a pid that has ended, is a zombie, is another user's or is
    not a pid at all is left out. A pid and its start time name one process: a later process given the
    same pid has another start time. One ps call for all of them, so checking a record takes one call
    whatever it holds (and it holds at most RECORD_MAX_ENTRIES). Reads only."""
    wanted = sorted({pid for pid in pids if recordable_pid(pid)})
    if not wanted:
        return {}
    try:   # ps leaves out a pid that names no process; its status is 1 only when none of them does
        answer = oneshot.run_captured(["ps", "-o", "pid=", "-o", "uid=", "-o", "stat=", "-o", "lstart=",
                                       "-p", ",".join(map(str, wanted))],
                                      text=True, timeout=10, env={**os.environ, **PS_ENV})
    except (OSError, subprocess.SubprocessError):
        return {}
    found = {}
    for line in answer.stdout.splitlines():
        fields = line.strip().split(None, 3)
        if len(fields) != 4 or not all(field.isascii() and field.isdigit() for field in fields[:2]):
            continue
        pid, owner, state, started = int(fields[0]), int(fields[1]), fields[2], fields[3]
        if pid in wanted and not state.startswith("Z") and owner == os.geteuid():
            found[pid] = started
    return found


def command_lines(pids):
    """{pid: its command line as ps shows it now, as one short printable line} for those of `pids` that
    are running; one ps call. Reads only: it is what the user would be stopping."""
    wanted = sorted({pid for pid in pids if recordable_pid(pid)})
    if not wanted:
        return {}
    try:
        answer = oneshot.run_captured(["ps", "-ww", "-o", "pid=", "-o", "args=", "-p", ",".join(map(str, wanted))],
                                      text=True, errors="replace", timeout=10, env={**os.environ, **PS_ENV})
    except (OSError, subprocess.SubprocessError):
        return {}
    found = {}
    for line in answer.stdout.splitlines():
        fields = line.strip().split(None, 1)
        if fields and fields[0].isascii() and fields[0].isdigit() and int(fields[0]) in wanted:
            found[int(fields[0])] = printable(fields[1] if len(fields) == 2 else "")
    return found


def printable(text):
    """`text` as one short printable line, as a record entry must be."""
    return "".join(c if c.isprintable() else "?" for c in text)[:WHAT_MAX_CHARS]


def record_entry(entry):
    """Whether one entry of a record has the fields this launcher writes: a pid from 2 to 2**31 - 1, a
    printable start time and a printable, short "what"."""
    if not isinstance(entry, dict):
        return False
    pid, started, what = entry.get("pid"), entry.get("started"), entry.get("what")
    return (recordable_pid(pid)
            and isinstance(started, str) and 0 < len(started) <= 64 and started.isprintable()
            and isinstance(what, str) and len(what) <= WHAT_MAX_CHARS and what.isprintable())


def read_record():
    """The entries of CHILDREN_FILE, [] when there is none. Safe on any file: it is opened without
    following a link and without blocking, and read only when it is a regular file of at most
    RECORD_MAX_BYTES. Anything else (a link, a FIFO, a device, a folder, a big file, bad JSON, entries
    of another shape, more than RECORD_MAX_ENTRIES of them) counts as no record: one line says the file was ignored, it is moved aside as
    <name>.ignored-<date>-<time> so it does not come back, and nothing it names is touched. Never raises."""
    try:
        handle = os.open(CHILDREN_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return []
    except OSError as err:   # a link (ELOOP), no permission, a socket...
        return ignore_record(f"it could not be opened ({err.strerror or err})")
    try:
        if not stat.S_ISREG(os.fstat(handle).st_mode):
            return ignore_record("it is not a regular file")
        data = b""
        while len(data) <= RECORD_MAX_BYTES:
            chunk = os.read(handle, RECORD_MAX_BYTES + 1 - len(data))
            if not chunk:
                break
            data += chunk
    except OSError as err:
        return ignore_record(f"it could not be read ({err.strerror or err})")
    finally:
        os.close(handle)
    if len(data) > RECORD_MAX_BYTES:
        return ignore_record(f"it is larger than {RECORD_MAX_BYTES:,} bytes")
    try:
        entries = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        return ignore_record("it is not JSON")
    if not isinstance(entries, list):
        return ignore_record("it is not a list of the entries this launcher writes")
    if len(entries) > RECORD_MAX_ENTRIES:
        return ignore_record(f"it holds {len(entries):,} entries, and a launcher records at most a handful "
                             f"(more than {RECORD_MAX_ENTRIES} is not a record it wrote)")
    if not all(map(record_entry, entries)):
        return ignore_record("it is not a list of the entries this launcher writes")
    return entries


def ignore_record(why):
    """Say in one line that CHILDREN_FILE was ignored and why, move it aside, and return no entries."""
    target = CHILDREN_FILE.with_name(f"{CHILDREN_FILE.name}.ignored-{time.strftime('%Y%m%d-%H%M%S')}-"
                                     f"{uuid.uuid4().hex[:6]}")
    try:
        os.rename(CHILDREN_FILE, target)   # renames the entry itself, whatever it is; follows no link
        where = f"moved aside to {target.name}"
    except OSError:
        where = "it stays where it is"
    ui.say(f"Ignored {CHILDREN_FILE}: {why}; {where}. Nothing it names was touched.", "yellow")
    return []


def write_record():
    """Replace CHILDREN_FILE whole with _RECORDED: written to a new file beside it, created with
    O_EXCL and O_NOFOLLOW (so no link or earlier file is ever written through), then renamed over it,
    so a kill mid-write leaves the old record. Returns the error, or None."""
    temporary = CHILDREN_FILE.with_name(f".{CHILDREN_FILE.name}.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with open(handle, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(_RECORDED) + "\n")
        os.replace(temporary, CHILDREN_FILE)
        return None
    except OSError as err:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        return err


def remember_child(process, what):
    """Add a child just started to the record, for the next start to name should this launcher be
    killed outright, and return the process. Never raises: a record that cannot be written costs one
    line. A child whose start time cannot be read (it has ended already) is not recorded."""
    started = process_start(process.pid)
    if started is None:
        return process
    _RECORDED.append({"pid": process.pid, "started": started, "what": printable(what)})
    failed = write_record()
    if failed is not None:
        ui.say(f"Could not record {printable(what)} in {CHILDREN_FILE} ({failed.strerror or failed}); "
               "if this launcher is killed outright, nothing will name it.", "yellow")
    return process


def local_time(started):
    """A recorded start time (UTC, as ps prints it in PS_ENV) in this machine's local time, for the user."""
    try:
        moment = datetime.datetime.strptime(started, "%a %b %d %H:%M:%S %Y")
    except ValueError:
        return f"{started} UTC"
    return moment.replace(tzinfo=datetime.timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def check_earlier_run():
    """Right after the lock is taken: does a record left by an earlier run name processes still running?

    Entries whose process has ended, or whose pid now names a later process, are dropped. When none
    is left, the record is deleted and the launch goes on with no word. When any is still running,
    the launcher exits with status 1 after naming each one: its pid, when it started, the label the
    record gives it, and its command line as ps shows it now, so the user sees what they would be
    stopping. The message does not say who started them: a record is only a file, so the label is
    the record's word and the command line is the process's own. This launcher signals none of them:
    it never signals a process it did not start in this run.
    """
    entries = read_record()
    starts = process_starts([entry["pid"] for entry in entries])
    running = [entry for entry in entries if starts.get(entry["pid"]) == entry["started"]]
    if not running:
        try:
            CHILDREN_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        return
    die(earlier_run_message(running, command_lines([entry["pid"] for entry in running])))


def earlier_run_message(running, commands):
    """The refusal for record entries still running: what each one is now, and how the launch can go on."""
    lines = [f"a record left by an earlier run, {CHILDREN_FILE}, names processes that are still running:"]
    for entry in running:
        lines.append(f"  pid {entry['pid']}, started {local_time(entry['started'])}, "
                     f"recorded as \"{entry['what']}\"")
        lines.append(f"    now running: {commands.get(entry['pid']) or '(its command line could not be read)'}")
    lines.append("This launcher starts once these processes have ended or the record is removed. "
                 "It stops no process it did not start itself.")
    return "\n".join(lines)


def free_ports(count):
    """Ask the operating system for `count` different free TCP ports on 127.0.0.1 (all held open
    while they are chosen, so none is handed out twice)."""
    probes = [socket.socket() for _ in range(count)]
    try:
        for probe in probes:
            probe.bind(("127.0.0.1", 0))
        return [probe.getsockname()[1] for probe in probes]
    finally:
        for probe in probes:
            probe.close()


def server_log(index, count):
    """The log of model `index` of `count` chosen: SERVER_LOG for a lone model, server-1.log,
    server-2.log ... when several are chosen."""
    return SERVER_LOG if count == 1 else STATE_DIR / f"server-{index + 1}.log"


def start_server(model, port, placement, chat_template, log_path, temperature, keep, append=False,
                 precision_flags=()):
    """Start server.py as a child process writing to log_path (after what it holds, with append),
    on the device its placement (devices.place) gives, with the environment devices.server_env makes
    of it: only its card when placed on one, no card when it must not use one, else the launcher's own.

    The child gets its own session so that Ctrl-C in the chat does not reach it directly;
    this launcher always stops it itself (see stop_server). Its stdin is /dev/null, so nothing it
    loads can read the terminal the menus and the chat read: a question such as transformers' "Do
    you wish to run the custom code?" fails at once in the server's log instead of taking the
    user's keystrokes. chat_template is a borrowed template file for a model that has none
    (lend_chat_template), or None. `temperature` is the model's (the settings step's), always passed, so a
    model whose own generation settings sample is sampled only when the user asked for it. `precision_flags` are its
    precision's (server_precision_flags: --precision, every time the launcher starts a server, and --unquantized-dtype
    when the model's training says so).

    keep(process) puts the new process where the caller's cleanup looks (a list it stops on the way out). It is
    called right after the start, with stop signals held back for both (oneshot.uninterrupted), so no Ctrl-C,
    SIGTERM or SIGHUP can land between them; it must only store the handle. The record (remember_child) comes after.
    """
    command = [sys.executable, str(SERVER_SCRIPT), "--model", model, "--port", str(port),
               "--device", placement["device"], "--temperature", temperature_text(temperature), *precision_flags]
    if chat_template:
        command += ["--chat-template", str(chat_template)]
    if REPO_CODE["all"] or model in REPO_CODE["allowed"]:   # never for a model that was not allowed
        command.append(REPO_CODE_FLAG)
    environment = hub.child_env(devices.server_env(placement, os.environ))
    with open(log_path, "a" if append else "w") as log:
        with oneshot.uninterrupted():
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=environment)
            keep(process)
    return remember_child(process, f"the model server for {model.rstrip('/').split('/')[-1]}")


def start_fanout(port, backends, keep):
    """Start fanout.py in front of the model servers, as a child writing to FANOUT_LOG. `backends`
    is [(display name, port)] in the order the answers are shown. keep(process) is called as in
    start_server, right after the start and with stop signals held back."""
    command = [sys.executable, str(FANOUT_SCRIPT), "--port", str(port)]
    for name, backend_port in backends:
        command += ["--backend", f"{name}=http://127.0.0.1:{backend_port}"]
    with open(FANOUT_LOG, "w") as log:
        with oneshot.uninterrupted():
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            keep(process)
    return remember_child(process, "the fan-out")


def server_ready(port):
    """True when /health answers 200; False while the server is starting or loading."""
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route 127.0.0.1 via a proxy
    try:
        with no_proxy.open(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def server_health(port):
    """/health's answer as a dict once the server is ready (server.py's: "status", "precision", "unquantized_dtype",
    "described"), or None when it does not answer 200 with a JSON object."""
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with no_proxy.open(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
            answer = json.loads(reply.read().decode("utf-8")) if reply.status == 200 else None
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return answer if isinstance(answer, dict) else None


def confirm_precision(model, name, port, log_path, loading):
    """After a server is ready (P8): the precision its /health says it loaded must be the one it was asked for
    (`loading`, its Loading; a server given none is not checked), else its start failed: ModelFailed, in one line.
    A /health that names no precision is a difference too. What it said is kept for the records (_HEALTH)."""
    if loading is None:
        return
    health = server_health(port) or {}
    loaded = health.get("precision")
    if loaded != loading.value:
        said = precision.words(loaded) if loaded else "a precision it did not say"
        raise ModelFailed(f"the model server for {name} loaded it at {said}, not at {precision.words(loading.value)} "
                          f"as asked (log: {log_path})")
    _HEALTH[model] = health


def log_size(log_path):
    """How many bytes the log holds now (0 when there is none): where a restart's own lines begin."""
    try:
        return log_path.stat().st_size
    except OSError:
        return 0


def log_since(log_path, offset):
    """The log's text from byte `offset` on ('' when it cannot be read)."""
    try:
        with open(log_path, "rb") as log:
            log.seek(offset)
            return log.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def wait_until_ready(server, port, what, log_path, offset=0, quiet_status=None):
    """Poll /health until `what` (the model server for a model, or the fan-out) is ready. When the
    process dies, print the tail of what it wrote to the log from byte `offset` on (a restart
    appends to the old server's log, whose access lines would hide the reason) and raise
    ModelFailed; also after LOAD_TIMEOUT_SECONDS. A process that ended with `quiet_status` raises
    without the tail: the caller says in its own words why (serve, for REPO_CODE_STATUS), and the
    process's own lines stay in its log. The process itself is looked at first, every round: one that
    has ended is reported as stopped before it was ready even when something else answers /health
    on its port (free_ports lets the port go before the process takes it)."""
    started = time.time()
    while True:
        oneshot.stop_checkpoint()
        if server.poll() is not None:
            if server.returncode != quiet_status:
                tail = log_since(log_path, offset).splitlines()[-LOG_TAIL_LINES:]
                print("\n".join(tail), file=sys.stderr)
            raise ModelFailed(stopped_line(what, server.returncode, log_path))
        ready = server_ready(port)
        oneshot.stop_checkpoint()
        if ready:
            return
        if time.time() - started > LOAD_TIMEOUT_SECONDS:
            raise ModelFailed(f"{what} did not become ready within {LOAD_TIMEOUT_SECONDS // 60} minutes "
                              f"(log: {log_path})")
        time.sleep(HEALTH_POLL_SECONDS)


def stopped_line(what, status, log_path):
    """The line for a server that ended before it was ready: why when its exit says it (`status`, the process's
    returncode: -9 is SIGKILL, which this launcher never sends a server that is still starting, while the kernel
    sends it to the process it ends when the machine runs out of memory; QP15), and where its full log is."""
    if status == -signal.SIGKILL:
        return (f"{what} was killed (SIGKILL) before it was ready; this most often means the machine ran out of "
                f"memory (full log: {log_path})")
    return f"{what} stopped before it was ready (full log: {log_path})"


def stop_server(server):
    """Stop a server child: terminate, wait, and kill it if it does not exit in time. A stop signal that comes
    meanwhile waits until this is done (oneshot.uninterrupted), so it cannot cut the kill short."""
    with oneshot.uninterrupted(cleanup=True):
        if server is None or oneshot.post_kill_timed_out(server) or server.poll() is not None:
            return
        server.terminate()
        try:
            server.wait(STOP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            server.kill()
            oneshot.wait_after_kill(server)


def stop_all(processes):
    """stop_server for each of `processes`, in the order given: every one is stopped even when stopping an earlier
    one raised, and the first such error is raised once all were tried. A stop signal that comes meanwhile waits
    until all were tried (oneshot.uninterrupted), so it skips no one; each stop's own time limit bounds the wait."""
    first = None
    with oneshot.uninterrupted(cleanup=True):
        for process in processes:
            try:
                stop_server(process)
            except BaseException as err:
                if first is None:
                    first = err
    if first is not None:
        raise first


def code_source(model):
    """Where the code a model's server would run comes from, in words: an adapter's base model's
    repository, else the model's own."""
    try:
        base = tooluse.adapter_base(model)
    except Exception:   # the Hub cannot be reached: name the model's own repository
        base = None
    return f"the repository of its base model ({base})" if base else f"its own repository ({model})"


def ask_repo_code(model, name):
    """Whether `model`, whose server stopped with REPO_CODE_STATUS, may run its repository's own code
    in this run. Asked at most once per model and run, and only when stdin and stdout are both a
    terminal, so input piped in for something else can never answer it; Enter is no. A yes adds the
    model to REPO_CODE["allowed"]."""
    if model in REPO_CODE["asked"] or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    REPO_CODE["asked"].add(model)
    ui.say(f"To load {name}, Python code from {code_source(model)} has to run: its architecture is not part "
           "of transformers. If you allow it, all the Python code declared by the repositories this model "
           "loads from will run, even where transformers has its own, with your rights on this machine, as "
           "any program you start does. Allow it only for a repository you trust.", "yellow")
    if ui.answer("Allow it for this run? [y/N] ").lower() not in ("y", "yes"):
        return False
    REPO_CODE["allowed"].add(model)
    return True


def repo_code_refusal(model, name):
    """Why `model` is not loaded after a no to ask_repo_code (or with no terminal to ask in), and how to
    allow it: in a launch that asks what next (REPO_CODE["again"]), the question is asked again in the next
    session that loads it; any other launch is told to run again with --allow-repo-code."""
    how = ("you will be asked again when a later session loads it" if REPO_CODE["again"]
           else "to allow it, run again with --allow-repo-code")
    return (f"{name} needs Python code from {code_source(model)} to load, and this tool runs a repository's "
            f"code only when allowed: {how}")


def serve(chosen, indexes, placements, borrowed, temperatures, keep, append=False, plan=None):
    """Start server.py for each chosen model in `indexes` at once, so they load side by side, each
    where its placement (one per index) puts it, at its temperature ({model: value}; the loading line
    says it when it is not 0) and at its precision (`plan`, {model: Loading}: its server's flags, and the loading
    line says it when it is not 16-bit), then wait until every one is ready and has loaded the precision asked
    (confirm_precision). Returns
    [(process, port)]. When one fails (ModelFailed) or the user presses Ctrl-C, the servers started
    here are stopped before the error goes on. With append (a restart), each log keeps what it
    held, such as why the server stopped. A server that stopped because its model needs its
    repository's own code (REPO_CODE_STATUS) is started once more, with that code allowed, when the
    user says yes to ask_repo_code; otherwise that model fails, saying how it can be allowed
    (repo_code_refusal). Either way
    the user sees the launcher's words, not the server's own lines, which name the server's own flag
    (--trust-remote-code): those stay in the server's log. keep(process) is called with every server as it
    starts (start_server), so the caller's own cleanup holds each one from its start; serve's own holds it too."""
    started = []
    try:
        for index, placement, port in zip(indexes, placements, free_ports(len(indexes))):
            model, name, _ = chosen[index]
            log = server_log(index, len(chosen))
            offset = log_size(log) if append else 0    # a restart's own lines begin here
            loading = (plan or {}).get(model)
            print(f"Loading {name}{loading_words(temperatures[model], loading)} (this can take a minute; log: {log}) ...",
                  flush=True)
            entry = [None, port, name, log, offset, time.time(), model, placement]
            started.append(entry)                   # before its process: stop_server(None) does nothing
            start_server(model, port, placement, borrowed.get(model), log, temperatures[model], held(entry, keep),
                         append, server_precision_flags(loading))
        for entry in started:
            process, port, name, log, offset, began, model, placement = entry
            try:
                wait_until_ready(process, port, f"the model server for {name}", log, offset,
                                 quiet_status=None if REPO_CODE["all"] else REPO_CODE_STATUS)
            except ModelFailed:
                if process.returncode != REPO_CODE_STATUS or REPO_CODE["all"]:
                    raise
                if not ask_repo_code(model, name):
                    raise ModelFailed(repo_code_refusal(model, name)) from None
                loading = (plan or {}).get(model)
                print(f"Loading {name}{loading_words(temperatures[model], loading)} again, with its repository's code "
                      "allowed ...", flush=True)
                entry[4], entry[5] = log_size(log), time.time()
                start_server(model, port, placement, borrowed.get(model), log, temperatures[model], held(entry, keep),
                             append=True, precision_flags=server_precision_flags(loading))
                wait_until_ready(entry[0], port, f"the model server for {name}", log, entry[4])
            confirm_precision(model, name, port, log, (plan or {}).get(model))
            ready = "Model ready" if len(started) == 1 else f"{name} ready"
            print(f"{ready} after {time.time() - entry[5]:.0f} s.", flush=True)
            _LOADED.append(model)
    except BaseException:
        stop_all([process for process, *_ in started])
        raise
    return [(process, port) for process, port, *_ in started]


def held(entry, keep):
    """start_server's keep for one of serve's entries: the new process goes into the entry (serve's own cleanup)
    and to the caller's keep."""
    def store(process):
        entry[0] = process
        keep(process)
    return store


def model_parameters(model, is_local, rows, facts=None):
    """A chosen model's parameter count, or None when it is not known (never zero): a local checkpoint's from its
    safetensors headers (`facts`, Facts.parameters), else its menu row's, else the Hub's (hub_facts) for a repo id or
    a local adapter's base given by repo id. An adapter given by repo id is sized by its base, as a menu pick is.
    Refuse a selected repo the Hub does not know. A dependency the Hub cannot identify leaves the size unknown."""
    if is_local and facts is None:
        facts = model_facts(model)
    if facts is not None and facts.parameters is not None:
        return facts.parameters
    row = menu_row_of(model, rows)
    if row is not None:
        return row["parameters"] or None
    target = facts.base if is_local else model
    if not target:
        return None
    try:
        if is_local and precision.local_folder(target) is not None:
            return None
        return hub_facts(hub.api(), target)[2] or None
    except Exception as err:
        if not is_local and hub.repository_unknown(err):
            model_not_found(model)
        return None


def plan_placement(chosen, rows, requested, plan=None, facts=None, counts=None, *,
                   cards=None, session_groups=None, suggest_sixteen=True):
    """Where each of `chosen` would run (devices.place, all together, as they load side by side): an NVIDIA card
    with room for its GPU estimate (needs_gb, before rounding), else Apple's GPU, the CPU last. A model at 8 or 4 bits
    (`plan`, {model: Loading}; `facts`, {model: Facts}) needs precision.gpu_need_gb's estimate on an NVIDIA card and
    never goes anywhere else (placement_needs); at 16-bit nothing changes. Prints nothing and starts nothing, so a
    session can be refused before any download. `counts` are the models' parameter counts when the caller already
    has them. Returns (placements, parameter counts). Raises ModelFailed with one line when a model can be placed
    nowhere: a quantized model with no card that has room for it (no_room_line), --device cuda with no card that
    has room, or models left to the CPU or Apple's GPU that cannot fit this machine's RAM (check_cpu_memory). A
    quantized model is never left to the CPU, so no model ever gets both the no-room line and the RAM line.
    A 16-bit suggestion checks the same card snapshot and all `session_groups`, or just this group when called
    alone. The alternative check turns off further suggestions to avoid rechecking the same failed plan."""
    needs, only, counts = placement_needs(chosen, rows, plan, facts, counts)
    if cards is None and requested not in ("cpu", "mps"):
        cards = devices.gpus()
    try:
        placements = devices.place(needs, requested or "auto", cards=cards, nvidia_only=only if any(only) else None)
    except devices.NoRoom as err:
        model, name, _ = chosen[err.position]
        loading = plan[model]
        sixteen = suggest_sixteen and not loading.stored and fits_at_sixteen(
            model, session_groups if session_groups is not None else [chosen], rows, requested, plan, facts, cards)
        detail = refusal_training([chosen[err.position]], plan, facts, rows)
        raise ModelFailed(no_room_line(name, loading, err, sixteen) + detail) from None
    except devices.NoCudaRoom as err:
        detail = refusal_training([chosen[err.position]], plan, facts, rows)
        raise ModelFailed(str(err) + detail) from None
    except ValueError as err:
        raise ModelFailed(str(err)) from None
    check_cpu_memory(chosen, counts, placements, needs, cards, (facts, requested), plan, rows)
    return placements, counts


def fits_at_sixteen(model, groups, rows, requested, plan, facts, cards):
    """Whether the whole session would pass preflight with only `model` changed to 16-bit (QM4): True when every
    one of the session's `groups` places on the same `cards` snapshot, False at the first refusal. The check
    itself offers no further alternative (suggest_sixteen=False), so it cannot recurse."""
    alternative = {**plan, model: plan[model]._replace(value=DEFAULT_PRECISION, unquantized=None)}
    try:
        for group in groups:
            plan_placement(group, rows, requested, alternative, facts, cards=cards, suggest_sixteen=False)
    except ModelFailed:
        return False
    return True


def place_models(chosen, rows, requested, plan=None, facts=None, planned=None):
    """Where each chosen model runs, with one line per model saying where and why. `planned` is plan_placement's
    answer when this placement was already checked. A chat uses its plan from before the downloads. A benchmark
    passes the plan checked for the model's turn, when free card memory may have changed. Without a plan this
    function computes it. Returns (placements, parameter counts). Raises ModelFailed as plan_placement does:
    the chat stops with that line, and a benchmark session counts a failure at a model's turn and goes on."""
    placements, counts = planned if planned is not None else plan_placement(chosen, rows, requested, plan, facts)
    for (_, name, _), placement in zip(chosen, placements):
        ui.say(placement_line(name, placement))
    return placements, counts


def plan_session_placements(chosen, rows, device, benchmark, plan=None, facts=None, idle=()):
    """Plan a whole session before anything is downloaded or started, so a model that can run nowhere here ends
    the session in one line instead of in a load that exhausts the machine's memory. A chat loads its models
    side by side, so they are planned together; a benchmark session loads one model at a time, so each is
    planned alone, except the models in `idle` (indexes, idle_models): they run nothing in this session and are
    never loaded, so they are not planned, their answer is None, and no 16-bit suggestion weighs them
    (session_groups). Returns one plan_placement answer per group, including for --device cuda, where nothing
    falls back to RAM. Every group uses the same card snapshot. This makes an explicit CUDA refusal as early as
    the auto or CPU refusals, with the same placement error it would have printed at load time. Raises
    ModelFailed for the first group that cannot run."""
    groups = session_groups(chosen, benchmark, idle)
    cards = None if device in ("cpu", "mps") else devices.gpus()
    if not benchmark:
        return [plan_placement(chosen, rows, device, plan, facts, cards=cards, session_groups=groups)]
    return [None if index in idle else plan_placement([entry], rows, device, plan, facts, cards=cards,
                                                     session_groups=groups) for index, entry in enumerate(chosen)]


def session_groups(chosen, benchmark, idle=()):
    """The groups a session loads, as plan_placement's `session_groups`: a chat's models together, a benchmark
    session's each alone, leaving out the models in `idle` (indexes, idle_models), which are never loaded."""
    if not benchmark:
        return [chosen]
    return [[entry] for index, entry in enumerate(chosen) if index not in idle]


def check_room(chosen, rows, device, plan, facts, together):
    """Check all placements before a session starts anything, including on explicitly requested CUDA.

    A chat's chosen models are checked together (`together`, as they load side by side), and a benchmark checks
    them separately (one at a time). Each quantized model must have room on NVIDIA at its chosen precision. A
    16-bit model must fit its allowed device, too. The check shares plan_session_placements' placement and
    diagnostics and discards its plan, so the caller starts nothing and changes no model's chosen precision.
    A failed placement raises ModelFailed with the line the launcher would print."""
    plan_session_placements(chosen, rows, device, not together, plan, facts)


def idle_models(chosen, plans, tools):
    """The indexes of a benchmark session's models that run nothing (benchmark.idle_models: a model that cannot use
    tools, chosen for labores, anulus or versus only): run_session never starts them, so plan_session_placements does not
    plan where they would load. Empty for a chat (`plans` None)."""
    return benchmark_module().idle_models([model for model, _, _ in chosen], plans, tools) if plans else set()


def placement_line(name, placement):
    """One line saying where a model runs and why, from its placement."""
    if placement["device"] == "cuda":
        return f"{name} runs on a GPU: {placement['why']}."
    if placement["device"] in ("cpu", "mps"):
        where = "the CPU" if placement["device"] == "cpu" else "Apple's GPU"
        return f"{name} runs on {where}: {placement['why']}."
    return f"{name}: {placement['why']}."


def ram_gb():
    """This machine's RAM in GB, or None when the system does not say."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (AttributeError, ValueError, OSError):
        return None


def ram_least_gb(counts):
    """The least RAM models of these parameter counts hold on the CPU or Apple's GPU, loaded side by side: their
    weights alone in float32, CPU_MIN_BYTES_PER_PARAMETER each (a lower bound; the one home of this rule)."""
    return sum(count for count in counts if count) * CPU_MIN_BYTES_PER_PARAMETER / 1e9


def ram_refuses(counts):
    """True when this machine's RAM cannot hold models of these counts even at ram_least_gb: what a placement on
    the CPU or Apple's GPU is refused by (check_cpu_memory). A count not known is not counted, and RAM that cannot
    be read refuses nothing."""
    have = ram_gb()
    return bool(have) and have > 0 and ram_least_gb(counts) > have


def runs_at_sixteen(count, cards, device):
    """True when a model of `count` parameters can run at 16-bit on this machine now: an NVIDIA card has room for
    its 16-bit estimate (needs_gb, as devices.place asks with `cards`, gpus()'s reading), or, under any --device but
    cuda, RAM that can hold it (ram_refuses). A size not known counts as able: a CPU placement of it is not refused
    either."""
    if not count:
        return True
    try:
        placement = devices.place([needs_gb(count, on_gpu=True)], device or "auto", cards=cards)[0]
    except ValueError:                               # --device cuda with no card that has room
        return False
    return placement["device"] == "cuda" or not ram_refuses([count])


def lower_precision(count, facts, cards, device):
    """(precision, GB) of the highest quantized precision a model of `count` parameters (`facts`, its Facts) could
    run at on an NVIDIA card that has room for it now, or None: none for a model stored quantized, one whose size
    or config is not known, or a launch where 8 and 4 bits cannot run (quantized_refusal). What the RAM line offers
    besides a GPU at 16-bit (check_cpu_memory)."""
    if facts is None or known_stored(facts) or not count or not cards:
        return None
    for value in sorted(precision.QUANTIZED, reverse=True):          # "8bit" before "4bit"
        need = quantized_need(count, facts.config, value, unquantized_for(facts, value))
        if quantized_refusal(value, cards, device) is None and has_room(need, cards, device):
            return value, need
    return None


def check_cpu_memory(chosen, counts, placements, gpu_needs, cards, lower=None, plan=None, rows=None):
    """Refuse a placement that cannot fit: when the models left to the CPU or Apple's GPU (both use the
    machine's RAM) need more for their weights alone, at CPU_MIN_BYTES_PER_PARAMETER, than the machine has in
    total, raise ModelFailed with one line: what they need at the least, what is here, and what would let them
    run (their GPU estimates, the most any NVIDIA card has free now, and for a model that can take one a lower
    precision with room on a card now: lower_precision, given `lower`, ({model: Facts}, the --device asked)). Until
    2026-12 the launcher only warned and loaded anyway: a 27-billion-parameter model on a 63 GB machine was read
    into RAM until the kernel killed it. A model whose parameter count is unknown is not counted, and when the RAM cannot be read
    nothing is refused: both behave as before. Between this lower bound and the CPU estimate the warning of
    show_cpu_memory still applies. If a refused model's settings differ from its training, give both precisions
    on the same line."""
    shared = [(entry, count, gpu_need)
              for entry, count, placement, gpu_need in zip(chosen, counts, placements, gpu_needs)
              if count and placement["device"] != "cuda"]
    shared_counts = [count for _, count, _ in shared]
    if not shared or not ram_refuses(shared_counts):
        return
    have, least = ram_gb(), ram_least_gb(shared_counts)
    names = ", ".join(name for (_, name, _), _, _ in shared)
    multiple = len(shared) > 1
    subject = f"{names} together need" if multiple else f"{names} needs"
    gpu = ", ".join(f"{name} about {need:.1f} GB" for (_, name, _), _, need in shared)
    remedy = "Run fewer models together or use NVIDIA GPUs" if multiple else "Use an NVIDIA GPU"
    cards = devices.gpus() if cards is None else cards
    free = (f" The most any visible NVIDIA card has free now is {max(card['free_gb'] for card in cards):.1f} GB."
            if cards else "")
    facts, device = lower if lower is not None else ({}, None)
    offers = [(name, found) for (model, name, _), count, _ in shared
              if (found := lower_precision(count, (facts or {}).get(model), cards, device))]
    offer = "".join(f" Or choose {precision.words(value)} for {name}, which needs {need:.1f} GB on an NVIDIA GPU, "
                    f"and a card has room for it now." for name, (value, need) in offers)
    detail = refusal_training([entry for entry, _, _ in shared], plan, facts, rows)
    raise ModelFailed(f"{subject} at least {least:.1f} GB of RAM for float32 weights, but this machine has "
                      f"{have:.1f} GB. {remedy} ({gpu} on a GPU, plus placement margin).{free}{offer}{detail}")


def show_cpu_memory(chosen, counts, placements):
    """Before starting a multi-model chat, when some models are not on an NVIDIA card:
    the RAM those need together (the sum of their CPU estimates, as in the menu before rounding) and
    a plain warning when that is more than this machine has. A card is never over-filled (place
    counts what it gave), so the RAM is what can run out. It never refuses: the estimates err high."""
    off_card = [(name, count) for (_, name, _), count, placement in zip(chosen, counts, placements)
                if placement["device"] != "cuda"]
    if not off_card:
        return
    total = sum(needs_gb(count, on_gpu=False) for _, count in off_card if count)
    unknown = [name for name, count in off_card if not count]
    have = ram_gb()
    many = len(off_card) > 1
    line = (f"The {len(off_card)} models not on a GPU need" if many else "The model not on a GPU needs") + \
        f" about {total:.0f} GB of RAM"
    line += f" (no estimate for {', '.join(unknown)})" if unknown else ""
    ui.say(line + (f"; this machine has {have:.0f} GB." if have else "."))
    if have and total > have:
        ui.say(f"Warning: that is more than the {have:.0f} GB of RAM here, so running them together may "
               "fail or make the machine very slow.", "yellow")


# ---------------------------------------------------------------- 4. the OpenClaw config

def install_plugin():
    """Copy the lean-prompt plugin into STATE_DIR, so OpenClaw loads it from a private path."""
    target = STATE_DIR / "plugin" / PLUGIN_ID
    make_private(target.parent)
    shutil.copytree(PLUGIN_SOURCE, target, dirs_exist_ok=True)
    os.chmod(target, 0o700)
    return target


def write_config(model_id, port, plugin_dir):
    """Write openclaw.json: one local provider, one model, no tools, and the short system prompt."""
    config = {
        "agents": {"defaults": {
            "model": {"primary": f"{PROVIDER_ID}/{model_id}"},
            "skipBootstrap": True,          # do not create AGENTS.md, SOUL.md and the like
            "contextInjection": "never",    # and never inject workspace files into the prompt
            "skills": [],
            "thinkingDefault": "off",
        }},
        "tools": {"deny": ["*"], "toolSearch": False},   # chat only: these models cannot call tools
        "update": {"checkOnStart": False},
        "logging": {"consoleLevel": "error"},
        # Only our plugin may load. This also keeps OpenClaw's bundled provider plugins from
        # probing other services (for example the Hugging Face router when HF_TOKEN is set).
        "plugins": {
            "allow": [PLUGIN_ID],
            "load": {"paths": [str(plugin_dir)]},
            "entries": {PLUGIN_ID: {
                "enabled": True,
                "hooks": {"allowConversationAccess": True},   # without it the hook is skipped
                "config": {"systemPrompt": SYSTEM_PROMPT_FILE.read_text().strip()},
            }},
        },
        "models": {"providers": {PROVIDER_ID: {
            "baseUrl": f"http://127.0.0.1:{port}/v1",
            "apiKey": "local",
            "api": "openai-completions",
            "models": [{
                "id": model_id,
                "name": model_id.split("/")[-1],
                "input": ["text"],
                "reasoning": False,
                "contextWindow": DECLARED_CONTEXT_WINDOW,
                "maxTokens": REPLY_TOKENS,
            }],
        }}},
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n")


# ---------------------------------------------------------------- 5. the chat

def openclaw_paths():
    """Where OpenClaw keeps its state, config and cache: all inside STATE_DIR."""
    return {"OPENCLAW_STATE_DIR": str(STATE_DIR / "state"),
            "OPENCLAW_CONFIG_PATH": str(CONFIG_PATH),
            "XDG_CACHE_HOME": str(STATE_DIR / "cache")}


def openclaw_env():
    """Environment for OpenClaw: this process's, with all of OpenClaw's state, config and cache inside
    STATE_DIR, and without the Hugging Face token (oneshot.HUB_TOKEN_VARIABLES, the one list of its
    names): OpenClaw talks only to the local servers and never needs it. With OPENCLAW_QUIET, so the chat
    and a single message with -m start without OpenClaw's banner and its tagline."""
    env = {name: value for name, value in os.environ.items() if name not in oneshot.HUB_TOKEN_VARIABLES}
    return {**env, **openclaw_paths(), **OPENCLAW_QUIET}


def forward_stderr(process, source, sink):
    """Copy OpenClaw's stderr (`source`, the pipe -m gives `process`) on to `sink` (the launcher's own stderr)
    unchanged, each chunk as soon as it comes, and return once OpenClaw has exited and what it wrote has been copied.
    Nothing is dropped or reworded: OpenClaw's warnings and errors read as they would on the terminal, only without
    the spinner it draws on a terminal alone. The pipe's end is not waited for: once OpenClaw has exited, only what
    is already in the pipe is copied, for at most OPENCLAW_DRAIN_SECONDS, since a process OpenClaw started may still
    hold the pipe open."""
    descriptor, deadline = source.fileno(), None
    while True:
        oneshot.stop_checkpoint()         # a stop whose exception was discarded still ends the copy, as in wait_child
        if deadline is None and process.poll() is not None:
            deadline = time.monotonic() + OPENCLAW_DRAIN_SECONDS
        wait = 0.1 if deadline is None else max(0.0, min(0.1, deadline - time.monotonic()))
        if not readable([descriptor], [], [], wait)[0]:
            if deadline is not None:      # it has exited and nothing more is waiting, or the drain time is up
                return
            continue
        chunk = os.read(descriptor, OPENCLAW_READ_BYTES)
        if not chunk:                     # every writer has closed it
            return
        sink.write(chunk)
        sink.flush()
        if deadline is not None and time.monotonic() >= deadline:
            return


def run_openclaw(arguments, *, one_message=False):
    """Run OpenClaw in the foreground from STATE_DIR and return its exit status (openclaw_status).

    While it runs, and already while it is started, Ctrl-C belongs to OpenClaw, so this process ignores it and
    cleans up after (oneshot.foreground_interrupts, entered before the start). A SIGTERM or SIGHUP still stops it.
    OpenClaw is started with stop signals held back (oneshot.uninterrupted) until `process` holds it,
    then recorded in CHILDREN_FILE like the servers. Whatever ends this process's part after the start
    (SIGTERM or SIGHUP, during the record or the wait) kills OpenClaw through that handle and reaps it,
    so nothing is left waiting for it (subprocess.Popen's own `with` waits for it without a kill). A
    further stop signal waits until the kill and the reaping are done (oneshot.uninterrupted).
    With -m (one_message), OpenClaw's stderr is a pipe whose bytes this process copies on unchanged
    (forward_stderr), so OpenClaw draws no progress spinner (OPENCLAW_READ_BYTES' comment); its stdout, and for a
    chat every stream, stays the terminal.
    """
    command, environment = [str(OPENCLAW_BIN), *arguments], openclaw_env()
    process = None
    try:
        # Entered before the start, as main set Ctrl-C's no-op before it: a Ctrl-C typed while OpenClaw is being
        # started is OpenClaw's too, not a stop of the whole launch; a SIGTERM or SIGHUP there still is one.
        with oneshot.foreground_interrupts():
            sys.stdout.flush()
            sys.stderr.flush()        # what this process printed comes first; OpenClaw's stderr is written below it
            with oneshot.uninterrupted():
                process = subprocess.Popen(command, cwd=STATE_DIR, env=environment,
                                           stderr=subprocess.PIPE if one_message else None)
            remember_child(process, "OpenClaw")
            if one_message:
                with process.stderr:
                    forward_stderr(process, process.stderr, sys.stderr.buffer)
            status = oneshot.wait_child(process)
    except BaseException:
        if process is not None:
            with oneshot.uninterrupted(cleanup=True):
                if process.poll() is None:
                    process.kill()
                    oneshot.wait_after_kill(process)
        raise
    return openclaw_status(status)


def openclaw_status(returncode):
    """OpenClaw's exit status as the launcher passes it on. A process ended by a signal (Popen's negative
    returncode) becomes 128 plus the signal number, as a shell reports it, never a negative exit status (which
    sys.exit turns into 256 minus it). Ended by SIGINT, which is a Ctrl-C while the chat is still starting,
    before OpenClaw reads the keys itself, or one that catches it while it is exiting, after it has given the
    terminal back, it raises KeyboardInterrupt instead, so the launch ends as every other
    Ctrl-C does: "Interrupted." and status 130, with every server stopped on the way out. -m's one message is
    ended so only in the moment before OpenClaw's agent handles SIGINT itself; once it does, a Ctrl-C makes it
    print its own line and exit 130, which one_message_status turns into the same KeyboardInterrupt."""
    if returncode == -signal.SIGINT:
        raise KeyboardInterrupt
    return 128 - returncode if returncode < 0 else returncode


def one_message_status(status):
    """-m's status from run_openclaw, with a Ctrl-C during the reply ending the launch as every other Ctrl-C does.
    OpenClaw's agent handles that SIGINT itself: it stops the reply, prints its own line and exits 130, which
    the launcher once passed on as it was, with no "Interrupted." after it. Now 130 raises KeyboardInterrupt,
    so chat stops the servers on the way out and the launcher prints "Interrupted." and exits 130, the same
    status as before. The line OpenClaw prints first (2026.12.2: a red "[diagnostic] lane task error ...
    AbortError", on stderr, since it logs a user's abort as an error) still comes through."""
    if status == 128 + signal.SIGINT:
        raise KeyboardInterrupt
    return status


def session_name(reference):
    """A stable chat session name per model, so each model keeps its own conversation.

    `reference` is the model's canonical reference: the repo id of a Hub model, or the resolved
    absolute path of a local folder. The name is a readable slug of its last part plus a short
    hash of the whole reference. The slug alone is not enough: "alice/chat-1b" and "bob/chat-1b"
    give the same slug, and so do two folders with the same name in different places.
    """
    last_part = reference.rstrip("/").split("/")[-1]
    readable = re.sub(r"[^a-z0-9]+", "-", last_part.lower()).strip("-") or "model"
    digest = hashlib.sha1(reference.encode("utf-8")).hexdigest()[:SESSION_HASH_CHARS]
    return f"{readable}-{digest}"


# ---------------------------------------------------------------- 6. benchmarks (the work is in benchmark.py)

def benchmark_module():
    """Import benchmark.py on first use, so the chat never depends on the benchmark code."""
    import benchmark
    return benchmark


def ask_mode(names, after=False, earlier=None, back=False):
    """After a pick from the menu: chat (the default, on Enter) or run benchmarks. With `after` (a session of
    this launch has just ended: next_session), the same question with AFTER_SESSION's two rows below the
    modes, other models or quit; the highlight still starts on the first row, or on `earlier` (the answer
    when it was last asked). With `back` the question may return a ui.Back."""
    title = f"What to do with {names[0]}" if len(names) == 1 else f"What to do with these {len(names)} models"
    menu = ui.Menu(title, (ui.Column("mode"), ui.Column("", {"style": "dim"})),
                   tuple(ui.Row((mode, about), value=mode) for mode, about in MODES + (AFTER_SESSION if after else ())))
    return ui.choose_one(menu, "a mode", "Mode", default=MODES[0][0], default_label=MODES[0][0], earlier=earlier,
                         back=back)


def jobs_for_run(asked, errands):
    """How many calls a benchmark run makes at once: `asked` (--jobs) whenever the user gave it,
    otherwise ERRAND_JOBS for a run with errands (`errands` True) and DEFAULT_JOBS for a run of
    questions only. benchmark.run_session asks it for each run and puts the answer in LOYALTY_BENCH_JOBS.

    Questions go several at once because most of a question's time is OpenClaw starting a fresh
    session, not the model (Human.md, "Questions run several at a time"). Errands go one at a time:
    the one model server answers one request at a time, so errands run side by side finish no
    sooner, and each takes longer against probatio's 900-second limit for an errand (Qwen/Qwen3.5-4B
    on an RTX 3060, natio's smoke tier at four at a time: a median of 547 s per errand, up to 1688 s
    for one that probatio had to try twice). An errand lost to that limit spoils the measurement; a
    slower run does not. probatio takes one --jobs for a whole run, so the questions of a run with
    errands go one at a time too.
    """
    if asked is not None:
        return asked
    return ERRAND_JOBS if errands else DEFAULT_JOBS


def set_benchmark_variables(name):
    """Set what the benchmark code reads (oneshot, the bridge, probatio's adapter): the openclaw
    executable, the state folder, OpenClaw's config file and the model's name (for reports; set again
    for each model). They are set before any benchmark code runs. How many calls go at once (LOYALTY_BENCH_JOBS)
    is set for each run by benchmark.run_session, from jobs_for_run.

    OpenClaw's state and cache folders (OPENCLAW_STATE_DIR, XDG_CACHE_HOME) are never put in this
    process's environment: everything started from it inherits that environment, and XDG_CACHE_HOME
    would move the Hugging Face cache of a model server started again and of probatio into the state
    folder, where the model is not. Each OpenClaw call gets its own folders from oneshot (slot_env),
    and the chat's OpenClaw gets them in its own environment (openclaw_env).
    """
    os.environ.update({"LOYALTY_BENCH_OPENCLAW_BIN": str(OPENCLAW_BIN), "LOYALTY_BENCH_STATE_DIR": str(STATE_DIR),
                       "OPENCLAW_CONFIG_PATH": str(CONFIG_PATH), "LOYALTY_BENCH_MODEL_NAME": name})


def print_benchmarks():
    """--list-benchmarks: print the benchmark menu and return 0."""
    benchmark = benchmark_module()
    try:
        benchmarks = benchmark.load_benchmarks(AUTHOR)
    except benchmark.BenchmarkError as err:
        die(str(err))
    benchmark.print_benchmark_menu(benchmarks, AUTHOR)
    return 0


def run_benchmarks(chosen, plans, tools, device, rows, borrowed, plugin_dir, agent, temperatures, jobs=None,
                   plan=None, facts=None, planned=None):
    """Every planned benchmark on every chosen model, one model at a time, never two servers at once:
    download the model, start its server, run each benchmark (benchmark.run_session), stop it.
    `tools` ({model: tooluse.Verdict}) keeps a model that cannot use tools to Class I. `temperatures`
    is {model: value}: each server runs at its model's, and the benchmark code records it (its
    TEMPERATURE_VARIABLE, set before each model). `plan` ({model: Loading}) likewise gives each its precision, which
    the benchmark code records from PRECISION_VARIABLE (its words) and PRECISION_RECORD_VARIABLE (precision_record:
    set before the model, then again once its server has said what it loaded); `facts` ({model: Facts}) sizes a
    quantized model (place_models). `jobs` is --jobs (None when not given); each run's
    number of calls at once comes from jobs_for_run. The selected card goes to the summary once its model server
    is ready, so the errand estimate uses the card on which it runs.
    Every server started is held in `servers` from its start (serve's keep) and stopped on the way out, whatever
    the exit: each model's own stop has done so already, unless a stop came before run_session held it."""
    benchmark = benchmark_module()
    servers = []
    placed_cards = {}
    idle = idle_models(chosen, plans, tools)
    if planned is None:
        planned = plan_session_placements(chosen, rows, device, True, plan, facts, idle=idle)
    groups = session_groups(chosen, True, idle)

    def start_model(index):
        """Get model `index` ready for its runs; return (check, stop) for benchmark.run_session."""
        model, name, is_local = chosen[index]
        os.environ[benchmark.TEMPERATURE_VARIABLE] = temperature_text(temperatures[model])   # first, for its records
        loading = (plan or {}).get(model)
        if loading is not None:                                  # the same for its precision, before anything loads
            os.environ[benchmark.PRECISION_VARIABLE] = precision.words(loading.value)
            os.environ[benchmark.PRECISION_RECORD_VARIABLE] = json.dumps(precision_record(loading))
        live = {}

        def launch(again=False):
            """Place the model (alone: one model at a time), start its server and point OpenClaw's config at it."""
            entry = [chosen[index]]
            # VRAM may change while earlier models run or before a server restarts.
            placement = plan_placement(entry, rows, device, plan, facts, planned[index][1], session_groups=groups)
            if not again and not is_local:
                download(model)
            placements, _ = place_models(entry, rows, device, plan, facts, placement)
            (live["server"], live["port"]), = serve(chosen, [index], placements, borrowed, temperatures, servers.append,
                                                    append=again, plan=plan)
            if loading is not None:                              # what its server said it loaded, for the records
                os.environ[benchmark.PRECISION_RECORD_VARIABLE] = json.dumps(precision_record(loading,
                                                                                              _HEALTH.get(model)))
            try:
                write_config(BENCHMARK_MODEL_ID, live["port"], plugin_dir)
            except BaseException:
                stop_server(live["server"])
                raise
            placed_cards[model] = placements[0].get("gpu_name")

        launch()
        os.environ["LOYALTY_BENCH_MODEL_NAME"] = name    # for the reports; OpenClaw's own folders never go here

        def check():
            """Before each run: nothing while the server answers /health. When it has stopped (or no
            longer answers), say so and start it again, once; ModelFailed when that fails."""
            for _ in range(HEALTH_RETRIES):
                oneshot.stop_checkpoint()
                if live["server"].poll() is not None:
                    break
                ready = server_ready(live["port"])
                oneshot.stop_checkpoint()
                if ready:
                    return
                time.sleep(1)
            stop_server(live["server"])
            ui.say(f"The model server for {name} has stopped; starting it again for the next run.", "yellow")
            launch(again=True)

        def stop():
            """Stop the model's server."""
            stop_server(live["server"])
        return check, stop

    try:
        return benchmark.run_session([model for model, _, _ in chosen], plans, agent_label(agent), start_model,
                                     tools, jobs_for=lambda errands: jobs_for_run(jobs, errands),
                                     temperatures={model: temperature_text(temperatures[model])
                                                   for model, _, _ in chosen},
                                     precisions={model: precision_record(plan[model])
                                                 for model, _, _ in chosen} if plan else None,
                                     placed_cards=placed_cards)
    finally:
        stop_all(servers)


def compare_session_name(models):
    """The chat session for several models chatted with together: the same set, in any order, keeps
    one conversation, and every other set has its own."""
    digest = hashlib.sha1("\n".join(sorted(models)).encode("utf-8")).hexdigest()[:SESSION_HASH_CHARS]
    return f"compare-{len(models)}-models-{digest}"


def serve_chat_models(chosen, placements, borrowed, temperatures, keep, plan):
    """Wait for each model to load before starting the next on Apple Silicon's shared memory."""
    indexes = range(len(chosen))
    if not any(placement["device"] == "mps" for placement in placements):
        return serve(chosen, indexes, placements, borrowed, temperatures, keep, plan=plan)

    # MPS can temporarily wire much more memory while loading than it needs once ready.
    servers = []
    for index, placement in zip(indexes, placements):
        servers.extend(serve(chosen, (index,), (placement,), borrowed, temperatures, keep, plan=plan))
    return servers


def chat(chosen, args, rows, borrowed, plugin_dir, temperatures, plan=None, facts=None, planned=None):
    """The chat, or one message with -m. One model: OpenClaw talks to its server. Several: every
    model gets its own server, at its own temperature (`temperatures`, {model: value}; OpenClaw names
    none, so each server answers at its own) and precision (`plan`, {model: Loading}; `facts` sizes it).
    On MPS the servers load one at a time. OpenClaw talks to fanout.py in front of them,
    which asks each model in turn and answers with a labelled section per model. Every process
    started here is stopped on the way out, whatever the exit. A chat that cannot start (ModelFailed: a
    model that cannot be downloaded or loaded, a no to the repository-code question, a fan-out that does
    not start) says why in the launcher's "error: ..." line; a model that fails to download or load has its own
    reason above it (the download child's error, or the end of the server's log, which wait_until_ready prints
    when the server has stopped; one that is still not ready after LOAD_TIMEOUT_SECONDS has that line alone).
    In a launch that asks what next (asks_after_session)
    it then returns 1 and the question follows, as after a failed benchmark session, the first session
    included; any other launch ends there with status 1, as it always has."""
    processes = []
    try:
        if planned is None:
            planned = plan_placement(chosen, rows, args.device, plan, facts)
        for model, _, is_local in chosen:
            if not is_local:
                download(model)
        placements, counts = place_models(chosen, rows, args.device, plan, facts, planned)
        if len(chosen) > 1:
            show_cpu_memory(chosen, counts, placements)
        servers = serve_chat_models(chosen, placements, borrowed, temperatures, processes.append, plan)
        if len(chosen) == 1:
            model_id, port, session = chosen[0][1], servers[0][1], session_name(chosen[0][0])
        else:
            port = free_ports(1)[0]
            backends = [(name, server_port) for (_, name, _), (_, server_port) in zip(chosen, servers)]
            fanout = start_fanout(port, backends, processes.append)
            wait_until_ready(fanout, port, "the fan-out (fanout.py)", FANOUT_LOG)
            model_id, session = COMPARE_MODEL_ID, compare_session_name([model for model, _, _ in chosen])
        write_config(model_id, port, plugin_dir)
        if args.message:
            once = ["agent", "--local", "--agent", "main", "--session-id", f"once-{uuid.uuid4().hex[:12]}",
                    "--message", args.message]
            return one_message_status(run_openclaw(once, one_message=True))
        several = "" if len(chosen) == 1 else " Every model answers each message, in its own section."
        print(f"Starting the chat.{several} Type /reset to clear the conversation and /exit to quit.", flush=True)
        return run_openclaw(["chat", "--session", session])
    except ModelFailed as err:
        return failed_start(args, err)
    finally:
        stop_all(reversed(processes))


def failed_start(args, err):
    """A session that cannot start (ModelFailed: a chat's model, or P6's check before any session): its line, then,
    in a launch that asks what next (asks_after_session), status 1 for main's loop to ask it, as after a failed
    benchmark session; any other launch ends here with status 1 (die)."""
    if not asks_after_session(args):
        die(str(err))
    say_error(str(err))
    return 1


def agent_label(agent):
    """The label of an agent id from AGENTS."""
    return next(label for agent_id, label, *_ in AGENTS if agent_id == agent)


def models_title(agent):
    """The model menu's title: which agent the models are for, and where they come from (AGENTS)."""
    label, source = next((label, source) for agent_id, label, _, source in AGENTS if agent_id == agent)
    return f"Models for {label}, {source.format(author=AUTHOR)}"


def ask_agent(earlier=None, back=False):
    """The first question, before the model menu: which agent runs the models. Enter takes the first, or
    `earlier` (the agent chosen when it was last asked)."""
    menu = ui.Menu("Agent", (ui.Column("agent"), ui.Column("", {"style": "dim"})),
                   tuple(ui.Row((label, about), value=agent_id) for agent_id, label, about, _ in AGENTS))
    return ui.choose_one(menu, "an agent", "Agent", default=AGENTS[0][0], default_label=AGENTS[0][1],
                         earlier=earlier, back=back)


# ---------------------------------------------------------------- 7. one session, and the question after it

# The plan's questions (benchmark.PLAN_QUESTIONS), named here in their order so that building a selection
# never imports the benchmark code (benchmark_module): the chat never depends on it.
BENCHMARK_QUESTIONS = ("benchmarks", "principals", "classes", "tiers", "methods", "plans")


class Menu:
    """The model menu's rows and notes, read from the Hub once per launch, when first needed (load_menu, or
    resolve_choices for a menu number given on the command line), and reused by every selection after. With them,
    what this launch has read of each chosen model for its precision (`facts`, {model: Facts}, facts_of: once per
    launch), the precision each row was last offered (`offered`, {model: Start}: P4's reason for a start
    the launcher chose), and the manually typed positions (`typed_cells`, (model, setting name)) for the
    latest settings answer."""

    def __init__(self):
        """Start a launch with an unread menu and no stored choices or precision facts."""
        self.rows, self.notes = None, None
        self.precision_reads = PrecisionReads()
        self.facts, self.offered = {}, {}
        self.typed_cells = frozenset()

    def read(self):
        """(rows, notes), reading them now the first time."""
        if self.rows is None:
            self.rows, self.notes = load_menu(self.precision_reads)
        return self.rows, self.notes


def selection_steps(args, menu, previous=None):
    """Every question before a session, as the steps of one selection (ui.run_steps), so that each can be
    gone back to and asked again: the question after a session (only when `previous`, the selection of the
    session that has just ended, is given), the agent, the models, their settings, the mode, then, when a
    benchmark is wanted, the plan's questions (benchmark.PLAN_QUESTIONS). Steps that ask nothing settle what
    the command line or `previous` says: "chosen" (the models as (model, name, is_local), from the menu
    numbers or the command line) and "tools" (the tool verdicts the classes question needs, None for the
    chat) are never questions. A step does nothing that would be wrong after a step back: what depends on
    the final answers is done when the session starts (start_selected)."""
    first = previous is None
    # A model-picking visit can be abandoned with Back, then resumed from another mode.
    previous_typed, visit_typed = menu.typed_cells, frozenset()
    other = lambda answers: not first and answers["after"] == OTHER_MODELS   # the models are asked again
    names = lambda answers: [name for _, name, _ in answers["chosen"]]

    def after(answers, earlier, back, again):
        """The question after a session: Quit (or Ctrl-C at its numbered form) ends the launch, as q does."""
        if first:
            return ui.Settled(None)
        try:
            choice = ask_mode(names(previous), after=True, earlier=earlier, back=back)
        except KeyboardInterrupt:          # Ctrl-C at the numbered question (a list reads it as a key: quit)
            oneshot.accept_numbered_quit()
            print(flush=True)
            raise SystemExit(0)
        if choice == QUIT:
            raise SystemExit(0)
        return choice

    def agent(answers, earlier, back, again):
        if not first:
            return ui.Settled(previous["agent"])
        if args.agent is None and args.model is None and sys.stdin.isatty():
            return ask_agent(earlier, back)
        return ui.Settled(args.agent or AGENTS[0][0])

    def models(answers, earlier, back, again):
        """The menu numbers picked (None when the command line or the session before settles the models)."""
        if (first and args.model is not None) or not (first or other(answers)):
            return ui.Settled(None)
        if menu.rows is None:
            rows, notes = menu.read()
            if not sys.stdin.isatty():     # at a terminal the models question shows the menu itself
                print_menu(rows, notes, answers["agent"])
        return ask_for_choices(menu.rows, menu.notes, answers["agent"], earlier, back)

    def chosen(answers, earlier, back, again):
        if not (first or other(answers)):
            return ui.Settled(previous["chosen"])
        text = args.model if answers["models"] is None else ",".join(str(number) for number in answers["models"])
        picked, rows = resolve_choices(text, menu.rows, read_menu=menu.read)
        if menu.rows is None:              # read for a menu number on the command line (or still None)
            menu.rows = rows
        return ui.Settled(picked)

    def settings(answers, earlier, back, again):
        """{model: {setting name: value}}: the settings screen, right after the models question, unless
        --temperature or --precision settles them (P9: no screen, and each value not named at its start), or the
        command line named the models (DEFAULT_TEMPERATURE and each precision's start). Each model's facts are read
        here, once per launch (facts_of), after any --precision MODEL is checked against the chosen models; what
        each precision row starts at is worked out each time it is reached (PrecisionRows), and kept as offered.
        Edits stay beside the offers on the menu, outside the plain values retained by the step walker."""
        nonlocal visit_typed
        if not (first or other(answers)):
            menu.typed_cells = previous_typed
            return ui.Settled(previous["settings"])
        picked = answers["chosen"]
        named = values_for(PRECISION_FLAG, picked, args.precision, menu.rows, {}, first)[0]   # a bad MODEL ends it now
        facts = facts_of(picked, menu, menu.rows, named)
        named = precision_flag_values(picked, args.precision, menu.rows, facts, first)[0]   # less a stored row's
        precision_rows = PrecisionRows(picked, menu.rows, facts, args.device, named=named)
        start = screen_start(picked, earlier, precision_rows.starts, menu.offered, visit_typed)
        menu.offered.update((model, offered) for (model, _, _), offered in zip(picked, precision_rows.starts))
        if args.temperature or args.precision:
            menu.typed_cells = frozenset()
            temperatures = temperatures_for(picked, args.temperature, menu.rows, first)[0]
            return ui.Settled(settings_of(temperatures, settled_precisions(picked, precision_rows.starts)))
        if args.model is None:
            reply = ask_settings(picked, menu.rows, earlier, back, again,
                                 columns=(TEMPERATURE_SETTING, precision_rows.setting()), start=start)
            going_back = isinstance(reply, ui.Back)
            values, typed = reply.kept if going_back else reply
            visit_typed = frozenset(cell for cell in visit_typed if cell[0] in values) | typed
            menu.typed_cells = visit_typed
            return ui.Back(kept=values) if going_back else values
        menu.typed_cells = frozenset()
        return ui.Settled(settings_of(dict.fromkeys((model for model, _, _ in picked), DEFAULT_TEMPERATURE),
                                      settled_precisions(picked, precision_rows.starts)))

    def mode(answers, earlier, back, again):
        if not first and not other(answers):
            return ui.Settled(answers["after"])
        if args.model is None and args.message is None and args.benchmark is None:
            return ask_mode(names(answers), earlier=earlier, back=back)
        return ui.Settled(None)

    def tools(answers, earlier, back, again):
        """{model: tooluse.Verdict} when a benchmark is wanted, else None; the variables the benchmark code
        reads are set first (set_benchmark_variables)."""
        if args.benchmark is None and answers["mode"] != MODES[1][0]:
            return ui.Settled(None)
        set_benchmark_variables(names(answers)[0])
        benchmark_module()
        return ui.Settled(tool_verdicts(answers["chosen"], menu.rows))

    given = []                             # the plan's flags (benchmark.Given), made when a benchmark is wanted

    def plan_question(name):
        """One of the plan's questions, importing the benchmark code only when a benchmark is wanted; a
        BenchmarkError ends the launch in one line (die), as it always has."""
        def ask(answers, earlier, back, again):
            if answers.get("tools") is None:
                return ui.Settled(None)
            bench = benchmark_module()
            if not given:
                given.append(bench.Given(AUTHOR, args.benchmark or None, args.principal, args.tier, args.classes,
                                         method=args.method, models_named=args.model is not None))
            try:
                return bench.plan_step(given[0], name).ask(answers, earlier, back, again)
            except bench.BenchmarkError as err:
                die(str(err))

        def title(answers):                # asked only for a step that has run, so `given` is made by then
            words = benchmark_module().plan_step(given[0], name).title
            return words(answers) if callable(words) else words
        return ui.Step(name, title, ask)

    return [ui.Step("after", "Mode", after), ui.Step("agent", "Agent", agent), ui.Step("models", "Models", models),
            ui.Step("chosen", "Models", chosen), ui.Step("settings", SETTINGS_TITLE, settings),
            ui.Step("mode", "Mode", mode), ui.Step("tools", "Mode", tools)] + \
        [plan_question(name) for name in BENCHMARK_QUESTIONS]


def select(args, menu, previous=None):
    """Ask every question before a session (selection_steps) and return the answers, {step name: answer}."""
    return ui.run_steps(selection_steps(args, menu, previous))


def start_selected(args, menu, selected):
    """Start the session a selection settled, and return its exit status (start_session). First, now that
    no step back can change them, what depends on the final answers: the yellow line for a --temperature
    left unused by models chosen again (temperatures_for), the same for --precision and for a bare --precision a
    stored model does not take (precision_flag_values), then the placement check (plan_session_placements), and
    only once it passes, one line for each model at another precision than its training's (mismatch_lines, P4;
    a refused model's own line carries both precisions instead, QM3), the line for each base that borrows a chat
    template (lend_templates: Hub reads, a template file each), and the plan's yellow lines about classes
    (benchmark.classes_lines), in the order the questions would have said them. Idle models stay in the
    displayed selection but skip placement, template preparation and the precision lines (they never load)."""
    oneshot.stop_checkpoint()
    chosen, plans = selected["chosen"], selected["plans"]
    idle = idle_models(chosen, plans.plans if plans else None, selected["tools"])
    running = [entry for index, entry in enumerate(chosen) if index not in idle]
    if args.temperature and selected["after"] == OTHER_MODELS:
        for line in temperatures_for(chosen, args.temperature, menu.rows, first_pick=False)[1]:
            ui.say(line, "yellow")
    facts = {model: menu.facts.get(model, Facts()) for model, _, _ in chosen}
    if args.precision and selected["after"] in (None, OTHER_MODELS):
        for line in precision_flag_values(chosen, args.precision, menu.rows, facts,
                                          first_pick=selected["after"] is None)[1]:
            ui.say(line, "yellow")
    settings = selected["settings"]
    plan = loading_plan(chosen, precisions_of(settings), facts, menu.offered, menu.typed_cells)
    try:                    # before any template is borrowed, as before anything is downloaded or started
        planned = plan_session_placements(chosen, menu.rows, args.device, bool(plans), plan, facts, idle=idle)
    except ModelFailed as err:
        return failed_start(args, err)
    for line in mismatch_lines(running, plan, facts, menu.rows):     # an idle model never loads at any precision
        ui.say(line, "yellow")
    borrowed = lend_templates(running, menu.rows)
    for text, style in plans.lines if plans else ():
        ui.say(text, style)
    return start_session(args, chosen, menu.rows, selected["agent"],
                         (borrowed, plans.plans if plans else None, selected["tools"]),
                         temperatures_of(selected["settings"]), plan, facts, planned)


def start_session(args, chosen, rows, agent, settled, temperatures, plan=None, facts=None, planned=None):
    """Run a settled session ((the borrowed templates, the plans or None for the chat, the tool verdicts),
    start_selected's) and return its exit status: the benchmark runs, or the chat (one message with -m),
    each model at its temperature (`temperatures`, the settings step's) and precision (`plan`, loading_plan's;
    `facts` its models' Facts). A session that cannot run here stops before anything starts (`planned`,
    plan_session_placements' answer, made here when not given; failed_start): a model that needs an NVIDIA card
    because of its precision or --device cuda and cannot fit on one, or models left to the CPU or Apple's GPU
    that cannot fit this machine's RAM. Every model it loads is stopped before it returns."""
    borrowed, plans, tools = settled
    if planned is None:
        try:
            planned = plan_session_placements(chosen, rows, args.device, bool(plans), plan, facts,
                                              idle=idle_models(chosen, plans, tools))
        except ModelFailed as err:
            return failed_start(args, err)
    print(flush=True)   # one blank line before the download and loading lines, as between the menus
    for folder in ("state", "cache"):
        make_private(STATE_DIR / folder)
    plugin_dir = install_plugin()
    if plans:
        return run_benchmarks(chosen, plans, tools, args.device, rows, borrowed, plugin_dir, agent, temperatures,
                              args.jobs, plan, facts, planned)
    return chat(chosen, args, rows, borrowed, plugin_dir, temperatures, plan, facts, planned[0] if planned else None)


def asks_after_session(args):
    """True when each session of this launch ends with the question what next (next_session): this
    launch asked the mode question itself (no model, -m or --benchmark on the command line) and both
    input and output are terminals. Any other launch ends after its session, as it always has."""
    return (args.model is None and args.message is None and args.benchmark is None
            and sys.stdin.isatty() and sys.stdout.isatty())


def ended_by_ctrl_c(status):
    """True for a session status that means Ctrl-C ended it: a chat whose OpenClaw exited with 130. A Ctrl-C
    while the chat is still starting, before OpenClaw's chat reads the keys itself, ends OpenClaw by SIGINT, and
    openclaw_status turns that into KeyboardInterrupt: such a launch ends with "Interrupted." and 130 and is
    never asked what next. Once the chat reads
    keys, Ctrl-C is a key to OpenClaw (2026.12.2, its resolveCtrlCAction), and this process ignores SIGINT
    while OpenClaw runs (run_openclaw). On an empty input line the first press only says "press ctrl+c
    again to exit"; a second within one second ends the chat through the same call as /exit, with the
    same status (0). With text in the line, the first press clears it ("cleared input; press ctrl+c again
    to exit") and a second within a second ends the chat. A press more than a second after the last one
    only says it again. So two Ctrl-Cs in a chat end the chat, not the launcher: the question follows,
    as after /exit, and the launcher cannot tell the two apart."""
    return status == 128 + signal.SIGINT


def drop_record():
    """Delete CHILDREN_FILE: every child it names has been stopped (a session's end, or the launcher's)."""
    try:
        CHILDREN_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def forget_session():
    """Between two sessions, when nothing runs: forget what the last one kept for its own run, so the next
    starts as a first session does. Its answers to the repository-code question (asked once per model and
    run, REPO_CODE), its record of children, all stopped by now (_RECORDED, CHILDREN_FILE), and the models it
    loaded (_LOADED)."""
    REPO_CODE["asked"].clear()
    REPO_CODE["allowed"].clear()
    _RECORDED.clear()
    _LOADED.clear()
    _HEALTH.clear()
    drop_record()


def wind_down():
    """Wait for what a benchmark session may still be ending: the calls in flight of a keyed run stopped
    early, which were told to stop and end within about 10 s, whether or not the stopped server's port still
    answers (benchmark.wait_for_wind_down), for at most benchmark.WIND_DOWN_LIMIT_SECONDS. When some are
    still running then, they could not be stopped: one yellow line says how many and what becomes of them
    (their answers are not saved, and quitting may wait for them), and the question is asked anyway. A launch
    that has not imported the benchmark code has nothing to wait for."""
    if "benchmark" not in sys.modules:
        return
    bench = benchmark_module()
    left = bench.wait_for_wind_down()
    if left:
        calls, answers, them = (("1 call", "its answer", "it") if left == 1 else
                                (f"{left} calls", "their answers", "them"))
        ui.say(f"{calls} of the stopped run could not be stopped within {bench.WIND_DOWN_LIMIT_SECONDS} s; "
               f"{answers} will not be saved, and quitting may wait for {them}.", "yellow")


def discard_typed_keys():
    """Drop the keys typed at the terminal while the session ran (an Enter pressed during a long benchmark
    run, to see whether it is still alive), so that none of them answers the numbered question that
    follows. Only the numbered question needs this: a list drops the keys waiting when it first draws
    (ui._List.loop). Without termios, or when standard input is not a terminal, nothing is dropped."""
    if ui.termios is None:
        return
    try:
        ui.termios.tcflush(sys.stdin.fileno(), ui.termios.TCIFLUSH)
    except (ui.termios.error, OSError, ValueError):
        pass


def next_session(args, menu, previous):
    """The question after a session, as the first step of a new selection (select, given `previous`, the
    selection of the session that has just ended): the mode question again for the same models, with
    AFTER_SESSION's rows. Chat or Run benchmarks settles the next session in that mode, the models keeping
    their settings; Choose other models asks the models question again from the menu rows this launch has
    read (no second Hub read), then their settings (the settings screen again, every row starting from 0,
    or --temperature's values for the new models), then the mode question, and a step back from the models
    question returns to the question after the session. Returns the new selection's answers; Quit (or
    Ctrl-C at the numbered form) ends the launch through unless_quit, as q at any question does. When the
    session loaded a model (_LOADED), one dim line first says the models were stopped and the next choice
    loads them again (after a chat that never started, such as a failed download or load or a no to the
    repository-code question, it is left out: nothing was loaded); only then does wind_down wait, at most
    benchmark.WIND_DOWN_LIMIT_SECONDS, for a stopped keyed run's last calls. A Ctrl-C anywhere else in the
    next session's questions ends the launcher as it does in a first session (KeyboardInterrupt goes on)."""
    print(flush=True)
    if _LOADED:
        ui.say(STOPPED_NOTE, "dim")     # first, so a wind-down (only ever after a loaded model) is never silent
    wind_down()
    forget_session()
    if not ui.lists_allowed():          # the list form drops waiting keys itself, at its first draw
        discard_typed_keys()
    return select(args, menu, previous)


def unless_quit(ask):
    """ask(), or None when the user quits at one of its questions: q, Esc or Ctrl-C at a list, q or Ctrl-D
    at a numbered question (ui's SystemExit with status 0). Any other exit (die's status 1, a stop signal's)
    and KeyboardInterrupt go on."""
    try:
        return ask()
    except SystemExit as err:
        if err.code not in (0, None):
            raise
        return None


def main():
    """Run one launcher invocation with stop handlers installed through its final cleanup."""
    with oneshot.launcher_stop_handlers():
        return launch()


def launch():
    """Run the whole flow; every server started is stopped on the way out. The state folder, the lock and
    the check for an earlier run come before any question, so a launcher that cannot start says so before
    anything is asked. Every question before a session is a step of one selection (select), so each can be
    gone back to; the session starts once the last is answered (start_selected). When asks_after_session,
    each session ends with the question what next (next_session), the first step of a new selection, until
    Quit; the exit status is then the last session's."""
    args = parse_args()
    hub.limit_waits()   # before any Hub request: none of them may wait for ever (hub.HUB_TIMEOUT)
    REPO_CODE["all"], REPO_CODE["again"] = args.allow_repo_code, asks_after_session(args)
    disable_progress_bars()   # this process downloads only small files; the model download (a child) shows its bars
    if args.list_benchmarks:
        return print_benchmarks()
    menu = Menu()
    if args.list:
        print_menu(*menu.read(), args.agent or AGENTS[0][0])
        return 0

    make_private(STATE_DIR)
    lock = hold_single_instance_lock()   # kept open for the life of this process
    checked_earlier = False
    try:
        check_earlier_run()
        checked_earlier = True
        oneshot.stop_checkpoint()
        selected = select(args, menu)
        status = start_selected(args, menu, selected)
        while asks_after_session(args) and not ended_by_ctrl_c(status):
            oneshot.stop_checkpoint()
            upcoming = unless_quit(lambda: next_session(args, menu, selected))
            if upcoming is None:
                break
            selected = upcoming
            status = start_selected(args, menu, selected)
        return status
    finally:
        with oneshot.uninterrupted(cleanup=True):
            try:
                if checked_earlier:
                    drop_record()   # every child has been stopped by now
            finally:
                lock.close()


def entrypoint():
    """Dispatch the private weight downloader or run the launcher with its usual Ctrl-C wording."""
    if len(sys.argv) == 3 and sys.argv[1] == "--_download-model":
        fetch(sys.argv[2])
        return 0
    try:
        return main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(entrypoint())
