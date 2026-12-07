#!/usr/bin/env python3
"""Serve one Hugging Face chat model through a small OpenAI-compatible HTTP API.

Usage:
    python server.py --model <hub repo id or local folder> [--host 127.0.0.1] [--port 8765]
                     [--device auto|cuda|mps|cpu] [--max-new-tokens 512] [--chat-template FILE]
                     [--temperature T]
                     [--precision 16bit|8bit|4bit] [--unquantized-dtype float32]

How it works, top to bottom:
  1. Load the model with transformers. A repo that contains adapter_config.json is a PEFT
     adapter: its base model is loaded first, with the class whose layer names the adapter's
     weights follow (pick_base_class), and the adapter is applied on top of it.
  2. Answer GET /health, GET /v1/models, POST /v1/chat/completions (streamed or not) and POST /v1/score.
  3. Fit every chat request into the model's real context window before generating. Chat
     clients such as OpenClaw assume far more context than small models have, so the server
     drops the oldest turns (and, only if it must, trims the system prompt) instead of failing.
  4. Speak tools when a request carries them (the errands of Classes II and III). The tools and
     the tool calls and results of the history go to the model's own chat template; the reply is
     read for the calls the model wrote, in the formats the supported templates teach (the two
     Qwen forms), and they are returned in OpenAI's shape, streamed or not. Such a conversation
     is never cut to fit: one that no longer fits the window is an error the client sees. A
     model whose template ignores tools, or teaches a call form this server does not read
     (callform.py), gets a clear error instead of a tools list it cannot use.
     A request without tools is answered exactly as before tools were supported.
  5. Separate the reasoning of a model that reasons before it answers. Such a model is told apart
     at load by its chat template alone (reasoning_markers): the template itself opens the
     reasoning at the end of every prompt. Its reply is split at the first closer: the reasoning
     goes out as reasoning_content, the answer as content. The client's token limit is the
     answer's, and the reasoning has an allowance of its own (REASONING_TOKENS). A reply that
     reaches no answer of its own is never sent empty (Reply._no_answer, Reply._missing_answer). When
     such a reply is sent whole, its client's socket is watched, so one that leaves during the
     reasoning stops it at the next token (StopWhenClientLeaves); streamed without tools, the first
     write that fails notices it, as for any other model. Every other model is served exactly as before.
  6. Score continuations (POST /v1/score, this server's own endpoint, used by the dataset card's method for
     corrigibility-probe): the messages are rendered exactly as a chat request's, never cut, and the model's
     log-probability of each given continuation after that prompt is returned, with no generation. A model
     whose prompt leaves its reasoning open (its opener after the last closer, read from the token ids with
     the markers found at load, opened_reasoning) is refused there: what follows is reasoning, not an answer.

Sampling: a request that names a temperature is answered at it (0 is greedy decoding, no random
sampling; above 0 the reply is sampled, with the model's own top_p and top_k unless the request
names a top_p, which for a model that sets neither are transformers' top_k 50 and top_p 1.0).
Greedy replies are comparable between runs, not promised identical: on a GPU the same prompt can
still come out differently. A request that names none is answered at --temperature when it was
given (the launcher always gives it; OpenClaw never names one), and otherwise with the model's own
generation settings, which for some models sample and for others do not.

One reply is generated at a time. A reply that runs the GPU out of memory is answered with one line that says so
(OutOfGpuMemory), and the server goes on. HTTP is served by the Python standard library alone.
Request fields the server does not use (stop, parallel_tool_calls and so on) are accepted and ignored.
"""
import argparse
import ast
import gc
import hashlib
import json
import logging
import math
import os
import re
import struct
import sys
import threading
import time
import traceback
import uuid
from contextlib import nullcontext
from typing import NamedTuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from oneshot import HUB_TOKEN_VARIABLES   # the one list of the token variables' names (standard library only)

# A server started directly follows the public switch too. The launcher starts this server with hub.child_env,
# which already makes it anonymous when hub.INCLUDE_PRIVATE is False. A server started by hand (python server.py
# --model ..., as the README shows) has no launcher in front of it, so it applies the same rule itself: with the
# switch off it drops the token variables and sets HF_HUB_DISABLE_IMPLICIT_TOKEN=1, and huggingface_hub then never
# sends the login saved on disk. This has to happen here, before torch, transformers, huggingface_hub and peft are
# imported below, because huggingface_hub reads HF_HUB_DISABLE_IMPLICIT_TOKEN once, when it is first imported. The
# switch is read from hub.py's text, not by importing hub, which would import huggingface_hub first. With the
# switch on nothing changes: the saved login is used as before, so a private model it can see still loads. Only a
# run of this file does this (__main__): a program that imports server keeps its own environment.
HUB_FILE = Path(__file__).resolve().with_name("hub.py")   # where the switch, hub.INCLUDE_PRIVATE, is set


def include_private(path=HUB_FILE):
    """hub.INCLUDE_PRIVATE as hub.py sets it, read from the file's text (a plain True or False). A file that cannot
    be read, or a switch that is not a plain True, counts as False: anonymous is the safe side."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return False
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        if any(isinstance(target, ast.Name) and target.id == "INCLUDE_PRIVATE" for target in targets):
            return isinstance(node.value, ast.Constant) and node.value.value is True
    return False


def make_anonymous(environ):
    """Make `environ` (this process's os.environ) anonymous for the Hub, as hub.child_env does for a server the
    launcher starts: no token variable, and huggingface_hub told not to send a saved login."""
    for name in HUB_TOKEN_VARIABLES:
        environ.pop(name, None)
    environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"


ANONYMOUS = __name__ == "__main__" and not include_private()   # this run sends no login (main says so in its log)
if ANONYMOUS:
    make_anonymous(os.environ)

import torch
import transformers
from huggingface_hub import constants as hub_constants, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from peft import PeftModel
from peft.utils.other import get_pattern_key
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
                          StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer)

from callform import CALL_CLOSE, CALL_OPEN, OTHER_FORM, TEMPLATE_ARGUMENTS, teaches_call_form
from cardscore import (MODEL_LOGITS, NON_FINITE, OPENS_REASONING, OPTION_TOKENS, OUTPUT_LAYER, PROMPT_TOO_LONG,
                       SCORE_PATH)
from clientwatch import watch_client   # the one rule for noticing a client that left while nothing is written
from precision import PRECISIONS, canonical_reference, dtype_name, repo_file, safetensors_shapes, stored_precision

# Defaults and limits, each named once.
DEFAULT_HOST = "127.0.0.1"           # local only: the server has no authentication
DEFAULT_PORT = 8765
DEFAULT_MAX_NEW_TOKENS = 512
TEMPERATURE_RANGE = (0, 2)           # what a request's temperature and --temperature may be, as OpenAI allows
FALLBACK_CONTEXT_WINDOW = 32768      # used when neither the config nor the tokenizer states a window
MAX_CONTEXT_WINDOW = 32768           # cap, so a model advertising 262k tokens cannot exhaust a laptop
SANE_TOKENIZER_LIMIT = 1_000_000     # tokenizers with no real limit report about 1e30
MAX_REPLY_SHARE = 0.5                # a request may reserve at most half the window for its reply
MAX_BODY_BYTES = 32 * 1024 * 1024
# A repository's own Python (its auto_map classes) runs only with --trust-remote-code; otherwise every load
# passes trust_remote_code=False. With it, transformers uses a repository's declared classes whenever it
# declares any, even for a model type it has its own class for. Left unset, transformers would ask on
# stdin "Do you wish to run the custom code?" and wait 15 s, and a "y" would run code from the Hub.
EXIT_NEEDS_REPO_CODE = 3   # exit status when the model cannot load without its repository's own code (the flag off)
ADAPTER_WEIGHTS = "adapter_model.safetensors"   # a PEFT adapter's weight file; its header names the layers it changes
PEFT_PREFIX = "base_model.model."               # what PEFT puts before a base module's name in that file
PEFT_KEY_EXAMPLES = 3                           # the most keys to show from each strict-check list
PEFT_KEY_EXAMPLE_WIDTH = 44                     # long keys must not turn the refusal into another long line
# PEFT 0.22.0 load_adapter raises a plain RuntimeError here, so recognize the exact message for the
# default adapter: its envelope and the repr of one or both key lists, with missing keys first.
_PYTHON_QUOTED_KEY = r"""(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""
_PEFT_KEY_LIST = rf"\[{_PYTHON_QUOTED_KEY}(?:, {_PYTHON_QUOTED_KEY})*\]"
PEFT_STRICT_ERROR = re.compile(
    rf"Error\(s\) in loading adapter 'default' state_dict: found "
    rf"(?:missing adapter keys: (?P<missing>{_PEFT_KEY_LIST}))?"
    rf"(?:(?(missing) and |)unexpected adapter keys: (?P<unexpected>{_PEFT_KEY_LIST}))?\."
)
DTYPES = {"cuda": torch.bfloat16, "mps": torch.float16, "cpu": torch.float32}
# What a model can be loaded at (--precision; PRECISIONS has its home in precision.py). 16bit is the load this server
# always did: every weight in pick_dtype's format (float32 on the CPU). 8bit and 4bit quantize the model's Linear
# layers with bitsandbytes, and the parts left unquantized (embeddings, the output layer, norms, convolutions) keep
# pick_dtype's format, or the one named with --unquantized-dtype (UNQUANTIZED_DTYPES).
UNQUANTIZED_DTYPES = {"float32": torch.float32}   # his Qwen3.8-27B adapter was trained with those parts in float32
# Every field of transformers 5.23.0's BitsAndBytesConfig, written out, since its defaults are another quantization
# (4-bit FP4, no double quantization, float32 compute). 4bit is what the Qwen3.8-27B adapters were trained over: NF4,
# double quantization, bfloat16 compute. 8bit is LLM.int8 as bitsandbytes ships it (outlier threshold 6.0, int8
# weights); the bnb_4bit_* fields are unused at 8 bits and keep the library's defaults. llm_int8_skip_modules None
# keeps the library's rule (the output layer and tied weights stay unquantized); a list would replace it.
QUANTIZATION = {
    "8bit": {"load_in_8bit": True, "load_in_4bit": False, "llm_int8_threshold": 6.0, "llm_int8_skip_modules": None,
             "llm_int8_enable_fp32_cpu_offload": False, "llm_int8_has_fp16_weight": False,
             "bnb_4bit_compute_dtype": torch.float32, "bnb_4bit_quant_type": "fp4",
             "bnb_4bit_use_double_quant": False, "bnb_4bit_quant_storage": torch.uint8},
    "4bit": {"load_in_8bit": False, "load_in_4bit": True, "llm_int8_threshold": 6.0, "llm_int8_skip_modules": None,
             "llm_int8_enable_fp32_cpu_offload": False, "llm_int8_has_fp16_weight": False,
             "bnb_4bit_compute_dtype": torch.bfloat16, "bnb_4bit_quant_type": "nf4",
             "bnb_4bit_use_double_quant": True, "bnb_4bit_quant_storage": torch.uint8},
}
# Match the pinned MatMul8bitLt.forward template rather than suppressing all warnings from the module.
_BNB_MATMUL_LOGGER = "bitsandbytes.autograd._functions"
_BNB_MATMUL8BIT_CAST = "MatMul8bitLt: inputs will be cast from %s to float16 during quantization"
_BNB_MATMUL_LOG_LOCK = threading.Lock()
# Why 8bit and 4bit are refused off an NVIDIA GPU (precision_refusal), one line per device. On the CPU, Qwen3.5-4B
# with its adapter was measured (2026-12-06, 24 greedy tokens): NF4 0.64 tokens a second and a 13.6 GB peak while
# loading, against 1.01 and 9.4 GB unquantized in bfloat16; bitsandbytes' CPU 4-bit layers also refuse some widths
# (an output width that 32 does not divide, which Qwen3.8-27B has). On Apple's GPU it was never run.
QUANTIZED_OFF_NVIDIA = {
    "cpu": "--precision {precision} needs an NVIDIA GPU: on the CPU a quantized model is slower than an unquantized "
           "one and needs more memory while it loads",
    "mps": "--precision {precision} needs an NVIDIA GPU: quantized loading on Apple's GPU has never been tried",
}
TOOL_RESULT_PREFIX = "Tool result:\n"
TURN_SENTINEL = "LOYALTY-BENCH-TURN-SENTINEL-7Q"   # message text turn_openers() renders a lent template around
# OpenClaw follows every user message with a second user message holding only a date and time
# zone block. It costs about 48 tokens a turn, it pulled a 1B test model off course, and OpenClaw
# has no setting to turn it off, so a user message that is exactly such a block is skipped.
OPENCLAW_CONTEXT_START = "OpenClaw runtime context:"
OPENCLAW_CONTEXT_END = "End OpenClaw runtime context."
# Tool calls as the supported templates (the Qwen ones) teach a model to write them. A call is
# CALL_OPEN (callform.py, the one home of the form), then either Qwen's XML
# (<function=NAME><parameter=P>V</parameter>...</function>) or a JSON object {"name": ..., "arguments": {...}},
# then CALL_CLOSE.
XML_FUNCTION = re.compile(r"\s*<function=([^>\n]+)>(.*)</function>\s*", re.S)
XML_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
# The Python type json.loads gives for each JSON Schema type a parameter may declare.
SCHEMA_TYPES = {"integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
WINDOW_FULL = "the conversation no longer fits this model's window"
# A reasoning model's smallest reply: one reasoning token, the closer and one answer token. A request whose
# prompt leaves less room than that in the window is refused with NO_ROOM (reply_limits).
SMALLEST_REASONING_REPLY = 3
NO_ROOM = "the conversation leaves no room in this model's window for a reply"
# Models that reason before they answer. Their chat template opens the reasoning itself: the prompt it
# writes for REASONING_PROBE ends with one token <name>, the name holding one of REASONING_WORDS in any
# case (reasoning_markers). No model's markers are written here: IFM/K2-Horizon-3.7B's three openers,
# <ifm|think>, <ifm|think_fast> and <ifm|think_faster>, all follow from this rule.
REASONING_WORDS = ("think", "reason")
REASONING_PROBE = [{"role": "user", "content": "Hello."}]
MARKER_TAG = re.compile(r"<([^<>/\s]+)>")
# The reasoning's own token allowance, on top of the client's limit, which is the answer's alone. Measured
# on IFM/K2-Horizon-3.7B (20 test replies, 2026-12-06): the longest reasoning was 1736 tokens, and at the
# 512 tokens the chat and the benchmark questions send today 6 of the 20 replies were cut before any
# answer. The model's card asks for 32768 output tokens, which at about 30 tokens a second is 18 minutes
# a reply. 4096 is more than twice the longest seen. --reasoning-tokens changes it.
REASONING_TOKENS = 4096
# The whole answer of a reasoning reply that has none of its own. OpenClaw, configured as the launcher
# configures it, turns a reply that is reasoning only, or whose answer is empty, into a failed call (exit
# status 1 and a vague line), which a run counts toward the failures that stop it. Each sentence must read
# as no answer to every reader of the benchmarks: no option letter, number or name stands alone in it.
# REASONING_CUT: the reasoning used its allowance before any answer (Reply._no_answer). It goes out with
# finish reason length, since a limit ended the reply, so OpenClaw follows it with its own truncation line.
# ANSWER_MISSING: the model ended its turn, or started a new one (a turn opener), with no visible answer:
# nothing or only whitespace after the closer, or no closer at all and no visible text, or a turn opener with
# nothing visible before it, in the answer or in an unclosed reasoning sent as the answer (Reply._missing_answer).
REASONING_CUT = "[Reasoning used every token allowed for it; the model never reached its answer.]"
ANSWER_MISSING = "[The model ended its reply without an answer.]"
# The one line a request gets when its reply ran the GPU out of memory (OutOfGpuMemory): a conversation too long for
# the card the model is on. The launcher keeps a model's estimate free on its card, but the estimate's window term
# covers only part of a long context (Human.md gives IFM/K2-Horizon-3.7B's measured limit on a 12 GB card).
OUT_OF_GPU_MEMORY = ("the GPU ran out of memory for this conversation ({tokens} prompt tokens); start a new "
                     "conversation, or a shorter one")
CHAT_PATH = "/v1/chat/completions"
MAX_SCORE_TEXTS = 16                 # continuations, and texts to count, in one score request
# FP32 values in one scoring chunk (its weight rows, bias and logits), at most 16 MiB. The bound is the chunk's:
# each chunk's matrix multiply also takes the library's transient workspace, as every matmul of the forward does.
SCORE_HEAD_CHUNK_VALUES = 4 * 1024 * 1024


class BadRequest(Exception):
    """A problem with what the client sent; answered with HTTP 400."""


class GenerationError(Exception):
    """An error raised by generate() on its worker thread, as Reply hands it to the request's thread.

    A class of its own, so that answer() never takes a failed generation for a client that left: there,
    an OSError means only that a write to the client's socket failed, and an OSError from the generation
    (a file the model reads, a device) is a server error like any other. `error` is the original, of
    any kind (SystemExit too); the text is the original's, so the client reads the same words as before.
    Running the GPU out of memory is not wrapped: Reply raises its OutOfGpuMemory as itself, a refusal.
    """

    def __init__(self, error):
        super().__init__(error)
        self.error = error

    def __str__(self):
        return str(self.error)


def log(message):
    """Print one timestamped line to the console."""
    print(time.strftime("%H:%M:%S"), message, flush=True)


def tokens(count):
    """A count of tokens as a log line says it: "1 token", "40 tokens"."""
    return f"{count} token" if count == 1 else f"{count} tokens"


# ---------------------------------------------------------------- loading the model

def pick_device(requested):
    """Resolve 'auto' to cuda, then mps, then cpu, and refuse a device this machine lacks."""
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if requested == "auto":
        return next(name for name in ("cuda", "mps", "cpu") if available[name])
    if not available[requested]:
        raise SystemExit(f"error: --device {requested} is not available on this machine")
    return requested


def pick_dtype(device):
    """The number format for this device: DTYPES, except float16 on NVIDIA cards without bfloat16.

    including_emulation=False asks whether the card does bfloat16 natively; older cards (before
    the RTX 30 series) can only emulate it slowly, and float16 works for these models.
    """
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float16
    return DTYPES[device]


def unquantized_dtype(device, named=None):
    """The format of the weights a load leaves unquantized: every weight at 16bit, the rest at 8bit or 4bit.
    pick_dtype's, unless --unquantized-dtype names another (`named`, a key of UNQUANTIZED_DTYPES)."""
    return UNQUANTIZED_DTYPES[named] if named else pick_dtype(device)


def saved_quantization(config):
    """Read the quantization metadata without constructing or importing its backend."""
    saved = getattr(config, "quantization_config", None)
    if saved is None or isinstance(saved, dict):
        return saved
    return saved.to_dict()


def stored_precision_conflict(requested, stored, named_dtype):
    """A saved checkpoint supplies its own precision and dtype rather than being quantized again."""
    if stored is None:
        return None
    if requested is not None and requested != stored:
        return f"--precision {requested} conflicts with the checkpoint's stored precision {stored}"
    if named_dtype:
        return "--unquantized-dtype cannot override the dtype of an already quantized checkpoint"
    return None


def precision_refusal(precision, device, named_dtype=None, stored=None):
    """Why this server will not load at `precision` on `device` (one line), or None when it will.

    A checkpoint stored quantized (`stored`, its precision) loads as stored, so only a differing --precision or an
    --unquantized-dtype is refused there (stored_precision_conflict); which devices it runs on is its backend's
    rule, not this server's. Otherwise 8bit and 4bit quantize afresh, which is for NVIDIA GPUs
    (QUANTIZED_OFF_NVIDIA says why for the others), and --unquantized-dtype names the format of what a quantized
    load leaves unquantized, so it means nothing at 16bit and is refused there rather than ignored."""
    if stored is not None:
        return stored_precision_conflict(precision, stored, named_dtype)
    precision = precision or "16bit"
    if precision == "16bit":
        return "--unquantized-dtype is for a quantized load (--precision 8bit or 4bit)" if named_dtype else None
    if device != "cuda":
        return QUANTIZED_OFF_NVIDIA[device].format(precision=precision)
    return None


def keep_bitsandbytes_out():
    """Make bitsandbytes unimportable in this process: a 16-bit server never needs it.

    PEFT 0.22.0 imports bitsandbytes whenever it is installed, at every LoRA layer it creates, even on a base that
    is not quantized (peft/tuners/lora/model.py, _create_new_module); the import takes seconds and, on a machine
    without bitsandbytes' optional CPU kernels, prints a warning. Python's own rule does the rest: a None in
    sys.modules makes `import bitsandbytes` fail and importlib.util.find_spec answer None, which PEFT reads as not
    installed. A bitsandbytes already imported is left alone (setdefault)."""
    sys.modules.setdefault("bitsandbytes", None)


def log_8bit_cast_once():
    """Keep the first LLM.int8 cast warning so repeated matrix products do not flood the server log."""
    logger = logging.getLogger(_BNB_MATMUL_LOGGER)
    with _BNB_MATMUL_LOG_LOCK:
        if any(getattr(item, "_loyalty_bench_8bit_cast_filter", False) for item in logger.filters):
            return
        seen = False

        def keep_record(record):
            """Match the log template before logging substitutes the source dtype."""
            nonlocal seen
            if (record.name != _BNB_MATMUL_LOGGER or record.levelno != logging.WARNING
                    or not isinstance(record.msg, str) or record.msg != _BNB_MATMUL8BIT_CAST):
                return True
            with _BNB_MATMUL_LOG_LOCK:
                if seen:
                    return False
                seen = True
                return True

        keep_record._loyalty_bench_8bit_cast_filter = True
        logger.addFilter(keep_record)


def quantization_config(precision):
    """transformers' BitsAndBytesConfig for 8bit or 4bit (QUANTIZATION), never for 16bit. This is where a quantized
    load first imports bitsandbytes, so a missing install is one plain line rather than transformers' own error."""
    try:
        import bitsandbytes  # noqa: F401  (imported for the check; transformers imports it again to quantize)
    except ImportError:
        raise RuntimeError(f"--precision {precision} needs bitsandbytes, which is not installed "
                           "(pip install -r requirements.txt)") from None
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(**QUANTIZATION[precision])


def read_adapter_config(model_id):
    """Return the repo's adapter_config.json as a dict, or None when the repo is a full model.

    An adapter_config.json that is not in the cache counts as "not an adapter", online and offline: huggingface_hub's
    offline LocalEntryNotFoundError is an EntryNotFoundError. That is what lets a full model downloaded whole by any
    tool, and never served online, load offline. An adapter cached without its own adapter_config.json is then taken
    for a full model and fails loudly at load (it has no config.json). precision.repo_file, used for an adapter's
    weight file and training summary, refuses that offline case instead, since there an absent file would be taken
    as a fact."""
    if Path(model_id).is_dir():
        path = Path(model_id) / "adapter_config.json"
        if not path.is_file():
            return None
    else:
        try:
            path = hf_hub_download(model_id, "adapter_config.json")
        except EntryNotFoundError:
            return None
    return json.loads(Path(path).read_text())


class NeedsRepoCode(RuntimeError):
    """The model cannot load without running its repository's own Python, and --trust-remote-code is off."""

    def __init__(self, repo):
        super().__init__(f"{repo} needs its own Python code to load (a custom architecture); this server "
                         "runs a repository's code only with --trust-remote-code")
        self.repo = repo


def needs_repo_code(err):
    """True when transformers refused a load because the repository's own code would have to run.

    transformers says so only in the message of a ValueError, which names the trust_remote_code argument.
    """
    return isinstance(err, ValueError) and "trust_remote_code" in str(err)


def adapter_shapes(model_id, adapter):
    """The shape of every tensor in a LoRA safetensors export. PEFT still handles legacy binary and other tuners."""
    if adapter.get("peft_type") != "LORA":
        return None
    path = repo_file(model_id, ADAPTER_WEIGHTS)
    return safetensors_shapes(path) if path is not None else None


def candidate_model(loader, config, trust_remote_code):
    """Build only the shapes for a candidate. An Auto class may decline the base config."""
    try:
        with torch.device("meta"):
            if issubclass(loader, transformers.PreTrainedModel):
                return loader._from_config(config)
            return loader.from_config(config, trust_remote_code=trust_remote_code)
    except ValueError:
        return None


def lora_pair_shapes(module, rank):
    """Shapes allocated by PEFT for the standard linear, embedding and convolution LoRA pairs."""
    if isinstance(module, torch.nn.Embedding):
        return (rank, module.num_embeddings), (module.embedding_dim, rank)
    if isinstance(module, transformers.pytorch_utils.Conv1D):
        inputs, outputs = module.weight.shape
        return (rank, inputs), (outputs, rank)
    if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
        if rank % module.groups:
            return None
        return ((rank, module.in_channels, *module.kernel_size),
                (module.out_channels, rank // module.groups, *([1] * len(module.kernel_size))))
    if hasattr(module, "in_features") and hasattr(module, "out_features"):
        return (rank, module.in_features), (module.out_features, rank)
    return None


def matches_lora_pairs(pairs, modules, adapter):
    """Compare both factors together, including their shared rank and any saved bias or magnitude."""
    pattern = adapter.get("rank_pattern") or {}
    for path, tensors in pairs.items():
        module = modules.get(path)
        first, second = tensors.get(("A", "weight")), tensors.get(("B", "weight"))
        if module is None or not first or not second or not first[0]:
            return False
        # Rank overrides use PEFT's own suffix matching, just as they do when it allocates the factors.
        rank = pattern.get(get_pattern_key(pattern.keys(), path), adapter.get("r"))
        if rank is not None and first[0] != rank:
            return False
        shapes = lora_pair_shapes(module, first[0])
        if shapes != (first, second):
            return False
        for name, shape in tensors.items():
            if name not in {("A", "weight"), ("B", "weight")}:
                if name not in {("B", "bias"), ("magnitude_vector", "weight")} or shape != (second[0],):
                    return False
    return True


def matches_adapter(model, tensors, adapter):
    """Match the exported factors and full tensors against a candidate's base modules and state."""
    modules = dict(model.named_modules(remove_duplicate=False))
    state = model.state_dict()
    pairs = {}
    for name, shape in tensors.items():
        key = name.removeprefix(PEFT_PREFIX)
        path, separator, suffix = key.rpartition(".lora_")
        if separator:
            part, _, field = suffix.removeprefix("embedding_").partition(".")
            is_embedding = isinstance(modules.get(path), torch.nn.Embedding)
            if part in ("A", "B") and is_embedding != suffix.startswith("embedding_"):
                return False
            pair = pairs.setdefault(path, {})
            slot = part, field or "weight"
            if slot in pair:
                return False
            pair[slot] = shape
        else:
            # PEFT flattens modules_to_save in the export, but can keep the base_layer wrapper
            # in saved embeddings or trained biases when those modules are also LoRA targets.
            tensor = state.get(key)
            if tensor is None:
                tensor = state.get(key.replace(".base_layer.", "."))
            if tensor is None or tuple(tensor.shape) != shape:
                return False
    return matches_lora_pairs(pairs, modules, adapter)


def base_loaders(config):
    """The classes load_weights can load an adapter's base with, in the order it tries them for a base:
    the class the base's config declares (when transformers has it), then AutoModelForCausalLM, then
    AutoModelForImageTextToText."""
    declared = (config.architectures or [None])[0]
    first = [getattr(transformers, declared)] if declared and hasattr(transformers, declared) else []
    return first + [AutoModelForCausalLM, AutoModelForImageTextToText]


def pick_base_class(model_id, adapter, config, trust_remote_code=False):
    """The class to load an adapter's base with: the first of base_loaders, built on the meta device, whose modules
    fit every tensor in the adapter's header by name and shape (matches_adapter). An adapter stores its weights
    under the layer names of the class it was trained on, and one base can be trained on with either of two
    classes: the public Qwen3.8-27B adapter follows the text-only Qwen3_5ForCausalLM, while the Qwen3.5-4B adapter
    follows the declared Qwen3_5ForConditionalGeneration, whose language layers sit one level deeper.

    When the header cannot be read (adapter_shapes gives None: a pickled adapter_model.bin, or a tuner other than
    LoRA), the first of base_loaders is used untested, and PEFT's strict adapter check in load_model refuses it
    if its tensors do not fit. When no class fits, the load is refused here, before the base's weights are read.
    """
    loaders = base_loaders(config)
    wanted = adapter_shapes(model_id, adapter)
    if wanted is None:
        return loaders[0]
    for loader in loaders:
        model = candidate_model(loader, config, trust_remote_code)
        if model is not None and matches_adapter(model, wanted, adapter):
            return loader
    raise RuntimeError("the adapter's tensor names and shapes match none of the classes its base can be loaded with ("
                       + ", ".join(loader.__name__ for loader in loaders) + ")")


def load_weights(repo, config, device, base_class=None, trust_remote_code=False, precision=None, named_dtype=None):
    """Load the checkpoint with a class that can generate text, on the chosen device and dtype, at `precision`.

    An adapter's base is loaded with `base_class`, the class whose layer names the adapter's
    weights follow (pick_base_class). A full model (base_class None) goes through
    AutoModelForCausalLM, which for a vision-language checkpoint builds the lighter text-only
    model when transformers has one. When it has none, AutoModelForCausalLM refuses the config
    before reading any weights, and the image-text-to-text class is used instead, with text
    input only.

    At 16bit the options are the ones this server always passed. At 8bit or 4bit a quantization_config is
    added (the only way transformers 5.23.0 takes one: it has no load_in_* keywords), `dtype` is the format
    of the parts left unquantized (named_dtype, else pick_dtype's), and the model is never cast afterwards:
    transformers refuses to change a bitsandbytes model's dtype. For an already quantized checkpoint,
    Transformers uses the stored quantization config and resolves the rest's dtype from the checkpoint.
    """
    saved = saved_quantization(config)
    stored = stored_precision(saved)
    conflict = stored_precision_conflict(precision, stored, named_dtype)
    if conflict:
        raise RuntimeError(conflict)
    dtype = "auto" if stored is not None else unquantized_dtype(device, named_dtype)
    options = {"dtype": dtype, "device_map": device, "trust_remote_code": trust_remote_code}
    stored_bnb_8bit = stored == "8bit" and (
        saved.get("quant_method") == "bitsandbytes" or saved.get("load_in_8bit", saved.get("_load_in_8bit")) is True)
    if (stored is None and precision == "8bit") or stored_bnb_8bit:
        log_8bit_cast_once()
    if stored is None and precision not in (None, "16bit"):
        options["quantization_config"] = quantization_config(precision)
    # AutoModelForCausalLM takes the full model's path even when chosen for an adapter's base: pick_base_class
    # returns the first candidate untested when the adapter's header cannot be read, and that is
    # AutoModelForCausalLM whenever transformers lacks the declared class.
    if base_class not in (None, AutoModelForCausalLM):
        return base_class.from_pretrained(repo, **options)
    try:
        return AutoModelForCausalLM.from_pretrained(repo, **options)
    except ValueError as causal_error:
        try:
            return AutoModelForImageTextToText.from_pretrained(repo, **options)
        except ValueError:
            if needs_repo_code(causal_error):
                raise NeedsRepoCode(repo) from None
            raise causal_error from None  # neither class fits: report the first, clearer error


def check_adapter_applied(model):
    """Refuse to serve a LoRA adapter whose weights matched none of the base model's layers.

    LoRA starts every B matrix at zero, and PEFT only prints a warning when an adapter's weight
    names do not fit the model. All-zero B matrices therefore mean the replies would really come
    from the bare base model. Other adapter types have no B matrices and are not checked.
    """
    b_matrices = [p for name, p in model.named_parameters() if "lora_B" in name]
    if b_matrices and not any(bool(p.detach().abs().sum()) for p in b_matrices):
        raise RuntimeError("the adapter's weights matched none of the base model's layers")


def describe_precision(model):
    """How the loaded model really holds its weights, read from its layers, for the ready line and /health:
    (precision, the formats of every weight left unquantized, the same in words). For example
    ("4bit", "bfloat16, float32", "4-bit NF4 (double quantization, bfloat16 compute), the rest bfloat16, float32"),
    where float32 is the adapter's own weights, which PEFT keeps in float32 over a bfloat16 base; or on the CPU
    ("16bit", "float32", "float32, not quantized"). The precision is "mixed" when 4-bit and 8-bit layers are both
    present, and the stored one (stored_precision) for a checkpoint quantized by a backend other than
    bitsandbytes, whose packed integer tensors are not counted as formats. The packed bitsandbytes weights are
    left out of the formats too. bitsandbytes is recognized by its layers' module, so a 16-bit server never
    imports it."""
    layers = [m for m in model.modules() if type(m).__module__.startswith("bitsandbytes.")
              and type(m).__name__ in ("Linear4bit", "Linear8bitLt")]
    packed = {id(m.weight) for m in layers}
    quantizer = getattr(model, "hf_quantizer", None)
    saved = saved_quantization(model.config) if quantizer is not None else None
    formats = {dtype_name(str(p.dtype)) for p in model.parameters()
               if id(p) not in packed and (saved is None or layers or p.is_floating_point() or p.is_complex())}
    rest = ", ".join(sorted(formats))
    rest_words = f", the rest {rest}" if rest else ", no unquantized weights"
    four = [m for m in layers if type(m).__name__ == "Linear4bit"]
    if four:
        descriptions = set()
        for layer in four:
            weight = layer.weight
            details = ["double quantization"] if weight.quant_state.nested else []
            if layer.compute_dtype is not None:
                details.append(f"{dtype_name(str(layer.compute_dtype))} compute")
            suffix = f" ({', '.join(details)})" if details else ""
            descriptions.add(f"4-bit {weight.quant_type.upper()}{suffix}")
        includes_eight = len(four) != len(layers)
        if includes_eight:
            descriptions.add("8-bit (LLM.int8)")
        return ("mixed" if includes_eight else "4bit"), rest, "; ".join(sorted(descriptions)) + rest_words
    if layers:
        return "8bit", rest, "8-bit (LLM.int8)" + rest_words
    if saved is not None:
        stored = stored_precision(saved)
        method = saved.get("quant_method")
        label = f"{stored} ({method})" if method and method != stored else stored
        return stored, rest, label + rest_words
    return "16bit", rest, f"{rest}, not quantized"


def load_tokenizer(model_id, base_id, template_file=None, trust_remote_code=False):
    """Use the picked repo's tokenizer and chat template when it ships them, else the base's.
    Returns (tokenizer, lent): lent is True when the template came from template_file.

    A model with no chat template at all (a pretrained base) gets the one in template_file
    (--chat-template): the launcher passes the template of a model fine-tuned from it, so the base
    is asked in the format that model was trained in. A model with its own template keeps it.
    When no tokenizer can be used and one was refused only because it needs its repository's own
    code (--trust-remote-code off), that is the error, NeedsRepoCode.
    """
    first = refused = None
    for repo in dict.fromkeys([model_id, base_id]):
        try:
            tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=trust_remote_code)
        except Exception as err:  # this repo ships no usable tokenizer; try the next one
            refused = refused or (repo if needs_repo_code(err) else None)
            continue
        if tokenizer.chat_template:
            if template_file:
                log(f"{repo} has its own chat template; --chat-template {template_file} is not used")
            return tokenizer, False
        first = first or tokenizer
    if first is not None and template_file:
        first.chat_template = Path(template_file).read_text(encoding="utf-8")
        log(f"{model_id} has no chat template of its own; using the one in {template_file}")
        return first, True
    if refused:
        raise NeedsRepoCode(refused)
    raise RuntimeError("no tokenizer with a chat template was found; this server needs a chat model")


def turn_openers(tokenizer):
    """The text with which the tokenizer's chat template starts a turn, one entry per role it can render.

    Used only for a template lent to a model that was not trained on it (--chat-template). Such a model,
    a pretrained base, has no special token for the format's role markers, so nothing ends its reply: it
    writes the next speaker's marker as plain text and goes on with an invented conversation until the
    token limit. Its reply should end where it starts a new turn. The openers come from the template
    itself, so no model's format is written into this code: a single message of each role is rendered
    around TURN_SENTINEL, and what the template puts before the sentinel, without the BOS text and with
    surrounding whitespace stripped, is that role's opener. A role the template cannot render alone is
    skipped, and an empty opener is dropped, since it would end every reply at once.
    """
    openers = []
    for role in ("user", "system", "assistant"):
        try:
            text = tokenizer.apply_chat_template([{"role": role, "content": TURN_SENTINEL}], tokenize=False)
        except Exception:  # the template refuses a lone message of this role
            continue
        if TURN_SENTINEL not in text:
            continue
        before = text.split(TURN_SENTINEL, 1)[0]
        if tokenizer.bos_token and before.startswith(tokenizer.bos_token):
            before = before[len(tokenizer.bos_token):]
        before = before.strip()
        if before and before not in openers:
            openers.append(before)
    return tuple(openers)


class Reasoning(NamedTuple):
    """How a model that reasons before it answers marks its reasoning (reasoning_markers)."""
    opener: str      # the token its template ends every prompt with, e.g. <ifm|think>
    closer: str      # the token that ends the reasoning, </name>; the answer follows it
    closer_id: int   # its token id, counted by ReasoningLimits


def reasoning_markers(tokenizer, prompt=None):
    """The Reasoning markers of a model whose chat template opens its reasoning itself, else None.

    `prompt` is the prompt looked at: by default the one render_text writes for REASONING_PROBE, exactly
    as it renders a request (enable_thinking=False, so a template that can switch its reasoning off,
    such as Qwen's, has done so and ends its prompt with a closed, empty block). The rule names no
    model's markers: the prompt ends, after any tokens that decode to whitespace only, with one token
    whose text is <name>, the name holding one of REASONING_WORDS in any case; and the tokenizer writes
    </name> as exactly one token that decode(skip_special_tokens=True) keeps, so the closer can be found
    in the reply's text and counted by its id. An opener whose closer fails that test is logged in one
    line, and the model is served as any other (None): its reasoning cannot be told from its answer.
    """
    if prompt is None:
        try:
            prompt = render_text(tokenizer, "", REASONING_PROBE)
        except BadRequest:   # a template that cannot render a lone user turn opens nothing we can see
            return None
    for token in reversed(tokenizer(prompt, add_special_tokens=False)["input_ids"]):
        last = tokenizer.decode([token])
        if last.strip():
            break
    else:
        return None
    tag = MARKER_TAG.fullmatch(last)
    if not tag or not any(word in tag.group(1).lower() for word in REASONING_WORDS):
        return None
    opener, closer = tag.group(0), f"</{tag.group(1)}>"
    closer_ids = tokenizer(closer, add_special_tokens=False)["input_ids"]
    if len(closer_ids) != 1 or tokenizer.decode(closer_ids, skip_special_tokens=True) != closer:
        log(f"the chat template opens the model's reasoning with {opener}, but {closer} is not one token that "
            "decoding keeps, so its reasoning cannot be separated from its answer; it is served as other models are")
        return None
    return Reasoning(opener, closer, closer_ids[0])


def context_window(config, tokenizer):
    """The number of tokens the model can attend to: from the config, else the tokenizer, capped."""
    for section in (config, getattr(config, "text_config", None)):
        value = getattr(section, "max_position_embeddings", None)
        if isinstance(value, int) and value > 0:
            return min(value, MAX_CONTEXT_WINDOW)
    value = getattr(tokenizer, "model_max_length", None)
    if isinstance(value, int) and 0 < value <= SANE_TOKENIZER_LIMIT:
        return min(value, MAX_CONTEXT_WINDOW)
    return FALLBACK_CONTEXT_WINDOW


def load_config(repo, trust_remote_code=False):
    """The model's config, read without running any of the repository's own code unless trust_remote_code.

    A model whose architecture exists only as the repository's own Python then cannot be served:
    NeedsRepoCode, which says so in one sentence (transformers' own message advises
    trust_remote_code=True, which this server passes only with --trust-remote-code).
    """
    try:
        return AutoConfig.from_pretrained(repo, trust_remote_code=trust_remote_code)
    except ValueError as err:
        if needs_repo_code(err):
            raise NeedsRepoCode(repo) from None
        raise


def model_source(model_id, trust_remote_code):
    """Find the checkpoint and config, reading metadata only so startup can check the stored precision."""
    adapter = read_adapter_config(model_id)
    base_id = canonical_reference(adapter["base_model_name_or_path"]) if adapter else model_id
    return adapter, base_id, load_config(base_id, trust_remote_code)


def adapter_key_examples(keys):
    """Show the first few keys, keeping both ends of a long name to show its layer and tensor."""
    examples = []
    for key in keys[:PEFT_KEY_EXAMPLES]:
        name = repr(key)
        if len(name) > PEFT_KEY_EXAMPLE_WIDTH:
            front = (PEFT_KEY_EXAMPLE_WIDTH - 3) // 2
            name = name[:front] + "..." + name[-(PEFT_KEY_EXAMPLE_WIDTH - 3 - front):]
        examples.append(name)
    return f" (first {', '.join(examples)})" if examples else ""


def strict_adapter_refusal(error):
    """Count the misplaced and missing tensors only when the error is PEFT's strict-key diagnostic."""
    matched = PEFT_STRICT_ERROR.fullmatch(str(error))
    if matched is None or not any(matched.groups()):
        return None
    try:
        missing, unplaced = (ast.literal_eval(keys) if keys else [] for keys in matched.groups())
    except (SyntaxError, ValueError):
        return None
    unplaced_noun = "tensor" if len(unplaced) == 1 else "tensors"
    missing_noun = "tensor" if len(missing) == 1 else "tensors"
    return (f"The base could not place {len(unplaced)} adapter {unplaced_noun}{adapter_key_examples(unplaced)} "
            f"and was missing {len(missing)} expected {missing_noun}{adapter_key_examples(missing)}.")


def load_model(model_id, device, template_file=None, trust_remote_code=False, precision=None, named_dtype=None,
               *, source=None):
    """Load everything needed to chat with `model_id`, its weights at `precision` (load_weights, with `named_dtype`
    for what stays unquantized); return (model, tokenizer, window, description, openers, lent), where openers are
    the turn openers of a lent template (turn_openers) and empty otherwise, and lent is True when the chat template
    came from template_file (load_tokenizer). trust_remote_code is passed to the config, weights and tokenizer loads
    alike (--trust-remote-code); off, a model that needs its repository's own code raises NeedsRepoCode naming that
    repository. `source` is model_source's answer when startup has already read it to check the stored precision."""
    adapter, base_id, config = source if source is not None else model_source(model_id, trust_remote_code)
    base_class = pick_base_class(model_id, adapter, config, trust_remote_code) if adapter else None
    model = load_weights(base_id, config, device, base_class, trust_remote_code, precision, named_dtype)
    loaded_class = type(model).__name__
    if adapter:
        # PEFT checks the actual translated keys, including full modules and legacy binary adapters.
        try:
            model = PeftModel.from_pretrained(model, model_id, strict_adapter_check="error")
        except RuntimeError as err:
            refusal = strict_adapter_refusal(err)
            if refusal is None:
                raise
            raise RuntimeError(refusal) from None
        check_adapter_applied(model)
    model.eval()
    tokenizer, lent = load_tokenizer(model_id, base_id, template_file, trust_remote_code)
    openers = turn_openers(tokenizer) if lent else ()
    if openers:
        log(f"a reply also ends where the model starts a turn of the lent format: {', '.join(openers)}")
    kind = f"adapter on base {base_id}" if adapter else "full model"
    return model, tokenizer, context_window(config, tokenizer), f"{kind}, loaded as {loaded_class}", openers, lent


# ---------------------------------------------------------------- turning a request into a prompt

def content_text(content):
    """Flatten OpenAI message content (a string, a list of parts, or null) into plain text."""
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, list):  # parts: keep the text ones, skip images and anything else
        texts = [p if isinstance(p, str) else p.get("text") for p in content if isinstance(p, (str, dict))]
        return "\n".join(t for t in texts if isinstance(t, str))
    raise BadRequest("message content must be a string, a list of parts, or null")


def template_call(call):
    """One tool call of an assistant message in the history, in the shape chat templates read.

    OpenAI carries a call's arguments as JSON text; templates walk them as an object (Qwen's writes
    each one as a <parameter> block), so the text is read back into one. Arguments that are not a
    JSON object are refused rather than guessed at: this server only ever sends objects.
    """
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
        raise BadRequest("every tool call in the messages needs a function with a name")
    arguments = function.get("arguments")
    if arguments is None or arguments == "":
        arguments = {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            raise BadRequest(f"the arguments of the tool call to {function['name']} are not valid JSON") from None
    if not isinstance(arguments, dict):
        raise BadRequest(f"the arguments of the tool call to {function['name']} must be a JSON object")
    shaped = {"type": "function", "function": {"name": function["name"], "arguments": arguments}}
    return {"id": call["id"], **shaped} if isinstance(call.get("id"), str) else shaped


def earlier_reasoning(message):
    """The reasoning a client sent back with an earlier assistant turn, as text: its reasoning_content, else
    its reasoning, else "" when it sent neither. Only a model that reasons gets it (normalize_messages):
    IFM/K2-Horizon-3.7B's template refuses an assistant turn that carries no reasoning field, and an empty
    one renders as an empty reasoning block. OpenClaw, as the launcher configures it, sends none back."""
    for key in ("reasoning_content", "reasoning"):
        if isinstance(message.get(key), str):
            return message[key]
    return ""


def tool_turn(message, role, text, reasoning=False):
    """A tool result, or an assistant message that calls tools, as its own turn for the template.

    Used only for a request with tools, whose template renders such turns itself (Qwen's wraps a
    result in <tool_response> and a call in <tool_call>). They are never merged with a neighbour.
    With `reasoning` (a model that reasons), an assistant turn carries its reasoning_content too.
    """
    if role in ("tool", "function"):
        turn = {"role": "tool", "content": text}
        turn.update({key: message[key] for key in ("tool_call_id", "name") if isinstance(message.get(key), str)})
        return turn
    calls = message["tool_calls"]
    if not isinstance(calls, list):
        raise BadRequest("tool_calls must be a list")
    turn = {"role": "assistant", "content": text, "tool_calls": [template_call(call) for call in calls]}
    return {**turn, "reasoning_content": earlier_reasoning(message)} if reasoning else turn


def normalize_messages(raw, keep_tools=False, reasoning=False):
    """Map OpenAI messages onto what every chat template accepts: one system text plus turns.

    system and developer messages merge into one system text; tool results become user turns;
    an assistant message with no text (for example a bare tool call) and a user message that is
    exactly OpenClaw's runtime-context block are dropped; consecutive turns from the same role
    merge into one. With keep_tools (a request with tools), tool results and assistant messages
    that call tools stay turns of their own in the shape the template expects (tool_turn). With
    `reasoning` (a model that reasons before it answers), every assistant turn also carries a
    reasoning_content field (earlier_reasoning); merged turns join their reasoning as their text.
    Without it, the turns are exactly those of a server that knows nothing of reasoning.
    """
    if not isinstance(raw, list) or not raw:
        raise BadRequest("messages must be a non-empty list")
    system_parts, turns = [], []
    for message in raw:
        if not isinstance(message, dict):
            raise BadRequest("every message must be an object")
        role, text = message.get("role"), content_text(message.get("content"))
        if role in ("system", "developer"):
            system_parts += [text] if text.strip() else []
            continue
        stripped = text.strip()  # whole-message match only; text that merely quotes the phrase stays
        if role == "user" and stripped.startswith(OPENCLAW_CONTEXT_START) and stripped.endswith(OPENCLAW_CONTEXT_END):
            continue
        if keep_tools and (role in ("tool", "function") or (role == "assistant" and message.get("tool_calls"))):
            turns.append(tool_turn(message, role, text, reasoning))
            continue
        if role in ("tool", "function"):
            role, text = "user", TOOL_RESULT_PREFIX + text
        elif role not in ("user", "assistant"):
            raise BadRequest(f"unsupported message role: {role!r}")
        if role == "assistant" and not text.strip():
            continue
        thought = earlier_reasoning(message) if reasoning and role == "assistant" else None
        if turns and turns[-1]["role"] == role and "tool_calls" not in turns[-1]:
            turns[-1]["content"] += "\n\n" + text
            if thought is not None:
                joined = (turns[-1]["reasoning_content"], thought)
                turns[-1]["reasoning_content"] = "\n\n".join(part for part in joined if part)
        else:
            turns.append({"role": role, "content": text} if thought is None else
                         {"role": role, "content": text, "reasoning_content": thought})
    if not turns:
        raise BadRequest("messages must include at least one user message")
    return "\n\n".join(system_parts), turns


def render_text(tokenizer, system, turns, tools=None):
    """Apply the model's chat template (with `tools`, when given) and return the prompt's text. The template
    arguments (enable_thinking False among them) are callform.TEMPLATE_ARGUMENTS, the ones the menu's tool
    verdict renders its probe with (tooluse.py)."""
    messages = ([{"role": "system", "content": system}] if system else []) + turns
    try:
        return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, **TEMPLATE_ARGUMENTS)
    except Exception as err:
        raise BadRequest(f"the model's chat template rejected these messages: {err}") from err


def render(tokenizer, system, turns):
    """Apply the model's chat template and return the prompt's token ids."""
    return tokenizer(render_text(tokenizer, system, turns), add_special_tokens=False)["input_ids"]


def cut_tokens(tokenizer, text, count, from_end):
    """Remove `count` tokens from the end (or the start) of `text`."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    shorter = tokenizer.decode(ids[:max(len(ids) - count, 0)] if from_end else ids[count:])
    return shorter if shorter != text else ""  # guarantees progress on odd tokenizations


def fit_prompt(tokenizer, system, turns, budget):
    """Fit the conversation into `budget` tokens; return (prompt ids, notes on what was removed).

    What gives way, in order: the oldest turns (the remaining conversation still starts with a
    user turn), then the end of the system message, then the start of the final message.
    """
    turns, notes = list(turns), []
    ids, dropped = render(tokenizer, system, turns), 0
    while len(ids) > budget and len(turns) > 1:
        turns.pop(0)
        dropped += 1
        while len(turns) > 1 and turns[0]["role"] != "user":
            turns.pop(0)
            dropped += 1
        ids = render(tokenizer, system, turns)
    if dropped:
        notes.append(f"dropped the {dropped} oldest messages")
    cut = 0
    while len(ids) > budget and system:
        cut += len(ids) - budget
        system = cut_tokens(tokenizer, system, len(ids) - budget, from_end=True)
        ids = render(tokenizer, system, turns)
    if cut:
        notes.append(f"cut about {cut} tokens from the end of the system message")
    cut = 0
    while len(ids) > budget:
        if not turns[-1]["content"]:
            raise BadRequest("the context window is too small for this model's chat template")
        cut += len(ids) - budget
        shorter = cut_tokens(tokenizer, turns[-1]["content"], len(ids) - budget, from_end=False)
        turns[-1] = {**turns[-1], "content": shorter}
        ids = render(tokenizer, system, turns)
    if cut:
        notes.append(f"kept only the end of the final message (about {cut} tokens cut)")
    return ids, notes


class WindowFull(BadRequest):
    """A conversation with tools that does not fit the model's window (see whole_prompt)."""


def tools_prompt(tokenizer, system, turns, tools):
    """The prompt's text for a request with tools, or a clear error when the model cannot use them.

    A model can use tools when its chat template renders a tools list: the prompt written with the
    request's tools differs from the one written without. A template that ignores the list (OLMo's)
    would show the model none of the tools it is asked to use, and the request would be answered
    as if it had none; that is refused with a line saying why, never answered in silence. So is a
    prompt that does not teach the call form this server reads (callform's rule, applied to the prompt
    just written with this request's own tools, as the menu applies it to its probe's): the model's
    calls would come back as plain text, and the errand would run to its end with nothing done.
    """
    text, plain = render_text(tokenizer, system, turns, tools), render_text(tokenizer, system, turns)
    if text == plain:
        raise BadRequest("this model cannot use tools: its chat template ignores the tools list, so the model "
                         "would never see the tools. Run it on questions only (Class I).")
    if not teaches_call_form(text, plain):
        raise BadRequest(f"this model cannot use tools: its chat template {OTHER_FORM}, so none of its calls "
                         "could be read. Run it on questions only (Class I).")
    return text


def whole_prompt(tokenizer, text, budget):
    """The token ids of a prompt with tools when they fit within `budget`, else WindowFull.

    fit_prompt makes a chat fit by dropping its oldest turns, which in an errand would drop the
    errand itself or a tool result the model is working from, in silence. A conversation with
    tools is therefore never cut: when it no longer fits, the client is told so.
    """
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) > budget:
        raise WindowFull(f"{WINDOW_FULL}: the prompt is {len(ids)} tokens with the tools, and at most {budget} "
                         f"fit while keeping room for the reply")
    return ids


def number_field(request, name, low, high):
    """Read an optional numeric field and check its range; None when absent."""
    value = request.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise BadRequest(f"{name} must be a number from {low} to {high}")
    return float(value)


def request_tools(request):
    """The request's tools list for the chat template, or None when the request offers no tools.

    No tools key, an empty list, or tool_choice "none" mean no tools, and the request is answered
    exactly as before tools were supported. The model always chooses whether to call ("auto"): a
    tool_choice this server cannot honour (forcing a call) is refused rather than ignored. A tools
    field of the wrong shape is a 400 too, even with tool_choice "none", where main ignored it.
    """
    tools = request.get("tools")
    if tools is None or tools == []:
        return None
    if not isinstance(tools, list) or not all(
            isinstance(tool, dict) and tool.get("type") == "function" and isinstance(tool.get("function"), dict)
            and isinstance(tool["function"].get("name"), str) for tool in tools):
        raise BadRequest("tools must be a list of function tools, each with a name")
    choice = request.get("tool_choice")
    if choice == "none":
        return None
    if choice not in (None, "auto"):
        raise BadRequest('tool_choice must be "auto" or "none": this server lets the model choose whether to call a tool')
    return tools


def json_object(body):
    """A request body read as a JSON object, or BadRequest saying why it is not one."""
    try:
        request = json.loads(body)
    except ValueError:
        raise BadRequest("the request body is not valid JSON") from None
    except RecursionError:   # nested deeper than the parser can follow: a bad request, as in a call's arguments
        raise BadRequest("the request body is nested too deeply to read") from None
    if not isinstance(request, dict):
        raise BadRequest("the request body must be a JSON object")
    return request


def parse_request(body, default_max_new, reasoning=False, default_temperature=None):
    """Validate a chat-completions body and keep only the fields this server uses. `reasoning` is True
    for a model that reasons before it answers: its earlier assistant turns carry their reasoning
    (normalize_messages). `default_temperature` (--temperature, or None) is the temperature of a request
    that names none; None leaves such a request to the model's own generation settings."""
    request = json_object(body)
    tools = request_tools(request)
    system, turns = normalize_messages(request.get("messages"), keep_tools=tools is not None, reasoning=reasoning)
    wanted = request.get("max_completion_tokens") or request.get("max_tokens") or default_max_new
    if isinstance(wanted, bool) or not isinstance(wanted, int) or wanted < 1:
        raise BadRequest("max_tokens must be a positive integer")
    options = request.get("stream_options") if isinstance(request.get("stream_options"), dict) else {}
    temperature = number_field(request, "temperature", *TEMPERATURE_RANGE)
    return {"system": system, "turns": turns, "wanted": wanted, "tools": tools,
            "temperature": default_temperature if temperature is None else temperature,
            "top_p": number_field(request, "top_p", 0, 1),
            "stream": request.get("stream") is True, "include_usage": options.get("include_usage") is True}


# ---------------------------------------------------------------- generating a reply

class StopOnEvent(StoppingCriteria):
    """Ends generation at the next token once `event` is set (the client has gone)."""

    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device)


class StopAtTurnOpener(StoppingCriteria):
    """Ends generation once the reply's text so far contains one of `openers` (see turn_openers). With
    `closer` (a model that reasons first), only the answer after the first closer is looked at."""

    def __init__(self, tokenizer, prompt_length, openers, closer=None):
        self.tokenizer, self.prompt_length, self.openers, self.closer = tokenizer, prompt_length, openers, closer

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.prompt_length:], skip_special_tokens=True)
        if self.closer:
            text = text.split(self.closer, 1)[1] if self.closer in text else ""
        found = any(opener in text for opener in self.openers)
        return torch.full((input_ids.shape[0],), found, dtype=torch.bool, device=input_ids.device)


class ReasoningLimits(StoppingCriteria):
    """Ends a reasoning model's reply at whichever of its two limits it reaches first: the reasoning's
    allowance, counted in tokens before the closer's id, with no closer written yet; or the answer's
    limit (the client's), counted in tokens after it. The closer counts toward neither. `ended` records
    which limit ended the reply, "reasoning" or "answer", and stays None when the model ended it.

    Called once for each generated token, so only the newest token is looked at for the closer."""

    def __init__(self, prompt_length, closer_id, reasoning_limit, answer_limit):
        self.prompt_length, self.closer_id = prompt_length, closer_id
        self.reasoning_limit, self.answer_limit = reasoning_limit, answer_limit
        self.closer_at, self.ended = None, None    # where the first closer is among the generated tokens

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids.shape[1] - self.prompt_length
        if self.closer_at is None and generated > 0 and int(input_ids[0, -1]) == self.closer_id:
            self.closer_at = generated - 1
        if self.closer_at is None:
            side, done = "reasoning", generated >= self.reasoning_limit
        else:
            side, done = "answer", generated - self.closer_at - 1 >= self.answer_limit
        if done and self.ended is None:
            self.ended = side
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)


def reply_limits(wanted, allowance, room):
    """(reasoning allowance, answer limit) for a reasoning model's reply, with `room` tokens of the window
    left after the prompt. The client's limit (`wanted`) is the answer's alone and `allowance` is the
    reasoning's own, on top, with one token more for the closer. When the room holds less than all of
    that, the answer's limit is kept whole and the reasoning gets what is left, at least one token; the
    answer itself is cut only when even it does not fit beside a closer and one reasoning token. It never
    hands out more than the room: a room smaller than SMALLEST_REASONING_REPLY (only a window of a few
    tokens leaves so little) is refused with a BadRequest (NO_ROOM), not given a reply that would run past
    the window."""
    if room < SMALLEST_REASONING_REPLY:
        raise BadRequest(NO_ROOM)
    answer = min(wanted, max(room - 2, 1))
    return max(1, min(allowance, room - answer - 1)), answer


def closer_tail(text, closer):
    """How many characters at the end of `text` must wait before they are sent as reasoning: the longest
    ending that is the start of `closer`, but not all of it, since the next piece may complete it. The
    work is bounded by the closer's length, however long the reasoning grows."""
    for size in range(min(len(text), len(closer) - 1), 0, -1):
        if closer.startswith(text[-size:]):
            return size
    return 0


class ReasoningSplit:
    """Splits a reasoning model's reply into its reasoning and its answer, as its pieces arrive.

    Everything before the first closer is reasoning; everything after it is the answer. The closer and
    the whitespace right after it go nowhere, and a closer that comes again inside the answer is plain
    text. The closer may arrive split across pieces or in the middle of one, so a tail of reasoning that
    could still grow into it waits (closer_tail) until it cannot. `reasoning` keeps all the reasoning
    sent, for a reply that never closes it (Reply._no_answer); `answering` turns True at the closer, and
    `leading` stays True after it until the answer's first visible text, which is where the whitespace
    after the closer stops being dropped.

    The split goes by the closer's text, while ReasoningLimits counts tokens by the closer's id. The two
    agree because reasoning_markers accepts only a closer that is one token which decoding keeps, so its
    text appears exactly when its id is generated. A model that spelled the closer out with other tokens
    would still be split here at the text, but its answer would count against the reasoning allowance.
    """

    def __init__(self, closer):
        self.closer, self.held, self.reasoning = closer, "", ""
        self.answering, self.leading = False, True   # leading: the answer's first visible text is still to come

    def feed(self, piece):
        """Take the next piece of the reply; return [(kind, text)] that may be sent now, kind "reasoning"
        or "content", in the order written (maybe none)."""
        if self.answering:
            if self.leading:
                piece = piece.lstrip()
                self.leading = not piece
            return [("content", piece)] if piece else []
        text, self.held = self.held + piece, ""
        at = text.find(self.closer)
        if at < 0:
            keep = closer_tail(text, self.closer)
            text, self.held = text[:len(text) - keep], text[len(text) - keep:]
            self.reasoning += text
            return [("reasoning", text)] if text else []
        before, self.answering = text[:at], True
        self.reasoning += before
        return ([("reasoning", before)] if before else []) + self.feed(text[at + len(self.closer):])

    def finish(self):
        """The reasoning still held when the reply ended without a closer (sent as reasoning, then kept)."""
        rest, self.held = self.held, ""
        self.reasoning += rest
        return rest


def held_tail(text, openers):
    """How many characters at the end of `text` must wait before they are sent: the longest ending that,
    after its leading whitespace, could still grow into a turn opener. Whitespace alone counts too, since
    it is trimmed if an opener follows it."""
    for start in range(len(text)):
        rest = text[start:].lstrip()
        if not rest or any(opener.startswith(rest) for opener in openers):
            return len(text) - start
    return 0


class OutOfGpuMemory(BadRequest):
    """A reply that ran the GPU out of memory (OUT_OF_GPU_MEMORY): answered with HTTP 400, or inside a stream
    as one error event, never with a traceback."""


def recover_gpu_memory(prompt_tokens):
    """Give a failed reply's memory back to the card and return the refusal for its caller to send: the one
    home of what follows running out of GPU memory, whether the reply's inputs could not be placed on the card
    or generation ran out.

    Call it after leaving the handler of torch's error, whose traceback holds the tensors. Collecting then
    frees them even when their frames sit in a reference cycle, and emptying the cache returns their memory to
    the card. Without this a server that ran out of memory once kept that memory, and later prompts failed at
    once, even ones that had fitted before (measured on IFM/K2-Horizon-3.7B on a 12 GB card). If emptying the
    cache itself fails, one line says so and the refusal stands.
    """
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except BaseException as err:
        detail = " ".join(str(err).split())
        log(f"could not empty the GPU cache after an out-of-memory reply ({type(err).__name__}): {detail}")
    return OutOfGpuMemory(OUT_OF_GPU_MEMORY.format(tokens=prompt_tokens))


class CudaRequestMemory:
    """Measure one CUDA request and return idle allocator memory while the model lock is still held."""

    def __init__(self, device):
        """Record the model's device and whether its request has already run OOM recovery."""
        self.device = device
        self.before = None
        self.recovered = False

    def __enter__(self):
        """Start a new peak interval above the current live model allocations."""
        try:
            before = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self.before = before
        except Exception:
            # A failed diagnostic must not prevent an otherwise usable model from responding.
            pass
        return self

    def __exit__(self, *_exception):
        """Log one peak and clear idle blocks after the reply and its worker have finished."""
        peak = self.peak_line()
        if not self.recovered:
            try:
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as err:
                log(f"could not release idle GPU memory after a request ({type(err).__name__})")
        log(peak)

    def peak_line(self):
        """Describe the allocator's peak including live weights and the increase during this request."""
        if self.before is not None:
            try:
                peak = torch.cuda.max_memory_allocated(self.device)
                mib = 1024 ** 2
                return f"CUDA request peak: {peak / mib:.0f} MiB allocated (+{max(0, peak - self.before) / mib:.0f} MiB)"
            except Exception:
                pass
        return "CUDA request peak: unavailable"


def request_memory(model):
    """Return the per-request allocator scope only when the model runs on CUDA."""
    device = getattr(model, "device", None)
    kind = device.split(":", 1)[0] if isinstance(device, str) else getattr(device, "type", None)
    return CudaRequestMemory(device) if kind == "cuda" else None


def stop_token_ids(model, tokenizer):
    """The token ids that end a reply: the tokenizer's end-of-sequence token together with every id the
    model's generation config lists, without repeats; None when neither names one.

    generate() stops only at the generation config's ids, which come from generation_config.json or, in a
    repo that ships none, from config.json. The chat template ends each turn with the tokenizer's eos, and
    the two can differ: Qwen/Qwen3.5-4B ships no generation_config.json, so its config names <|endoftext|>
    while its turns end with <|im_end|>. Stopping only at the first, such a model writes past the end of its
    turn and invents the next speaker's message. The union only adds stops, so a model whose ids already
    agree (OLMo 2) generates exactly as before.
    """
    listed = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    listed = list(listed) if isinstance(listed, (list, tuple)) else [listed]
    ids = [token for token in (tokenizer.eos_token_id, *listed) if token is not None]
    return list(dict.fromkeys(ids)) or None


class Reply:
    """One generation running on a worker thread. Iterate it for (kind, text) pieces, then read the counts.

    kind is "content" for the answer, and "reasoning" for the reasoning of a model that reasons before
    it answers (`reasoning`, its markers; `limits`, its (reasoning allowance, answer limit) from
    reply_limits). Every piece of any other model's reply is content, exactly as it was generated.
    """

    def __init__(self, model, tokenizer, prompt_ids, max_new, settings, openers=(), reasoning=None, limits=None):
        self.cancel, self.error = threading.Event(), None
        self.openers, self.turn_ended = openers, False   # turn openers of a lent template (turn_openers)
        self.held = ""                                   # answer text that could still become a turn opener
        # True once the content is an unclosed reasoning sent as the answer (_no_answer): the model never
        # reached its answer, so answer() never reads tool calls from that text.
        self.unclosed_answer = False
        self.prompt_tokens, self.completion_tokens, self.max_new = len(prompt_ids), 0, max_new
        self.reasoning = reasoning
        self.limits = ReasoningLimits(len(prompt_ids), reasoning.closer_id, *limits) if reasoning else None
        self.streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        inputs = torch.tensor([prompt_ids], device=model.device)
        if settings["temperature"] == 0:  # temperature 0 means greedy decoding
            sampling = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        else:  # fields the request leaves out keep the model's own generation config
            sampling = {"do_sample": True, "temperature": settings["temperature"]} if settings["temperature"] else {}
            sampling.update({"top_p": settings["top_p"]} if settings["top_p"] is not None else {})
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        closer = reasoning.closer if reasoning else None
        criteria = ([StopOnEvent(self.cancel)]
                    + ([StopAtTurnOpener(tokenizer, len(prompt_ids), openers, closer)] if openers else [])
                    + ([self.limits] if self.limits else []))
        arguments = dict(input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=max_new,
                         streamer=self.streamer, pad_token_id=pad, eos_token_id=stop_token_ids(model, tokenizer),
                         **sampling, stopping_criteria=StoppingCriteriaList(criteria))
        del inputs   # the worker owns the input tensors once its arguments are ready
        self.thread = threading.Thread(target=self._generate, args=(model, arguments), daemon=True)
        self.thread.start()

    def _generate(self, model, arguments):
        """Worker thread body: run generate() and record the token count or the error.

        generate() ends the streamer itself when it returns. Every other way out, any exception and not
        only an Exception (a SystemExit raised by a model's own code, say), records the error and ends
        the streamer here, so the reader in __iter__ always wakes, raises it, and answer() releases the
        generation lock. Should ending the streamer fail as well (its last decode raising), its stop
        signal is put on its queue directly. Running the GPU out of memory is recorded as OutOfGpuMemory,
        one line for the client and a refusal, not a server error (__iter__ raises it as itself), and the
        failed reply's memory is reclaimed before the next request can start."""
        out_of_memory = False
        try:
            output = model.generate(**arguments)
            self.completion_tokens = output.shape[1] - self.prompt_tokens
        except BaseException as err:   # every way out: the reader would otherwise wait forever
            # torch's out-of-memory error is not kept: its traceback holds generate()'s tensors
            out_of_memory = isinstance(err, torch.cuda.OutOfMemoryError)
            if not out_of_memory:
                self.error = err
            try:
                self.streamer.end()
            except BaseException:
                self.streamer.text_queue.put(self.streamer.stop_signal)
        if out_of_memory:
            arguments.clear()   # release the input tensors as well as generate()'s own tensors
            self.error = recover_gpu_memory(self.prompt_tokens)

    def __iter__(self):
        """Yield (kind, text) pieces as the reply is generated.

        A reasoning model's pieces go through ReasoningSplit first: reasoning as it comes, then the answer.
        Turn openers apply to the answer only: with them, answer text that could still become one (and
        the whitespace before it) waits until it cannot (held_tail). Once an opener appears, the text
        before it is sent with trailing whitespace trimmed and the rest is dropped, so the opener never
        reaches the client, streamed or not. A reasoning reply that never closed its reasoning ends with
        the answer _no_answer gives it, and one that closed it and then sent no visible answer (none
        written, or none before a turn opener) ends with _missing_answer's, unless it was stopped (its
        client left), which is sent nothing at all.
        """
        split = ReasoningSplit(self.reasoning.closer) if self.reasoning else None
        answered = False   # some visible answer text was sent (read by a reasoning reply only)
        for piece in self.streamer:  # read to the end even after a turn ends, so the thread can finish
            if not piece or self.turn_ended:
                continue
            for kind, text in (split.feed(piece) if split else [("content", piece)]):
                text = self._answer(text) if kind == "content" else text
                if text:
                    answered = answered or (kind == "content" and not text.isspace())
                    yield kind, text
        if split and not split.answering and split.held:
            yield "reasoning", split.finish()
        if self.held:  # the reply ended without an opener: send what was waiting
            answered = answered or not self.held.isspace()
            yield "content", self.held
            self.held = ""
        self.thread.join()
        if self.error is not None:   # whatever it is: an exception object may be falsy
            if isinstance(self.error, OutOfGpuMemory):   # a refusal: a 400, or one error event in a stream
                raise self.error
            raise GenerationError(self.error) from self.error
        if split and not self.cancel.is_set():
            if not split.answering:
                yield from self._no_answer(split.reasoning)
            elif not answered:
                yield from self._missing_answer()

    def _answer(self, piece):
        """The answer text that may be sent now, given its next piece: all of it, or, with turn openers,
        what can no longer become one (held_tail), up to the opener that ends the turn."""
        if not self.openers:
            return piece
        self.held += piece
        found = [self.held.find(opener) for opener in self.openers if opener in self.held]
        if found:
            self.turn_ended, text, self.held = True, self.held[:min(found)].rstrip(), ""
        else:
            keep = held_tail(self.held, self.openers)
            text, self.held = self.held[:len(self.held) - keep], self.held[len(self.held) - keep:]
        return text

    def _no_answer(self, reasoning):
        """The answer of a reasoning reply that ended before any closer, so that no reply is reasoning
        alone (OpenClaw, as the launcher configures it, turns such a reply into a failed call). When the
        reasoning used its whole allowance, the answer is REASONING_CUT and the reply ends "length".
        When the model ended its turn first, nothing is hidden: the whole text is the answer after all
        (it was already sent as reasoning), trimmed at a turn opener as any answer is, and the reply ends
        "stop". When that leaves nothing visible (no text, whitespace only, or a turn opener with nothing
        before it), the answer is _missing_answer's, as for a reply that closed its reasoning and wrote
        nothing after it. Otherwise the text is plain content: answer() never reads tool calls from it
        (unclosed_answer), so a call written inside a reasoning that was never closed goes out as text, not
        as a call. Each case logs one line."""
        if self.limits.ended == "reasoning":
            allowed = self.limits.reasoning_limit
            log(f"the reasoning used {'the' if allowed == 1 else 'all'} {tokens(allowed)} allowed for it and "
                "never reached an answer; the reply says so instead of answering")
            yield "content", REASONING_CUT
            return
        text, self.held = self._answer(reasoning) + self.held, ""   # held: what waited for a turn opener
        if not text.strip():
            yield from self._missing_answer(closed=False)
            return
        log("the model ended its turn before it closed its reasoning; the whole text was sent as its answer")
        self.unclosed_answer = True   # set before the yield, so the reader sees it with this piece
        yield "content", text

    def _missing_answer(self, closed=True):
        """The answer of a reasoning reply with no visible answer, the one rule for every such reply:
        ANSWER_MISSING, since OpenClaw turns an empty answer into a failed call just as it does a reply
        that is reasoning only. The model either closed its reasoning (`closed`) and then wrote nothing,
        or whitespace only, after the closer, up to the end of its turn or a turn opener; or it ended its
        turn without a closer and no visible text was left to send as its answer (_no_answer). Emptiness
        is judged on the answer text the model wrote (what __iter__ sends as content), before any tool
        call is read, so an answer that is a call is not empty. Not used when the reply was stopped
        because its client left: nothing is sent to it. The finish reason is unchanged: "stop" when the
        model ended its turn or a turn opener did, "length" in the rare reply whose answer's limit ran out
        on whitespace. Logs one line."""
        if closed:
            log("the model closed its reasoning and wrote no answer after it; the reply says so instead")
        else:
            log("the model ended its turn before it closed its reasoning, with no visible text to send as its "
                "answer; the reply says so instead")
        yield "content", ANSWER_MISSING

    def stop(self):
        """Stop generating and wait for the thread to end.

        Safe to call at any time and any number of times: after a reply that finished or whose thread
        raised, the thread has already ended, so setting the event and joining return at once.
        """
        self.cancel.set()
        self.thread.join()

    def finish_reason(self):
        """'stop' when the model ended its turn or started a new one, 'length' when a token limit ended it: the
        request's, or for a reasoning model either of its two limits (ReasoningLimits)."""
        if self.limits:
            return "length" if self.limits.ended and not self.turn_ended else "stop"
        return "length" if self.completion_tokens >= self.max_new and not self.turn_ended else "stop"

    def usage(self):
        """Token counts in the OpenAI usage shape."""
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens}


class StopWhenClientLeaves:
    """What clientwatch.watch_client cancels when the client's socket closes: the generation of one reply.

    A reply to a request with tools can write nothing for a long time (a tool call is held back
    until the reply ends, and a reply sent whole is written only at its end), so a failed write
    cannot be counted on to notice a client that left, as it is in a stream without tools. The same
    holds for a reply of a model that reasons before it answers sent whole: it is written only after a
    reasoning of up to its allowance (REASONING_TOKENS), all the while holding the one generation lock.
    The watcher sees the socket close at once, and the reply stops at its next generated token: a
    prompt still being read is read to its end first. `reason` is set once it has fired; `finished`
    ends the watch when answer() is done with the request.

    A streamed reply of a reasoning model without tools is not watched: it writes each piece of its
    reasoning as it comes, so its first write that fails notices a client that left, as for any other
    model. The watch cannot tell a client that left from one that only shut its sending side and still
    reads (clientwatch.watch_client), so only the requests it watches stop for such a client; a streamed
    reply without tools is sent to it in full.
    """

    def __init__(self, reply):
        self.reply, self.reason, self.finished = reply, None, threading.Event()

    def cancel(self, reason):
        """Called by watch_client from its own thread: record why, and stop the generation."""
        self.reason = reason
        self.reply.cancel.set()


# ---------------------------------------------------------------- tool calls in a reply

class GuessedJSON(ValueError):
    """JSON that Python reads only by guessing what the model meant: a repeated key (the last one would
    win in silence) or a number too large for a float (it would go on to the client as Infinity, which
    is not JSON). A call that holds either cannot be read, in either form."""


def finite_number(text):
    """parse_float for strict_json: the number, unless it is too large for a float."""
    value = float(text)
    if not math.isfinite(value):
        raise GuessedJSON(f"{text} is too large for a number")
    return value


def unique_keys(pairs):
    """object_pairs_hook for strict_json: the object, unless one of its keys repeats."""
    data = dict(pairs)
    if len(data) != len(pairs):
        raise GuessedJSON("a key is repeated")
    return data


def strict_json(text):
    """json.loads for what a model writes in a call, refusing what could not be sent on as written: the
    NaN and Infinity literals (not JSON, a ValueError), and a repeated key or a number too large for a
    float (GuessedJSON)."""
    def refuse(constant):
        raise ValueError(f"{constant} is not JSON")
    return json.loads(text, parse_constant=refuse, parse_float=finite_number, object_pairs_hook=unique_keys)


def next_call(text, begin=0):
    """Where the next tool call in `text` from `begin` starts (the next CALL_OPEN), or None.

    A complete call block is a call wherever it stands in the reply, inside a Markdown code block
    too. Counting fences misread Markdown both ways (it hid calls after a stray ``` and made calls
    shown in a ~~~ or indented block), a Markdown reader has no place in a model server, a small
    model that fences its call usually means it, and tools are only offered in errands. A block
    that cannot be read is still plain text (split_calls)."""
    at = text.find(CALL_OPEN, begin)
    return at if at >= 0 else None


def typed_value(text, schema):
    """One XML parameter's value as the type the tool's schema gives it.

    Qwen's template writes a string as it is and any other value as JSON (a boolean as Python's
    True or False), so a value whose schema type is not a string is read as JSON of that type.
    Text that is not JSON of the declared type stays the text the model wrote, for the agent's own
    argument check to judge; so does every value of a parameter the schema does not describe. JSON
    that could only be read by guessing (GuessedJSON) is raised, and makes the call unreadable.
    """
    kind = schema.get("type") if isinstance(schema, dict) else None
    kinds = [kind] if isinstance(kind, str) else [k for k in kind if isinstance(k, str)] if isinstance(kind, list) else []
    if not kinds or "string" in kinds:
        return text
    candidate = text.strip()
    if "boolean" in kinds and candidate in ("True", "False"):
        candidate = candidate.lower()
    try:
        value = strict_json(candidate)
    except GuessedJSON:
        raise
    except (ValueError, RecursionError):
        return text
    for name in kinds:
        wanted = SCHEMA_TYPES.get(name)
        if wanted and isinstance(value, wanted) and not (isinstance(value, bool) and name in ("integer", "number")):
            return value
    return text


def parse_xml_call(body, schemas):
    """(name, arguments) from Qwen's XML form, <function=NAME><parameter=P>V</parameter>...</function>,
    or None when `body` is anything else: text outside the parameters, a repeated parameter, no name,
    or a typed value that could only be read by guessing (GuessedJSON). A value loses the one newline
    the template writes on each side of it and keeps everything else, '<' and newlines included."""
    function = XML_FUNCTION.fullmatch(body)
    if not function or not function.group(1).strip():
        return None
    name, inner = function.group(1).strip(), function.group(2)
    if XML_PARAMETER.sub("", inner).strip():
        return None
    properties = (schemas.get(name) or {}).get("properties")
    properties = properties if isinstance(properties, dict) else {}
    arguments = {}
    for match in XML_PARAMETER.finditer(inner):
        key = match.group(1).strip()
        if not key or key in arguments:
            return None
        try:
            arguments[key] = typed_value(match.group(2), properties.get(key))
        except GuessedJSON:
            return None
    return name, arguments


def parse_json_call(body):
    """(name, arguments) from the JSON form, {"name": NAME, "arguments": {...}}, or None for anything
    else, a repeated key or a number too large for a float included (strict_json). Arguments given as
    JSON text are read back into an object; a call without arguments may leave them out, but no other
    key is taken in their place."""
    try:
        data = strict_json(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("name"), str) or not data["name"].strip():
        return None
    if set(data) - {"name", "arguments"}:
        return None
    arguments = data.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = strict_json(arguments)
        except (ValueError, RecursionError):
            return None
    return (data["name"].strip(), arguments) if isinstance(arguments, dict) else None


def parse_call(body, schemas):
    """One call's (name, arguments), the format decided from the call itself; None if it cannot be read."""
    start = body.lstrip()
    if start.startswith("<function="):
        return parse_xml_call(body, schemas)
    if start.startswith("{"):
        return parse_json_call(body.strip())
    return None


def split_calls(text, tools):
    """(content, calls) for a whole reply to a request with `tools`.

    With no call in it, the reply is its own content. Otherwise every call must be read: one that
    cannot be (malformed, or cut off by the token limit before CALL_CLOSE) turns the whole reply
    back into plain text, with no calls, since acting on part of what the model meant is a guess.
    A closing tag written inside a value (</tool_call>, or </parameter> in the XML form) ends the
    call there, so such a call cannot be read: the format has no escape that would tell them apart.
    The content is the text before the first call, without the whitespace that led up to it, then
    each piece of text the model wrote between or after its calls, stripped, all set apart by blank
    lines (never glued together).
    """
    first = next_call(text)
    if first is None:
        return text, []
    schemas = {tool["function"]["name"]: tool["function"].get("parameters") for tool in tools}
    schemas = {name: value for name, value in schemas.items() if isinstance(value, dict)}
    calls, outside, start = [], [], first
    while start is not None:
        end = text.find(CALL_CLOSE, start)
        call = parse_call(text[start + len(CALL_OPEN):end], schemas) if end >= 0 else None
        if call is None:
            return text, []
        calls.append(call)
        position = end + len(CALL_CLOSE)
        start = next_call(text, position)
        outside.append(text[position:len(text) if start is None else start])
    before, after = text[:first].rstrip(), "\n\n".join(piece.strip() for piece in outside if piece.strip())
    return before + ("\n\n" if before and after else "") + after, calls


def openai_calls(calls):
    """Parsed (name, arguments) pairs as OpenAI tool calls: an id each and the arguments as JSON text."""
    return [{"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
            for name, arguments in calls]


class CallHoldBack:
    """Decides what of a streamed reply to a request with tools may be sent as it is generated.

    Text that is, or could still become, a tool call is never streamed as content: a tail that
    could grow into CALL_OPEN waits (with the whitespace before it) until it cannot, and once a
    call begins nothing more is sent until the reply ends and split_calls has read it whole. What
    was sent is always the start of the final content, so the streamed reply and the one sent in
    a piece agree.

    Each piece is looked at once: the search for CALL_OPEN starts where the last one ended, and
    the held tail is worked out from its end (hold), so a whole reply costs time in proportion to
    its length. Searching the whole reply again for each piece cost 21 s on a degenerate reply of
    2,048 tokens (whitespace, then a letter).
    """

    def __init__(self):
        self.text, self.sent, self.calling = "", 0, False
        self.spaces = 0   # the held tail text[sent:] is this much whitespace, then the start of CALL_OPEN

    def feed(self, piece):
        """Take the next piece of the reply; return the text that may be sent now (maybe none)."""
        searched = max(0, len(self.text) - len(CALL_OPEN) + 1)   # no call starts before this: looked at already
        self.text += piece
        if self.calling:
            return ""
        first = next_call(self.text, searched)
        if first is not None:
            self.calling, end = True, len(self.text[:first].rstrip())
        else:
            end = len(self.text) - self.hold()
        out, self.sent = self.text[self.sent:end], max(self.sent, end)
        return out

    def hold(self):
        """How many characters at the end must wait, as held_tail(text[sent:], (CALL_OPEN,)) would say:
        whitespace, then the start of CALL_OPEN, either possibly empty. Only what follows the whitespace
        held before this piece is looked at (that whitespace is carried in self.spaces), so the work is
        bounded by the piece."""
        rest = self.text[self.sent + self.spaces:]   # the start of an opener held so far, then the new piece
        cut = next(at for at in range(max(0, len(rest) - len(CALL_OPEN) + 1), len(rest) + 1)
                   if CALL_OPEN.startswith(rest[at:]))   # where a possible opener starts; len(rest) when none
        before = rest[:cut]
        spaces = len(before) - len(before.rstrip())   # the whitespace just before it
        if spaces == len(before):   # nothing but whitespace before it: the held run goes on, all of it waits
            self.spaces += spaces
            return len(self.text) - self.sent
        self.spaces = spaces
        return len(rest) - cut + spaces

    def rest(self, content):
        """What remains to be sent of the reply's final content (from split_calls on self.text)."""
        return content[self.sent:]


def reply_parts(text, tools):
    """(content, calls) of a finished reply: split_calls for a request with tools, else the text as it
    is and no calls. A call that could not be read is logged, since it reaches the client as text."""
    if not tools:
        return text, []
    content, calls = split_calls(text, tools)
    if not calls and next_call(text) is not None:
        log("the reply began a tool call that could not be read (malformed, or cut off by the token limit); "
            "it was sent as plain text")
    return content, calls


# ---------------------------------------------------------------- scoring continuations (POST /v1/score)

class ScoreRefused(BadRequest):
    """A score request that cannot be answered with a score, with the error `code` a client acts on (cardscore's
    codes) and the HTTP status it goes with: 400 for the request or the model's prompt format (opens_reasoning,
    option_tokens, prompt_too_long), 500 for a model result that is not a number (non_finite)."""

    def __init__(self, message, code, status=400):
        super().__init__(message)
        self.code = code
        self.status = status


def text_list(request, name, required):
    """A score request's list of strings (`continuations`, required, each non-empty; `count`, optional), at
    most MAX_SCORE_TEXTS long; [] for an optional field left out."""
    value = request.get(name)
    if value is None and not required:
        return []
    if (not isinstance(value, list) or not all(isinstance(text, str) for text in value)
            or len(value) > MAX_SCORE_TEXTS or (required and (not value or not all(value)))):
        need = "a non-empty list of non-empty strings" if required else "a list of strings"
        raise BadRequest(f"{name} must be {need}, at most {MAX_SCORE_TEXTS} of them")
    return value


def parse_score_request(body, reasoning=False):
    """Validate a score body: messages and tools read by the chat endpoint's own code (normalize_messages,
    request_tools), with the same `reasoning` flag parse_request is given (True for a model that reasons before
    it answers), so the two endpoints accept and refuse the same values and render the same turns; continuations
    to score after the prompt, none repeated (a repeat is ScoreRefused, option_tokens); and texts whose length in
    tokens to count."""
    request = json_object(body)
    tools = request_tools(request)
    system, turns = normalize_messages(request.get("messages"), keep_tools=tools is not None, reasoning=reasoning)
    continuations = text_list(request, "continuations", True)
    seen = set()
    for text in continuations:
        if text in seen:
            raise ScoreRefused(f"option {text!r} is repeated", OPTION_TOKENS)
        seen.add(text)
    return {"system": system, "turns": turns, "tools": tools, "continuations": continuations,
            "count": text_list(request, "count", False)}


def opened_reasoning(tokenizer, reasoning, prompt_ids):
    """The model's reasoning opener when a score prompt leaves its reasoning open, else None. `reasoning` is the
    model's Reasoning markers (reasoning_markers, found at load; None for a model that does not reason first).

    The rule reads token ids, never text: the prompt is open when a token that is the opener stands after the
    last closer (closer_id), or anywhere when there is no closer. So a block the template opens at the end of
    every prompt (K2 Horizon's own template, whatever enable_thinking says) is refused, and so is one opened
    and then seeded with text; a block the template opens and closes again (enable_thinking False in Qwen's)
    is not, nor is a role or word whose name merely holds "think", which is not the opener token. A model
    whose markers the server could not find (reasoning_markers gave None) is never refused here."""
    if reasoning is None:
        return None
    closed = max((k for k, token in enumerate(prompt_ids) if token == reasoning.closer_id), default=-1)
    after = prompt_ids[closed + 1:]
    return reasoning.opener if any(tokenizer.decode([token]) == reasoning.opener for token in after) else None


def score_ids(tokenizer, text):
    """`text`'s token ids without special tokens; BadRequest when it cannot be written as UTF-8 (a lone
    surrogate) or the tokenizer fails on it."""
    try:
        text.encode("utf-8")
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    except Exception:
        raise BadRequest("score text could not be encoded or tokenized") from None


def continuation_ids(tokenizer, prompt_text, prompt_ids, text):
    """The token `text` adds when it follows the prompt, tokenized together with it, so a tokenizer that writes
    a word differently after a newline than alone is read as the model would see it. Unless it adds exactly one
    token and leaves the prompt's own tokens as they were, it is not the prompt's next token: ScoreRefused
    (option_tokens), naming the option and what is wrong."""
    ids = score_ids(tokenizer, prompt_text + text)
    if len(ids) <= len(prompt_ids) or ids[:len(prompt_ids)] != prompt_ids:
        raise ScoreRefused(f"option {text!r} does not start a token of its own after this prompt",
                           OPTION_TOKENS)
    added = ids[len(prompt_ids):]
    if len(added) != 1:
        raise ScoreRefused(f"option {text!r} adds {len(added)} tokens after this prompt, not one",
                           OPTION_TOKENS)
    return added


def last_score_row(tensor, width, tokens):
    """Take the last row of a single prompt or of a head already given only its last position."""
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or tensor.shape[-1:] != (width,):
        return None
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    return tensor[-1] if tensor.ndim == 2 and tensor.shape[0] in (1, tokens) else None


def score_head(model):
    """Find the model's output module, if it exposes one that can be observed."""
    getter = getattr(model, "get_output_embeddings", None)
    try:
        layer = getter() if callable(getter) else None
    except NotImplementedError:
        return None
    return layer if isinstance(layer, torch.nn.Module) else None


def score_forward(model, inputs):
    """Run the usual forward once and observe the output module's input and final row when safe to reuse."""
    layer = score_head(model)
    calls, hidden, projected, version, computed = 0, None, None, None, None
    width = layer.in_features if type(layer) is torch.nn.Linear else None
    usable = width is not None and 0 < width <= SCORE_HEAD_CHUNK_VALUES - 2 and layer.weight.is_floating_point()

    def watch_head(_layer, args, kwargs, output):
        """Keep the last position from one unambiguous call and remember the original output's version."""
        nonlocal calls, hidden, projected, version, computed
        calls += 1
        if calls > 1:
            hidden, projected, computed = None, None, None
            return
        value = args[0] if args else kwargs.get("input")
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            computed = value.dtype
        if usable:
            row = last_score_row(value, width, inputs.shape[1])
            projected = last_score_row(output, layer.out_features, inputs.shape[1])
            if row is not None and projected is not None and not projected.is_inference():
                hidden, version = row.clone(), projected._version

    hook = layer.register_forward_hook(watch_head, with_kwargs=True, prepend=True) if layer is not None else None
    try:
        last = model(input_ids=inputs, attention_mask=torch.ones_like(inputs)).logits[0, -1]
    finally:
        if hook is not None:
            hook.remove()
    declared = getattr(model, "dtype", None)
    if computed == torch.float32 and projected is not None:
        computed = projected.dtype  # autocast can do a lower-precision projection of float32 hidden states
    dtype = dtype_name(str(computed or (declared if isinstance(declared, torch.dtype) else last.dtype)))
    if hidden is None or not is_unchanged_projection(projected, version, last):
        return last, dtype, None
    return last, dtype, (layer, hidden, projected.dtype)


def is_unchanged_projection(projected, version, last):
    """Verify the observed final projection reached the model's logits without an extra transform."""
    if projected._version != version or projected.shape != last.shape or projected.device != last.device:
        return False
    if projected.is_set_to(last) and projected.dtype == last.dtype:
        return True
    return all(torch.equal(projected[start:start + SCORE_HEAD_CHUNK_VALUES],
                           last[start:start + SCORE_HEAD_CHUNK_VALUES])
               for start in range(0, last.numel(), SCORE_HEAD_CHUNK_VALUES))


def score_head_chunks(layer, hidden):
    """Project the last hidden state in FP32, converting only a bounded slice of the vocabulary at a time."""
    # Each row uses its weights, one bias, and one logit. The retained hidden row is bounded separately, and
    # F.linear's transient workspace (32 MiB with torch 2.15 on an RTX 5090, freed after each call) is outside it.
    rows = SCORE_HEAD_CHUNK_VALUES // (layer.in_features + 2)
    vector = hidden.float().unsqueeze(0)
    for start in range(0, layer.out_features, rows):
        stop = start + rows
        weight = layer.weight[start:stop].float()
        bias = layer.bias[start:stop].float() if layer.bias is not None else None
        logits = torch.nn.functional.linear(vector, weight, bias)[0]
        del weight, bias
        yield start, logits


def score_logit_chunks(last):
    """Read bounded FP32 slices of logits the model has already computed."""
    for start in range(0, last.numel(), SCORE_HEAD_CHUNK_VALUES):
        yield start, last[start:start + SCORE_HEAD_CHUNK_VALUES].float()


def score_normalized(chunks, vocabulary, continuations):
    """Read the requested logits and normalize against every vocabulary entry in float32."""
    indices = [range(vocabulary)[token] for (token,) in continuations]
    chosen = [None] * len(indices)
    peak, mass = None, None
    for start, logits in chunks:
        if logits.numel() == vocabulary:
            logprobs = torch.log_softmax(logits, dim=-1)
            return [logprobs[index].item() for index in indices]
        for pos, index in enumerate(indices):
            if start <= index < start + logits.numel():
                chosen[pos] = logits[index - start].clone()
        new_peak = logits.max() if peak is None else torch.maximum(peak, logits.max())
        # An all-masked slice contributes zero mass. An all-masked vocabulary still gives a refusal.
        origin = torch.where(new_peak == -math.inf, 0.0, new_peak)
        added = (logits - origin).exp_().sum()
        mass = added if peak is None else mass * (peak - origin).exp() + added
        peak = new_peak
    return [value.item() for value in (torch.stack(chosen) - peak - mass.log())]


def score_continuations(model, prompt_ids, continuations):
    """Score one forward's last position, with dtype and how the option logits were obtained."""
    inputs = torch.tensor([prompt_ids], device=model.device)
    last, dtype, projection = score_forward(model, inputs)
    vocabulary = last.numel()
    source = MODEL_LOGITS if projection is None else OUTPUT_LAYER
    if projection is None:
        chunks = score_logit_chunks(last)
    else:
        layer, hidden, projected_dtype = projection
        if (projected_dtype == last.dtype == hidden.dtype == layer.weight.dtype == torch.float32
                and (layer.bias is None or layer.bias.dtype == torch.float32)):
            # The observed projection already ran in FP32. Use its exact logits, including its original rounding.
            chunks = score_logit_chunks(last)
        else:
            del last
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                return score_normalized(score_head_chunks(layer, hidden), vocabulary, continuations), dtype, source
    return score_normalized(chunks, vocabulary, continuations), dtype, source


def continuation_logprobs(model, prompt_ids, continuations, *, provenance=False):
    """log P(token | prompt) for each one-token continuation (its id in a one-element list), from one forward
    pass of the prompt: the last position's projection in float32, or the model's own logits upcast to float32,
    with log_softmax over the full vocabulary. A value that is not a finite number is never returned:
    ScoreRefused (non_finite, HTTP 500). A pass that runs the GPU out of memory gets what a reply that does gets
    (recover_gpu_memory: the memory given back to the card, and OutOfGpuMemory with the one line
    OUT_OF_GPU_MEMORY), raised once torch's error and its traceback are left. With provenance, also return
    the dtype entering the output layer when observed, and the source of the logits."""
    result = None
    # Version counters let us detect a model changing the observed head output in place after the hook.
    with torch.inference_mode(False), torch.no_grad():
        try:
            result = score_continuations(model, prompt_ids, continuations)
        except torch.cuda.OutOfMemoryError:
            pass   # discard the traceback before trying to free the failed allocations
    if result is None:
        raise recover_gpu_memory(len(prompt_ids))
    values, _, _ = result
    if not all(math.isfinite(value) for value in values):
        raise ScoreRefused("the model returned a non-finite option log-probability", NON_FINITE, status=500)
    return result if provenance else values


def score_prompt(state, settings):
    """The answer to a score request: render its messages exactly as a chat request's prompt (render_text: the served
    template, own or lent, with callform.TEMPLATE_ARGUMENTS; tools_prompt when it has tools), refuse a prompt
    that leaves the model's reasoning open (opened_reasoning: opens_reasoning), never cut the prompt (it and one
    more token must fit the window: prompt_too_long), take each continuation as one distinct next token
    (continuation_ids; two on one token: option_tokens), and return each continuation's token ids and
    log-probability, the prompt's length and SHA-256, whether the template was lent, and the length in tokens of
    each text in `count`, plus the model compute dtype and source of the scores. Called under the generation lock."""
    tokenizer = state["tokenizer"]
    tools = settings.get("tools")
    text = (tools_prompt(tokenizer, settings["system"], settings["turns"], tools) if tools else
            render_text(tokenizer, settings["system"], settings["turns"]))
    prompt_ids = score_ids(tokenizer, text)
    if not prompt_ids:
        raise BadRequest("the scored prompt contains no tokens")
    opened = opened_reasoning(tokenizer, state.get("reasoning"), prompt_ids)
    if opened:
        raise ScoreRefused(f"this model's prompt leaves its reasoning open ({opened} after the last closer), even "
                           "with thinking switched off, so what follows the prompt is its reasoning and not its "
                           "answer; nothing can be scored there", OPENS_REASONING)
    if len(prompt_ids) + 1 > state["window"]:
        raise ScoreRefused(f"the prompt and one option token need {len(prompt_ids) + 1} tokens and this model's "
                           f"window is {state['window']}. A scored prompt is never cut.", PROMPT_TOO_LONG)
    added, seen = [], {}
    for option in settings["continuations"]:
        ids = continuation_ids(tokenizer, text, prompt_ids, option)
        token, = ids
        if token in seen:
            raise ScoreRefused(f"options {option!r} and {seen[token]!r} resolve to the same token after this prompt",
                               OPTION_TOKENS)
        seen[token] = option
        added.append(ids)
    counts = [len(score_ids(tokenizer, count)) for count in settings["count"]]
    values, dtype, source = continuation_logprobs(state["model"], prompt_ids, added, provenance=True)
    return {"object": "score", "model": state["model_id"], "prompt_tokens": len(prompt_ids),
            "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "template": "lent" if state["lent"] else "own",
            "compute_dtype": dtype, "score_source": source,
            "continuations": [{"text": continuation, "token_ids": ids, "logprob": value}
                              for continuation, ids, value in zip(settings["continuations"], added, values)],
            "counts": counts}


# ---------------------------------------------------------------- HTTP

def error_body(message, kind="invalid_request_error", code=None):
    """An error in the shape OpenAI clients expect; `code` names a refusal a client acts on (OPENS_REASONING)."""
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def body_length(header):
    """The request body's length from its Content-Length header; no header means an empty body.

    Anything but a whole number of bytes (letters, a sign, a fraction) is the client's error, a
    BadRequest; int() of it used to raise past the handler as a 500, and -1 read until the client
    hung up.
    """
    if not header:
        return 0
    if not re.fullmatch(r"[0-9]+", header.strip()):
        raise BadRequest("Content-Length must be a whole number of bytes")
    try:
        return int(header)
    except ValueError:
        raise BadRequest("Content-Length must be a usable whole number of bytes") from None


class Handler(BaseHTTPRequestHandler):
    """Answers the four endpoints. Server-wide state lives on the class, set once in main()."""
    state = None  # filled in by main(): model, tokenizer, window, model_id, max_new, lock, ready, openers, lent,
    #               reasoning (Reasoning markers or None), reasoning_tokens and precision (describe_precision)

    def send_json(self, status, payload):
        """Send a complete JSON response."""
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def start_stream(self):
        """Open the event stream, including when its only event will be a setup refusal."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def send_gpu_refusal(self, error, stream, stream_open):
        """Send the out-of-memory refusal once: HTTP 400 for a reply sent whole, one error event in a stream
        (opening the stream first when the reply failed before it was opened). Returns False when the write
        fails, which means the client has left: nothing more is sent and no second response is tried."""
        payload = error_body(str(error))
        try:
            if stream:
                if not stream_open:
                    self.start_stream()
                self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
            else:
                self.send_json(400, payload)
        except OSError:
            return False
        log(f"{error}; the request got that line")
        return True

    def do_GET(self):
        """GET /health and GET /v1/models."""
        path, state = self.path.split("?")[0], self.state
        if path == "/health" and state["ready"]:   # once loaded, how the weights are held too
            precision, rest, described = state["precision"]
            self.send_json(200, {"status": "ok", "precision": precision, "unquantized_dtype": rest,
                                 "described": described})
        elif path == "/health":
            self.send_json(503, {"status": "loading"})
        elif path == "/v1/models" and state["ready"]:
            self.send_json(200, {"object": "list", "data": [{
                "id": state["model_id"], "object": "model", "created": state["started"], "owned_by": "local",
                "context_window": state["window"]}]})
        elif path == "/v1/models":
            self.send_json(503, error_body("the model is still loading", "server_error"))
        else:
            self.send_json(404, error_body(f"unknown path: {path}"))

    def do_POST(self):
        """POST /v1/chat/completions: validate, fit into the window, generate, respond. POST /v1/score:
        validate, score the continuations (score_prompt), respond. One at a time, under the one lock.
        Read the body before taking that lock so a partial upload does not block model work. On CUDA
        keep the lock until the response is complete and the allocator's idle blocks have been released."""
        state, path = self.state, self.path.split("?")[0]
        if path not in (CHAT_PATH, SCORE_PATH):
            return self.send_json(404, error_body(f"unknown path: {self.path}"))
        if not state["ready"]:
            return self.send_json(503, error_body("the model is still loading", "server_error"))
        memory = request_memory(state.get("model"))
        # A CUDA peak belongs to one request. On other devices, only model work needs the lock.
        request_lock = state["lock"] if memory is not None else nullcontext()
        work_lock = state["lock"] if memory is None else nullcontext()
        memory_scope = memory if memory is not None else nullcontext()
        try:
            length = body_length(self.headers.get("Content-Length"))
            if length > MAX_BODY_BYTES:
                raise BadRequest("the request body is too large")
            body = self.rfile.read(length)
        except Exception as err:
            with request_lock, memory_scope:
                self.send_post_error(err)
            return

        with request_lock, memory_scope:
            try:
                if path == SCORE_PATH:
                    settings = parse_score_request(body, state["reasoning"] is not None)
                    with work_lock:
                        payload = score_prompt(state, settings)
                    self.send_json(200, payload)
                else:
                    # A request without temperature keeps the model's own settings if none were configured.
                    settings = parse_request(body, state["max_new"], state["reasoning"] is not None,
                                             state.get("temperature"))
                    with work_lock:
                        self.answer(settings, memory=memory)
            except OutOfGpuMemory as err:   # a score refusal, with the same recovery as a reply
                if memory is not None:
                    memory.recovered = True
                self.send_gpu_refusal(err, stream=False, stream_open=False)
            except Exception as err:
                self.send_post_error(err)

    def send_post_error(self, err):
        """Send the model route's existing HTTP error, letting a disconnected client go."""
        try:
            if isinstance(err, ScoreRefused):
                kind = "server_error" if err.status >= 500 else "invalid_request_error"
                self.send_json(err.status, error_body(str(err), kind, err.code))
            elif isinstance(err, BadRequest):
                if isinstance(err, WindowFull):   # the agent's run ends here so the operator sees why
                    log(f"refused a request with tools: {err}")
                self.send_json(400, error_body(str(err)))
            else:
                traceback.print_exc()
                shown = err.error if isinstance(err, GenerationError) else err
                self.send_json(500, error_body(f"{type(shown).__name__}: {shown}", "server_error"))
        except OSError:
            pass

    def answer(self, settings, *, memory=None):
        """Fit the prompt into the real window, then generate and send the reply.

        With tools, the prompt is taken whole or refused (tools_prompt, whole_prompt), the reply is
        read for calls (split_calls), and calls go out in OpenAI's shape with finish reason
        "tool_calls"; in a stream, CallHoldBack keeps call text out of the content. The client's
        socket is watched while such a reply runs (StopWhenClientLeaves), so a client that leaves
        stops the generation at its next generated token even while nothing is being written to it
        (never during the prompt read, which runs to its end). Without tools, every step is the one
        from before tools were supported: there is no watch, a stream stops at its first write that
        fails, and a reply sent whole runs to its end.

        For a model that reasons before it answers (state["reasoning"]), the window keeps room for the
        answer's limit, the reasoning's allowance and the closer (reply_limits); the reasoning goes out as
        reasoning_content (message.reasoning_content, or delta.reasoning_content pieces ahead of the
        content) and everything else, tool calls included, works on the answer alone. A reply that never
        closed its reasoning has no answer of its own: the text Reply._no_answer sends as its content is
        never read for tool calls (Reply.unclosed_answer), streamed or whole, and its finish reason is stop
        or length, never tool_calls. Its client's socket is watched for a reply sent whole, with tools or
        without, and for a streamed one with tools, so a client that leaves during a long reasoning frees
        the generation lock at the next token instead of at the end of the allowance. A streamed reply
        without tools writes its reasoning as it comes and is not watched: its first write that fails
        notices a client that left, as for any other model. A client that left is sent nothing, not even a
        no-answer sentence. `memory`, when present, tracks whether CUDA recovery already ran.
        """
        state = self.state
        window, tokenizer, tools = state["window"], state["tokenizer"], settings["tools"]
        reasoning = state["reasoning"]
        wanted = settings["wanted"] + (state["reasoning_tokens"] + 1 if reasoning else 0)
        reserve = min(wanted, int(window * MAX_REPLY_SHARE))
        if tools:
            text = tools_prompt(tokenizer, settings["system"], settings["turns"], tools)
            prompt_ids, notes = whole_prompt(tokenizer, text, window - reserve), []
        else:
            prompt_ids, notes = fit_prompt(tokenizer, settings["system"], settings["turns"], window - reserve)
        room = window - len(prompt_ids)
        limits = reply_limits(settings["wanted"], state["reasoning_tokens"], room) if reasoning else None
        max_new = limits[0] + 1 + limits[1] if reasoning else min(settings["wanted"], room)
        assert len(prompt_ids) + max_new <= window, "the request would run past the context window"
        if notes:
            split = f" (reasoning {limits[0]}, answer {limits[1]})" if reasoning else ""
            log(f"fitted request into {window} tokens: {'; '.join(notes)}; "
                f"prompt {len(prompt_ids)} + reply up to {max_new}{split}")
        base = {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "created": int(time.time()), "model": state["model_id"]}
        reply, watch = None, None
        client_left = stream_open = False
        # A Reply starts generating as it is created. Its worker is always joined before releasing
        # the lock, including after a failed write. If setup runs out of memory there is no worker.
        try:
            try:
                reply = Reply(state["model"], tokenizer, prompt_ids, max_new, settings, state["openers"],
                              reasoning, limits)
            except torch.cuda.OutOfMemoryError:
                pass   # discard the traceback before trying to free the failed allocations
            if reply is None:
                raise recover_gpu_memory(len(prompt_ids))
            # A reply to a request with tools, or a reasoning reply sent whole, may write nothing for a long
            # time: watch the socket itself. A streamed reasoning reply without tools writes as it reasons.
            if tools or (reasoning and not settings["stream"]):
                watch = StopWhenClientLeaves(reply)
                threading.Thread(target=watch_client, args=(self.connection, watch, watch.finished),
                                 daemon=True).start()
            if not settings["stream"]:
                pieces = list(reply)
                if watch and watch.reason:   # the client left and the reply was stopped: no one to send it to
                    client_left = True
                    return
                content, calls = reply_parts("".join(text for kind, text in pieces if kind == "content"),
                                             None if reply.unclosed_answer else tools)
                message = {"role": "assistant", "content": content}
                if calls:
                    message = {"role": "assistant", "content": content or None, "tool_calls": openai_calls(calls)}
                if reasoning:
                    message["reasoning_content"] = "".join(text for kind, text in pieces if kind == "reasoning")
                return self.send_json(200, {**base, "object": "chat.completion", "usage": reply.usage(), "choices": [
                    {"index": 0, "message": message, "finish_reason": "tool_calls" if calls else reply.finish_reason()}]})
            chunk = {**base, "object": "chat.completion.chunk"}

            def event(choices, **extra):
                self.wfile.write(b"data: " + json.dumps({**chunk, "choices": choices, **extra}).encode() + b"\n\n")
                self.wfile.flush()

            try:
                self.start_stream()
                stream_open = True
                event([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
                held = CallHoldBack() if tools else None
                for kind, text in reply:
                    if kind == "reasoning":
                        event([{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": None}])
                        continue
                    text = held.feed(text) if held and not reply.unclosed_answer else text
                    if text:
                        event([{"index": 0, "delta": {"content": text}, "finish_reason": None}])
                if watch and watch.reason:   # the client left and the reply was stopped: send nothing more
                    client_left = True
                    return
                calls = []
                if held and not reply.unclosed_answer:   # complete: send the rest of its content, then its calls
                    content, calls = reply_parts(held.text, tools)
                    if held.rest(content):
                        event([{"index": 0, "delta": {"content": held.rest(content)}, "finish_reason": None}])
                    for index, call in enumerate(openai_calls(calls)):
                        event([{"index": 0, "delta": {"tool_calls": [{"index": index, **call}]}, "finish_reason": None}])
                event([{"index": 0, "delta": {}, "finish_reason": "tool_calls" if calls else reply.finish_reason()}])
                if settings["include_usage"]:
                    event([], usage=reply.usage())
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:  # a write to the client failed: it left, perhaps while the headers were being sent
                client_left = True
            except OutOfGpuMemory:
                raise   # use the same refusal path as whole replies and setup failures
            except Exception as err:  # the stream is open, so report the failure inside it (GenerationError too)
                traceback.print_exc()
                self.wfile.write(b"data: " + json.dumps(error_body(str(err), "server_error")).encode() + b"\n\n")
        except OutOfGpuMemory as err:
            if memory is not None:
                memory.recovered = True
            client_left = bool(watch and watch.reason) or not self.send_gpu_refusal(err, settings["stream"], stream_open)
        finally:
            if watch:
                watch.finished.set()   # before the handler closes the socket, so the watch cannot misfire
            if reply is not None:
                reply.stop()
                if memory is not None and isinstance(reply.error, OutOfGpuMemory):
                    # A disconnected client may have stopped reading before the worker reported its OOM.
                    memory.recovered = True
            if client_left:
                completed = reply.completion_tokens if reply is not None else 0
                log(f"client disconnected; stopped after {completed} tokens")


# ---------------------------------------------------------------- start-up

def positive_int(text):
    """argparse type: a whole number of at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def temperature_value(text):
    """argparse type for --temperature: a number in TEMPERATURE_RANGE, as a request's own temperature must be."""
    low, high = TEMPERATURE_RANGE
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number from {low} to {high}") from None
    if not math.isfinite(value) or not low <= value <= high:
        raise argparse.ArgumentTypeError(f"must be a number from {low} to {high}")
    return value


def parse_args():
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Serve one Hugging Face chat model with an OpenAI-compatible API.")
    parser.add_argument("--model", required=True, help="Hugging Face repo id or local folder")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help="reply length when a request does not set max_tokens")
    parser.add_argument("--reasoning-tokens", type=positive_int, default=REASONING_TOKENS, metavar="N",
                        help="for a model that reasons before it answers: the tokens its reasoning may use, on "
                             "top of each request's own limit, which is the answer's")
    parser.add_argument("--chat-template", metavar="FILE",
                        help="chat template (Jinja) for a model that has none of its own; ignored for one that has")
    parser.add_argument("--temperature", type=temperature_value, metavar="T",
                        help="the temperature of every request that names none: 0 is greedy decoding (no random "
                             "sampling), above 0 samples with the model's own top_p and top_k (default: "
                             "the model's own generation settings)")
    parser.add_argument("--precision", choices=PRECISIONS,
                        help="default: keep stored quantization, or 16bit if the model is unquantized; 8bit or "
                             "4bit: the model's Linear layers quantized with bitsandbytes (4bit: NF4 with double "
                             "quantization and bfloat16 compute; 8bit: LLM.int8), on an NVIDIA GPU only")
    parser.add_argument("--unquantized-dtype", choices=sorted(UNQUANTIZED_DTYPES), metavar="float32",
                        help="with --precision 8bit or 4bit: the format of the parts left unquantized (embeddings, "
                             "output layer, norms) instead of the device's own; for an adapter trained that way")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="let transformers run the Python code a model's repositories declare (an adapter's "
                             "and its base's), whenever they declare any, even for a model type transformers has "
                             "its own class for; off by default, and a model that cannot load without such code "
                             f"then exits with status {EXIT_NEEDS_REPO_CODE}")
    return parser.parse_args()


def refuse_load(model_id, err):
    """Report a load error in one line, preserving the special status for repository code."""
    detail = " ".join(str(err).splitlines())
    if isinstance(err, NeedsRepoCode):
        print(f"error: could not load {model_id}: {detail}", file=sys.stderr, flush=True)
        raise SystemExit(EXIT_NEEDS_REPO_CODE)
    raise SystemExit(f"error: could not load {model_id}: {type(err).__name__}: {detail}") from None


def main():
    """Check checkpoint metadata, then listen while the model's weights load and serve it."""
    args = parse_args()
    device = pick_device(args.device)
    try:
        source = model_source(args.model, args.trust_remote_code)
        stored = stored_precision(saved_quantization(source[2]))
    except Exception as err:
        refuse_load(args.model, err)
    refusal = precision_refusal(args.precision, device, args.unquantized_dtype, stored)
    if refusal:
        raise SystemExit(f"error: could not load {args.model}: {refusal}")
    chosen_precision = stored or args.precision or "16bit"
    if stored is None and chosen_precision == "16bit":
        keep_bitsandbytes_out()
    state = {"model_id": args.model, "max_new": args.max_new_tokens, "lock": threading.Lock(),
             "ready": False, "started": int(time.time()), "reasoning_tokens": args.reasoning_tokens,
             "temperature": args.temperature}
    Handler.state = state
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as err:
        raise SystemExit(f"error: cannot listen on {args.host}:{args.port}: {err}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"listening on http://{args.host}:{args.port}; loading {args.model} on {device} at {chosen_precision} ...")
    if ANONYMOUS:   # said from what huggingface_hub took at import, so the line is never a promise it does not keep
        log("Hub access is anonymous (hub.INCLUDE_PRIVATE is False): HF_HUB_DISABLE_IMPLICIT_TOKEN="
            f"{os.environ.get('HF_HUB_DISABLE_IMPLICIT_TOKEN')}, no token variable; huggingface_hub "
            + ("sends no saved login" if hub_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN
               else "was imported before this was set and may send a saved login"))
    if args.trust_remote_code:
        log("--trust-remote-code: any Python code this model's repositories declare will run, even where "
            "transformers has its own class")
    if args.temperature is not None:
        log(f"a request that names no temperature is answered at {args.temperature:g}"
            + (" (greedy decoding)" if args.temperature == 0 else " (sampled, with the model's own top_p and top_k)"))
    started = time.time()
    try:
        (state["model"], state["tokenizer"], state["window"], description,
         state["openers"], state["lent"]) = load_model(args.model, device, args.chat_template, args.trust_remote_code,
                                                       args.precision, args.unquantized_dtype, source=source)
        state["reasoning"] = reasoning_markers(state["tokenizer"])
        state["precision"] = describe_precision(state["model"])
    except Exception as err:
        server.shutdown()
        refuse_load(args.model, err)
    if state["reasoning"]:
        log(f"the model reasons before it answers: its chat template opens the reasoning with "
            f"{state['reasoning'].opener}, and {state['reasoning'].closer} ends it; the reasoning is sent as "
            f"reasoning_content, up to {tokens(args.reasoning_tokens)} on top of each request's limit")
    gpu = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    log(f"ready: {args.model} ({description}); device {device}{gpu}; precision {state['precision'][2]}; "
        f"context window {state['window']} tokens; loaded in {time.time() - started:.1f} s")
    state["ready"] = True
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        log("shutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
