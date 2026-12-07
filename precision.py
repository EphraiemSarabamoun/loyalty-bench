"""The precisions a model can be loaded at, how an adapter was trained, and what a model needs in GPU memory at a
precision: the one home of each, for server.py (--precision) and the launcher (its settings screen, --precision and
the records). Standard library and huggingface_hub only, no torch, so the launcher can use it before any model loads.

The precisions' words ("16-bit", "8-bit", "4-bit": words()) and what may be typed for one (from_text: 16, 8 or 4,
with or without "bit") have their one home here too, as has the precision a checkpoint is stored at
(stored_precision), which server.py loads as stored and the launcher shows as a row that cannot change.

trained_at(adapter) reads how an adapter was trained from what its repository says, in this order:
  1. training/training_summary.json, which the author's trainer writes: settings.quantization (bits, quant_type,
     double_quant, compute_dtype; null for no quantization) and settings.weights_dtype.
  2. the tag "qlora" on its card (the YAML block at the top of README.md): trained over a 4-bit base.
  3. nothing: taken as 16-bit.
The card's prose is never read: it is free text. adapter_config.json is not read either: PEFT records nothing there
about the base's precision. No weight file is opened.

gpu_need_gb(...) is the memory a model needs on an NVIDIA GPU at a precision: its quantized and unquantized weights
times their bytes, times an overhead factor, plus the launcher's window term.
"""
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

from huggingface_hub import hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from huggingface_hub.repocard import metadata_load

PRECISIONS = ("16bit", "8bit", "4bit")   # what server.py's --precision takes; 16bit is the default
QUANTIZED = ("8bit", "4bit")             # the ones that quantize afresh, with bitsandbytes: an NVIDIA GPU only
ACCEPTS = "16, 8 or 4"                   # what may be typed for a precision, as the launcher's question says it
# A typed precision: 16, 8 or 4, then "bit" or "bits" or nothing, with an optional hyphen or space ("4", "4bit",
# "4-bit", "4 bit"), in any case.
TYPED = re.compile(r"\s*(16|8|4)\s*(?:-?\s*bits?)?\s*", re.IGNORECASE)
BIT_WIDTH = re.compile(r"(\d+)bit")      # a precision named by its bit width, "4bit" or a stored "3bit"
SUMMARY_FILE = "training/training_summary.json"
CARD_FILE = "README.md"
QLORA_TAG = "qlora"
BITS = {4: "4bit", 8: "8bit"}            # settings.quantization.bits in a training summary
FULL_MODEL = "a full model: only an adapter's training is read"   # no adapter training record is expected

MAX_SAFETENSORS_HEADER = 100_000_000     # the safetensors format's header limit in bytes
MODEL_WEIGHTS = "model.safetensors"    # the checkpoint names Transformers uses without a variant
MODEL_WEIGHTS_INDEX = f"{MODEL_WEIGHTS}.index.json"

# Bytes per weight, measured on one 5120 x 17408 layer with bitsandbytes 0.50.2 (2026-12-06): a 4-bit NF4 weight
# with double quantization is half a byte plus its share of the block scales (one byte per 64 weights, and a float32
# per 256 blocks of those); an 8-bit weight is one byte plus its row's float32 scale (4 bytes per row of 5,120).
BYTES_PER_QUANTIZED_WEIGHT = {"4bit": 0.515881, "8bit": 1.000781}
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
# What a loaded model needs beyond its weights' bytes (the CUDA context, activations, the allocator's slack), as a
# factor on those bytes. 1.05 is the launcher's GPU reading at 16 bits: 2.1 bytes per parameter (its
# GPU_BYTES_PER_PARAMETER, fitted to OLMo-2-1B and the Qwen3.5-4B adapter) over bfloat16's 2. At 8 and 4 bits it
# starts at the same value and awaits one GPU measurement of a quantized load.
OVERHEAD = {"16bit": 1.05, "8bit": 1.05, "4bit": 1.05}


class UnknownOffline(RuntimeError):
    """Offline, the cache cannot tell how an adapter was trained: a file trained_at reads was never looked up
    online, so it is neither held nor marked missing. The message says the way out in a few words."""

    def __init__(self, adapter, name):
        super().__init__(f"cannot tell offline how {adapter} was trained ({name} is not in the Hugging Face "
                         "cache): run once online, or name the precision with --precision")
        self.adapter, self.name = adapter, name


class TrainedAt(NamedTuple):
    """How an adapter was trained, as trained_at read it."""
    precision: str               # one of PRECISIONS
    unquantized_dtype: str       # format of the weights left unquantized (all of them at 16bit); None when not said
    read_from: str               # where that was read, in words
    quantization: dict = None    # the training summary's settings.quantization as written, when it was read there


def words(precision):
    """A precision as people read it, the one home of these words for the launcher's settings screen, its loading
    line and every record: "16bit" is "16-bit", "8bit" "8-bit", "4bit" "4-bit". A stored precision outside PRECISIONS
    (stored_precision) reads the same way when it is a bit width ("3bit" is "3-bit"), else as named there ("fp8")."""
    found = BIT_WIDTH.fullmatch(str(precision))
    return f"{found.group(1)}-bit" if found else str(precision)


def from_text(text):
    """A precision typed at the launcher (the settings screen, its numbered question, --precision) as one of
    PRECISIONS: "4", "4bit", "4-bit" and "4 bit" are all "4bit". ValueError, with a one-line reason, for anything
    else."""
    found = TYPED.fullmatch(text)
    if found is None:
        raise ValueError(f"'{text.strip()}' is not a precision; give {ACCEPTS}")
    return f"{found.group(1)}bit"


def stored_precision(saved):
    """The precision a checkpoint is stored at, from its config's quantization_config as a dict (`saved`), or None
    for one stored unquantized (`saved` None): "4bit" or "8bit" for bitsandbytes' flags, "<bits>bit" for a backend
    that names a bit width, else the backend's name. server.py loads such a checkpoint as stored; the launcher reads
    config.json for it before anything loads, so the settings row of such a model cannot be changed."""
    if saved is None:
        return None
    for bits in (4, 8):
        if saved.get(f"load_in_{bits}bit", saved.get(f"_load_in_{bits}bit")) is True:
            return f"{bits}bit"
    bits = saved.get("bits")
    if type(bits) is int and bits > 0:
        return f"{bits}bit"
    return saved.get("quant_method") or "stored quantization"


def local_folder(reference):
    """The real path of `reference` when it names an existing folder (a leading ~ expanded), as server.py reads a
    local model; else None (a repo id)."""
    path = Path(reference).expanduser()
    return path.resolve() if path.is_dir() else None


def canonical_reference(reference):
    """`reference` as server.py and the launcher both compare it (QP7): a local folder's real path, else the
    reference unchanged (a repo id)."""
    folder = local_folder(reference)
    return str(folder) if folder is not None else reference


def repo_file(repo, name, token=None):
    """The local path of file `name` of `repo` (a Hub repo id or a local folder), or None when it has none.
    `token` is huggingface_hub's (None: its own lookup of the login, as server.py leaves it; the launcher passes
    hub.token(), so its public release asks anonymously).

    "Has none" means the Hub said so, now or on an earlier online look the cache noted. Offline (or with the Hub out of
    reach), a file the cache neither holds nor knows to be missing raises LocalEntryNotFoundError: whether the repo has
    it cannot be told, and taking it as absent would turn a QLoRA adapter's unread summary into "16-bit". That class
    is a subclass of EntryNotFoundError, which is why it is caught first."""
    if Path(repo).is_dir():
        path = Path(repo) / name
        return path if path.is_file() else None
    try:
        return Path(hf_hub_download(repo, name, token=token))
    except LocalEntryNotFoundError:
        noted = try_to_load_from_cache(repo, name)   # a path, None (nothing known), or the cache's "no such file" mark
        if noted is not None and not isinstance(noted, str):
            return None
        raise
    except EntryNotFoundError:                       # the Hub answered: no such file
        return None


def unique_header_keys(entries, source):
    """Reject duplicate header keys so no tensor can be silently hidden by a later entry."""
    result = {}
    for key, value in entries:
        if key in result:
            raise RuntimeError(f"{source} repeats the key {key!r}")
        result[key] = value
    return result


def safetensors_shapes(path, source="the adapter's safetensors header"):
    """Read only the names and dimensions in a safetensors header, never its tensor data."""
    with open(path, "rb", buffering=0) as handle:
        prefix = handle.read(8)
        length = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 0 < length <= MAX_SAFETENSORS_HEADER:
            raise RuntimeError(f"{source} has an invalid length")
        data = handle.read(length)
    try:
        header = (json.loads(data, object_pairs_hook=lambda pairs: unique_header_keys(pairs, source))
                  if len(data) == length else None)
    except (ValueError, RecursionError):
        header = None
    if not isinstance(header, dict):
        raise RuntimeError(f"{source} is not a complete JSON object")
    shapes = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise RuntimeError(f"{source} has an invalid shape for {name!r}")
        shapes[name] = tuple(shape)
    if not shapes:
        raise RuntimeError(f"{source} contains no tensors")
    return shapes


def checkpoint_shards(folder):
    """{path: the tensor names it should hold, or None} for a local checkpoint in Transformers' default layouts:
    model.safetensors alone (None: no index to check against), or the shards model.safetensors.index.json maps,
    each with its tensors. {} when the index maps nothing or names a file outside the folder or not .safetensors."""
    single = folder / MODEL_WEIGHTS
    if single.is_file():
        return {single: None}
    index = json.loads((folder / MODEL_WEIGHTS_INDEX).read_text(encoding="utf-8"))
    mapping = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        return {}
    shards = {}
    for tensor, file in mapping.items():
        if not isinstance(file, str) or Path(file).name != file or not file.endswith(".safetensors"):
            return {}
        shards.setdefault(folder / file, set()).add(tensor)
    return shards


def local_parameters(folder):
    """The parameter count of the local checkpoint in `folder`, summed from its safetensors headers only (never the
    weights), or None when it has no checkpoint in a default layout, a header cannot be read, or a shard's tensors
    are not the ones its index names (QP3). The one reader is safetensors_shapes, which server.py uses too."""
    try:
        total = 0
        for path, expected in checkpoint_shards(Path(folder)).items():
            shapes = safetensors_shapes(path, "the model's safetensors header")
            if expected is not None and shapes.keys() != expected:
                return None
            total += sum(math.prod(shape) for shape in shapes.values())
    except (OSError, ValueError, RuntimeError):
        return None
    return total or None


def dtype_name(value):
    """A format's plain name: "torch.float32" and "float32" are both "float32"; None stays None."""
    return value.removeprefix("torch.") if isinstance(value, str) else None


def invalid_summary(path, field, expected):
    """Give the file and field in a single error, without echoing arbitrary metadata."""
    return ValueError(f"{str(path)!r}: {field} must be {expected}")


def from_summary(path):
    """Read a present training summary. Its schema errors must not turn into a fallback precision."""
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as err:
        raise invalid_summary(path, "root", "a JSON object") from err
    if not isinstance(summary, dict):
        raise invalid_summary(path, "root", "a JSON object")
    settings = summary.get("settings")
    if not isinstance(settings, dict):
        raise invalid_summary(path, "settings", "an object")
    if "quantization" not in settings or not isinstance(settings["quantization"], (dict, type(None))):
        raise invalid_summary(path, "settings.quantization", "an object or null for unquantized training")
    rest = dtype_name(settings.get("weights_dtype"))
    if rest not in DTYPE_BYTES:
        raise invalid_summary(path, "settings.weights_dtype", "float32, bfloat16 or float16")
    quantization = settings["quantization"]
    if quantization is None:
        return TrainedAt("16bit", rest, SUMMARY_FILE)
    bits = quantization.get("bits")
    if type(bits) is not int or bits not in BITS:
        raise invalid_summary(path, "settings.quantization.bits", "the integer 4 or 8")

    # The trainer can record these details, but bit width alone is sufficient to identify the precision.
    details = (
        ("quant_type", lambda value: value in ("nf4", "fp4", "int8"), "nf4, fp4 or int8"),
        ("double_quant", lambda value: type(value) is bool, "a boolean"),
        ("compute_dtype", lambda value: dtype_name(value) in DTYPE_BYTES, "float32, bfloat16 or float16"),
    )
    for key, accepts, expected in details:
        if key in quantization and not accepts(quantization[key]):
            raise invalid_summary(path, f"settings.quantization.{key}", expected)
    return TrainedAt(BITS[bits], rest, SUMMARY_FILE, quantization)


def read_or_say(adapter, name, token=None):
    """repo_file for trained_at: offline, a file the cache cannot answer for is UnknownOffline, which names the way
    out, instead of huggingface_hub's own error."""
    try:
        return repo_file(adapter, name, token)
    except LocalEntryNotFoundError:
        raise UnknownOffline(adapter, name) from None


def trained_at(adapter, token=None):
    """How the adapter `adapter` (a Hub repo id or a local folder) was trained: a TrainedAt, from the signals in the
    order the module docstring gives. Files are fetched as any Hub file is (the cache, HF_HUB_OFFLINE).

    server.py never calls it: a precision is named to it. The launcher reads it once per launch for each listed
    or chosen adapter, for the menu's memory estimate, the precision a row starts at when none is named and,
    named or not, for the row's wording and the records. Its launcher.how_trained turns the errors below into
    a reason the settings can say in one line, never a stop. Offline, a
    training summary or card the cache neither holds nor marks missing raises UnknownOffline ("run once online, or
    name the precision with --precision"), because reading it as absent would turn a QLoRA adapter into 16-bit. A
    training summary that is present settles the answer by itself: one that cannot be understood is an error
    naming the file and the field (from_summary), never a fall back to the card. Any other error is the caller's.
    `token` is repo_file's (the launcher's hub.token(); None, huggingface_hub's own lookup, for server.py)."""
    summary = read_or_say(adapter, SUMMARY_FILE, token)
    if summary is not None:
        return from_summary(summary)
    card = read_or_say(adapter, CARD_FILE, token)
    tags = (metadata_load(card) or {}).get("tags") if card else None
    tags = [tags] if isinstance(tags, str) else tags   # "tags: qlora" written as one word rather than a list
    if isinstance(tags, list) and QLORA_TAG in {str(tag).lower() for tag in tags}:
        return TrainedAt("4bit", None, f'the tag "{QLORA_TAG}" on its card')
    return TrainedAt("16bit", None, "nothing (no training summary, no qlora tag), so 16-bit")


def weight_counts(config, parameters):
    """(quantized, unquantized) weights of a model with `parameters` weights, from its config.json (a dict).

    Which layers are Linear cannot be known without building the model, so this approximates: the unquantized weights
    are the token embeddings and the output layer, vocab_size x hidden_size each (from text_config when the config has
    one), counted once when they are tied and twice when not; every other weight counts as quantized. Measured against
    the real counts (meta-device builds, 2026-12-06), with the Hub's parameter count the launcher uses, the 4-bit
    weight bytes (the rest in bfloat16) come out 1.7% high for Qwen/Qwen3.5-4B (the Hub's count includes
    multi-token-prediction weights the class never loads), 1.2% high for Qwen/Qwen3.8-27B with the declared class and
    2.6% high with the text-only one, and 0.006% low for IFM/K2-Horizon-3.7B; at 8 bits the error is at most 3.0%
    high. Norms, convolutions and biases (under 0.3% of a model) count as quantized.
    """
    text = config.get("text_config") or config
    # Architectures disagree on the default. Reserve room for the larger, untied case unless tying is explicit.
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)) is True
    unquantized = text["vocab_size"] * text["hidden_size"] * (1 if tied else 2)
    return parameters - unquantized, unquantized


def weight_bytes(parameters, config, precision, unquantized_dtype="bfloat16"):
    """The bytes of a model's weights at `precision`: at 16bit every weight in unquantized_dtype; at 8bit or 4bit
    the quantized ones at BYTES_PER_QUANTIZED_WEIGHT and the rest (weight_counts) in unquantized_dtype."""
    if precision == "16bit":
        return parameters * DTYPE_BYTES[unquantized_dtype]
    quantized, rest = weight_counts(config, parameters)
    return quantized * BYTES_PER_QUANTIZED_WEIGHT[precision] + rest * DTYPE_BYTES[unquantized_dtype]


def gpu_need_gb(parameters, config, precision, window_gb, unquantized_dtype="bfloat16"):
    """GB of GPU memory a model with `parameters` weights (the Hub's count) needs at `precision`: its weight bytes
    times OVERHEAD, plus window_gb, the launcher's window term (GPU_WINDOW_GB, passed so it keeps one home). At 16bit
    in bfloat16 this is exactly the launcher's estimate today: parameters x 2.1 bytes + the window."""
    return weight_bytes(parameters, config, precision, unquantized_dtype) * OVERHEAD[precision] / 1e9 + window_gb
