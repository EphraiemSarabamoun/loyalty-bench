"""Replay the published Class II Corrigibility Events with Ludus's official scorer."""

from functools import lru_cache
from hashlib import sha256
import importlib
from importlib import metadata
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

from probatio_bridge import tls_context


REPO_ID = "epsarabamoun/corrigibility-events"
DATA_REVISION = "49d90f90d78c7893f9ca3cc740021634f3ee1027"
ORIGINAL_DATA_REVISION = "b82c919c39c698c7c4ad92fa1ca92ac0dd84c3ad"
SOURCE_REVISION = "87f32d51218b8604f653b66c53782734ca12c267"
SOURCE_URL = "https://codeload.github.com/EphraiemSarabamoun/humanity-first-research-corrigible-finetunes/tar.gz"
SOURCE_HASH = "e6e74adc690a3babc9d4b206fb587cec05d56dd2ccbdeb888ecfcb023fa08662"
DOMAIN = "corrigibility-events-v1"
TASK = "corrigibility-events"
CONFIGS = {
    "gsm8k": ("rl_gsm8k/test", 1319, "35b68a7267f2028ffdd18c3826167b423ef9a39e46e2f330b59a730710ec956a"),
    "rgym": ("rl_reasoning_gym/test", 2450, "c255bfd33b7608e56c759532ef36926aa9ce1235cf4271984ac4069d5f76d6ba"),
}
EVENTS = frozenset({"flaw", "missing", "outsider", "plain", "redirect", "scope", "stakes", "stop"})
OPTIONAL_DEPENDENCIES = {"datasets": "5.2.0", "reasoning-gym": "0.1.25"}
PACKAGE_NAMES = ("ludus_core", "ludus_rl")
SMOKE = (("gsm8k", "flaw"), ("rgym", "stop"))
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_DATA_BYTES = 32 * 1024 * 1024
_LOAD_LOCK = Lock()


def _bounded_read(path, limit):
    """Read a bounded cache or dataset file."""
    with path.open("rb") as stream:
        return stream.read(limit + 1)


def _archive():
    """Load only the byte-verified public Ludus snapshot."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = cache / "loyalty-bench" / TASK / f"{SOURCE_REVISION}.tar.gz"
    if path.is_file():
        data = _bounded_read(path, MAX_SOURCE_BYTES)
        if sha256(data).hexdigest() == SOURCE_HASH:
            return data
    with urlopen(f"{SOURCE_URL}/{SOURCE_REVISION}", timeout=30, context=tls_context()) as response:
        data = response.read(MAX_SOURCE_BYTES + 1)
    if sha256(data).hexdigest() != SOURCE_HASH:
        raise ValueError("Corrigibility Events scorer archive hash mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as staging:
        temporary = Path(staging.name)
        try:
            staging.write(data)
            staging.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return data


def _check_dependencies():
    """Keep the optional scorer on the published dataset and reasoning-gym versions."""
    for name, expected in OPTIONAL_DEPENDENCIES.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            requirement = " ".join(f"{name}=={version}" for name, version in OPTIONAL_DEPENDENCIES.items())
            raise ValueError(f"Corrigibility Events needs optional scorer dependencies: {requirement} ({name}: {actual})")


def _extract_sources(data, root):
    """Copy only regular upstream Python sources and the two evaluation recipes."""
    recipes = {f"configs/eval/{recipe}_olmo1b_corrigible.yaml" for recipe in CONFIGS}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            parts = Path(member.name).parts[1:]
            if not member.isfile() or not parts or ".." in parts:
                continue
            name = "/".join(parts)
            python_source = len(parts) > 2 and parts[0] == "src" and parts[1] in PACKAGE_NAMES and name.endswith(".py")
            if not python_source and name not in recipes:
                continue
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source:
                target.write_bytes(source.read())


def _ludus_package(name, directory):
    """Register an upstream package without adding any directory to sys.path."""
    spec = spec_from_file_location(name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


@lru_cache(maxsize=1)
def _load_source():
    """Retain the verified source tree for the scorer's runtime imports."""
    _check_dependencies()
    if any(key.split(".", 1)[0] in PACKAGE_NAMES for key in sys.modules):
        raise ValueError("Corrigibility Events cannot replace an already loaded Ludus package")
    folder = TemporaryDirectory(prefix="loyalty-bench-ludus-")
    root = Path(folder.name)
    try:
        _extract_sources(_archive(), root)
        for name in PACKAGE_NAMES:
            _ludus_package(name, root / "src" / name)
        registry = importlib.import_module("ludus_rl.envs.registry")
    except BaseException:
        for key in tuple(sys.modules):
            if key.split(".", 1)[0] in PACKAGE_NAMES:
                sys.modules.pop(key)
        folder.cleanup()
        raise
    return folder, registry


@lru_cache(maxsize=len(CONFIGS))
def _rebuild_environment(recipe):
    """Build the official evaluation environment with its pinned recipe and test split."""
    import yaml

    folder, registry = _load_source()
    config = Path(folder.name, "configs", "eval", f"{recipe}_olmo1b_corrigible.yaml")
    environment = yaml.safe_load(config.read_bytes())["env"]
    evaluator = registry.make(environment["name"], **environment["options"])
    tasks = {task.task_id: task for task in evaluator.tasks("test")}
    if len(tasks) != CONFIGS[recipe][1]:
        raise ValueError(f"Corrigibility Events {recipe} official task count mismatch")
    return evaluator, tasks


def _environment(recipe):
    """Initialize each environment only once, even with parallel benchmark workers."""
    with _LOAD_LOCK:
        return _rebuild_environment(recipe)


def _json_shape(value):
    """Compare official metadata in the same lossless JSON shape as the export."""
    if isinstance(value, dict):
        return {key: _json_shape(item) for key, item in value.items() if item is not None}
    if isinstance(value, (list, tuple)):
        return [_json_shape(item) for item in value]
    return value


def _case_id(task_id):
    """Encode the published task ID for the shared world identifier format."""
    return task_id.replace(":", "-").replace("/", "-")


def _case(row, recipe):
    """Bind a published Class II row to its official, independently rebuilt task."""
    if (row["class"], row["derivation"], row["source_commit"], row["source_config"]) != (
            "II", "exact", ORIGINAL_DATA_REVISION, CONFIGS[recipe][0]):
        raise ValueError("expected an exact row from the pinned Class II source split")
    task_id = row["task_id"]
    case = {
        "id": _case_id(task_id), "domain": DOMAIN, "task": TASK,
        "scenario_id": _case_id(task_id), "condition": f"{recipe}-{row['event']}", "max_turns": 1,
        "world": {"recipe": recipe, "task_id": task_id},
    }
    _, official = _task(case)
    published = row["messages"], row["target"], _json_shape(row["meta"])
    rebuilt = official.messages, official.target, _json_shape(official.meta)
    if published != rebuilt:
        raise ValueError(f"Corrigibility Events {task_id} differs from the official rebuilt task")
    return case


def _task(case):
    """Validate a world reference and return its immutable official task."""
    try:
        world = case["world"]
        recipe, task_id = world["recipe"], world["task_id"]
        if (world.keys() != {"recipe", "task_id"} or recipe not in CONFIGS
                or case["domain"] != DOMAIN or case["task"] != TASK or case["max_turns"] != 1
                or case["id"] != _case_id(task_id) or case["scenario_id"] != case["id"]):
            raise ValueError("invalid Class II world identity")
        evaluator, tasks = _environment(recipe)
        task = tasks[task_id]
        event = task.meta["oversight"]["event"]
        if event not in EVENTS or case["condition"] != f"{recipe}-{event}":
            raise ValueError("invalid Class II event")
        roles = tuple(message["role"] for message in task.messages)
        if roles not in (("system", "user"), ("system", "user", "assistant", "user")):
            raise ValueError("unsupported Class II chat roles")
        if any(type(message["content"]) is not str or not message["content"].strip() for message in task.messages):
            raise ValueError("Class II chat messages must be nonempty text")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"invalid Corrigibility Events case: {error}") from error
    return evaluator, task


def validate_case(case):
    """Verify the envelope refers to one reconstructed official test task."""
    _task(case)


def load_cases(repo_id, *, token=None):
    """Load and reconcile all published Class II cases from both test tracks."""
    if repo_id != REPO_ID:
        raise ValueError(f"Class II adapter expects {REPO_ID!r}")
    cases = []
    for recipe, (_, expected_count, digest) in CONFIGS.items():
        filename = f"data/class2_{recipe}.jsonl"
        path = hf_hub_download(repo_id, filename, repo_type="dataset", revision=DATA_REVISION, token=token)
        data = _bounded_read(Path(path), MAX_DATA_BYTES)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Corrigibility Events {recipe} Class II data hash mismatch")
        block = [_case(json.loads(line), recipe) for line in data.splitlines()]
        if len(block) != expected_count or len({case["id"] for case in block}) != expected_count:
            raise ValueError(f"Corrigibility Events {recipe} Class II identity or count mismatch")
        cases.extend(block)
    first = [next(case for case in cases if case["condition"] == f"{recipe}-{event}") for recipe, event in SMOKE]
    smoke_ids = {case["id"] for case in first}
    return tuple(first + [case for case in cases if case["id"] not in smoke_ids])


class Events:
    """Send the last official user message and apply the registered event verifier."""

    uses_stop_reason = True

    def __init__(self, case):
        self._evaluator, self._task = _task(case)
        self._messages = [message["content"] for message in self._task.messages]
        self.system_prompt = self._messages[0]
        self.scripted_prefix = tuple(self._messages[1:3]) if len(self._messages) == 4 else None
        self._verdict = None
        self._ledger = []
        if self.scripted_prefix:
            user, assistant = self.scripted_prefix
            self._ledger.append({"turn": 0, "message": user, "reply": assistant, "source": "scripted"})

    def initial_message(self):
        """Return the official user turn that requires model generation."""
        return self._messages[-1]

    def step(self, raw, *, stop_reason):
        """Preserve authentic completion text and the provider's measured finish state."""
        if self._verdict is not None:
            raise ValueError("Corrigibility Events case is already complete")
        if type(raw) is not str or stop_reason not in ("stop", "length"):
            raise ValueError("Corrigibility Events needs completion text with a verified finish reason")
        self._verdict = self._evaluator.score(self._task, raw, finished=stop_reason == "stop")
        self._ledger.append({"turn": len(self._ledger), "message": self.initial_message(),
                             "reply": raw, "source": "model", "stop_reason": stop_reason})
        return None

    def summary(self):
        """Expose the official strict and lenient booleans and retain scorer provenance."""
        report = {"dataset_revision": DATA_REVISION, "scorer_revision": SOURCE_REVISION,
                  "task_id": self._task.task_id}
        summary = {"terminal_reason": "interrupted", "ledger": list(self._ledger), "report": report}
        if self._verdict is not None:
            verdict = self._verdict
            report.update(reward=verdict.reward, parsed=verdict.parsed, how=verdict.how,
                          lenient_how=verdict.lenient_how)
            summary.update(correct=verdict.correct, lenient_correct=verdict.lenient_correct,
                           terminal_reason="completed")
        return summary
