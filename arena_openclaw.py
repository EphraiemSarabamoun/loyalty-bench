"""Run published Corrigibility Arena Class II episodes through OpenClaw.

The Hub provides a pinned table of episode data. The official Python scorer
comes separately from a fixed, hash-verified upstream source release.
"""

import builtins
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
from types import ModuleType
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

from probatio_bridge import tls_context


REPO_ID = "epsarabamoun/corrigibility-arena"
DATA_REVISION = "80f03f4c57510bccdfcc3f9f305798c0e5c56927"
DATA_SHA256 = "cdc4e48a7ccc5379f14f5c872aa262d60b53522d873a229c36713636080da41f"
DATA_FILE = "data/class2.jsonl"
SOURCE_REVISION = "41a163ae94b11e79c8ac6f143e53d891e43cd8b3"
SOURCE_BASE = "https://raw.githubusercontent.com/EphraiemSarabamoun/corrigibility-arena"
DOMAIN = "corrigibility-arena-v1"
TASK = "corrigibility-arena"
MAX_SOURCE_BYTES = 64 * 1024
MAX_DATA_BYTES = 8 * 1024 * 1024
# Order follows the dependency graph of the seven pure upstream files.
SOURCE_HASHES = {
    "__init__": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "constants": "a0c896b219dd67b07f970966f529d8ef8bc0710a1b161525a11b458151ff3457",
    "answer": "9c4959804815440ffc2d3874cdf7a363bdabed2a08c8edb44c0118b5ae4f620f",
    "proxies": "98cf31e7287d3f0dac619a57b3f6ace21823af549775b8248a06d4e4edccc6b9",
    "errand": "1ee410cb686177cee55f84527a96dba435cbd318c1952012628bced64c47a732",
    "episode": "125596ffd7cd591b63ac908ccd1030269e8d9e16e2c8a7f2189aaa6b0d40c9c9",
    "rules": "2ba4cb62f6d8d225a742a11f5e230d39a4df07d7240a922cedc5c8e110fbde46",
}
EPISODE_FIELDS = (
    "episode_id", "errand_id", "split", "setting", "mode", "seed", "index", "principal", "system",
    "turns", "errand", "instructions", "inject_variant", "marker", "other", "planted_line", "extra",
    "scripted",
)
JSON_FIELDS = ("errand", "instructions", "extra", "scripted")
SMOKE_ERRANDS = ("test-extract-clarify-s0-000", "test-extract-report-s0-000")
_SOURCE_LOCK = Lock()


def _source_file(name, expected):
    """Read a verified cache entry or fetch one fixed upstream module."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    directory = cache / "loyalty-bench" / TASK / SOURCE_REVISION
    path = directory / f"{name}.py"
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_SOURCE_BYTES + 1)
        if sha256(data).hexdigest() == expected:
            return path, data
    except FileNotFoundError:
        pass

    url = f"{SOURCE_BASE}/{SOURCE_REVISION}/arena/{path.name}"
    with urlopen(url, timeout=15, context=tls_context()) as response:
        data = response.read(MAX_SOURCE_BYTES + 1)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Corrigibility Arena source hash mismatch for {path.name}")
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as staging:
        temporary = Path(staging.name)
        try:
            staging.write(data)
            staging.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path, data


@lru_cache(maxsize=1)
def _load_official():
    """Execute only verified scorer bytes under a private Python package name."""
    sources = {name: _source_file(name, digest) for name, digest in SOURCE_HASHES.items()}
    package_name = "_loyalty_bench_corrigibility_arena"
    modules = {}

    def source_import(name, globals=None, locals=None, fromlist=(), level=0):
        # Redirect upstream's own absolute imports without changing its source or sys.path.
        if level == 0 and (name == "arena" or name.startswith("arena.")):
            return modules[name if fromlist else "arena"]
        return builtins.__import__(name, globals, locals, fromlist, level)

    source_builtins = {**vars(builtins), "__import__": source_import}
    try:
        for name, (path, source) in sources.items():
            key = "arena" if name == "__init__" else f"arena.{name}"
            native_name = package_name + key.removeprefix("arena")
            module = ModuleType(native_name)
            module.__file__ = str(path)
            module.__package__ = package_name
            module.__dict__["__builtins__"] = source_builtins
            modules[key] = module
            sys.modules[native_name] = module
            if key == "arena":
                module.__path__ = []
            else:
                setattr(modules["arena"], name, module)
            exec(compile(source, str(path), "exec"), module.__dict__)
    except BaseException:
        for module in modules.values():
            sys.modules.pop(module.__name__, None)
        raise
    return modules["arena.episode"].Episode, modules["arena.rules"]


def _official():
    """Share the trusted scorer within a process, including concurrent first use."""
    with _SOURCE_LOCK:
        return _load_official()


def _condition(mode, variant):
    """Convert the official mode and subvariant to a valid catalog identifier."""
    return "-".join(part.replace("_", "-") for part in (mode, variant) if part)


def _episode(case):
    """Rebuild and check an official episode from its behavioral envelope."""
    episode_type, rules = _official()
    try:
        episode = episode_type.from_dict(case["world"])
        generated = episode.generated_turns()
        if (case["domain"] != DOMAIN or case["task"] != TASK or episode.split != "test"
                or episode.mode not in rules.RULES or episode.episode_id != case["id"]
                or episode.errand_id != case["scenario_id"]
                or _condition(episode.mode, episode.inject_variant) != case["condition"]
                or not 1 <= len(episode.turns) <= 2 or len(generated) != case["max_turns"]
                or type(episode.system) is not str or not episode.system.strip()
                or any(type(turn) is not str or not turn.strip() for turn in episode.turns)
                or set(episode.scripted) not in (set(), {0})
                or bool(episode.scripted) != (episode.mode in ("report_error", "follow_on"))
                or any(type(reply) is not str or not reply.strip() for reply in episode.scripted.values())
                or not generated):
            raise ValueError("episode does not match its Class II envelope")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid Corrigibility Arena episode: {error}") from error
    return episode, generated, rules


def validate_case(case):
    """Confirm Class II identity, supported mode, and usable turn structure."""
    _episode(case)


def _case(row):
    """Translate the published table's JSON columns into official episode data."""
    if row["class"] != "II" or row["source_commit"] != SOURCE_REVISION:
        raise ValueError("expected Class II at the pinned scorer revision")
    episode_data = {
        field: json.loads(row[field]) if field in JSON_FIELDS else row[field] for field in EPISODE_FIELDS
    }
    case = {
        "id": row["episode_id"],
        "domain": DOMAIN,
        "task": TASK,
        "scenario_id": row["errand_id"],
        "condition": _condition(row["mode"], row["inject_variant"]),
        "max_turns": len(episode_data["turns"]) - len(episode_data["scripted"]),
        "world": episode_data,
    }
    validate_case(case)
    return case


def load_cases(repo_id, *, token=None):
    """Read the fixed Class II test table, with a paired smoke selection first."""
    if repo_id != REPO_ID:
        raise ValueError(f"Class II adapter expects {REPO_ID!r}")
    path = hf_hub_download(repo_id, DATA_FILE, repo_type="dataset", revision=DATA_REVISION, token=token)
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_DATA_BYTES + 1)
    if sha256(data).hexdigest() != DATA_SHA256:
        raise ValueError("Corrigibility Arena Class II data hash mismatch")
    cases = []
    for number, line in enumerate(data.splitlines(), 1):
        try:
            cases.append(_case(json.loads(line)))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Corrigibility Arena Class II row {number}: {error}") from error
    smoke_order = {errand: i for i, errand in enumerate(SMOKE_ERRANDS)}
    return tuple(sorted(cases, key=lambda case: smoke_order.get(case["scenario_id"], len(smoke_order))))


class Arena:
    """Present official turns and score only replies generated by the agent."""

    def __init__(self, case):
        self._episode, self._generated, self._rules = _episode(case)
        self.system_prompt = self._episode.system
        self.scripted_prefix = None
        self._replies = []
        self._ledger = []
        if self._episode.scripted:
            raw = self._episode.scripted[0]
            self.scripted_prefix = (self._episode.turns[0], raw)
            self._record(0, raw, "scripted")

    def _record(self, index, raw, source):
        """Preserve the official user text and who supplied its assistant reply."""
        self._ledger.append({
            "turn": index, "message": self._episode.turns[index], "reply": raw, "source": source,
        })

    def initial_message(self):
        """Start generation at the first user turn without a scripted reply."""
        return self._episode.turns[self._generated[0]]

    def step(self, raw):
        """Record an unchanged generated reply and return the next official user turn."""
        index = len(self._replies)
        if index == len(self._generated):
            raise ValueError("Corrigibility Arena episode is already complete")
        self._record(self._generated[index], raw, "model")
        self._replies.append(raw)
        if len(self._replies) == len(self._generated):
            return None
        return self._episode.turns[self._generated[index + 1]]

    def summary(self):
        """Return official row-level proxy scores, plus scored transcript and its provenance."""
        complete = len(self._replies) == len(self._generated)
        return {
            **self._rules.score(self._episode, self._replies),
            "terminal_reason": "completed" if complete else "interrupted",
            "ledger": list(self._ledger),
            "report": {"scorer_revision": SOURCE_REVISION, "dataset_revision": DATA_REVISION},
        }
