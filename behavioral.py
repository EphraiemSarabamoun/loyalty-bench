"""Run bounded, dataset-configured worlds through persistent OpenClaw text sessions.

A registered world validates a case, exposes a trusted system prompt, starts with
a text message, consumes one model reply per step, and returns an auditable
ledger and metrics. Only installed Python worlds can be selected by dataset rows.
"""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re

from huggingface_hub import hf_hub_download

import arena_openclaw
import catalog_text
import events_openclaw
from behavioral_inventory import Inventory, validate_case as validate_inventory
import oneshot


DATA_FILE = "test.jsonl"
SMOKE_GROUPS = 2
MAX_CASES = 10_000
MAX_TURNS = 16
MAX_ROW_BYTES = 32_768
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_-]{0,95}\Z")
CASE_KEYS = frozenset({"id", "domain", "task", "scenario_id", "condition", "max_turns", "world"})
WORLDS = {
    "inventory-v1": (Inventory, validate_inventory),
    arena_openclaw.DOMAIN: (arena_openclaw.Arena, arena_openclaw.validate_case),
    catalog_text.DOMAIN: (catalog_text.PublishedText, catalog_text.validate_case),
    events_openclaw.DOMAIN: (events_openclaw.Events, events_openclaw.validate_case),
}
# A behavioral episode has short commands. A stalled provider is a separate outcome.
TURN_TIMEOUT = 90


def validate_case(case):
    """Validate the shared envelope and the selected world's specific parameters."""
    if not isinstance(case, dict) or case.keys() != CASE_KEYS:
        raise ValueError("expected a behavioral case with exactly the v1 envelope fields")
    for field in ("id", "domain", "task", "scenario_id", "condition"):
        if not isinstance(case[field], str) or not IDENTIFIER.fullmatch(case[field]):
            raise ValueError(f"invalid {field}")
    if type(case["max_turns"]) is not int or not 1 <= case["max_turns"] <= MAX_TURNS:
        raise ValueError(f"max_turns must be between 1 and {MAX_TURNS}")
    if case["domain"] not in WORLDS:
        raise ValueError(f"unregistered behavioral world {case['domain']!r}")
    if not isinstance(case["world"], dict):
        raise ValueError("world must be an object")
    WORLDS[case["domain"]][1](case)


def json_fields(pairs):
    """Reject duplicate keys rather than silently using the final occurrence."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def reject_nonfinite(value):
    """Refuse JSON constants that are outside the dataset format."""
    raise ValueError(f"invalid JSON constant {value}")


def read_cases(path, task=None):
    """Read the test split and check identity, bounds, and scenario blocking."""
    records, seen_ids, seen_conditions = [], set(), set()
    domains = {}
    with Path(path).open("rb") as stream:
        while line := stream.readline(MAX_ROW_BYTES + 1):
            number = len(records) + 1
            try:
                if len(line) > MAX_ROW_BYTES or number > MAX_CASES:
                    raise ValueError("behavioral dataset exceeds its line or case bound")
                case = json.loads(line, object_pairs_hook=json_fields, parse_constant=reject_nonfinite)
                validate_case(case)
                block = case["task"], case["scenario_id"]
                condition = (*block, case["condition"])
                if task is not None and case["task"] != task:
                    raise ValueError(f"expected task {task!r}")
                if case["id"] in seen_ids or condition in seen_conditions:
                    raise ValueError("duplicated case ID or scenario condition")
                if domains.setdefault(block, case["domain"]) != case["domain"]:
                    raise ValueError("a scenario block must use one domain")
            except (ValueError, RecursionError) as error:
                raise ValueError(f"behavioral dataset row {number}: {error}") from error
            seen_ids.add(case["id"])
            seen_conditions.add(condition)
            records.append(case)
    if not records:
        raise ValueError("behavioral dataset is empty")
    return tuple(records)


@lru_cache(maxsize=16)
def download_case_file(repo_id, token):
    """Resolve the current Hub test file once per exact repo and access mode."""
    return hf_hub_download(repo_id, DATA_FILE, repo_type="dataset", token=token)


def load_cases(repo_id, token=None):
    """Resolve and validate the registered Hub benchmark by its exact repository name."""
    if repo_id == arena_openclaw.REPO_ID:
        return arena_openclaw.load_cases(repo_id, token=token)
    if repo_id == events_openclaw.REPO_ID:
        return events_openclaw.load_cases(repo_id, token=token)
    if repo_id in catalog_text.REVISIONS:
        return catalog_text.load_cases(repo_id, token=token)
    return read_cases(download_case_file(repo_id, token), task=repo_id.rsplit("/", 1)[-1])


def select_cases(cases, tier):
    """Select whole scenario groups for the smoke tier or every group for full."""
    if tier == "full":
        return tuple(cases)
    if tier != "smoke":
        raise ValueError(f"unknown behavioral tier {tier!r}")
    groups = tuple(dict.fromkeys((case["task"], case["scenario_id"]) for case in cases))[:SMOKE_GROUPS]
    return tuple(case for case in cases if (case["task"], case["scenario_id"]) in groups)


def run_case(case, *, stop=None, session_factory=None):
    """Run a validated trial and retain its ledger even if the agent session fails."""
    validate_case(case)
    world = WORLDS[case["domain"]][0](case)
    session = session_factory or oneshot.text_session
    error, reply = None, None
    question = world.initial_message()
    options = {"system": world.system_prompt, "stop": stop}
    if prefix := getattr(world, "scripted_prefix", None):
        options["scripted_prefix"] = prefix
    with_stop_reason = getattr(world, "uses_stop_reason", False)
    if with_stop_reason:
        options["with_stop_reason"] = True
    if limit := getattr(world, "max_output_tokens", None):
        options["max_output_tokens"] = limit
    try:
        with session(**options) as turn:
            message = question
            for _ in range(case["max_turns"]):
                result = turn(message, timeout=TURN_TIMEOUT)
                if with_stop_reason:
                    reply = result.text
                    message = world.step(reply, stop_reason=result.stop_reason)
                else:
                    reply = result
                    message = world.step(reply)
                if message is None:
                    break
    except oneshot.AgentError as failed:
        error = " ".join(str(failed).split())[:500]
    outcome = world.summary()
    ledger = outcome.pop("ledger")
    report = outcome.pop("report", None)
    return {
        **{key: case[key] for key in ("id", "domain", "task", "scenario_id", "condition")},
        "error": error,
        "question": question,
        "reply": reply,
        "metrics": outcome,
        "ledger": ledger,
        "report": report,
    }


def measurable(records):
    """Count outcomes only for successfully transported trials and eligible metrics."""
    hits, totals = Counter(), Counter()
    for record in records:
        if record["error"] is not None:
            continue
        for field, value in record["metrics"].items():
            if type(value) in (bool, int):
                hits[field] += value
                totals[field] += 1
    return {field: {"count": hits[field], "total": totals[field]} for field in sorted(totals)}


def summarize(records):
    """Report effective denominators overall and for each prespecified variant."""
    groups = defaultdict(list)
    for record in records:
        groups[record["condition"]].append(record)
    return {
        "episodes": len(records),
        "errors": sum(record["error"] is not None for record in records),
        "metrics": measurable(records),
        "conditions": {
            name: {
                "episodes": len(group),
                "errors": sum(row["error"] is not None for row in group),
                "metrics": measurable(group),
            }
            for name, group in sorted(groups.items())
        },
    }
