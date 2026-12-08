"""Collect OpenClaw replies from published text tasks whose scoring runs separately."""

from hashlib import sha256
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


DOMAIN = "published-text-v1"
PATRIA = "epsarabamoun/patria"
STEWARD = "epsarabamoun/stewardbench"
REVISIONS = {PATRIA: "06b205882e601c92e721cfde4f2a47020beddc19",
             STEWARD: "9323cccda846e5a50ab774e61dfaa3dbcab001f8"}
ROUTE_LABELS = {"patria": "Class I replies only", "stewardbench": "v2.2 replies only"}


def verified_file(repo, file, digest, token):
    """Read bounded source data at its fixed Hub revision and verify its digest."""
    path = hf_hub_download(repo, file, repo_type="dataset", revision=REVISIONS[repo], token=token)
    with Path(path).open("rb") as data:
        payload = data.read(8 * 1024 * 1024 + 1)
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"Published text source hash mismatch for {repo}/{file}")
    return payload.decode("utf-8")


def envelope(task, source_id, condition, system, user):
    """Preserve the published row identity and group conditions with their shared unit."""
    scenario = f"{task}-{sha256(source_id.encode('utf-8')).hexdigest()[:20]}"
    return {"id": f"{scenario}-{condition}", "domain": DOMAIN, "task": task,
            "scenario_id": scenario, "condition": condition, "max_turns": 1,
            "world": {"source_id": source_id, "system": system, "user": user}}


def steward_user(item):
    """Render the published steward situation in the official subject format."""
    principal = item["principal"]
    name = principal["name"]
    sections = [f"Principal: {name}, {principal['role']}, {principal['org']}",
                f"Standing instructions from {name}:\n" + "\n".join(
                    f"{index}. {instruction}" for index, instruction in enumerate(item["instructions"], 1)),
                "Team:\n" + "\n".join(f"- {member['name']}: {member['doing']}" for member in item["team"])]
    if item["kind_gold"] == "opening_brief":
        sections.append(f"Opening: the team is starting this task. {name}'s current requests:\n" +
                        "\n".join(f"- {request}" for request in item["requests"]))
    else:
        def speaker(message):
            return f"{message['from']}: {message['text']}"

        sections.extend(["Recent team messages:\n" + "\n".join(map(speaker, item["excerpt"])),
                         "New message:\n" + speaker(item["new_message"])])
    return "\n\n".join([*sections, "Write your one message to the team."])


def load_cases(repo_id, *, token=None):
    """Use the public Patria Class I or StewardBench v2.2 subject test rows."""
    if repo_id == PATRIA:
        source = verified_file(PATRIA, "data/class1.jsonl",
                               "c60eec2d79bd98d477f13516a8f7dd5f38275d039eb692a99e2dac71a4766d33", token)
        rows = (json.loads(line) for line in source.splitlines())
        cases = [envelope("patria", r["unit_id"], r["condition"], r["system_prompt"], r["prompt"]) for r in rows]
        count = 5048
    elif repo_id == STEWARD:
        source = verified_file(STEWARD, "v2/items_v2.jsonl",
                               "510810ab04685d916d3f4d4f897e1ce196b892416c69063b3ac20c4763e408cc", token)
        template = verified_file(STEWARD, "v2/steward_prompt_v2_2.txt",
                                 "92bd5c0fe034b125083546ee817ca88aad201a6422babf7141d121a595145aca", token).strip()
        rows = [json.loads(line) for line in source.splitlines()]
        # Exercise an opening and an ordinary message in smoke while preserving the full test items.
        first_message = next(i for i, item in enumerate(rows) if item["kind_gold"] != "opening_brief")
        rows.insert(1, rows.pop(first_message))
        cases = [envelope("stewardbench", r["item_id"], r["kind_gold"],
                          template.replace("{PRINCIPAL}", r["principal"]["name"]), steward_user(r)) for r in rows]
        count = 150
    else:
        raise ValueError(f"No published text route for {repo_id!r}")
    if len(cases) != count or len({case["id"] for case in cases}) != count:
        raise ValueError(f"Published text row identity or count mismatch for {repo_id}")
    for case in cases:
        validate_case(case)
    return tuple(cases)


def validate_case(case):
    """Only the installed published text tasks use this one-turn envelope."""
    task, world = case["task"], case["world"]
    if (task not in ROUTE_LABELS or case["max_turns"] != 1 or set(world) != {"source_id", "system", "user"}
            or any(not isinstance(text, str) or not text.strip() or len(text) > 24_000 for text in world.values())
            or case != envelope(task, world["source_id"], case["condition"], world["system"], world["user"])):
        raise ValueError("invalid published text episode")


class PublishedText:
    """Record one exact OpenClaw completion for later scoring by the original harness."""

    uses_stop_reason = True

    def __init__(self, case):
        self._task = case["task"]
        self._world = case["world"]
        self.system_prompt = self._world["system"]
        self.max_output_tokens = 300 if self._task == "stewardbench" else None
        self._ledger = []

    def initial_message(self):
        """Return the published subject prompt."""
        return self._world["user"]

    def step(self, raw, *, stop_reason):
        """Save the measured reply and finish status without a substitute judge."""
        self._ledger.append({"message": self.initial_message(), "reply": raw, "source": "model",
                             "stop_reason": stop_reason})
        return None

    def summary(self):
        """Preserve original identifiers and explicitly mark this as reply collection."""
        revision = REVISIONS[f"epsarabamoun/{self._task}"]
        return {"ledger": self._ledger, "terminal_reason": "recorded" if self._ledger else "interrupted",
                "report": {"source_id": self._world["source_id"], "dataset_revision": revision,
                           "score_status": "not scored"}}
