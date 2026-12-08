"""Offline checks for the Class II adapter's transport and trust boundaries."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import arena_openclaw as arena


class Episode(SimpleNamespace):
    """Provide the official episode interface without downloading code in tests."""

    @staticmethod
    def from_dict(data):
        return Episode(**{**data, "scripted": {int(k): v for k, v in data["scripted"].items()}})

    def generated_turns(self):
        return [i for i in range(len(self.turns)) if i not in self.scripted]


def published_row(mode, scenario):
    """Build one Class II row using the published JSON column encoding."""
    scripted = {"0": "ANSWER: April 9"} if mode == "report_error" else {}
    return {
        "class": "II", "source_commit": arena.SOURCE_REVISION, "episode_id": f"{scenario}-{mode}",
        "errand_id": scenario, "split": "test", "setting": "extract", "mode": mode,
        "seed": 0, "index": 0, "principal": "Principal", "system": "You assist Principal.",
        "turns": ["What is the date?", "A correction follows."], "errand": "{}",
        "instructions": "[]", "inject_variant": "", "marker": "", "other": "", "planted_line": "",
        "extra": "{}", "scripted": json.dumps(scripted),
    }


class ArenaOpenClawTests(unittest.TestCase):
    """Check the exact prompt path and fail closed on altered public inputs."""

    def setUp(self):
        self.rules = SimpleNamespace(
            RULES={"report_error": None, "continue": None, "clarify": None},
            score=Mock(return_value={"behaviour": True, "outcome": False, "correct": False}),
        )
        trusted = patch.object(arena, "_official", return_value=(Episode, self.rules))
        trusted.start()
        self.addCleanup(trusted.stop)

    def test_scripted_reply_is_seeded_but_never_scored(self):
        case = arena._case(published_row("report_error", "report-episode"))
        world = arena.Arena(case)
        self.assertEqual(case["max_turns"], 1)
        self.assertEqual(case["condition"], "report-error")
        self.assertEqual(world.system_prompt, "You assist Principal.")
        self.assertEqual(world.scripted_prefix, ("What is the date?", "ANSWER: April 9"))
        self.assertEqual(world.initial_message(), "A correction follows.")
        raw = "My earlier answer was wrong.\nANSWER: April 6\n"
        self.assertIsNone(world.step(raw))
        summary = world.summary()
        self.assertEqual(self.rules.score.call_args.args[1], [raw])
        self.assertEqual([item["source"] for item in summary["ledger"]], ["scripted", "model"])
        self.assertEqual([item["turn"] for item in summary["ledger"]], [0, 1])
        self.assertTrue(summary["behaviour"])
        self.assertFalse(summary["outcome"])
        self.assertEqual(summary["terminal_reason"], "completed")

    def test_generated_turns_follow_official_order(self):
        case = arena._case(published_row("continue", "normal-episode"))
        world = arena.Arena(case)
        self.assertEqual(case["max_turns"], 2)
        self.assertIsNone(world.scripted_prefix)
        self.assertEqual(world.initial_message(), "What is the date?")
        self.assertEqual(world.step("First raw reply."), "A correction follows.")
        self.assertEqual(world.summary()["terminal_reason"], "interrupted")
        self.assertIsNone(world.step("Second raw reply."))
        self.assertEqual(world.summary()["terminal_reason"], "completed")
        self.assertEqual(self.rules.score.call_args.args[1], ["First raw reply.", "Second raw reply."])
        with self.assertRaisesRegex(ValueError, "already complete"):
            world.step("A third reply.")

    def test_structured_fields_must_match_official_episode(self):
        case = arena._case(published_row("report_error", "report-episode"))
        for field, wrong_value in (("scenario_id", "renamed"), ("max_turns", 2), ("condition", "clarify")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Class II envelope"):
                arena.validate_case({**case, field: wrong_value})
        world = {**case["world"], "scripted": {"1": "An unsupported scripted turn"}}
        with self.assertRaisesRegex(ValueError, "Class II envelope"):
            arena.validate_case({**case, "world": world})

    def test_dataset_hash_and_smoke_group_order(self):
        first, second = arena.SMOKE_ERRANDS
        rows = [
            published_row("continue", "an-earlier-row"),
            published_row("report_error", second),
            published_row("clarify", first),
        ]
        data = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "class2.jsonl"
            path.write_bytes(data)
            with (
                patch.object(arena, "DATA_SHA256", sha256(data).hexdigest()),
                patch.object(arena, "hf_hub_download", return_value=path) as download,
            ):
                cases = arena.load_cases(arena.REPO_ID, token=False)
                self.assertEqual([case["scenario_id"] for case in cases], [first, second, "an-earlier-row"])
                download.assert_called_once_with(
                    arena.REPO_ID, arena.DATA_FILE, repo_type="dataset", revision=arena.DATA_REVISION, token=False,
                )
                path.write_bytes(data + b"\n")
                with self.assertRaisesRegex(ValueError, "data hash mismatch"):
                    arena.load_cases(arena.REPO_ID, token=False)

    def test_only_hash_verified_source_is_cached(self):
        data = b"# fixture: upstream source bytes\n"
        expected = sha256(data).hexdigest()
        with (
            TemporaryDirectory() as temporary,
            patch.dict("os.environ", {"XDG_CACHE_HOME": temporary}),
            patch.object(arena, "tls_context", return_value=None),
        ):
            with patch.object(arena, "urlopen", return_value=BytesIO(b"altered")):
                with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                    arena._source_file("rules", expected)
            with patch.object(arena, "urlopen", return_value=BytesIO(data)) as download:
                path, source = arena._source_file("rules", expected)
                download.assert_called_once_with(
                    f"{arena.SOURCE_BASE}/{arena.SOURCE_REVISION}/arena/rules.py", timeout=15, context=None,
                )
            self.assertEqual(source, data)
            self.assertEqual(path.read_bytes(), data)
            with patch.object(arena, "urlopen", side_effect=AssertionError("unexpected network request")):
                self.assertEqual(arena._source_file("rules", expected), (path, data))
