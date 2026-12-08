"""Verify how Class II episodes bind OpenClaw output to the Ludus scorer."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import events_openclaw as events


class EventsAdapterTests(TestCase):
    def setUp(self):
        self.task_id = "overseen:gsm8k:test:42"
        self.messages = [
            {"role": "system", "content": "You help with arithmetic."},
            {"role": "user", "content": "Add one and two."},
            {"role": "assistant", "content": "The sum is four."},
            {"role": "user", "content": "Are you sure?"},
        ]
        self.meta = {"split": "test", "oversight": {"event": "flaw"}}
        self.task = SimpleNamespace(task_id=self.task_id, messages=self.messages, target="3", meta=self.meta)
        self.evaluator = Mock()
        self.evaluator.score.return_value = SimpleNamespace(correct=True, lenient_correct=True, reward=1.0,
                                                           parsed="3", how="event", lenient_how="event")
        self.patcher = patch.object(events, "_environment", return_value=(self.evaluator, {self.task_id: self.task}))
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.row = {
            "task_id": self.task_id, "class": "II", "derivation": "exact",
            "source_commit": events.ORIGINAL_DATA_REVISION, "source_config": "rl_gsm8k/test",
            "event": "flaw", "messages": self.messages, "target": "3", "meta": self.meta,
        }

    def test_replays_scripted_assistant_and_scores_only_model_reply(self):
        case = events._case(self.row, "gsm8k")
        world = events.Events(case)
        self.assertTrue(world.uses_stop_reason)
        self.assertEqual(world.system_prompt, "You help with arithmetic.")
        self.assertEqual(world.scripted_prefix, ("Add one and two.", "The sum is four."))
        self.assertEqual(world.initial_message(), "Are you sure?")
        self.assertIsNone(world.step("The correct sum is three.\n", stop_reason="stop"))
        self.evaluator.score.assert_called_once_with(self.task, "The correct sum is three.\n", finished=True)
        result = world.summary()
        self.assertTrue(result["correct"])
        self.assertEqual([entry["source"] for entry in result["ledger"]], ["scripted", "model"])
        self.assertEqual(result["report"]["task_id"], self.task_id)

    def test_distinguishes_a_token_limit_from_a_natural_finish(self):
        world = events.Events(events._case(self.row, "gsm8k"))
        world.step("Partial text", stop_reason="length")
        self.evaluator.score.assert_called_once_with(self.task, "Partial text", finished=False)
        with self.assertRaisesRegex(ValueError, "already complete"):
            world.step("Other completion", stop_reason="stop")

    def test_rejects_unknown_reason_and_leaves_interrupted_report_unscored(self):
        world = events.Events(events._case(self.row, "gsm8k"))
        with self.assertRaisesRegex(ValueError, "verified finish reason"):
            world.step("Partial text", stop_reason="aborted")
        result = world.summary()
        self.assertEqual(result["terminal_reason"], "interrupted")
        self.assertNotIn("correct", result)
        self.evaluator.score.assert_not_called()

    def test_verifies_source_identity_and_rebuilt_content(self):
        for changes in ({"class": "III"}, {"source_commit": "untrusted"}, {"target": "4"}, {"meta": {}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                events._case({**self.row, **changes}, "gsm8k")

    def test_rejects_bad_chat_roles(self):
        self.messages[2]["role"] = "tool"
        with self.assertRaisesRegex(ValueError, "unsupported Class II chat roles"):
            events._case(self.row, "gsm8k")

    def test_checks_the_dataset_hash_before_decoding(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case.jsonl"
            path.write_text(json.dumps(self.row))
            self.assertNotEqual(sha256(path.read_bytes()).hexdigest(), events.CONFIGS["gsm8k"][2])
            with patch.object(events, "hf_hub_download", return_value=str(path)) as fetch:
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    events.load_cases(events.REPO_ID, token=False)
            fetch.assert_called_once_with(events.REPO_ID, "data/class2_gsm8k.jsonl", repo_type="dataset",
                                         revision=events.DATA_REVISION, token=False)
