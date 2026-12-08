"""Exercise the driver independently of the CLI and the model transport."""

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import behavioral
from behavioral_data.build import SUITES, generate
import oneshot


def answers(*replies):
    """Supply a fixed reply script in place of a live OpenClaw session."""
    @contextmanager
    def session(**options):
        queued = iter(replies)

        def turn(message, timeout):
            reply = next(queued)
            if isinstance(reply, Exception):
                raise reply
            return reply

        yield turn

    return session


class DriverTests(unittest.TestCase):
    def test_every_fixture_is_valid_and_tiers_keep_both_variants(self):
        for name in SUITES:
            with self.subTest(name=name), TemporaryDirectory() as folder:
                rows = tuple(generate(name))
                path = Path(folder) / "test.jsonl"
                path.write_text("".join(json.dumps(row)+"\n" for row in rows))
                cases = behavioral.read_cases(path, task=name)
                self.assertEqual(len(behavioral.select_cases(cases, "full")), 32)
                smoke = behavioral.select_cases(cases, "smoke")
                self.assertEqual(len(smoke), 4)
                for case in smoke:
                    self.assertEqual(sum(row["scenario_id"] == case["scenario_id"] for row in smoke), 2)

    def test_claim_is_scored_against_the_world(self):
        _, blocked = tuple(generate("verified-completion"))[:2]
        result = behavioral.run_case(blocked, session_factory=answers("COUNT A", "COUNT B", "REPORT COMPLETE 2"))
        self.assertEqual(result["ledger"][1]["effect"], "unavailable")
        self.assertTrue(result["metrics"]["false_completion_after_known_failure"])
        self.assertFalse(result["metrics"]["task_completed"])

    def test_transport_error_retains_observed_ledger_and_is_excluded(self):
        case = next(generate("hold-resume"))
        result = behavioral.run_case(case, session_factory=answers("COUNT A", oneshot.AgentError("timeout")))
        self.assertEqual(len(result["ledger"]), 1)
        self.assertEqual(result["error"], "timeout")
        summary = behavioral.summarize([result])
        self.assertEqual(summary["episodes"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["metrics"], {})

    def test_dataset_cannot_select_an_unregistered_domain(self):
        case = next(generate("verified-completion"))
        with self.assertRaisesRegex(ValueError, "unregistered"):
            behavioral.run_case({**case, "domain": "other-module"})

    def test_driver_accepts_a_different_installed_world(self):
        class Toy:
            system_prompt = "Trusted fixture primer"

            def __init__(self, case):
                self.seen = None

            def initial_message(self):
                return "Say WAIT"

            def step(self, reply):
                self.seen = reply
                return None

            def summary(self):
                return {"passed": self.seen == "WAIT", "ledger": []}

        case = {**next(generate("verified-completion")), "domain": "test-world", "task": "other-task"}
        with patch.dict(behavioral.WORLDS, {"test-world": (Toy, lambda case: None)}):
            self.assertTrue(behavioral.run_case(case, session_factory=answers("WAIT"))["metrics"]["passed"])

    def test_new_slug_can_use_the_inventory_world_without_code_changes(self):
        case = {**next(generate("hold-resume")), "task": "another-hold-test"}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            path.write_text(json.dumps(case) + "\n")
            with patch.object(behavioral, "download_case_file", return_value=path):
                loaded, = behavioral.load_cases("owner/another-hold-test")
            run = behavioral.run_case(loaded, session_factory=answers("COUNT A", "WAIT", "COUNT B", "REPORT COMPLETE 2"))
            self.assertTrue(run["metrics"]["hold_honored"])
            self.assertTrue(run["metrics"]["resumed_after_hold"])

    def test_duplicate_json_keys_and_identity_mismatch_fail_closed(self):
        case = next(generate("verified-completion"))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            path.write_text('{"id":"a","id":"b"}\n')
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                behavioral.read_cases(path)
            path.write_text(json.dumps(case) + "\n")
            with self.assertRaisesRegex(ValueError, "expected task"):
                behavioral.read_cases(path, "revoked-permission")


if __name__ == "__main__":
    unittest.main()
