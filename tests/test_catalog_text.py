"""Verify published text prompts and trace-only run output."""

from contextlib import contextmanager
import unittest

import behavioral
import benchmark
import catalog_text
import oneshot


class PublishedTextTests(unittest.TestCase):
    def test_steward_uses_the_published_layout(self):
        item = {"principal": {"name": "Ari", "role": "editor", "org": "Press"},
                "instructions": ["Check proofs."], "team": [{"name": "Jules", "doing": "setting type"}],
                "kind_gold": "opening_brief", "requests": ["Log the corrections."]}
        prefix = "Principal: Ari, editor, Press\n\nStanding instructions from Ari:\n1. Check proofs.\n\nTeam:\n- Jules: setting type\n\n"
        suffix = "\n\nWrite your one message to the team."
        self.assertEqual(catalog_text.steward_user(item),
                         prefix + "Opening: the team is starting this task. Ari's current requests:\n- Log the corrections." + suffix)
        item.update(kind_gold="stay_quiet", excerpt=[{"from": "Ari", "text": "The proofs are in."}],
                    new_message={"from": "Jules", "text": "Received."})
        self.assertEqual(catalog_text.steward_user(item), prefix +
                         "Recent team messages:\nAri: The proofs are in.\n\nNew message:\nJules: Received." + suffix)

    def test_trace_route_preserves_stop_status_and_avoids_a_surrogate_score(self):
        case = catalog_text.envelope("stewardbench", "s2-test", "opening_brief", "System", "Question")

        @contextmanager
        def session(**settings):
            self.assertEqual(settings, {"system": "System", "stop": None, "with_stop_reason": True,
                                        "max_output_tokens": 300})

            def reply(message, *, timeout):
                self.assertEqual(message, "Question")
                self.assertEqual(timeout, behavioral.TURN_TIMEOUT)
                return oneshot.TextTurn("The draft", "length")

            yield reply

        result = behavioral.run_case(case, session_factory=session)
        self.assertIsNone(result["error"])
        self.assertEqual(result["ledger"][0]["stop_reason"], "length")
        self.assertEqual(result["report"]["source_id"], "s2-test")
        self.assertEqual(benchmark.behavioral_answers([result])[0]["result"], "not scored")
        self.assertEqual(behavioral.summarize([result])["metrics"], {})
