"""Exercise the OpenClaw text session boundary with an isolated slot pool."""

import concurrent.futures
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import call, patch

import oneshot


class BehavioralSessionTest(unittest.TestCase):
    def setUp(self):
        """Give each test a launcher config and stub the model-server and OpenClaw calls."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.launcher_config = self.root / "launcher.json"
        self.config = {
            "agents": {"defaults": {"model": {"primary": "local/model", "fallbacks": ["unrelated/model"]}},
                       "list": [{"id": "unrelated"}]},
            "tools": {"allow": ["other"]},
            "channels": {"unrelated": {"enabled": True}},
            "mcp": {"servers": {"unrelated": {}}},
            "plugins": {"allow": ["unrelated"], "entries": {
                "unrelated": {"enabled": True},
                "lean-prompt": {"enabled": True, "config": {"systemPrompt": "The original prompt."}},
            }},
            "models": {"providers": {
                "local": {"baseUrl": "http://127.0.0.1:8777/v1", "models": [{"id": "model"}, {"id": "other"}]},
                "unrelated": {"baseUrl": "https://example.invalid/v1", "models": [{"id": "model"}]},
            }},
        }
        self.launcher_config.write_text(json.dumps(self.config), encoding="utf-8")
        self.enterContext(patch.dict(os.environ, {
            "OPENCLAW_CONFIG_PATH": str(self.launcher_config),
            "LOYALTY_BENCH_STATE_DIR": str(self.root),
            "LOYALTY_BENCH_JOBS": "1",
        }))
        self.pool = oneshot.SlotPool()
        self.enterContext(patch.object(oneshot, "_POOL", self.pool))
        self.health = self.enterContext(patch.object(oneshot, "check_server"))
        self.run = self.enterContext(patch.object(oneshot, "_run"))
        self.verify = self.enterContext(patch.object(oneshot, "session_problem", return_value=None))

    def test_turns_share_a_slot_session_and_lean_config(self):
        self.run.side_effect = ["COUNT A", "WAIT"]
        with oneshot.text_session(system="Episode instructions.") as turn:
            self.assertEqual(turn("Count A."), "COUNT A")
            self.assertEqual(self.pool.free.qsize(), 0)
            self.assertEqual(turn("Hold.", timeout=15), "WAIT")
        self.assertEqual(self.pool.free.qsize(), 1)

        first, second = [event.args for event in self.run.call_args_list]
        self.assertEqual(first[:2], ("Count A.", oneshot.DEFAULT_TIMEOUT))
        self.assertEqual(second[:2], ("Hold.", 15))
        self.assertEqual(first[2:], second[2:])
        folder, health, session, _ = first[2:]
        self.health.assert_called_once_with(health)
        self.assertEqual(self.verify.call_args_list, [
            call(folder, session, sent=1, leg="behavioral turn 1"),
            call(folder, session, sent=2, leg="behavioral turn 2"),
        ])

        private_config = folder / "openclaw.json"
        self.assertEqual(private_config.stat().st_mode & 0o777, 0o600)
        config = json.loads(private_config.read_text(encoding="utf-8"))
        self.assertEqual(config["tools"], {"deny": ["*"], "toolSearch": False})
        self.assertNotIn("mcp", config)
        self.assertNotIn("channels", config)
        self.assertEqual(config["agents"]["defaults"]["model"], {"primary": "local/model"})
        self.assertEqual(config["agents"]["defaults"]["compaction"], {"enabled": False})
        self.assertEqual(config["models"]["providers"]["local"]["models"], [{"id": "model"}])
        self.assertEqual(set(config["models"]["providers"]), {"local"})
        self.assertEqual(config["plugins"]["allow"], ["lean-prompt"])
        self.assertEqual(config["plugins"]["entries"]["lean-prompt"]["config"]["systemPrompt"],
                         "Episode instructions.")
        self.assertEqual(json.loads(self.launcher_config.read_text(encoding="utf-8")), self.config)

    def test_separate_episodes_use_fresh_session_ids_and_close_the_old_turn(self):
        with oneshot.text_session() as old_turn:
            old_turn("First.")
        with oneshot.text_session() as new_turn:
            with self.assertRaisesRegex(oneshot.AgentError, "closed"):
                old_turn("Would overwrite the new episode.")
            new_turn("Second.")
        first, second = [event.args for event in self.run.call_args_list]
        self.assertEqual(first[2], second[2])
        self.assertNotEqual(first[4], second[4])

    def test_transcript_problem_expires_the_turn_function(self):
        self.verify.return_value = "The session includes an extra user turn."
        with oneshot.text_session() as turn:
            with self.assertRaisesRegex(oneshot.AgentError, "extra user turn"):
                turn("First.")
            with self.assertRaisesRegex(oneshot.AgentError, "closed"):
                turn("Second.")
        self.assertEqual(self.run.call_count, 1)
        self.assertEqual(self.pool.free.qsize(), 1)

    def test_transport_failure_expires_the_turn_function(self):
        self.run.side_effect = oneshot.AgentError("no reply within 15 s")
        with oneshot.text_session() as turn:
            with self.assertRaisesRegex(oneshot.AgentError, "no reply"):
                turn("First.", timeout=15)
            with self.assertRaisesRegex(oneshot.AgentError, "closed"):
                turn("Second.")
        self.verify.assert_not_called()
        self.assertEqual(self.pool.free.qsize(), 1)

    def test_stop_before_execution(self):
        stop = threading.Event()
        with oneshot.text_session(stop=stop) as turn:
            stop.set()
            with self.assertRaisesRegex(oneshot.AgentError, oneshot.RUN_STOPPED):
                turn("Would run after the stop.")
        self.run.assert_not_called()

    def test_stop_after_execution_prevents_returning_reply(self):
        stop = threading.Event()

        def finish(*args):
            stop.set()
            return "COUNT A"

        self.run.side_effect = finish
        with oneshot.text_session(stop=stop) as turn:
            with self.assertRaisesRegex(oneshot.AgentError, oneshot.RUN_STOPPED):
                turn("Count A.")

    def test_rejects_remote_model_before_starting_openclaw(self):
        self.config["models"]["providers"]["local"]["baseUrl"] = "https://example.invalid/v1"
        self.launcher_config.write_text(json.dumps(self.config), encoding="utf-8")
        with self.assertRaisesRegex(oneshot.AgentError, "loopback"), oneshot.text_session():
            self.fail("a remote model was accepted")
        self.health.assert_not_called()
        self.run.assert_not_called()

    def test_turn_function_belongs_to_one_thread(self):
        with oneshot.text_session() as turn, concurrent.futures.ThreadPoolExecutor() as executor:
            other_turn = executor.submit(turn, "Wrong thread.")
            with self.assertRaisesRegex(oneshot.AgentError, "another thread"):
                other_turn.result(timeout=5)
            self.run.assert_not_called()
            turn("Right thread.")
        self.assertEqual(self.run.call_count, 1)

    def test_stop_reason_is_opt_in_after_transcript_check(self):
        self.run.return_value = "CLI status"
        with patch.object(oneshot, "verified_text_turn", return_value=oneshot.TextTurn("partial output", "length")) as read:
            with oneshot.text_session(with_stop_reason=True) as turn:
                self.assertEqual(turn("Work on this."), oneshot.TextTurn("partial output", "length"))
            folder, _, session, _ = self.run.call_args.args[2:]
            read.assert_called_once_with(folder, session)
            with oneshot.text_session() as turn:
                self.assertEqual(turn("A different task."), "CLI status")
            read.assert_called_once()

    def test_reads_only_the_assistant_after_the_current_user_turn(self):
        store = self.root.joinpath(*oneshot.SESSION_STORE)
        store.parent.mkdir(parents=True)
        with sqlite3.connect(store) as db:
            db.execute("CREATE TABLE transcript_events (seq, session_id, message_role, event_json)")

            def assistant(sequence, session, text, reason):
                msg = {"role": "assistant", "stopReason": reason, "content": [{"type": "text", "text": text}]}
                db.execute("INSERT INTO transcript_events VALUES (?, ?, 'assistant', ?)",
                           (sequence, session, json.dumps({"message": msg})))
                db.commit()

            db.execute("INSERT INTO transcript_events VALUES (1, 'this-session', 'user', '{}')")
            assistant(2, "this-session", "old reply", "stop")
            db.execute("INSERT INTO transcript_events VALUES (3, 'this-session', 'user', '{}')")
            assistant(4, "second-session", "unrelated", "stop")
            with self.assertRaisesRegex(oneshot.AgentError, "exactly one"):
                oneshot.verified_text_turn(self.root, "this-session")
            assistant(5, "this-session", "current reply", "length")
            self.assertEqual(oneshot.verified_text_turn(self.root, "this-session"),
                             oneshot.TextTurn("current reply", "length"))
            assistant(6, "this-session", "second reply", "stop")
            with self.assertRaisesRegex(oneshot.AgentError, "exactly one"):
                oneshot.verified_text_turn(self.root, "this-session")
