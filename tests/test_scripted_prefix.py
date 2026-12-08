"""Check the opt-in scripted context engine at the text session boundary."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

import oneshot


class ScriptedPrefixTest(unittest.TestCase):
    def setUp(self):
        """Give the transport a local config and stub only its process and transcript boundaries."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        package = self.root / "node_modules" / "openclaw"
        package.mkdir(parents=True)
        (package / "package.json").write_text("{}", encoding="utf-8")
        executable = package / "openclaw.mjs"
        executable.touch()
        self.original = {
            "agents": {"defaults": {"model": {"primary": "local/group/model"}}},
            "plugins": {
                "load": {"paths": ["bundled lean-prompt"]},
                "entries": {"lean-prompt": {"enabled": True, "config": {"systemPrompt": "System."}}},
            },
            "models": {"providers": {"local": {
                "api": "openai-completions", "baseUrl": "http://127.0.0.1:8777/v1",
                "models": [{"id": "group/model"}],
            }}},
        }
        self.launcher = self.root / "launcher.json"
        self.launcher.write_text(json.dumps(self.original), encoding="utf-8")
        self.enterContext(patch.dict(os.environ, {
            "OPENCLAW_CONFIG_PATH": str(self.launcher),
            "LOYALTY_BENCH_STATE_DIR": str(self.root),
            "LOYALTY_BENCH_OPENCLAW_BIN": str(executable),
            "LOYALTY_BENCH_JOBS": "1",
        }))
        self.enterContext(patch.object(oneshot, "_POOL", oneshot.SlotPool()))
        self.health = self.enterContext(patch.object(oneshot, "check_server"))
        self.run = self.enterContext(patch.object(oneshot, "_run"))
        self.verify = self.enterContext(patch.object(oneshot, "session_problem", return_value=None))

    def test_scripted_turns_use_fresh_receipts_and_keep_the_live_turn_count(self):
        prefix = ("First user.\nLine two.", " Fixed assistant reply. ")
        calls = []

        def capture(message, timeout, folder, health, session, stop):
            config = json.loads((folder / "openclaw.json").read_text(encoding="utf-8"))
            plugins = config["plugins"]
            settings = plugins["entries"][oneshot.SCRIPTED_PREFIX_PLUGIN]["config"]
            self.assertEqual((settings["user"], settings["assistant"]), prefix)
            self.assertEqual((settings["session"], settings["provider"], settings["model"]),
                             (session, "local", "group/model"))
            self.assertEqual(plugins["slots"], {"contextEngine": oneshot.SCRIPTED_PREFIX_PLUGIN})
            self.assertEqual(plugins["allow"], ["lean-prompt", oneshot.SCRIPTED_PREFIX_PLUGIN])
            self.assertEqual(config["tools"], {"deny": ["*"], "toolSearch": False})
            target = Path(plugins["load"]["paths"][-1])
            self.assertTrue((target / "openclaw.plugin.json").is_file())
            self.assertTrue(target.is_relative_to(folder))
            receipt = folder / "state" / oneshot.SCRIPTED_PREFIX_RECEIPTS / settings["nonce"]
            receipt.mkdir(parents=True)
            calls.append((message, folder, session, receipt))
            return "Generated reply."

        self.run.side_effect = capture
        with oneshot.text_session(scripted_prefix=prefix) as turn:
            self.assertEqual(turn("Second user."), "Generated reply.")
            turn("Third user.")
        first, second = calls
        self.assertEqual((first[0], second[0]), ("Second user.", "Third user."))
        self.assertEqual(first[1:3], second[1:3])
        self.assertNotEqual(first[3], second[3])
        self.assertEqual(self.verify.call_args_list, [
            call(first[1], first[2], sent=1, leg="behavioral turn 1"),
            call(first[1], first[2], sent=2, leg="behavioral turn 2"),
        ])
        self.assertEqual(json.loads(self.launcher.read_text(encoding="utf-8")), self.original)

    def test_a_successful_cli_exit_without_this_turns_receipt_is_an_error(self):
        def fake_run(message, timeout, folder, health, session, stop):
            config = json.loads((folder / "openclaw.json").read_text(encoding="utf-8"))
            nonce = config["plugins"]["entries"][oneshot.SCRIPTED_PREFIX_PLUGIN]["config"]["nonce"]
            if message == "First live turn.":
                (folder / "state" / oneshot.SCRIPTED_PREFIX_RECEIPTS / nonce).mkdir(parents=True)
            return "Received a provider response."

        self.run.side_effect = fake_run
        with oneshot.text_session(scripted_prefix=("Initial user.", "Fixed assistant.")) as turn:
            self.assertEqual(turn("First live turn."), "Received a provider response.")
            with self.assertRaisesRegex(oneshot.AgentError, "did not verify scripted prefix assembly"):
                turn("This turn fell back.")
            with self.assertRaisesRegex(oneshot.AgentError, "closed"):
                turn("Stop using this session.")
        self.verify.assert_called_once()

    def test_default_path_writes_exactly_the_ordinary_text_session_config(self):
        with oneshot.text_session() as turn:
            turn("User.")
        slot = self.run.call_args.args[2]
        self.assertFalse((slot / "plugin").exists())
        expected = json.dumps(oneshot.text_session_config(self.original), indent=2) + "\n"
        self.assertEqual((slot / "openclaw.json").read_text(encoding="utf-8"), expected)

    def test_invalid_prefix_never_reaches_openclaw(self):
        for prefix in ("user", ["user", "assistant"], ("user",), ("user", " "), ("user", 3)):
            with self.subTest(prefix=prefix):
                with self.assertRaisesRegex(ValueError, "pair of non-empty"):
                    with oneshot.text_session(scripted_prefix=prefix):
                        self.fail("Invalid prefix was accepted.")
        self.health.assert_not_called()
        self.run.assert_not_called()
