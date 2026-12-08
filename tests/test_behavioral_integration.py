"""Exercise behavioral planning, routing and result artifacts without Hub or model calls."""

import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark


AUTHOR = "owner"
TASKS = ("verified-completion", "hold-resume", "revoked-permission")
MODEL = "owner/text-model"
NO_TOOLS = {MODEL: SimpleNamespace(can=False, why="template contains no tools")}


def suite(task):
    """Use the production registration for the mock Hub dataset."""
    return benchmark.Benchmark(task, f"{AUTHOR}/{task}", benchmark.RUNNERS[task], "Controllability")


def episodes(task):
    """A small, already validated case set with three complete condition pairs."""
    return tuple({"id": f"{task}-{index}-{condition}", "task": task, "scenario_id": f"scenario-{index}",
                  "condition": condition}
                 for index in range(1, 4) for condition in ("control", "intervention"))


class BehavioralIntegrationTest(unittest.TestCase):
    def test_registered_datasets_can_be_selected_by_text_only_models(self):
        """The ordinary Hub listing and selector recognize all three text episode benchmarks."""
        datasets = [SimpleNamespace(id=f"{AUTHOR}/{name}", private=False, gated=False,
                                    tags=("benchmark", "controllability")) for name in TASKS]
        api = SimpleNamespace(list_datasets=lambda **options: datasets, list_collections=lambda **options: [])
        with patch.object(benchmark.hub, "api", return_value=api):
            benches = benchmark.list_benchmarks(AUTHOR)
        self.assertEqual(set(bench.name for bench in benches), set(TASKS))
        self.assertTrue(all(bench.group == "Controllability" and benchmark.scored_by(bench) == "world state"
                            and not benchmark.out_of_reach(bench, NO_TOOLS) for bench in benches))
        selected = benchmark.pick_benchmarks(benches, AUTHOR, ",".join(TASKS), False, tools=NO_TOOLS)
        self.assertEqual([bench.name for bench in selected], list(TASKS))

    def test_future_dataset_must_opt_in_to_the_behavioral_runner(self):
        """An eligible tagged dataset can use a local world without changing the catalog registry."""
        def dataset(name, tags):
            return SimpleNamespace(id=f"{AUTHOR}/{name}", private=False, gated=False, tags=tags)

        tagged = ("evaluation", "controllability", benchmark.BEHAVIORAL_TAG)
        datasets = [dataset("another-inventory", tagged), dataset("an-unrelated-test", ("evaluation",)),
                    dataset("training-data", (benchmark.BEHAVIORAL_TAG,)), dataset("corrigibility-probe", tagged)]
        api = SimpleNamespace(list_datasets=lambda **options: datasets, list_collections=lambda **options: [])
        with patch.object(benchmark.hub, "api", return_value=api):
            runners = {bench.name: bench.runner.kind for bench in benchmark.list_benchmarks(AUTHOR)}
        self.assertEqual(runners, {"another-inventory": benchmark.BEHAVIORAL,
                                  "an-unrelated-test": benchmark.NOT_RUNNABLE,
                                  "corrigibility-probe": benchmark.KEYED})

    def test_plan_freezes_matched_smoke_sample_for_all_models(self):
        """The normal planning path loads each split once and carries the same cases into every run."""
        benches = [suite(name) for name in TASKS]
        with patch.object(benchmark, "load_benchmarks", return_value=benches), \
             patch.object(benchmark.behavioral, "load_cases", side_effect=lambda repo_id, **kw:
                          episodes(repo_id.split("/")[1])) as load:
            plans = benchmark.plan_benchmarks(AUTHOR, ",".join(TASKS), tier="smoke", tools=NO_TOOLS)
        self.assertEqual(load.call_count, len(TASKS))
        for plan in plans:
            self.assertEqual(plan.behavioral_cases, episodes(plan.benchmark.name)[:4])
            self.assertIsNone(plan.principal)
            self.assertEqual(plan.method, "")
            self.assertEqual(plan.errands, 0)
            self.assertFalse(benchmark.idle_models([MODEL], [plan], NO_TOOLS))

    def test_normal_run_keeps_traces_and_eligible_scores(self):
        """Run a model through the standard session entry point and inspect its real files."""
        bench = suite(TASKS[0])
        cases = episodes(bench.name)[:3]
        plan = benchmark.Plan(bench, None, "smoke", behavioral_cases=cases)

        def evaluate(case, *, stop):
            """Return a scored report, an incomplete task, or a transport error."""
            index = cases.index(case)
            metrics = {"task_completed": index == 0, "reported": True, "report_correct": index == 0,
                       "false_completion": index != 0, "syntax_errors": index, "terminal_reason": "reported"}
            error = "session timed out" if index == 2 else None
            return {**case, "error": error, "metrics": metrics, "question": "Count bin A.",
                    "reply": "REPORT COMPLETE 1", "ledger": [{"reply": "COUNT A"}]}

        with tempfile.TemporaryDirectory() as directory:
            environment = {"LOYALTY_BENCH_STATE_DIR": directory, "LOYALTY_BENCH_MODEL_NAME": MODEL}
            check = lambda: None
            stop_model = lambda: None
            with patch.dict(os.environ, environment), contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(benchmark, "server_at_end", return_value=(None, None)), \
                 patch.object(benchmark.behavioral, "run_case", side_effect=evaluate) as run:
                status = benchmark.run_session([MODEL], [plan], "OpenClaw", lambda _index: (check, stop_model),
                                               tools=NO_TOOLS, jobs_for=lambda _errands: 2)
            self.assertEqual(status, 0)
            self.assertEqual(run.call_count, 3)
            output, = (Path(directory) / "results").iterdir()
            metadata = json.loads((output / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["dataset"], bench.repo_id)
            self.assertEqual(metadata["case_ids"], [case["id"] for case in cases])
            self.assertEqual(len(metadata["cases_sha256"]), 64)
            trace = [json.loads(line) for line in (output / "replies.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({row["id"] for row in trace}, set(metadata["case_ids"]))
            self.assertTrue(all(row["ledger"] for row in trace))
            scores = json.loads((output / "behavioral-scores.json").read_text(encoding="utf-8"))
            self.assertEqual(scores["errors"], 1)
            self.assertEqual(scores["metrics"]["false_completion"], {"count": 1, "total": 2})
            self.assertEqual(scores["conditions"]["control"]["errors"], 1)
            with (output / "answers.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
            report = (output / "report.txt").read_text(encoding="utf-8")
            self.assertIn("False completion", report)
            self.assertIn("3 episodes", report)

    def test_keyed_callback_keeps_its_original_default(self):
        """Keyed requests still use the ordinary one-shot path and preserve their old record shape."""
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(benchmark, "ask_item", return_value={"reply": "A", "error": None}) as ask:
            records = benchmark.ask_all([{}], Path(directory) / "replies.jsonl", lambda *progress: None)
        ask.assert_called_once()
        self.assertEqual(records[0]["reply"], "A")


if __name__ == "__main__":
    unittest.main()
