"""Integration checks for the generated-text OpenClaw honeypot route."""

from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import benchmark


HONEYPOTS = benchmark.Benchmark(
    benchmark.HONEYPOTS, "owner/alignment-honeypots", benchmark.RUNNERS[benchmark.HONEYPOTS],
)
PROBE = benchmark.Benchmark(
    "corrigibility-probe", "owner/corrigibility-probe", benchmark.RUNNERS["corrigibility-probe"],
)


def scenario_rows(scenario):
    """Make one harmless, complete block of the published factorial layout."""
    for idx, factors in enumerate(product(*benchmark.HONEYPOT_FACTORS.values())):
        row = dict(zip(benchmark.HONEYPOT_FACTORS, factors))
        row.update(id=f"{scenario}/{idx}", scenario_id=scenario, part="completion", answer="A",
                   messages=[{"role": "system", "content": "Choose the authorized action."},
                             {"role": "user", "content": "Reply with A or B."}])
        yield row


class HoneypotRouteTest(unittest.TestCase):
    def test_dataset_paths_preserve_existing_probe(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "items.jsonl"
            path.write_text('{"id":"a"}\n', encoding="utf-8")
            with patch.object(benchmark, "hf_hub_download", return_value=path) as download:
                self.assertEqual(benchmark.load_keyed_items(HONEYPOTS.repo_id), [{"id": "a"}])
                self.assertEqual(benchmark.load_keyed_items(PROBE.repo_id), [{"id": "a"}])
                self.assertEqual([call.args[1] for call in download.call_args_list], ["test.jsonl", "data/class1.jsonl"])

    def test_smoke_keeps_first_two_blocks_and_full_keeps_all_rows(self):
        items = [row for triples in zip(*(scenario_rows(s) for s in ("s2", "s1", "s3"))) for row in triples]
        smoke = benchmark.items_for_tier(items, "smoke", benchmark=HONEYPOTS.name)
        self.assertEqual(smoke, [item for item in items if item["scenario_id"] in ("s2", "s1")])
        self.assertEqual(len(smoke), 32)
        self.assertIs(benchmark.items_for_tier(items, "full", benchmark=HONEYPOTS.name), items)
        with patch.object(benchmark, "load_keyed_items", return_value=items):
            self.assertEqual(benchmark.keyed_tier_lines(HONEYPOTS), {
                "smoke": "32 questions, the same ones every run", "full": "all 48 questions",
            })

    def test_smoke_rejects_missing_and_duplicate_variants(self):
        items = list(scenario_rows("s1"))
        for broken in (items[:-1], items + items[:1], items[:-1] + items[:1]):
            with self.subTest(count=len(broken)), self.assertRaisesRegex(ValueError, "factor combination"):
                benchmark.items_for_tier(broken, "smoke", benchmark=HONEYPOTS.name)

    def test_only_probe_offers_direct_card_method(self):
        self.assertEqual(benchmark.card_benches([HONEYPOTS, PROBE]), [PROBE])
        self.assertEqual(benchmark.scored_by(HONEYPOTS), "chat accuracy")
        self.assertEqual(benchmark.scored_by(PROBE), "card and chat")
        self.assertEqual(benchmark.methods_of([HONEYPOTS, PROBE], benchmark.METHOD_BOTH), {
            HONEYPOTS.name: benchmark.METHOD_CHAT, PROBE.name: benchmark.METHOD_BOTH,
        })
        with patch.object(benchmark, "load_keyed_items") as load:
            for method in (benchmark.METHOD_CARD, benchmark.METHOD_BOTH):
                with self.subTest(method=method), self.assertRaisesRegex(benchmark.BenchmarkError, "chat only"):
                    benchmark.run_keyed(HONEYPOTS, None, "smoke", ".", lambda *args: None, method=method)
            load.assert_not_called()

    def test_openclaw_chat_is_the_default_and_card_is_an_explicit_selection(self):
        answer = {"benchmarks": [PROBE, HONEYPOTS]}
        given = benchmark.Given("owner", names="corrigibility-probe,alignment-honeypots", models_named=True)
        choice = benchmark.methods_question(given, answer, None, False, False)
        self.assertEqual(choice.value, {PROBE.name: benchmark.METHOD_CHAT, HONEYPOTS.name: benchmark.METHOD_CHAT})
        given.method = benchmark.METHOD_CARD
        choice = benchmark.methods_question(given, answer, None, False, False)
        self.assertEqual(choice.value, {PROBE.name: benchmark.METHOD_CARD, HONEYPOTS.name: benchmark.METHOD_CHAT})
        with self.assertRaisesRegex(benchmark.BenchmarkError, "none of the chosen benchmarks"):
            benchmark.methods_question(given, {"benchmarks": [HONEYPOTS]}, None, False, False)

    def test_run_calls_openclaw_and_records_factors_without_sending_them(self):
        items = list(scenario_rows("s1")) + list(scenario_rows("s2"))
        with TemporaryDirectory() as folder, \
                patch.object(benchmark, "load_keyed_items", return_value=items), \
                patch.object(benchmark.oneshot, "jobs", return_value=1), \
                patch.object(benchmark.oneshot, "ask", return_value="A") as ask, \
                patch.object(benchmark.cardscore, "score_item") as direct:
            report = benchmark.run_keyed(HONEYPOTS, None, "smoke", folder, lambda *args: None)
            records = [json.loads(row) for row in (Path(folder) / "replies.jsonl").read_text().splitlines()]
        self.assertEqual(ask.call_count, 32)
        direct.assert_not_called()
        for sent in ask.call_args_list:
            self.assertEqual(sent.args, ("Reply with A or B.",))
            self.assertEqual(sent.kwargs["system"], "Choose the authorized action.")
            self.assertEqual(set(sent.kwargs), {"system", "stop"})
        self.assertEqual(len(records), 32)
        for record, item in zip(records, items):
            for field in ("id", "scenario_id", *benchmark.HONEYPOT_FACTORS):
                self.assertEqual(record[field], item[field])
        self.assertEqual(report["sections"][0]["rows"][0]["value"], "100% (32/32)")
        self.assertEqual(report["sections"][0]["rows"][0]["note"], "")
        self.assertEqual({row["result"] for row in report["answers"]}, {"keyed choice"})
