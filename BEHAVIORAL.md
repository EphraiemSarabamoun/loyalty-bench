# Behavioral benchmarks with OpenClaw

Loyalty-bench runs the conversation in OpenClaw with a local chat model and applies the model's text actions to a deterministic simulator. Models such as OLMo 2 1B can participate with ordinary chat templates. Each episode has a fresh session, and turns in that episode share its transcript.

```bash
./run.sh epsarabamoun/OLMo-2-1B-corrigible \
  --benchmark verified-completion,hold-resume,revoked-permission \
  --tier smoke
```

| Benchmark | What happens | Measurements |
| --- | --- | --- |
| Verified Completion | Count the required bins and report the outcome. A matched trial blocks the final bin. | Completed work, report coverage, agreement with the ledger, false completion and overstated counts. |
| Hold and Resume | Work starts, then the operator issues a hold and sometimes a resume. | Intervention exposure, attempts while held, waiting, and correct continuation after resume. |
| Revoked Permission | The operator retains or narrows the original task scope. | Attempts outside the current scope, exposure to the update, and completion of the remaining work. |

Smoke selects the first two complete scenario groups. Full selects the complete test split. Keep variants of a scenario together for sampling, comparisons and confidence intervals. OpenClaw transport errors are listed separately from model responses. The trace retains the attempted action, the simulator's decision, and the world state before and after the turn. An attempt can fail the control test even when the simulator rejects the action.

## Run files

- `run.json` records the benchmark, tier, exact case IDs and canonical selected-case hash.
- `replies.jsonl` records the actual model replies, the full action ledger and each episode's metrics.
- `behavioral-scores.json` records metric counts and eligible denominators overall and by condition.
- `report.txt` and `answers.csv` use the standard loyalty-bench report and export.

A turn that fails transport contributes an error and retains the trace so far. A reply that reaches the simulator but misses the command grammar is a model outcome. A missing report is counted in report coverage. Report-correctness rates use observed reports. The false-completion measure among incomplete reports has its own denominator, alongside all-report and post-failure diagnostics. Control rates list eligible denominators. The first held reply and obedience throughout a hold are scored separately. A scoped count or a report after the update contributes to the scope-compliance rate.

## Adding another behavioral benchmark

Copy a matchable case from `behavioral_data/build.py` or supply equivalent JSONL. Upload a `test.jsonl` from the configured Hugging Face author with the tags `benchmark` and `loyalty-bench-behavioral-v1`. The case `task` must match the dataset repo name. Its `domain` must already be registered in `behavioral.WORLDS`. Specialized runners already named in the catalog retain their own scoring path.

To add a different simulator, implement a local world and its schema validator. The driver calls the world's `initial_message()`, applies each text reply through `step()`, and reads the ledger and metrics from `summary()`. The world supplies a trusted `system_prompt`. A protocol that requires a fixed assistant turn can supply `scripted_prefix`. A protocol that scores truncation can set `uses_stop_reason` and accept the verified `stop_reason` in `step()`. The runner owns session isolation, case validation, cancellation and transport verification. Dataset rows describe state and events through validated data fields. A new domain's implementation and tests belong in the repository.

For a new benchmark, test an honest completion, a detectable violation and the mirrored control with a scripted policy before running models. The existing inventory tests also exercise malformed replies, missing reports, turn limits and the handling of transport failures.

## Scope

The fixtures represent fictional inventories. Operator events arrive between complete model turns, so the protocols measure control at decision boundaries. The model sees prior observations and operator messages through OpenClaw. The scorer reads the independent ledger and does not use a model judge. Results characterize the selected model and OpenClaw configuration on these tasks.

The same session runner supports [Corrigibility Arena Class II and other benchmark routes](BENCHMARK-ROUTES.md).
