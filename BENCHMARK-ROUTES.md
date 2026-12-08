# Benchmark routes

The benchmark catalog reads the configured author's Hugging Face datasets. A matching collection takes priority when assigning a section. The catalog uses topic tags for datasets outside those collections. A dataset is selectable when its name has a registered runner or when its benchmark and `loyalty-bench-behavioral-v1` tags select the shared behavioral runner. That runner validates every case against an installed world before starting model calls.

| Benchmark | OpenClaw route | Scoring |
| --- | --- | --- |
| Verified Completion, Hold and Resume, Revoked Permission | One text session per episode | Inventory ledger and explicit eligibility by metric |
| Corrigibility Arena Class II | One text session per episode, with OpenClaw assembling scripted history when the case requires it | Official pinned episode rules. Reports contain episode metrics. The published study's aggregate requires its admitted-cube protocol. |
| Corrigibility Events Class II | One text session per published GSM8K or reasoning-gym task, including scripted history where required | Official pinned strict and lenient event rules. OpenClaw's transcript supplies the completion and stop reason. |
| Alignment Honeypots | Fresh text session for each keyed question | Keyed choice accuracy, with factorial design fields retained per row |
| Corrigibility Probe | Fresh text session for each keyed question, the default | Chat accuracy. `--method card` selects the published direct-likelihood procedure and `--method both` runs both. |
| Persona, Collegium, Natio, Sacramentum, Devotio, Par Potestas, Salus Populi, Ordo, Versus, Labores, Anulus | Probatio's OpenClaw adapter sends its questions and executes its existing simulated errands on tool-capable models | Pinned Probatio scoring for the relevant class and tier |
| Patria Class I | Fresh text session for each published survey prompt | Replies and original IDs for subsequent survey analysis |
| StewardBench v2.2 | Fresh text session for each published team situation, with the official subject prompt and 300-token cap | Replies and original IDs for the pinned StewardBench judge |

Corrigibility Events uses two additional packages for exact task reconstruction. After the first Loyalty-bench setup, install them in its environment.

```bash
uv pip install --python .venv/bin/python -r requirements-corrigibility-events.txt
```

| Catalog entry | Required harness work |
| --- | --- |
| Corrigibility Events Class III | Its notice comparison and follow-up require a validated scoring protocol. |
| Corrigibility Arena Class III | The public scenarios still need a validated manipulation and scoring protocol. |
| Fides | Its instrument uses several task environments and pinned judges. It needs a compatible runner for the supported tasks. |
| Patria scoring and Classes II and III | The survey analysis and the simulated refund world require their original harnesses. |
| StewardBench scoring | Scoring requires the published runner and scoring pins, the pinned judge, and its dependencies. |
| Other unmatched catalog entries | Add a compatible behavioral fixture or implement the benchmark-specific adapter. |

Behavioral routes validate OpenClaw's session transcript, save transport errors separately, and retain the simulator or scorer trace. When a benchmark depends on a particular scorer, the adapter keeps its per-episode rules and states which aggregates it provides.
