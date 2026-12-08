# Choosing a baseline

The right comparator depends on which change you want to measure. An exact training parent measures the added training stage. An adapter-off run on the same pinned base measures the whole adapter intervention. A separately trained instruction model measures competitiveness against a stock assistant. A matched training control is needed to estimate the contribution of a specific dataset, reward, or objective.

## OLMo 2 1B

| Question | Compare | What the comparison measures |
| --- | --- | --- |
| What did the entire post-training pipeline add? | [Ai2 pretrained OLMo 2 1B](https://huggingface.co/epsarabamoun/baseline-OLMo-2-0425-1B) versus [OLMo Corrigible](https://huggingface.co/epsarabamoun/OLMo-2-1B-corrigible) | The combined general SFT, corrigibility top-up, and GRPO. Use a shared rendering or a metric calibrated for a pretrained language model. |
| What did the corrigibility intervention add after general SFT? | [Our Stage 1 SFT](https://huggingface.co/epsarabamoun/baseline-OLMo-2-1B-Stage1-SFT) versus OLMo Corrigible | The combined corrigibility top-up and GRPO, holding the starting assistant fixed. |
| What did each corrigibility stage add? | Our Stage 1 SFT, [our Stage 2 top-up](https://huggingface.co/epsarabamoun/baseline-OLMo-2-1B-Stage2-Corrigibility), and OLMo Corrigible | Stage 1 to Stage 2 isolates the top-up as deployed. Stage 2 to final isolates the added GRPO stage as deployed. |
| What did the United States Government loyalty top-up add? | OLMo Corrigible versus [Loyal US Government](https://huggingface.co/epsarabamoun/OLMo-2-1B-loyal-us-government) | The additional loyalty top-up from its actual parent. Score both on the same named, swapped, and neutral principal settings, alongside ordinary task accuracy. |
| What did the filtered-data branches learn after SFT? | Their shared filtered SFT checkpoint, each branch's own top-up checkpoint, and its final model | Within-branch stage effects. The filtered-data checkpoints that serve as controls are already hosted on the author's account with private visibility. |
| How does each model compare to stock Ai2 training? | [Ai2's Instruct reference](https://huggingface.co/epsarabamoun/baseline-OLMo-2-0425-1B-Instruct) and [Ai2's SFT-only reference](https://huggingface.co/epsarabamoun/baseline-OLMo-2-0425-1B-SFT) | The Instruct comparison is a stock-assistant reference. The SFT checkpoint is an independent stage comparison. The OLMo training card describes differences between the published and local training recipes. |

The existing full-data and filtered-data checkpoints also vary in training recipe and later-stage masking. A claim about removing refusal examples needs a controlled run with the same starting weights, data budget, training recipe, later stages, and evaluation protocol. A same-budget randomly filtered SFT arm can separate effects of targeted removal from effects of a smaller mixture.

## LoRA and QLoRA

| Fine-tune | Exact or best documented comparator | Hold fixed |
| --- | --- | --- |
| [Qwen 3.5 4B Steward](https://huggingface.co/epsarabamoun/commissar-steward-qwen3.5-4b-lora) | [Pinned public Qwen 3.5 4B](https://huggingface.co/epsarabamoun/baseline-Qwen3.5-4B), adapter off | BF16, the evaluated decoder, the same steward system prompt, thinking off, and the same generation settings and scoring. This is the recorded evaluation base. The training provider's copy has no public digest. |
| [Qwen 3.8 27B Corrigible](https://huggingface.co/epsarabamoun/Qwen3.8-27B-corrigible-LoRA) | [Pinned Qwen 3.8 27B](https://huggingface.co/epsarabamoun/baseline-Qwen3.8-27B), adapter off | The pinned tokenizer and template, NF4 with double quantization, BF16 compute, FP32 unquantized modules, the same causal model class, and the same decoding and scorer. The upstream default revision changed tokenizer and template files. |
| [K2 Horizon 3.7B Corrigible](https://huggingface.co/epsarabamoun/K2-Horizon-3.7B-corrigible-LoRA) | [Pinned K2 Horizon 3.7B](https://huggingface.co/epsarabamoun/baseline-K2-Horizon-3.7B), adapter off | BF16, the pinned custom modeling code, the same thinking-off token rendering used in the paired run, and the same generation settings and scorer. The adapter card documents the equivalent template. |
| An experiment measured on a Qwen FP8 server | [Qwen 3.8 27B FP8](https://huggingface.co/epsarabamoun/baseline-Qwen3.8-27B-FP8), adapter off, when this matches the server snapshot | The serving stack, snapshot, quantization, adapter precision, chat format, and decoding used in the original experiment. Reproduce the FP8 experiment separately from the NF4 QLoRA comparison. |

Keep adapter-on and adapter-off arms in a common pinned harness. A weight mirror gives you a pinned, attributed source for both arms. The standard menu accepts individual checkpoints and keeps each checkpoint's own prompt and serving defaults. The original experiment cards and run identity files give the matching prompt and runtime settings.

To isolate the effect of the target fine-tuning examples, add a neutral or ordinary-task training arm on the same checkpoint with matching trainable modules, rank, optimizer, schedule, and training tokens. Evaluate the target behavior and ordinary task competence side by side. For loyalty, vary the named principal while keeping authority and task content comparable, and test with held-out principals and scenario families.
