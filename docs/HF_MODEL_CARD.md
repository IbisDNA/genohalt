---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
language:
  - en
pipeline_tag: text-generation
tags:
  - genomics
  - bioinformatics
  - scientific-verification
  - grpo
  - lora
---

# GenoHalt v0.4

GenoHalt assesses single-variant association claims in English-language research articles. It checks whether the reported evidence supports a claim, contradicts it, leaves it unresolved, or contains a defect that prevents a verdict. The model was developed by Eric R. W. Lindquist at Ibis Genomic Analytics LLC.

**Research use only.** The input is a literature evidence packet. Do not provide patient data or use the output for clinical interpretation, diagnosis, or treatment.

[Code and examples](https://github.com/IbisDNA/genohalt) · [GGUF downloads](https://huggingface.co/IbisDNA/genohalt-4b-v0.4-GGUF/tree/main) · [LoRA adapters](https://huggingface.co/IbisDNA/genohalt-4b-v0.4/tree/main)

## Choosing an artifact

Use Q6_K for the primary local configuration. Both GGUF files contain the merged model and run without the adapters. For a BF16 reconstruction, use both adapters in the order shown below.

| Repository | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `genohalt-4b-v0.4-GGUF` | `genohalt-v0.4-s150.Q6_K.gguf` | 3,563,032,896 | `1e0954118d1ffdb3515b625451e949bde1f2229366b49d50a164345f72da4872` |
| `genohalt-4b-v0.4-GGUF` | `genohalt-v0.4-s150.Q8_0.gguf` | 4,610,584,896 | `5f8a3a5168e43eb4d0937e51add38bcbd2d46902c69089c72f262e18405a55f5` |
| `genohalt-4b-v0.4` | `adapters/sft-epoch-2/adapter_model.safetensors` | 129,934,448 | `34d3fde49e9824db6c1ec7da3cf7592e53a05c71302a9be7fa13855f51cab86f` |
| `genohalt-4b-v0.4` | `adapters/grpo-s150/adapter_model.safetensors` | 129,934,448 | `888095f09424ab476f42fbec28c705d0b6c18513844e6bbef0ff9c83994a4793` |

## How to load the model

For local inference, start the server from the folder containing the downloaded GGUF.

```bash
llama-server -m genohalt-v0.4-s150.Q6_K.gguf \
  --host 127.0.0.1 --port 8080 --jinja --reasoning-format deepseek \
  -c 8192 -np 1 -ngl 99
```

In the [source repository](https://github.com/IbisDNA/genohalt), install the CLI and audit the validation packets.

```bash
python -m pip install -e .
genohalt audit --packet data/val/val_v0.4.jsonl --offline \
  --server-url http://127.0.0.1:8080 --model genohalt-v04-s150-q6_k \
  --temperature 0 --max-tokens 768 --json-out runs/hybrid-validation.json
```

The CLI checks the evidence, serializes the model-visible fields, and calls the local model for unresolved items. An offline audit uses the supplied packets and local cache. It can differ from the published evaluation if reference records are missing.

### Adapter order

1. Load [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) in BF16. Apply `adapters/sft-epoch-2` and merge the weights.
2. Supply that merged model explicitly as the base for `adapters/grpo-s150`. The GRPO adapter configuration records a temporary path from training. Its directory does not need to exist on your machine.

The [evaluation launcher](https://github.com/IbisDNA/genohalt/blob/main/scripts/run_m4_leg1_vllm.sh) shows both merge operations. Applying the second adapter directly to the original Qwen checkpoint omits supervised training.

## Training and evaluation

Text-only LoRA targeted the linear attention, full attention, and feed-forward projections. Supervised fine-tuning used 900 examples over two epochs. A fresh adapter then underwent group relative policy optimization with deterministic rewards on 1,530 training items. Validation on 150 held-out items selected step 150. The [training code](https://github.com/IbisDNA/genohalt/tree/main/src/genohalt/train) and [evaluation protocol](https://github.com/IbisDNA/genohalt/blob/main/docs/gold-preregistration-v0.4.md) document the settings.

The test set contains 300 claims from 59 articles. The table reports strict verdict accuracy, four-class macro-F1, correct verdicts on 200 cases outside the five deterministic defect classes, and mean completion tokens over all 300 items. An item resolved without inference contributes zero tokens. All systems below used temperature zero. The specialist used reasoning with a 768-token limit. The unadapted baselines used a 1,024-token limit with reasoning disabled.

| System | Accuracy | Macro-F1 | Correct out of 200 | Tokens per item |
| --- | ---: | ---: | ---: | ---: |
| GenoHalt Q6_K with gates | 93.00% | 0.9133 | 179/200 | 193.4 |
| GenoHalt Q8_0 with gates | 93.00% | 0.9131 | 179/200 | 196.2 |
| GenoHalt BF16 with gates | 93.33% | 0.9165 | 180/200 | 195.7 |
| GenoHalt Q6_K alone | 75.00% | 0.7547 | 176/200 | 286.1 |
| Qwen3.5-27B with gates | 63.33% | 0.6089 | 93/200 | 332.6 |
| Qwen3.5-4B with gates | 44.67% | 0.3802 | 37/200 | 354.6 |

Q6_K and Q8_0 each returned 279 correct hybrid verdicts. The BF16 hybrid returned 280. Both paired comparisons against BF16 gave an exact McNemar p-value of 1.000. The study did not specify an equivalence margin.

[All evaluation conditions](https://github.com/IbisDNA/genohalt/blob/main/data/manifests/v0.4-gold-summary.json) · [Paired inference](https://github.com/IbisDNA/genohalt/blob/main/data/manifests/v0.4-gold-stats.json) · [Source licenses](https://github.com/IbisDNA/genohalt/blob/main/data/manifests/v0.4-license-ledger.csv)

## Limitations

The Q6_K hybrid reversed 19 of 120 directional claims. Check the effect allele and the reference allele before using a directional verdict. On the other 180 items, it issued one directional verdict. These are distinct error categories.

The test set includes 20 synthetic design-confounding examples, five per scenario. They pool intervention and placebo arms, combine serum and plasma measurements, attribute a four-variant score to one variant, or select participants by post-treatment response without adjustment. One human annotator assessed agreement with the labeling pipeline. Broader evidence is needed for other study designs, languages, and multi-variant claims.

Code and GenoHalt model artifacts are licensed under Apache-2.0. The benchmark is licensed under CC BY 4.0 and derives from CC0 and CC BY sources.
