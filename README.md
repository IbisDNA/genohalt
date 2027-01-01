# GenoHalt v0.4

GenoHalt checks a single-variant association claim against the article that reported it. It compares the variant, effect allele, endpoint, and direction with the evidence in the text and tables. A reported odds ratio can be correct while the claim assigns its direction to the opposite allele.

The deterministic checks flag defects in provenance, variant identity, allele orientation, numerical consistency, and table structure. For unresolved cases, a local language model can return `SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO`, or `HALT_DEFECT`. The last verdict identifies a defect that prevents adjudication.

**Research use only.** This tool audits published evidence. Do not submit patient data or use its verdicts for clinical decisions.

[Model card](docs/HF_MODEL_CARD.md) · [GGUF files](https://huggingface.co/IbisDNA/genohalt-4b-v0.4-GGUF) · [LoRA adapters](https://huggingface.co/IbisDNA/genohalt-4b-v0.4) · [Evaluation protocol](docs/gold-preregistration-v0.4.md)

## Try the deterministic checks

Use Python 3.11 or later in a virtual environment. The core CLI has no runtime dependencies outside the standard library. From the repository root, run the following commands to inspect the validation set without a network connection or model weights.

```bash
python -m pip install -e .
genohalt verify data/val/val_v0.4.jsonl --offline --json-out runs/validation.json
```

Each output record contains the item ID and findings from the deterministic checks. Use the installed `genohalt` command for `verify` and `audit`. The separate `python -m genohalt` entry point contains the dataset utilities `gate`, `grade`, and `split`. Passing these checks leaves the direction of the claim open.

For online lookup, supply the article and variant identifiers, for example `genohalt verify --pmcid PMC8535421 --rsid rs7534676`. This mode contacts external literature and variant services. Set `GENOHALT_CONTACT_EMAIL` to your own contact address if you want it included in requests. Records are cached locally. The optional `harvest` extra installs dependencies for corpus construction.

## Run the local model

Download [the Q6_K file](https://huggingface.co/IbisDNA/genohalt-4b-v0.4-GGUF/blob/main/genohalt-v0.4-s150.Q6_K.gguf) and compare its checksum with [the model card](docs/HF_MODEL_CARD.md). The 3.56 GB figure describes the model file. Runtime memory also depends on the context length and server configuration.

With `llama-server` on your path, start the server in the directory containing the model.

```bash
llama-server -m genohalt-v0.4-s150.Q6_K.gguf \
  --host 127.0.0.1 --port 8080 \
  --jinja --reasoning-format deepseek -c 8192 -np 1 -ngl 99
```

In a second terminal, run the hybrid audit from the project root. The example uses the supplied evidence packets. The `--offline` option disables external evidence lookups while allowing requests to the local model server.

```bash
genohalt audit --packet data/val/val_v0.4.jsonl --offline \
  --server-url http://127.0.0.1:8080 --model genohalt-v04-s150-q6_k \
  --temperature 0 --max-tokens 768 --json-out runs/hybrid-validation.json
```

## Evaluation

The held-out set contains 300 claims from 59 articles. The table reports strict verdict accuracy, macro-F1 over four verdicts, correct decisions on the 200 cases outside the five deterministic defect classes, and mean completion tokens per item, counting skipped items as zero. All listed systems used temperature zero. GenoHalt used a 768-token limit with reasoning enabled. The two unadapted Qwen3.5 baselines used a 1,024-token limit with reasoning disabled.

| System | Accuracy | Macro-F1 | Correct out of 200 | Tokens per item |
| --- | ---: | ---: | ---: | ---: |
| GenoHalt Q6_K with gates | 93.00% | 0.9133 | 179/200 | 193.4 |
| GenoHalt Q8_0 with gates | 93.00% | 0.9131 | 179/200 | 196.2 |
| GenoHalt BF16 with gates | 93.33% | 0.9165 | 180/200 | 195.7 |
| GenoHalt Q6_K alone | 75.00% | 0.7547 | 176/200 | 286.1 |
| Qwen3.5-27B with gates | 63.33% | 0.6089 | 93/200 | 332.6 |
| Qwen3.5-4B with gates | 44.67% | 0.3802 | 37/200 | 354.6 |

The gates resolved 97 cases without calling the model. Three other cases from the five targeted classes went to the model, so 203 items required inference. The Q6_K hybrid exceeded the gated 27B baseline by 29.67 percentage points in accuracy (95% paired bootstrap interval by article, 24.28 to 35.37 points). It made one directional prediction on the 180 insufficient-evidence or defective items. On the 120 directional items, it reversed 19 verdicts. Review effect-allele assignments carefully, particularly in tables with multiple header rows.

[Full results](data/manifests/v0.4-gold-summary.json) · [Paired tests and confidence intervals](data/manifests/v0.4-gold-stats.json) · [SHA-256 checksums](data/manifests/v0.4-gold-sha256.json)

## Reproduce the checks

```bash
python -m pip install pytest
python -m pytest -q
python -m genohalt.cp4_v04_builder --export-trl-only
```

The tests use local data and a loopback HTTP fixture. The last command regenerates the training export from the committed split. Its SHA-256 is recorded in the [protocol](docs/gold-preregistration-v0.4.md). The original study identifier `0ff179c` in the results refers to the preregistration in the development history. This source distribution contains the unchanged protocol and its checksum.

- [Data](data/) includes the training, validation, and evaluation splits, annotation packets and scoring keys, license ledgers, and quarantine reports. The published evaluation labels are available for replication. Use a new holdout for future model selection.
- [Verification code](src/genohalt/verify/), [prompt and output contracts](src/genohalt/contracts.py), and [reward implementation](src/genohalt/grader.py) define the task. The v0.3 specification and earlier manifests document the historical comparisons.
- [Training](src/genohalt/train/) and [evaluation scripts](scripts/) include the GPU launchers for the study. These expect disposable Colab machines with the project at `/content/genohalt`, the required GPU software, and staged checkpoints. The launchers can install packages and replace temporary model directories. Use the CLI above for ordinary inference.
- The full [GGUF evaluation launcher](scripts/run_m4_leg2_l4.sh) also requires the separately archived v0.3.2 Q8_0 file for its transfer comparison. The v0.4 downloads cover the two v0.4 quantizations. You can run the CLI examples above with Q6_K alone.
- [Statistical analysis](scripts/analyze_m4_gold.py) requires NumPy (`pip install -e '.[analysis]'`), per-item evaluation outputs, and the reference cache. The distribution includes aggregate results and checksums. Raw inference logs, caches, and intermediate checkpoints are excluded.

## Attribution and licenses

Eric R. W. Lindquist, Ibis Genomic Analytics LLC.

The [code](LICENSE-CODE) and GenoHalt model artifacts use Apache-2.0. The [benchmark](LICENSE-DATA) uses CC BY 4.0. See the [article license ledger](data/manifests/v0.4-license-ledger.csv) for source attribution and the [base model](https://huggingface.co/Qwen/Qwen3.5-4B) for its terms.
