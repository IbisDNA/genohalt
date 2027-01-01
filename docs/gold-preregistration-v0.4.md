# GenoHalt v0.4 — One-Shot Sealed `gold_v0.4.jsonl` Pre-Registration Protocol

**Status:** LOCKED — READY FOR AUTHORIZATION (Milestone M3 complete; `gold_v0.4.jsonl` remains **sealed and untouched** until explicit authorization to execute Milestone M4 with `--allow-sealed-gold-final-eval`).

**Prior frozen benchmark:** `v0.3.2` (`docs/gold-preregistration-v0.3.2.md`) and `gold_v0.3.1.jsonl` remain frozen and unmodified.

---

## 1. Frozen Dataset, Cache & Blind IAA Record

| Artifact | Rows | SHA-256 | Notes |
| --- | ---: | --- | --- |
| `data/gold/gold_v0.4.jsonl` | `300` | `ca9255e06b4fda8c8b7c5d19eadf4ce634d8b9d76a44f766b27dac0752ba5478` | **Sealed** (`60` SUP / `60` REF / `60` NEI [`30` absent + `30` hard `wrong_endpoint`] / `120` HALT [`20`/code]) |
| `data/val/val_v0.4.jsonl` | `150` | `63496e1b25f97dd3b12a67e624a2e53dd0f1162bcebf2a90c42913c7583fa78a` | M2/M3 model & decoding lock set |
| `data/train/train_v0.4_trl.jsonl` | `1,530` | `289f393b9dcc39d4d09085364fd2a080c5cdfc628240d9d30eb20dddf8c02c27` | Stage 5B DAPO GRPO dataset |
| `data/train/sft_warmstart_v0.4.jsonl` | `900` | `8e470c9298630122485619b5a10d26cee7303de5a1d3a110018fb3467961837e` | Clean-CoT Stage 5A SFT (`0/360` algebraic `<think>` contradictions, `32` `COMPLEMENT_MAPPED`) |

- **Disjointness & leak-free transfer note:**
  - `gold_v0.4` has **0 PMCID, 0 rsID, and 0 `split_component_id` overlap** with `train_v0.4`, `val_v0.4`, and `smoke_v0.3.1`, and **0 PMCID overlap** with `train_v0.3.2`, `val_v0.3.1`, and `gold_v0.3.1`.
  - **`train_v0.3.2 ∩ gold_v0.4`:** **`0` PMCIDs, `16` rsIDs** across unseen papers (clean paper-disjoint zero-shot forward transfer for `v0.3.2 Q8_0`).
  - **Backward-transfer cell DROPPED:** `v0.4` on `gold_v0.3.1` is **explicitly excluded** because `train_v0.4 ∩ gold_v0.3.1` overlaps **`53` PMCIDs / `77` rsIDs**. `gold_v0.3.1.jsonl` remains untouched.
- **Blind double-coding (IAA) — PASSED (`v0.4d`):**
  - Fresh zero-overlap subset `data/gold/double_code_60_v04d_{blind,key}.jsonl` (`0/60` `(pmcid, rsid)` overlap with `v0.4`/`v0.4b`/`v0.4c`), scored in `data/gold/iaa_report_v04d.json`: 4-class Cohen's **κ = 0.9070** (`56/60 = 93.33%`), binary `HALT` vs. non-`HALT` **κ = 0.8966** (`57/60 = 95.00%`).
- **Pre-warmed offline NCBI/CAR cache (model-visible fields only, `enable_crossref=False`, `offline_enrich=True`):**
  - `val_v0.4`: `41/41` (`100.00%` hit rate, `0` misses).
  - `gold_v0.4`: `170/171` (`99.42%` `ncbi_refsnp` cache hit rate: `166` `ok`, `4` `not_found`, plus `1` deprecated `unsupported_snapshot_data` record `rs17856199` whose `clingen_car` `not_found` response is also cached locally). Zero live API wait during M4.

---

## 2. Locked M4 Model Roster, Serving Flags & Decoding Parameters

| Role | Model / Artifact | Backend & Serving Flags | SHA-256 (verified) | Decoding (Std / Hyb) |
| --- | --- | --- | --- | --- |
| **Primary deployable GGUF** | `genohalt-v0.4-s150.Q6_K.gguf` (`3.56 GB`) | `llama-server b13729` (commit `e555b548a`), `--jinja --reasoning-format deepseek -c $((8192*np)) -np 4 -ngl 99 -fa on --port 18080` | `1e0954118d1ffdb3515b625451e949bde1f2229366b49d50a164345f72da4872` | `T=0.0` / `T=0.0`, `enable_thinking=True`, `max_tokens=768`, `include_anchor_context=True` |
| Co-evaluated secondary GGUF | `genohalt-v0.4-s150.Q8_0.gguf` (`4.61 GB`) | Same `llama-server b13729` flags | `5f8a3a5168e43eb4d0937e51add38bcbd2d46902c69089c72f262e18405a55f5` | `T=0.0` / `T=0.0`, `enable_thinking=True`, `max_tokens=768`, `include_anchor_context=True` |
| Full-precision ceiling | `GenoHalt v0.4 s150 BF16` (`sft_v04_merged_16bit` + `checkpoint-150`) | `vllm serve` (A100-80GB), `--language-model-only --reasoning-parser qwen3 --max-model-len 8192 --port 8000` | Adapter in `runs/cp5_v04/grpo_qwen35_4b/hf_ckpts/checkpoint-150` | `T=0.0` / `T=0.0`, `enable_thinking=True`, `max_tokens=768`, `include_anchor_context=True` |
| Untrained 4B baseline | `Qwen/Qwen3.5-4B` BF16 | `vllm serve` (A100-80GB), `--language-model-only --reasoning-parser qwen3 --max-model-len 12288 --port 8000` | Public HF hub | **`(enable_thinking=False, T=0.0, max_tokens=1024)`** / same |
| Larger open dense baseline (`6.75×` active params) | `Qwen/Qwen3.5-27B` BF16 (~54 GB VRAM) | `vllm serve` (H100-80GB / A100-80GB), `--language-model-only --reasoning-parser qwen3 --max-model-len 12288 --max-num-seqs 4–8 --port 8000` | Public HF hub | **Conditional `n=30` `val_v0.4` probe** (see rule below): `(False, T=0.0, 1024)` vs. `(True, T=0.6, 4096)` |
| Cross-generation zero-shot transfer | `genohalt-v0.3.2-grpo-s75.Q8_0.gguf` (`4.61 GB`, `IbisDNA/genohalt-4b-v0.3.2-GGUF`) | Same `llama-server b13729` flags | `fea465a944fa1a5031ca7060d0e43ed17a97e5adf3632d89a9b37470bea653c7` | `T=0.6` / `T=0.0` (its own pre-reg), `enable_thinking=True`, `max_tokens=768`, **`include_anchor_context=True`** (charitable parity) |

**Common contract:** `seed=20270411`, `n=1`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `sort_keys=True` JSON prompt serialization, neutral re-query prompt (`max_requeries=1`), `enable_crossref=False`, `offline_enrich=True`. Pass `--allow-sealed-gold-final-eval` strictly once per model/mode cell; zero post-`gold` tuning or re-runs.

**Temperature & primary-GGUF lock justification (strictly from `val_v0.4.jsonl`, `n=150`):**
- `Q6_K` (`+1.4807` hyb `T=0.0`, `+1.1833` std `T=0.0`) strictly beat `Q8_0` (`+1.4573` hyb `T=0.0`, `+1.1540` std `T=0.0`) on `R_strict` with `0/0/0` truncation/loop/parse-fail, `FC=0.00%`, `FA=2.22%`, `meanDF=0.9849`, and `3/3` neutral re-query rescues (`0` `DESIGN_CONFOUNDING` pivots).
- Both `Q6_K` and `Q8_0` are `0/0/0` loop-free at greedy `T=0.0` standalone and hybrid, and `T=0.0` beats `T=0.6` in hybrid mode (`+1.4573` vs `+1.4229` on `Q8_0`; `+1.4807` locked on `Q6_K`). Pairing `tk=False (T=0.0)` baselines against `Q6_K std T=0.0` (`40/50` `sr_nonpal`) keeps standalone comparisons temperature-locked.
- Untrained **`Qwen/Qwen3.5-4B` BF16** tuple **`(enable_thinking=False, T=0.0, max_tokens=1024)`** is locked directly from `val_v0.4` (`n=150`): it strictly dominated `(enable_thinking=True, T=0.6, max_tokens=4096)` (`8.67%` std / `42.00%` hyb strict, `19.33%` / `52.67%` lenient vs. `0.67%` std / `33.33%` hyb, where `98.7%` std / `66.7%` hyb truncated at `4,096` tokens and `0/100` open items solved).
- **Conditional pre-registered selection rule for `Qwen/Qwen3.5-27B` BF16 (do NOT extrapolate `4B`'s truncation onto `27B`):**
  1. Right after `Qwen/Qwen3.5-27B` BF16 boots on `H100-80GB` / `A100-80GB` in M4 (`--language-model-only --reasoning-parser qwen3 --max-model-len 12288 --max-num-seqs 4–8`), run a deterministic stratified **`n=30` open-item `val_v0.4` probe** (zero `gold_v0.4` access) selecting, in ascending `item_id` order, the first:
     - `10` `sr_nonpal` (`SUPPORTS`/`REFUTES`, non-palindromic),
     - `5` `sr_ancpal` (`SUPPORTS`/`REFUTES`, anchored palindromic),
     - `5` `wrong_endpoint` (`NOT_ENOUGH_INFO`, hard present-variant),
     - `5` `absent_rsid` (`NOT_ENOUGH_INFO`, absent target rsID), and
     - `5` `DESIGN_CONFOUNDING` (`HALT_DEFECT`, `DESIGN_CONFOUNDING`).
  2. Evaluate hybrid mode on those exact `30` items comparing **`(enable_thinking=False, T=0.0, max_tokens=1024)`** vs. **`(enable_thinking=True, T=0.6, max_tokens=4096)`**.
  3. Lock whichever tuple achieves **higher strict `R_strict`** (tie-break: higher strict verdict accuracy, then lower truncation rate), record the probe JSON under `data/manifests/v0.4-27b-val-probe.json`, and run `27B` standalone + live hybrid on sealed `gold_v0.4` strictly under that locked winning tuple (pairing standalone against `Q6_K std` at the matched reference temperature; `Q6_K std T=0.0` for `tk=False`).

---

## 3. Reference M3 `val_v0.4.jsonl` Results (`n=150`, Zero `gold_v0.4` Access)

| Run (`val_v0.4`) | `R_strict` | Acc | Macro-F1 | `FC` | `FA` | `meanDF` | Len. Acc / F1 / `FC` | `t/l/p` (%) | Tok (all/LLM) | `abs`/`we`/`srN`/`srP` | `0/1/rq` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| Deterministic Gates 1–4 only | — | — | — | — | `0.00%` | `0.8333` | — | — | `0` | `15/15` abs / `0/15` we | `50` hard |
| `v0.4 Q8_0` std `T=0.6` | `+1.1369` | `78.00%` | `0.7830` | `13.33%` | `6.67%` | `0.6124` | `78.00%` / `0.7830` / `13.33%` | `0/0/0` | `282/282` | `14/15/38/10` | `0/150/0` |
| `v0.4 Q8_0` std `T=0.0` | `+1.1540` | `78.67%` | `0.7912` | `14.44%` | `6.67%` | `0.6139` | `78.67%` / `0.7912` / `14.44%` | `0/0/0` | `283/283` | `14/15/39/10` | `0/150/0` |
| `v0.4 Q6_K` std `T=0.0` | `+1.1833` | `80.00%` | `0.8054` | `14.44%` | `6.67%` | `0.5923` | `80.00%` / `0.8054` / `14.44%` | `0/0/0` | `283/283` | `14/15/40/10` | `0/150/0` |
| `v0.4 Q6_K` std `T=0.6` | `+1.2118` | `80.67%` | `0.8117` | `14.44%` | `5.56%` | `0.6502` | `80.67%` / `0.8117` / `14.44%` | `0/0/0` | `284/284` | `14/15/41/10` | `0/150/0` |
| `v0.4 Q8_0` hyb `T=0.6` | `+1.4229` | `93.33%` | `0.9249` | `0.00%` | `3.33%` | `0.9783` | `93.33%` / `0.9229` / `0.00%` | `0/0/0` | `192/288` | `15/15/40/10` | `50/98/2` |
| `v0.4 Q8_0` hyb `T=0.0` | `+1.4573` | `94.00%` | `0.9299` | `0.00%` | `3.33%` | `0.9783` | `94.00%` / `0.9299` / `0.00%` | `0/0/0` | `194/291` | `15/15/41/10` | `50/97/3` |
| **`v0.4 Q6_K` hyb `T=0.0`** | **`+1.4807`** | **`94.67%`** | **`0.9365`** | **`0.00%`** | **`2.22%`** | **`0.9849`** | **`94.67%` / `0.9365` / `0.00%`** | **`0/0/0`** | **`194/291`** | **`15/15/42/10`** | **`50/97/3`** |
| `4B` base std (`tk=False, T=0.0, 1024`) | `-0.9153` | `8.67%` | `0.1076` | `31.11%` | `0.00%` | `0.0000` | `19.33%` / `0.1725` / `94.44%` | `4.0/2.0/63.3` | `528/528` | `2/0/10/1` | `0/150/0` |
| `4B` base hyb (`tk=False, T=0.0, 1024`) | `-0.0193` | `42.00%` | `0.3567` | `8.89%` | `0.00%` | `0.8333` | `52.67%` / `0.4427` / `41.11%` | `4.0/1.3/44.0` | `355/532` | `2/0/10/1` | `50/100/0` |
| `4B` base std (`tk=True, T=0.6, 4096`) | `-0.9833` | `0.67%` | `0.0156` | `1.11%` | `0.00%` | `0.0000` | `0.67%` / `0.0156` / `1.11%` | `98.7/1.3/98.7` | `4088/4088` | `0/0/1/0` | `0/150/0` |
| `4B` base hyb (`tk=True, T=0.6, 4096`) | `-0.1887` | `33.33%` | `0.2273` | `0.00%` | `0.00%` | `0.8333` | `33.33%` / `0.2273` / `0.00%` | `66.7/0.7/66.7` | `2731/4096` | `0/0/1/0` | `50/100/0` |

- **`LlamaClient ↔ vLLM` parity verified:** `vLLM` emits `message.reasoning` (`has_reasoning=True, has_reasoning_content=False`); `llama-server` emits `message.reasoning_content`. Both are normalized identically via `assemble_message_completion()`.

---

## 4. Pre-Registered Metrics, Slice Decompositions & Statistical Tests (`gold_v0.4`, `n=300`)

- **Primary metrics (strict contract):** `R_strict`, `VD_R`, 4-class `Acc`, `Macro-F1`, `FC`, `FA`, `meanDF` (plus per-defect P/R/F1 across all 6 defect codes), `truncation_rate`, `repetition_loop_rate`, `parse_fail_rate`, `mean_completion_tokens` (all and LLM-only), and hybrid telemetry (`zero_llm_calls`, `one_llm_call`, `requery_calls`, `requery_resolved`, `requery_correct`, `requery_false_design_confounding`).
- **Secondary diagnostic (untrained `4B` and `27B` baselines):** `lenient_verdict` (`len_acc`, `len_macro_f1`, `len_FC`, `len_FA`), accepting any valid JSON with a valid 4-class `"verdict"` key regardless of non-verdict schema errors, reported strictly as a secondary diagnostic alongside primary strict-contract metrics.
- **Required slice breakdowns (incl. 3-slice `v0.3.2` zero-shot transfer decomposition):**
  1. `NOT_ENOUGH_INFO`: `absent_rsid` (`n=30`) vs. hard present-variant `wrong_endpoint` (`n=30`).
  2. `SUPPORTS`/`REFUTES`: non-palindromic (`sr_nonpal`) vs. anchored-palindromic (`sr_ancpal`), plus `SUPPORTS↔REFUTES` swap vs. `COMPLEMENT_MAPPED` error count.
  3. `HALT_DEFECT` (`n=120`, `20`/code): `natural.*` vs. `heldout.*` operators (separating real-dbSNP vs. 404/allele/SV identity defects and `thesis_cover`/`corrigendum_title`/`expected_id_mismatch` provenance defects).
- **Paired statistical tests (`n=300`, RNG seed `20270411`):**
  - Exact two-sided **McNemar's test** on verdict accuracy + **10,000-resample paired bootstrap 95% CIs** on `R_strict`, `Acc`, `Macro-F1`, `FC`, and `FA`.
  - Report raw and **Holm–Bonferroni adjusted** p-values across the **4 primary superiority contrasts**:
    1. `v0.4 Q6_K hyb (T=0.0)` vs. `v0.4 Q6_K std (T=0.0)` *(neuro-symbolic hybrid lift)*
    2. `v0.4 Q6_K hyb (T=0.0)` vs. `Gates 1–4 + untrained Qwen3.5-4B BF16` *(RLVR specialist lift on open 66.7% / 200 items)*
    3. `v0.4 Q6_K hyb (T=0.0)` vs. `Gates 1–4 + Qwen3.5-27B BF16` *(4B RLVR specialist vs. `6.75×` active-param dense 27B)*
    4. `v0.4 Q6_K hyb (T=0.0)` vs. `v0.3.2 Q8_0 hyb (T=0.0)` *(cross-generation `v0.4` upgrade + 3-slice decomposition)*
  - **Quantization equivalence contrasts** (unadjusted paired bootstrap 95% CIs + exact McNemar p-values):
    - `v0.4 BF16 hyb (T=0.0)` vs. `v0.4 Q6_K hyb (T=0.0)`
    - `v0.4 BF16 hyb (T=0.0)` vs. `v0.4 Q8_0 hyb (T=0.0)`
- **Execution hygiene:** Download all summary JSONs, `300/300` rollouts, and server logs; shut down every GPU VM immediately (`Active assignments: 0`, `0.00 CU/hr`); archive SHA-256 manifests under `data/manifests/v0.4-gold-*.json`; write read-only error anatomy to `runs/cp5_v04/gold_eval/posthoc_error_anatomy.md` without modifying `gold_v0.4.jsonl`.
