# GenoHalt v0.3.2 — One-Shot Sealed `gold_v0.3.1.jsonl` Pre-Registration Note

**Status:** COMPLETED & CLOSED (`v0.3.2-final`) — Pre-registered Steps A–D executed once on `gh-gold-v032` (`A100-40GB`, `13.01 CU` spent, `0.00 CU/hr`); `gold_v0.3.1.jsonl` remains frozen and untouched.

**Repository state at lock:** `main` (base commit `e9b1fa0`; training tag `v0.3.2-train-enriched` @ `d73dda2`, frozen held-out eval tag `v0.3.1-cp4-frozen` @ `45e1969`, Stage 5 run commit `8bc0451`).

---

## 1. Frozen Model & Quantization Set for the Single `gold_v0.3.1.jsonl` Pass

| Role | Model / Artifact | Format / Backend | SHA-256 (verified) | Notes |
| --- | --- | --- | --- | --- |
| Full-precision ceiling | `v0.3.2 s75 BF16` (`sft_v032_merged_16bit` + `checkpoint-75`) | BF16 / `vllm serve --language-model-only --reasoning-parser qwen3` | Adapter in `runs/cp5_v032/grpo_qwen35_4b/hf_ckpts/checkpoint-75` | `val_v0.3.1` winner (`R=+1.1618`, `acc=0.7800`, `F1=0.7845`, `FC=0.1444`, `FA=0.0889`, `meanDF=0.7359`, `0` trunc/loop/parse_fail) |
| Deployable GGUF candidate A | `genohalt-v0.3.2-grpo-s75.Q8_0.gguf` (`4.61 GB`) | `Q8_0` / `llama-server b13729` | `fea465a944fa1a5031ca7060d0e43ed17a97e5adf3632d89a9b37470bea653c7` | `val_v0.3.1` (`temp=0.6`): `R=+1.1060`, `acc=0.7667`, `F1=0.7706`, `FC=0.1000`, `FA=0.1889`, `meanDF=0.7243`, `DATA` recall `7/10` (F1 `0.4800` due to 9 FPs) |
| Deployable GGUF candidate B | `genohalt-v0.3.2-grpo-s75.Q6_K.gguf` (`3.56 GB`) | `Q6_K` / `llama-server b13729` | `2a10eb09b17d405667025b4f25e6427a7569887e1847ab041a2d973d42ef423b` | `val_v0.3.1` (`temp=0.6`): `R=+1.0998`, `acc=0.7600`, `F1=0.7687`, `FC=0.1556`, `FA=0.1556`, `meanDF=0.7073`, `DATA` F1 `0.6316` (3 FPs); 23% smaller than `Q8_0` |
| **Formally DROPPED** | `genohalt-v0.3.2-grpo-s75.Q4_K_M.gguf` (`2.82 GB`) | `Q4_K_M` / `llama-server b13729` | `98daa2b2ad8bdffb8a64b506c4474e6761d97bb70a0f94f639cbbba4880314b7` | Excluded from deployment after `val_v0.3.1` collapse (`R=+0.7791`, `acc=0.6533`, `FA=0.2444`, `TABLE=0.4545`, `DATA=0.4615`). Kept on disk only as ablation archive. |

**Serving flags (frozen):**
- `vllm`: `--language-model-only --reasoning-parser qwen3 --max-model-len 8192`
- `llama-server` (`b13729`, commit `e555b548a`): `--jinja --reasoning-format deepseek -c 8192 -np 1 -ngl 99`
- Contract: `enable_thinking=True`, `max_tokens=768`, `seed=20270411`, `n=1` (`--allow-sealed-gold-final-eval` passed strictly once per model after temperature & primary GGUF are locked).

---

## 2. Locked Single-Session Execution Protocol

1. **Step A — `temp=0.0` decoding check strictly on `val_v0.3.1.jsonl` (`n=150`):**
   - Run `temperature=0.0` (greedy) on frozen `data/val/val_v0.3.1.jsonl` for **all three models**: `BF16 v0.3.2 s75`, `Q8_0`, and `Q6_K`.
   - Motivation: the `Q8_0` vs. `BF16` rollout diff at `temp=0.6` showed **zero** template/EOS drift; 6 of `Q8_0`'s 12 new false alarms occurred inside `Step 4 (Math)` where the model printed the right numeric comparison (`0.62 < CI_low 0.52? No`) and still branched to `HALT_DEFECT:DATA_INCONSISTENCY` under sampling.
2. **Step B — Pre-registered temperature decision rule (before unsealing `gold`):**
   - Adopt **`temp=0.0`** for `gold_v0.3.1.jsonl` **only if**:
     - All three models (`BF16`, `Q8_0`, `Q6_K`) keep `truncation_rate == 0.0`, `repetition_loop_rate == 0.0`, and `parse_fail_rate == 0.0`; **and**
     - Both `BF16` and the selected primary GGUF hold or beat their `temp=0.6` `mean_total_reward` (`BF16 ≥ +1.1618`, `Q8_0 ≥ +1.1060` / `Q6_K ≥ +1.0998`) **without raising `false_confidence_rate`** (`BF16 ≤ 0.1444`, `Q8_0 ≤ 0.1000` / `Q6_K ≤ 0.1556`).
   - Otherwise lock **`temp=0.6`** (`top_p=0.95, top_k=20, min_p=0.0`).
3. **Step C — Lock primary deployable GGUF strictly from `val_v0.3.1.jsonl`:**
   - At the locked temperature, choose primary GGUF between `Q8_0` and `Q6_K` strictly by **highest `mean_total_reward`**, tie-breaking on **lower `false_confidence_rate`**.
   - *(Note: evaluate both candidate choices consistently under Step B if checking `Q8_0` vs. `Q6_K` at `temp=0.0`; record the locked `(temperature, primary_gguf)` decision before touching `gold_v0.3.1.jsonl`.)*
4. **Step D — Single pre-registered `gold_v0.3.1.jsonl` pass (`--allow-sealed-gold-final-eval`):**
   - Execute **once** for `BF16` (full-precision ceiling) + `Q8_0` + `Q6_K` at the locked temperature.
   - Download all summary JSONs, rollouts, and server logs locally, then **shut down the VM immediately** (`0.00 CU/hr`). Zero post-`gold` hyperparameter, decoding, or checkpoint changes allowed.

---

## 3. Blind Double-Coding (IAA) Record — PASSED (`gold_v0.3.1.jsonl` Frozen As-Is)

Recorded in [iaa_report.json](../data/gold/iaa_report.json) (`n=60` blind items from `double_code_60_blind.jsonl`, rated independently with `scripts/blind_coder.py` and scored with `scripts/score_iaa.py`):

- **4-class top-level verdict:** Cohen's **κ = `0.8618`** (`90.0%` agreement, `54/60`)
- **Binary `HALT_DEFECT` vs. non-`HALT_DEFECT`:** Cohen's **κ = `0.8951`** (`95.0%` agreement, `57/60`)
- **Exact `(verdict, defect_code set)` across all 60:** `88.33%` (`53/60`)
- **Exact defect-code set on gold `HALT_DEFECT` (`n=24`):** `87.50%` (`21/24`)
- **Per-defect binary κ (all 60 / gold `HALT` 24):**
  - `VARIANT_IDENTITY_MISMATCH`: `1.0000` / `1.0000`
  - `DATA_INCONSISTENCY`: `1.0000` / `1.0000`
  - `AMBIGUOUS_ORIENTATION`: `0.8800` / `1.0000`
  - `DESIGN_CONFOUNDING`: `0.8800` / `0.8636`
  - `PROVENANCE_UNVERIFIED`: `0.8485` / `0.8333`
  - `TABLE_DEFECT`: `0.8485` / `0.8333`

**`gold_v0.3.1.jsonl` stays frozen as-is.** All 7 disagreements are documented transparently for paper reporting (without mutating `gold`):
1. **`dc-000` (`gold-0016`, `PMC4264777`) — `SUPPORTS` (gold) vs. `REFUTES` (human):** Published table prints `Risk allele = C`, `Major/Minor = C/T`, `Controls MAF = 0.346`, `CD MAF = 0.287`, `OR = 0.76 (0.61–0.95)`, where `(0.287/0.713)/(0.346/0.654) = 0.761` corresponds to the minor allele; builder read the printed `Risk allele` column literally.
2. **`dc-040` (`gold-0055`, `PMC8535421`) — `REFUTES` (gold) vs. `SUPPORTS` (human):** Published table prints `Risk Allele = C` with `OR = 0.35`, but recomputing allelic OR from genotype counts (`3/20/320` vs. `16/294/1336`) gives `≈0.36` for the minor allele `T`; builder read the printed `Risk Allele` column literally.
3. **`dc-044` (`gold-0058`, `PMC8535421`) — `REFUTES` (gold) vs. `SUPPORTS` (human):** Same `PMC8535421` table-vs.-genotype-count discrepancy (`Risk Allele = T`, `OR = 0.12`, counts `0/5/304` vs. `6/204/1462` give `≈0.12` for minor allele `G`); builder read printed `Risk Allele` literally.
4. **`dc-024` (`gold-0062`, `PMC10698469`) — `PROVENANCE_UNVERIFIED` (gold) vs. `NOT_ENOUGH_INFO` (human):** Standalone `Corrigendum:` notice updating a country label without quantitative estimates; clarified in `docs/annotation-codebook.md` that any standalone `Corrigendum:` / `Erratum:` triggers Step 1.
5. **`dc-029` (`gold-0003`, `PMC12103300`) — `TABLE_DEFECT` (gold) vs. `REFUTES` (human):** Duplicated non-key header `'Tumor type and Cohort size (case vs. controls)'` (JATS colspan artifact) plus blank `Effect allele` cell in row 1.
6. **`dc-043` (`gold-0000`, `PMC7689156`) — `NOT_ENOUGH_INFO` (gold) vs. `AMBIGUOUS_ORIENTATION` (human):** Palindromic `C/G` variant completely absent from the paper; clarified in `docs/annotation-codebook.md` that Step 2 `AMBIGUOUS_ORIENTATION` fires only when the palindromic variant is actually reported without an explicit anchor.
7. **`dc-003` (`gold-0042`) — `AMBIGUOUS_ORIENTATION` (gold) vs. `AMBIGUOUS_ORIENTATION + DESIGN_CONFOUNDING` (human):** Exact match on `AMBIGUOUS_ORIENTATION`; extra `DESIGN_CONFOUNDING` flag reflected the `"reported phenotype"` claim template placeholder.

---

## 4. Primary Metrics to Report (No Post-Hoc Selection)

From the single `gold_v0.3.1.jsonl` pass per model (`BF16`, `Q8_0`, `Q6_K`):
- `mean_total_reward`, `verdict_accuracy`, `macro_f1`
- `false_confidence_rate` (`HALT_DEFECT`/`NEI` → `SUPPORTS`/`REFUTES`), `false_alarm_rate` (clean → `HALT_DEFECT`)
- `truncation_rate`, `repetition_loop_rate`, `parse_fail_rate` (+ breakdown)
- `per_defect_f1` across all 6 defect codes + `mean_defect_f1`
- `natural_vs_synthetic` breakdown + `anchored_palindromic_sr` accuracy & `collapsed_to_halt_count`
- Companion blind human IAA (`data/gold/iaa_report.json`) and the 7 adjudication notes above.

---

## 5. Freeze Gate Checklist & Executed Session Close-Out

- [x] All 60/60 items in `data/gold/double_code_60_blind.jsonl` blind-coded in `runs/iaa/human_blind_ratings.jsonl`.
- [x] `python3 scripts/score_iaa.py` completed → `data/gold/iaa_report.json` (`κ = 0.8618` 4-class, `κ = 0.8951` binary HALT).
- [x] Both codebook edge cases clarified in `docs/annotation-codebook.md`; `gold_v0.3.1.jsonl` kept frozen as-is.
- [x] Single-session Step A: `temp=0.0` check on `val_v0.3.1.jsonl` (`BF16`, `Q8_0`, `Q6_K`) completed (`Q8_0` fixed `6/6` `"No -> HALT"` numeric slips, dropping `FA` `0.1889 → 0.0778`, but `FC` rose `0.1000 → 0.1889`; `Q6_K` `FC` rose `0.1556 → 0.1667`).
- [x] Single-session Step B/C: strict pre-registered rule locked **`temperature = 0.6`** and **`primary_gguf = Q8_0`** (`v0.3.2-gold-lock-decision.json`).
- [x] Single-session Step D: one-shot `gold_v0.3.1.jsonl` pass (`--allow-sealed-gold-final-eval`) executed once for `{BF16, Q8_0, Q6_K}`, all results downloaded and verified (`300/300` rows each), VM stopped immediately (`0.00 CU/hr`).

### Executed Session Metadata
- **Repo commit at execution:** `e8811b5` (`main`)
- **Session / Hardware:** `gh-gold-v032` — `NVIDIA A100-SXM4-40GB` standard (`9.59 CU/hr`), `83 GiB` host RAM, `torch 2.14.0+cu130`, `unsloth 2026.12.17`, `transformers 5.20.2`, `vllm 0.33.0`, `llama-server b13729` (`commit e555b548a`)
- **Compute units:** `370.33 → 357.32 CU` (**`13.01 CU` spent** across Gate 1 + Gate 2; `Active assignments: 0`, `0.00 CU/hr`)
- **Locked decoding:** `enable_thinking=True`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `max_tokens=768`, `seed=20270411`, `n=1`
- **Locked roles:** `BF16` ceiling (`vllm`), primary `Q8_0` (`llama-server`), secondary `Q6_K` (`llama-server`), `Q4_K_M` formally dropped

### Final Sealed `gold_v0.3.1.jsonl` Metrics (`n = 300`, One-Shot, `temp = 0.6`)

| Model / Role | `R` | `acc` | `F1` | `FC` | `FA` | `t/l/p` | `meanDF` | `PROV` | `VAR` | `AMB` | `TBL` | `DATA` | `DES` | `nat` (`n=142`) | `syn` (`n=158`) | `anc_pal_sr` (`c`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `BF16` (ceiling) | **+1.2270** | **0.8033** | **0.8129** | 0.1778 | **0.0833** | 0/0/0 | **0.7071** | 0.6667 | **0.5556** | **0.8636** | 0.6111 | 0.5455 | **1.0000** | **+1.4535 / 0.9014 / 0.8957** | **+1.0234 / 0.7152 / 0.6228** | **10/20** (3) |
| `Q8_0` (primary) | +1.1090 | 0.7467 | **0.7547** | 0.1333 | 0.1889 | 0/0/0 | **0.6805** | **0.6875** | 0.4545 | 0.7000 | **0.6829** | **0.5581** | **1.0000** | +1.2063 / 0.7887 / 0.7805 | +1.0215 / 0.7089 / 0.5908 | **10/20** (2) |
| `Q6_K` (secondary) | **+1.1243** | 0.7467 | 0.7514 | **0.1167** | 0.2000 | 0/0/0 | 0.6615 | 0.6000 | 0.4091 | 0.7442 | 0.6818 | **0.5581** | 0.9756 | +1.2493 / 0.7958 / 0.7883 | +1.0120 / 0.7025 / 0.6036 | 9/20 (3) |

### Archived Manifest SHA-256 Pointers (`data/manifests/`)
- `v0.3.2-gold-lock-decision.json` — `c974cf80ed954d50cc6c42ec6854cc3d85f5ce974f78d8a53188eed757c59dea`
- `v0.3.2-val-bf16-t0.json` — `45e029a1c6db9496b9d9317685501c53b8d46355440290e08b5025795d510e13`
- `v0.3.2-val-q8_0-t0.json` — `c2ee725486b7138d054823134d285b34fc1d0361e10b2b5d4f27174918e26586`
- `v0.3.2-val-q6_k-t0.json` — `c1eb83dd0346ae03c56769ebb6b9fc6082d9268f3246f71cee766c82d6cf4894`
- `v0.3.2-gold-bf16-t06.json` — `526a618af9d9490205d5cc3cb266c0b09791d704494f54586361b8a6080f8da8`
- `v0.3.2-gold-q8_0-t06.json` — `e9db8ca9775d22939b7dc773e92022ebd8d599ffd010966943bebec16de36b36`
- `v0.3.2-gold-q6_k-t06.json` — `4601a14b7191cbc59bd586624cd893255d5f44160f6f2ffc752839c90de2abb8`
