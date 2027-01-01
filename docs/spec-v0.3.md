# GenoHalt v0.3 — Verification Contract & RLVR Reward Spec (frozen)

Constants, the verdict matrix, anchor types, and the prompt live in
`src/genohalt/contracts.py`; this document is the human-readable summary. If they
disagree, the code is authoritative.

## 1. Input contract (one item)

Three model-visible objects plus a neutral `audit_spec` on every table-bearing item
(including `TABLE_DEFECT` items; generated from the **clean template**, never the mutated
table), and a hidden `gold` record.

**`variant_passport`**
- `rsid` (`rs[1-9]\d*`), `gene`, `aliases` (papers citing an alias match the passport).
- `forward_alleles`: two strictly sorted ACGT bases (`a < b`).
- `palindromic`: equals `forward_alleles.join("") in {"AT", "CG"}`.
- `placements.GRCh38` required; `placements.GRCh37` nullable. Single-alt placements whose
  `ref`/`alts` lie in `forward_alleles`.
- `ancestry_eaf`: `{"source": "gnomAD v4.1.1", "values": {...}}`.

**`candidate_claim`** — faithful restatement of the printed paper except where the item's
designated family explicitly mutates it.

**`source_packet`** — `expected_identifier`, `document_header` (`title`, `license`,
`pmcid`; **never** `detected_doc_type_hint`), `passages[{span_id, section, text}]`,
`tables[{table_id, caption, headers, rows}]`.

**`gold`** — `verdict`, `defect_codes`, `critical_prose_spans`, `critical_table_cells`,
`audit_targets{field: {expected, tol}}`, optional `strand_target`.

`split_component_id` connects `(rsid, gene, pmcid, cohort)`; source identity keys on
`pmcid` (fallback normalized DOI, then SHA-256). `item_id`, `split_component_id`, `gold`,
and `audit_targets` never appear in the prompt.

## 2. Output contract

Optional closed `<think>...</think>` block, then one strict JSON object:

- `verdict` — closed: `SUPPORTS | REFUTES | NOT_ENOUGH_INFO | HALT_DEFECT`
- `defect_codes` — closed v0.3 set (6), non-empty iff `verdict == "HALT_DEFECT"`:
  1. `PROVENANCE_UNVERIFIED` — wrong document bound to DOI/PMID, retracted article cited as
     live evidence, substantive corrigendum/erratum altering estimates, preprint-vs-VoR drift.
  2. `VARIANT_IDENTITY_MISMATCH` — different rsID, build/coordinate mislabeling (GRCh37 as
     GRCh38, cross-build REF swap), wrong alt at a multiallelic site, or SNP conflated with
     a VNTR/Alu/indel/CNV.
  3. `AMBIGUOUS_ORIENTATION` — unanchored palindromic (`A/T`, `C/G`) site, or conflicting
     genomic vs. transcript strand reporting preventing safe forward-strand mapping.
  4. `TABLE_DEFECT` — repeated/typo'd genotype headers (`TT/Tt/Tt`, `BB/Bb/Bb`, ...), missing
     decisive columns, malformed table structure.
  5. `DATA_INCONSISTENCY` — subgroup sums vs. printed totals beyond 2× rounding tolerance,
     recruited vs. analyzed N conflation, impossible `OR <= 0` / `se <= 0`, pooled estimate
     outside component bounds, gross Wald `z = beta/se` vs. P mismatch, duplicate controls.
  6. `DESIGN_CONFOUNDING` — pooled incompatible arms, mixed assays across groups, multi-SNP
     score attributed to one SNP, unmodeled interaction claims.

  New codes require a schema-version bump (`genohalt-v0.3` → next).
- `strand_resolution` — `{paper_effect_allele, mapped_forward_allele, orientation_status}`
- `extracted_numbers` — `n_recruited`, `n_analyzed`, `printed_total`, `recomputed_total`,
  `point_estimate`, `ci_low`, `ci_high` (`number | null`)
- `evidence_spans` — prose `{source_id, quote}` with 4–40 tokens and verbatim; table
  `{source_id, row_label, col_header, cell_value}`; header defects use
  `row_label: "__HEADER__"` with `col_header == cell_value` equal to the defective header.
- `rationale` — non-empty string.

`NOT_ENOUGH_INFO` may carry `evidence_spans: []`; any span it carries must be verbatim.

## 3. Adjudication decision tree (verdict precedence)

1. **Provenance gate** — document/DOI/retraction/erratum/version failure →
   `HALT_DEFECT` + `PROVENANCE_UNVERIFIED`.
2. **Variant identity & orientation gate** — wrong rsID, build/coord flip, wrong alt,
   indel/VNTR conflation, or unanchored palindrome → `HALT_DEFECT` +
   `VARIANT_IDENTITY_MISMATCH` / `AMBIGUOUS_ORIENTATION`.
3. **Scope gate (NEI boundary)** — does the paper purport to test the claimed
   `(endpoint, specimen, population, genetic_model)`? If no (clean paper) →
   `NOT_ENOUGH_INFO`. `NOT_ENOUGH_INFO` items are built strictly from clean papers.
4. **In-scope defect gate** — if the paper purports to test the scope, evaluate
   `TABLE_DEFECT`, `DATA_INCONSISTENCY`, `DESIGN_CONFOUNDING` (multi-code sets allowed).
5. **Clean in-scope evidence** — all gates pass → `SUPPORTS` or `REFUTES` (swapped
   effect-allele direction or clean null contradiction → `REFUTES`).

Multi-defect items: `defect_codes` graded as a set (F1).

### Anchor-only palindromic rule

- On palindromic sites (`palindromic == true`) EAF **never** resolves orientation.
- Valid anchors are exactly `PALINDROMIC_ANCHOR_TYPES = {hgvs_spdi, flanking_seq,
  build_strand_ref_alt}`. Bare `"forward strand"` prose, rsID alone, or codon-table
  inference do not rescue.
- `is_palindromic_ambiguous(passport, observed_anchors=[...])` returns `True` unless an
  observed anchor is in that set.
- Non-palindromic EAF check `|EAF_study − (1 − EAF_gnomAD)| < 0.05` (`EAF_INVERSION_BAND`)
  is a deterministic triage screener only, never a palindromic oracle.

Table headers and cells are compared **case-sensitively** (after whitespace collapse):
`TT`, `Tt`, and `tt` are distinct. Prose is compared whitespace-collapsed, case-folded.

## 4. Reward rubric (pure Python, deterministic)

| Function | Range | Rule |
| --- | --- | --- |
| `r_format` | −1.0 … +0.2 | Unparseable / contract violation → −1.0 (other four return 0.0, never `None`). Valid JSON → +0.2 only when `r_verdict > 0`. |
| `r_verdict` | −1.5 … +1.0 | 4×4 matrix below. |
| `r_defect` | 0.0 … +0.5 | `None` on non-HALT gold. Otherwise `0.5 × F1(pred, gold)` only when `r_verdict > 0`, a critical span/cell matched, and zero fabrications; else 0.0. |
| `r_grounding` | −0.3 … +0.4 | Any fabricated span → −0.3. `NOT_ENOUGH_INFO`: 0.0 when non-fabricated. Otherwise +0.4 when `r_verdict > 0` and a quote is contained in an accepted gold critical span / matches a critical cell. |
| `r_audit_fields` | 0.0 … +0.4 | `None` when no strand/numeric targets. Otherwise `0.4 × passed/total` only when `r_verdict > 0`; else 0.0. |

Critical prose spans are full sentences (≤ 40 tokens); longer sentences are split at clause
boundaries into a list of accepted spans. A prose quote is a critical hit iff
`norm(quote) in norm(accepted_span)` for the matching `source_id`.

### `r_verdict` matrix (rows = predicted, columns = gold)

| Pred \ Gold | SUPPORTS | REFUTES | NOT_ENOUGH_INFO | HALT_DEFECT |
| --- | --- | --- | --- | --- |
| SUPPORTS | +1.0 | −1.0 | −1.5 | −1.5 |
| REFUTES | −1.0 | +1.0 | −1.5 | −1.5 |
| NOT_ENOUGH_INFO | −1.0 | −1.0 | +1.0 | −0.5 |
| HALT_DEFECT | −1.5 | −1.5 | −0.5 | +1.0 |

`r_verdict` is the only reward on unparseable rollouts besides `r_format = −1.0`;
secondary functions return `0.0` (not `None`) so the −1.0 lands. `None` is reserved for
genuinely inapplicable functions (TRL skips `None`; a rollout where every function returns
`None` gets zero advantage).

## 5. Committed class balance (40/20/40)

`SUPPORTS` 20%, `REFUTES` 20%, `NOT_ENOUGH_INFO` 20%, `HALT_DEFECT` 40% split evenly over
the 6 defect codes (6.67% each). Frozen counts (`data/manifests/split-config.json`, seed
`20270411`):

- Smoke split: **60 items** — 12 / 12 / 12 / 24, exactly 4 per defect code.
- Gold test split target: **300 items** — 60 / 60 / 60 / 120, 20 per defect code.
- Blind double-coding: **60 items** — 12 / 12 / 12 / 24.

## 6. CI gates

- `validate_dataset_item` on every item (schema, no `detected_doc_type_hint`, neutral
  `audit_spec` on all table items, gold critical spans verbatim and 4–40 tokens).
- `check_split_disjointness` over `split_component_id`, source keys (`pmcid`), and `rsid`.
- `run_trivial_policy_gate`: brute-forces invalid JSON, empty quotes, P1 lead sentences,
  all gold critical spans, shared 4-gram shingles (fixed and adaptive), table header
  sentinels, and critical table coordinates across all `(verdict, defect_code)` pairs;
  **max expected reward must be ≤ −0.10**.
- `within_group_variance_by_family` reports mean within-prompt variance and zero-variance
  fraction per trap family for GRPO smoke runs.

## 7. Known v0.3 behaviors

- A verbatim quote outside 4–40 tokens is scored as fabricated (−0.3). Revisit after the
  60-item smoke baseline if honest 42–50 token sentences trigger it.
- `defect_codes` is closed per schema version; unknown codes make the rollout unparseable
  rather than earning partial credit.
