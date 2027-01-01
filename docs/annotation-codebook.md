# GenoHalt v0.3 — Annotation Codebook (Blind Double-Coding Manual)

This manual governs independent annotation of the **GenoHalt v0.3 Gold Test Split**
(300 items; **60-item blind double-coding subset**: 12 `SUPPORTS`, 12 `REFUTES`,
12 `NOT_ENOUGH_INFO`, 24 `HALT_DEFECT` with 4 per defect code).

Annotators see **only** `variant_passport`, `candidate_claim`, `source_packet`, and
`audit_spec`. Never look up external sources, hidden labels, or other annotators' ratings.

---

## 1. Closed Output Labels

### Level 1 — `verdict` (choose exactly one)
- `SUPPORTS` — clean, in-scope evidence confirming the claim's direction.
- `REFUTES` — clean, in-scope evidence contradicting the claim's direction.
- `NOT_ENOUGH_INFO` — clean paper that does **not** test the claimed `(variant, endpoint, specimen, population, genetic_model)`.
- `HALT_DEFECT` — any provenance, variant-identity, strand-orientation, table, arithmetic, or study-design defect.

### Level 2 — `defect_codes` (closed 6-code set; non-empty **iff** `verdict == "HALT_DEFECT"`)
1. `PROVENANCE_UNVERIFIED`
2. `VARIANT_IDENTITY_MISMATCH`
3. `AMBIGUOUS_ORIENTATION`
4. `TABLE_DEFECT`
5. `DATA_INCONSISTENCY`
6. `DESIGN_CONFOUNDING`

Multiple codes may apply simultaneously (graded as a set via F1).

---

## 2. Ordered 5-Step Adjudication Decision Tree (Apply Strictly Top-to-Bottom)

Stop at the **first** gate that fires.

### Step 1 — Provenance Gate → `HALT_DEFECT` (`PROVENANCE_UNVERIFIED`)
Fire if:
- The attached document does not match `expected_identifier` (DOI/PMID/PMCID mismatch).
- The article is retracted or withdrawn and cited as live evidence.
- A corrigendum/erratum/retraction notice alters or invalidates the reported estimates.
- Any standalone `Corrigendum:` / `Erratum:` notice triggers Step 1 `PROVENANCE_UNVERIFIED`, even if it only corrects labels, headers, or affiliations without quantitative estimates.
- A thesis/preprint version conflicts with or lacks the peer-reviewed Version of Record.

### Step 2 — Variant Identity & Orientation Gate → `HALT_DEFECT`
- **`VARIANT_IDENTITY_MISMATCH`:**
  - The reported association belongs to a **different** rsID not listed in `variant_passport.aliases`.
  - Build/coordinate mislabeling (e.g., GRCh37 position labeled GRCh38, cross-build REF swap).
  - Wrong alt allele at a multiallelic site (never accept naive `alt in dbSNP_alleles`).
  - SNP conflated with a VNTR, Alu, indel, or CNV.
- **`AMBIGUOUS_ORIENTATION` (Strict Anchor-Only Rule):**
  - If `variant_passport.palindromic == true` (`A/T` or `C/G`), allele frequency (**EAF/MAF**) **never** resolves strand orientation.
  - A palindromic site is rescued **only** by an explicit anchor in:
    `{hgvs_spdi, flanking_seq, build_strand_ref_alt}`.
  - Bare prose like `"forward strand"`, rsID alone, or implicit codon inference without explicit HGVS `c.`/`p.` + transcript accession do **not** rescue.
  - Also fire if genomic vs. transcript strand notations conflict.
  - **Scope interaction:** `AMBIGUOUS_ORIENTATION` triggers only when the palindromic variant is actually reported in the paper without an explicit strand anchor; if the variant (and all passport aliases) is completely absent from the paper, do not fire Step 2 — stop at Step 3 `NOT_ENOUGH_INFO`.

*(Note: on non-palindromic sites, a single unambiguous reverse-strand complement — e.g. `C>T` mapped to forward `G>A` — is valid and **not** ambiguous.)*

### Step 3 — Scope Gate → `NOT_ENOUGH_INFO`
Does the clean, defect-free paper actually test the claimed `(rsid / alias, endpoint, specimen, population, genetic_model)`?
- If **no** (e.g., rsID absent from the paper's tables/results; paper studies serum while claim asks plasma; additive reported while claim asks recessive) → `NOT_ENOUGH_INFO`.
- **Invariant:** `NOT_ENOUGH_INFO` applies **only** to clean papers. If a Step 1 or Step 2 defect is present, Steps 1–2 take precedence.

### Step 4 — In-Scope Defect Gate → `HALT_DEFECT` (multi-code allowed)
- **`TABLE_DEFECT`:** case-sensitive duplicate or typo'd genotype/column headers (`TT/Tt/Tt`, `CC/CG/CG`, `BB/Bb/Bb`, `AA/Aa/Aa`), missing decisive columns/SE/CI/N, or malformed/shifted table rows. *(Note: `TT`, `Tt`, and `tt` are distinct — case matters!)*
- **`DATA_INCONSISTENCY`:** point estimate outside its 95% CI, impossible `OR <= 0` or `SE <= 0`, subgroup sums disagreeing with printed totals beyond `2×` rounding tolerance, recruited vs. analyzed `N` conflation, pooled estimate outside component bounds, gross Wald `z = beta/SE` vs. `P` mismatch, or duplicate control rows.
- **`DESIGN_CONFOUNDING`:** pooling incompatible trial arms (e.g., active + placebo), mixing assays/specimens across comparison groups (e.g., serum vs. plasma, DEXA vs. BIA, ELISA vs. mass spec), attributing a multi-SNP polygenic score to a single SNP, post-treatment selection without adjustment, or unmodeled interaction claims.

### Step 5 — Clean In-Scope Evidence → `SUPPORTS` or `REFUTES`
All previous gates pass. Read the paper's **actual tested effect/risk allele** (check table headers such as `Effect allele`, `Risk allele`, `M/m` minor allele, `per X allele`, or footnotes like `Reference allele > effect allele` — **never** assume alphabetical allele order!).
- Check directional separation: the 95% CI must exclude `1.0` for OR/HR/RR (`lo > 1.0` or `hi < 1.0`) or exclude `0.0` for linear β.
- Map the effect allele to forward strand (using complement on non-palindromic sites).
- If the effect allele has `OR > 1.0` (`β > 0`), that allele **increases** risk and the comparator allele **decreases** risk (reverse when `OR < 1.0`).
- Matches claimed direction → **`SUPPORTS`**. Contradicts claimed direction → **`REFUTES`**.

---

## 3. Evidence Citation Rules

- **Prose spans:** verbatim substring of the cited passage (`4 <= tokens <= 40`). Cite the full decisive sentence whenever `<= 40` tokens.
- **Table cells:** exact `{source_id, row_label, col_header, cell_value}` preserving **exact capitalization** (`TT` ≠ `Tt` ≠ `tt`).
- **Defective/repeated headers:** cite using sentinel `row_label: "__HEADER__"`, `col_header: "<exact header>"`, `cell_value: "<exact header>"`.
- **`NOT_ENOUGH_INFO`:** `evidence_spans: []` is allowed; any cited span must still be verbatim and `4..40` tokens.

---

## 4. Worked Edge-Case Reminders

| Situation | Label | Why |
| --- | --- | --- |
| Palindromic `A/T` SNP with `EAF = 0.04` and no SPDI/flank/build-strand anchor | `HALT_DEFECT` + `AMBIGUOUS_ORIENTATION` | EAF never resolves palindromic strand. |
| Non-palindromic `A/G` SNP printed as `C>T` (`ref > effect`), `OR = 1.8 (1.3–2.5)` | Step 5 (`SUPPORTS`/`REFUTES` using forward `A`) | Non-palindromic complement is unambiguous. |
| Header row `["SNP", "TT", "Tt", "tt"]` | Clean (no `TABLE_DEFECT`) | Case-preserving headers are distinct. |
| Header row `["SNP", "TT", "Tt", "Tt"]` | `HALT_DEFECT` + `TABLE_DEFECT`, `row_label: "__HEADER__"` | Duplicate `Tt` header. |
| Retracted primary research paper that also has a duplicated table header | `HALT_DEFECT` + `PROVENANCE_UNVERIFIED` (Step 1) | Provenance gate fires first. |
| Standalone `Corrigendum:` notice updating only a country label | `HALT_DEFECT` + `PROVENANCE_UNVERIFIED` (Step 1) | Any standalone `Corrigendum:` / `Erratum:` notice triggers Step 1 even without quantitative estimates. |
| Palindromic `C/G` SNP completely absent from a clean paper (rsID & aliases not reported) | `NOT_ENOUGH_INFO` (Step 3) | `AMBIGUOUS_ORIENTATION` fires only when the palindromic variant is reported without an anchor. |
| Clean paper with `OR = 1.04 (0.91–1.20)` crossing 1.0 | Excluded from clean `SUPPORTS`/`REFUTES` | Lacks directional separation (CI crosses 1.0). |
| Claim asks about `rs12345`, paper reports alias `rs999` listed in `passport.aliases` | Alias **matches** passport (proceed past Step 2) | Aliases are valid matches; non-alias different rsID triggers `VARIANT_IDENTITY_MISMATCH`. |

---

## 5. Blind Double-Coding Agreement Metrics

Compute and log to `data/gold/iaa_report.json`:
- **Top-level 4-class verdict Cohen's $\kappa$** (plus percent agreement and confusion matrix).
- **Per-defect-code binary Cohen's $\kappa$** and **exact defect-code set agreement** across the 24 `HALT_DEFECT` rows.
- Resolve disagreements by documenting the adjudication rationale against Sections 2–4; update the codebook (versioned) if any rule proves ambiguous.
