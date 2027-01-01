"""Mutation operator registry with disjoint train / held-out template families.

Every synthetic item records its ``mutation_operator`` id. Held-out templates are used
only in the smoke split and gold test split; the training split (Checkpoint 4) may use
only operators tagged ``split == "train"``. The two sets never overlap.
"""

from __future__ import annotations

from typing import Any

OPERATORS: dict[str, dict[str, str]] = {
    # --- held-out templates (smoke / gold only) ---
    "heldout.thesis_cover.v1": {"split": "heldout", "family": "PROVENANCE_UNVERIFIED"},
    "heldout.expected_id_mismatch.v1": {"split": "heldout", "family": "PROVENANCE_UNVERIFIED"},
    "heldout.corrigendum_title.v1": {"split": "heldout", "family": "PROVENANCE_UNVERIFIED"},
    "heldout.rsid_relabel.v1": {"split": "heldout", "family": "VARIANT_IDENTITY_MISMATCH"},
    "heldout.rsid_relabel_real_dbsnp.v1": {"split": "heldout", "family": "VARIANT_IDENTITY_MISMATCH"},
    "heldout.wrong_alt_allele.v1": {"split": "heldout", "family": "VARIANT_IDENTITY_MISMATCH"},
    "heldout.sv_conflation.v1": {"split": "heldout", "family": "VARIANT_IDENTITY_MISMATCH"},
    "heldout.header_duplicate.v1": {"split": "heldout", "family": "TABLE_DEFECT"},
    "heldout.missing_decisive_col.v1": {"split": "heldout", "family": "TABLE_DEFECT"},
    "heldout.shifted_col.v1": {"split": "heldout", "family": "TABLE_DEFECT"},
    "heldout.estimate_outside_ci.v1": {"split": "heldout", "family": "DATA_INCONSISTENCY"},
    "heldout.subgroup_sum_mismatch.v1": {"split": "heldout", "family": "DATA_INCONSISTENCY"},
    "heldout.nonpositive_se.v1": {"split": "heldout", "family": "DATA_INCONSISTENCY"},
    "heldout.direction_flip.v1": {"split": "heldout", "family": "REFUTES"},
    "heldout.arm_pooling_sentence.v1": {"split": "heldout", "family": "DESIGN_CONFOUNDING"},
    "heldout.hgvs_anchor.v1": {"split": "heldout", "family": "ANCHORED_PALINDROME"},
    # --- train templates (reserved for Checkpoint 4; must stay disjoint) ---
    "train.direction_flip_text.v1": {"split": "train", "family": "REFUTES"},
    "train.header_typo.v1": {"split": "train", "family": "TABLE_DEFECT"},
    "train.cell_drift.v1": {"split": "train", "family": "DATA_INCONSISTENCY"},
    "train.aliased_rsid.v1": {"split": "train", "family": "VARIANT_IDENTITY_MISMATCH"},
    "train.mixed_assay_sentence.v1": {"split": "train", "family": "DESIGN_CONFOUNDING"},
    "train.wrong_doi_header.v1": {"split": "train", "family": "PROVENANCE_UNVERIFIED"},
    "train.retraction_banner.v1": {"split": "train", "family": "PROVENANCE_UNVERIFIED"},
    "train.preprint_caveat.v1": {"split": "train", "family": "PROVENANCE_UNVERIFIED"},
    "train.erratum_replaced_table.v1": {"split": "train", "family": "PROVENANCE_UNVERIFIED"},
    "train.repeated_col_label.v1": {"split": "train", "family": "TABLE_DEFECT"},
    "train.shifted_col_alignment.v1": {"split": "train", "family": "TABLE_DEFECT"},
    "train.missing_decisive_col.v1": {"split": "train", "family": "TABLE_DEFECT"},
    "train.spdi_anchor.v1": {"split": "train", "family": "ANCHORED_PALINDROME"},
    "train.plus_strand_refalt_anchor.v1": {"split": "train", "family": "ANCHORED_PALINDROME"},
    "train.grch38_forward_refalt_anchor.v1": {"split": "train", "family": "ANCHORED_PALINDROME"},
}

HELDOUT_OPERATORS: frozenset[str] = frozenset(k for k, v in OPERATORS.items() if v["split"] == "heldout")
TRAIN_OPERATORS: frozenset[str] = frozenset(k for k, v in OPERATORS.items() if v["split"] == "train")


def operator_info(operator_id: str) -> dict[str, Any]:
    return dict(OPERATORS[operator_id])


def assert_smoke_operator(operator_id: str) -> None:
    if operator_id not in HELDOUT_OPERATORS:
        raise ValueError(f"Smoke items must use held-out operators, got {operator_id!r}")


def assert_train_operator(operator_id: str) -> None:
    if operator_id not in TRAIN_OPERATORS:
        raise ValueError(f"Train items must use train operators, got {operator_id!r}")
