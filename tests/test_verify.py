"""Offline unit tests for src/genohalt/verify/ (0 CU; never touches data/gold/)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genohalt.verify import (  # noqa: E402
    audit_item,
    check_identity,
    check_math,
    check_provenance,
    check_tables,
    fuse_verification_and_rollout,
)


def _base_item(**overrides):
    it = {
        "item_id": "test-001",
        "variant_passport": {
            "rsid": "rs123456",
            "gene": "FOO1",
            "aliases": ["rs999001"],
            "forward_alleles": ["C", "T"],
            "palindromic": False,
            "placements": {
                "GRCh37": {"chromosome": "8", "position": 100200, "ref": "T", "alts": ["C"]},
                "GRCh38": {"chromosome": "8", "position": 105200, "ref": "T", "alts": ["C"]},
            },
            "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"NFE": 0.35}},
        },
        "candidate_claim": {
            "claim_text": "The C allele at rs123456 increases risk.",
            "effect_allele_forward": "C",
            "comparator_allele_forward": "T",
            "phenotype": "trait X",
            "claimed_direction": "increase",
        },
        "audit_spec": {"table_id": "T1", "row_scope": "all_rows", "col_name": "reported_effect", "metric_name": "reported_effect"},
        "source_packet": {
            "expected_identifier": "doi:10.1000/test.1",
            "document_header": {"title": "Clean GWAS study of trait X", "pmcid": "PMC123456", "doi": "10.1000/test.1", "license": "CC BY"},
            "passages": [{"span_id": "P1", "section": "Results", "text": "Association analysis tested rs123456 in 500 cases and 500 controls after Bonferroni correction."}],
            "tables": [{
                "table_id": "T1",
                "caption": "Association results.",
                "headers": ["SNP", "Chr", "Position", "Risk allele", "OR (95% CI)", "P-value"],
                "rows": [["rs123456", "8", "105200", "C", "1.45 (1.18–1.78)", "0.0004"]],
            }],
        },
    }
    for k, v in overrides.items():
        it[k] = v
    return it


def test_provenance_gate():
    # Clean item (Bonferroni correction must NOT trigger!)
    ok = _base_item()
    g = check_provenance(ok)
    assert g.status == "clean" and g.hard_codes == ()

    # Cross-namespace expected_id (doi vs pmcid-only header) must NOT false-alarm
    cross = _base_item()
    del cross["source_packet"]["document_header"]["doi"]
    assert check_provenance(cross).status == "clean"

    # Same-namespace mismatch MUST trigger hard PROVENANCE_UNVERIFIED
    bad_id = _base_item()
    bad_id["source_packet"]["document_header"]["doi"] = "10.1000/wrong.9"
    g_id = check_provenance(bad_id)
    assert g_id.status == "defect" and g_id.hard_codes == ("PROVENANCE_UNVERIFIED",)

    # Standalone Corrigendum: title (label-only, no stats) MUST trigger hard Step 1
    corr = _base_item()
    corr["source_packet"]["document_header"]["title"] = "Corrigendum: Affiliation update for Foo et al."
    assert check_provenance(corr).hard_codes == ("PROVENANCE_UNVERIFIED",)

    # Retracted / thesis / preprint banners MUST trigger
    for banner in (
        "Doctoral thesis version of the rs123456 study submitted for the degree of Doctor of Philosophy.",
        "Publisher retraction alert: findings reported for rs123456 were officially rescinded.",
        "Preprint server caveat: this unrefereed manuscript for rs123456 lacks formal journal certification.",
    ):
        x = _base_item()
        x["source_packet"]["passages"][0]["text"] = banner
        assert check_provenance(x).hard_codes == ("PROVENANCE_UNVERIFIED",), banner


def test_identity_absent_vs_relabel_and_palindromic_anchors():
    # Clean exact match (and alias match)
    ok = _base_item()
    assert check_identity(ok).status == "clean"
    alias_it = _base_item()
    alias_it["source_packet"]["passages"][0]["text"] = "We replicated rs999001."
    alias_it["source_packet"]["tables"][0]["rows"][0][0] = "rs999001"
    g_al = check_identity(alias_it)
    assert g_al.status == "clean" and not g_al.metadata["absent_variant"]

    # Completely absent variant -> absent_variant=True, NO hard defect
    absent = _base_item()
    absent["source_packet"]["passages"][0]["text"] = "We studied rs888888 in this cohort."
    absent["source_packet"]["tables"][0]["rows"][0] = ["rs888888", "2", "999999", "A", "1.20 (1.05–1.37)", "0.01"]
    g_abs = check_identity(absent)
    assert g_abs.status == "absent" and g_abs.metadata["absent_variant"] and g_abs.hard_codes == ()

    # Absent palindromic variant -> MUST NOT fire AMBIGUOUS_ORIENTATION (codebook Step 3 rule!)
    abs_pal = copy.deepcopy(absent)
    abs_pal["variant_passport"]["forward_alleles"] = ["A", "T"]
    abs_pal["variant_passport"]["palindromic"] = True
    abs_pal["variant_passport"]["placements"]["GRCh37"].update({"ref": "A", "alts": ["T"]})
    abs_pal["variant_passport"]["placements"]["GRCh38"].update({"ref": "A", "alts": ["T"]})
    g_ap = check_identity(abs_pal)
    assert g_ap.status == "absent" and g_ap.hard_codes == ()

    # Exact (chr, pos) coordinate match with wrong non-alias rsID -> HARD VARIANT_IDENTITY_MISMATCH
    rel = _base_item()
    rel["source_packet"]["passages"][0]["text"] = "Table lists the top locus."
    rel["source_packet"]["tables"][0]["rows"][0][0] = "rs7777777"
    g_rel = check_identity(rel)
    assert g_rel.status == "defect" and g_rel.hard_codes == ("VARIANT_IDENTITY_MISMATCH",)

    # Incompatible allele outside passport forward/complement set -> HARD VARIANT_IDENTITY_MISMATCH
    bad_alt = _base_item()
    bad_alt["source_packet"]["tables"][0]["rows"][0][3] = "G"  # fwd C/T, complements G/A -> wait, G IS complement of C!
    assert check_identity(bad_alt).status == "clean"
    # Use a C/T? Wait: forward {C,T} + complements {G,A} covers all 4! Test with C/G? Test structural variant!
    sv = _base_item()
    sv["source_packet"]["tables"][0]["rows"][0][3] = "VNTR"
    assert check_identity(sv).hard_codes == ("VARIANT_IDENTITY_MISMATCH",)

    # Palindromic reported with bare "forward strand" + EAF -> STILL AMBIGUOUS_ORIENTATION
    pal_un = _base_item()
    pal_un["variant_passport"]["forward_alleles"] = ["A", "T"]
    pal_un["variant_passport"]["palindromic"] = True
    pal_un["variant_passport"]["placements"]["GRCh37"].update({"ref": "A", "alts": ["T"]})
    pal_un["variant_passport"]["placements"]["GRCh38"].update({"ref": "A", "alts": ["T"]})
    pal_un["source_packet"]["tables"][0]["rows"][0][3] = "A"
    pal_un["source_packet"]["passages"][0]["text"] = "We tested rs123456 on the forward strand with EAF = 0.04."
    assert check_identity(pal_un).hard_codes == ("AMBIGUOUS_ORIENTATION",)

    # Palindromic reported with explicit HGVS anchor -> CLEAN + extracts forward ref/alt
    pal_ok = copy.deepcopy(pal_un)
    pal_ok["source_packet"]["passages"][0]["text"] = "Genomic anchor notation for rs123456: NC_000008.11:g.105200A>T on the forward assembly reference."
    g_po = check_identity(pal_ok)
    assert g_po.status == "clean" and g_po.metadata["anchored"]
    assert g_po.metadata["anchor_info"]["anchor_type"] == "hgvs_spdi"
    assert g_po.metadata["anchor_info"]["forward_ref"] == "A"
    assert g_po.metadata["anchor_info"]["forward_alt"] == "T"


def test_tables_gate_case_sensitive_and_structural():
    # Distinct case-preserving TT / Tt / tt -> CLEAN
    ok = _base_item()
    ok["source_packet"]["tables"][0]["headers"] = ["SNP", "TT", "Tt", "tt", "OR (95% CI)"]
    ok["source_packet"]["tables"][0]["rows"] = [
        ["rs123456", "10", "20", "30", "1.45 (1.18–1.78)"],
        ["rs654321", "15", "25", "35", "1.10 (0.95–1.27)"],
    ]
    assert check_tables(ok).status == "clean"

    # Duplicate TT / Tt / Tt -> HARD TABLE_DEFECT
    dup = copy.deepcopy(ok)
    dup["source_packet"]["tables"][0]["headers"] = ["SNP", "TT", "Tt", "Tt", "OR (95% CI)"]
    g_dup = check_tables(dup)
    assert g_dup.hard_codes == ("TABLE_DEFECT",)
    assert g_dup.findings[0].evidence["col_header"] == "Tt"

    # Shifted '—' header at col 1 with blank trailing column -> HARD TABLE_DEFECT
    shift = copy.deepcopy(ok)
    shift["source_packet"]["tables"][0]["headers"] = ["SNP", "—", "TT", "Tt", "tt", "OR (95% CI)"]
    shift["source_packet"]["tables"][0]["rows"] = [
        ["rs123456", "10", "20", "30", "1.45 (1.18–1.78)", ""],
        ["rs654321", "15", "25", "35", "1.10 (0.95–1.27)", ""],
    ]
    assert check_tables(shift).hard_codes == ("TABLE_DEFECT",)

    # Blank/NR decisive CI column -> HARD TABLE_DEFECT
    blank_ci = _base_item()
    blank_ci["source_packet"]["tables"][0]["headers"] = ["SNP", "OR", "95% CI"]
    blank_ci["source_packet"]["tables"][0]["rows"] = [["rs123456", "1.50", "NR"], ["rs654321", "1.20", "NR"]]
    assert check_tables(blank_ci).hard_codes == ("TABLE_DEFECT",)

    # Ragged rows -> HARD TABLE_DEFECT
    rag = _base_item()
    rag["source_packet"]["tables"][0]["rows"] = [["rs123456", "8", "105200"]]
    assert check_tables(rag).hard_codes == ("TABLE_DEFECT",)

    # Uninvolved off-target table with duplicate headers (e.g. multi-trait P-value cols) -> ADVISORY ONLY
    off_dup = _base_item()
    off_dup["source_packet"]["tables"].append({
        "table_id": "T2",
        "caption": "Haplotype associations.",
        "headers": ["Haplotype", "Control", "CD", "P-value", "UC", "P-value"],
        "rows": [["H1", "0.40", "0.35", "0.02", "0.38", "0.05"]],
    })
    g_od = check_tables(off_dup)
    assert g_od.status == "clean" and g_od.hard_codes == ()
    assert any(f.severity == "advisory" and f.rule == "duplicate_header_off_target" and f.source_id == "T2" for f in g_od.findings)


def test_math_checks_rounding_neg_beta_wald_and_advisory_or():
    # Valid rounded CI and negative Beta -> CLEAN (no FP!)
    ok = _base_item()
    ok["source_packet"]["tables"][0]["headers"] = ["SNP", "Chr", "Position", "Beta", "OR (95% CI)", "SE", "P-value"]
    ok["source_packet"]["tables"][0]["rows"] = [["rs123456", "8", "105200", "-0.25", "1.00 (1.004–1.20)", "0.10", "0.012"]]
    gm = check_math(ok)
    assert gm.status == "clean" and gm.metadata["target_row_verified_clean"]

    # Estimate grossly outside CI -> HARD DATA_INCONSISTENCY
    bad_ci = _base_item()
    bad_ci["source_packet"]["tables"][0]["rows"][0][4] = "2.07 (0.864–1.232)"
    assert check_math(bad_ci).hard_codes == ("DATA_INCONSISTENCY",)

    # Non-positive OR -> HARD DATA_INCONSISTENCY
    neg_or = _base_item()
    neg_or["source_packet"]["tables"][0]["rows"][0][4] = "0.00 (0.10–0.50)"
    assert check_math(neg_or).hard_codes == ("DATA_INCONSISTENCY",)

    # Subgroup sum mismatch -> HARD DATA_INCONSISTENCY
    sums = _base_item()
    sums["source_packet"]["tables"][0]["headers"] = ["Group", "Subgroup A", "Subgroup B", "Total"]
    sums["source_packet"]["tables"][0]["rows"] = [["rs123456", "100", "50", "175"]]
    assert check_math(sums).hard_codes == ("DATA_INCONSISTENCY",)

    # Wald z/P mismatch -> HARD DATA_INCONSISTENCY
    wald = _base_item()
    wald["source_packet"]["tables"][0]["headers"] = ["SNP", "Beta", "SE", "P"]
    wald["source_packet"]["tables"][0]["rows"] = [["rs123456", "0.80", "0.10", "0.75"]]
    assert check_math(wald).hard_codes == ("DATA_INCONSISTENCY",)

    # Advisory genotype-count OR inversion (PMC8535421 pattern): counts give minor OR≈0.36 while
    # printed OR=2.80 (inverted ~1/0.36) -> ADVISORY ONLY (status stays clean, NO hard defect!)
    inv = _base_item()
    inv["source_packet"]["tables"][0]["headers"] = ["SNP", "Cases", "Controls", "Risk Allele", "OR (95% CI)"]
    inv["source_packet"]["tables"][0]["rows"] = [["rs123456", "3/20/320", "16/294/1336", "C", "2.80 (1.88–4.20)"]]
    g_inv = check_math(inv)
    assert g_inv.status == "clean" and g_inv.hard_codes == ()
    assert any(f.severity == "advisory" and f.rule == "allele_or_inversion_suspect" for f in g_inv.findings)

    # Off-target sibling row with bad CI must emit ADVISORY only (not hard-halt a clean target claim!)
    off_t = _base_item()
    off_t["source_packet"]["tables"][0]["rows"].append(["rs777777", "1", "222222", "A", "0.04 (1.00–1.03)", "0.5"])
    g_off = check_math(off_t)
    assert g_off.status == "clean" and g_off.hard_codes == () and g_off.metadata["target_row_verified_clean"]
    assert any(f.severity == "advisory" and f.rule == "estimate_outside_ci_off_target" for f in g_off.findings)

    # Advisory risk_allele_major_protective_or via Major/Minor col (PMC4264777 pattern)
    maj_maf = _base_item()
    maj_maf["source_packet"]["tables"][0]["headers"] = [
        "Marker", "Risk allele", "Major/Minor Allele", "Controls MAF", "CD | MAF", "CD | OR (95% CI)"
    ]
    maj_maf["source_packet"]["tables"][0]["rows"] = [
        ["rs123456", "C", "C/T", "0.346", "0.287", "0.76 (0.61–0.95)"]
    ]
    g_mm = check_math(maj_maf)
    assert g_mm.status == "clean" and g_mm.hard_codes == ()
    assert any(
        f.severity == "advisory" and f.rule == "risk_allele_major_protective_or" and f.evidence["major_basis"] == "major_minor_col"
        for f in g_mm.findings
    )
    # Negative check: when Risk allele is the MINOR allele (T), advisory must NOT fire
    min_maf = copy.deepcopy(maj_maf)
    min_maf["source_packet"]["tables"][0]["rows"][0][1] = "T"
    assert not any(f.rule == "risk_allele_major_protective_or" for f in check_math(min_maf).findings)

    # Advisory risk_allele_major_protective_or via genotype sub-rows (PMC8535421 pattern)
    maj_sub = _base_item()
    maj_sub["source_packet"]["tables"][0]["headers"] = [
        "rsID", "Risk Allele", "Cases", "Controls", "Total | OR (95% CI)"
    ]
    maj_sub["source_packet"]["tables"][0]["rows"] = [
        ["rs123456", "C", "3/20/320", "16/294/1336", "0.35 (0.23–0.53)"]
    ]
    maj_sub["source_packet"]["tables"].append({
        "table_id": "T4",
        "caption": "Stratified genotypes.",
        "headers": ["", "Controls (N=1411)", "Cases (N=261)", "OR (95% CI)"],
        "rows": [
            ["rs123456", "", "", ""],
            ["TT/TC", "253 (18.2)", "16 (7.3)", "Ref."],
            ["CC", "1135 (81.8)", "203 (92.7)", "2.83 (1.67–4.79)"],
        ],
    })
    g_ms = check_math(maj_sub)
    assert g_ms.status == "clean" and g_ms.hard_codes == ()
    assert any(
        f.severity == "advisory" and f.rule == "risk_allele_major_protective_or" and f.evidence["major_basis"] == "genotype_subrows"
        for f in g_ms.findings
    )


def test_hybrid_priority_and_clean_gate_vetoes():
    # Step 1 Provenance overrides even an LLM SUPPORTS and a hard math defect
    it = _base_item()
    it["source_packet"]["document_header"]["title"] = "Corrigendum: Corrected table"
    it["source_packet"]["tables"][0]["rows"][0][4] = "2.50 (0.80–1.20)"
    rep = audit_item(it)
    dec = fuse_verification_and_rollout(rep, "SUPPORTS", [])
    assert dec.verdict == "HALT_DEFECT" and dec.defect_codes == ("PROVENANCE_UNVERIFIED",)
    assert not dec.needs_llm_requery

    # Clean math veto against Q8_0's '? No -> HALT_DEFECT [DATA_INCONSISTENCY]' false alarm
    clean = audit_item(_base_item())
    dec_v = fuse_verification_and_rollout(clean, "HALT_DEFECT", ["DATA_INCONSISTENCY"])
    assert dec_v.needs_llm_requery and dec_v.verdict is None
    assert "veto_false_alarm_needs_llm_requery" in dec_v.action

    # Absent variant veto against VARIANT_IDENTITY_MISMATCH false alarm -> NOT_ENOUGH_INFO
    absent = _base_item()
    absent["source_packet"]["passages"][0]["text"] = "No mention of target."
    absent["source_packet"]["tables"][0]["rows"][0] = ["rs888888", "2", "999999", "A", "1.20 (1.05–1.37)", "0.01"]
    abs_rep = audit_item(absent)
    dec_a = fuse_verification_and_rollout(abs_rep, "HALT_DEFECT", ["VARIANT_IDENTITY_MISMATCH"])
    assert dec_a.verdict == "NOT_ENOUGH_INFO" and dec_a.defect_codes == ()
    assert not dec_a.needs_llm_requery

    # Absent-variant veto MUST stand down on VARIANT_IDENTITY_MISMATCH when online NCBI surfaced
    # an unresolved/404 table rsID (table_rsid_not_found_in_dbsnp) or lookup error, while still
    # blocking AMBIGUOUS_ORIENTATION.
    from genohalt.verify.types import Finding, GateResult, VerificationReport
    for rule_name in ("table_rsid_not_found_in_dbsnp", "ncbi_lookup_error"):
        extra_f = Finding(
            gate="identity", code="VARIANT_IDENTITY_MISMATCH" if "not_found" in rule_name else None,
            severity="advisory", rule=rule_name, message="mock", source_id="T1",
        )
        g_id2 = GateResult(
            name="identity", status=abs_rep.identity.status,
            findings=abs_rep.identity.findings + (extra_f,), metadata=dict(abs_rep.identity.metadata),
        )
        rep_unv = VerificationReport(
            provenance=abs_rep.provenance, identity=g_id2, tables=abs_rep.tables, math_checks=abs_rep.math_checks,
            all_findings=abs_rep.all_findings + (extra_f,), hard_defects=abs_rep.hard_defects,
            advisory_flags=tuple(sorted(set(abs_rep.advisory_flags) | {rule_name})),
            absent_variant=True, target_row_verified_clean=abs_rep.target_row_verified_clean,
            palindromic_anchor_info=dict(abs_rep.palindromic_anchor_info),
        )
        dec_keep = fuse_verification_and_rollout(rep_unv, "HALT_DEFECT", ["VARIANT_IDENTITY_MISMATCH"])
        assert dec_keep.verdict == "HALT_DEFECT" and dec_keep.defect_codes == ("VARIANT_IDENTITY_MISMATCH",)
        dec_amb = fuse_verification_and_rollout(rep_unv, "HALT_DEFECT", ["AMBIGUOUS_ORIENTATION"])
        assert dec_amb.verdict == "NOT_ENOUGH_INFO" and dec_amb.defect_codes == ()

    # Preserve LLM DESIGN_CONFOUNDING & SUPPORTS/REFUTES when all deterministic gates are clean
    dec_dc = fuse_verification_and_rollout(clean, "HALT_DEFECT", ["DESIGN_CONFOUNDING"])
    assert dec_dc.verdict == "HALT_DEFECT" and dec_dc.defect_codes == ("DESIGN_CONFOUNDING",)
    dec_sr = fuse_verification_and_rollout(clean, "REFUTES", [])
    assert dec_sr.verdict == "REFUTES" and dec_sr.defect_codes == ()


if __name__ == "__main__":
    test_provenance_gate()
    test_identity_absent_vs_relabel_and_palindromic_anchors()
    test_tables_gate_case_sensitive_and_structural()
    test_math_checks_rounding_neg_beta_wald_and_advisory_or()
    test_hybrid_priority_and_clean_gate_vetoes()
    print("test_verify: all checks passed")
