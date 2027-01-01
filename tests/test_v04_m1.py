"""Offline unit tests for GenoHalt v0.4 Milestone M1 (0 CU; never touches data/gold/).

Covers:
  - Sealed-gold guard extension for gold_v0.4 and double_code_60_v04_key in config.py
    and scripts/eval_hybrid_val.py.
  - Deterministic anchor_context derivation across all 4 anchor templates (incl. plus strand),
    omission on non-palindromic / unanchored / redacted prompts, and byte-for-byte JSON parity
    (sort_keys=True) across sft_warmstart_v0.4, train_v0.4_trl, baseline_runner/eval_val.py,
    and LlamaClient.build_audit_messages().
  - Bonus unambiguous EA header parsing (EA/OA, EA, test allele, effect/other, single-base
    Genotype/Allele) and strict rejection of unlabeled A1/A2 and multi-base genotype cells.
  - Step 3 absent-variant guard does NOT fire on hard present-variant wrong_endpoint NEI items.
  - Neutral re-query prompt contains no DESIGN_CONFOUNDING anchoring.
  - New held-out TABLE_DEFECT and DATA_INCONSISTENCY operators fire exact deterministic gates.
"""

from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))

import baseline_runner as BR  # noqa: E402
import eval_hybrid_val as EHV  # noqa: E402
from genohalt import contracts as C  # noqa: E402
from genohalt import cp4_v04_builder as B04  # noqa: E402
from genohalt.client.llama_client import LlamaClient, build_audit_messages  # noqa: E402
from genohalt.client.orchestrator import run_hybrid_audit  # noqa: E402
from genohalt.mutations import operators as MUT  # noqa: E402
from genohalt.train import config as CFG  # noqa: E402
from genohalt.verify import audit_item, fuse_verification_and_rollout  # noqa: E402
from genohalt.verify.identity import extract_palindromic_anchor  # noqa: E402


def _pal_passport() -> dict:
    return {
        "rsid": "rs123456",
        "gene": "FOO1",
        "aliases": [],
        "forward_alleles": ["A", "T"],
        "palindromic": True,
        "placements": {
            "GRCh37": {"chromosome": "1", "position": 1000, "ref": "A", "alts": ["T"]},
            "GRCh38": {"chromosome": "1", "position": 1000, "ref": "A", "alts": ["T"]},
        },
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.42}},
    }


def _nonpal_passport() -> dict:
    return {
        "rsid": "rs234567",
        "gene": "BAR1",
        "aliases": [],
        "forward_alleles": ["C", "T"],
        "palindromic": False,
        "placements": {
            "GRCh37": {"chromosome": "8", "position": 2000, "ref": "T", "alts": ["C"]},
            "GRCh38": {"chromosome": "8", "position": 2000, "ref": "T", "alts": ["C"]},
        },
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.30}},
    }


def test_sealed_gold_guards_v04():
    for blocked in (
        "data/gold/gold_v0.4.jsonl",
        "data/gold/double_code_60_v04_key.jsonl",
        str(ROOT / "data" / "gold" / "gold_v0.4.jsonl"),
        str(ROOT / "data" / "gold" / "double_code_60_v04_key.jsonl"),
    ):
        try:
            CFG.assert_no_sealed_gold_path(blocked)
            raise AssertionError(f"config.py failed to block {blocked}")
        except ValueError:
            pass
        CFG.assert_no_sealed_gold_path(blocked, allow_sealed_gold_final_eval=True)

        try:
            EHV.main(["--mode", "live", "--eval-file", blocked])
            raise AssertionError(f"eval_hybrid_val.py failed to block {blocked}")
        except ValueError:
            pass


def test_all_four_anchor_templates_and_anchor_context_parity():
    pp = _pal_passport()
    for name, sent in (
        ("heldout_hgvs", MUT.heldout_hgvs_anchor_sentence("rs123456", "NC_000001.11", 1000, "A", "T")),
        ("train_spdi", MUT.train_spdi_anchor_sentence("rs123456", "NC_000001.11", 999, "A", "T")),
        ("train_plus", MUT.train_plus_strand_refalt_anchor_sentence("rs123456", "A", "T")),
        ("train_fwd", MUT.train_grch38_forward_refalt_anchor_sentence("rs123456", "A", "T")),
    ):
        sp = {"passages": [{"span_id": "P1", "section": "Methods", "text": sent}], "tables": []}
        info = extract_palindromic_anchor(sp, pp)
        assert info["palindromic"] and info["anchored"], (name, info)
        assert info.get("forward_ref") == "A" and info.get("forward_alt") == "T", (name, info)
        ctx = C.derive_anchor_context(sp, pp)
        assert ctx is not None and ctx["forward_ref"] == "A" and ctx["forward_alt"] == "T"

    # Unanchored palindrome & bare "forward strand" -> anchor_context MUST be None
    sp_un = {"passages": [{"span_id": "P1", "section": "", "text": "We tested rs123456 on the forward strand with EAF=0.04."}], "tables": []}
    assert C.derive_anchor_context(sp_un, pp) is None
    # Non-palindromic -> anchor_context MUST be None
    assert C.derive_anchor_context({"passages": [{"span_id": "P1", "text": MUT.heldout_hgvs_anchor_sentence("rs234567", "NC_000008.11", 2000, "T", "C")}], "tables": []}, _nonpal_passport()) is None

    # Redacted prompt MUST omit anchor_context
    it = {
        "variant_passport": pp,
        "candidate_claim": {
            "claim_text": "The A allele at rs123456 increases the risk of type 2 diabetes.",
            "effect_allele_forward": "A",
            "comparator_allele_forward": "T",
            "phenotype": "type 2 diabetes",
            "claimed_direction": "increase",
        },
        "audit_spec": {"table_id": "T1", "row_scope": "all_rows", "col_name": "reported_effect", "metric_name": "reported_effect"},
        "source_packet": {
            "expected_identifier": "pmcid:PMC1",
            "document_header": {"title": "Study of type 2 diabetes", "pmcid": "PMC1", "license": "CC BY"},
            "passages": [{"span_id": "P1", "section": "", "text": MUT.train_plus_strand_refalt_anchor_sentence("rs123456", "A", "T")}],
            "tables": [{"table_id": "T1", "caption": "", "headers": ["SNP", "Risk allele", "OR (95% CI)"], "rows": [["rs123456", "A", "1.45 (1.18–1.78)"]]}],
        },
    }
    red = C.serialize_prompt_item(it, redact_source=True)
    assert "anchor_context" not in red and "source_packet" not in red
    full = C.serialize_prompt_item(it, redact_source=False)
    assert "anchor_context" in full and full["anchor_context"]["forward_ref"] == "A"

    # Byte-for-byte parity between eval_val (BR.build_messages) and LlamaClient.build_audit_messages
    m_br = BR.build_messages(it, redact_source=False, include_anchor_context=True)
    m_lc = build_audit_messages(it, strict_prompt_compat=True, include_anchor_context=True)
    assert m_br == m_lc
    # Opt-out omits anchor_context cleanly for historical v0.3.2 comparison
    m_no = BR.build_messages(it, redact_source=False, include_anchor_context=False)
    assert "anchor_context" not in json.loads(m_no[1]["content"])

    # Also verify real v0.4 train/sft/trl prompt parity on anchored-palindromic rows if built!
    sft_p = ROOT / "data" / "train" / "sft_warmstart_v0.4.jsonl"
    trl_p = ROOT / "data" / "train" / "train_v0.4_trl.jsonl"
    tr_p = ROOT / "data" / "train" / "train_v0.4.jsonl"
    if sft_p.exists() and trl_p.exists() and tr_p.exists():
        tr_by_id = {json.loads(l)["item_id"]: json.loads(l) for l in tr_p.read_text().splitlines() if l.strip()}
        trl_by_id = {json.loads(l)["item_id"]: json.loads(l) for l in trl_p.read_text().splitlines() if l.strip()}
        sft_rows = [json.loads(l) for l in sft_p.read_text().splitlines() if l.strip()]
        anc_checked = 0
        for srow in sft_rows:
            iid = srow["item_id"]
            it_tr = tr_by_id[iid]
            trow = trl_by_id[iid]
            m_sft = srow["messages"][:-1]
            m_trl = trow["prompt"]
            m_ev = BR.build_messages(it_tr, redact_source=False, include_anchor_context=True)
            m_cli = build_audit_messages(it_tr, strict_prompt_compat=True, include_anchor_context=True)
            assert m_sft == m_trl == m_ev == m_cli, f"Prompt mismatch on {iid}"
            if "anchor_context" in it_tr:
                anc_checked += 1
                assert "anchor_context" in json.loads(m_sft[1]["content"])
        assert anc_checked > 0, "Expected anchored-palindromic rows in sft_warmstart_v0.4.jsonl"


def test_bonus_unambiguous_ea_headers():
    pp = _nonpal_passport()  # forward C/T, complements G/A
    assert B04.parse_effect_allele_v04("PMC1", ["SNP", "EA/OA", "OR"], ["rs234567", "T/C", "1.4"], pp) == "T"
    # Reverse complement on non-palindromic site: G/A -> C/T (effect G -> C)
    assert B04.parse_effect_allele_v04("PMC1", ["SNP", "EA/OA", "OR"], ["rs234567", "G/A", "1.4"], pp) == "C"
    assert B04.parse_effect_allele_v04("PMC1", ["SNP", "EA", "OA", "OR"], ["rs234567", "C", "T", "1.4"], pp) == "C"
    assert B04.parse_effect_allele_v04("PMC1", ["SNP", "Test allele", "OR"], ["rs234567", "T", "1.4"], pp) == "T"
    assert B04.parse_effect_allele_v04("PMC1", ["SNP", "Effect/Other", "OR"], ["rs234567", "C/T", "1.4"], pp) == "C"
    assert B04.parse_effect_allele_v04("PMC1", ["SNP", "Genotype/Allele", "OR"], ["rs234567", "T", "1.4"], pp) == "T"
    # Multi-base genotype cell in Genotype/Allele MUST be rejected!
    assert B04.parse_effect_allele_v04("PMC1", ["SNP", "Genotype/Allele", "OR"], ["rs234567", "CT", "1.4"], pp) is None
    # Unlabeled bare A1/A2 without footnote verification MUST be rejected!
    assert B04.parse_effect_allele_v04("PMC999999", ["SNP", "A1", "A2", "OR"], ["rs234567", "C", "T", "1.4"], pp) is None
    # Reverse complement on palindromic site MUST be rejected!
    pal = _pal_passport()
    assert B04.parse_effect_allele_v04("PMC1", ["SNP", "EA/OA", "OR"], ["rs123456", "C/G", "1.4"], pal) is None


def test_step3_does_not_interfere_with_hard_present_nei_and_neutral_requery():
    pp = _nonpal_passport()
    hard_nei = {
        "variant_passport": pp,
        "candidate_claim": {
            "claim_text": "The C allele at rs234567 increases the risk of primary open-angle glaucoma.",
            "effect_allele_forward": "C",
            "comparator_allele_forward": "T",
            "phenotype": "primary open-angle glaucoma",
            "claimed_direction": "increase",
        },
        "audit_spec": {"table_id": "T1", "row_scope": "all_rows", "col_name": "reported_effect", "metric_name": "reported_effect"},
        "source_packet": {
            "expected_identifier": "pmcid:PMC12",
            "document_header": {"title": "GWAS of type 2 diabetes", "pmcid": "PMC12", "license": "CC BY"},
            "passages": [{"span_id": "P1", "section": "", "text": "We evaluated rs234567 for type 2 diabetes in 1000 cases."}],
            "tables": [{"table_id": "T1", "caption": "Type 2 diabetes results.", "headers": ["SNP", "Risk allele", "OR (95% CI)"], "rows": [["rs234567", "C", "1.45 (1.18–1.78)"]]}],
        },
    }
    rep = audit_item(hard_nei)
    assert rep.absent_variant is False
    assert rep.hard_defects == ()
    # Even if LLM wrongly emits VARIANT_IDENTITY_MISMATCH on a present-variant item, Step 3 MUST NOT veto it to NEI
    dec_var = fuse_verification_and_rollout(rep, "HALT_DEFECT", ["VARIANT_IDENTITY_MISMATCH"])
    assert dec_var.verdict == "HALT_DEFECT" and dec_var.defect_codes == ("VARIANT_IDENTITY_MISMATCH",)
    # Clean NEI decision from LLM is preserved untouched
    dec_nei = fuse_verification_and_rollout(rep, "NOT_ENOUGH_INFO", [])
    assert dec_nei.verdict == "NOT_ENOUGH_INFO" and dec_nei.defect_codes == ()

    # Patched neutral re-query prompt verification
    seen = []
    def mock_post(_url, payload, _timeout):
        seen.append(payload)
        if len(seen) == 1:
            js = json.dumps({"verdict": "HALT_DEFECT", "defect_codes": ["DATA_INCONSISTENCY"], "strand_resolution": {"paper_effect_allele": None, "mapped_forward_allele": None, "orientation_status": "NOT_STATED"}, "extracted_numbers": {"point_estimate": None}, "evidence_spans": [], "rationale": "Slip."})
        else:
            js = json.dumps({"verdict": "NOT_ENOUGH_INFO", "defect_codes": [], "strand_resolution": {"paper_effect_allele": None, "mapped_forward_allele": None, "orientation_status": "NOT_STATED"}, "extracted_numbers": {"point_estimate": None}, "evidence_spans": [], "rationale": "Wrong endpoint."})
        return 200, {"choices": [{"finish_reason": "stop", "message": {"reasoning_content": "Check", "content": js}}], "usage": {}}

    out = run_hybrid_audit(
        hard_nei["source_packet"], hard_nei["candidate_claim"], pp,
        audit_spec=hard_nei["audit_spec"], client=LlamaClient(post_json=mock_post), online=False,
    )
    assert out.llm_calls == 2 and out.verdict == "NOT_ENOUGH_INFO" and out.action == "requery_resolved"
    assert "DESIGN_CONFOUNDING" not in seen[1]["messages"][1]["content"]


def test_new_heldout_operators_fire_exact_gates():
    pp = _nonpal_passport()
    rng = random.Random(20270440)
    base_tbl = {
        "table_id": "T1",
        "caption": "Association results.",
        "headers": ["SNP", "Risk allele", "OR", "95% CI"],
        "rows": [
            ["rs234567", "C", "1.45", "1.18–1.78"],
            ["rs654321", "A", "1.12", "0.95–1.32"],
        ],
    }

    def _gate_of(tables):
        return audit_item({
            "variant_passport": pp,
            "audit_spec": {"table_id": "T1", "row_scope": "all_rows", "col_name": "OR", "metric_name": "OR"},
            "source_packet": {
                "expected_identifier": "pmcid:PMC1",
                "document_header": {"title": "Study of breast cancer", "pmcid": "PMC1", "license": "CC BY"},
                "passages": [{"span_id": "P1", "section": "", "text": "We evaluated rs234567 in breast cancer cohorts."}],
                "tables": tables,
            },
        }).hard_defects

    t_miss, *_ = MUT.heldout_missing_decisive_col_defect(copy.deepcopy(base_tbl), 0, "OR", rng)
    assert _gate_of([t_miss]) == ("TABLE_DEFECT",)

    t_shift, *_ = MUT.heldout_shifted_col_defect(copy.deepcopy(base_tbl), 0, "OR")
    assert _gate_of([t_shift]) == ("TABLE_DEFECT",)

    t_sub, *_ = MUT.heldout_subgroup_sum_mismatch_defect({"table_id": "T2", "headers": base_tbl["headers"], "rows": [["rs234567", "C", "1.45", "1.18–1.78"]]}, 0, rng)
    assert _gate_of([copy.deepcopy(base_tbl), t_sub]) == ("DATA_INCONSISTENCY",)

    t_se, *_ = MUT.heldout_nonpositive_se_defect(copy.deepcopy(base_tbl), 0, rng)
    assert _gate_of([t_se]) == ("DATA_INCONSISTENCY",)

    base_sp = {
        "expected_identifier": "pmcid:PMC1",
        "document_header": {"title": "Study of breast cancer", "pmcid": "PMC1", "license": "CC BY"},
        "passages": [{"span_id": "P1", "section": "", "text": "We evaluated rs234567 in breast cancer cohorts."}],
        "tables": [base_tbl],
    }
    sp_id, fake_id = MUT.heldout_expected_id_mismatch(copy.deepcopy(base_sp), 42)
    assert fake_id != "pmcid:PMC1"
    assert audit_item({"variant_passport": pp, "audit_spec": {"table_id": "T1", "row_scope": "all_rows", "col_name": "OR", "metric_name": "OR"}, "source_packet": sp_id}).hard_defects == ("PROVENANCE_UNVERIFIED",)
    sp_ct, new_t = MUT.heldout_corrigendum_title(copy.deepcopy(base_sp), 0)
    assert new_t.startswith("Corrigendum: ")
    assert audit_item({"variant_passport": pp, "audit_spec": {"table_id": "T1", "row_scope": "all_rows", "col_name": "OR", "metric_name": "OR"}, "source_packet": sp_ct}).hard_defects == ("PROVENANCE_UNVERIFIED",)
    sp_ct_to = copy.deepcopy(base_sp)
    sp_ct_to["document_header"]["title"] = "Corrigendum to Association of Foo with Bar"
    assert audit_item({"variant_passport": pp, "audit_spec": {"table_id": "T1", "row_scope": "all_rows", "col_name": "OR", "metric_name": "OR"}, "source_packet": sp_ct_to}).hard_defects == ("PROVENANCE_UNVERIFIED",)

    # Unvetted supplemental-material disclaimer caught by Gate 1
    sp_unv = copy.deepcopy(base_sp)
    sp_unv["passages"][0]["text"] = "This content has not been vetted by the publisher and may not have been peer-reviewed."
    assert audit_item({"variant_passport": pp, "audit_spec": {"table_id": "T1", "row_scope": "all_rows", "col_name": "OR", "metric_name": "OR"}, "source_packet": sp_unv}).hard_defects == ("PROVENANCE_UNVERIFIED",)

    # heldout.nonpositive_se.v1 inserts SE immediately adjacent to 95% CI
    wide_tbl = {
        "table_id": "T1",
        "caption": "Association results.",
        "headers": ["SNP", "Risk allele", "OR", "95% CI", "P-value", "MAF"],
        "rows": [["rs234567", "C", "1.45", "1.18–1.78", "0.001", "0.22"]],
    }
    t_se_adj, _, col_se_adj, _ = MUT.heldout_nonpositive_se_defect(copy.deepcopy(wide_tbl), 0, rng)
    assert col_se_adj == "SE"
    assert t_se_adj["headers"].index("SE") == t_se_adj["headers"].index("95% CI") + 1

    # Cross-strand incompatible allele pair (C/A on C/T SNP) caught by Gate 2; valid strand pairs (C/T, G/A) pass
    pair_tbl = {
        "table_id": "T1",
        "caption": "Association results.",
        "headers": ["SNP", "EA/OA", "OR", "95% CI"],
        "rows": [["rs234567", "C/T", "1.45", "1.18–1.78"]],
    }
    assert _gate_of([pair_tbl]) == ()
    pair_tbl_rev = copy.deepcopy(pair_tbl); pair_tbl_rev["rows"][0][1] = "G/A"
    assert _gate_of([pair_tbl_rev]) == ()
    res_wa = MUT.heldout_wrong_alt_allele_defect(copy.deepcopy(pair_tbl), 0, pp, rng)
    assert res_wa is not None and _gate_of([res_wa[0]]) == ("VARIANT_IDENTITY_MISMATCH",)
    res_sv = MUT.heldout_sv_conflation_defect(copy.deepcopy(pair_tbl), 0, rng)
    assert res_sv is not None and _gate_of([res_sv[0]]) == ("VARIANT_IDENTITY_MISMATCH",)

    # Endpoint cleanup for 'people with ' and ' and the risk factors' + garbled phrase rejections
    from genohalt.harvest import endpoints as EP
    assert EP.normalize_endpoint("people with gout") is None or "people with" not in (EP.normalize_endpoint("people with gout") or "").lower()
    assert EP.normalize_endpoint("people with type 2 diabetes") == "type 2 diabetes"
    assert EP.normalize_endpoint("myocardial infarction and the risk factors") == "myocardial infarction"
    for bad_ep in (
        "million veteran program NAFLD analytic",
        "protection against wet age-related macular degeneration",
        "survival of multiple myeloma",
        "SLE with discoid rash and in SLE",
        "ICD10 l50: urticaria",
        "grapefruit intake and its potential link to obesity",
        "leprosy per se",
        "diverticulitis but not diverticulosis",
    ):
        assert EP.normalize_endpoint(bad_ep) is None, f"Should reject garbled endpoint: {bad_ep!r}"

    # Regression: 'Non risk allele' preceding 'Risk allele3' MUST return G, never A (dc-v04b-023)
    import genohalt.smoke_builder as SB
    pp_ag = {"rsid": "rs6677604", "forward_alleles": ["A", "G"], "palindromic": False}
    assert SB.parse_effect_allele(["Marker", "Non risk allele", "Risk allele3", "OR"], ["rs6677604", "A", "G", "2.19"], pp_ag) == "G"
    assert SB.parse_effect_allele(["Marker", "Non-effect allele", "Effect allele", "OR"], ["rs6677604", "A", "G", "2.19"], pp_ag) == "G"

    # Regression: mixed Minor/major + IGAP Non-effect/effect AND multi-outcome pipe conflict (dc-v04b-019/028)
    assert B04._has_mixed_allele_convention(
        ["SNPb", "Minor/major allele", "APOE ε4 carriers | OR (CI, 95%)", "IGAP studya | Non-effect/effect alleles"],
        "APOE ε4 carriers | OR (CI, 95%)",
    ) is True
    assert B04._has_pipe_endpoint_conflict(
        "Atopic march | OR",
        "eczema alone and asthma alone",
        ["SNP", "Atopic march | OR", "Eczema, no asthma | OR", "Asthma, no eczema | OR"],
    ) is True


def test_v04d_regressions():
    """Fix 7 offline regression suite covering all v0.4c IAA fixes (Fixes 1-6)."""
    import genohalt.smoke_builder as SB
    from genohalt.harvest import endpoints as EP, or_quarantine as OQ
    from genohalt.train.config import assert_no_sealed_gold_path

    # Fix 1a: Published Results skipped in favor of Current Analysis (PMC5295011 pattern)
    hdr_pub = [
        "SNP", "Non Risk/Risk Allele | Published Results", "OR (95% CI) | Published Results",
        "Frequency | Current Analysis", "OR (95% CI) | Current Analysis", "p-Value | Current Analysis",
    ]
    row_pub = ["rs4607103", "C/T", "1.09 (1.03–1.15)", "0.38", "0.89 (0.73–1.10)", "0.28"]
    re_pub = B04._reextract_allelic_or_from_row(hdr_pub, row_pub)
    assert re_pub is not None and re_pub["col"] == "OR (95% CI) | Current Analysis"
    assert abs(re_pub["est"] - 0.89) < 1e-6 and re_pub["ci_excludes_one"] is False
    pp_ct = {"rsid": "rs4607103", "forward_alleles": ["C", "T"], "palindromic": False}
    assert B04.parse_effect_allele_v04("PMC5295011", hdr_pub, row_pub, pp_ct) is None

    # Fix 1b: High-risk allele in previous studies + OR heterozygous/homozygous skipped (PMC3031883 pattern)
    hdr_prev = [
        "SNP", "Alleles", "High-risk allele in previous studies", "MAF cases", "MAF controls",
        "OR heterozygous (95% CI)", "OR homozygous (95% CI)", "P-value",
    ]
    row_prev = ["rs4779584", "C/T", "T", "0.18", "0.23", "0.76 (0.64–0.90)", "0.58 (0.42–0.80)", "0.001"]
    assert B04._reextract_allelic_or_from_row(hdr_prev, row_prev) is None
    assert SB.parse_effect_allele(hdr_prev, row_prev, pp_ct) is None

    # Fix 2: EAF-vs-gnomAD inversion quarantine (PMC7310679 & PMC13836603 patterns + pass + near-0.5 skip)
    cand_731 = {"pmcid": "PMC7310679", "table_id": "T1", "row_idx": 0, "rsid": "rs76182733", "col": "OR", "est": 5.68}
    art_731 = {"pmcid": "PMC7310679", "tables": [{"table_id": "T1", "headers": ["SNP", "EA", "Stage 1 | EAF", "OR"], "rows": [["rs76182733", "G", "0.01", "5.68"]]}]}
    pp_731 = {
        "rsid": "rs76182733", "forward_alleles": ["A", "G"], "palindromic": False,
        "placements": {"GRCh38": {"chromosome": "2", "position": 236518238, "ref": "G", "alts": ["A"]}},
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.0083, "OTH": 0.0109, "EAS": 0.1167}},
    }
    hits_731 = OQ.check_eaf_gnomad_mismatch(cand_731, art_731, pp_731, "G")
    assert len(hits_731) == 1 and hits_731[0]["printed_eaf"] == 0.01

    art_731_ok = {"pmcid": "PMC7310679", "tables": [{"table_id": "T1", "headers": ["SNP", "EA", "Stage 1 | EAF", "OR"], "rows": [["rs76182733", "A", "0.01", "5.68"]]}]}
    assert OQ.check_eaf_gnomad_mismatch(cand_731, art_731_ok, pp_731, "A") == []

    cand_138 = {"pmcid": "PMC13836603", "table_id": "T1", "row_idx": 0, "rsid": "rs72808316", "col": "OR", "est": 0.34}
    art_138 = {"pmcid": "PMC13836603", "tables": [{"table_id": "T1", "headers": ["SNP", "Discovery | EA/OA", "Discovery | EAF", "OR"], "rows": [["rs72808316", "T/C", "0.14", "0.34"]]}]}
    pp_138 = {
        "rsid": "rs72808316", "forward_alleles": ["C", "T"], "palindromic": False,
        "placements": {"GRCh38": {"chromosome": "2", "position": 52788837, "ref": "T", "alts": ["C"]}},
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.1485, "EAS": 0.0584}},
    }
    assert len(OQ.check_eaf_gnomad_mismatch(cand_138, art_138, pp_138, "T")) == 1

    # Near-0.5 site must be skipped cleanly (uninformative)
    pp_half = {**pp_138, "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.49, "EAS": 0.52}}}
    art_half = {"pmcid": "PMC1", "tables": [{"table_id": "T1", "headers": ["SNP", "EA", "EAF", "OR"], "rows": [["rs72808316", "T", "0.48", "1.2"]]}]}
    assert OQ.check_eaf_gnomad_mismatch(cand_138, art_half, pp_half, "T") == []

    # Fix 3: Table-caption strict priority over GWAS Catalog & article title + trailing "defined"
    art_gdm = {
        "pmcid": "PMC3454322", "pmid": "111",
        "title": "Meta-Analysis of Common Type 2 Diabetes Risk Variants with Gestational Diabetes",
        "tables": [{"table_id": "T1", "caption": "Results of the pooled data analyses for the 9 studied polymorphisms and gestational diabetes mellitus risk."}],
    }
    ep_gdm = EP.extract_endpoint_for_table(art_gdm, "T1", pmid="111", gwas_traits_by_pmid={"111": ["type 2 diabetes"]})
    assert ep_gdm is not None and ep_gdm["source"] == "table_caption" and ep_gdm["endpoint"] == "gestational diabetes mellitus"

    art_tan = {
        "pmcid": "PMC5940788", "pmid": "222",
        "title": "Genome-wide study of non-melanoma skin cancer",
        "tables": [{"table_id": "T1", "caption": "Genome-wide association and replication for ease of skin tanning"}],
    }
    ep_tan = EP.extract_endpoint_for_table(art_tan, "T1", pmid="222", gwas_traits_by_pmid={"222": ["non-melanoma skin cancer"]})
    assert ep_tan is not None and ep_tan["source"] == "table_caption" and ep_tan["endpoint"] == "ease of skin tanning"
    assert EP.normalize_endpoint("CKD defined") is None
    assert EP.normalize_endpoint("chronic kidney disease defined") == "chronic kidney disease"

    # Fix 4: Case-only / biomarker / symptom table rejection + duplicate identical OR across opposing alleles
    assert B04._is_case_only_or_biomarker_table({"caption": "The effects of SNPs on PSA level (ng/mL) in men with PSA 3-10 ng/mL and prostate cancer.", "headers": []})
    assert B04._is_case_only_or_biomarker_table({"caption": "Association with COVID-19 signs and symptoms in community patients and ICU patients", "headers": []})
    assert B04._is_case_only_or_biomarker_table({"caption": "DEPDC5 variations between chronic HCV-infected patients and cirrhotic HCV-infected patients", "headers": []})
    tbl_dup_or = {
        "headers": ["SNP", "Allele", "OR (95% CI)"],
        "rows": [["rs5998152", "G", "1.456 (1.10–1.92)"], ["", "T", "1.456 (1.10–1.92)"]],
    }
    assert B04._has_duplicate_or_across_alleles(tbl_dup_or, 0, "rs5998152", 2, 1.456) is True

    # Fix 5: Reject JATS colspan count/(%) and multi-stratum panel repeats; require allele column for natural DATA
    tbl_colspan = {
        "headers": ["Characteristics", "Cases | n = 83", "Cases | n = 83", "Controls | n = 256", "Controls | n = 256", "p Value"],
        "rows": [["rs1", "12", "(14.5)", "40", "(15.6)", "0.80"], ["rs2", "30", "(36.1)", "80", "(31.2)", "0.40"]],
    }
    assert B04._is_jats_colspan_or_multistratum_dup(tbl_colspan, "Cases | n = 83") is True
    tbl_stratum = {
        "headers": ["SNP", "Effect on PSA", "Low Risk (N = 684) | 95% CI", "Effect on PSA", "High (N = 226) | 95% CI"],
        "rows": [["rs1", "0.1", "0.01-0.2", "0.3", "0.1-0.5"]],
    }
    assert B04._is_jats_colspan_or_multistratum_dup(tbl_stratum, "Effect on PSA") is True
    assert B04._has_explicit_allele_column(["SNP", "OR (95% CI)", "p-value"]) is False
    assert B04._has_explicit_allele_column(["SNP", "Risk allele", "OR (95% CI)"]) is True

    # Fix 6: Sealed-gold guard blocks double_code_60_v04d_key.jsonl
    blocked = False
    try:
        assert_no_sealed_gold_path("data/gold/double_code_60_v04d_key.jsonl")
    except ValueError:
        blocked = True
    assert blocked, "double_code_60_v04d_key.jsonl must be blocked by assert_no_sealed_gold_path"


def test_v04e_regressions():
    """Fix A/C offline regression suite: spliced passages, 0 section leak, 4 thesis_cover templates,
    direction-inverting endpoints, Lewy casing, adjacent generic wide headers, and severity guard."""
    import random
    from genohalt.harvest import endpoints as EP
    from genohalt.mutations import operators as MUT
    from genohalt.verify.provenance import check_provenance

    # Fix A1-A2: splice_sentence_randomized preserves len(passages), section=="", embeds inside real paragraph
    passages = [
        {"span_id": "P1", "section": "Introduction", "text": "Genome-wide studies examine complex diseases. Cohorts were recruited from clinics."},
        {"span_id": "P2", "section": "Results", "text": "Significant associations emerged on chromosome 1. Replication confirmed the signal."},
        {"span_id": "P3", "section": "Methods", "text": "DNA was genotyped on SNP arrays. Quality control removed low-call samples."},
        {"span_id": "P4", "section": "Discussion", "text": "Our findings highlight biological pathways. Functional follow-up is warranted."},
    ]
    rng = random.Random(42)
    sent = MUT.thesis_cover_sentence("rs123456", template_idx=1)
    spliced, sid = MUT.splice_sentence_randomized(passages, sent, rng, max_passage_chars=1800)
    assert len(spliced) == 4, f"expected 4 passages, got {len(spliced)}"
    assert all(p["section"] == "" for p in spliced), "non-empty section survived splicing"
    host = next(p for p in spliced if p["span_id"] == sid)
    assert sent in host["text"] and len(host["text"]) > len(sent) + 20

    # Trim safety: huge host passage still keeps injected sentence intact and <= max_passage_chars
    big_passages = [{"span_id": "P1", "section": "Methods", "text": " ".join([f"Background sentence number {i} describes cohort processing." for i in range(40)])}]
    spliced_big, sid_big = MUT.splice_sentence_randomized(big_passages, sent, random.Random(7), max_passage_chars=400)
    assert len(spliced_big) == 1 and sent in spliced_big[0]["text"] and len(spliced_big[0]["text"]) <= 400
    assert spliced_big[0]["section"] == ""

    # Fix A3: All 4 thesis_cover_sentence templates are distinct, fire Gate 1, and have 0 train 4-gram overlap
    tc_tmpls = [MUT.thesis_cover_sentence("rs777888", template_idx=i) for i in range(4)]
    assert len(set(tc_tmpls)) == 4
    for t in tc_tmpls:
        sp = {"expected_identifier": "pmcid:PMC1", "document_header": {"pmcid": "PMC1", "title": "Study"}, "passages": [{"span_id": "P1", "section": "", "text": f"Intro sentence here. {t}"}], "tables": []}
        res = check_provenance({"source_packet": sp})
        assert any(f.code == "PROVENANCE_UNVERIFIED" for f in res.findings), f"Gate 1 missed: {t!r}"
    assert MUT.check_template_fourgram_disjointness() == []

    # Fix C1: direction-inverting endpoints rejected; Lewy casing restored
    assert EP.normalize_endpoint("resistance to mycobacterium tuberculosis infection") is None
    assert EP.normalize_endpoint("protective against type 2 diabetes") is None
    assert EP.normalize_endpoint("lewy body dementia") == "Lewy body dementia"

    # Fix C2: adjacent generic wide headers (study, Genetic model) rejected as JATS colspan
    tbl_wide = {
        "headers": ["polymorphism", "study", "study", "Genetic model", "Genetic model", "OR", "95%CI", "P"],
        "rows": [["rs1", "A", "B", "dominant", "A vs G", "1.2", "1.0-1.4", "0.04"]],
    }
    assert B04._is_jats_colspan_or_multistratum_dup(tbl_wide, "study") is True
    assert B04._is_jats_colspan_or_multistratum_dup(tbl_wide, "Genetic model") is True

    # Fix C3: mild-to-severe severity table rejected
    assert B04._is_case_only_or_biomarker_table({"caption": "Association with progression from mild or asymptomatic to more severe COVID-19", "headers": []}) is True

    # Fix A4: check_passage_metadata_shortcuts detects leaks cleanly
    clean_it = {"gold": {"verdict": "SUPPORTS", "critical_prose_spans": []}, "mutation_operator": "natural", "source_packet": {"passages": spliced}}
    assert B04.check_passage_metadata_shortcuts([clean_it])["passed"] is True
    bad_sec = {"gold": {"verdict": "HALT_DEFECT", "critical_prose_spans": []}, "mutation_operator": "heldout.thesis_cover.v1", "source_packet": {"passages": [{"span_id": "P1", "section": "Front matter", "text": sent}]}}
    assert B04.check_passage_metadata_shortcuts([bad_sec])["passed"] is False

    # Unicode scientific-notation EAF parsing (PMC8459317 / rs781661531: "7 × 10−4")
    from genohalt.harvest import or_quarantine as OQ
    assert abs(OQ._parse_eaf_cell("7 × 10−4", "EAF") - 7e-4) < 1e-12
    assert abs(OQ._parse_eaf_cell("7x10^-4", "EAF") - 7e-4) < 1e-12


def test_sft_clean_cot_and_strand_consistency():
    """Verify 0/360 algebraic <think> contradictions, exact strand_resolution, full grader pass,
    and zero truncation across all 900 rows of sft_warmstart_v0.4.jsonl, plus unchanged TRL SHA-256."""
    import hashlib
    import re
    from genohalt import cp4_builder as B, grader as G

    comp = str.maketrans("ACGT", "TGCA")
    # Synthetic unit check: opposite allele + REVERSE_COMPLEMENT
    syn_item = {
        "item_id": "syn-rc-opp",
        "variant_passport": {"rsid": "rs100", "aliases": [], "forward_alleles": ["C", "T"], "palindromic": False},
        "candidate_claim": {
            "effect_allele_forward": "T",
            "comparator_allele_forward": "C",
            "phenotype": "asthma",
            "claimed_direction": "decrease",
        },
        "source_packet": {
            "tables": [{"table_id": "T1", "headers": ["SNP", "Risk allele", "OR (95% CI)"], "rows": [["rs100", "G", "1.40 (1.15-1.70)"]]}],
            "passages": [],
        },
        "gold": {
            "verdict": "SUPPORTS",
            "defect_codes": [],
            "critical_prose_spans": [],
            "critical_table_cells": [{"source_id": "T1", "row_label": "rs100", "col_header": "OR (95% CI)"}],
            "audit_targets": {"point_estimate": {"expected": 1.4, "tol": 0.01}, "ci_low": {"expected": 1.15, "tol": 0.01}, "ci_high": {"expected": 1.7, "tol": 0.01}},
            "strand_target": None,
        },
    }
    think = B04.make_terse_think_v04(syn_item)
    ans = json.loads(B._build_assistant_json(syn_item))
    assert ans["strand_resolution"] == {"paper_effect_allele": "G", "mapped_forward_allele": "C", "orientation_status": "COMPLEMENT_MAPPED"}
    assert "Paper allele G maps via reverse complement to forward C." in think
    assert "opposite allele T has inverted direction decrease" in think
    assert "claim says T decrease (matches) -> SUPPORTS." in think

    trl_p = ROOT / "data" / "train" / "train_v0.4_trl.jsonl"
    sft_p = ROOT / "data" / "train" / "sft_warmstart_v0.4.jsonl"
    tr_p = ROOT / "data" / "train" / "train_v0.4.jsonl"
    if not (trl_p.exists() and sft_p.exists() and tr_p.exists()):
        return

    trl_sha = hashlib.sha256(trl_p.read_bytes()).hexdigest()
    assert trl_sha == "289f393b9dcc39d4d09085364fd2a080c5cdfc628240d9d30eb20dddf8c02c27", f"TRL SHA changed: {trl_sha}"

    tr_by_id = {json.loads(l)["item_id"]: json.loads(l) for l in tr_p.read_text().splitlines() if l.strip()}
    sft_rows = [json.loads(l) for l in sft_p.read_text().splitlines() if l.strip()]
    assert len(sft_rows) == 900

    same_pat = re.compile(r"OR=([0-9.]+), 95% CI \[[^]]+\] excludes 1\.0 \((\w+) for ([ACGT]) on .+?\); claim says ([ACGT]) (\w+) \((\w+)\) -> (SUPPORTS|REFUTES)\.")
    opp_pat = re.compile(r"OR=([0-9.]+), 95% CI \[[^]]+\] excludes 1\.0 \((\w+) for ([ACGT]) on .+?\), so opposite allele ([ACGT]) has inverted direction (\w+); claim says ([ACGT]) (\w+) \((\w+)\) -> (SUPPORTS|REFUTES)\.")
    sr_count = 0
    rc_count = 0
    opp_count = 0
    for row in sft_rows:
        assert row["est_total_tokens"] <= 6144, f"Exceeded token cap on {row['item_id']}"
        it = tr_by_id[row["item_id"]]
        asst = row["messages"][-1]["content"]
        br = G.grade_completion(asst, it)
        assert br.parse_error is None, f"parse_error on {row['item_id']}: {br}"
        assert br.r_verdict > 0, f"bad verdict on {row['item_id']}: {br}"
        if it["gold"]["verdict"] != "NOT_ENOUGH_INFO":
            assert br.critical_hit, f"missing critical_hit on {row['item_id']}: {br}"
        payload = json.loads(asst.split("</think>", 1)[1].strip())
        assert payload["verdict"] == it["gold"]["verdict"]
        assert payload["defect_codes"] == it["gold"]["defect_codes"]
        st = it["gold"].get("strand_target")
        if st and st.get("orientation_status") is not None:
            assert payload["strand_resolution"]["mapped_forward_allele"] == st["mapped_forward_allele"]
            assert payload["strand_resolution"]["orientation_status"] == st["orientation_status"]
        if it["gold"]["verdict"] in ("SUPPORTS", "REFUTES"):
            sr_count += 1
            assert br.r_audit_fields == G.R_AUDIT_FIELDS_MAX, f"sub-max r_audit_fields on {row['item_id']}: {br}"
            sr = payload["strand_resolution"]
            pfwd = sr["mapped_forward_allele"]
            orient = sr["orientation_status"]
            if orient == "COMPLEMENT_MAPPED":
                rc_count += 1
                assert sr["paper_effect_allele"] == pfwd.translate(comp)
            else:
                assert sr["paper_effect_allele"] == pfwd
            think_txt = asst.split("</think>", 1)[0]
            m_same = same_pat.search(think_txt)
            m_opp = opp_pat.search(think_txt)
            assert bool(m_same) ^ bool(m_opp), f"Unparsed SR <think> on {row['item_id']}: {think_txt}"
            if m_same:
                est_s, pdir, pea, cea, cdir, mw, v = m_same.groups()
                assert pea == cea == pfwd
                assert pdir == ("increase" if float(est_s) > 1.0 else "decrease")
                assert (v == "SUPPORTS") == (pdir == cdir)
                assert mw == ("matches" if v == "SUPPORTS" else "contradicts")
            else:
                opp_count += 1
                est_s, pdir, pea, cea, c_act, cea2, cdir, mw, v = m_opp.groups()
                assert pea == pfwd and cea == cea2 and cea != pea
                assert pdir == ("increase" if float(est_s) > 1.0 else "decrease")
                assert c_act == ("decrease" if pdir == "increase" else "increase")
                assert (v == "SUPPORTS") == (c_act == cdir)
                assert mw == ("matches" if v == "SUPPORTS" else "contradicts")
    assert sr_count == 360 and opp_count > 0 and rc_count > 0, f"Unexpected counts: sr={sr_count} opp={opp_count} rc={rc_count}"


if __name__ == "__main__":
    test_sealed_gold_guards_v04()
    test_all_four_anchor_templates_and_anchor_context_parity()
    test_bonus_unambiguous_ea_headers()
    test_step3_does_not_interfere_with_hard_present_nei_and_neutral_requery()
    test_new_heldout_operators_fire_exact_gates()
    test_v04d_regressions()
    test_v04e_regressions()
    test_sft_clean_cot_and_strand_consistency()
    print("test_v04_m1: all checks passed")
