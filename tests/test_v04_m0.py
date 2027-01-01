"""Offline unit tests for GenoHalt v0.4 Milestone M0 modules (0 CU; never touches data/gold/).

Covers:
  - harvest/endpoints.py: canonical extraction (GWAS Catalog, <article-title>, <caption>),
    normalization (2-8 words, British->US spelling, acronym/eponym casing), strict rejection
    of "the reported phenotype" and noisy fragments, multi-label family classification,
    pairwise distractor disjointness (no MI vs CAD, no T1D vs T2D, no oncology vs heme,
    zero shared distinctive tokens), and paper-text exclusion.
  - harvest/or_quarantine.py: check_math() quarantine for allele_or_inversion_suspect
    (PMC8535421 genotype-count pattern) and risk_allele_major_protective_or (PMC4264777
    Major/Minor MAF pattern + genotype sub-row fallback), row-exact scoping (duplicate
    row labels do not cross-contaminate), and clean rows passing untouched.
  - harvest/v04_harvest.py: extended EA header parsing, genetic-model & specimen tagging.
"""

from __future__ import annotations

import copy
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genohalt.harvest import endpoints as EP  # noqa: E402
from genohalt.harvest import or_quarantine as OQ  # noqa: E402
from genohalt.harvest import v04_harvest as VH  # noqa: E402


def test_endpoint_normalization_and_rejection():
    # Valid canonical endpoints (2-8 words, clean casing)
    assert EP.normalize_endpoint("Type 2 diabetes") == "type 2 diabetes"
    assert EP.normalize_endpoint("Crohn's disease") == "Crohn's disease"
    assert EP.normalize_endpoint("Risk of coronary artery disease") == "coronary artery disease"
    assert EP.normalize_endpoint("Breast cancer risk") == "breast cancer"
    assert EP.normalize_endpoint("Aneurysmal subarachnoid haemorrhage") == "aneurysmal subarachnoid hemorrhage"
    assert EP.normalize_endpoint("Cardiomegaly (PheCode 416)") is None  # 1 word after stripping parenthetical
    assert EP.normalize_endpoint("Primary open-angle glaucoma") == "primary open-angle glaucoma"
    assert EP.normalize_endpoint("Chronic kidney disease (CKD)") == "chronic kidney disease"
    assert EP.normalize_endpoint("LDL cholesterol") == "LDL cholesterol"
    assert EP.normalize_endpoint("Age-related macular degeneration") == "age-related macular degeneration"

    # Strict rejections: placeholder, 1-word, >8 words, SNP/study/population noise, unknown family
    assert EP.normalize_endpoint("the reported phenotype") is None
    assert EP.normalize_endpoint("The Reported Phenotype") is None
    assert EP.normalize_endpoint("asthma") is None  # < 2 words
    assert EP.normalize_endpoint("diabetes") is None
    assert EP.normalize_endpoint("type 2 diabetes mellitus with severe chronic complications and hypertension") is None  # > 8 words
    assert EP.normalize_endpoint("rs123456 coronary artery disease") is None
    assert EP.normalize_endpoint("breast cancer in Chinese population") is None
    assert EP.normalize_endpoint("breast cancer GWAS") is None
    assert EP.normalize_endpoint("association of breast cancer") == "breast cancer"
    assert EP.normalize_endpoint("multiple traits") is None
    assert EP.normalize_endpoint("blue widget syndrome") is None  # unclassified family
    assert EP.normalize_endpoint("the present study") is None


def test_extract_endpoint_priority_sources():
    art = {
        "pmcid": "PMC999999",
        "pmid": "12345678",
        "title": "Genome-Wide Association Study of Coronary Artery Disease in European Adults",
        "tables": [
            {"table_id": "T1", "caption": "Table 1. Association of SNPs with type 2 diabetes risk.", "headers": [], "rows": []},
            {"table_id": "T2", "caption": "Baseline characteristics.", "headers": [], "rows": []},
        ],
    }
    # 1. GWAS Catalog takes priority when PMID is seeded
    ep_gwas = EP.extract_endpoint_for_table(art, "T2", gwas_traits_by_pmid={"12345678": ["rheumatoid arthritis"]})
    assert ep_gwas is not None and ep_gwas["source"] == "gwas_catalog"
    assert ep_gwas["endpoint"] == "rheumatoid arthritis"
    assert "autoimmune_inflammatory" in ep_gwas["families"]

    # 2. Table caption overrides generic article title when caption states a clean distinct endpoint
    ep_cap = EP.extract_endpoint_for_table(art, "T1")
    assert ep_cap is not None and ep_cap["source"] == "table_caption"
    assert ep_cap["endpoint"] == "type 2 diabetes"

    # 3. Article title used cleanly when caption has no endpoint
    ep_title = EP.extract_endpoint_for_table(art, "T2")
    assert ep_title is not None and ep_title["source"] == "article_title"
    assert ep_title["endpoint"] == "coronary artery disease"

    # 4. Improved title patterns surfaced by M0 benchmark
    cases = [
        ("Impact of pharmacogenetics on aspirin resistance: a systematic review", "aspirin resistance"),
        ("Interactions of SNPs in Folate Metabolism Related Genes on Prostate Cancer Aggressiveness in Europeans", "prostate cancer"),
        ("Polymorphisms within Autophagy-Related Genes as Susceptibility Biomarkers for Multiple Myeloma: A Meta-Analysis", "multiple myeloma"),
        ("Genome-Wide Association Study of Breast Density among Women of African Ancestry", "breast density"),
        ("Do GWAS-Identified Risk Variants for Chronic Lymphocytic Leukemia Influence Overall Patient Survival?", "chronic lymphocytic leukemia"),
        ("Genetic variation in NFE2L2 is associated with outcome following aneurysmal subarachnoid haemorrhage", "aneurysmal subarachnoid hemorrhage"),
        ("Polymorphism in autophagy-related genes LRP1 and CAPZA1 may promote gastric mucosal atrophy", "gastric mucosal atrophy"),
    ]
    for title, expected in cases:
        got = EP.extract_endpoint_for_table({"pmcid": "PMC1", "title": title, "tables": []})
        assert got is not None, f"Failed to extract from: {title!r}"
        assert got["endpoint"] == expected, f"Title {title!r}: got {got['endpoint']!r}, expected {expected!r}"

    # 5. Unextractable article returns None (never falls back to placeholder)
    empty = EP.extract_endpoint_for_table({"pmcid": "PMC0", "title": "Methods and Software Pipeline Overview", "tables": []})
    assert empty is None


def test_distractor_disjointness_and_selection():
    # Forbidden semantic aliases & conflicting family pairs
    assert not EP.endpoints_are_disjoint("myocardial infarction", "coronary artery disease")
    assert not EP.endpoints_are_disjoint("type 2 diabetes", "type 1 diabetes")
    assert not EP.endpoints_are_disjoint("type 2 diabetes", "body mass index")  # metabolic vs anthropometric conflict
    assert not EP.endpoints_are_disjoint("breast cancer", "prostate cancer")
    assert not EP.endpoints_are_disjoint("breast cancer", "chronic lymphocytic leukemia")  # oncology vs heme conflict
    assert not EP.endpoints_are_disjoint("ischemic stroke", "atrial fibrillation")  # cardio vs cardio/neuro
    assert not EP.endpoints_are_disjoint("Alzheimer's disease", "major depressive disorder")  # neuro vs psych conflict
    assert not EP.endpoints_are_disjoint("Crohn's disease", "ulcerative colitis")
    assert not EP.endpoints_are_disjoint("rheumatoid arthritis", "knee osteoarthritis")  # autoimm vs msk conflict
    assert not EP.endpoints_are_disjoint("atopic dermatitis", "bronchial asthma")  # Wait: derm vs resp? Let's verify:
    assert not EP.endpoints_are_disjoint("atopic dermatitis", "psoriasis")  # derm vs autoimm/derm conflict
    assert not EP.endpoints_are_disjoint("unknown widget", "type 2 diabetes")  # unclassified rejected

    # Clearly disjoint cross-category pairs MUST pass
    assert EP.endpoints_are_disjoint("coronary artery disease", "primary open-angle glaucoma")
    assert EP.endpoints_are_disjoint("type 2 diabetes", "bipolar disorder")
    assert EP.endpoints_are_disjoint("Crohn's disease", "nonsyndromic cleft palate")
    assert EP.endpoints_are_disjoint("breast cancer", "age-related hearing loss")
    assert EP.endpoints_are_disjoint("chronic kidney disease", "androgenetic alopecia")

    # Every curated distractor seed must normalize cleanly and have >= 1 family
    for seed in EP.CURATED_DISTRACTOR_SEEDS:
        norm = EP.normalize_endpoint(seed)
        assert norm is not None, f"Curated seed failed normalize_endpoint: {seed!r}"
        assert EP.classify_endpoint_families(norm), f"Curated seed has no family: {seed!r}"

    bank = EP.build_distractor_bank(["primary open-angle glaucoma", "type 2 diabetes", "Crohn's disease"])
    rng = random.Random(20270411)
    picked = EP.select_disjoint_distractor(
        "coronary artery disease",
        bank,
        paper_text="We studied coronary artery disease and comorbid type 2 diabetes in adults.",
        rng=rng,
        prefer_empirical=True,
    )
    assert picked is not None
    assert picked["endpoint"] != "type 2 diabetes"  # excluded both by conflict AND by paper_text
    assert EP.endpoints_are_disjoint("coronary artery disease", picked["endpoint"])


def _passport(rsid: str = "rs123456") -> dict:
    return {
        "rsid": rsid,
        "gene": "FOO1",
        "aliases": [],
        "forward_alleles": ["C", "T"],
        "palindromic": False,
        "placements": {
            "GRCh37": {"chromosome": "8", "position": 100200, "ref": "T", "alts": ["C"]},
            "GRCh38": {"chromosome": "8", "position": 105200, "ref": "T", "alts": ["C"]},
        },
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.35}},
    }


def test_or_mismatch_quarantine_filter():
    pp = _passport("rs123456")
    # 1. Clean row passes untouched
    clean_art = {
        "pmcid": "PMC10",
        "title": "Clean study of type 2 diabetes",
        "tables": [{
            "table_id": "T1",
            "caption": "Association results.",
            "headers": ["SNP", "Risk allele", "Major/Minor Allele", "Controls MAF", "Case MAF", "OR (95% CI)"],
            "rows": [["rs123456", "T", "C/T", "0.346", "0.415", "1.34 (1.08–1.67)"]],
        }],
    }
    clean_cand = {"pmcid": "PMC10", "table_id": "T1", "row_idx": 0, "rsid": "rs123456", "row_label": "rs123456", "col": "OR (95% CI)", "est": 1.34, "has_ea_hint": True, "ci_excludes_one": True}

    # 2. allele_or_inversion_suspect (counts give minor OR≈0.36 while printed OR=2.80)
    inv_art = {
        "pmcid": "PMC20",
        "title": "Inversion study",
        "tables": [{
            "table_id": "T2",
            "caption": "Genotypes.",
            "headers": ["SNP", "Cases", "Controls", "Risk Allele", "OR (95% CI)"],
            "rows": [["rs123456", "3/20/320", "16/294/1336", "C", "2.80 (1.88–4.20)"]],
        }],
    }
    inv_cand = {"pmcid": "PMC20", "table_id": "T2", "row_idx": 0, "rsid": "rs123456", "row_label": "rs123456", "col": "OR (95% CI)", "est": 2.80, "has_ea_hint": True, "ci_excludes_one": True}

    # 3. risk_allele_major_protective_or via Major/Minor col (PMC4264777 pattern)
    maj_art = copy.deepcopy(clean_art)
    maj_art["pmcid"] = "PMC30"
    maj_art["tables"][0]["rows"] = [
        ["SharedLabel", "rs123456", "T", "C/T", "0.346", "0.415", "1.34 (1.08–1.67)"],
        ["SharedLabel", "rs123456", "C", "C/T", "0.346", "0.287", "0.76 (0.61–0.95)"],
    ]
    maj_art["tables"][0]["headers"] = ["Study", "SNP", "Risk allele", "Major/Minor Allele", "Controls MAF", "Case MAF", "OR (95% CI)"]
    # Row 0 is clean; row 1 triggers risk_allele_major_protective_or despite identical row_label!
    maj_c0 = {"pmcid": "PMC30", "table_id": "T1", "row_idx": 0, "rsid": "rs123456", "row_label": "SharedLabel", "col": "OR (95% CI)", "est": 1.34, "has_ea_hint": True, "ci_excludes_one": True}
    maj_c1 = {"pmcid": "PMC30", "table_id": "T1", "row_idx": 1, "rsid": "rs123456", "row_label": "SharedLabel", "col": "OR (95% CI)", "est": 0.76, "has_ea_hint": True, "ci_excludes_one": True}

    # 4. risk_allele_major_protective_or via genotype sub-rows in a SEPARATE table (PMC8535421 pattern)
    sub_art = {
        "pmcid": "PMC40",
        "title": "Subrow study",
        "tables": [
            {
                "table_id": "T2",
                "caption": "Main results.",
                "headers": ["rsID", "Risk Allele", "Cases", "Controls", "OR (95% CI)"],
                "rows": [["rs123456", "C", "3/20/320", "16/294/1336", "0.35 (0.23–0.53)"]],
            },
            {
                "table_id": "T4",
                "caption": "Stratified.",
                "headers": ["", "Controls (N=1411)", "Cases (N=261)", "OR (95% CI)"],
                "rows": [
                    ["rs123456", "", "", ""],
                    ["TT/TC", "253 (18.2)", "16 (7.3)", "Ref."],
                    ["CC", "1135 (81.8)", "203 (92.7)", "2.83 (1.67–4.79)"],
                ],
            },
        ],
    }
    sub_cand = {"pmcid": "PMC40", "table_id": "T2", "row_idx": 0, "rsid": "rs123456", "row_label": "rs123456", "col": "OR (95% CI)", "est": 0.35, "has_ea_hint": True, "ci_excludes_one": True}

    # 5. Hard math defect row excluded from clean pool
    hard_art = copy.deepcopy(clean_art)
    hard_art["pmcid"] = "PMC50"
    hard_art["tables"][0]["rows"][0][5] = "2.50 (1.08–1.67)"
    hard_cand = {"pmcid": "PMC50", "table_id": "T1", "row_idx": 0, "rsid": "rs123456", "row_label": "rs123456", "col": "OR (95% CI)", "est": 2.50, "has_ea_hint": True, "ci_excludes_one": True}

    articles = {a["pmcid"]: a for a in (clean_art, inv_art, maj_art, sub_art, hard_art)}
    cands = [clean_cand, inv_cand, maj_c0, maj_c1, sub_cand, hard_cand]

    with tempfile.TemporaryDirectory() as td:
        out_csv = Path(td) / "q.csv"
        res = OQ.quarantine_clean_candidates(cands, articles, {"rs123456": pp}, out_csv=out_csv)
        assert res["checked"] == 6
        assert res["clean_count"] == 2  # PMC10 + PMC30 row 0
        assert res["quarantined_unique_rows"] == 3  # PMC20, PMC30 row 1, PMC40
        assert res["hard_math_defect_rows"] == 1  # PMC50
        assert res["rule_counts"]["allele_or_inversion_suspect"] == 1
        assert res["rule_counts"]["risk_allele_major_protective_or"] == 2
        clean_keys = {OQ.candidate_key(c) for c in res["clean_candidates"]}
        assert clean_keys == {("PMC10", "T1", 0, "rs123456"), ("PMC30", "T1", 0, "rs123456")}
        assert out_csv.exists() and len(out_csv.read_text().splitlines()) == 4  # header + 3 rows


def test_v04_extract_rows_models_and_specimens():
    art = {
        "tables": [{
            "table_id": "T1",
            "caption": "Serum associations under dominant model.",
            "headers": ["SNP", "Coded allele", "Other allele", "OR (95% CI)"],
            "rows": [["rs123456", "A", "G", "1.45 (1.18–1.78)"]],
        }]
    }
    rows, ea_n = VH._extract_table_rows_v04(art, "PMC777")
    assert ea_n == 1 and len(rows) == 1
    assert rows[0]["has_ea_hint"] and rows[0]["ci_excludes_one"]
    assert rows[0]["allele_pair"] == ["A", "G"]
    assert "dominant" in rows[0]["genetic_models"]
    assert "serum" in rows[0]["specimens"]


if __name__ == "__main__":
    test_endpoint_normalization_and_rejection()
    test_extract_endpoint_priority_sources()
    test_distractor_disjointness_and_selection()
    test_or_mismatch_quarantine_filter()
    test_v04_extract_rows_models_and_specimens()
    print("test_v04_m0: all checks passed")
