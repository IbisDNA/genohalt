"""Offline mocked unit tests for Track A Phase 2 (ingest connectors, llama_client, orchestrator, CLI)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genohalt import cli as CLI  # noqa: E402
from genohalt.client import LlamaClient, run_hybrid_audit  # noqa: E402
from genohalt.ingest import (  # noqa: E402
    JsonDiskCache,
    RateLimiter,
    check_crossref_provenance,
    fetch_pmc_packet,
    fetch_refsnp_checked,
    hydrate_passport,
    jats_xml_to_source_packet,
    resolve_table_rsids_for_identity,
)


def _mock_refsnp_json(seq_id38: str, pos0_38: int, ref: str, alt: str, merged: list[str] | None = None) -> dict:
    return {
        "primary_snapshot_data": {
            "placements_with_allele": [
                {
                    "seq_id": seq_id38,
                    "alleles": [
                        {"allele": {"spdi": {"position": pos0_38, "deleted_sequence": ref, "inserted_sequence": ref}}},
                        {"allele": {"spdi": {"position": pos0_38, "deleted_sequence": ref, "inserted_sequence": alt}}},
                    ],
                }
            ]
        },
        "dbsnp1_merges": [{"merged_rsid": m} for m in (merged or [])],
    }


def _contract_json(verdict: str, codes: list[str] | None = None, rationale: str = "Checked packet.") -> str:
    return json.dumps({
        "verdict": verdict,
        "defect_codes": codes or [],
        "strand_resolution": {"paper_effect_allele": None, "mapped_forward_allele": None, "orientation_status": "NOT_STATED"},
        "extracted_numbers": {"point_estimate": None},
        "evidence_spans": [],
        "rationale": rationale,
    })


def test_ncbi_variation_cache_errors_and_relabel_resolution(tmp_path: Path):
    cache = JsonDiskCache(tmp_path / "cache")
    lim = RateLimiter(0.0)
    calls: list[str] = []
    sleeps: list[float] = []

    # 1. HTTP 429 retry -> succeeds on 3rd attempt, caches OK, second call hits cache
    def flaky_get(url: str, headers: dict, timeout: float):
        calls.append(url)
        if len(calls) < 3:
            return 429, b"rate limited"
        return 200, json.dumps(_mock_refsnp_json("NC_000008.11", 105199, "T", "C", merged=["999001"])).encode()

    res = fetch_refsnp_checked("rs123456", cache, http_get=flaky_get, rate_limiter=lim, sleep_fn=sleeps.append)
    assert res.ok and not res.from_cache and len(calls) == 3 and len(sleeps) == 2

    res_cached = fetch_refsnp_checked("rs123456", cache, http_get=flaky_get, rate_limiter=lim)
    assert res_cached.ok and res_cached.from_cache and len(calls) == 3  # no extra HTTP call!

    pp_res = hydrate_passport("rs123456", cache, offline=True)
    assert pp_res.ok and pp_res.data["aliases"] == ["rs999001"]
    assert pp_res.data["placements"]["GRCh38"]["position"] == 105200

    # 2. Persistent HTTP 503 returns status="error" and MUST NOT poison cache!
    def fail_get(url: str, headers: dict, timeout: float):
        return 503, b"unavailable"

    err_res = fetch_refsnp_checked("rs555555", cache, http_get=fail_get, rate_limiter=lim, max_retries=2, sleep_fn=sleeps.append)
    assert (not err_res.ok) and err_res.status == "error"
    assert cache.get("ncbi_refsnp", "rs555555") is None

    # 3. (chr, pos)-less table relabel detection via NCBI coordinate resolution!
    def relabel_get(url: str, headers: dict, timeout: float):
        if "/9000103" in url:
            return 200, json.dumps(_mock_refsnp_json("NC_000008.11", 105199, "T", "C")).encode()
        return 404, b""

    pkt_no_coords = {
        "tables": [{
            "table_id": "T1",
            "headers": ["SNP", "Risk allele", "OR (95% CI)"],
            "rows": [["rs9000103", "C", "1.45 (1.18–1.78)"]],
        }]
    }
    findings = resolve_table_rsids_for_identity(
        pkt_no_coords, pp_res.data, cache, http_get=relabel_get, rate_limiter=lim
    )
    assert any(f.severity == "hard" and f.code == "VARIANT_IDENTITY_MISMATCH" and f.rule == "ncbi_resolved_coord_matches_different_rsid" for f in findings)

    # 4. Multiallelic site without preferred_alleles lists exact GRCh38/GRCh37 alleles; with C/T resolves cleanly!
    multi_json = {
        "primary_snapshot_data": {
            "placements_with_allele": [
                {
                    "seq_id": "NC_000009.12",
                    "alleles": [
                        {"allele": {"spdi": {"position": 114785491, "deleted_sequence": "T", "inserted_sequence": "T"}}},
                        {"allele": {"spdi": {"position": 114785491, "deleted_sequence": "T", "inserted_sequence": "A"}}},
                        {"allele": {"spdi": {"position": 114785491, "deleted_sequence": "T", "inserted_sequence": "C"}}},
                    ],
                },
                {
                    "seq_id": "NC_000009.11",
                    "alleles": [
                        {"allele": {"spdi": {"position": 117547771, "deleted_sequence": "T", "inserted_sequence": "T"}}},
                        {"allele": {"spdi": {"position": 117547771, "deleted_sequence": "T", "inserted_sequence": "A"}}},
                        {"allele": {"spdi": {"position": 117547771, "deleted_sequence": "T", "inserted_sequence": "C"}}},
                    ],
                },
            ]
        }
    }
    def multi_get(url: str, headers: dict, timeout: float):
        return 200, json.dumps(multi_json).encode()

    m_err = hydrate_passport("rs10114470", cache, http_get=multi_get, rate_limiter=lim)
    assert (not m_err.ok) and m_err.error is not None
    assert "GRCh38=chr9:114785492 T/A/C" in m_err.error and "GRCh37=chr9:117547772 T/A/C" in m_err.error
    assert "--preferred-alleles" in m_err.error

    m_ok = hydrate_passport("rs10114470", cache, preferred_alleles=CLI._parse_preferred_alleles("C/T"), offline=True)
    assert m_ok.ok and m_ok.data["forward_alleles"] == ["C", "T"]
    assert CLI._parse_preferred_alleles("C,T") == {"C", "T"}
    try:
        CLI._parse_preferred_alleles("C/X")
        raise AssertionError("Expected ValueError for invalid preferred alleles")
    except ValueError:
        pass


def test_crossref_retraction_and_error_handling(tmp_path: Path):
    cache = JsonDiskCache(tmp_path / "cache")
    lim = RateLimiter(0.0)

    def retract_get(url: str, headers: dict, timeout: float):
        assert "mailto:researcher@example.org" in headers["User-Agent"]
        return 200, json.dumps({
            "message": {
                "title": ["Original Study"],
                "updated-by": [{"type": "retraction", "label": "Retraction", "source": "retraction-watch", "DOI": "10.1000/ret.1"}],
            }
        }).encode()

    with patch.dict("os.environ", {"GENOHALT_CONTACT_EMAIL": "researcher@example.org"}):
        res, findings = check_crossref_provenance("doi:10.1000/orig.1", cache, http_get=retract_get, rate_limiter=lim)
    assert res.ok and any(f.severity == "hard" and f.code == "PROVENANCE_UNVERIFIED" for f in findings)

    # Error must emit advisory (never silent clean!) and never poison cache
    def err_get(url: str, headers: dict, timeout: float):
        return 500, b"boom"

    res_e, f_e = check_crossref_provenance("10.1000/fail.2", cache, http_get=err_get, rate_limiter=lim)
    assert res_e.status == "error"
    assert any(f.severity == "advisory" and f.rule == "crossref_lookup_error" for f in f_e)
    assert cache.get("crossref", "10.1000/fail.2") is None


def test_pmc_jats_case_preserving_tables(tmp_path: Path):
    xml = """<article>
      <front><article-meta>
        <article-id pub-id-type="pmcid">PMC9999999</article-id>
        <article-id pub-id-type="doi">10.1000/Test.9</article-id>
        <title-group><article-title>Sample CC BY Genomics Paper</article-title></title-group>
        <permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/" xmlns:xlink="http://www.w3.org/1999/xlink">CC BY 4.0</license></permissions>
      </article-meta></front>
      <body>
        <p>We evaluated rs123456 genotypes across cases and controls in this cohort study.</p>
        <table-wrap><caption>Table 1 genotypes.</caption><table>
          <thead><tr><th>SNP</th><th>TT</th><th>Tt</th><th>tt</th><th>OR (95% CI)</th><th>p Value<sup>a</sup></th></tr></thead>
          <tbody><tr><td>rs123456</td><td>10</td><td>20</td><td>30</td><td>1.45<sup>†</sup> (1.18-1.78)</td><td>8.92 × 10<sup>−7</sup> *</td></tr></tbody>
        </table></table-wrap>
      </body>
    </article>""".encode("utf-8")
    pkt = jats_xml_to_source_packet(xml)
    assert pkt["document_header"]["pmcid"] == "PMC9999999"
    assert pkt["document_header"]["doi"] == "10.1000/test.9"
    assert pkt["document_header"]["license"] == "CC BY"
    # Case MUST be preserved exactly, numeric <sup> renders as ^N (Unicode minus normalized), footnote sup stays clean!
    assert pkt["tables"][0]["headers"] == ["SNP", "TT", "Tt", "tt", "OR (95% CI)", "p Valuea"]
    assert pkt["tables"][0]["rows"][0][4] == "1.45† (1.18-1.78)"
    assert pkt["tables"][0]["rows"][0][5] == "8.92 × 10^-7 *"

    cache = JsonDiskCache(tmp_path / "cache")
    lim = RateLimiter(0.0)
    hits = []

    def get_xml(url: str, headers: dict, timeout: float):
        hits.append(url)
        return (404, b"") if "europepmc" in url else (200, xml)

    r1 = fetch_pmc_packet("PMC9999999", cache, http_get=get_xml, rate_limiter=lim)
    assert r1.ok and not r1.from_cache and len(hits) == 2  # fell back to E-utilities!
    r2 = fetch_pmc_packet("PMC9999999", cache, http_get=get_xml, rate_limiter=lim)
    assert r2.ok and r2.from_cache and len(hits) == 2  # served from disk cache!


def test_llama_client_orchestrator_shortcircuit_and_requery(tmp_path: Path):
    base_passport = {
        "rsid": "rs123456",
        "gene": "FOO1",
        "aliases": [],
        "forward_alleles": ["C", "T"],
        "palindromic": False,
        "placements": {"GRCh37": None, "GRCh38": {"chromosome": "8", "position": 105200, "ref": "T", "alts": ["C"]}},
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.3}},
    }
    claim = {
        "claim_text": "C at rs123456 increases risk.",
        "effect_allele_forward": "C",
        "comparator_allele_forward": "T",
        "phenotype": "trait X",
        "claimed_direction": "increase",
    }
    clean_pkt = {
        "expected_identifier": "doi:10.1000/ok",
        "document_header": {"title": "Clean Study", "pmcid": "PMC1234", "doi": "10.1000/ok", "license": "CC BY"},
        "passages": [{"span_id": "P1", "section": "", "text": "We tested rs123456 in this study."}],
        "tables": [{"table_id": "T1", "caption": "", "headers": ["SNP", "Risk allele", "OR (95% CI)"], "rows": [["rs123456", "C", "1.45 (1.18–1.78)"]]}],
    }

    # 1. Hard deterministic defect short-circuits with ZERO LLM calls
    bad_pkt = json.loads(json.dumps(clean_pkt))
    bad_pkt["document_header"]["title"] = "Corrigendum: Table fix"
    seen_calls = []

    def mock_post(url: str, payload: dict, timeout: float):
        seen_calls.append(payload)
        if len(seen_calls) == 1:
            return 200, {"choices": [{"finish_reason": "stop", "message": {"reasoning_content": "CI check", "content": _contract_json("HALT_DEFECT", ["DATA_INCONSISTENCY"])}}], "usage": {"completion_tokens": 50}}
        return 200, {"choices": [{"finish_reason": "stop", "message": {"reasoning": "Math clean; OR=1.45 > 1.", "content": _contract_json("SUPPORTS")}}], "usage": {"completion_tokens": 45}}

    client = LlamaClient("http://127.0.0.1:8080", post_json=mock_post)
    sc = run_hybrid_audit(bad_pkt, claim, base_passport, client=client, online=False)
    assert sc.verdict == "HALT_DEFECT" and sc.defect_codes == ("PROVENANCE_UNVERIFIED",) and sc.llm_calls == 0

    # 2. Clean math vetoes false DATA_INCONSISTENCY -> executes exactly 1 bounded re-query!
    rq = run_hybrid_audit(clean_pkt, claim, base_passport, client=client, online=False)
    assert rq.llm_calls == 2
    assert rq.verdict == "SUPPORTS" and rq.defect_codes == () and rq.action == "requery_resolved"
    rq_user = seen_calls[1]["messages"][1]["content"]
    assert "[Deterministic Pre-Check Verified Clean]" in rq_user
    assert "DESIGN_CONFOUNDING" not in rq_user
    assert "Evaluate the claim directly against the evidence (SUPPORTS, REFUTES, or NOT_ENOUGH_INFO)." in rq_user
    assert "HALT_DEFECT only if an unverified study-design issue is explicitly present in the text" in rq_user
    assert "CI/math containment" in rq_user and "table structure" in rq_user
    assert "[Deterministic Pre-Check Verified Clean]" not in seen_calls[0]["messages"][1]["content"]
    # CLI default temperature for `genohalt audit` is 0.0 (hybrid optimum), while 0.6 remains selectable.
    assert CLI.build_parser().parse_args(["audit"]).temperature == 0.0
    assert CLI.build_parser().parse_args(["audit", "--temperature", "0.6"]).temperature == 0.6
    # Both `reasoning_content` (call 1) and `reasoning` (call 2) parsed cleanly
    assert rq.llm_first.reasoning == "CI check"
    assert rq.llm_requery.reasoning == "Math clean; OR=1.45 > 1."

    # 3. CLI end-to-end verify + audit --deterministic-only --offline
    tmp_path.mkdir(parents=True, exist_ok=True)
    # 2b. Online NCBI 404 on table rsID keeps absent-variant veto from suppressing LLM VARIANT_IDENTITY_MISMATCH
    absent_pkt = json.loads(json.dumps(clean_pkt))
    absent_pkt["passages"] = [{"span_id": "P1", "section": "", "text": "No target variant here."}]
    absent_pkt["tables"] = [{"table_id": "T1", "caption": "", "headers": ["SNP", "Risk allele", "OR (95% CI)"], "rows": [["rs9000999", "C", "1.45 (1.18–1.78)"]]}]

    def mock_var_post(url: str, payload: dict, timeout: float):
        return 200, {"choices": [{"finish_reason": "stop", "message": {"reasoning_content": "Unknown rsID", "content": _contract_json("HALT_DEFECT", ["VARIANT_IDENTITY_MISMATCH"])}}], "usage": {"completion_tokens": 30}}

    def mock_404_get(url: str, headers: dict, timeout: float):
        return 404, b""

    var_out = run_hybrid_audit(
        absent_pkt, claim, base_passport,
        client=LlamaClient("http://127.0.0.1:8080", post_json=mock_var_post),
        online=True, cache_dir=tmp_path / "online_cache",
        http_get=mock_404_get, rate_limiter=RateLimiter(0.0),
    )
    assert var_out.verdict == "HALT_DEFECT" and var_out.defect_codes == ("VARIANT_IDENTITY_MISMATCH",)
    assert "table_rsid_not_found_in_dbsnp" in var_out.verification.advisory_flags

    # 2c. Prompt parity: build_audit_messages(strict_prompt_compat=True) must match baseline_runner byte-for-byte (sort_keys=True!)
    sys.path.insert(0, str(ROOT / "eval"))
    import baseline_runner as BR
    from genohalt.client.llama_client import build_audit_messages
    parity_item = {"variant_passport": base_passport, "candidate_claim": claim, "audit_spec": {"table_id": "T1"}, "source_packet": clean_pkt}
    assert build_audit_messages(parity_item, strict_prompt_compat=True) == BR.build_messages(parity_item)

    pkt_file = tmp_path / "pkt.json"
    out_v = tmp_path / "v.json"
    out_a = tmp_path / "a.json"
    pkt_file.write_text(json.dumps({"item_id": "cli-1", "variant_passport": base_passport, "candidate_claim": claim, "source_packet": bad_pkt}))
    assert CLI.main(["verify", str(pkt_file), "--offline", "--json-out", str(out_v)]) == 0
    vdata = json.loads(out_v.read_text())
    assert vdata[0]["hard_defects"] == ["PROVENANCE_UNVERIFIED"]

    assert CLI.main(["audit", "--packet", str(pkt_file), "--offline", "--deterministic-only", "--json-out", str(out_a)]) == 0
    adata = json.loads(out_a.read_text())
    assert adata[0]["verdict"] == "HALT_DEFECT" and adata[0]["llm_calls"] == 0


def test_clingen_car_failover_policy(tmp_path: Path):
    cache = JsonDiskCache(tmp_path / "car_cache")
    lim = RateLimiter(0.0)
    pp = {
        "rsid": "rs123456",
        "gene": "FOO1",
        "aliases": [],
        "forward_alleles": ["C", "T"],
        "palindromic": False,
        "placements": {
            "GRCh37": {"chromosome": "8", "position": 100200, "ref": "T", "alts": ["C"]},
            "GRCh38": {"chromosome": "8", "position": 105200, "ref": "T", "alts": ["C"]},
        },
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": {"EUR": 0.3}},
    }
    car_payload = [
        {
            "genomicAlleles": [
                {
                    "referenceGenome": "GRCh38",
                    "chromosome": "8",
                    "coordinates": [{"start": 105199, "end": 105200, "referenceAllele": "T", "allele": "C"}],
                },
                {
                    "referenceGenome": "GRCh37",
                    "chromosome": "8",
                    "coordinates": [{"start": 100199, "end": 100200, "referenceAllele": "T", "allele": "C"}],
                },
            ]
        }
    ]

    # (a) NCBI 503/429 -> ClinGen failover succeeds, caches under clingen_car/, records source="clingen_car"
    pkt_a = {"tables": [{"table_id": "T1", "headers": ["SNP"], "rows": [["rs7770001"]]}]}
    seen_urls_a: list[str] = []

    def ncbi_503_car_ok(url: str, headers: dict, timeout: float):
        seen_urls_a.append(url)
        if "api.ncbi.nlm.nih.gov" in url:
            return 503, b"service unavailable"
        if "reg.clinicalgenome.org" in url:
            return 200, json.dumps(car_payload).encode()
        raise AssertionError(f"Unexpected URL: {url}")

    fa = resolve_table_rsids_for_identity(pkt_a, pp, cache, http_get=ncbi_503_car_ok, rate_limiter=lim)
    assert any("reg.clinicalgenome.org" in u for u in seen_urls_a)
    assert any(
        f.severity == "hard"
        and f.code == "VARIANT_IDENTITY_MISMATCH"
        and f.evidence.get("source") == "clingen_car"
        for f in fa
    )
    assert cache.get("clingen_car", "rs7770001") is not None
    assert cache.get("ncbi_refsnp", "rs7770001") is None

    # (b) Clean NCBI HTTP 404 -> MUST NOT call ClinGen!
    pkt_b = {"tables": [{"table_id": "T1", "headers": ["SNP"], "rows": [["rs9000777"]]}]}
    seen_urls_b: list[str] = []

    def ncbi_404_no_car(url: str, headers: dict, timeout: float):
        seen_urls_b.append(url)
        if "reg.clinicalgenome.org" in url:
            raise AssertionError("ClinGen must NOT be called on clean NCBI 404")
        return 404, b""

    fb = resolve_table_rsids_for_identity(pkt_b, pp, cache, http_get=ncbi_404_no_car, rate_limiter=lim)
    assert len(seen_urls_b) == 1 and "api.ncbi.nlm.nih.gov" in seen_urls_b[0]
    assert any(f.severity == "advisory" and f.rule == "table_rsid_not_found_in_dbsnp" for f in fb)

    # (c) Both NCBI 429 and ClinGen 503 fail -> explicit ncbi_lookup_error with both errors, neither cached
    pkt_c = {"tables": [{"table_id": "T1", "headers": ["SNP"], "rows": [["rs8880002"]]}]}

    def both_fail(url: str, headers: dict, timeout: float):
        return (429, b"rate limit") if "api.ncbi.nlm.nih.gov" in url else (503, b"down")

    fc = resolve_table_rsids_for_identity(pkt_c, pp, cache, http_get=both_fail, rate_limiter=lim)
    assert any(
        f.severity == "advisory"
        and f.rule == "ncbi_lookup_error"
        and f.evidence.get("ncbi_error") == "HTTP 429"
        and f.evidence.get("clingen_error") == "HTTP 503"
        for f in fc
    )
    assert cache.get("ncbi_refsnp", "rs8880002") is None
    assert cache.get("clingen_car", "rs8880002") is None


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        test_ncbi_variation_cache_errors_and_relabel_resolution(p / "t1")
        test_crossref_retraction_and_error_handling(p / "t2")
        test_pmc_jats_case_preserving_tables(p / "t3")
        test_llama_client_orchestrator_shortcircuit_and_requery(p / "t4")
        test_clingen_car_failover_policy(p / "t5")
    print("test_phase2_cli: all checks passed")
