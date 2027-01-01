"""Unit checks for pure harvest helpers (no network, no pandas/pyarrow)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from genohalt.harvest import natural_screen as NS, pmc_xml as PX

_CC_BY_XML = b"""<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>
<article-id pub-id-type="pmcid">PMC1</article-id><article-id pub-id-type="doi">10.1/x</article-id>
<title-group><article-title>Test</article-title></title-group><permissions>
<license license-type="CC BY" xlink:href="https://creativecommons.org/licenses/by/4.0/"></license>
</permissions></article-meta></front><body><sec><p>This is a sentence with enough tokens for a passage here.</p>
<table-wrap id="T1"><caption><p>Table 1.</p></caption><table><thead><tr><th>Group</th><th>TT</th><th>Tt</th><th>Total</th></tr></thead>
<tbody><tr><td>Cases</td><td>10</td><td>20</td><td>99</td></tr></tbody></table></table-wrap>
</sec></body></article>"""


def test_license_filter_strict():
    assert PX.parse_license(_CC_BY_XML)["accepted"] is True
    nc = _CC_BY_XML.replace(b"licenses/by/4.0", b"licenses/by-nc-nd/4.0").replace(b"CC BY", b"CC BY-NC-ND")
    assert PX.parse_license(nc)["accepted"] is False
    text_only = _CC_BY_XML.replace(b'license-type="CC BY" xlink:href="https://creativecommons.org/licenses/by/4.0/"', b"")
    text_only = text_only.replace(b"></license>", b">This article is licensed under the Creative Commons Attribution 4.0 International License (https://creativecommons.org/licenses/by/4.0/).</license>")
    assert PX.parse_license(text_only)["accepted"] is True


def test_parse_jats_and_sum_mismatch():
    art = PX.parse_jats(_CC_BY_XML)
    assert art["pmcid"] == "PMC1" and art["doi"] == "10.1/x"
    assert len(art["tables"]) == 1
    assert art["tables"][0]["headers"] == ["Group", "TT", "Tt", "Total"]
    art["pmcid"] = "PMC1"
    flags = NS.screen_article(art, {})
    assert any(f["rule"] == "subgroup_sum_mismatch" for f in flags), flags
    assert any("Cases | 10 | 20 | 99" in f["evidence_span"] for f in flags)


def test_duplicate_header_case_sensitive():
    art = {"pmcid": "PMC2", "tables": [{"table_id": "T1", "headers": ["TT", "Tt", "tt"], "rows": []}]}
    assert not NS.screen_duplicate_headers(art)  # distinct case
    art["tables"][0]["headers"] = ["TT", "Tt", "Tt"]
    flags = NS.screen_duplicate_headers(art)
    assert flags and flags[0]["rule"] == "duplicate_headers"


def test_palindrome_anchor_rule():
    passport = {"rsid": "rs1", "palindromic": True, "forward_alleles": ["A", "T"]}
    art = {"pmcid": "PMC3", "passages": [{"text": "The rs1 variant was tested in the cohort without anchors."}], "tables": []}
    flags = NS.screen_passport_rules(art, {"rs1": passport})
    assert any(f["rule"] == "palindrome_unanchored" for f in flags)
    art["passages"][0]["text"] = "The rs1 variant was reported with forward strand prose only and GRCh38 notation."
    assert any(f["rule"] == "palindrome_unanchored" for f in NS.screen_passport_rules(art, {"rs1": passport}))
    art["passages"][0]["text"] = "Per NC_000001.11:100:A:T the rs1 orientation is anchored."
    assert not NS.screen_passport_rules(art, {"rs1": passport})


def test_license_prose_carveout_rejected():
    xml = _CC_BY_XML.replace(
        b'<license license-type="CC BY" xlink:href="https://creativecommons.org/licenses/by/4.0/"></license>',
        b'<license license-type="CC BY" xlink:href="https://creativecommons.org/licenses/by/4.0/"><license-p>CC BY 4.0, except figures which are non-commercial (CC BY-NC).</license-p></license>',
    )
    assert PX.parse_license(xml)["accepted"] is False


def test_flatten_grouped_headers():
    xml = b"""<article><body><table-wrap id="T1"><caption><p>T</p></caption><table>
<thead><tr><th rowspan="2">Group</th><th colspan="2">DP</th><th colspan="2">TR</th></tr>
<tr><th>All</th><th>Not affected</th><th>All</th><th>Not affected</th></tr></thead>
<tbody><tr><td>Cases</td><td>1</td><td>2</td><td>3</td><td>4</td></tr></tbody></table></table-wrap></body></article>"""
    art = PX.parse_jats(xml)
    headers = art["tables"][0]["headers"]
    assert headers == ["Group", "DP | All", "DP | Not affected", "TR | All", "TR | Not affected"], headers
    assert not NS.screen_duplicate_headers(art)


def test_expand_tbody_rowspan():
    xml = b"""<article><body><table-wrap id="T1"><caption><p>T</p></caption><table>
<thead><tr><th>Phenotype</th><th>SNP</th><th>OR</th></tr></thead>
<tbody><tr><td rowspan="2">DM</td><td>rs1</td><td>1.5</td></tr>
<tr><td>rs2</td><td>0.8</td></tr></tbody></table></table-wrap></body></article>"""
    art = PX.parse_jats(xml)
    t = art["tables"][0]
    assert len(t["headers"]) == 3
    assert t["rows"] == [["DM", "rs1", "1.5"], ["DM", "rs2", "0.8"]], t["rows"]


def test_genotype_percent_and_or_ci_screeners():
    table = {
        "table_id": "T1",
        "headers": ["Group", "TT", "Tt", "tt"],
        "rows": [["Cases", "100 (40%)", "50 (25%)", "50 (25%)"]],
    }
    art = {"pmcid": "PMC4", "tables": [table], "passages": []}
    flags = NS.screen_genotype_percent(art)
    assert flags and flags[0]["rule"] == "genotype_percent_mismatch"
    table["rows"] = [["Cases", "100 (50%)", "50 (25%)", "50 (25%)"]]
    assert not NS.screen_genotype_percent(art)
    table2 = {"table_id": "T2", "headers": ["SNP", "OR (95% CI)"],
              "rows": [["rs1", "2.61 (1.72-3.94)"], ["rs2", "1.5 (1.9-2.5)"], ["rs3", "-1.2 (0.5-1.8)"]]}
    art2 = {"pmcid": "PMC4", "tables": [table2], "passages": []}
    rules = {f["rule"] for f in NS.screen_or_ci_fields(art2)}
    assert "estimate_outside_ci" in rules
    assert "nonpositive_estimate" in rules


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("test_harvest: all checks passed")
