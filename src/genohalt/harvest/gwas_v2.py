"""GWAS Catalog v2 Parquet seeds, NCBI RefSNP SPDI placements, gnomAD v4.1.1 EAF passports.

Checkpoint 1: download the dated GWAS Catalog v2 Parquet snapshot, select (rsid, pmid)
seed pairs with palindromic A/T and C/G sites deliberately oversampled, batch-map
PMID -> PMCID via the NCBI PMC ID Converter, and build cached VariantPassport records.

Optional dependency: pandas + pyarrow (the ``[harvest]`` extra).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

from .. import contracts as C

GWAS_SNAPSHOT_URL = "http://ftp.ebi.ac.uk/pub/databases/gwas/releases/2026/11/19/experimental/parquet"
GWAS_FILES = {
    "associations": "associations.parquet",
    "single-nucleotide-polymorphisms": "single-nucleotide-polymorphisms.parquet",
    "studies": "studies.parquet",
    "publications": "publications.parquet",
}
PMC_IDCONV_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
REFSBNP_URL = "https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/{rsid}"
GNOMAD_API = "https://gnomad.broadinstitute.org/api"
EMAIL = os.environ.get("GENOHALT_CONTACT_EMAIL", "").strip()
USER_AGENT = f"genohalt-harvest/0.4 (mailto:{EMAIL})" if EMAIL else "genohalt-harvest/0.4 (https://github.com/IbisDNA/genohalt)"
BIALLELIC_FORWARD_RE = re.compile(r"^([ACGT])/([ACGT]) \(forward\)$")

# RefSeq primary-assembly chromosome accessions (version numbers are per-chromosome).
_GRCH38_ACCS = {
    "NC_000001.11": "1", "NC_000002.12": "2", "NC_000003.12": "3", "NC_000004.12": "4",
    "NC_000005.10": "5", "NC_000006.12": "6", "NC_000007.14": "7", "NC_000008.11": "8",
    "NC_000009.12": "9", "NC_000010.11": "10", "NC_000011.10": "11", "NC_000012.12": "12",
    "NC_000013.11": "13", "NC_000014.9": "14", "NC_000015.10": "15", "NC_000016.10": "16",
    "NC_000017.11": "17", "NC_000018.10": "18", "NC_000019.10": "19", "NC_000020.11": "20",
    "NC_000021.9": "21", "NC_000022.11": "22", "NC_000023.11": "X", "NC_000024.10": "Y",
    "NC_012920.1": "MT",
}
_GRCH37_ACCS = {
    "NC_000001.10": "1", "NC_000002.11": "2", "NC_000003.11": "3", "NC_000004.11": "4",
    "NC_000005.9": "5", "NC_000006.11": "6", "NC_000007.13": "7", "NC_000008.10": "8",
    "NC_000009.11": "9", "NC_000010.10": "10", "NC_000011.9": "11", "NC_000012.11": "12",
    "NC_000013.10": "13", "NC_000014.8": "14", "NC_000015.9": "15", "NC_000016.9": "16",
    "NC_000017.10": "17", "NC_000018.9": "18", "NC_000019.9": "19", "NC_000020.10": "20",
    "NC_000021.8": "21", "NC_000022.10": "22", "NC_000023.10": "X", "NC_000024.9": "Y",
    "NC_012920.1": "MT",
}

_GNOMAD_TO_PASSPORT = {
    "nfe": "EUR",
    "afr": "AFR",
    "eas": "EAS",
    "sas": "SAS",
    "amr": "AMR",
    "fin": "FIN",
    "mid": "MID",
    "remaining": "OTH",
}


def _http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_post_json(url: str, payload: dict[str, Any], timeout: int = 90) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def ensure_snapshot(raw_dir: Path) -> dict[str, Path]:
    """Download the dated GWAS Catalog v2 Parquet snapshot into ``raw_dir/gwas_v2``."""
    dest = Path(raw_dir) / "gwas_v2"
    dest.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, fname in GWAS_FILES.items():
        path = dest / fname
        if not path.exists() or path.stat().st_size == 0:
            data = _http_get(f"{GWAS_SNAPSHOT_URL}/{fname}", timeout=600)
            path.write_bytes(data)
        paths[name] = path
    return paths


def _rsids_from_snp_allele(cell: Any) -> list[str]:
    out: list[str] = []
    if cell is None:
        return out
    for item in cell:
        if isinstance(item, dict):
            rsid = item.get("rs_id")
            if isinstance(rsid, str) and C.RSID_RE.match(rsid):
                out.append(rsid)
    return out


def _first(value: Any) -> Any:
    if isinstance(value, str):
        return value
    try:
        return value[0] if len(value) else None
    except TypeError:
        return value


def select_seed_pairs(
    raw_dir: Path,
    *,
    n_palindromic: int = 200,
    n_non_palindromic: int = 200,
    seed: int = 20270411,
) -> list[dict[str, Any]]:
    """Select (rsid, pmid) seed pairs, oversampling palindromic A/T and C/G sites."""
    import pandas as pd

    raw = Path(raw_dir) / "gwas_v2"
    assoc = pd.read_parquet(
        raw / "associations.parquet",
        columns=["association_id", "pubmed_id", "snp_allele", "mapped_genes", "reported_trait", "p_value"],
    )
    snps = pd.read_parquet(
        raw / "single-nucleotide-polymorphisms.parquet",
        columns=["rs_id", "alleles", "merged"],
    )
    snps = snps[snps["alleles"].fillna("").str.match(BIALLELIC_FORWARD_RE)].copy()
    extracted = snps["alleles"].str.extract(BIALLELIC_FORWARD_RE)
    snps["pair"] = ["".join(sorted((a, b))) for a, b in zip(extracted[0], extracted[1])]
    snps["palindromic"] = snps["pair"].isin(["AT", "CG"])

    assoc["rsid"] = assoc["snp_allele"].map(_rsids_from_snp_allele)
    assoc = assoc[assoc["rsid"].str.len() > 0].explode("rsid")
    joined = assoc.merge(snps[["rs_id", "pair", "palindromic"]], left_on="rsid", right_on="rs_id", how="inner")
    joined = joined.dropna(subset=["pubmed_id"]).drop_duplicates(subset=["rsid", "pubmed_id"])
    joined["pmid"] = joined["pubmed_id"].astype("int64").astype(str)

    pal_rows = joined[joined["palindromic"]]
    other_rows = joined[~joined["palindromic"]]
    pal = pal_rows.sample(n=min(n_palindromic, len(pal_rows)), random_state=seed)
    other = other_rows.sample(n=min(n_non_palindromic, len(other_rows)), random_state=seed)

    rows: list[dict[str, Any]] = []
    for rec in pd.concat([pal, other], ignore_index=True).to_dict("records"):
        rows.append({
            "rsid": rec["rsid"],
            "pmid": rec["pmid"],
            "association_id": str(rec.get("association_id", "")),
            "pair": rec["pair"],
            "palindromic": bool(rec["palindromic"]),
            "gene": _first(rec.get("mapped_genes")) or "",
            "trait": _first(rec.get("reported_trait")) or "",
            "p_value": rec.get("p_value"),
        })
    return rows


def map_pmids_to_pmcids(pmids: Iterable[str], *, batch_size: int = 200, sleep_s: float = 0.4) -> dict[str, str]:
    """Batch-map PMIDs to PMCIDs with the NCBI PMC ID Converter (200 IDs/request)."""
    unique = sorted({str(p) for p in pmids if str(p).strip()})
    mapping: dict[str, str] = {}
    for i in range(0, len(unique), batch_size):
        batch = unique[i : i + batch_size]
        params = urllib.parse.urlencode({
            "ids": ",".join(batch),
            "format": "json",
            "tool": "genohalt",
            **({"email": EMAIL} if EMAIL else {}),
        })
        try:
            data = json.loads(_http_get(f"{PMC_IDCONV_URL}?{params}"))
        except Exception:
            continue
        for rec in data.get("records", []):
            pmid = str(rec.get("pmid", ""))
            pmcid = rec.get("pmcid")
            if pmid and isinstance(pmcid, str) and pmcid.startswith("PMC"):
                mapping[pmid] = pmcid
        time.sleep(sleep_s)
    return mapping


def build_seed_table(
    raw_dir: Path,
    seeds_path: Path,
    *,
    n_palindromic: int = 200,
    n_non_palindromic: int = 200,
    seed: int = 20270411,
) -> list[dict[str, Any]]:
    """Select seeds, map PMIDs -> PMCIDs, and write ``seeds_path`` (JSONL)."""
    rows = select_seed_pairs(raw_dir, n_palindromic=n_palindromic, n_non_palindromic=n_non_palindromic, seed=seed)
    pmcid_by_pmid = map_pmids_to_pmcids(r["pmid"] for r in rows)
    out = []
    for row in rows:
        row = dict(row)
        row["pmcid"] = pmcid_by_pmid.get(row["pmid"])
        out.append(row)
    seeds_path.parent.mkdir(parents=True, exist_ok=True)
    with seeds_path.open("w") as fh:
        for row in out:
            fh.write(json.dumps(row) + "\n")
    return out


# ---------------------------------------------------------------------------
# RefSNP SPDI placements + gnomAD v4.1.1 EAF -> VariantPassport
# ---------------------------------------------------------------------------


def _cache_path(cache_dir: Path, kind: str, key: str) -> Path:
    d = Path(cache_dir) / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def _http_get_with_retry(url: str, timeout: int = 60, max_retries: int = 4) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return _http_get(url, timeout=timeout)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(min(15.0, 1.0 * (2 ** attempt)))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(min(10.0, 0.8 * (2 ** attempt)))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def fetch_refsnp(rsid: str, cache_dir: Path) -> dict[str, Any]:
    path = _cache_path(cache_dir, "refsnp", rsid)
    if path.exists():
        return json.loads(path.read_text())
    rsnum = rsid[2:] if rsid.startswith("rs") else rsid
    url = REFSBNP_URL.format(rsid=rsnum)
    api_key = os.environ.get("NCBI_API_KEY", "").strip()
    if api_key:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}api_key={urllib.parse.quote(api_key)}"
    data = json.loads(_http_get_with_retry(url))
    path.write_text(json.dumps(data))
    return data


def _placement(
    refsnp: dict[str, Any],
    acc_map: dict[str, str],
    preferred_alleles: set[str] | None = None,
) -> dict[str, Any] | None:
    for pl in refsnp.get("primary_snapshot_data", {}).get("placements_with_allele", []) or []:
        chrom = acc_map.get(pl.get("seq_id", ""))
        if chrom is None or chrom == "MT":
            continue
        ref_bases: set[str] = set()
        alt_bases: set[str] = set()
        pos: int | None = None
        for al in pl.get("alleles", []) or []:
            spdi = (al.get("allele") or {}).get("spdi") or {}
            deleted = str(spdi.get("deleted_sequence", "")).upper()
            inserted = str(spdi.get("inserted_sequence", "")).upper()
            if spdi.get("position") is not None:
                pos = int(spdi["position"])
            if deleted == inserted:
                ref_bases.add(deleted)
            else:
                alt_bases.add(inserted)
        if pos is None or len(ref_bases) != 1:
            continue
        ref = next(iter(ref_bases))
        if len(ref) != 1 or ref not in C.COMPLEMENT_BASE:
            continue
        snv_alts = {a for a in alt_bases if len(a) == 1 and a in C.COMPLEMENT_BASE and a != ref}
        if len(snv_alts) == 1 and len(alt_bases) == 1:
            alt = next(iter(snv_alts))
        elif preferred_alleles and len(preferred_alleles) == 2 and snv_alts:
            # Resolve multiallelic dbSNP sites strictly using an explicit 2-allele pair (or its complement)
            comp_pref = {C.COMPLEMENT_BASE[b] for b in preferred_alleles if b in C.COMPLEMENT_BASE}
            chosen = None
            for cand_pair in (preferred_alleles, comp_pref):
                if ref in cand_pair and len(cand_pair) == 2:
                    other = next(iter(cand_pair - {ref}))
                    if other in snv_alts:
                        chosen = other
                        break
            if chosen is None:
                continue
            alt = chosen
        else:
            continue
        return {"chromosome": chrom, "position": pos + 1, "ref": ref, "alts": [alt]}
    return None


def _query_gnomad_variant(variant_id: str, *, include_detail: bool = False, max_retries: int = 4) -> tuple[dict[str, Any] | None, bool]:
    """Return (variant_dict_or_None, cacheable). Only caches real API answers, never transient errors."""
    if include_detail:
        query = (
            "query V($id: String!) { variant(dataset: gnomad_r4, variantId: $id) { "
            "variantId joint { ac an filters populations { id ac an } } "
            "exome { ac an filters populations { id ac an } } "
            "genome { ac an filters populations { id ac an } } } }"
        )
    else:
        query = (
            "query V($id: String!) { variant(dataset: gnomad_r4, variantId: $id) { "
            "variantId joint { populations { id ac an } } exome { populations { id ac an } } "
            "genome { populations { id ac an } } } }"
        )
    for attempt in range(max_retries):
        try:
            payload = _http_post_json(GNOMAD_API, {"query": query, "variables": {"id": variant_id}})
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
            return None, False
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(min(10.0, 1.0 * (2 ** attempt)))
                continue
            return None, False
        if "data" in payload:
            variant = (payload.get("data") or {}).get("variant")
            if variant:
                return variant, True
            errs = payload.get("errors") or []
            if any("not found" in str(e.get("message", "")).lower() for e in errs):
                return None, True
            if not errs:
                return None, True
        if attempt < max_retries - 1:
            time.sleep(min(15.0, 1.5 * (2 ** attempt)))
    return None, False


def _extract_pop_eaf(variant: dict[str, Any] | None) -> dict[str, float]:
    if not variant:
        return {}
    populations = None
    for key in ("joint", "exome", "genome"):
        block = variant.get(key)
        if block and block.get("populations"):
            populations = block["populations"]
            break
    values: dict[str, float] = {}
    for pop in populations or []:
        pop_id = str(pop.get("id", ""))
        if pop_id not in _GNOMAD_TO_PASSPORT:
            continue
        try:
            ac, an = float(pop["ac"]), float(pop["an"])
        except (KeyError, TypeError, ValueError):
            continue
        if an > 0:
            values[_GNOMAD_TO_PASSPORT[pop_id]] = round(ac / an, 4)
    return values


def fetch_gnomad_frequencies(variant_id: str, cache_dir: Path) -> dict[str, float]:
    """Query gnomAD v4.1.1 (dataset gnomad_r4, joint exome+genome) for population EAFs."""
    cache = _cache_path(cache_dir, "gnomad", variant_id)
    if cache.exists():
        return json.loads(cache.read_text())
    variant, cacheable = _query_gnomad_variant(variant_id, include_detail=False)
    values = _extract_pop_eaf(variant)
    if cacheable:
        cache.write_text(json.dumps(values))
    return values


def fetch_gnomad_joint_detail(variant_id: str, cache_dir: Path) -> dict[str, Any]:
    """Query gnomAD v4.1.1 joint QC/coverage (ac, an, af, filters) for multiallelic audits."""
    cache = _cache_path(cache_dir, "gnomad_detail", variant_id)
    if cache.exists():
        return json.loads(cache.read_text())
    variant, cacheable = _query_gnomad_variant(variant_id, include_detail=True)
    if not variant or not variant.get("joint"):
        rec: dict[str, Any] = {
            "status": "not_found" if cacheable else "error",
            "an": 0,
            "ac": 0,
            "af": 0.0,
            "filters": [],
            "max_pop_af": 0.0,
            "populations": _extract_pop_eaf(variant),
        }
    else:
        j = variant["joint"]
        ac = int(j.get("ac") or 0)
        an = int(j.get("an") or 0)
        af = round(ac / an, 8) if an > 0 else 0.0
        filters = list(j.get("filters") or [])
        exome = variant.get("exome") or {}
        genome = variant.get("genome") or {}
        exome_filters = list(exome.get("filters") or [])
        genome_filters = list(genome.get("filters") or [])
        pops = _extract_pop_eaf(variant)
        is_ac0 = (ac == 0) or ("AC0" in filters) or ("AC0" in exome_filters and not genome) or ("AC0" in genome_filters and not exome)
        rec = {
            "status": "ac0" if is_ac0 else "found",
            "an": an,
            "ac": ac,
            "af": af,
            "filters": filters,
            "exome_filters": exome_filters,
            "genome_filters": genome_filters,
            "max_pop_af": round(max(pops.values()), 6) if pops else 0.0,
            "populations": pops,
        }
    if cacheable:
        cache.write_text(json.dumps(rec))
    return rec


def build_passport(
    rsid: str,
    cache_dir: Path,
    *,
    gene: str = "",
    preferred_alleles: set[str] | None = None,
) -> dict[str, Any] | None:
    """Build and validate a VariantPassport from RefSNP SPDI + gnomAD v4.1.1.

    Returns None when the site is not a single-alt biallelic SNP in GRCh38 (or,
    for multiallelic dbSNP records, lacks an unambiguous preferred 2-allele pair).
    """
    if not C.RSID_RE.match(rsid):
        return None
    try:
        refsnp = fetch_refsnp(rsid, cache_dir)
    except Exception:
        return None
    p38 = _placement(refsnp, _GRCH38_ACCS, preferred_alleles=preferred_alleles)
    if p38 is None:
        return None
    p37 = _placement(refsnp, _GRCH37_ACCS, preferred_alleles=preferred_alleles)
    forward = sorted([p38["ref"], p38["alts"][0]])
    variant_id = f"{p38['chromosome']}-{p38['position']}-{p38['ref']}-{p38['alts'][0]}"
    eaf = fetch_gnomad_frequencies(variant_id, cache_dir)
    if not eaf:
        return None
    aliases = []
    for merge in refsnp.get("dbsnp1_merges", []) or []:
        merged = merge.get("merged_rsid")
        if merged:
            aliases.append(f"rs{merged}")
    passport = {
        "rsid": rsid,
        "gene": gene,
        "aliases": sorted(set(aliases) - {rsid}),
        "forward_alleles": forward,
        "palindromic": "".join(forward) in {"AT", "CG"},
        "placements": {"GRCh37": p37, "GRCh38": p38},
        "ancestry_eaf": {"source": "gnomAD v4.1.1", "values": eaf},
    }
    try:
        C.validate_variant_passport(passport)
    except ValueError:
        return None
    return passport


def build_passports_for_seeds(
    seeds: list[dict[str, Any]],
    cache_dir: Path,
    *,
    max_rsids: int = 200,
    sleep_s: float = 0.25,
) -> dict[str, dict[str, Any]]:
    """Build cached passports for seed rsIDs (deduplicated, polite rate limiting)."""
    rsids: list[str] = []
    gene_by_rsid: dict[str, str] = {}
    for row in seeds:
        rsid = row.get("rsid")
        if rsid and rsid not in gene_by_rsid:
            gene_by_rsid[rsid] = row.get("gene") or ""
            rsids.append(rsid)
    passports: dict[str, dict[str, Any]] = {}
    for rsid in rsids[:max_rsids]:
        passport = build_passport(rsid, cache_dir, gene=gene_by_rsid.get(rsid, ""))
        if passport is not None:
            passports[rsid] = passport
        time.sleep(sleep_s)
    return passports
