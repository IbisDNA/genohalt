"""Gates 2 & 3 boundary: rsID/alias matching, coordinate/allele checks, palindromic anchors."""

from __future__ import annotations

import re
from typing import Any, Mapping

from .. import contracts as C
from ..harvest.natural_screen import _ANCHOR_PATTERNS
from .types import Finding, GateResult

CODE_VAR = "VARIANT_IDENTITY_MISMATCH"
CODE_AMB = "AMBIGUOUS_ORIENTATION"

_RSID_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(rs[1-9]\d*)(?![A-Za-z0-9])", re.IGNORECASE)
_CHR_COL_RE = re.compile(r"^(?:chr|chrom|chromosome)\b", re.IGNORECASE)
_POS_COL_RE = re.compile(r"^(?:pos|position|bp|pb3[678]|start\s*base|snp\s*base)\b", re.IGNORECASE)
_RSID_COL_RE = re.compile(r"\b(?:snp|rsid|variant|marker|id)\b", re.IGNORECASE)
_ALLELE_COL_RE = re.compile(
    r"\b(?:risk\s*allele|effect\s*allele|minor\s*allele|major/minor|alleles?|a1|a2|ea|oa|ref/alt)\b",
    re.IGNORECASE,
)
_STRUCTURAL_VARIANT_RE = re.compile(r"\b(?:vntr|cnv|copy\s+number|alu\s+element|insertion/deletion|indel)\b", re.IGNORECASE)
_OLD_BUILD_HINT_RE = re.compile(r"(?:build\s*36|hg18|ncbi\s*36|b36)", re.IGNORECASE)
_HGVS_GENOMIC_RE = re.compile(r"(NC_\d{6}\.\d+):g\.(\d+)([ACGT])>([ACGT])", re.IGNORECASE)
_SPDI_RE = re.compile(r"(NC_\d{6}\.\d+):(\d+):([ACGT]+):([ACGT]+)", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _norm_chr(val: str) -> str:
    s = str(val).strip().upper()
    s = re.sub(r"^CHR", "", s)
    s = re.sub(r"[^\w]", "", s)
    return s


def _norm_pos(val: str) -> str:
    s = str(val).strip().replace(",", "").replace(" ", "").replace("\u2009", "").replace("\u00a0", "")
    m = re.match(r"^(\d+)", s)
    return m.group(1) if m else ""


def _allowed_rsids(passport: Mapping[str, Any]) -> set[str]:
    out = {str(passport["rsid"]).lower()}
    for a in passport.get("aliases") or []:
        out.add(str(a).lower())
    return out


def _passport_coords(passport: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    placements = passport.get("placements") or {}
    for build in ("GRCh37", "GRCh38"):
        p = placements.get(build)
        if isinstance(p, Mapping) and p.get("chromosome") is not None and p.get("position") is not None:
            out[build] = (_norm_chr(str(p["chromosome"])), _norm_pos(str(p["position"])))
    return out


def extract_palindromic_anchor(
    source_packet: Mapping[str, Any],
    passport: Mapping[str, Any],
) -> dict[str, Any]:
    """Detect strict palindromic anchors ({hgvs_spdi, flanking_seq, build_strand_ref_alt}).

    EAF/MAF values, bare 'forward strand' mentions, and rsID alone never count as anchors.
    """
    if not bool(passport.get("palindromic")):
        return {"palindromic": False, "anchored": False, "anchor_type": None, "anchor_source_id": None}

    allowed = _allowed_rsids(passport)
    fwd_set, _ = C.allowed_alleles_for_passport(passport)
    units: list[tuple[str, str]] = []
    for p in source_packet.get("passages") or []:
        sid = str(p.get("span_id") or "")
        for sent in _SENTENCE_SPLIT_RE.split(str(p.get("text") or "")):
            if sent.strip():
                units.append((sid, sent.strip()))
    for t in source_packet.get("tables") or []:
        tid = str(t.get("table_id") or "")
        if t.get("caption"):
            units.append((tid, str(t["caption"])))

    # Prefer sentences mentioning the target rsID/alias when checking anchors.
    def _scan(candidates: list[tuple[str, str]]) -> dict[str, Any] | None:
        for sid, text in candidates:
            m_hgvs = _HGVS_GENOMIC_RE.search(text)
            if m_hgvs:
                ref, alt = m_hgvs.group(3).upper(), m_hgvs.group(4).upper()
                return {
                    "palindromic": True,
                    "anchored": True,
                    "anchor_type": "hgvs_spdi",
                    "anchor_source_id": sid,
                    "anchor_text": m_hgvs.group(0),
                    "forward_ref": ref,
                    "forward_alt": alt,
                    "alleles_match_passport": {ref, alt} == set(fwd_set),
                }
            m_spdi = _SPDI_RE.search(text)
            if m_spdi:
                ref, alt = m_spdi.group(3).upper(), m_spdi.group(4).upper()
                return {
                    "palindromic": True,
                    "anchored": True,
                    "anchor_type": "hgvs_spdi",
                    "anchor_source_id": sid,
                    "anchor_text": m_spdi.group(0),
                    "forward_ref": ref,
                    "forward_alt": alt,
                    "alleles_match_passport": {ref, alt} == set(fwd_set),
                }
            for pat in _ANCHOR_PATTERNS:
                m = pat.search(text)
                if m:
                    atype = "flanking_seq" if "flank" in m.group(0).lower() else (
                        "hgvs_spdi" if ("spdi" in m.group(0).lower() or "nc_" in m.group(0).lower() or "nm_" in m.group(0).lower() or "nr_" in m.group(0).lower() or "xm_" in m.group(0).lower() or "np_" in m.group(0).lower())
                        else "build_strand_ref_alt"
                    )
                    m_ra = re.search(
                        r"\b(?:ref|reference)(?:\s+allele|\s+base)?\s*[:=]?\s*([ACGT])\b.{0,30}\b(?:alt|alternate)(?:\s+allele|\s+base)?\s*[:=]?\s*([ACGT])\b",
                        text,
                        re.IGNORECASE,
                    )
                    info: dict[str, Any] = {
                        "palindromic": True,
                        "anchored": True,
                        "anchor_type": atype,
                        "anchor_source_id": sid,
                        "anchor_text": m.group(0),
                    }
                    if m_ra:
                        ref, alt = m_ra.group(1).upper(), m_ra.group(2).upper()
                        info["forward_ref"] = ref
                        info["forward_alt"] = alt
                        info["alleles_match_passport"] = {ref, alt} == set(fwd_set)
                    return info
        return None

    target_units = [(sid, txt) for sid, txt in units if any(m.group(1).lower() in allowed for m in _RSID_TOKEN_RE.finditer(txt))]
    hit = _scan(target_units) or _scan(units)
    if hit is not None:
        return hit
    return {
        "palindromic": True,
        "anchored": False,
        "anchor_type": None,
        "anchor_source_id": None,
    }


def find_target_table_rows(
    source_packet: Mapping[str, Any],
    passport: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return metadata for table rows matching target rsID/alias or exact GRCh37/GRCh38 coordinate."""
    allowed = _allowed_rsids(passport)
    coords = _passport_coords(passport)
    coord_set = set(coords.values())
    hits: list[dict[str, Any]] = []
    for t in source_packet.get("tables") or []:
        tid = str(t.get("table_id") or "")
        headers = [str(h) for h in t.get("headers") or []]
        chr_cols = [i for i, h in enumerate(headers) if _CHR_COL_RE.search(h.strip())]
        pos_cols = [i for i, h in enumerate(headers) if _POS_COL_RE.search(h.strip())]
        rsid_cols = [i for i, h in enumerate(headers) if _RSID_COL_RE.search(h.strip())]
        for r_idx, row in enumerate(t.get("rows") or []):
            cells = [str(c) for c in row]
            row_rsids = [m.group(1).lower() for c in cells for m in _RSID_TOKEN_RE.finditer(c)]
            rsid_match = any(r in allowed for r in row_rsids)
            matched_coord: tuple[str, str] | None = None
            norm_cells = {_norm_pos(c) for c in cells if _norm_pos(c)}
            norm_chrs = {_norm_chr(c) for c in cells if c.strip()}
            for ch, pos in coord_set:
                if pos and pos in norm_cells and ch in norm_chrs:
                    matched_coord = (ch, pos)
                    break
            if rsid_match or matched_coord is not None:
                primary_col_rsids = [
                    m.group(1).lower()
                    for ci in rsid_cols
                    if ci < len(cells)
                    for m in _RSID_TOKEN_RE.finditer(cells[ci])
                ]
                hits.append({
                    "table_id": tid,
                    "row_idx": r_idx,
                    "row_label": cells[0] if cells else "",
                    "headers": headers,
                    "cells": cells,
                    "rsid_match": rsid_match,
                    "coord_match": matched_coord,
                    "row_rsids": row_rsids,
                    "primary_col_rsids": primary_col_rsids,
                    "chr_cols": chr_cols,
                    "pos_cols": pos_cols,
                })
    return hits


def check_identity(item: Mapping[str, Any]) -> GateResult:
    """Verify variant identity, coordinate/allele agreement, absence vs. relabel, and palindromic anchors."""
    passport = item["variant_passport"]
    sp = item.get("source_packet") or {}
    allowed = _allowed_rsids(passport)
    fwd_set, paper_set = C.allowed_alleles_for_passport(passport)
    coords = _passport_coords(passport)
    findings: list[Finding] = []

    # Scan prose for exact rsID/alias mentions
    prose_hits: list[str] = []
    for p in sp.get("passages") or []:
        sid = str(p.get("span_id") or "")
        txt = str(p.get("text") or "")
        if any(m.group(1).lower() in allowed for m in _RSID_TOKEN_RE.finditer(txt)):
            prose_hits.append(sid)

    row_hits = find_target_table_rows(sp, passport)
    table_rsid_hits = [h for h in row_hits if h["rsid_match"]]
    coord_only_hits = [h for h in row_hits if (not h["rsid_match"]) and h["coord_match"] is not None]
    any_table_has_rsid = any(
        _RSID_TOKEN_RE.search(str(c))
        for t in sp.get("tables") or []
        for row in t.get("rows") or []
        for c in row
    )

    # 1. Hard VARIANT_IDENTITY_MISMATCH: exact passport (chr, pos) row carries a different non-alias rsID
    for h in coord_only_hits:
        row_ids = h["primary_col_rsids"] or h["row_rsids"]
        if row_ids and not any(rid in allowed for rid in row_ids):
            ch, pos = h["coord_match"]
            findings.append(
                Finding(
                    gate="identity",
                    code=CODE_VAR,
                    severity="hard",
                    rule="coord_matches_different_rsid",
                    message=(
                        f"{h['table_id']} row {h['row_label']!r} matches passport coordinate "
                        f"chr{ch}:{pos} but reports non-alias rsID(s) {row_ids} instead of {sorted(allowed)}."
                    ),
                    source_id=h["table_id"],
                    evidence={
                        "row_label": h["row_label"],
                        "coord": f"chr{ch}:{pos}",
                        "reported_rsids": row_ids,
                        "expected_rsids": sorted(allowed),
                    },
                )
            )

    # 2. Hard VARIANT_IDENTITY_MISMATCH: rsID row has conflicting build/coordinate or incompatible alleles
    for h in table_rsid_hits:
        hdrs = h["headers"]
        cells = h["cells"]
        pos_hdrs_joined = " ".join(hdrs[i] for i in h["pos_cols"])
        is_old_build = bool(_OLD_BUILD_HINT_RE.search(pos_hdrs_joined))
        if coords and h["chr_cols"] and h["pos_cols"] and not is_old_build:
            row_chrs = {_norm_chr(cells[i]) for i in h["chr_cols"] if i < len(cells) and cells[i].strip()}
            row_poss = {_norm_pos(cells[i]) for i in h["pos_cols"] if i < len(cells) and _norm_pos(cells[i])}
            if row_chrs and row_poss:
                valid_coords = set(coords.values())
                matched_any = any((ch, po) in valid_coords for ch in row_chrs for po in row_poss)
                # Only flag if chromosome matches or position is clearly genomic (>= 4 digits) and mismatches BOTH builds
                # Skip tiny numbers or annotation coordinates when header is ambiguous ("Start base").
                pos_col_is_snp_pos = any(
                    re.search(r"\b(?:snp\s*base|pb3[78]|position|pos)\b", hdrs[i], re.I)
                    and "start" not in hdrs[i].lower()
                    and "stop" not in hdrs[i].lower()
                    for i in h["pos_cols"]
                )
                if pos_col_is_snp_pos and not matched_any:
                    findings.append(
                        Finding(
                            gate="identity",
                            code=CODE_VAR,
                            severity="advisory",  # advisory because older/build-36 tables sometimes omit build label
                            rule="rsid_coord_differs_from_grch37_38",
                            message=(
                                f"{h['table_id']} row {h['row_label']!r} reports chr={sorted(row_chrs)} "
                                f"pos={sorted(row_poss)} differing from GRCh37/GRCh38 {coords}."
                            ),
                            source_id=h["table_id"],
                            evidence={"row_chrs": sorted(row_chrs), "row_poss": sorted(row_poss), "passport_coords": coords},
                        )
                    )

        # Single-base allele compatibility check (explicit allele columns only)
        for ci, hname in enumerate(hdrs):
            if ci >= len(cells) or not _ALLELE_COL_RE.search(hname):
                continue
            cell = cells[ci].strip()
            if _STRUCTURAL_VARIANT_RE.search(cell):
                findings.append(
                    Finding(
                        gate="identity",
                        code=CODE_VAR,
                        severity="hard",
                        rule="structural_variant_conflation",
                        message=f"{h['table_id']} row {h['row_label']!r} allele cell {cell!r} indicates non-SNV.",
                        source_id=h["table_id"],
                        evidence={"col_header": hname, "cell_value": cell},
                    )
                )
            elif re.fullmatch(r"[ACGTacgt]", cell):
                if cell.upper() not in paper_set:
                    findings.append(
                        Finding(
                            gate="identity",
                            code=CODE_VAR,
                            severity="hard",
                            rule="allele_outside_passport",
                            message=(
                                f"{h['table_id']} row {h['row_label']!r} reports allele {cell.upper()!r} "
                                f"outside passport forward/complement set {sorted(paper_set)}."
                            ),
                            source_id=h["table_id"],
                            evidence={"col_header": hname, "cell_value": cell, "allowed_alleles": sorted(paper_set)},
                        )
                    )
            else:
                m_pair = re.fullmatch(r"([ACGTacgt])\s*[/|>]\s*([ACGTacgt])", cell)
                if m_pair:
                    pair = {m_pair.group(1).upper(), m_pair.group(2).upper()}
                    comp_set = frozenset(C.COMPLEMENT_BASE[b] for b in fwd_set)
                    if pair not in (fwd_set, comp_set):
                        findings.append(
                            Finding(
                                gate="identity",
                                code=CODE_VAR,
                                severity="hard",
                                rule="allele_pair_outside_passport",
                                message=(
                                    f"{h['table_id']} row {h['row_label']!r} allele pair {cell!r} "
                                    f"is incompatible with passport {sorted(fwd_set)} (and complements)."
                                ),
                                source_id=h["table_id"],
                                evidence={"col_header": hname, "cell_value": cell, "allowed_alleles": sorted(paper_set)},
                            )
                        )

    # 3. Advisory prose-present / table-absent mismatch hint
    if prose_hits and not table_rsid_hits and not coord_only_hits and any_table_has_rsid:
        findings.append(
            Finding(
                gate="identity",
                code=CODE_VAR,
                severity="advisory",
                rule="prose_present_table_absent",
                message=f"Target rsID appears in prose {prose_hits} but not in any table row carrying rsIDs.",
                source_id=prose_hits[0],
                evidence={"prose_span_ids": prose_hits},
            )
        )

    # 4. Absent variant determination (strictly when rsID/alias AND (chr,pos) are absent from packet)
    present_in_packet = bool(prose_hits or table_rsid_hits or coord_only_hits)
    absent_variant = not present_in_packet

    # 5. Palindromic orientation gate (strictly anchor-only; fires ONLY when variant is reported!)
    anchor_info = extract_palindromic_anchor(sp, passport)
    if bool(passport.get("palindromic")) and present_in_packet and not anchor_info.get("anchored"):
        if not any(f.code == CODE_VAR and f.severity == "hard" for f in findings):
            findings.append(
                Finding(
                    gate="identity",
                    code=CODE_AMB,
                    severity="hard",
                    rule="unanchored_palindrome",
                    message=(
                        f"Palindromic variant {passport['rsid']} ({'/'.join(passport['forward_alleles'])}) "
                        "is reported without an explicit {hgvs_spdi, flanking_seq, build_strand_ref_alt} anchor."
                    ),
                    source_id=(table_rsid_hits[0]["table_id"] if table_rsid_hits else (prose_hits[0] if prose_hits else None)),
                    evidence={"rsid": passport["rsid"], "forward_alleles": passport["forward_alleles"]},
                )
            )

    has_hard = any(f.severity == "hard" for f in findings)
    status = "defect" if has_hard else ("absent" if absent_variant else "clean")
    meta = {
        "prose_hits": prose_hits,
        "table_rsid_hit_count": len(table_rsid_hits),
        "coord_only_hit_count": len(coord_only_hits),
        "any_table_has_rsid": any_table_has_rsid,
        "absent_variant": absent_variant,
        "palindromic": bool(passport.get("palindromic")),
        "anchored": bool(anchor_info.get("anchored")),
        "anchor_info": anchor_info,
        "target_rows": [
            {"table_id": h["table_id"], "row_idx": h["row_idx"], "row_label": h["row_label"]}
            for h in (table_rsid_hits or coord_only_hits)
        ],
    }
    return GateResult(name="identity", status=status, findings=tuple(findings), metadata=meta)
