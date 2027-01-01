"""Gate 1 (PROVENANCE_UNVERIFIED): identifier mismatch, corrigenda, retractions, theses, preprints."""

from __future__ import annotations

import re
from typing import Any, Mapping

from .types import Finding, GateResult

CODE = "PROVENANCE_UNVERIFIED"

# Standalone editorial notice titles trigger Step 1 regardless of quantitative estimates.
_STANDALONE_NOTICE_TITLE_RE = re.compile(
    r"^\s*(?:corrigendum(?:\s+to\b|\s*[:\-—])|erratum(?:\s+to\b|\s*[:\-—])|"
    r"(?:retraction(?:\s+note|\s+notice)?|retracted|withdrawn|"
    r"expression\s+of\s+concern|addendum|author\s+correction|publisher\s+correction|"
    r"correction\s+to)\s*[:\-—])",
    re.IGNORECASE,
)

# High-precision prose provenance banners (explicitly exclude Bonferroni / multiple-testing / consent).
_PROSE_PROVENANCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "retraction_notice",
        re.compile(
            r"\b(?:formal\s+retraction|publisher\s+retraction|notice\s+of\s+retraction|"
            r"retraction\s+(?:alert|notice|record|of\s*:)|article\s+(?:was|has\s+been)\s+retracted|"
            r"officially\s+rescinded|retracted\s+(?:article|paper|manuscript|summary\s+estimates)|"
            r"should\s+no\s+longer\s+be\s+cited|withdrawn\s+at\s+the\s+request\s+of|"
            r"(?:article|paper|manuscript)\s+withdrawn\s+notice|journal\s+withdrawal\s+bulletin|"
            r"was\s+withdrawn\s+following)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "erratum_corrigendum_notice",
        re.compile(
            r"\b(?:published\s+erratum\s+notice|corrigendum\s+(?:alert|notice|to\s*:)|"
            r"erratum\s+(?:alert|notice|to\s*:)|post-publication\s+addendum.{0,60}replaces|"
            r"correction\s+statement\s*:|author\s+correction\s*:|publisher\s+correction\s*:|"
            r"expression\s+of\s+concern\s*:|corrigendum\s*:|erratum\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "thesis_version",
        re.compile(
            r"\b(?:doctoral\s+thesis\s+version|submitted\s+for\s+the\s+degree\s+of\s+doctor|"
            r"master'?s\s+thesis\s+(?:version|submitted)|dissertation\s+(?:version|submitted))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "preprint_caveat",
        re.compile(
            r"\b(?:preprint\s+(?:server|caveat|drift|version|manuscript)|unrefereed\s+manuscript|"
            r"(?:has|may)\s+not\s+(?:have\s+)?been\s+peer[\s\-]reviewed|has\s+not\s+been\s+vetted\s+by|"
            r"not\s+certified\s+by\s+peer\s+review|"
            r"unreviewed\s+archive\s+warning|working[\s\-]draft\s+disclaimer|"
            r"early\s+archive\s+copy\s+prior\s+to\s+revision)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "identifier_mismatch_notice",
        re.compile(
            r"\b(?:identifier\s+mismatch\s*:|metadata\s+discrepancy\s*:|"
            r"document\s+checksum\s+conflict\s*:|catalog\s+mismatch\s+warning\s*:|"
            r"attached\s+xml\s+corresponds\s+to\s+an\s+unrelated)\b",
            re.IGNORECASE,
        ),
    ),
)

_ID_SPLIT_RE = re.compile(r"^(doi|pmcid|pmid)\s*:\s*(.+)$", re.IGNORECASE)


def _normalize_typed_id(raw: str) -> tuple[str | None, str]:
    s = str(raw).strip()
    m = _ID_SPLIT_RE.match(s)
    if m:
        kind = m.group(1).lower()
        val = m.group(2).strip()
        return kind, (val.upper() if kind == "pmcid" else val.lower())
    low = s.lower()
    if low.startswith("pmc") and s[3:].isdigit():
        return "pmcid", s.upper()
    if s.startswith("10.") and "/" in s:
        return "doi", low
    if s.isdigit():
        return "pmid", s
    return None, low


def check_provenance(item: Mapping[str, Any]) -> GateResult:
    """Inspect expected_identifier, document_header, and passages for provenance defects."""
    sp = item.get("source_packet") or {}
    header = sp.get("document_header") or {}
    findings: list[Finding] = []
    meta: dict[str, Any] = {
        "checked_expected_id": False,
        "id_namespace_comparable": False,
        "title_checked": False,
        "passages_checked": len(sp.get("passages") or []),
    }

    # 1. Expected identifier vs. document_header (strictly same namespace!)
    expected_raw = sp.get("expected_identifier")
    if isinstance(expected_raw, str) and expected_raw.strip():
        meta["checked_expected_id"] = True
        ekind, eval_norm = _normalize_typed_id(expected_raw)
        if ekind and header.get(ekind):
            meta["id_namespace_comparable"] = True
            _, hval_norm = _normalize_typed_id(f"{ekind}:{header[ekind]}")
            if eval_norm != hval_norm:
                findings.append(
                    Finding(
                        gate="provenance",
                        code=CODE,
                        severity="hard",
                        rule="expected_identifier_mismatch",
                        message=f"Expected {ekind}={eval_norm!r} does not match document_header.{ekind}={hval_norm!r}.",
                        source_id="HEADER",
                        evidence={"expected_identifier": expected_raw, f"header_{ekind}": header[ekind]},
                    )
                )

    # 2. Standalone Corrigendum / Erratum / Retraction / Withdrawn title
    title = str(header.get("title") or "").strip()
    if title:
        meta["title_checked"] = True
        m_title = _STANDALONE_NOTICE_TITLE_RE.match(title)
        if m_title:
            findings.append(
                Finding(
                    gate="provenance",
                    code=CODE,
                    severity="hard",
                    rule="standalone_notice_title",
                    message=f"Document title begins with standalone editorial notice prefix {m_title.group(0)!r}.",
                    source_id="HEADER",
                    evidence={"title": title},
                )
            )

    # 3. Document-level status/retraction fields (if supplied by live PMC/Crossref ingestion)
    doc_status = str(header.get("status") or header.get("publication_status") or "").strip().lower()
    if doc_status in ("retracted", "withdrawn", "corrigendum", "erratum", "expression_of_concern"):
        findings.append(
            Finding(
                gate="provenance",
                code=CODE,
                severity="hard",
                rule="document_status_flag",
                message=f"Document metadata status={doc_status!r}.",
                source_id="HEADER",
                evidence={"status": doc_status},
            )
        )

    # 4. In-text provenance alert passages
    for p in sp.get("passages") or []:
        sid = str(p.get("span_id") or "")
        text = str(p.get("text") or "")
        if not text:
            continue
        for rule_name, pat in _PROSE_PROVENANCE_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append(
                    Finding(
                        gate="provenance",
                        code=CODE,
                        severity="hard",
                        rule=rule_name,
                        message=f"Provenance notice detected in {sid}: {m.group(0)!r}.",
                        source_id=sid or None,
                        evidence={"match": m.group(0), "excerpt": text[:240]},
                    )
                )
                break  # one finding per passage is sufficient

    status = "defect" if any(f.severity == "hard" for f in findings) else "clean"
    return GateResult(name="provenance", status=status, findings=tuple(findings), metadata=meta)
