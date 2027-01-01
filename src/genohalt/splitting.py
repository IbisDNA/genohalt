"""GenoHalt v0.3 split disjointness checks (pmcid / component / rsid)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .contracts import source_document_key

def check_split_disjointness(
    train_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    test_items: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Verify zero overlap of split_component_id, pmcid/source key, and rsid across splits."""
    def _keys(items: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str], set[str]]:
        comps = {str(it["split_component_id"]) for it in items}
        docs = {source_document_key(it["source_packet"]) for it in items}
        rsids = {str(it["variant_passport"]["rsid"]) for it in items}
        return comps, docs, rsids

    tr_c, tr_d, tr_r = _keys(train_items)
    va_c, va_d, va_r = _keys(val_items)
    te_c, te_d, te_r = _keys(test_items)

    return {
        "component_overlap": sorted((tr_c & va_c) | (tr_c & te_c) | (va_c & te_c)),
        "source_doc_overlap": sorted((tr_d & va_d) | (tr_d & te_d) | (va_d & te_d)),
        "rsid_overlap": sorted((tr_r & va_r) | (tr_r & te_r) | (va_r & te_r)),
    }
