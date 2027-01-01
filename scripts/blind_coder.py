#!/usr/bin/env python3
"""Local, zero-dependency, leak-free blind double-coding reviewer for GenoHalt v0.3.

Serves a self-contained HTML UI on 127.0.0.1 for rating the 60 anonymized items in
data/gold/double_code_60_blind.jsonl. Never imports, reads, or touches
double_code_60_key.jsonl or gold_v0.3.1.jsonl (hard-rejected by path guard).

Usage:
  python3 scripts/blind_coder.py                  # starts UI at http://127.0.0.1:8765
  python3 scripts/blind_coder.py --status         # prints progress without starting server
  python3 scripts/blind_coder.py --port 8766 --out runs/iaa/human_blind_ratings.jsonl
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BLIND_FILE = ROOT / "data" / "gold" / "double_code_60_blind.jsonl"
DEFAULT_OUT_FILE = ROOT / "runs" / "iaa" / "human_blind_ratings.jsonl"

VERDICTS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "HALT_DEFECT")
DEFECT_CODES = (
    "PROVENANCE_UNVERIFIED",
    "VARIANT_IDENTITY_MISMATCH",
    "AMBIGUOUS_ORIENTATION",
    "TABLE_DEFECT",
    "DATA_INCONSISTENCY",
    "DESIGN_CONFOUNDING",
)
_FORBIDDEN_INPUT_MARKERS = ("double_code_60_key", "gold_v0", "_key.jsonl")


def assert_blind_input_path(path: str | Path) -> Path:
    """Reject any sealed key or full gold split path so blind coding stays strictly leak-free."""
    p = Path(path)
    norm = str(p.resolve()).lower().replace("\\", "/")
    raw = str(p).lower().replace("\\", "/")
    for marker in _FORBIDDEN_INPUT_MARKERS:
        if marker in norm or marker in raw:
            raise ValueError(f"Refusing non-blind input path matching {marker!r}: {p}")
    return p


def load_blind_items(path: Path) -> list[dict[str, Any]]:
    safe = assert_blind_input_path(path)
    if not safe.exists():
        raise FileNotFoundError(f"Blind file not found: {safe}")
    items = [json.loads(line) for line in safe.read_text().splitlines() if line.strip()]
    for it in items:
        if "dc_id" not in it and "blind_id" in it:
            it["dc_id"] = str(it["blind_id"])
        if "gold" in it or "item_id" in it or "mutation_operator" in it:
            raise ValueError(f"Blind file appears to contain leaked label fields in {it.get('dc_id')!r}")
    return items


def validate_rating(record: dict[str, Any], valid_dc_ids: set[str]) -> dict[str, Any]:
    dc_id = str(record.get("dc_id", "")).strip()
    if dc_id not in valid_dc_ids:
        raise ValueError(f"Unknown dc_id: {dc_id!r}")
    verdict = str(record.get("verdict", "")).strip()
    if verdict not in VERDICTS:
        raise ValueError(f"Invalid verdict: {verdict!r}")
    raw_codes = record.get("defect_codes") or []
    if not isinstance(raw_codes, list):
        raise ValueError("defect_codes must be a list")
    codes = sorted({str(c).strip() for c in raw_codes if str(c).strip()})
    bad = [c for c in codes if c not in DEFECT_CODES]
    if bad:
        raise ValueError(f"Invalid defect_codes: {bad}")
    if verdict == "HALT_DEFECT" and not codes:
        raise ValueError("HALT_DEFECT requires at least one defect_code")
    if verdict != "HALT_DEFECT" and codes:
        raise ValueError("defect_codes must be empty unless verdict is HALT_DEFECT")
    notes = str(record.get("notes", "")).strip()
    out: dict[str, Any] = {
        "dc_id": dc_id,
        "verdict": verdict,
        "defect_codes": codes,
        "notes": notes,
    }
    if record.get("updated_at"):
        out["updated_at"] = str(record["updated_at"])
    return out


class RatingStore:
    def __init__(self, out_path: Path, valid_dc_ids: list[str]) -> None:
        self.out_path = out_path
        self.order = list(valid_dc_ids)
        self.valid_set = set(valid_dc_ids)
        self._lock = threading.Lock()
        self.ratings: dict[str, dict[str, Any]] = {}
        if out_path.exists():
            for line in out_path.read_text().splitlines():
                if not line.strip():
                    continue
                rec = validate_rating(json.loads(line), self.valid_set)
                self.ratings[rec["dc_id"]] = rec

    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        rec = validate_rating(record, self.valid_set)
        with self._lock:
            self.ratings[rec["dc_id"]] = rec
            self._flush_locked()
        return rec

    def delete(self, dc_id: str) -> None:
        if dc_id not in self.valid_set:
            raise ValueError(f"Unknown dc_id: {dc_id!r}")
        with self._lock:
            self.ratings.pop(dc_id, None)
            self._flush_locked()

    def _flush_locked(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(self.ratings[k], ensure_ascii=False) + "\n"
            for k in self.order
            if k in self.ratings
        ]
        fd, tmp_name = tempfile.mkstemp(dir=str(self.out_path.parent), prefix=".iaa_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.writelines(lines)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.out_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self.ratings)


_PAGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GenoHalt v0.3 — Blind Double-Coding</title>
<style>
  :root {
    --bg: #0f1419; --panel: #171e26; --panel2: #1f2933; --border: #2e3b48;
    --text: #e6edf3; --muted: #93a4b5; --accent: #58a6ff;
    --sup: #2ea043; --ref: #f85149; --nei: #d29922; --halt: #a371f7;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.45; }
  header { position: sticky; top: 0; z-index: 10; background: var(--panel); border-bottom: 1px solid var(--border); padding: 10px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }
  header h1 { margin: 0; font-size: 15px; font-weight: 600; }
  .progress { color: var(--muted); font-family: var(--mono); font-size: 13px; }
  .spacer { flex: 1; }
  button { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #1f6feb; border-color: #388bfd; font-weight: 600; }
  .pill-grid { display: flex; flex-wrap: wrap; gap: 4px; padding: 8px 16px; background: #121820; border-bottom: 1px solid var(--border); }
  .pill { width: 28px; height: 22px; font-size: 11px; font-family: var(--mono); border-radius: 4px; border: 1px solid var(--border); background: var(--panel); color: var(--muted); padding: 0; }
  .pill.active { border: 2px solid #fff; color: #fff; }
  .pill.v-SUPPORTS { background: rgba(46,160,67,.35); color: #aff5b4; }
  .pill.v-REFUTES { background: rgba(248,81,73,.35); color: #ffdcd7; }
  .pill.v-NOT_ENOUGH_INFO { background: rgba(210,153,34,.35); color: #fae17d; }
  .pill.v-HALT_DEFECT { background: rgba(163,113,247,.38); color: #e2c5ff; }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: 14px; padding: 14px 16px 60px; }
  @media (max-width: 1100px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; margin-bottom: 12px; }
  .card h2 { margin: 0 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .claim { font-size: 16px; font-weight: 600; color: #fff; margin: 4px 0 8px; }
  .kv { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 6px 12px; font-family: var(--mono); font-size: 12px; }
  .kv span.k { color: var(--muted); }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 99px; font-family: var(--mono); font-size: 11px; border: 1px solid var(--border); }
  .badge.pal { background: rgba(210,153,34,.2); border-color: #d29922; color: #fae17d; }
  .passage { border-left: 3px solid var(--border); padding: 4px 10px; margin: 8px 0; background: #131922; border-radius: 0 4px 4px 0; }
  .passage .sid { font-family: var(--mono); font-size: 11px; color: var(--accent); font-weight: 600; }
  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 6px; margin-top: 6px; }
  table { border-collapse: collapse; width: max-content; min-width: 100%; font-family: var(--mono); font-size: 12px; }
  th, td { border: 1px solid var(--border); padding: 5px 8px; text-align: left; white-space: pre; }
  th { background: #222d3a; color: #f0f6fc; font-weight: 600; }
  tr:hover td { background: rgba(88,166,255,.08); }
  .sidebar { position: sticky; top: 58px; align-self: start; }
  .verdict-btn { width: 100%; text-align: left; padding: 9px 12px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; font-weight: 600; }
  .verdict-btn kbd, .kbd { font-family: var(--mono); font-size: 11px; color: var(--muted); background: #0f1419; border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px; }
  .verdict-btn.selected.SUPPORTS { background: rgba(46,160,67,.3); border-color: var(--sup); }
  .verdict-btn.selected.REFUTES { background: rgba(248,81,73,.3); border-color: var(--ref); }
  .verdict-btn.selected.NOT_ENOUGH_INFO { background: rgba(210,153,34,.3); border-color: var(--nei); }
  .verdict-btn.selected.HALT_DEFECT { background: rgba(163,113,247,.32); border-color: var(--halt); }
  .code-item { display: flex; align-items: center; gap: 8px; padding: 5px 6px; border-radius: 5px; font-family: var(--mono); font-size: 12px; cursor: pointer; }
  .code-item:hover { background: var(--panel2); }
  .code-item.disabled { opacity: .4; pointer-events: none; }
  textarea { width: 100%; min-height: 68px; background: #0f1419; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px; font-family: var(--sans); font-size: 13px; resize: vertical; }
  .status-line { font-family: var(--mono); font-size: 12px; color: #7ee787; min-height: 18px; margin-top: 6px; }
  .status-line.err { color: #ff7b72; }
  .codebook { font-size: 12px; color: var(--muted); line-height: 1.45; }
  .codebook strong { color: var(--text); }
  .hidden { display: none; }
  pre.eaf { margin: 4px 0 0; font-family: var(--mono); font-size: 11px; color: var(--muted); white-space: pre-wrap; }
</style>
</head>
<body>
<header>
  <h1>GenoHalt v0.3 Blind Double-Coding</h1>
  <span class="badge" id="curId">dc-000</span>
  <span class="progress" id="progressText">0 / 60 coded</span>
  <span class="spacer"></span>
  <button id="prevBtn" title="Prev (p / Left)">&larr; Prev</button>
  <button id="nextUncodedBtn" title="Next uncoded (u)">Next Uncoded</button>
  <button id="nextBtn" class="primary" title="Save & Next (n / Right)">Save &amp; Next &rarr;</button>
  <button id="cbToggleBtn" title="Codebook (c)">Codebook</button>
</header>
<div class="pill-grid" id="pillGrid"></div>
<main>
  <section id="evidenceCol"></section>
  <aside class="sidebar">
    <div class="card">
      <h2>Level 1 — Verdict (1–4)</h2>
      <div id="verdictBox"></div>
      <h2 style="margin-top:12px">Level 2 — Defect Codes (a–f, HALT only)</h2>
      <div id="codesBox"></div>
      <h2 style="margin-top:12px">Notes (optional)</h2>
      <textarea id="notesInput" placeholder="Brief rationale or edge-case note..."></textarea>
      <div style="display:flex; gap:8px; margin-top:8px;">
        <button id="saveBtn" class="primary" style="flex:1">Save (s)</button>
        <button id="clearBtn">Clear</button>
      </div>
      <div class="status-line" id="statusLine"></div>
    </div>
    <div class="card codebook" id="codebookCard">
      <h2>5-Step Decision Tree (Stop at first gate)</h2>
      <p><strong>1. PROVENANCE_UNVERIFIED:</strong> ID mismatch vs <code>expected_identifier</code>, retracted/withdrawn, corrigendum/erratum altering estimates, thesis/preprint caveat.</p>
      <p><strong>2. Identity / Orientation:</strong> non-alias rsID, build/coord swap, multiallelic wrong alt, SNP vs indel/CNV &rarr; <code>VARIANT_IDENTITY_MISMATCH</code>. Palindromic (<code>A/T</code>, <code>C/G</code>) without explicit <code>{hgvs_spdi, flanking_seq, build_strand_ref_alt}</code> anchor &rarr; <code>AMBIGUOUS_ORIENTATION</code>. <em>EAF never resolves strand.</em></p>
      <p><strong>3. NOT_ENOUGH_INFO:</strong> clean packet missing the claimed variant/endpoint/specimen/population/model. Clean papers only.</p>
      <p><strong>4. In-Scope Defects:</strong> <code>TABLE_DEFECT</code> (case-sensitive dup/typo headers like <code>TT/Tt/Tt</code>, missing decisive cols, shifted rows); <code>DATA_INCONSISTENCY</code> (OR outside 95% CI, OR/SE&le;0, subgroup sums mismatch, Wald mismatch); <code>DESIGN_CONFOUNDING</code> (pooled arms, mixed assays/specimens, PRS as SNP).</p>
      <p><strong>5. SUPPORTS / REFUTES:</strong> check exact tested effect/risk allele header/footnote (never assume alphabetical), CI excludes 1.0 (OR) or 0.0 (&beta;), map to forward strand, compare direction.</p>
      <p style="margin-bottom:0"><span class="kbd">1-4</span> verdict &middot; <span class="kbd">a-f</span> defect &middot; <span class="kbd">p/n</span> or <span class="kbd">&larr;/&rarr;</span> nav &middot; <span class="kbd">u</span> uncoded &middot; <span class="kbd">s</span> save</p>
    </div>
  </aside>
</main>
<script>
const VERDICTS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "HALT_DEFECT"];
const CODES = [
  "PROVENANCE_UNVERIFIED",
  "VARIANT_IDENTITY_MISMATCH",
  "AMBIGUOUS_ORIENTATION",
  "TABLE_DEFECT",
  "DATA_INCONSISTENCY",
  "DESIGN_CONFOUNDING"
];
const KEYS = ["a","b","c","d","e","f"];
let ITEMS = [];
let RATINGS = {};
let IDX = 0;
let draftVerdict = "";
let draftCodes = new Set();

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

function setStatus(msg, isErr=false) {
  const el = document.getElementById("statusLine");
  el.textContent = msg;
  el.className = isErr ? "status-line err" : "status-line";
}

function renderPills() {
  const g = document.getElementById("pillGrid");
  g.innerHTML = "";
  ITEMS.forEach((it, i) => {
    const r = RATINGS[it.dc_id];
    const b = document.createElement("button");
    b.className = "pill" + (i === IDX ? " active" : "") + (r ? " v-" + r.verdict : "");
    b.textContent = String(i).padStart(2, "0");
    b.title = it.dc_id + (r ? " — " + r.verdict + (r.defect_codes.length ? " ["+r.defect_codes.join(",")+"]" : "") : " — uncoded");
    b.onclick = () => goTo(i);
    g.appendChild(b);
  });
  document.getElementById("progressText").textContent = `${Object.keys(RATINGS).length} / ${ITEMS.length} coded`;
}

function renderControls() {
  const vb = document.getElementById("verdictBox");
  vb.innerHTML = "";
  VERDICTS.forEach((v, i) => {
    const b = document.createElement("button");
    b.className = "verdict-btn " + v + (draftVerdict === v ? " selected" : "");
    b.innerHTML = `<span>${v}</span><kbd>${i+1}</kbd>`;
    b.onclick = () => selectVerdict(v);
    vb.appendChild(b);
  });
  const cb = document.getElementById("codesBox");
  cb.innerHTML = "";
  CODES.forEach((c, i) => {
    const lbl = document.createElement("label");
    lbl.className = "code-item" + (draftVerdict !== "HALT_DEFECT" ? " disabled" : "");
    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = draftCodes.has(c);
    chk.onchange = () => toggleCode(c);
    lbl.appendChild(chk);
    const sp = document.createElement("span");
    sp.style.flex = "1";
    sp.textContent = c;
    lbl.appendChild(sp);
    const k = document.createElement("span");
    k.className = "kbd";
    k.textContent = KEYS[i];
    lbl.appendChild(k);
    cb.appendChild(lbl);
  });
}

function renderItem() {
  const it = ITEMS[IDX];
  document.getElementById("curId").textContent = it.dc_id;
  const cc = it.candidate_claim || {};
  const vp = it.variant_passport || {};
  const sp = it.source_packet || {};
  const dh = sp.document_header || {};
  const aspec = it.audit_spec || {};
  const pl = vp.placements || {};
  const plText = Object.entries(pl).map(([b, d]) => `${b}: chr${d.chromosome}:${d.position} ${d.ref}>${(d.alts||[]).join(",")}`).join("  |  ");
  const eaf = vp.ancestry_eaf ? `${vp.ancestry_eaf.source || ""}: ${JSON.stringify(vp.ancestry_eaf.values || {})}` : "none";
  const ac = it.anchor_context ? `\nanchor_context: ${JSON.stringify(it.anchor_context)}` : "";

  let html = `
    <div class="card">
      <h2>Candidate Claim &amp; Audit Spec</h2>
      <div class="claim">${esc(cc.claim_text)}</div>
      <div class="kv">
        <div><span class="k">effect_allele_fwd:</span> ${esc(cc.effect_allele_forward)}</div>
        <div><span class="k">comparator_fwd:</span> ${esc(cc.comparator_allele_forward)}</div>
        <div><span class="k">claimed_direction:</span> ${esc(cc.claimed_direction)}</div>
        <div><span class="k">phenotype:</span> ${esc(cc.phenotype)}</div>
        <div><span class="k">audit_spec:</span> ${esc(aspec.table_id)} / ${esc(aspec.row_scope)} / ${esc(aspec.col_name)}</div>
        <div><span class="k">expected_id:</span> ${esc(sp.expected_identifier)}</div>
      </div>
    </div>
    <div class="card">
      <h2>Variant Passport</h2>
      <div class="kv">
        <div><span class="k">rsid:</span> <strong>${esc(vp.rsid)}</strong></div>
        <div><span class="k">gene:</span> ${esc(vp.gene || "—")}</div>
        <div><span class="k">aliases:</span> ${esc((vp.aliases || []).join(", ") || "[]")}</div>
        <div><span class="k">forward_alleles:</span> ${esc((vp.forward_alleles || []).join("/"))}</div>
        <div><span class="k">palindromic:</span> ${vp.palindromic ? '<span class="badge pal">true</span>' : '<span class="badge">false</span>'}</div>
      </div>
      <pre class="eaf">placements: ${esc(plText)}
ancestry_eaf: ${esc(eaf)}${esc(ac)}</pre>
    </div>
    <div class="card">
      <h2>Document Header</h2>
      <div style="font-weight:600; margin-bottom:4px;">${esc(dh.title || "")}</div>
      <div class="kv">
        <div><span class="k">pmcid:</span> ${esc(dh.pmcid || "—")}</div>
        <div><span class="k">license:</span> ${esc(dh.license || "—")}</div>
        ${Object.entries(dh).filter(([k]) => !["title","pmcid","license"].includes(k)).map(([k,v]) => `<div><span class="k">${esc(k)}:</span> ${esc(v)}</div>`).join("")}
      </div>
    </div>
    <div class="card">
      <h2>Passages (${(sp.passages || []).length})</h2>
      ${(sp.passages || []).map(p => `<div class="passage"><div class="sid">${esc(p.span_id)}${p.section ? " · " + esc(p.section) : ""}</div><div>${esc(p.text)}</div></div>`).join("") || '<div style="color:var(--muted)">(none)</div>'}
    </div>
    <div class="card">
      <h2>Tables (${(sp.tables || []).length}) — exact capitalization preserved</h2>
      ${(sp.tables || []).map(t => `
        <div style="margin-bottom:10px;">
          <div style="font-family:var(--mono); font-size:12px; color:var(--accent);"><strong>${esc(t.table_id)}</strong> — ${esc(t.caption || "")}</div>
          <div class="table-wrap"><table>
            <thead><tr>${(t.headers || []).map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead>
            <tbody>${(t.rows || []).map(row => `<tr>${row.map(cell => `<td>${esc(cell)}</td>`).join("")}</tr>`).join("")}</tbody>
          </table></div>
        </div>`).join("") || '<div style="color:var(--muted)">(none)</div>'}
    </div>
  `;
  document.getElementById("evidenceCol").innerHTML = html;

  const r = RATINGS[it.dc_id];
  draftVerdict = r ? r.verdict : "";
  draftCodes = new Set(r ? r.defect_codes : []);
  document.getElementById("notesInput").value = r ? (r.notes || "") : "";
  renderControls();
  renderPills();
  setStatus(r ? `Loaded saved rating (${r.verdict})` : "Uncoded");
}

async function saveCurrent(silentIfEmpty=false) {
  const it = ITEMS[IDX];
  if (!draftVerdict) {
    if (!silentIfEmpty) setStatus("Select a verdict first (1–4).", true);
    return false;
  }
  if (draftVerdict === "HALT_DEFECT" && draftCodes.size === 0) {
    setStatus("HALT_DEFECT requires at least one defect_code (a–f).", true);
    return false;
  }
  const payload = {
    dc_id: it.dc_id,
    verdict: draftVerdict,
    defect_codes: draftVerdict === "HALT_DEFECT" ? Array.from(draftCodes).sort() : [],
    notes: document.getElementById("notesInput").value.trim(),
    updated_at: new Date().toISOString()
  };
  const resp = await fetch("/api/rate", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  const body = await resp.json();
  if (!resp.ok) {
    setStatus(body.error || "Save failed", true);
    return false;
  }
  RATINGS[it.dc_id] = body.rating;
  renderPills();
  setStatus(`Saved ${it.dc_id}: ${body.rating.verdict}${body.rating.defect_codes.length ? " ["+body.rating.defect_codes.join(",")+"]" : ""}`);
  return true;
}

function selectVerdict(v) {
  draftVerdict = v;
  if (v !== "HALT_DEFECT") draftCodes.clear();
  renderControls();
  if (v !== "HALT_DEFECT" || draftCodes.size > 0) saveCurrent(true);
  else setStatus("Pick 1+ defect codes (a–f) to auto-save HALT_DEFECT.");
}

function toggleCode(c) {
  if (draftVerdict !== "HALT_DEFECT") return;
  if (draftCodes.has(c)) draftCodes.delete(c); else draftCodes.add(c);
  renderControls();
  if (draftCodes.size > 0) saveCurrent(true);
}

function goTo(i) {
  if (i < 0 || i >= ITEMS.length) return;
  IDX = i;
  renderItem();
  window.scrollTo({top: 0, behavior: "instant"});
}

function nextUncoded() {
  for (let step = 1; step <= ITEMS.length; step++) {
    const j = (IDX + step) % ITEMS.length;
    if (!RATINGS[ITEMS[j].dc_id]) { goTo(j); return; }
  }
  setStatus("All 60 items coded! Ready to run scripts/score_iaa.py.");
}

document.getElementById("prevBtn").onclick = () => goTo(IDX - 1);
document.getElementById("nextBtn").onclick = async () => { if (await saveCurrent(true) || !draftVerdict) goTo(IDX + 1); };
document.getElementById("nextUncodedBtn").onclick = nextUncoded;
document.getElementById("saveBtn").onclick = () => saveCurrent(false);
document.getElementById("clearBtn").onclick = async () => {
  const dc_id = ITEMS[IDX].dc_id;
  await fetch("/api/rate/" + encodeURIComponent(dc_id), {method: "DELETE"});
  delete RATINGS[dc_id];
  draftVerdict = ""; draftCodes.clear();
  document.getElementById("notesInput").value = "";
  renderControls(); renderPills();
  setStatus("Cleared " + dc_id);
};
document.getElementById("cbToggleBtn").onclick = () => {
  document.getElementById("codebookCard").classList.toggle("hidden");
};

document.addEventListener("keydown", async (e) => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
  if (e.key >= "1" && e.key <= "4") { selectVerdict(VERDICTS[Number(e.key)-1]); return; }
  const ki = KEYS.indexOf(e.key.toLowerCase());
  if (ki >= 0 && (draftVerdict === "HALT_DEFECT" || e.key.toLowerCase() !== "c")) { toggleCode(CODES[ki]); return; }
  if (e.key === "ArrowRight" || e.key.toLowerCase() === "n") {
    if (draftVerdict) { const ok = await saveCurrent(true); if (!ok) return; }
    goTo(IDX + 1);
  } else if (e.key === "ArrowLeft" || e.key.toLowerCase() === "p") {
    goTo(IDX - 1);
  } else if (e.key.toLowerCase() === "u") {
    nextUncoded();
  } else if (e.key.toLowerCase() === "s") {
    saveCurrent(false);
  } else if (e.key.toLowerCase() === "c" && draftVerdict !== "HALT_DEFECT") {
    document.getElementById("codebookCard").classList.toggle("hidden");
  }
});

(async function init() {
  const r = await fetch("/api/data");
  const d = await r.json();
  ITEMS = d.items;
  RATINGS = d.ratings;
  const firstUncoded = ITEMS.findIndex(it => !RATINGS[it.dc_id]);
  IDX = firstUncoded >= 0 ? firstUncoded : 0;
  renderItem();
})();
</script>
</body>
</html>
"""


def make_handler(items: list[dict[str, Any]], store: RatingStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                raw = _PAGE_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/data":
                self._send_json(HTTPStatus.OK, {"items": items, "ratings": store.snapshot()})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/rate":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                rec = store.save(data)
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {"ok": True, "rating": rec, "count": len(store.snapshot())})

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            prefix = "/api/rate/"
            if not path.startswith(prefix):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            dc_id = path[len(prefix):]
            try:
                store.delete(dc_id)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {"ok": True, "count": len(store.snapshot())})

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Leak-free local blind double-coding UI (0 CU)")
    ap.add_argument("--blind-file", type=Path, default=DEFAULT_BLIND_FILE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_FILE)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--status", action="store_true", help="Show coding progress and exit")
    ap.add_argument("--open-browser", action="store_true")
    args = ap.parse_args(argv)

    items = load_blind_items(args.blind_file)
    dc_ids = [str(it["dc_id"]) for it in items]
    store = RatingStore(args.out, dc_ids)

    if args.status:
        snap = store.snapshot()
        remaining = [k for k in dc_ids if k not in snap]
        print(f"Blind file: {args.blind_file} ({len(dc_ids)} items)")
        print(f"Ratings file: {args.out}")
        print(f"Coded: {len(snap)} / {len(dc_ids)} (remaining: {len(remaining)})")
        if remaining:
            print("Remaining:", ", ".join(remaining[:20]) + (" ..." if len(remaining) > 20 else ""))
        return 0

    server = ThreadingHTTPServer((args.host, args.port), make_handler(items, store))
    url = f"http://{args.host}:{args.port}/"
    print(f"Blind coder serving {len(items)} items at {url}", flush=True)
    print(f"Auto-saving to: {args.out} ({len(store.snapshot())}/{len(items)} already coded)", flush=True)
    print("Key file is strictly unread and blocked. Press Ctrl+C to stop.", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\nStopped. Saved {len(store.snapshot())}/{len(items)} ratings to {args.out}.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
