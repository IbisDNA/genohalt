"""Offline tests for eval/baseline_runner.py using a mocked OpenAI-compatible HTTP server."""

import importlib.util
import json
import sys
import threading
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genohalt import contracts as C, gate as GATE, grader as G

_spec = importlib.util.spec_from_file_location("baseline_runner", ROOT / "eval" / "baseline_runner.py")
BR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BR)

REQUESTS: list[dict] = []


def _valid_completion(verdict="SUPPORTS", quote=None):
    obj = {
        "verdict": verdict,
        "defect_codes": [],
        "strand_resolution": {"paper_effect_allele": None, "mapped_forward_allele": None, "orientation_status": "NOT_STATED"},
        "extracted_numbers": {k: None for k in ("n_recruited", "n_analyzed", "printed_total", "recomputed_total", "point_estimate", "ci_low", "ci_high")},
        "evidence_spans": [{"source_id": "P1", "quote": quote}] if quote else [],
        "rationale": "mock response",
    }
    return json.dumps(obj)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        REQUESTS.append(body)
        message = {
            "role": "assistant",
            "content": _valid_completion(),
            "reasoning_content": "mock reasoning",
        }
        resp = {"id": "chatcmpl-test", "object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
        raw = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_prompt_contract_and_redaction():
    items = BR.load_items()
    item = items[0]
    msgs = BR.build_messages(item, redact_source=False)
    assert msgs[0] == {"role": "system", "content": C.OUTPUT_CONTRACT_PROMPT}
    payload = json.loads(msgs[1]["content"])
    assert "source_packet" in payload
    assert "gold" not in payload and "item_id" not in payload and "split_component_id" not in payload
    red = BR.build_messages(item, redact_source=True)
    payload_r = json.loads(red[1]["content"])
    assert "source_packet" not in payload_r
    assert red[0]["content"] == C.OUTPUT_CONTRACT_PROMPT


def test_reasoning_content_reassembly():
    comp = BR.assemble_completion({"reasoning_content": "step by step", "content": _valid_completion()})
    assert comp.startswith("<think>step by step</think>\n{")
    parsed = G.parse_completion(comp, BR.load_items()[0]["variant_passport"])
    assert parsed.valid, parsed.error
    # Newer vLLM reasoning parser populates `message.reasoning`
    comp2 = BR.assemble_completion({"reasoning": "alt field", "content": _valid_completion()})
    assert comp2.startswith("<think>alt field</think>\n{")
    assert G.parse_completion(comp2, BR.load_items()[0]["variant_passport"]).valid


def test_loop_detection():
    # Length cutoffs without repetition must count as truncated, NOT repetition loops.
    assert BR.is_repetition_loop("short non-repeating reasoning cutoff") is False
    repeated = ("let me double check the alleles carefully here. ") * 20
    assert BR.is_repetition_loop(repeated) is True
    it = BR.load_items()[0]
    r_trunc = BR._record("normal reasoning cut off at limit", it, "m", "greedy", 0, finish_reason="length")
    r_loop = BR._record(repeated, it, "m", "greedy", 1, finish_reason="stop")
    assert r_trunc["finish_reason"] == "length" and r_trunc["repetition_loop"] is False
    assert r_loop["finish_reason"] == "stop" and r_loop["repetition_loop"] is True
    m = BR.compute_mode_metrics([r_trunc, r_loop], [it], mode="greedy", model_id="m")
    assert m["truncated_count"] == 1 and m["repetition_loop_count"] == 1


def test_runner_resume_and_mock_requests():
    REQUESTS.clear()
    srv, base = _server()
    try:
        items = BR.load_items()[:2]
        runs_dir = Path("/tmp/genohalt-test-runs")
        if runs_dir.exists():
            import shutil
            shutil.rmtree(runs_dir)
        jsonl = BR.run_mode(items, base_url=base, model="mock/model", slug="mock-model", mode="greedy", runs_dir=runs_dir)
        recs = BR.load_records(jsonl)
        assert len(recs) == 2 and len(REQUESTS) == 2
        assert REQUESTS[0]["messages"][0]["content"] == C.OUTPUT_CONTRACT_PROMPT
        user_payload = json.loads(REQUESTS[0]["messages"][1]["content"])
        assert "gold" not in user_payload and "source_packet" in user_payload
        # reward matches grader directly
        assert recs[0]["result"]["total"] == G.grade_completion(recs[0]["completion"], items[0]).total
        # resume skips completed item ids
        BR.run_mode(items, base_url=base, model="mock/model", slug="mock-model", mode="greedy", runs_dir=runs_dir)
        assert len(REQUESTS) == 2
        assert len(BR.load_records(jsonl)) == 2
        # redacted mode strips source_packet in the actual request
        BR.run_mode(items[:1], base_url=base, model="mock/model", slug="mock-model", mode="redacted", runs_dir=runs_dir)
        assert "source_packet" not in json.loads(REQUESTS[-1]["messages"][1]["content"])
        # concurrency > 1 writes all unique records cleanly and folds generation metadata into summary
        BR.run_mode(items, base_url=base, model="mock/model", slug="mock-conc", mode="greedy", runs_dir=runs_dir, concurrency=2, chat_template_kwargs={"enable_thinking": False})
        conc_recs = BR.load_records(runs_dir / "mock-conc" / "greedy.jsonl")
        assert len(conc_recs) == 2 and len({r["item_id"] for r in conc_recs}) == 2
        assert conc_recs[0]["finish_reason"] == "stop"
        summary = BR.aggregate_runs(runs_dir, items)
        assert summary["models"]["mock-conc"]["modes"]["greedy"]["generation"]["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        srv.shutdown()


def test_overlong_quote_only_count():
    q = " ".join(["word"] * 45)
    item = {
        "item_id": "ol-1", "split_component_id": "comp-ol",
        "variant_passport": BR.load_items()[0]["variant_passport"],
        "candidate_claim": {"claim_text": "x"},
        "source_packet": {
            "expected_identifier": "doi:10.1/ol",
            "document_header": {"title": "t", "license": "CC BY", "pmcid": "PMC999"},
            "passages": [{"span_id": "P1", "section": "", "text": f"Leading sentence for context. {q}."}],
            "tables": [],
        },
        "gold": {"verdict": "SUPPORTS", "defect_codes": [], "critical_prose_spans": [], "critical_table_cells": [], "audit_targets": {}},
    }
    comp = _valid_completion(quote=q)
    b = G.grade_completion(comp, item)
    assert b.fabricated is True
    assert BR.count_overlong_quote_only(comp, item) == 1
    short = _valid_completion(quote="Leading sentence for context.")
    assert BR.count_overlong_quote_only(short, item) == 0


def test_variance_metrics_match_gate():
    items = BR.load_items()[:1]
    it = items[0]
    recs = [BR._record(_valid_completion("SUPPORTS"), it, "m", "grpo_probe", 0),
            BR._record(_valid_completion("REFUTES"), it, "m", "grpo_probe", 1)]
    m = BR.compute_mode_metrics(recs, items, mode="grpo_probe", model_id="m")
    fam = it["gold"]["defect_codes"][0] if it["gold"]["verdict"] == "HALT_DEFECT" else it["gold"]["verdict"]
    expected = GATE.within_group_variance_by_family([{"family": fam, "rewards": [r["result"]["total"] for r in recs]}])
    assert m["within_group_variance_by_family"] == expected


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("test_baseline_runner: all checks passed")
