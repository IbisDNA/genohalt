"""OpenAI-compatible client for local llama-server (Q8_0/Q6_K, --jinja, --reasoning-format deepseek)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

from .. import contracts as C
from .. import grader as G

DEFAULT_SERVER_URL = "http://127.0.0.1:8080"
PostJsonFn = Callable[[str, dict[str, Any], float], tuple[int, dict[str, Any]]]


@dataclass(frozen=True)
class LLMResponse:
    ok: bool
    verdict: str | None
    defect_codes: tuple[str, ...]
    reasoning: str
    raw_text: str
    parsed_payload: dict[str, Any] | None
    parse_error: str | None
    finish_reason: str | None
    usage: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_post_json(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": raw[:400]}
        return int(exc.code), body


def assemble_message_completion(msg: Mapping[str, Any]) -> tuple[str, str]:
    """Return (reasoning, stitched_completion) supporting both reasoning_content and reasoning fields."""
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    content = str(msg.get("content") or "")
    if reasoning and "<think>" not in content.lower():
        stitched = f"<think>{reasoning}</think>\n{content}"
    else:
        stitched = content
    return reasoning, stitched


def build_audit_messages(
    item: Mapping[str, Any],
    *,
    strict_prompt_compat: bool = True,
    clean_gates: Sequence[str] = (),
    anchor_info: Mapping[str, Any] | None = None,
    augmented_requery: bool = False,
    include_anchor_context: bool = True,
) -> list[dict[str, str]]:
    """Build chat messages matching GenoHalt's trained OUTPUT_CONTRACT_PROMPT format."""
    user_payload = json.dumps(
        C.serialize_prompt_item(item, redact_source=False, include_anchor_context=include_anchor_context),
        ensure_ascii=False,
        sort_keys=True,
    )
    addenda: list[str] = []
    if augmented_requery:
        gates_s = ", ".join(clean_gates) if clean_gates else "none"
        addenda.append(
            f"[Deterministic Pre-Check Verified Clean]: {gates_s}. "
            "Do NOT output a defect code for those verified-clean checks. "
            "Evaluate the claim directly against the evidence (SUPPORTS, REFUTES, or NOT_ENOUGH_INFO). "
            "Return HALT_DEFECT only if an unverified study-design issue is explicitly present in the text, "
            "and emit the exact JSON contract."
        )
    elif not strict_prompt_compat and anchor_info and anchor_info.get("anchored"):
        addenda.append(
            f"[Anchored Orientation]: {anchor_info.get('anchor_type')} "
            f"ref={anchor_info.get('forward_ref')} alt={anchor_info.get('forward_alt')}."
        )
    user_text = user_payload if not addenda else f"{user_payload}\n\n" + "\n".join(addenda)
    return [
        {"role": "system", "content": C.OUTPUT_CONTRACT_PROMPT},
        {"role": "user", "content": user_text},
    ]


class LlamaClient:
    """Minimal stateless OpenAI-compatible client for local llama-server."""

    def __init__(
        self,
        server_url: str = DEFAULT_SERVER_URL,
        *,
        model: str = "genohalt-v032-s75-q8_0",
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        max_tokens: int = 768,
        seed: int = 20270411,
        enable_thinking: bool = True,
        include_anchor_context: bool = True,
        timeout: float = 300.0,
        post_json: PostJsonFn | None = None,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.max_tokens = max_tokens
        self.seed = seed
        self.enable_thinking = enable_thinking
        self.include_anchor_context = include_anchor_context
        self.timeout = timeout
        self._post = post_json or _default_post_json

    def audit(
        self,
        item: Mapping[str, Any],
        *,
        strict_prompt_compat: bool = True,
        clean_gates: Sequence[str] = (),
        anchor_info: Mapping[str, Any] | None = None,
        augmented_requery: bool = False,
        include_anchor_context: bool | None = None,
    ) -> LLMResponse:
        inc_anc = self.include_anchor_context if include_anchor_context is None else include_anchor_context
        messages = build_audit_messages(
            item,
            strict_prompt_compat=strict_prompt_compat,
            clean_gates=clean_gates,
            anchor_info=anchor_info,
            augmented_requery=augmented_requery,
            include_anchor_context=inc_anc,
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        url = f"{self.server_url}/v1/chat/completions"
        try:
            code, data = self._post(url, payload, self.timeout)
        except Exception as exc:
            return LLMResponse(
                ok=False, verdict=None, defect_codes=(), reasoning="", raw_text="",
                parsed_payload=None, parse_error=None, finish_reason=None, usage={},
                error=f"{type(exc).__name__}: {exc}",
            )
        if not (200 <= code < 300):
            return LLMResponse(
                ok=False, verdict=None, defect_codes=(), reasoning="", raw_text="",
                parsed_payload=None, parse_error=None, finish_reason=None, usage={},
                error=f"HTTP {code}: {str(data)[:300]}",
            )
        choices = data.get("choices") or []
        if not choices:
            return LLMResponse(
                ok=False, verdict=None, defect_codes=(), reasoning="", raw_text="",
                parsed_payload=None, parse_error=None, finish_reason=None, usage=dict(data.get("usage") or {}),
                error="Empty choices array",
            )
        ch = choices[0]
        msg = ch.get("message") or {}
        reasoning, stitched = assemble_message_completion(msg)
        parsed = G.parse_completion(stitched, item["variant_passport"])
        verdict = str(parsed.payload["verdict"]) if parsed.valid and parsed.payload else None
        codes = tuple(parsed.payload["defect_codes"]) if parsed.valid and parsed.payload else ()
        return LLMResponse(
            ok=parsed.valid,
            verdict=verdict,
            defect_codes=codes,
            reasoning=reasoning,
            raw_text=stitched,
            parsed_payload=parsed.payload,
            parse_error=parsed.error,
            finish_reason=ch.get("finish_reason"),
            usage=dict(data.get("usage") or {}),
            error=None if parsed.valid else parsed.error,
        )
