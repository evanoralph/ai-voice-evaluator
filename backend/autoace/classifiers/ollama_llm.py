"""Optional local Ollama LLM text(+context) signal. Opt-in; falls back when unavailable."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from autoace.classifiers.text import TextSignal
from autoace.features.extract import AcousticFeatures
from autoace.schema import EmotionalTone

logger = logging.getLogger("autoace.classifiers.ollama_llm")

_VALID_TONES = {t.value for t in EmotionalTone}

_SYSTEM_PROMPT = """You analyze dealership/call-center caller state. Reply with ONLY compact JSON:
{"understand":"short caller-focused summary","tone_hint":"neutral|satisfied|frustrated|upset|distressed|null","escalation_score":0.0,"satisfaction_score":0.0,"call_flow_score":0.0,"reason":"short"}
Checklist (in order):
1. Understand — one short sentence: what the CALLER wants or what happened (not the agent/IVR script). Put it in "understand".
2. Then score tone_hint using these trial definitions (caller only):
   - neutral: no clear positive or negative emotion
   - satisfied: pleased, relieved, appreciative, thankful, clearly positive; booking/issue clearly resolved
   - frustrated: annoyed, impatient, dissatisfied — without strong anger
   - upset: angry, agitated, strongly dissatisfied
   - distressed: panicked, overwhelmed, crying, highly escalated emergency/panic only
Rules:
- Judge the CALLER, not the agent/IVR script.
- call_flow_score high when stuck (repeated hello, are you there, bot loop).
- Polite agent phrases alone are NOT satisfied.
- Language preference only (e.g. "Spanish, please" / switching language) is NEUTRAL unless
  the caller also uses clear anger/complaint words.
- Prefer neutral over frustrated/upset/distressed when unsure.
- Use acoustic_summary when transcript is missing/weak. Scores 0..1. No markdown."""


def predict_ollama_text_signal(
    transcript: str | None,
    feats: AcousticFeatures | None = None,
    *,
    base_url: str | None = None,
    model: str | None = None,
    timeout_s: float | None = None,
) -> TextSignal | None:
    """
    Ask a local Ollama model for a TextSignal. Returns None on any failure so callers
    can fall back to the lexicon/VADER path without breaking the pipeline.
    """
    from autoace.config import get_settings

    settings = get_settings()
    if not settings.enable_ollama:
        logger.info("ollama_skipped enable_ollama=0")
        return None

    url = (base_url or settings.ollama_base_url).rstrip("/")
    model_name = model or settings.ollama_model
    timeout = float(timeout_s if timeout_s is not None else settings.ollama_timeout_s)
    text = (transcript or "").strip()
    context = _build_user_payload(text, feats)

    if not text and feats is None:
        logger.info("ollama_skipped no_transcript_no_feats")
        return None

    logger.info(
        "ollama_request model=%s url=%s transcript_chars=%s has_feats=%s timeout_s=%.1f",
        model_name,
        url,
        len(text),
        feats is not None,
        timeout,
    )
    try:
        raw = _chat(url, model_name, context, timeout)
    except Exception as exc:
        logger.warning("ollama_unavailable err=%s", exc)
        return None

    signal = _parse_response(raw, transcript=text)
    if signal is None:
        logger.warning("ollama_parse_failed raw_preview=%r", (raw or "")[:200])
        return None
    logger.info(
        "ollama_text_signal tone_hint=%s escalation=%.3f satisfaction=%.3f call_flow=%.3f "
        "understand=%r",
        signal.tone_hint.value if signal.tone_hint else None,
        signal.escalation_score,
        signal.satisfaction_score,
        signal.call_flow_score,
        (signal.understand or "")[:160],
    )
    return signal


def _build_user_payload(transcript: str, feats: AcousticFeatures | None) -> str:
    payload: dict[str, Any] = {
        "transcript": transcript[:4000] if transcript else "",
    }
    if feats is not None:
        payload["acoustic_summary"] = {
            "duration_s": round(feats.duration_s, 2),
            "snr_db": round(feats.snr_db, 2),
            "pause_ratio": round(feats.pause_ratio, 3),
            "short_pause_ratio": round(feats.short_pause_ratio, 3),
            "energy_cv": round(feats.energy_cv, 3),
            "longest_silence_s": round(feats.longest_silence_s, 2),
            "clipping_ratio": round(feats.clipping_ratio, 4),
            "dropout_ratio": round(feats.dropout_ratio, 4),
        }
    return json.dumps(payload, ensure_ascii=False)


def _chat(base_url: str, model: str, user_content: str, timeout_s: float) -> str:
    endpoint = f"{base_url}/api/chat"
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "num_predict": 220,
        },
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(endpoint, json=body)
        resp.raise_for_status()
        data = resp.json()
    content = (data.get("message") or {}).get("content") or data.get("response") or ""
    logger.info("ollama_response_chars=%s", len(content))
    return str(content)


def _parse_response(raw: str, *, transcript: str) -> TextSignal | None:
    data = _extract_json(raw)
    if not isinstance(data, dict):
        return None

    tone_raw = data.get("tone_hint")
    tone_hint: EmotionalTone | None = None
    if tone_raw is None or str(tone_raw).strip().lower() in {"", "null", "none"}:
        tone_hint = None
    else:
        key = str(tone_raw).strip().lower()
        if key not in _VALID_TONES:
            logger.warning("ollama_invalid_tone value=%r", tone_raw)
            return None
        tone_hint = EmotionalTone(key)

    escalation = _clamp01(data.get("escalation_score", 0.0))
    satisfaction = _clamp01(data.get("satisfaction_score", 0.0))
    call_flow = _clamp01(data.get("call_flow_score", 0.0))
    # Tiny models often return tone without filling scores — give hybrid a usable floor.
    if tone_hint == EmotionalTone.DISTRESSED:
        escalation = max(escalation, 0.7)
    elif tone_hint == EmotionalTone.UPSET:
        escalation = max(escalation, 0.65)
    elif tone_hint == EmotionalTone.FRUSTRATED:
        escalation = max(escalation, 0.4)
    elif tone_hint == EmotionalTone.SATISFIED:
        satisfaction = max(satisfaction, 0.4)

    reason = str(data.get("reason") or "")[:120]
    understand = str(data.get("understand") or "").strip()[:240]
    logger.info("ollama_reason=%r understand=%r", reason, understand)

    return TextSignal(
        transcript=transcript,
        sentiment_compound=None,  # LLM path — do not fabricate a VADER score
        escalation_score=escalation,
        satisfaction_score=satisfaction,
        tone_hint=tone_hint,
        call_flow_score=call_flow,
        understand=understand,
    )


def _extract_json(raw: str) -> Any:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def _clamp01(value: Any) -> float:
    try:
        return float(max(0.0, min(1.0, float(value))))
    except (TypeError, ValueError):
        return 0.0
