"""End-to-end analysis for a single audio file."""

from __future__ import annotations

import logging
import time
from enum import Enum
from pathlib import Path

from autoace.audio.preprocess import load_audio
from autoace.audio.transcribe import transcribe
from autoace.classifiers import foundation as foundation_module
from autoace.classifiers.acoustic import predict_acoustic
from autoace.classifiers.foundation import predict_foundation
from autoace.classifiers.hybrid import predict_hybrid
from autoace.classifiers.text import merge_text_signals, predict_text_signal
from autoace.features.extract import extract_features
from autoace.schema import Prediction

logger = logging.getLogger("autoace.pipeline")


class Approach(str, Enum):
    ACOUSTIC = "acoustic"
    FOUNDATION = "foundation"
    HYBRID = "hybrid"


def analyze_file(path: Path, approach: Approach = Approach.HYBRID) -> tuple[Prediction, dict]:
    t0 = time.perf_counter()
    logger.info("analyze_start file=%s approach=%s", path.name, approach.value)
    y, sr = load_audio(path)
    feats = extract_features(y, sr)
    text_signal = None
    text_source = None
    if approach == Approach.ACOUSTIC:
        pred = predict_acoustic(feats)
    elif approach == Approach.FOUNDATION:
        pred = predict_foundation(y, sr, feats)
    else:
        from autoace.config import get_settings
        from autoace.classifiers.ollama_llm import predict_ollama_text_signal

        settings = get_settings()
        transcript = None
        if settings.enable_transcription:
            transcript = transcribe(y, sr)
            logger.info(
                "pipeline_transcription chars=%s",
                len(transcript) if transcript else 0,
            )

        lexicon = predict_text_signal(transcript) if transcript else None
        llm = None
        if settings.enable_ollama:
            llm = predict_ollama_text_signal(transcript, feats)
            if llm is None:
                logger.info("pipeline_ollama_unavailable_using_lexicon")

        text_signal = merge_text_signals(lexicon, llm)
        if text_signal is not None:
            if lexicon is not None and llm is not None:
                text_source = "lexicon+ollama"
            elif llm is not None:
                text_source = "ollama"
            else:
                text_source = "lexicon"
            logger.info("pipeline_text_source=%s", text_source)

        pred = predict_hybrid(y, sr, feats, text=text_signal)
    elapsed = time.perf_counter() - t0
    meta = {
        "filename": path.name,
        "duration_s": feats.duration_s,
        "elapsed_s": elapsed,
        "rtf": elapsed / max(feats.duration_s, 1e-6),
        "approach": approach.value,
        "snr_db": feats.snr_db,
        "audio_quality_signals": {
            "clipping_ratio": feats.clipping_ratio,
            "dropout_ratio": feats.dropout_ratio,
            "bandwidth_hz": feats.bandwidth_hz,
        },
    }
    if approach in (Approach.FOUNDATION, Approach.HYBRID):
        # Surface whether real HuBERT/YAMNet were used, or the run silently
        # fell back to acoustic-only signal — do not let this go unstated.
        meta["ser_active"] = foundation_module._try_load_ser() is not None
        meta["yamnet_active"] = foundation_module._try_yamnet() is not None
    if approach == Approach.HYBRID:
        from autoace.config import get_settings as _gs

        _s = _gs()
        meta["transcription_active"] = bool(text_signal and text_signal.transcript)
        meta["ollama_active"] = text_source in ("ollama", "lexicon+ollama")
        meta["text_source"] = text_source
        if _s.enable_ollama:
            meta["ollama_model"] = _s.ollama_model
        if text_signal is not None:
            meta["transcript"] = text_signal.transcript
            meta["text_tone_hint"] = text_signal.tone_hint.value if text_signal.tone_hint else None
            meta["text_call_flow_score"] = text_signal.call_flow_score
            meta["text_escalation_score"] = text_signal.escalation_score
            meta["understand"] = text_signal.understand or ""
            logger.info(
                "pipeline_text_meta source=%s tone_hint=%s call_flow=%.3f escalation=%.3f",
                text_source,
                meta["text_tone_hint"],
                text_signal.call_flow_score,
                text_signal.escalation_score,
            )
            if meta["understand"]:
                logger.info("pipeline_understand=%r", meta["understand"][:200])
    logger.info(
        "analyze_done file=%s elapsed_s=%.3f duration_s=%.3f rtf=%.3f tone=%s noise=%s conf=%.3f",
        path.name,
        elapsed,
        feats.duration_s,
        meta["rtf"],
        pred.emotional_tone.value,
        pred.background_noise_present,
        pred.confidence,
    )
    return pred, meta
