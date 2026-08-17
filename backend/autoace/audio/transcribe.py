"""Local speech-to-text (faster-whisper, optional). Never uploads audio."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger("autoace.audio.transcribe")

_MODEL: Any = None
_MODEL_UNAVAILABLE = False


def transcribe(y: np.ndarray, sr: int) -> str | None:
    """
    Returns the transcript, or None if transcription is disabled or the model/weights aren't
    available — never a fabricated/placeholder string. Callers must treat None as "no signal",
    not as an empty-but-real transcript.
    """
    model = _try_load_model()
    if model is None:
        return None
    try:
        wav = y.astype(np.float32)
        if sr != 16000:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        segments, _info = model.transcribe(wav, language="en", vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        logger.info("transcribe_ok chars=%s", len(text))
        return text
    except Exception as exc:
        logger.warning("transcribe_failed err=%s", exc)
        return None


def _try_load_model() -> Any:
    global _MODEL, _MODEL_UNAVAILABLE
    from autoace.config import get_settings

    settings = get_settings()
    if not settings.enable_transcription:
        return None
    if _MODEL_UNAVAILABLE:
        return None
    if _MODEL is not None:
        return _MODEL
    try:
        from faster_whisper import WhisperModel

        name = settings.whisper_model
        logger.info("whisper_loading model=%s", name)
        model = WhisperModel(name, device="cpu", compute_type="int8")
        _MODEL = model
        logger.info("whisper_loaded ok")
        return _MODEL
    except Exception as exc:
        logger.warning("whisper_not_available falling_back_to_no_transcript err=%s", exc)
        _MODEL_UNAVAILABLE = True
        _MODEL = None
        return None
