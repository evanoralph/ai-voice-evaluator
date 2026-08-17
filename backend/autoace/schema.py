"""Required output schema for every processed audio clip."""

from __future__ import annotations

import json
import logging
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("autoace.schema")


class EmotionalTone(str, Enum):
    NEUTRAL = "neutral"
    SATISFIED = "satisfied"
    FRUSTRATED = "frustrated"
    UPSET = "upset"
    DISTRESSED = "distressed"


class EmotionalIntensity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class BackgroundNoiseSeverity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AudioQuality(str, Enum):
    CLEAR = "clear"
    SLIGHTLY_IMPAIRED = "slightly_impaired"
    SEVERELY_IMPAIRED = "severely_impaired"


class Prediction(BaseModel):
    emotional_tone: EmotionalTone
    emotional_intensity: EmotionalIntensity
    background_noise_present: bool
    background_noise_type: str
    background_noise_severity: BackgroundNoiseSeverity
    audio_quality: AudioQuality
    speaker_overlap_present: bool
    long_silence_present: bool
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("background_noise_type")
    @classmethod
    def empty_type_when_no_noise(cls, v: str, info: Any) -> str:
        present = info.data.get("background_noise_present")
        if present is False:
            if v not in ("", None):
                logger.info("schema_coerce empty_noise_type was=%r", v)
            return ""
        return (v or "").strip()

    @field_validator("background_noise_severity")
    @classmethod
    def none_severity_when_no_noise(cls, v: BackgroundNoiseSeverity, info: Any) -> BackgroundNoiseSeverity:
        present = info.data.get("background_noise_present")
        if present is False:
            if v != BackgroundNoiseSeverity.NONE:
                logger.info("schema_coerce severity_none was=%s", v)
            return BackgroundNoiseSeverity.NONE
        return v


def prediction_from_dict(raw: dict[str, Any]) -> Prediction:
    logger.debug("schema_parse keys=%s", list(raw.keys()))
    return Prediction.model_validate(raw)


def prediction_to_json_str(pred: Prediction) -> str:
    return pred.model_dump_json()


def parse_label_json(value: str | None) -> Prediction | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        return Prediction.model_validate(data)
    except Exception as exc:
        logger.warning("label_json_parse_failed err=%s", exc)
        return None
