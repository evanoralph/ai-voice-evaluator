"""Window aggregation calibration — avoid long-call false distressed/silence."""

from autoace.classifiers.windows import _aggregate_tone
from autoace.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    Prediction,
)


def _pred(tone: EmotionalTone) -> Prediction:
    return Prediction(
        emotional_tone=tone,
        emotional_intensity=EmotionalIntensity.MEDIUM,
        background_noise_present=False,
        background_noise_type="",
        background_noise_severity=BackgroundNoiseSeverity.NONE,
        audio_quality=AudioQuality.CLEAR,
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.7,
    )


def test_aggregate_tone_distressed_override_when_gated():
    whole = _pred(EmotionalTone.FRUSTRATED)
    windows = [_pred(EmotionalTone.DISTRESSED)] * 5 + [_pred(EmotionalTone.FRUSTRATED)] * 5
    assert _aggregate_tone(whole, windows, distressed_hit=True) == EmotionalTone.DISTRESSED


def test_aggregate_tone_majority_without_distress_gate():
    whole = _pred(EmotionalTone.NEUTRAL)
    windows = [_pred(EmotionalTone.FRUSTRATED)] * 3 + [_pred(EmotionalTone.NEUTRAL)] * 7
    assert _aggregate_tone(whole, windows, distressed_hit=False) == EmotionalTone.NEUTRAL
