import json

from autoace.schema import AudioQuality, BackgroundNoiseSeverity, EmotionalIntensity, EmotionalTone, Prediction


def test_schema_enums_and_bounds():
    p = Prediction(
        emotional_tone="frustrated",
        emotional_intensity="medium",
        background_noise_present=True,
        background_noise_type="office chatter",
        background_noise_severity="low",
        audio_quality="clear",
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.82,
    )
    assert p.emotional_tone == EmotionalTone.FRUSTRATED
    assert p.emotional_intensity == EmotionalIntensity.MEDIUM
    assert p.background_noise_severity == BackgroundNoiseSeverity.LOW
    assert p.audio_quality == AudioQuality.CLEAR
    assert p.background_noise_present is True
    assert p.speaker_overlap_present is False
    assert 0 <= p.confidence <= 1
    dumped = json.loads(p.model_dump_json())
    assert dumped["emotional_tone"] == "frustrated"
    assert dumped["background_noise_present"] is True


def test_empty_noise_type_when_absent():
    p = Prediction(
        emotional_tone="neutral",
        emotional_intensity="low",
        background_noise_present=False,
        background_noise_type="should_clear",
        background_noise_severity="high",
        audio_quality="clear",
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.5,
    )
    assert p.background_noise_type == ""
    assert p.background_noise_severity == BackgroundNoiseSeverity.NONE
