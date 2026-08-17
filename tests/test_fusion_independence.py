import numpy as np

from autoace.classifiers.acoustic import predict_acoustic
from autoace.features.extract import extract_features
from autoace.schema import AudioQuality, EmotionalTone


def test_loud_is_not_automatically_upset():
    sr = 16000
    t = np.linspace(0, 2, sr * 2, endpoint=False)
    # loud but stable pitch / low energy CV → should not force upset
    y = (0.95 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    feats = extract_features(y, sr)
    pred = predict_acoustic(feats)
    assert pred.emotional_tone != EmotionalTone.UPSET or pred.emotional_intensity.value != "high"
    assert feats.peak > 0.9


def test_poor_quality_is_not_background_noise():
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    y = (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    # heavy clipping / square-ish distortion without adding a noise floor
    y = np.clip(y * 8.0, -1.0, 1.0).astype(np.float32)
    feats = extract_features(y, sr)
    pred = predict_acoustic(feats)
    assert pred.audio_quality in {
        AudioQuality.SLIGHTLY_IMPAIRED,
        AudioQuality.SEVERELY_IMPAIRED,
    }
    assert pred.background_noise_present is False
    assert pred.background_noise_type == ""


def test_pause_floor_noise_is_detected():
    """Noise in gaps should count even when speech peaks look clean. Quality stays independent."""
    sr = 16000
    rng = np.random.RandomState(1)
    n = sr * 3
    y = (0.06 * rng.randn(n)).astype(np.float32)
    t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
    speech = (0.35 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    y[: len(speech)] += speech
    y[-len(speech) :] += speech
    feats = extract_features(y, sr)
    pred = predict_acoustic(feats)
    assert feats.pause_has_noise is True
    assert pred.background_noise_present is True
    assert pred.audio_quality == AudioQuality.CLEAR


def test_high_pause_snr_still_counts_mild_pause_floor():
    """Audible pause-floor energy with high relative SNR still counts as mild noise."""
    from autoace.classifiers.acoustic import _noise
    from autoace.schema import BackgroundNoiseSeverity
    from dataclasses import replace

    sr = 16000
    rng = np.random.RandomState(1)
    n = sr * 3
    y = (0.06 * rng.randn(n)).astype(np.float32)
    t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
    speech = (0.35 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    y[: len(speech)] += speech
    y[-len(speech) :] += speech
    feats = extract_features(y, sr)
    assert feats.pause_has_noise is True
    # Force a high pause SNR while keeping the pause_has_noise flag.
    feats = replace(feats, snr_pause_db=28.0)
    present, ntype, sev, _ = _noise(feats, snr_threshold=20.0)
    assert present is True
    assert ntype != ""
    assert sev in {BackgroundNoiseSeverity.LOW, BackgroundNoiseSeverity.MEDIUM}


def test_distress_needs_pitch_cues_not_loudness():
    sr = 16000
    t = np.linspace(0, 3, sr * 3, endpoint=False)
    # Unstable pitch (FM) + irregular energy — not peak RMS as the trigger.
    freq = 160 + 70 * np.sin(2 * np.pi * 5 * t)
    phase = np.cumsum(freq) / sr * 2 * np.pi
    env = 0.25 + 0.2 * (np.sin(2 * np.pi * 3 * t) > 0).astype(np.float32)
    y = (env * np.sin(phase)).astype(np.float32)
    feats = extract_features(y, sr)
    pred = predict_acoustic(feats)
    jitter = feats.pitch_std_hz / (feats.pitch_mean_hz + 1e-6)
    assert jitter > 0.12
    assert pred.emotional_tone in {
        EmotionalTone.DISTRESSED,
        EmotionalTone.UPSET,
        EmotionalTone.FRUSTRATED,
    }
