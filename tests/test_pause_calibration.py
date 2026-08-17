import numpy as np

from autoace.classifiers.acoustic import _emotion_tone, distress_cues
from autoace.features.extract import extract_features
from autoace.schema import EmotionalTone


def test_single_leg_call_pauses_are_not_distress():
    """
    Real call recordings are often single-leg (one speaker captured, silence during the other,
    unrecorded party's turns) — verified directly against the trial's 3 labeled production
    calls: bit-identical stereo channels (no per-speaker split) and a single consistent pitch
    band throughout each file. Structural turn-taking silence (pause_ratio ~0.4, no long-pause
    or jitter extremes) must not by itself score as distress.
    """
    sr = 16000
    rng = np.random.RandomState(0)
    segs = []
    for _ in range(4):
        t = np.linspace(0, 4.0, int(sr * 4.0), endpoint=False)
        freq = 180 + 35 * np.sin(2 * np.pi * 0.5 * t)
        phase = np.cumsum(freq) / sr * 2 * np.pi
        env = 0.3 + 0.05 * np.sin(2 * np.pi * 2 * t)
        segs.append((env * np.sin(phase)).astype(np.float32))
        segs.append((1e-4 * rng.randn(int(sr * 3.0))).astype(np.float32))
    y = np.concatenate(segs).astype(np.float32)

    feats = extract_features(y, sr)
    assert feats.pause_ratio > 0.35, "test assumes substantial whole-clip silence"
    flags, n_distress, _ = distress_cues(feats)
    assert flags["long_pauses"] is False
    assert n_distress < 2

    tone, _ = _emotion_tone(feats)
    assert tone != EmotionalTone.DISTRESSED


def test_within_turn_stammering_is_still_distress_flagged():
    """
    Genuine hesitation — short rapid pauses inside a single continuous turn, with elevated
    pitch jitter — must still register via short_pause_ratio, so the pause-signal fix narrows
    what counts as distress rather than suppressing it outright.
    """
    sr = 16000
    rng = np.random.RandomState(1)
    segs = []
    for i in range(6):
        t = np.linspace(0, 1.4, int(sr * 1.4), endpoint=False)
        freq = 190 + 70 * np.sin(2 * np.pi * 3 * t + i)
        phase = np.cumsum(freq) / sr * 2 * np.pi
        env = 0.28 + 0.15 * np.abs(np.sin(2 * np.pi * 4 * t))
        segs.append((env * np.sin(phase)).astype(np.float32))
        segs.append((1e-4 * rng.randn(int(sr * 0.45))).astype(np.float32))
    y = np.concatenate(segs).astype(np.float32)

    feats = extract_features(y, sr)
    flags, n_distress, jitter = distress_cues(feats)
    assert flags["long_pauses"] is True
    assert n_distress >= 2

    tone, _ = _emotion_tone(feats)
    assert tone not in {EmotionalTone.NEUTRAL, EmotionalTone.SATISFIED}
