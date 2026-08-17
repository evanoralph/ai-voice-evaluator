import numpy as np

from autoace.audio.transcribe import transcribe
from autoace.classifiers.hybrid import predict_hybrid
from autoace.config import get_settings
from autoace.features.extract import extract_features


def test_transcribe_returns_none_when_disabled(monkeypatch):
    """
    When transcription is off, transcribe must return None — never an empty fabricated string.
    Forces the flag off so the assertion does not depend on .env (call-flow trials may set it on).
    """
    settings = get_settings()
    monkeypatch.setattr(settings, "enable_transcription", False)
    assert settings.enable_transcription is False
    sr = 16000
    y = (0.2 * np.sin(2 * np.pi * 180 * np.linspace(0, 1, sr))).astype(np.float32)
    assert transcribe(y, sr) is None


def test_hybrid_without_text_signal_is_unaffected():
    """text is purely additive: passing no signal must match the pre-existing behavior exactly."""
    sr = 16000
    t = np.linspace(0, 2, sr * 2, endpoint=False)
    y = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    feats = extract_features(y, sr)
    pred_default = predict_hybrid(y, sr, feats, use_windows=False)
    pred_explicit_none = predict_hybrid(y, sr, feats, use_windows=False, text=None)
    assert pred_default == pred_explicit_none
