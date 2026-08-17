"""Unit tests for optional Ollama text signal (mocked HTTP — no live daemon required)."""

from __future__ import annotations

import json

import pytest

from autoace.classifiers import ollama_llm
from autoace.classifiers.ollama_llm import predict_ollama_text_signal
from autoace.classifiers.text import TextSignal
from autoace.config import get_settings
from autoace.features.extract import AcousticFeatures
from autoace.schema import EmotionalTone
import numpy as np


def _clear_settings():
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _reset_settings(monkeypatch):
    monkeypatch.setenv("ENABLE_OLLAMA", "1")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:1b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    _clear_settings()
    yield
    _clear_settings()


def _feats() -> AcousticFeatures:
    return AcousticFeatures(
        duration_s=12.0,
        rms_mean=0.1,
        rms_std=0.05,
        peak=0.5,
        clipping_ratio=0.0,
        snr_db=25.0,
        zcr_mean=0.1,
        spectral_centroid_hz=1000.0,
        spectral_rolloff_hz=3000.0,
        bandwidth_hz=2000.0,
        pitch_mean_hz=150.0,
        pitch_std_hz=20.0,
        voiced_ratio=0.5,
        pause_ratio=0.2,
        longest_silence_s=1.0,
        n_long_silences=0,
        short_pause_ratio=0.1,
        energy_cv=0.4,
        high_freq_ratio=0.2,
        dropout_ratio=0.0,
        snr_global_db=25.0,
        snr_pause_db=30.0,
        pause_has_noise=False,
        frame_rms=np.zeros(4, dtype=np.float32),
        sr=16000,
        hop=512,
    )


def test_ollama_disabled_returns_none(monkeypatch):
    monkeypatch.setenv("ENABLE_OLLAMA", "0")
    _clear_settings()
    assert predict_ollama_text_signal("hello there caller", _feats()) is None


def test_ollama_parses_structured_json(monkeypatch):
    payload = {
        "understand": "Caller stuck repeating hello into an unresponsive system.",
        "tone_hint": "upset",
        "escalation_score": 0.8,
        "satisfaction_score": 0.0,
        "call_flow_score": 0.7,
        "reason": "repeated hello into unresponsive system",
    }

    def fake_chat(*_args, **_kwargs):
        return json.dumps(payload)

    monkeypatch.setattr(ollama_llm, "_chat", fake_chat)
    signal = predict_ollama_text_signal(
        "Hello? Hello? Are you there? Hello hello hello.",
        _feats(),
    )
    assert isinstance(signal, TextSignal)
    assert signal.tone_hint == EmotionalTone.UPSET
    assert signal.escalation_score >= 0.65
    assert signal.call_flow_score >= 0.7
    assert signal.sentiment_compound is None
    assert "stuck" in signal.understand.lower() or "hello" in signal.understand.lower()


def test_ollama_missing_understand_still_parses(monkeypatch):
    """Older/tiny models may omit understand — must not break scoring."""
    payload = {
        "tone_hint": "frustrated",
        "escalation_score": 0.5,
        "satisfaction_score": 0.0,
        "call_flow_score": 0.2,
        "reason": "impatient wait",
    }

    monkeypatch.setattr(ollama_llm, "_chat", lambda *_a, **_k: json.dumps(payload))
    signal = predict_ollama_text_signal("I have been waiting a long time.", _feats())
    assert signal is not None
    assert signal.tone_hint == EmotionalTone.FRUSTRATED
    assert signal.understand == ""


def test_ollama_invalid_tone_returns_none(monkeypatch):
    monkeypatch.setattr(
        ollama_llm,
        "_chat",
        lambda *_a, **_k: json.dumps({"tone_hint": "angry", "escalation_score": 1}),
    )
    assert predict_ollama_text_signal("some transcript text here", _feats()) is None


def test_ollama_http_failure_returns_none(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(ollama_llm, "_chat", boom)
    assert predict_ollama_text_signal("some transcript text here", _feats()) is None


def test_ollama_extracts_json_from_noisy_wrapper(monkeypatch):
    monkeypatch.setattr(
        ollama_llm,
        "_chat",
        lambda *_a, **_k: 'Sure. {"tone_hint":"neutral","escalation_score":0,"satisfaction_score":0,"call_flow_score":0,"reason":"calm"}',
    )
    signal = predict_ollama_text_signal("I would like an appointment please.", _feats())
    assert signal is not None
    assert signal.tone_hint == EmotionalTone.NEUTRAL
