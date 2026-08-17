import numpy as np

from autoace.classifiers.acoustic import predict_acoustic
from autoace.classifiers.foundation import _try_load_ser, _try_yamnet, predict_foundation
from autoace.features.extract import extract_features


def test_confidence_not_corrupted_when_ser_unavailable():
    """
    When HuBERT isn't loaded (the default state without the optional torch/transformers
    extras installed), predict_foundation must not blend in `_ser_embedding`'s untrained
    fixed-seed random projection when computing confidence — it should match the acoustic
    confidence exactly, the same way tone/intensity already fall back.
    """
    assert _try_load_ser() is None, "test assumes torch/transformers are not installed"
    assert _try_yamnet() is None, "test assumes torchaudio is not installed"

    sr = 16000
    t = np.linspace(0, 2, sr * 2, endpoint=False)
    y = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    feats = extract_features(y, sr)

    acoustic_pred = predict_acoustic(feats)
    foundation_pred = predict_foundation(y, sr, feats)

    assert foundation_pred.confidence == acoustic_pred.confidence
    assert foundation_pred.emotional_tone == acoustic_pred.emotional_tone
    assert foundation_pred.emotional_intensity == acoustic_pred.emotional_intensity
