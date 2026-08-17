from pathlib import Path

import numpy as np
import soundfile as sf

from autoace.pipeline import Approach, analyze_file
from autoace.schema import Prediction


def test_golden_path_synthetic(tmp_path: Path):
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    y = (0.2 * np.sin(2 * np.pi * 160 * t)).astype(np.float32)
    path = tmp_path / "clip.wav"
    sf.write(str(path), y, sr)
    pred, meta = analyze_file(path, approach=Approach.HYBRID)
    assert isinstance(pred, Prediction)
    assert pred.confidence >= 0.0 and pred.confidence <= 1.0
    assert meta["filename"] == "clip.wav"
    assert meta["duration_s"] > 0.5
    dumped = pred.model_dump()
    assert set(dumped.keys()) == {
        "emotional_tone",
        "emotional_intensity",
        "background_noise_present",
        "background_noise_type",
        "background_noise_severity",
        "audio_quality",
        "speaker_overlap_present",
        "long_silence_present",
        "confidence",
    }
    if not dumped["background_noise_present"]:
        assert dumped["background_noise_type"] == ""
