from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autoace.audio.preprocess import OGG_ALIASES, SUPPORTED_SUFFIXES, load_audio
from autoace.batch.manifest import validate_batch


def test_ogg_aliases_are_supported():
    assert ".ogg" in SUPPORTED_SUFFIXES
    assert ".oog" in SUPPORTED_SUFFIXES
    assert ".oga" in SUPPORTED_SUFFIXES
    assert OGG_ALIASES <= SUPPORTED_SUFFIXES


def test_load_oog_alias(tmp_path: Path):
    sr = 16000
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)
    y = (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    ogg_path = tmp_path / "clip.ogg"
    try:
        sf.write(str(ogg_path), y, sr, format="OGG")
    except Exception as exc:
        pytest.skip(f"ogg write unavailable: {exc}")
    oog_path = tmp_path / "clip.oog"
    oog_path.write_bytes(ogg_path.read_bytes())
    loaded, out_sr = load_audio(oog_path)
    assert out_sr == 16000
    assert loaded.size > 100
    assert float(np.max(np.abs(loaded))) > 0


def test_manifest_accepts_oog(tmp_path: Path):
    (tmp_path / "call_001.oog").write_bytes(b"OggS")
    (tmp_path / "labels.csv").write_text(
        'name,result_json\ncall_001.oog,\n',
        encoding="utf-8",
    )
    result = validate_batch(tmp_path)
    assert "call_001.oog" in result.valid_names
    assert result.ok
