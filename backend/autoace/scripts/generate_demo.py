"""Generate synthetic demo clips (not production audio) for local smoke tests."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from autoace.config import get_settings
from autoace.logging_setup import setup_logging
from autoace.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    Prediction,
)

logger = logging.getLogger("autoace.scripts.generate_demo")


def _tone(freq: float, dur: float, sr: int, amp: float = 0.2) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _modulate(y: np.ndarray, sr: int, rate: float) -> np.ndarray:
    t = np.arange(len(y)) / sr
    env = 0.6 + 0.4 * np.sin(2 * np.pi * rate * t)
    return (y * env).astype(np.float32)


def generate(out_dir: Path) -> None:
    setup_logging()
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 16000
    specs = [
        (
            "call_demo_neutral.wav",
            _tone(180, 4.0, sr, 0.15),
            Prediction(
                emotional_tone=EmotionalTone.NEUTRAL,
                emotional_intensity=EmotionalIntensity.LOW,
                background_noise_present=False,
                background_noise_type="",
                background_noise_severity=BackgroundNoiseSeverity.NONE,
                audio_quality=AudioQuality.CLEAR,
                speaker_overlap_present=False,
                long_silence_present=False,
                confidence=0.9,
            ),
        ),
        (
            "call_demo_frustrated.wav",
            _modulate(_tone(220, 5.0, sr, 0.25) + 0.05 * np.random.RandomState(0).randn(int(5 * sr)).astype(np.float32), sr, 6.0),
            Prediction(
                emotional_tone=EmotionalTone.FRUSTRATED,
                emotional_intensity=EmotionalIntensity.MEDIUM,
                background_noise_present=True,
                background_noise_type="office chatter",
                background_noise_severity=BackgroundNoiseSeverity.LOW,
                audio_quality=AudioQuality.CLEAR,
                speaker_overlap_present=False,
                long_silence_present=False,
                confidence=0.8,
            ),
        ),
        (
            "call_demo_silence.wav",
            np.concatenate([_tone(160, 1.0, sr, 0.12), np.zeros(int(3.5 * sr), dtype=np.float32), _tone(160, 1.0, sr, 0.12)]),
            Prediction(
                emotional_tone=EmotionalTone.NEUTRAL,
                emotional_intensity=EmotionalIntensity.LOW,
                background_noise_present=False,
                background_noise_type="",
                background_noise_severity=BackgroundNoiseSeverity.NONE,
                audio_quality=AudioQuality.CLEAR,
                speaker_overlap_present=False,
                long_silence_present=True,
                confidence=0.85,
            ),
        ),
    ]
    rows = []
    for name, audio, pred in specs:
        path = out_dir / name
        peak = np.max(np.abs(audio)) + 1e-9
        audio = np.clip(audio / peak * 0.8, -1, 1).astype(np.float32)
        sf.write(str(path), audio, sr)
        rows.append((name, pred.model_dump_json()))
        logger.info("demo_wrote %s samples=%s", name, len(audio))
    csv_path = out_dir / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "result_json"])
        writer.writerows(rows)
    logger.info("demo_manifest %s", csv_path)


def main() -> None:
    settings = get_settings()
    generate(settings.demo_dir)


if __name__ == "__main__":
    main()
