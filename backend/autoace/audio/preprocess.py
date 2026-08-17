"""FFmpeg / soundfile preprocessing to 16 kHz mono WAV."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger("autoace.audio.preprocess")

# .oog is a common misspelling of Ogg; .oga is the official Ogg-audio suffix.
OGG_ALIASES = {".ogg", ".oga", ".oog"}
SUPPORTED_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".webm"} | OGG_ALIASES
TARGET_SR = 16000


class PreprocessError(Exception):
    pass


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def load_audio(path: Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load audio as float32 mono at target_sr. Prefer FFmpeg, fall back to soundfile."""
    path = Path(path)
    logger.info("preprocess_start path=%s ffmpeg=%s", path.name, ffmpeg_available())
    if not path.exists():
        raise PreprocessError(f"file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        logger.warning("preprocess_unsupported suffix=%s path=%s", suffix, path.name)
        raise PreprocessError(f"unsupported format: {path.suffix}")
    if suffix in OGG_ALIASES:
        logger.info("preprocess_ogg_alias suffix=%s treating_as=ogg", suffix)

    if ffmpeg_available():
        try:
            y, sr = _load_via_ffmpeg(path, target_sr)
            logger.info("preprocess_ok method=ffmpeg samples=%s sr=%s suffix=%s", y.shape[0], sr, suffix)
            return y, sr
        except Exception as exc:
            logger.warning("ffmpeg_failed falling_back_soundfile err=%s", exc)

    try:
        y, sr = _soundfile_read(path)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != target_sr:
            y = _resample_linear(y, sr, target_sr)
            sr = target_sr
        peak = float(np.max(np.abs(y)) + 1e-9)
        if peak > 1.0:
            y = y / peak
        logger.info("preprocess_ok method=soundfile samples=%s sr=%s suffix=%s", y.shape[0], sr, suffix)
        return y.astype(np.float32), sr
    except Exception as exc:
        logger.exception("preprocess_failed path=%s", path)
        raise PreprocessError(str(exc)) from exc


def _soundfile_read(path: Path) -> tuple[np.ndarray, int]:
    suffix = path.suffix.lower()
    kwargs: dict = {"always_2d": False}
    if suffix in {".oog", ".oga"}:
        kwargs["format"] = "OGG"
        logger.info("soundfile_ogg_hint suffix=%s format=OGG", suffix)
    data, sr = sf.read(str(path), **kwargs)
    return data, int(sr)


def write_wav(path: Path, y: np.ndarray, sr: int = TARGET_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr)
    logger.debug("wrote_wav path=%s samples=%s", path, len(y))


def _load_via_ffmpeg(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise PreprocessError(f"ffmpeg exit {proc.returncode}: {err}")
    y = np.frombuffer(proc.stdout, dtype=np.float32)
    if y.size == 0:
        raise PreprocessError("ffmpeg produced empty audio")
    return y, target_sr


def _resample_linear(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return y
    duration = len(y) / float(orig_sr)
    n = int(round(duration * target_sr))
    if n <= 1:
        return y.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, num=len(y), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, y).astype(np.float32)
