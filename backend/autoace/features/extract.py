"""Acoustic feature extraction independent of emotion labels."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger("autoace.features")


@dataclass
class AcousticFeatures:
    duration_s: float
    rms_mean: float
    rms_std: float
    peak: float
    clipping_ratio: float
    snr_db: float
    zcr_mean: float
    spectral_centroid_hz: float
    spectral_rolloff_hz: float
    bandwidth_hz: float
    pitch_mean_hz: float
    pitch_std_hz: float
    voiced_ratio: float
    pause_ratio: float
    longest_silence_s: float
    n_long_silences: int
    short_pause_ratio: float
    energy_cv: float
    high_freq_ratio: float
    dropout_ratio: float
    snr_global_db: float
    snr_pause_db: float
    pause_has_noise: bool
    frame_rms: np.ndarray
    sr: int
    hop: int

    def as_log_dict(self) -> dict:
        d = asdict(self)
        d.pop("frame_rms", None)
        return d


def extract_features(
    y: np.ndarray,
    sr: int,
    silence_seconds: float = 3.0,
) -> AcousticFeatures:
    y = np.asarray(y, dtype=np.float32).flatten()
    if y.size == 0:
        raise ValueError("empty audio")
    hop = 512
    win = 1024
    duration_s = float(len(y) / sr)
    frames = _frame_signal(y, win, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    peak = float(np.max(np.abs(y)))
    clipping_ratio = float(np.mean(np.abs(y) > 0.98))
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    centroid, rolloff, bandwidth, high_ratio = _spectral_stats(frames, sr)
    snr_global_db = _estimate_snr_db(rms)
    snr_pause_db, pause_has_noise = _estimate_pause_snr_db(rms)
    # Clean gaps beat a low global SNR (padding/dropouts ≠ background noise).
    if pause_has_noise:
        snr_db = snr_pause_db
    elif snr_pause_db >= 20.0:
        snr_db = snr_pause_db
    else:
        snr_db = snr_global_db
    pitch_mean, pitch_std, voiced_ratio = _pitch_stats(y, sr)
    pause_ratio, longest_silence_s, n_long, short_pause_ratio = _silence_stats(rms, sr, hop, silence_seconds)
    energy_cv = float(np.std(rms) / (np.mean(rms) + 1e-9))
    dropout_ratio = _dropout_ratio(rms)

    feats = AcousticFeatures(
        duration_s=duration_s,
        rms_mean=float(np.mean(rms)),
        rms_std=float(np.std(rms)),
        peak=peak,
        clipping_ratio=clipping_ratio,
        snr_db=snr_db,
        zcr_mean=float(np.mean(zcr)),
        spectral_centroid_hz=centroid,
        spectral_rolloff_hz=rolloff,
        bandwidth_hz=bandwidth,
        pitch_mean_hz=pitch_mean,
        pitch_std_hz=pitch_std,
        voiced_ratio=voiced_ratio,
        pause_ratio=pause_ratio,
        longest_silence_s=longest_silence_s,
        n_long_silences=n_long,
        short_pause_ratio=short_pause_ratio,
        energy_cv=energy_cv,
        high_freq_ratio=high_ratio,
        dropout_ratio=dropout_ratio,
        snr_global_db=snr_global_db,
        snr_pause_db=snr_pause_db,
        pause_has_noise=pause_has_noise,
        frame_rms=rms.astype(np.float32),
        sr=sr,
        hop=hop,
    )
    logger.info(
        "features_extracted snr_db=%.2f snr_global_db=%.2f snr_pause_db=%.2f pause_has_noise=%s jitter_den=%.2f energy_cv=%.3f pause_ratio=%.3f %s",
        feats.snr_db,
        feats.snr_global_db,
        feats.snr_pause_db,
        feats.pause_has_noise,
        feats.pitch_mean_hz,
        feats.energy_cv,
        feats.pause_ratio,
        feats.as_log_dict(),
    )
    return feats


def _frame_signal(y: np.ndarray, win: int, hop: int) -> np.ndarray:
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    n_frames = 1 + (len(y) - win) // hop
    if n_frames <= 0:
        return y[:win][None, :]
    view = sliding_window_view(y, win)[::hop]
    return np.asarray(view, dtype=np.float32)


def _spectral_stats(frames: np.ndarray, sr: int) -> tuple[float, float, float, float]:
    window = np.hanning(frames.shape[1]).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) + 1e-12
    freqs = np.fft.rfftfreq(frames.shape[1], d=1.0 / sr)
    mag_sum = spec.sum(axis=1, keepdims=True)
    centroid = np.sum(spec * freqs[None, :], axis=1) / mag_sum[:, 0]
    cum = np.cumsum(spec, axis=1)
    thresh = 0.85 * cum[:, -1][:, None]
    rolloff_idx = np.argmax(cum >= thresh, axis=1)
    rolloff = freqs[np.clip(rolloff_idx, 0, len(freqs) - 1)]
    spread = np.sqrt(np.sum(spec * (freqs[None, :] - centroid[:, None]) ** 2, axis=1) / mag_sum[:, 0])
    nyquist = sr / 2.0
    high_mask = freqs > 0.45 * nyquist
    high_ratio = np.mean(spec[:, high_mask].sum(axis=1) / mag_sum[:, 0])
    return (
        float(np.mean(centroid)),
        float(np.mean(rolloff)),
        float(np.mean(spread)),
        float(high_ratio),
    )


def _estimate_snr_db(rms: np.ndarray) -> float:
    """Speech vs noise floor from RMS percentiles — independent of quality clipping."""
    noise = float(np.percentile(rms, 15))
    speech = float(np.percentile(rms, 85))
    cv = float(np.std(rms) / (np.mean(rms) + 1e-9))
    ratio = (speech + 1e-9) / (noise + 1e-9)
    if cv < 0.12 and ratio < 1.4:
        # Stationary signal: not a meaningful noise floor (clean tone or constant hum).
        snr = 28.0 if float(np.mean(rms)) > 1e-3 else 8.0
        logger.info("snr_stationary cv=%.3f assigned_snr_db=%.1f", cv, snr)
        return snr
    snr = 20.0 * np.log10(ratio)
    logger.info("snr_global cv=%.3f snr_db=%.2f", cv, snr)
    return float(np.clip(snr, -10.0, 60.0))


def _estimate_pause_snr_db(rms: np.ndarray) -> tuple[float, bool]:
    """SNR from pause/gap frames vs speech frames. Catches noise that sits under talk."""
    if rms.size < 8:
        logger.info("snr_pause_skip frames=%s", rms.size)
        return 28.0, False
    speech_level = float(np.percentile(rms, 80))
    pause_thresh = max(speech_level * 0.25, 1e-4)
    speech_thresh = max(speech_level * 0.5, pause_thresh)
    pause_mask = rms < pause_thresh
    speech_mask = rms >= speech_thresh
    if int(pause_mask.sum()) < 3 or int(speech_mask.sum()) < 3:
        cv = float(np.std(rms) / (np.mean(rms) + 1e-9))
        if cv < 0.12:
            logger.info("snr_pause_stationary_no_gaps cv=%.3f assigned_snr_db=28.0", cv)
            return 28.0, False
        # No clear gaps — overlapping noise; use low vs high percentiles.
        noise = float(np.percentile(rms, 20))
        speech = float(np.percentile(rms, 85))
        snr = float(np.clip(20.0 * np.log10((speech + 1e-9) / (noise + 1e-9)), -10.0, 60.0))
        ratio = (speech + 1e-9) / (noise + 1e-9)
        pause_has_noise = ratio < 6.0 and float(np.mean(rms)) > 1e-3
        logger.info(
            "snr_pause_few_gaps pause_n=%s speech_n=%s fallback_snr_db=%.2f pause_has_noise=%s cv=%.3f",
            int(pause_mask.sum()),
            int(speech_mask.sum()),
            snr,
            pause_has_noise,
            cv,
        )
        return snr, pause_has_noise
    pause_rms = float(np.mean(rms[pause_mask]))
    speech_rms = float(np.mean(rms[speech_mask]))
    snr = float(np.clip(20.0 * np.log10((speech_rms + 1e-9) / (pause_rms + 1e-9)), -10.0, 60.0))
    # Digital silence / dropouts are near-zero; background noise has energy in gaps.
    # Slightly sensitive so mild TV/ambient floors on real calls still register.
    pause_has_noise = pause_rms > max(1.0e-3, 0.028 * speech_rms)
    logger.info(
        "snr_pause_db=%.2f pause_rms=%.5f speech_rms=%.5f pause_has_noise=%s",
        snr,
        pause_rms,
        speech_rms,
        pause_has_noise,
    )
    return snr, pause_has_noise


def _pitch_stats(y: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Autocorrelation pitch on short frames. Used for variance, not loudness→emotion."""
    hop = 256
    win = 1024
    frames = _frame_signal(y, win, hop)
    fmin, fmax = 60.0, 400.0
    min_lag, max_lag = int(sr / fmax), int(sr / fmin)
    pitches = []
    voiced = 0
    for frame in frames:
        frame = frame - np.mean(frame)
        if np.max(np.abs(frame)) < 1e-4:
            continue
        corr = np.correlate(frame, frame, mode="full")[win - 1 :]
        if max_lag >= len(corr):
            continue
        seg = corr[min_lag:max_lag]
        if seg.size == 0:
            continue
        lag = int(np.argmax(seg)) + min_lag
        if corr[0] <= 0:
            continue
        if corr[lag] / (corr[0] + 1e-9) > 0.35:
            pitches.append(sr / lag)
            voiced += 1
    if not pitches:
        return 0.0, 0.0, 0.0
    arr = np.array(pitches)
    return float(np.mean(arr)), float(np.std(arr)), float(voiced / max(len(frames), 1))


def _silence_stats(
    rms: np.ndarray,
    sr: int,
    hop: int,
    silence_seconds: float,
    short_pause_range_s: tuple[float, float] = (0.25, 1.2),
) -> tuple[float, float, int, float]:
    """
    Whole-clip pause_ratio/n_long_silences are for dead-air detection (long_silence_present) —
    they cannot distinguish "the other, unrecorded party is talking" from genuine distress or
    call-flow problems on single-leg call audio. short_pause_ratio isolates hesitation-scale
    gaps (within-turn gasps/stammers) and is normalized by the speaker's own active+pause time,
    excluding long gaps entirely so it isn't diluted by however much of the clip is the other
    party's turn.
    """
    speech_level = float(np.percentile(rms, 80))
    thresh = max(speech_level * 0.12, 1e-4)
    silent = rms < thresh
    frame_s = hop / float(sr)
    longest = 0.0
    n_long = 0
    run = 0
    runs = []
    for flag in silent:
        if flag:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    if run:
        runs.append(run)
    short_lo, short_hi = short_pause_range_s
    short_pause_s = 0.0
    for r in runs:
        dur = r * frame_s
        longest = max(longest, dur)
        if dur >= silence_seconds:
            n_long += 1
        if short_lo <= dur < short_hi:
            short_pause_s += dur
    pause_ratio = float(np.mean(silent)) if silent.size else 0.0
    active_s = float(np.sum(~silent)) * frame_s
    short_pause_ratio = short_pause_s / max(active_s + short_pause_s, 1e-6)
    return pause_ratio, float(longest), int(n_long), float(short_pause_ratio)


def _dropout_ratio(rms: np.ndarray) -> float:
    """Abrupt near-zero frames between speech — packet-loss-like, not background noise."""
    if rms.size < 5:
        return 0.0
    med = float(np.median(rms))
    drops = (rms < 0.05 * med) & (np.roll(rms, 1) > 0.3 * med) & (np.roll(rms, -1) > 0.3 * med)
    return float(np.mean(drops))
