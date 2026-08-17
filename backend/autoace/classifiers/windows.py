"""Windowed classification then aggregate — short distress/noise bursts."""

from __future__ import annotations

import logging

import numpy as np

from autoace.classifiers.acoustic import distress_cues, predict_acoustic
from autoace.config import get_settings
from autoace.features.extract import AcousticFeatures, extract_features
from autoace.schema import EmotionalIntensity, EmotionalTone, Prediction

logger = logging.getLogger("autoace.classifiers.windows")

_TONE_RANK = {
    EmotionalTone.NEUTRAL: 0,
    EmotionalTone.SATISFIED: 1,
    EmotionalTone.FRUSTRATED: 2,
    EmotionalTone.UPSET: 3,
    EmotionalTone.DISTRESSED: 4,
}


def iter_windows(y: np.ndarray, sr: int, window_s: float, hop_s: float) -> list[tuple[float, np.ndarray]]:
    win = max(int(window_s * sr), 1)
    hop = max(int(hop_s * sr), 1)
    if len(y) <= win:
        logger.info("windows_single duration_s=%.3f", len(y) / float(sr))
        return [(0.0, y)]
    out: list[tuple[float, np.ndarray]] = []
    start = 0
    while start < len(y):
        chunk = y[start : start + win]
        if len(chunk) < int(1.0 * sr):
            logger.info("windows_skip_short start_s=%.2f samples=%s", start / float(sr), len(chunk))
            break
        if len(chunk) < win:
            # Do not zero-pad — padding looks like dropouts/noise and fake pauses.
            logger.info("windows_tail_no_pad start_s=%.2f samples=%s", start / float(sr), len(chunk))
        out.append((start / float(sr), np.asarray(chunk, dtype=np.float32)))
        start += hop
        if start >= len(y) - hop:
            break
    if not out:
        out = [(0.0, y)]
    logger.info("windows_built n=%s window_s=%.2f hop_s=%.2f", len(out), window_s, hop_s)
    return out


def aggregate_windows(
    y: np.ndarray,
    sr: int,
    whole_feats: AcousticFeatures,
    whole: Prediction,
) -> Prediction:
    settings = get_settings()
    windows = iter_windows(y, sr, settings.window_seconds, settings.window_hop_seconds)
    max_ser = max(1, int(settings.max_ser_windows))
    # Evenly sample windows for optional SER (cost cap).
    if len(windows) <= max_ser:
        ser_idx = set(range(len(windows)))
    else:
        picks = np.linspace(0, len(windows) - 1, max_ser)
        ser_idx = {int(round(p)) for p in picks}

    window_preds: list[Prediction] = []
    distressed_hits = 0
    noise_hits = 0
    noise_from_window = False
    noise_type = whole.background_noise_type
    noise_sev = whole.background_noise_severity.value
    overlap = whole.speaker_overlap_present
    # Long silence is a whole-call property — a single quiet 3s window must not flip it.
    silence = whole.long_silence_present

    for i, (start_s, chunk) in enumerate(windows):
        feats = extract_features(chunk, sr)
        pred = predict_acoustic(feats)
        if settings.enable_foundation_models and i in ser_idx:
            try:
                from autoace.classifiers.foundation import predict_foundation

                pred = predict_foundation(chunk, sr, feats)
                logger.info("window_foundation i=%s start_s=%.2f tone=%s", i, start_s, pred.emotional_tone.value)
            except Exception as exc:
                logger.warning("window_foundation_failed i=%s err=%s", i, exc)
        flags, n_cues, jitter = distress_cues(feats)
        logger.info(
            "window_pred i=%s start_s=%.2f tone=%s noise=%s cues=%s jitter=%.3f",
            i,
            start_s,
            pred.emotional_tone.value,
            pred.background_noise_present,
            n_cues,
            jitter,
        )
        if pred.emotional_tone == EmotionalTone.DISTRESSED and n_cues >= 2:
            distressed_hits += 1
        if pred.background_noise_present:
            noise_hits += 1
            noise_from_window = True
            noise_type = pred.background_noise_type or noise_type
            noise_sev = _worse_sev(noise_sev, pred.background_noise_severity.value)
        overlap = overlap or pred.speaker_overlap_present
        window_preds.append(pred)

    n_win = max(len(window_preds), 1)
    # Absolute count of 2 fires on almost every long call (~100 windows). Require a
    # meaningful share before overriding the whole-call tone to distressed.
    min_distress = max(3, int(np.ceil(0.18 * n_win)))
    distressed_hit = distressed_hits >= min_distress
    logger.info(
        "windows_distress_gate hits=%s min=%s n=%s hit=%s",
        distressed_hits,
        min_distress,
        n_win,
        distressed_hit,
    )
    tone = _aggregate_tone(whole, window_preds, distressed_hit)
    intensity = whole.emotional_intensity
    if tone == EmotionalTone.DISTRESSED:
        intensity = EmotionalIntensity.HIGH
    elif tone != EmotionalTone.NEUTRAL and _TONE_RANK[tone] > _TONE_RANK[whole.emotional_tone]:
        intensity = max(
            whole.emotional_intensity,
            EmotionalIntensity.MEDIUM,
            key=lambda x: {"low": 0, "medium": 1, "high": 2}[x.value],
        )

    # Noise presence/type follow the whole-file decision. Window slices often mis-label
    # mild floors (mechanical/office) and must not overwrite a stable whole-call type.
    noise_present = bool(whole.background_noise_present)
    if noise_present:
        noise_type = whole.background_noise_type or noise_type
        noise_sev = whole.background_noise_severity.value
    else:
        noise_type = ""
        noise_sev = "none"
    logger.info(
        "windows_noise_gate whole=%s hits=%s present=%s type=%r sev=%s",
        whole.background_noise_present,
        noise_hits,
        noise_present,
        noise_type,
        noise_sev,
    )
    out = Prediction(
        emotional_tone=tone,
        emotional_intensity=intensity,
        background_noise_present=noise_present,
        background_noise_type=noise_type if noise_present else "",
        background_noise_severity=noise_sev if noise_present else "none",
        audio_quality=whole.audio_quality,  # quality stays whole-file DSP
        speaker_overlap_present=bool(overlap),
        long_silence_present=bool(silence),
        confidence=float(np.clip(whole.confidence, 0.05, 0.99)),
    )
    logger.info(
        "windows_aggregate n=%s whole_tone=%s final_tone=%s distressed_hit=%s noise=%s quality=%s",
        len(window_preds),
        whole.emotional_tone.value,
        out.emotional_tone.value,
        distressed_hit,
        out.background_noise_present,
        out.audio_quality.value,
    )
    return out


def _aggregate_tone(
    whole: Prediction,
    window_preds: list[Prediction],
    distressed_hit: bool,
) -> EmotionalTone:
    if distressed_hit:
        logger.info("windows_tone_distressed_override")
        return EmotionalTone.DISTRESSED
    if not window_preds:
        return whole.emotional_tone
    # Majority vote; break ties toward whole-file (stable) then higher rank.
    counts: dict[EmotionalTone, int] = {}
    for p in window_preds:
        counts[p.emotional_tone] = counts.get(p.emotional_tone, 0) + 1
    # Tie-break toward the whole-file decision (more stable than a padded/edge window).
    best = max(
        counts.items(),
        key=lambda kv: (kv[1], int(kv[0] == whole.emotional_tone), -_TONE_RANK[kv[0]]),
    )
    logger.info("windows_tone_votes %s majority=%s whole=%s", {k.value: v for k, v in counts.items()}, best[0].value, whole.emotional_tone.value)
    max_win = max(window_preds, key=lambda p: _TONE_RANK[p.emotional_tone])
    if max_win.emotional_tone in (EmotionalTone.DISTRESSED, EmotionalTone.UPSET) and _TONE_RANK[max_win.emotional_tone] > _TONE_RANK[whole.emotional_tone]:
        logger.info("windows_tone_severity_bump to=%s", max_win.emotional_tone.value)
        return max_win.emotional_tone
    return best[0]


def _worse_sev(a: str, b: str) -> str:
    rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
    return max(a, b, key=lambda x: rank.get(x, 0))
