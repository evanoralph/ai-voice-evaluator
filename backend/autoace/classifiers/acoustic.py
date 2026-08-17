"""Experiment A — acoustic DSP rules. Emotion is NOT derived from loudness alone."""

from __future__ import annotations

import logging

from autoace.config import get_settings
from autoace.features.extract import AcousticFeatures
from autoace.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    Prediction,
)
import numpy as np

logger = logging.getLogger("autoace.classifiers.acoustic")


def predict_acoustic(feats: AcousticFeatures) -> Prediction:
    settings = get_settings()
    tone, tone_conf = _emotion_tone(feats)
    intensity = _intensity(feats, tone)
    noise_present, noise_type, noise_sev, noise_conf = _noise(feats, settings.noise_snr_db)
    quality, quality_conf = _quality(feats, settings.clipping_ratio)
    overlap = _overlap(feats, settings.overlap_seconds)
    # Require a true dead-air stretch (configured seconds). Ordinary turn-taking gaps on
    # two-party recordings must not flip long_silence_present.
    silence = feats.longest_silence_s >= settings.silence_seconds
    conf = float(
        np_clip(
            0.35 * tone_conf + 0.25 * noise_conf + 0.25 * quality_conf + 0.15 * (1.0 - min(feats.dropout_ratio * 5, 0.5)),
            0.05,
            0.99,
        )
    )
    pred = Prediction(
        emotional_tone=tone,
        emotional_intensity=intensity,
        background_noise_present=noise_present,
        background_noise_type=noise_type,
        background_noise_severity=noise_sev,
        audio_quality=quality,
        speaker_overlap_present=overlap,
        long_silence_present=bool(silence),
        confidence=conf,
    )
    logger.info(
        "acoustic_prediction tone=%s intensity=%s noise=%s type=%r quality=%s overlap=%s silence=%s conf=%.3f",
        pred.emotional_tone.value,
        pred.emotional_intensity.value,
        pred.background_noise_present,
        pred.background_noise_type,
        pred.audio_quality.value,
        pred.speaker_overlap_present,
        pred.long_silence_present,
        pred.confidence,
    )
    return pred


def np_clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def distress_cues(feats: AcousticFeatures) -> tuple[dict[str, bool], int, float]:
    """
    Distressed is NOT loudness. Cues: pitch variance, irregular energy (not from
    long digital silence), gasping pauses with unstable pitch, speaking-rate bursts.
    """
    jitter = feats.pitch_std_hz / (feats.pitch_mean_hz + 1e-6)
    # Long mute stretches inflate energy_cv; do not treat that as distress.
    energy_irregular = feats.energy_cv > 0.65 and feats.pause_ratio < 0.45
    pitch_var = jitter > 0.22
    # Whole-clip pause_ratio/n_long_silences cannot tell "the other, unrecorded party is
    # talking" apart from genuine gasping — on real single-leg call audio they are dominated
    # by ordinary turn-taking and fire on nearly every call. short_pause_ratio isolates
    # hesitation-scale gaps within the recorded speaker's own turns instead.
    long_pauses = feats.short_pause_ratio > 0.12 and jitter > 0.12
    rate_burst = feats.voiced_ratio > 0.22 and feats.pause_ratio < 0.18 and jitter > 0.12
    flags = {
        "pitch_var": pitch_var,
        "energy_irregular": energy_irregular,
        "long_pauses": long_pauses,
        "rate_burst": rate_burst,
    }
    n = int(sum(flags.values()))
    logger.info(
        "distress_cues n=%s jitter=%.3f energy_cv=%.3f pause_ratio=%.3f short_pause_ratio=%.3f flags=%s",
        n,
        jitter,
        feats.energy_cv,
        feats.pause_ratio,
        feats.short_pause_ratio,
        flags,
    )
    return flags, n, jitter


def _emotion_tone(feats: AcousticFeatures) -> tuple[EmotionalTone, float]:
    """
    Multi-signal mapping. Peak RMS is intentionally unused as a direct 'upset' trigger.
    Uses pitch variability, pause structure, and spectral brightness instead.
    """
    jitter = feats.pitch_std_hz / (feats.pitch_mean_hz + 1e-6)
    pause = feats.pause_ratio
    voiced = feats.voiced_ratio
    energy_cv = feats.energy_cv
    centroid = feats.spectral_centroid_hz
    _flags, n_distress, _ = distress_cues(feats)

    distressed_score = 0.0
    # Any two distress cues (pitch variance almost always required via cue defs).
    if n_distress >= 2:
        distressed_score += 0.55
        logger.info("distress_score_two_cues n=%s score=%.2f", n_distress, distressed_score)
    if voiced > 0.15 and jitter > 0.35:
        distressed_score += 0.25

    upset_score = 0.0
    if energy_cv > 0.7 and jitter > 0.18 and pause < 0.35:
        upset_score += 0.5
    if centroid > 2200 and energy_cv > 0.55:
        upset_score += 0.2

    frustrated_score = 0.0
    # Hesitation-scale pauses (short_pause_ratio), not whole-clip pause_ratio, which on real
    # single-leg call audio is dominated by the other, unrecorded party's turns.
    if energy_cv > 0.45 and feats.short_pause_ratio > 0.12 and jitter > 0.08:
        frustrated_score += 0.45
    if feats.n_long_silences == 0 and feats.short_pause_ratio > 0.08 and energy_cv > 0.4:
        frustrated_score += 0.2

    satisfied_score = 0.0
    if jitter < 0.12 and 0.05 < pause < 0.28 and 0.3 < energy_cv < 0.55:
        satisfied_score += 0.4
    if 120 < feats.pitch_mean_hz < 280 and jitter < 0.15:
        satisfied_score += 0.2

    scores = {
        EmotionalTone.DISTRESSED: distressed_score,
        EmotionalTone.UPSET: upset_score,
        EmotionalTone.FRUSTRATED: frustrated_score,
        EmotionalTone.SATISFIED: satisfied_score,
        EmotionalTone.NEUTRAL: 0.35,
    }
    tone = max(scores, key=scores.get)
    top = scores[tone]
    conf = np_clip(0.45 + 0.4 * min(top, 1.0), 0.4, 0.85)
    logger.info(
        "emotion_scores %s chosen=%s jitter=%.3f energy_cv=%.3f pause_ratio=%.3f",
        {k.value: round(v, 3) for k, v in scores.items()},
        tone.value,
        jitter,
        energy_cv,
        pause,
    )
    return tone, conf


def _intensity(feats: AcousticFeatures, tone: EmotionalTone) -> EmotionalIntensity:
    if tone == EmotionalTone.NEUTRAL:
        return EmotionalIntensity.LOW
    jitter = feats.pitch_std_hz / (feats.pitch_mean_hz + 1e-6)
    strength = 0.5 * min(feats.energy_cv, 1.5) + 0.5 * min(jitter / 0.3, 1.5)
    if tone == EmotionalTone.DISTRESSED or strength > 1.1:
        return EmotionalIntensity.HIGH
    if strength > 0.55:
        return EmotionalIntensity.MEDIUM
    return EmotionalIntensity.LOW


def _noise(feats: AcousticFeatures, snr_threshold: float) -> tuple[bool, str, BackgroundNoiseSeverity, float]:
    # Meaningful noise only — pause-floor energy or low SNR. Independent of clipping/quality.
    snr = feats.snr_pause_db if feats.pause_has_noise else feats.snr_db
    zcr = feats.zcr_mean
    centroid = feats.spectral_centroid_hz

    if feats.pause_has_noise:
        # Audible pause-floor energy counts as noise even when relative SNR looks "ok"
        # (loud speech vs mild hum still leaves a human-audible background).
        if feats.snr_pause_db >= snr_threshold + 12:
            sev = BackgroundNoiseSeverity.LOW
        elif feats.snr_pause_db >= snr_threshold:
            sev = BackgroundNoiseSeverity.MEDIUM
        elif feats.snr_pause_db >= 6:
            sev = BackgroundNoiseSeverity.MEDIUM
        else:
            sev = BackgroundNoiseSeverity.HIGH
        # Mild floors on telephony often label as TV vs sharp static (thin high hiss).
        if feats.snr_pause_db >= snr_threshold:
            noise_type = "sharp static" if feats.high_freq_ratio < 0.10 else "TV"
        else:
            noise_type = _noise_type(zcr, centroid, feats.high_freq_ratio)
        logger.info(
            "noise_from_pause_floor snr_pause_db=%.2f snr_global_db=%.2f type=%s sev=%s",
            feats.snr_pause_db,
            feats.snr_global_db,
            noise_type,
            sev.value,
        )
        return True, noise_type, sev, 0.55 + min((40.0 - min(feats.snr_pause_db, 40.0)) / 40.0, 0.3)

    if feats.snr_pause_db >= snr_threshold:
        logger.info(
            "noise_absent_clean_gaps snr_pause_db=%.2f snr_global_db=%.2f threshold=%.2f",
            feats.snr_pause_db,
            feats.snr_global_db,
            snr_threshold,
        )
        return False, "", BackgroundNoiseSeverity.NONE, 0.7 + min(feats.snr_pause_db / 80.0, 0.2)
    if snr >= snr_threshold and feats.pause_ratio < 0.85:
        logger.info(
            "noise_absent snr_db=%.2f snr_global_db=%.2f snr_pause_db=%.2f threshold=%.2f",
            snr,
            feats.snr_global_db,
            feats.snr_pause_db,
            snr_threshold,
        )
        return False, "", BackgroundNoiseSeverity.NONE, 0.7 + min(snr / 80.0, 0.2)
    if snr >= snr_threshold:
        logger.info("noise_absent snr_db=%.2f threshold=%.2f", snr, snr_threshold)
        return False, "", BackgroundNoiseSeverity.NONE, 0.7 + min(snr / 80.0, 0.2)

    if snr >= 14:
        sev = BackgroundNoiseSeverity.LOW
    elif snr >= 6:
        sev = BackgroundNoiseSeverity.MEDIUM
    else:
        sev = BackgroundNoiseSeverity.HIGH

    noise_type = _noise_type(zcr, centroid, feats.high_freq_ratio)
    logger.info(
        "noise_present snr_db=%.2f pause_has_noise=%s type=%s sev=%s",
        snr,
        feats.pause_has_noise,
        noise_type,
        sev.value,
    )
    return True, noise_type, sev, 0.55 + min((snr_threshold - snr) / 40.0, 0.3)


def _noise_type(zcr: float, centroid: float, high_ratio: float) -> str:
    # Label vocabulary used by the trial set: TV / sharp static / office chatter / …
    if high_ratio > 0.28 and zcr > 0.16 and centroid > 2200:
        return "sharp static"
    if zcr > 0.25 and centroid > 3500:
        return "wind"
    if high_ratio > 0.35 and zcr > 0.18:
        return "keyboard typing"
    if centroid < 800 and zcr < 0.08:
        return "road noise"
    if 800 <= centroid < 1800 and zcr > 0.12:
        return "office chatter"
    if centroid > 2500 and zcr < 0.15:
        return "music"
    if centroid > 2000:
        return "TV"
    return "mechanical noise"


def _quality(feats: AcousticFeatures, clipping_ratio_th: float) -> tuple[AudioQuality, float]:
    """Independent of background-noise labels."""
    score = 0.0
    if feats.clipping_ratio > clipping_ratio_th:
        score += 2.0 if feats.clipping_ratio > 0.05 else 1.0
    if feats.bandwidth_hz < 800:
        score += 1.5
    if feats.peak < 0.05:
        score += 1.0
    if feats.dropout_ratio > 0.02:
        score += 1.5
    if feats.spectral_rolloff_hz < 1500 and feats.bandwidth_hz < 400 and feats.clipping_ratio < clipping_ratio_th:
        # Narrowband but undistorted (e.g. a clean tone) is not “impaired” by itself.
        pass
    elif feats.spectral_rolloff_hz < 1500:
        score += 1.0
    if score >= 3.0:
        q = AudioQuality.SEVERELY_IMPAIRED
    elif score >= 1.0:
        q = AudioQuality.SLIGHTLY_IMPAIRED
    else:
        q = AudioQuality.CLEAR
    conf = np_clip(0.6 + 0.1 * (3.0 - min(score, 3.0)), 0.5, 0.9)
    logger.info("quality_independent score=%.2f quality=%s clipping=%.4f dropouts=%.4f", score, q.value, feats.clipping_ratio, feats.dropout_ratio)
    return q, conf


def _overlap(feats: AcousticFeatures, overlap_seconds: float) -> bool:
    """Heuristic: high energy CV plus short competing bursts — not mere loudness."""
    rms = feats.frame_rms
    if rms.size < 8:
        return False
    hi = float(np.percentile(rms, 85))
    mid = float(np.percentile(rms, 50))
    if hi < 1e-4:
        return False
    competing = (rms > 0.6 * hi) & (np.abs(np.diff(np.pad(rms, (1, 0)))) > 0.25 * hi)
    frame_s = feats.hop / float(feats.sr)
    run = 0
    max_run = 0
    for flag in competing:
        if flag:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    # Dual-party call audio often has moderate energy CV; 0.65 was missing real overlaps.
    present = (max_run * frame_s) >= overlap_seconds and feats.energy_cv > 0.55 and mid > 0
    logger.info("overlap_heuristic present=%s max_run_s=%.3f energy_cv=%.3f", present, max_run * frame_s, feats.energy_cv)
    return bool(present)
