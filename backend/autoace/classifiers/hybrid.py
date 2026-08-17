"""Experiment C — hybrid fusion. Emotion, noise, and quality stay independent."""

from __future__ import annotations

import logging

from autoace.classifiers.acoustic import distress_cues, predict_acoustic
from autoace.classifiers.foundation import predict_foundation
from autoace.classifiers.text import TextSignal
from autoace.features.extract import AcousticFeatures
from autoace.schema import AudioQuality, EmotionalIntensity, EmotionalTone, Prediction
import numpy as np

logger = logging.getLogger("autoace.classifiers.hybrid")


def predict_hybrid(
    y: np.ndarray,
    sr: int,
    feats: AcousticFeatures,
    *,
    use_windows: bool = True,
    text: TextSignal | None = None,
) -> Prediction:
    acoustic = predict_acoustic(feats)
    foundation = predict_foundation(y, sr, feats)

    tone = _fuse_acoustic_foundation_tone(acoustic, foundation, feats)
    intensity = _fuse_intensity(acoustic, foundation, tone)
    # Noise: prefer foundation events when they fire; else DSP SNR (independent of quality)
    if foundation.background_noise_present and acoustic.background_noise_present:
        noise_present = True
        noise_type = foundation.background_noise_type or acoustic.background_noise_type
        noise_sev = _worse_sev(acoustic.background_noise_severity.value, foundation.background_noise_severity.value)
    elif acoustic.background_noise_present and not foundation.background_noise_present:
        # DSP said meaningful noise; keep it (do not drop because of model miss)
        noise_present = True
        noise_type = acoustic.background_noise_type
        noise_sev = acoustic.background_noise_severity.value
    elif foundation.background_noise_present:
        from autoace.config import get_settings

        if get_settings().enable_foundation_models:
            noise_present = True
            noise_type = foundation.background_noise_type
            noise_sev = foundation.background_noise_severity.value
            logger.info("hybrid_noise_from_foundation type=%s", noise_type)
        else:
            noise_present = False
            noise_type = ""
            noise_sev = "none"
            logger.info("hybrid_noise_ignored_embedding_false_positive")
    else:
        noise_present = False
        noise_type = ""
        noise_sev = "none"

    # Quality stays from DSP only — never copied from noise
    quality = acoustic.audio_quality
    overlap = acoustic.speaker_overlap_present or foundation.speaker_overlap_present
    silence = acoustic.long_silence_present or foundation.long_silence_present

    agree = int(acoustic.emotional_tone == foundation.emotional_tone)
    conf = float(
        np.clip(
            0.4 * acoustic.confidence
            + 0.4 * foundation.confidence
            + 0.15 * agree
            + (0.05 if quality == AudioQuality.CLEAR else 0.0),
            0.05,
            0.99,
        )
    )
    pred = Prediction(
        emotional_tone=tone,
        emotional_intensity=intensity,
        background_noise_present=noise_present,
        background_noise_type=noise_type if noise_present else "",
        background_noise_severity=noise_sev if noise_present else "none",
        audio_quality=quality,
        speaker_overlap_present=bool(overlap),
        long_silence_present=bool(silence),
        confidence=conf,
    )
    logger.info(
        "hybrid_fusion acoustic_tone=%s foundation_tone=%s final_tone=%s agree=%s noise=%s quality=%s conf=%.3f",
        acoustic.emotional_tone.value,
        foundation.emotional_tone.value,
        pred.emotional_tone.value,
        agree,
        pred.background_noise_present,
        pred.audio_quality.value,
        pred.confidence,
    )
    if use_windows and feats.duration_s >= 4.0:
        from autoace.classifiers.windows import aggregate_windows

        pred = aggregate_windows(y, sr, feats, pred)
        logger.info(
            "hybrid_after_windows tone=%s noise=%s quality=%s",
            pred.emotional_tone.value,
            pred.background_noise_present,
            pred.audio_quality.value,
        )
    # Text is applied last, on the fully-resolved (post-window) prediction — transcription is a
    # whole-clip signal with no per-window equivalent, and applying it before windowing let the
    # window-level, acoustic-only distressed_hit override silently discard it entirely.
    if text is not None and text.tone_hint is not None:
        pred = _apply_text_signal(pred, text)
    return pred


_TONE_ORDER = [
    EmotionalTone.NEUTRAL,
    EmotionalTone.SATISFIED,
    EmotionalTone.FRUSTRATED,
    EmotionalTone.UPSET,
    EmotionalTone.DISTRESSED,
]


def _apply_text_signal(pred: Prediction, text: TextSignal) -> Prediction:
    """Final adjustment on the fully-resolved (acoustic + foundation + windows) prediction."""
    if text.tone_hint == pred.emotional_tone:
        logger.info("hybrid_text_agrees tone=%s", pred.emotional_tone.value)
        conf = float(np.clip(pred.confidence + 0.04, 0.05, 0.99))
        return pred.model_copy(update={"confidence": conf})
    it = _TONE_ORDER.index(pred.emotional_tone)
    itext = _TONE_ORDER.index(text.tone_hint)

    # Known failure mode: acoustic rules over-fire DISTRESSED on ordinary call audio. When text
    # shows call-flow breakdown, trust the escalation; when text is calm (no escalation), let
    # calm content pull harder than a 1-step nudge so we don't land every call on "upset".
    if text.call_flow_score >= 0.55 or text.escalation_score >= 0.65:
        chosen = text.tone_hint if abs(it - itext) <= 2 else _TONE_ORDER[(it + itext + 1) // 2]
        logger.info(
            "hybrid_text_call_flow_nudge pre_text=%s text=%s call_flow=%.3f escalation=%.3f chosen=%s",
            pred.emotional_tone.value,
            text.tone_hint.value,
            text.call_flow_score,
            text.escalation_score,
            chosen.value,
        )
    elif (
        text.tone_hint == EmotionalTone.SATISFIED
        and text.satisfaction_score >= 0.4
        and text.escalation_score < 0.35
        and text.call_flow_score < 0.35
    ):
        chosen = EmotionalTone.SATISFIED
        logger.info(
            "hybrid_text_satisfied_override pre_text=%s satisfaction=%.3f chosen=%s",
            pred.emotional_tone.value,
            text.satisfaction_score,
            chosen.value,
        )
    elif (
        pred.emotional_tone in (EmotionalTone.DISTRESSED, EmotionalTone.UPSET)
        and text.escalation_score < 0.55
        and text.call_flow_score < 0.35
        and itext < it
    ):
        # Acoustic over-fires distressed; calm/mild text must not midpoint to "upset"
        # (e.g. distressed + frustrated → upset). Trust the calmer text hint.
        chosen = text.tone_hint
        logger.info(
            "hybrid_text_calm_override pre_text=%s text=%s esc=%.3f call_flow=%.3f chosen=%s",
            pred.emotional_tone.value,
            text.tone_hint.value,
            text.escalation_score,
            text.call_flow_score,
            chosen.value,
        )
    elif abs(it - itext) <= 1:
        # Nearby disagreement: take the text hint.
        chosen = text.tone_hint
        logger.info(
            "hybrid_text_nudge pre_text=%s text=%s chosen=%s",
            pred.emotional_tone.value,
            text.tone_hint.value,
            chosen.value,
        )
    else:
        # Far disagreement without call-flow/calm evidence: midpoint only (do not leap the scale).
        chosen = _TONE_ORDER[(it + itext + 1) // 2]
        logger.info(
            "hybrid_text_nudge pre_text=%s text=%s chosen=%s",
            pred.emotional_tone.value,
            text.tone_hint.value,
            chosen.value,
        )

    intensity = pred.emotional_intensity
    if chosen == EmotionalTone.SATISFIED:
        intensity = EmotionalIntensity.MEDIUM if text.satisfaction_score >= 0.4 else EmotionalIntensity.LOW
    elif chosen == EmotionalTone.NEUTRAL:
        intensity = EmotionalIntensity.LOW
        # Mild residual activation on otherwise-neutral dialogs → medium (trial label style).
        if text.escalation_score == 0.0 and text.call_flow_score == 0.0:
            intensity = EmotionalIntensity.MEDIUM
    elif text.escalation_score >= 0.65 or text.call_flow_score >= 0.55:
        rank = {"low": 0, "medium": 1, "high": 2}
        intensity = EmotionalIntensity(["low", "medium", "high"][max(rank[intensity.value], 1)])
    return pred.model_copy(update={"emotional_tone": chosen, "emotional_intensity": intensity})

def _fuse_acoustic_foundation_tone(a: Prediction, b: Prediction, feats: AcousticFeatures) -> EmotionalTone:
    flags, n_cues, jitter = distress_cues(feats)
    if a.emotional_tone == b.emotional_tone:
        if a.emotional_tone == EmotionalTone.DISTRESSED:
            logger.info("hybrid_agree_distressed cues=%s jitter=%.3f", n_cues, jitter)
        return a.emotional_tone
    distressed_mentioned = EmotionalTone.DISTRESSED in (a.emotional_tone, b.emotional_tone)
    # Dedicated gate: keep distressed when a branch fired AND two acoustic cues (not loudness).
    if distressed_mentioned and n_cues >= 2:
        logger.info(
            "hybrid_keep_distressed cues=%s jitter=%.3f flags=%s a=%s b=%s",
            n_cues,
            jitter,
            flags,
            a.emotional_tone.value,
            b.emotional_tone.value,
        )
        return EmotionalTone.DISTRESSED
    if distressed_mentioned and flags.get("pitch_var") and (flags.get("energy_irregular") or flags.get("rate_burst")):
        logger.info("hybrid_keep_distressed_pitch_gate jitter=%.3f", jitter)
        return EmotionalTone.DISTRESSED
    ia, ib = _TONE_ORDER.index(a.emotional_tone), _TONE_ORDER.index(b.emotional_tone)
    # Nearby disagreement: midpoint. Far disagreement: do not always de-escalate.
    if abs(ia - ib) <= 2:
        chosen = _TONE_ORDER[(ia + ib + 1) // 2]
    else:
        chosen = _TONE_ORDER[max(ia, ib)] if n_cues >= 1 else _TONE_ORDER[(ia + ib) // 2]
    logger.info(
        "hybrid_tone_fuse a=%s b=%s chosen=%s cues=%s",
        a.emotional_tone.value,
        b.emotional_tone.value,
        chosen.value,
        n_cues,
    )
    return chosen


def _fuse_intensity(a: Prediction, b: Prediction, tone: EmotionalTone) -> EmotionalIntensity:
    if tone == EmotionalTone.NEUTRAL:
        return EmotionalIntensity.LOW
    rank = {"low": 0, "medium": 1, "high": 2}
    r = max(rank[a.emotional_intensity.value], rank[b.emotional_intensity.value])
    if tone == EmotionalTone.DISTRESSED:
        r = max(r, 2)
    return EmotionalIntensity(["low", "medium", "high"][r])


def _worse_sev(a: str, b: str) -> str:
    rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
    return max(a, b, key=lambda x: rank.get(x, 0))
