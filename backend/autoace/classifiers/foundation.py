"""Experiment B — local foundation-style models (optional torch). Never uploads audio."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from autoace.classifiers.acoustic import predict_acoustic
from autoace.features.extract import AcousticFeatures
from autoace.schema import EmotionalIntensity, EmotionalTone, Prediction

logger = logging.getLogger("autoace.classifiers.foundation")

_SER_MODEL: Any = None
_YAMNET: Any = None
_SER_UNAVAILABLE = False
_YAMNET_UNAVAILABLE = False


def predict_foundation(y: np.ndarray, sr: int, feats: AcousticFeatures) -> Prediction:
    """
    Second approach: pretrained local SER + YAMNet-like event scores if available.
    Falls back to a spectral embedding classifier (still distinct from DSP rules)
    so the experiment is reproducible without network.
    """
    base = predict_acoustic(feats)
    ser = _ser_probs(y, sr, feats)
    events = _event_scores(y, sr, feats)

    ser_ready = _try_load_ser() is not None
    if ser_ready:
        tone = _tone_from_ser(ser, base.emotional_tone)
        intensity = _intensity_from_ser(ser, tone, base.emotional_intensity)
        conf = float(np.clip(0.5 * base.confidence + 0.5 * float(max(ser.values())), 0.05, 0.99))
    else:
        # Do not let the random embedding override DSP when HuBERT is not actually loaded.
        # This includes confidence: `ser` here is an untrained fixed-seed random projection,
        # not a signal, so blending it in would silently corrupt confidence.
        tone = base.emotional_tone
        intensity = base.emotional_intensity
        conf = base.confidence
        logger.info("foundation_ser_missing using_acoustic_tone=%s", tone.value)

    noise_present, noise_type, noise_sev = _noise_from_events(events, base)

    pred = base.model_copy(
        update={
            "emotional_tone": tone,
            "emotional_intensity": intensity,
            "background_noise_present": noise_present,
            "background_noise_type": noise_type if noise_present else "",
            "background_noise_severity": noise_sev if noise_present else base.background_noise_severity.__class__("none"),
            "confidence": conf,
        }
    )
    # schema validator will empty type if not present
    if not pred.background_noise_present:
        pred = pred.model_copy(
            update={
                "background_noise_type": "",
                "background_noise_severity": "none",
            }
        )
    logger.info(
        "foundation_prediction tone=%s ser_top=%.3f events=%s noise=%s",
        pred.emotional_tone.value,
        max(ser.values()),
        {k: round(v, 3) for k, v in events.items()},
        pred.background_noise_present,
    )
    return pred


def _ser_probs(y: np.ndarray, sr: int, feats: AcousticFeatures) -> dict[str, float]:
    model = _try_load_ser()
    if model is not None:
        try:
            return _ser_torch(model, y, sr, feats)
        except Exception as exc:
            logger.warning("ser_torch_failed using_embedding_fallback err=%s", exc)
    return _ser_embedding(feats)


def _try_load_ser() -> Any:
    global _SER_MODEL, _SER_UNAVAILABLE
    from autoace.config import get_settings

    if not get_settings().enable_foundation_models:
        return None
    if _SER_UNAVAILABLE:
        return None
    if _SER_MODEL is not None:
        return _SER_MODEL
    try:
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        name = "superb/hubert-base-superb-er"
        logger.info("ser_loading model=%s local_cache_first", name)
        try:
            extractor = AutoFeatureExtractor.from_pretrained(name, local_files_only=True)
            model = AutoModelForAudioClassification.from_pretrained(name, local_files_only=True)
            logger.info("ser_loaded_from_local_cache")
        except Exception as cache_exc:
            logger.info("ser_cache_miss downloading_weights err=%s", cache_exc)
            extractor = AutoFeatureExtractor.from_pretrained(name)
            model = AutoModelForAudioClassification.from_pretrained(name)
        model.eval()
        _SER_MODEL = (extractor, model, torch)
        logger.info("ser_loaded ok")
        return _SER_MODEL
    except Exception as exc:
        logger.warning("ser_not_available falling_back_to_untrained_embedding err=%s", exc)
        _SER_UNAVAILABLE = True
        _SER_MODEL = None
        return None


def _ser_torch(bundle: Any, y: np.ndarray, sr: int, feats: AcousticFeatures) -> dict[str, float]:
    extractor, model, torch = bundle
    wav = y.astype(np.float32)
    inputs = extractor(wav, sampling_rate=sr, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    id2label = model.config.id2label
    raw = {id2label[i].lower(): float(probs[i]) for i in range(len(probs))}
    ang = raw.get("ang", 0) + raw.get("angry", 0)
    fear = raw.get("fea", 0) + raw.get("fear", 0)
    sad = raw.get("sad", 0)
    jitter = feats.pitch_std_hz / (feats.pitch_mean_hz + 1e-6)
    # Call-center distress often looks like anger/fear; remap only with pitch variance (not loudness).
    if jitter > 0.18:
        distressed = sad + fear + 0.45 * ang
        upset = 0.55 * ang
        logger.info(
            "ser_distress_remap jitter=%.3f ang=%.3f fear=%.3f sad=%.3f distressed=%.3f",
            jitter,
            ang,
            fear,
            sad,
            distressed,
        )
    else:
        distressed = sad + fear
        upset = ang
        logger.info("ser_no_distress_remap jitter=%.3f (need pitch variance, not level)", jitter)
    mapped = {
        EmotionalTone.NEUTRAL.value: raw.get("neu", 0) + raw.get("neutral", 0),
        EmotionalTone.SATISFIED.value: raw.get("hap", 0) + raw.get("happy", 0) + raw.get("exc", 0),
        EmotionalTone.FRUSTRATED.value: 0.5 * ang + sad * 0.3,
        EmotionalTone.UPSET.value: upset,
        EmotionalTone.DISTRESSED.value: distressed,
    }
    s = sum(mapped.values()) + 1e-9
    out = {k: v / s for k, v in mapped.items()}
    logger.info("ser_probs %s", {k: round(v, 3) for k, v in out.items()})
    return out


def _ser_embedding(feats: AcousticFeatures) -> dict[str, float]:
    """Distinct from rule scores: softmax over a linear embedding of acoustic stats."""
    vec = np.array(
        [
            feats.pitch_mean_hz / 300.0,
            feats.pitch_std_hz / 80.0,
            feats.energy_cv,
            feats.pause_ratio,
            feats.voiced_ratio,
            feats.spectral_centroid_hz / 4000.0,
            feats.zcr_mean,
        ],
        dtype=np.float32,
    )
    # Fixed random projection (not trained on production calls — no leakage).
    rng = np.random.RandomState(42)
    w = rng.normal(size=(5, 7)).astype(np.float32) * 0.6
    logits = w @ vec
    logits = logits - logits.max()
    ex = np.exp(logits)
    p = ex / ex.sum()
    labels = [
        EmotionalTone.NEUTRAL.value,
        EmotionalTone.SATISFIED.value,
        EmotionalTone.FRUSTRATED.value,
        EmotionalTone.UPSET.value,
        EmotionalTone.DISTRESSED.value,
    ]
    return {lab: float(p[i]) for i, lab in enumerate(labels)}


def _tone_from_ser(ser: dict[str, float], fallback: EmotionalTone) -> EmotionalTone:
    top = max(ser, key=ser.get)
    if ser[top] < 0.28:
        logger.info("ser_low_confidence using_fallback tone=%s", fallback.value)
        return fallback
    return EmotionalTone(top)


def _intensity_from_ser(
    ser: dict[str, float], tone: EmotionalTone, fallback: EmotionalIntensity
) -> EmotionalIntensity:
    if tone == EmotionalTone.NEUTRAL:
        return EmotionalIntensity.LOW
    p = ser.get(tone.value, 0.0)
    if tone == EmotionalTone.DISTRESSED or p > 0.55:
        return EmotionalIntensity.HIGH
    if p > 0.35:
        return EmotionalIntensity.MEDIUM
    return fallback


def _event_scores(y: np.ndarray, sr: int, feats: AcousticFeatures) -> dict[str, float]:
    yam = _try_yamnet()
    if yam is not None:
        try:
            return _yamnet_scores(yam, y, sr)
        except Exception as exc:
            logger.warning("yamnet_failed using_spectral_events err=%s", exc)
    return {
        "speech": float(np.clip(feats.voiced_ratio, 0, 1)),
        "office chatter": float(np.clip(feats.zcr_mean * feats.pause_ratio * 2, 0, 1)),
        "music": float(np.clip((feats.spectral_centroid_hz - 1500) / 4000, 0, 1)),
        "road noise": float(np.clip((800 - feats.spectral_centroid_hz) / 800, 0, 1)),
        "keyboard typing": float(np.clip(feats.high_freq_ratio * feats.zcr_mean * 4, 0, 1)),
        "wind": float(np.clip(feats.zcr_mean * feats.high_freq_ratio * 3, 0, 1)),
        "mechanical noise": float(np.clip((1.0 - feats.voiced_ratio) * 0.4, 0, 1)),
    }


def _try_yamnet() -> Any:
    global _YAMNET, _YAMNET_UNAVAILABLE
    from autoace.config import get_settings

    if not get_settings().enable_foundation_models:
        return None
    if _YAMNET_UNAVAILABLE:
        return None
    if _YAMNET is not None:
        return _YAMNET
    try:
        import torch
        from torchaudio.pipelines import YAMNET

        bundle = YAMNET
        model = bundle.get_model()
        model.eval()
        _YAMNET = (model, bundle, torch)
        logger.info("yamnet_loaded")
        return _YAMNET
    except Exception as exc:
        logger.warning("yamnet_unavailable falling_back_to_acoustic_only err=%s", exc)
        _YAMNET_UNAVAILABLE = True
        return None


def _yamnet_scores(bundle: Any, y: np.ndarray, sr: int) -> dict[str, float]:
    model, yam_bundle, torch = bundle
    wav = torch.from_numpy(y).float()
    if sr != yam_bundle.sample_rate:
        import torchaudio

        wav = torchaudio.functional.resample(wav, sr, yam_bundle.sample_rate)
    with torch.no_grad():
        scores, *_ = model(wav)
        mean = scores.mean(dim=0).cpu().numpy()
    names = yam_bundle.get_class_names() if hasattr(yam_bundle, "get_labels") else None
    # torchaudio YAMNet class names
    try:
        labels = list(yam_bundle._labels)  # type: ignore[attr-defined]
    except Exception:
        labels = [str(i) for i in range(len(mean))]
    if names is not None:
        labels = list(names)
    top_idx = np.argsort(mean)[-15:][::-1]
    raw = {str(labels[i]).lower(): float(mean[i]) for i in top_idx}
    logger.info("yamnet_top %s", list(raw.items())[:8])
    mapped = {
        "speech": _sum_keys(raw, ("speech", "conversation", "narration")),
        "office chatter": _sum_keys(raw, ("crowd", "chatter", "babble", "hubbub")),
        "music": _sum_keys(raw, ("music", "singing", "guitar")),
        "road noise": _sum_keys(raw, ("vehicle", "traffic", "engine", "car", "road")),
        "keyboard typing": _sum_keys(raw, ("typewriter", "computer keyboard", "typing")),
        "wind": _sum_keys(raw, ("wind", "gust")),
        "television": _sum_keys(raw, ("television", "radio")),
        "mechanical noise": _sum_keys(raw, ("machine", "tool", "mechanical")),
    }
    return mapped


def _sum_keys(raw: dict[str, float], needles: tuple[str, ...]) -> float:
    s = 0.0
    for k, v in raw.items():
        if any(n in k for n in needles):
            s += v
    return float(s)


def _noise_from_events(events: dict[str, float], base: Prediction) -> tuple[bool, str, Any]:
    if _try_yamnet() is None:
        logger.info("foundation_noise_defer_to_acoustic yamnet_missing")
        return base.background_noise_present, base.background_noise_type, base.background_noise_severity
    speech = events.get("speech", 0.0)
    candidates = {k: v for k, v in events.items() if k != "speech"}
    if not candidates:
        return base.background_noise_present, base.background_noise_type, base.background_noise_severity
    top_type = max(candidates, key=candidates.get)
    top_p = candidates[top_type]
    # Meaningful non-speech only
    if top_p < 0.18 or (speech > 0.7 and top_p < 0.25):
        return False, "", base.background_noise_severity.__class__("none")
    if top_p > 0.55:
        sev = "high"
    elif top_p > 0.35:
        sev = "medium"
    else:
        sev = "low"
    from autoace.schema import BackgroundNoiseSeverity

    return True, top_type, BackgroundNoiseSeverity(sev)
