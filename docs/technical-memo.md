# Technical memo

## Problem

Return a fixed JSON schema for each call recording: customer emotional tone and intensity, background noise (presence, type, severity), audio quality, speaker overlap, long silence, and a confidence score. Hidden evaluation audio must work. Inference cost must stay at or below $0.003 per audio minute. Production audio must not leave the host.

## Approaches tested

### A — Acoustic DSP (baseline)

FFmpeg/soundfile normalize to 16 kHz mono. Frame-level RMS, SNR from RMS percentiles, pitch via autocorrelation, spectral centroid/rolloff/bandwidth, clipping ratio, dropout ratio, pause runs.

Independent heads:

- Emotion from pitch variability, pause structure, and energy **coefficient of variation** — not peak loudness.
- Noise from SNR vs a documented threshold and a coarse spectral type map.
- Quality from clipping, bandwidth, dropouts, and level — never from the noise label.
- Overlap from competing high-energy bursts.
- Long silence from consecutive low-RMS frames ≥ `SILENCE_SECONDS` (default 3 s).

### B — Foundation-style (second approach)

If `ENABLE_FOUNDATION_MODELS=1`, load a local Hugging Face SER checkpoint (`superb/hubert-base-superb-er`) and torchaudio YAMNet **on the same machine**. Audio is not uploaded.

If those weights are not installed (default trial image), a **fixed random projection** of acoustic stats plus a spectral event map is used. That projection is not trained on AutoAce production calls, so it does not leak the three labeled examples.

### C — Hybrid (selected)

Fuse A and B:

- Tone: agree when possible; compromise toward the less extreme class unless distressed cues (pitch jitter + energy CV) are strong.
- Noise: union of DSP SNR and event scores; empty type when absent.
- Quality: **DSP only**, so poor quality is not equated with background noise.
- Confidence: blend of branch confidences, agreement, and clear-quality bonus.

## Why hybrid

With only three labeled production calls, training or fine-tuning a classifier would overfit and leak. Hybrid keeps pretrained/frozen (or untrained embedding) models plus deterministic DSP, which is reproducible and cheap on CPU.

## Tradeoffs

- DSP rules will miss some noise types and some emotion nuance on unseen calls.
- Optional HuBERT/YAMNet improve event/emotion coverage at higher RAM and first-run download cost (still local).
- Overlap detection is a heuristic, not full diarization.
- Confidence is heuristic-calibrated, not temperature-scaled on a large holdout.

## Production path

Default `approach=hybrid` in `POST /batches/{id}/process`. Schema is enforced by Pydantic before persistence and export.
