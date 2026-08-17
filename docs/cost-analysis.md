# Cost analysis

## Requirement

Maximum production inference cost: **$0.003 per audio minute**.

## Model / API costs

| Item | Cost |
|---|---|
| Public speech/emotion APIs | **$0** — not used |
| Hugging Face inference API | **$0** — not used |
| Local DSP (numpy) | $0 license |
| Optional local HuBERT/YAMNet | $0 inference API; one-time weight download to the host |
| Optional local `faster-whisper` transcription | $0 inference API; one-time model download to the host |

Audio never leaves the machine, so there is no per-minute vendor bill.

## Compute cost

Assumptions for a small CPU VPS (document when you host):

- Example list price: **$12 / month** ≈ $0.0167 / hour for a 2 vCPU instance (adjust to your provider).
- Measured processing is typically **well under 1× real-time** on CPU for the DSP/hybrid path without large transformers (see latency report).
- If 1 audio minute takes `T` wall-clock minutes of a dedicated vCPU-hour:

`cost_per_audio_minute = (hourly_instance_price) × (T / 60) × (fraction of machine used)`

Example: hourly $0.02, `T = 0.1` minutes of wall time per audio minute (0.1× real-time), full machine:

`0.02 × (0.1 / 60) ≈ $0.000033` per audio minute, **~90× below the cap**.

Even a pessimistic 2× real-time on a $0.10/hour GPU-shaped CPU box:

`0.10 × (2 / 60) ≈ $0.0033` — slightly over; stay on CPU DSP/hybrid without large transformers to remain under $0.003.

## Processing assumptions

- Batch jobs, not interactive streaming.
- 16 kHz mono preprocess.
- Default: `ENABLE_FOUNDATION_MODELS=0` (DSP + embedding hybrid).
- No redundant multi-model API cascade.

## Estimated cost per minute (trial default)

**≈ $0.00003–$0.0003 / audio minute** on a typical $12–$24/month CPU VPS, **$0.00 API**.

Recompute after measuring `seconds_per_audio_minute` from `python -m autoace.scripts.evaluate`.

## With transcription enabled (`ENABLE_TRANSCRIPTION=1`, opt-in, off by default)

Measured RTF including `faster-whisper` (`tiny.en`, CPU int8) on the 3 real calls: 0.05–0.14×
(see [latency-analysis.md](latency-analysis.md)) — same order of magnitude as the DSP-only path,
still well under the 2× real-time danger zone above. At $0.02–$0.10/hour CPU pricing this stays
in the **$0.00003–$0.0002 / audio minute** range, comfortably under the $0.003 cap.
