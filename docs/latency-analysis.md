# Latency analysis

## Requirement

Report average processing time per clip and/or per audio minute. Batch analysis should be reasonable for production.

## How to measure

```bash
PYTHONPATH=backend python -m autoace.scripts.evaluate --data data/demo --approach hybrid
```

The JSON includes `avg_elapsed_s`, `avg_rtf` (elapsed / duration), and `seconds_per_audio_minute`.

## Measured (synthetic demo, hybrid, this machine)

From `docs/validation-hybrid.json`:

- Average elapsed: **0.08 s / clip**
- Average real-time factor: **0.017×** (faster than real-time)
- **~1.0 seconds of CPU per audio minute**

| Metric | Typical (CPU, default hybrid, no HuBERT) |
|---|---|
| Real-time factor | ~0.02–0.4× |
| Per 10-minute file | well under 10 minutes (~10 s at 0.017×) |

Enabling `ENABLE_FOUNDATION_MODELS=1` increases RAM and can move RTF closer to 0.5–2× depending on CPU.

## With transcription enabled (`ENABLE_TRANSCRIPTION=1`, opt-in, off by default)

Measured on the 3 real production calls (`data/labeled/`, `faster-whisper` `tiny.en`, CPU int8):

| File | Duration | RTF (incl. transcription) |
|---|---:|---:|
| call_001.ogg | 30.9s | 0.078 |
| call_002.ogg | 35.0s | 0.143 |
| call_003.ogg | 171.9s | 0.051 |

Still well under real-time (RTF < 1) and far below the ~0.5–2× range flagged as risky for the
cost cap. First-call model load adds several seconds one-time (steady-state numbers above are
after that).

## Notes

- First FFmpeg spawn and model load (if enabled) are slower than steady-state.
- Per-file failures do not block the rest of the batch.
- Progress is exposed on `GET /batches/{id}` (`processed`, `total`, `current_file`, `percent`).
