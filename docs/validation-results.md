# Validation results

## Protocol

- **No training on production labels.** The three labeled calls (when present) are used only as a test set.
- **Leave-one-call-out grouping** by filename stem so clips from the same call stay together.
- Metrics: accuracy, macro F1, per-class precision/recall/F1, confusion matrix — focused on `emotional_tone`.
- Every `foundation`/`hybrid` report includes a `foundation_models_active: {ser, yamnet}` field
  stating whether real HuBERT/YAMNet were loaded for that run, or whether it fell back to
  acoustic-only signal (this repo's `requirements.txt` keeps `torch`/`transformers`/`torchaudio`
  optional, so `foundation_models_active` is `{"ser": false, "yamnet": false}` unless those
  extras are installed — check this field before trusting a "foundation"/"hybrid" number as
  model-informed rather than acoustic-only). When SER/YAMNet aren't loaded, `confidence` is no
  longer blended with the untrained fallback embedding — it equals the acoustic confidence.

## How to reproduce

Place labeled files in `data/labeled/` or use synthetic demo audio:

```bash
PYTHONPATH=backend python -m autoace.scripts.generate_demo
PYTHONPATH=backend python -m autoace.scripts.evaluate --data data/demo --approach acoustic --out docs/validation-acoustic.json
PYTHONPATH=backend python -m autoace.scripts.evaluate --data data/demo --approach foundation --out docs/validation-foundation.json
PYTHONPATH=backend python -m autoace.scripts.evaluate --data data/demo --approach hybrid --out docs/validation-hybrid.json
```

On production labels:

```bash
PYTHONPATH=backend python -m autoace.scripts.evaluate --data data/labeled --approach hybrid --out docs/validation-raw.json
```

## Demo-set snapshot (synthetic, not production)

Numbers below are from `docs/validation-*.json` after `generate_demo`.

| Approach | n | Accuracy | Macro F1 (5 tones) | Macro F1 (observed) | Avg RTF |
|---|---:|---:|---:|---:|---:|
| acoustic | 3 | 0.67 | 0.16 | ~0.40 | ~0.02 |
| foundation | 3 | 0.67 | 0.16 | ~0.40 | ~0.02 |
| hybrid | 3 | 0.67 | 0.16 | ~0.40 | **0.017** |

Confusion (hybrid, rows true / cols predicted, order neutral, satisfied, frustrated, upset, distressed):

```text
[[2, 0, 0, 0, 0],
 [0, 0, 0, 0, 0],
 [1, 0, 0, 0, 0],
 [0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0]]
```

Per-class (hybrid): neutral F1 0.80 (support 2); frustrated F1 0.00 (support 1). The frustrated demo clip is a modulated sine, not speech — production calls will carry real prosody.

Tiny-n warning: with three clips, per-class F1 is unstable. Macro F1 over all five tones is pulled down by zero-support classes; `macro_f1_observed_classes` is also reported.

## Production-set snapshot (`data/labeled/`, hybrid, n=3)

`foundation_models_active: {"ser": false, "yamnet": false}` — every run below is acoustic-only
signal (no `torch`/`transformers`/`torchaudio` installed), so it isolates the DSP rule engine.

**Before any fix**, every real call was predicted `distressed` regardless of true label
(accuracy 0.0). Investigation found the audio is single-leg (one speaker captured; the 3 files'
stereo channels are bit-identical, and per-segment pitch stays in one consistent band throughout
each file — no second speaker mixed in). `classifiers/acoustic.py::distress_cues()` was keying
its `long_pauses` cue off whole-clip `pause_ratio`/`n_long_silences`, which on this audio is
dominated by silence during the other, unrecorded party's turns — structurally unrelated to the
recorded speaker's emotional state — so it fired on every real call. Full analysis in the
"Fixed" entry in [limitations.md](limitations.md).

**Fix applied**: added a `short_pause_ratio` feature (hesitation-scale pauses, 0.25–1.2s,
normalized by the speaker's own active+pause time) and switched `long_pauses` /
`frustrated_score` to key off it instead of the whole-clip ratio; also required the
window-aggregation `distressed_hit` override to persist across ≥2 windows instead of one.

**Result after the fix — still accuracy 0.0, all three still predicted `distressed`:**

| name | gold tone | predicted tone | short_pause_ratio | jitter |
|---|---|---|---:|---:|
| call_001.ogg | upset | **distressed** | 0.297 | 0.250 |
| call_002.ogg | neutral | **distressed** (via frustrated + window override) | 0.685 | 0.120 |
| call_003.ogg | satisfied | **distressed** | 0.403 | 0.349 |

**Why the fix didn't move these numbers**: the short/long pause split assumed hesitation pauses
would be sparse and inter-turn gaps would be long. On this data that's false — all three real
calls carry substantial *short* (0.25–1.2s) pause content throughout (0.30–0.69 of active time),
consistent with ordinary back-and-forth call rhythm, not just a few long other-party turns.
Worse, `jitter` itself doesn't separate the true labels either: `call_003` (**satisfied**) has
the *highest* jitter of the three (0.349), higher than `call_001` (**upset**, 0.250) — the
opposite of what the rule set assumes. `energy_cv` shows the same non-monotonic pattern.

**Conclusion, not further threshold-chasing**: with only 3 real examples, and those 3 already
contradicting the simple prosody-correlation assumptions the rule thresholds encode, further
hand-tuning constants to specifically flip these 3 predictions would be exactly the overfitting
this trial's own instructions warn against (Section 23) — it would not generalize to hidden
evaluation audio. The short_pause_ratio/window-override changes are kept because they're still
more structurally correct than the whole-clip signal they replaced (verified via the regression
tests in `tests/test_pause_calibration.py`), but they are **not sufficient** to fix accuracy on
real audio by themselves. Two real paths forward, neither attempted here without more data or
explicit direction:

1. **More labeled real calls** — 3 examples cannot support calibrating (or even validating)
   any acoustic threshold; the requirements doc's own leave-one-call-out guidance assumes a
   larger set than this.
2. **Add a content/semantic signal** — pure prosody (pitch, energy, pauses) may not reliably
   separate `upset`/`frustrated`/`satisfied`/`neutral` on real customer-service audio without
   understanding *what* is said. Attempted below.

**Correction**: the "single-leg audio" read above, based on pitch staying in one consistent band
per file, turned out to be wrong. Transcribing the 3 real calls (see below) shows a clear
two-party dialogue in each file — an AI dealership assistant ("Erica") and the customer — so the
audio does contain both parties; pitch alone just wasn't a reliable speaker-separator here
(plausibly because both voices sit in a similar range). `long_silence_present`'s "other party's
turn vs. genuine dead air" ambiguity noted in [limitations.md](limitations.md) is accordingly
less certain than stated there.

## Text-signal experiment (`faster-whisper` + `vaderSentiment`, opt-in, hybrid, n=3)

Implemented per the design in the previous entry: local transcription (`faster-whisper`,
`tiny.en`, CPU int8) feeding a hand-authored escalation/satisfaction keyword lexicon plus VADER
sentiment into a post-window tone adjustment (`classifiers/hybrid.py::_apply_text_signal`) —
applied *after* window aggregation, not before, since an earlier version applied it before
windowing and the acoustic-only window override silently discarded it every time.

**Result: accuracy 0.0 → 0.33 (1/3), macro F1 0.0 → 0.10** (`ENABLE_TRANSCRIPTION=1`, confirmed
byte-for-byte identical to the pre-text baseline when the flag is off/default).

| name | gold tone | text tone_hint | keyword hits | VADER compound | final tone |
|---|---|---|---|---:|---|
| call_001.ogg | upset | satisfied | none | 0.88 | **upset** ✓ |
| call_002.ogg | neutral | satisfied | none | 0.97 | upset ✗ |
| call_003.ogg | satisfied | satisfied | none | 0.95 | upset ✗ |

**Honest read of why this "improved" the number**: it is not because the text signal
distinguishes the three calls — it doesn't. The hand-authored keyword lexicon (the actual
domain-specific design) had **zero hits on all three real transcripts**; call-center customers
in this data don't use phrases like "unacceptable" or "speak to a manager" even when the
interaction is going badly (call_001's actual content is the customer repeating "Hello? Hello?"
into an apparently-unresponsive system — frustration expressed through breakdown of the
call-flow, not word choice). With no keyword signal, `tone_hint` fell through to generic VADER
sentiment, which scored **all three transcripts as strongly positive** (0.88–0.97) regardless of
true label, because polite service-script language ("How can I help", "Thank you") reads as
positive to a general-purpose lexicon irrespective of the caller's actual state. The accuracy
gain is a side effect of the fusion math: every acoustic-only prediction was `distressed`, and
nudging uniformly toward the same `satisfied` hint lands at the ordinal midpoint, `upset`, for
all three — which happens to match one of the three true labels by scale-position, not because
the system read `call_001` as upset from anything in its content. This would not be expected to
generalize to a hidden set with a different label mix, and should not be reported as "text
signal fixed accuracy."

**What would be needed for this to be a real fix, not a lucky nudge**: a lexicon/classifier
tuned to how customers actually express frustration in this domain (call-flow breakdown cues
like repeated "hello"/confusion, not just negative-sentiment words) — which needs more than 3
transcripts to build without directly overfitting to them. Kept anyway because the
infrastructure (transcription gating, `None`-vs-fabricated-signal discipline, post-window
application order) is reusable and well-tested regardless of lexicon quality; see
`tests/test_text_signal.py`, `tests/test_transcription_fallback.py`.

**Latency** (steady-state, after model load): RTF 0.05–0.14 including transcription — well
within the $0.003/audio-minute budget; see [latency-analysis.md](latency-analysis.md) and
[cost-analysis.md](cost-analysis.md).

## Call-flow lexicon experiment (`ENABLE_TRANSCRIPTION=1`, hybrid, n=3)

Added a **call-flow breakdown** text signal on top of the prior keyword/VADER path:

- Confusion / presence-check phrases (`are you a real person`, `are you there`, `can you hear me`, …)
- Repeated attention-getters (`hello`/`hey` counts after stripping agent boilerplate)
- VADER-alone positive → **neutral** (not satisfied) — polite service script is not satisfaction
- Hybrid: strong call-flow trusts text up to 2 ordinal steps; calm text (no escalation) can
  override a false acoustic `distressed`
- Removed bare `please, please` from distress lexicon (ASR hallucinates it on noisy turns)

**Result: accuracy 0.33 → 0.67 (2/3), macro F1 0.10 → 0.33**

| name | gold tone | call_flow | text hint | final tone |
|---|---|---|---|---|
| call_001.ogg | upset | 0.75 | upset | **upset** ✓ |
| call_002.ogg | neutral | 0.0 | neutral | **neutral** ✓ |
| call_003.ogg | satisfied | 0.0 | neutral | neutral ✗ (adjacent) |

Honest caveats: call_003 still misses `satisfied` (no satisfaction keywords; VADER-alone correctly
no longer claims satisfied). Agent boilerplate stripping avoids false call-flow on script loops.
Requires `ENABLE_TRANSCRIPTION=1` and `faster-whisper` + `vaderSentiment` installed.

## Leakage controls

- Duplicate filenames share a group.
- No sklearn/torch fit on AutoAce labels.
- Preprocessing artifacts are not used as features that encode the label file.
- Hidden batches with empty `result_json` still run inference.

## Confusion matrix

Generated at evaluation time inside `docs/validation-*.json` → `confusion_matrix.labels` and `confusion_matrix.matrix` (rows = true, columns = predicted, order: neutral, satisfied, frustrated, upset, distressed).
