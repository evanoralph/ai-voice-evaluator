# Limitations, failure modes, and next steps

## Expected failure scenarios

- **Ambiguous emotional tone:** Neutral vs mild frustration is hard from acoustics alone, especially without transcripts. Hybrid will under-escalate more often than over-escalate when branches disagree.
- **Low-level noise:** SNR percentile noise floor may miss faint HVAC; YAMNet (when enabled) may help. Barely perceptible artifacts are intentionally **not** labeled as noise.
- **Poor audio vs noise:** Clipping and dropouts can look like noise. Quality is computed on a separate head; residual confusion is still possible on severely clipped files.
- **Speaker overlap:** Heuristic energy bursts, not neural diarization. Quiet barge-in may be missed; loud single-speaker emphasis should not by itself mark overlap.
- **Long silence:** Threshold is configurable (`SILENCE_SECONDS`). Hold music vs dead air is not fully distinguished without an event model.
- **Language / channel:** SER checkpoints (optional) are often English acted emotion; production customer speech will differ.
- **Tiny labeled set:** Three calls cannot support supervised training. Hidden-set accuracy is the real test. Confirmed in practice: see "Investigated, not resolved" below — the 3 real calls contradict each other on simple prosody-to-label correlations (jitter, energy, pause), so there wasn't a threshold fix available that wouldn't be overfitting to noise.
- **Correction — not single-leg audio:** an earlier version of this doc claimed the 3 real calls were single-speaker recordings, based on pitch staying in one consistent band per file. Transcribing them (see the text-signal entry below) shows a clear two-party dialogue in each — an AI dealership assistant and the customer — so both parties are captured; pitch alone wasn't a reliable speaker-separator here. Diarization may still be worth revisiting with a better separator than raw pitch, though the text-signal experiment below sidesteps needing it.

## Model limitations

- DSP types (`office chatter`, `road noise`, …) are a coarse map, not a full AudioSet taxonomy unless YAMNet is on.
- Confidence is not isotonic-regression calibrated on a large set.
- No speaker separation; customer vs agent emotion is not isolated (trial audio is treated as the clip as a whole).
- **Fixed:** `foundation`/`hybrid` confidence used to blend in `_ser_embedding()` — an untrained,
  fixed-seed random projection — whenever HuBERT wasn't actually loaded (the default state, since
  `torch`/`transformers`/`torchaudio` are optional extras). `predict_foundation` now gates the
  confidence blend on the same `ser_ready` check already used for tone/intensity, so confidence
  falls back to the acoustic score instead of noise. Every `foundation`/`hybrid` evaluation report
  now also states `foundation_models_active: {ser, yamnet}` so it's explicit whether a given run
  used real models or acoustic-only signal.
- **Investigated, not resolved:** the acoustic rule engine predicted `distressed` for all 3 real
  production calls regardless of true label (accuracy 0.0). Root cause: `distress_cues()`'s
  `long_pauses` cue keyed off whole-clip `pause_ratio`, which on real (single-leg) call audio is
  dominated by the other party's turns, not the recorded speaker's state. Added a
  `short_pause_ratio` feature (hesitation-scale pauses only, normalized to exclude long
  other-party gaps) and switched the cue to use it, plus required the window-level
  `distressed_hit` override to persist across ≥2 windows instead of one — both changes are more
  structurally correct and are pinned by regression tests (`tests/test_pause_calibration.py`),
  but **did not fix accuracy on the 3 real calls**: all three carry substantial short-pause
  content regardless of true label (0.30–0.69), and jitter/energy_cv are *non-monotonic* with
  the true labels in this sample (the "satisfied" call has the highest jitter of the three).
  Further hand-tuning thresholds to specifically flip these 3 predictions was deliberately not
  done — with n=3, and those 3 already contradicting the rule set's prosody assumptions, that
  would be overfitting to noise (Section 23 of the requirements), not a generalizable fix. Full
  numbers in [validation-results.md](validation-results.md#production-set-snapshot-datalabeled-hybrid-n3).
- **Attempted, partial and fragile: local speech-to-text + sentiment/keyword text signal**
  (`ENABLE_TRANSCRIPTION=1`, `faster-whisper` + `vaderSentiment`, opt-in, off by default).
  Accuracy moved 0.0 → 0.33 on the 3 real calls, but **not for the reason the design intended**:
  the hand-authored escalation/satisfaction keyword lexicon had zero hits on any of the 3 real
  transcripts (real customers here express frustration through call-flow breakdown — repeating
  "hello?" into an apparently-unresponsive system — not the kind of explicit language the
  lexicon looks for), so the result rode entirely on generic VADER sentiment, which scored all
  three transcripts as strongly positive (professional service language reads as positive
  regardless of the caller's actual state) and therefore didn't discriminate between them either.
  The accuracy gain is a mechanical side effect of nudging a uniformly-wrong `distressed`
  acoustic prediction toward the ordinal middle, which happened to land correctly on one of the
  three true labels — not evidence the system is reading tone from what was said. Full
  walkthrough in [validation-results.md](validation-results.md#text-signal-experiment-faster-whisper--vadersentiment-opt-in-hybrid-n3).
  Kept because the surrounding infrastructure (gated, no-fabricated-signal transcription; applying
  the text nudge after window aggregation rather than before, where it was originally silently
  discarded) is sound and reusable independent of lexicon quality.
- **Optional local LLM path:** `ENABLE_OLLAMA=1` sends transcript + acoustic summary to a local
  Ollama model (default `llama3.2:1b`). Off by default; on failure hybrid falls back to the
  lexicon/VADER path. Does not call cloud LLMs.
- **Partial fix: call-flow lexicon** (same transcription path). Detects stuck-call patterns
  (repeated `hello`, `are you a real person`, …) and stops treating VADER-positive service
  script as `satisfied`. On the 3 real calls accuracy moved **0.33 → 0.67** (upset + neutral
  correct; satisfied still lands neutral). Requires `ENABLE_TRANSCRIPTION=1`. Details in
  [validation-results.md](validation-results.md#call-flow-lexicon-experiment-enable_transcription1-hybrid-n3).
## Next steps (after trial)

1. Collect more grouped labels — confirmed necessary in practice, not just theoretically: 3
   real calls were not enough to even validate simple prosody-to-label assumptions, let alone
   calibrate thresholds against. Keep leave-one-call-out / grouped CV once there are more.
2. Improve satisfaction vs neutral on calm bookings (call_003 gap) without overfitting — needs
   more transcripts than 3; call-flow lexicon already covers the stuck-line frustration case.
3. Calibrate confidence on a held-out production slice.
4. If accuracy plateaus, enable frozen HuBERT/YAMNet locally — still no public audio upload.
5. Host the existing Compose stack behind TLS; rotate trial credentials.
