# AutoAce AI — Voice Tone & Background Noise Technical Trial Requirements

## 1. Project Overview

**Project:** AutoAce AI — Voice Tone and Background Noise Technical Trial

### Objective

Build an accurate, practical, reproducible, and cost-efficient system that analyzes real production-call audio and returns structured predictions for:

- Customer emotional tone
- Emotional intensity
- Background-noise presence
- Background-noise type
- Background-noise severity
- Audio quality
- Speaker overlap
- Long silence / dead air
- Overall confidence

The final system must work on unseen production audio and be available through a hosted web dashboard.

### Primary Constraints

- Maximum inference cost: **$0.003 per audio minute**
- Must support unseen / hidden evaluation audio
- Must be reproducible
- Must be suitable for production batch processing
- Production audio must be treated as confidential
- Production audio must not be uploaded to unapproved public services

---

# 2. Required Output Schema

Every processed audio clip must return the following structure.

```json
{
  "emotional_tone": "frustrated",
  "emotional_intensity": "medium",
  "background_noise_present": true,
  "background_noise_type": "office chatter",
  "background_noise_severity": "low",
  "audio_quality": "clear",
  "speaker_overlap_present": false,
  "long_silence_present": false,
  "confidence": 0.82
}
```

## 2.1 `emotional_tone`

**Type:** Enum

Allowed values:

```text
neutral
satisfied
frustrated
upset
distressed
```

### Definitions

#### Neutral
No clear positive or negative emotion.

#### Satisfied
The customer sounds:

- Pleased
- Relieved
- Appreciative
- Thankful
- Clearly positive

#### Frustrated
The customer sounds:

- Annoyed
- Impatient
- Dissatisfied

But without strong anger or emotional escalation.

#### Upset
The customer sounds:

- Angry
- Agitated
- Strongly dissatisfied

#### Distressed
The customer sounds highly emotionally escalated, such as:

- Panicked
- Overwhelmed
- Crying
- Highly emotional
- Strongly distressed

---

## 2.2 `emotional_intensity`

**Type:** Enum

Allowed values:

```text
low
medium
high
```

### Definitions

**Low**
- Subtle
- Mild
- Weak emotional signal

**Medium**
- Clear
- Sustained emotional signal

**High**
- Strong
- Escalated
- Likely requires attention

Example:

```json
{
  "emotional_tone": "frustrated",
  "emotional_intensity": "low"
}
```

---

## 2.3 `background_noise_present`

**Type:** Boolean

Allowed values:

```text
true
false
```

Set this to `true` only when meaningful non-speech sound is audible.

Barely perceptible audio artifacts should not automatically count as background noise.

---

## 2.4 `background_noise_type`

**Type:** String

Use a concise description of the dominant background noise.

Examples:

```text
office chatter
music
road noise
television
keyboard typing
wind
mechanical noise
```

When no meaningful noise is detected:

```json
{
  "background_noise_type": ""
}
```

---

## 2.5 `background_noise_severity`

**Type:** Enum

Allowed values:

```text
none
low
medium
high
```

### Definitions

**None**
- No meaningful background noise

**Low**
- Noise is audible
- Does not interfere with understanding

**Medium**
- Noise occasionally interferes with understanding

**High**
- Noise materially affects conversation understanding or analysis

---

# 3. Audio Quality Detection

## `audio_quality`

**Type:** Enum

Allowed values:

```text
clear
slightly_impaired
severely_impaired
```

Audio-quality analysis must be independent of emotional tone and background-noise detection.

Potential issues to evaluate include:

- Distortion
- Clipping
- Echo
- Static
- Low volume
- Muffled speech
- Robotic audio
- Packet loss

### Important Rule

Do not assume:

```text
Poor audio quality = background noise
```

These must be evaluated separately.

---

# 4. Speaker Overlap Detection

## `speaker_overlap_present`

**Type:** Boolean

Allowed values:

```text
true
false
```

Set to `true` when two or more speakers talk at the same time enough to affect:

- Understanding
- Transcription
- Emotion analysis
- Audio analysis

---

# 5. Long Silence Detection

## `long_silence_present`

**Type:** Boolean

Allowed values:

```text
true
false
```

Detect unusually long periods of:

- Silence
- Dead air
- No conversational activity

The silence should be meaningful enough to potentially indicate:

- Call-flow problems
- Connectivity issues
- Audio issues

---

# 6. Confidence Score

## `confidence`

**Type:** Number

Allowed range:

```text
0.0 - 1.0
```

Examples:

```text
0.95 = highly confident
0.75 = reasonably confident
0.50 = uncertain
0.25 = low confidence
```

Confidence scores should ideally be calibrated rather than being arbitrary values.

---

# 7. Important Classification Rules

The system should treat the major analysis categories independently.

### Do Not Assume

```text
Loud voice = upset
```

```text
Loud voice = distressed
```

```text
Bad audio quality = background noise
```

```text
Background noise = poor technical audio quality
```

The model should consider multiple signals before making predictions.

---

# 8. Technical Approaches Allowed

Any technical approach may be used if it improves accuracy, cost, latency, reproducibility, or reliability.

Possible approaches include:

- Audio-capable language models
- Multimodal models
- Speech-emotion recognition models
- Acoustic-event detection models
- Classical machine learning
- Signal processing
- Transfer learning
- Fine-tuning
- Prompt-based classification
- Model ensembles
- Hybrid systems

Possible acoustic features include:

- Pitch
- Energy
- Speaking rate
- Pauses
- Spectral features
- Speaker overlap
- Signal-to-noise ratio
- Noise signatures

An LLM is **not required**.

A deterministic or hybrid architecture is acceptable.

---

# 9. Recommended Architecture

The following architecture is a practical implementation recommendation.

```text
                ┌────────────────────┐
                │   Web Dashboard    │
                │ Next.js / React    │
                └──────────┬─────────┘
                           │
                           ▼
                ┌────────────────────┐
                │    Backend API     │
                │ Python / FastAPI   │
                └──────────┬─────────┘
                           │
                           ▼
                    Batch Processor
                           │
           ┌───────────────┼────────────────┐
           │               │                │
           ▼               ▼                ▼
    Audio Preprocess   Acoustic       Emotion / Speech
       FFmpeg           Analysis           Models
           │               │                │
           └───────────────┼────────────────┘
                           │
                           ▼
                 Classification Layer
                           │
                           ▼
                 Confidence Calibration
                           │
                           ▼
                      Result JSON
                           │
                           ▼
                    CSV / JSON Export
```

---

# 10. Suggested Technology Stack

## Frontend

Recommended:

```text
Next.js
React
TypeScript
Tailwind CSS
```

Responsibilities:

- Authentication
- Batch upload
- Validation display
- Progress tracking
- Results table
- Downloads

---

## Backend

Recommended:

```text
Python
FastAPI
```

Responsibilities:

- File upload
- ZIP extraction
- Manifest validation
- Audio preprocessing
- Model inference
- Batch processing
- Result generation
- Metrics

---

## Audio / ML

Possible libraries:

```text
PyTorch
librosa
FFmpeg
scikit-learn
torchaudio
```

---

# 11. Hosted Dashboard Requirements

The final system must be accessible using a normal web browser.

The evaluator must be able to:

```text
Login
   ↓
Upload Batch
   ↓
Validate Batch
   ↓
Run Analysis
   ↓
View Progress
   ↓
Review Results
   ↓
Download Results
```

The hosted application must remain available during the evaluation period.

---

# 12. Authentication

Minimum requirement:

```text
/login
```

The evaluator should receive:

- Hosted URL
- Username / email
- Password

A simple credential-based login is sufficient for the technical trial.

---

# 13. Dashboard Pages

Recommended minimum pages:

```text
/login

/dashboard

/batch/:batchId

/results/:batchId
```

---

# 14. Batch Upload Requirements

The evaluator must be able to upload:

- A folder

or

- A ZIP archive

containing multiple audio files and one CSV manifest.

Example:

```text
evaluation_batch/
├── call_001.wav
├── call_002.mp3
├── call_003.wav
└── labels.csv
```

---

# 15. CSV Manifest Requirements

Required columns:

```csv
name,result_json
```

Example:

```csv
name,result_json
call_001.wav,"{""emotional_tone"":""frustrated"",...}"
call_002.mp3,"{""emotional_tone"":""neutral"",...}"
```

## `name`

Must contain the exact filename including extension.

Example:

```text
call_001.wav
```

## `result_json`

Contains the expected structured result when labels are supplied.

For the hidden test set, this field may be empty.

Example:

```csv
name,result_json
call_001.wav,
call_002.mp3,
```

---

# 16. Batch Validation Requirements

Before processing, validate the uploaded batch.

Required checks:

- [ ] CSV manifest exists
- [ ] `name` column exists
- [ ] Audio filename matches manifest row
- [ ] Referenced audio file exists
- [ ] File format is supported
- [ ] Missing files are reported
- [ ] Unmatched files are reported
- [ ] Malformed files are reported
- [ ] Invalid files do not stop the complete batch

Example:

```text
call_001.wav     Completed
call_002.mp3     Completed
call_003.wav     Failed - unsupported format
call_004.wav     Completed
```

A single malformed file must not cause the entire batch to fail.

---

# 17. Batch Processing Requirements

Each valid file should move through statuses similar to:

```text
Pending
Processing
Completed
Failed
```

Example progress UI:

```text
Evaluation Batch

24 / 30 processed

████████████████░░░░ 80%

Currently processing: call_025.wav
```

---

# 18. Results Dashboard

Display one row for every processed audio file.

Example:

| Filename | Tone | Intensity | Noise | Quality | Confidence |
|---|---|---|---|---|---|
| call_001.wav | Frustrated | Medium | Office chatter | Clear | 0.82 |
| call_002.mp3 | Neutral | Low | None | Clear | 0.94 |
| call_003.wav | Upset | High | Road noise | Slightly impaired | 0.78 |

Individual results should expose the complete required JSON schema.

---

# 19. Result Download Requirements

Results must be downloadable as:

```text
CSV
```

or:

```text
JSON
```

Supporting both is recommended.

The original audio filename must be preserved.

Example JSON:

```json
[
  {
    "name": "call_001.wav",
    "result_json": {
      "emotional_tone": "frustrated",
      "emotional_intensity": "medium",
      "background_noise_present": true,
      "background_noise_type": "office chatter",
      "background_noise_severity": "low",
      "audio_quality": "clear",
      "speaker_overlap_present": false,
      "long_silence_present": false,
      "confidence": 0.82
    }
  }
]
```

---

# 20. Cost Requirement

Maximum production inference cost:

```text
$0.003 per audio minute
```

Examples:

| Audio | Maximum Cost |
|---|---:|
| 1 minute | $0.003 |
| 10 minutes | $0.030 |
| 100 minutes | $0.30 |
| 1,000 minutes | $3.00 |

A cost report must explain:

- Model cost
- Compute cost
- API costs
- Processing assumptions
- Estimated cost per minute

---

# 21. Latency Requirement

Processing time must be reasonable for production batch analysis.

The submission should include measured or estimated latency such as:

```text
Average processing time per clip
```

and/or:

```text
Processing time per audio minute
```

Example:

```text
Average processing speed: 0.4x real-time

10-minute audio:
~4 minutes processing time
```

---

# 22. Privacy and Data Handling

Production-call audio is confidential.

Requirements:

- Do not upload production audio to unapproved public services.
- Clearly document external API usage.
- Explain where audio is processed.
- Explain whether audio leaves AutoAce-controlled infrastructure.

If a paid API is used, document:

- Provider
- Model
- Pricing assumptions
- Data-retention policy
- Whether audio leaves AutoAce infrastructure

---

# 23. Machine Learning Validation

Only three labeled production calls are provided.

Because the dataset is small, overfitting and data leakage are major risks.

Recommended validation approaches:

```text
Stratified cross-validation
```

```text
Leave-one-call-out validation
```

```text
Grouped validation
```

If multiple samples belong to the same call or caller, keep them in the same group during validation.

Avoid leakage involving:

- Duplicate audio
- Same caller
- Same production call
- Preprocessing artifacts
- Near-duplicate clips

---

# 24. Recommended Experimental Process

A practical experimental workflow is:

```text
Baseline
   ↓
Second Model
   ↓
Hybrid Approach
   ↓
Validation
   ↓
Comparison
   ↓
Confidence Calibration
   ↓
Final Production Model
```

At least two materially different approaches should be compared.

Example:

## Experiment A — Audio Foundation Model

```text
Audio
 ↓
Foundation Model
 ↓
Classification
```

## Experiment B — Acoustic Features

```text
Audio
 ↓
librosa / DSP
 ↓
Feature Vector
 ↓
Lightweight Classifier
```

## Experiment C — Hybrid

```text
Audio
 ├── Acoustic Features
 ├── Speech / Emotion Model
 └── Noise Detection
           ↓
      Ensemble Logic
           ↓
       Final Output
```

---

# 25. Required Validation Metrics

Validation results should include:

- Accuracy
- Macro F1
- Per-class performance where possible
- Confusion matrix

### Primary Emotional-Tone Metrics

Focus particularly on:

```text
Accuracy
Macro F1
```

Macro F1 is important because the emotional-tone classes may not be evenly distributed.

---

# 26. Evaluation Criteria

The technical trial is weighted approximately as follows:

| Category | Weight |
|---|---:|
| Hidden-set performance | **45%** |
| Cost efficiency | **15%** |
| Technical rigor | **15%** |
| Production practicality | **10%** |
| Hosted dashboard / upload experience | **10%** |
| Communication | **5%** |

## Priority Implication

Engineering effort should generally be prioritized as:

```text
Model Accuracy
      ↓
Correct Output Schema
      ↓
Batch Processing
      ↓
Cost Compliance
      ↓
Validation
      ↓
Hosted Dashboard
      ↓
Documentation
      ↓
UI Polish
```

The dashboard should be clean and reliable, but model quality is significantly more important than elaborate UI design.

---

# 27. Expected Deliverables

The final submission should include all of the following.

## 1. Hosted Dashboard

A web-accessible application with working credentials.

---

## 2. Runnable Implementation

Repository containing:

- Source code
- Setup instructions
- Environment requirements
- Deployment instructions
- Execution instructions

---

## 3. Batch Upload Workflow

Supports:

- ZIP / folder upload
- Manifest parsing
- Validation
- Progress
- Error handling
- Results

---

## 4. Predictions

Generate predictions for the supplied production calls using the exact required schema.

---

## 5. Technical Memo

Explain:

- Approaches tested
- Experiments
- Final architecture
- Model selection
- Why the final approach was selected
- Tradeoffs

---

## 6. Validation Results

Include:

- Accuracy
- Macro F1
- Per-class performance
- Confusion matrix

---

## 7. Cost Analysis

Include:

```text
Estimated $ / audio minute
```

and all underlying assumptions.

---

## 8. Latency Analysis

Include:

- Time per audio minute

or:

- Time per clip

---

## 9. Failure Modes and Next Steps

Discuss:

- Expected failure scenarios
- Model limitations
- Ambiguous emotional tone
- Low-level noise
- Poor audio
- Overlap
- Edge cases
- Future accuracy improvements

---

# 28. Suggested Repository Structure

```text
autoace-ai/
│
├── frontend/
│   ├── app/
│   ├── components/
│   ├── services/
│   └── types/
│
├── backend/
│   ├── api/
│   ├── audio/
│   ├── classifiers/
│   ├── features/
│   ├── models/
│   ├── batch/
│   ├── validation/
│   └── exports/
│
├── experiments/
│   ├── baseline/
│   ├── acoustic/
│   ├── foundation-model/
│   └── hybrid/
│
├── tests/
│
├── docs/
│   ├── technical-memo.md
│   ├── validation-results.md
│   ├── cost-analysis.md
│   ├── latency-analysis.md
│   └── limitations.md
│
├── requirements.txt
├── docker-compose.yml
├── README.md
└── .env.example
```

---

# 29. Suggested API Endpoints

Example backend API:

```text
POST /auth/login

POST /batches

POST /batches/{id}/upload

POST /batches/{id}/process

GET /batches/{id}

GET /batches/{id}/results

GET /batches/{id}/export.csv

GET /batches/{id}/export.json
```

Optional:

```text
GET /health
```

---

# 30. MVP Dashboard UI

## Login

```text
AUTOACE AI

Email
Password

[ Sign In ]
```

---

## Upload

```text
New Evaluation

Drag ZIP or folder here

evaluation_batch.zip

30 audio files detected
1 manifest found

[ Run Analysis ]
```

---

## Processing

```text
Evaluation Batch #001

24 / 30 processed

████████████████░░░░ 80%

Processing call_025.wav
```

---

## Results

```text
Evaluation Batch #001

30 / 30 Completed

Filename       Emotion      Noise          Quality       Confidence
call_001.wav   Frustrated   Office chatter Clear         82%
call_002.wav   Neutral      None           Clear         94%
call_003.wav   Upset        Road noise     Impaired      78%

[ Download CSV ]

[ Download JSON ]
```

---

# 31. Definition of Done

## Application

- [ ] Hosted URL works
- [ ] Evaluator can log in
- [ ] Dashboard is browser-accessible
- [ ] Deployment remains available during evaluation

## Upload

- [ ] ZIP upload works
- [ ] Folder upload works if supported by browser implementation
- [ ] Multiple audio files are accepted
- [ ] CSV manifest is parsed

## Validation

- [ ] Missing files are detected
- [ ] Unmatched files are detected
- [ ] Unsupported files are detected
- [ ] Invalid files do not crash the entire batch

## Processing

- [ ] Batch processing works
- [ ] Progress is visible
- [ ] Per-file status is visible
- [ ] Errors identify the affected filename

## Predictions

- [ ] `emotional_tone`
- [ ] `emotional_intensity`
- [ ] `background_noise_present`
- [ ] `background_noise_type`
- [ ] `background_noise_severity`
- [ ] `audio_quality`
- [ ] `speaker_overlap_present`
- [ ] `long_silence_present`
- [ ] `confidence`

## Schema

- [ ] Enum values exactly match specification
- [ ] Boolean fields return actual booleans
- [ ] Confidence is between 0 and 1
- [ ] Background-noise type is empty when no noise exists

## Results

- [ ] Results table works
- [ ] Original filename is retained
- [ ] CSV export works
- [ ] JSON export works

## Cost

- [ ] Inference is ≤ $0.003/audio minute
- [ ] Cost assumptions are documented

## Latency

- [ ] Processing latency is measured
- [ ] Runtime per clip or audio minute is documented

## ML / Validation

- [ ] Baseline approach implemented
- [ ] At least one materially different approach tested
- [ ] Data leakage prevention documented
- [ ] Accuracy calculated
- [ ] Macro F1 calculated
- [ ] Confusion matrix generated
- [ ] Per-class metrics included where possible
- [ ] Confidence strategy documented

## Documentation

- [ ] README
- [ ] Setup instructions
- [ ] Execution instructions
- [ ] Deployment instructions
- [ ] Technical memo
- [ ] Validation report
- [ ] Cost analysis
- [ ] Latency analysis
- [ ] Privacy / external API disclosure
- [ ] Failure modes
- [ ] Limitations
- [ ] Next steps

---

# 32. Recommended Development Priority

Given the evaluation weighting, use this order:

### Phase 1 — Understand Data

1. Inspect the three labeled production calls.
2. Understand the supplied labels.
3. Normalize audio formats.
4. Identify obvious differences between emotional and acoustic classes.

### Phase 2 — Baseline

1. Implement preprocessing.
2. Implement basic acoustic features.
3. Build initial emotion classifier.
4. Build basic noise detection.
5. Generate required JSON.

### Phase 3 — Improved Model

Evaluate a second approach using an audio foundation / speech-emotion model.

### Phase 4 — Hybrid / Ensemble

Combine the strongest components if this improves validation.

### Phase 5 — Evaluation

Generate:

- Accuracy
- Macro F1
- Per-class metrics
- Confusion matrix

### Phase 6 — Production Pipeline

Implement:

- Batch processing
- Validation
- Error handling
- Result persistence
- CSV / JSON exports

### Phase 7 — Dashboard

Implement:

- Login
- Upload
- Processing progress
- Results
- Download

### Phase 8 — Final Analysis

Measure:

- Cost per minute
- Processing time
- Failure cases

### Phase 9 — Documentation

Complete:

- README
- Technical memo
- Cost report
- Latency report
- Validation report
- Limitations
- Next steps

---

# 33. Final Success Criteria

A successful implementation is not only a machine-learning demo.

It should be:

```text
Hosted
+
Testable
+
Batch-capable
+
Accurate
+
Cost-efficient
+
Reproducible
+
Privacy-conscious
+
Production-oriented
```

The evaluator should be able to:

```text
Open URL
   ↓
Login
   ↓
Upload hidden evaluation batch
   ↓
Process unseen audio
   ↓
Review structured predictions
   ↓
Download results
```

while the system:

```text
Remains below $0.003 per audio minute
```

and provides a credible path toward production integration.
