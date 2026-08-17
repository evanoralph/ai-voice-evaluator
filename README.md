# AutoAce AI — Voice Tone & Background Noise Trial

Analyze call recordings and return a fixed JSON schema: customer emotional tone, intensity, background noise, audio quality, speaker overlap, long silence, and confidence. A batch dashboard is included for upload, processing, and review.

Production-call audio is confidential. It is processed only on the machine running this stack. No public ML APIs are used.

## What it does

Upload a ZIP (or folder) of call audio plus `labels.csv`. The pipeline:

1. Normalizes audio to 16 kHz mono (FFmpeg / soundfile)
2. Extracts acoustic features (RMS, SNR, pitch, spectral stats, pauses)
3. Optionally transcribes locally (`faster-whisper`) and scores text sentiment
4. Optionally asks a local Ollama LLM for a second opinion
5. Fuses signals (hybrid, default) into the required schema
6. Shows results in the dashboard and exports JSON

Hidden evaluation sets may leave `result_json` empty. Invalid files are reported and skipped; the rest of the batch continues.

Required output (one object per clip):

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

`emotional_tone` is one of: `neutral`, `satisfied`, `frustrated`, `upset`, `distressed`.

Constraints this trial is built around:

- Inference cost ≤ **$0.003 per audio minute**
- Works on unseen / hidden evaluation audio
- Reproducible batch processing
- Audio never leaves the host

## Stack

Everything runs on one host (laptop or a single EC2/VPS). Audio stays on disk.

| Layer | Choice | Role |
|---|---|---|
| Frontend | Next.js 14, React 18, TypeScript, Tailwind | Login, batch upload, progress, results |
| API | FastAPI (Python 3.11), Uvicorn, Pydantic | Auth, batch jobs, schema-enforced JSON |
| Storage | SQLite + local files under `DATA_DIR` | Batches, uploads, exports |
| Audio DSP | NumPy, SciPy, librosa, soundfile, FFmpeg | Acoustic features (tone, noise, quality, silence) |
| Transcription (optional) | `faster-whisper` (`tiny.en`) + VADER | Local STT + text sentiment |
| Foundation models (optional) | Hugging Face HuBERT SER + YAMNet | Local SER / event detection |
| LLM (optional) | Ollama `llama3.2:1b` | Local transcript + acoustic summary |
| Runtime | Docker Compose | Backend, frontend, Ollama |
| Prod edge | Caddy (HTTPS) on AWS EC2 | TLS reverse proxy; backend/Ollama stay private |

Default production path is **hybrid**: DSP + optional local transcription / Ollama. Hugging Face and Ollama only download **model weights**; customer audio is never uploaded.

```text
Browser → Next.js :3000 → FastAPI :8000
                         ↘ Ollama :11434 (optional, same Compose network)
                         ↘ ./data (uploads, SQLite) on local disk / EBS
```

## Prerequisites

**Docker (recommended)**

- Docker Desktop (macOS/Windows) or Docker Engine + Compose plugin (Linux)
- ~4 GB RAM for the default hybrid path; 8 GB if Ollama / foundation models are on

**Local Python (without Docker)**

- Python 3.11+
- Node.js 20+
- FFmpeg on `PATH`
- Optional: [Ollama](https://ollama.com) if you set `ENABLE_OLLAMA=1`

## Install (Docker)

```bash
git clone <your-repo-url> voice-ai
cd voice-ai
cp .env.example .env
docker compose up --build
```

First boot starts **Ollama** and pulls `OLLAMA_MODEL` (default `llama3.2:1b`) into a Docker volume. That can take several minutes. Hybrid still ignores Ollama until `ENABLE_OLLAMA=1` in `.env` (already `1` in `.env.example`).

| Service | URL |
|---|---|
| Dashboard | http://localhost:3000 |
| API health | http://localhost:8000/health |
| Ollama (debug) | http://localhost:11434 |

Login: `EVALUATOR_EMAIL` / `EVALUATOR_PASSWORD` from `.env`  
Defaults: `evaluator@autoace.local` / `changeme`

Stop with `Ctrl+C` or `docker compose down`. Data under `./data` is kept.

### Useful env flags

Copy `.env.example` and change at least `EVALUATOR_PASSWORD` and `SESSION_SECRET` before sharing.

| Variable | Default | Notes |
|---|---|---|
| `ENABLE_TRANSCRIPTION` | `1` | Local `faster-whisper`; keep on for real calls |
| `ENABLE_OLLAMA` | `1` | Local LLM; needs the Compose `ollama` service |
| `ENABLE_FOUNDATION_MODELS` | `1` | HuBERT/YAMNet; extra RAM; still fully local |
| `OLLAMA_MODEL` | `llama3.2:1b` | Pulled on first Compose boot |
| `WHISPER_MODEL` | `tiny.en` | Small CPU model |

Set a flag to `0` to disable that branch; hybrid falls back to DSP (and lexicon/VADER if transcription is off).

## Install (local Python, without Docker)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=.
export DATA_DIR=../data
python -m autoace.scripts.generate_demo
python -m autoace.scripts.inspect_data
python -m autoace.scripts.evaluate --data ../data/demo --approach hybrid
uvicorn autoace.api.main:app --reload --port 8000
```

Frontend (second terminal):

```bash
cd frontend
npm install
npm run dev
```

Dashboard: http://localhost:3000 — API: http://localhost:8000

If `ENABLE_OLLAMA=1`, install Ollama on the host and run `ollama pull llama3.2:1b`. The backend talks to `OLLAMA_BASE_URL` (default `http://127.0.0.1:11434`).

Optional heavy models (`ENABLE_FOUNDATION_MODELS=1`) need extra packages (`torch`, `transformers`, `torchaudio`) and cached weights under `HF_HOME`. They are not in `requirements.txt` by default.

## Labeled production calls

Place files in `data/labeled/` (gitignored):

```text
data/labeled/
├── labels.csv
└── *.wav / *.mp3 / *.ogg / ...
```

Then:

```bash
PYTHONPATH=backend python -m autoace.scripts.inspect_data
PYTHONPATH=backend python -m autoace.scripts.evaluate --data data/labeled --approach hybrid --out docs/validation-raw.json
```

`labels.csv` columns: `name,result_json`. `name` must match the filename including extension.

## Approaches

| Name | Module | Description |
|---|---|---|
| acoustic | `experiments/acoustic` | DSP / rule baseline |
| foundation | `experiments/foundation-model` | Local SER/YAMNet if enabled, else spectral embedding (no network upload) |
| hybrid | `experiments/hybrid` | Default production fusion |

```bash
PYTHONPATH=backend python -m autoace.scripts.evaluate --data data/demo --approach acoustic
PYTHONPATH=backend python experiments/hybrid/evaluate.py --data data/demo --approach hybrid
```

## Tests

```bash
PYTHONPATH=backend pytest -q
```

## Estimated cost

Cap: **$0.003 per audio minute**. This stack stays under that because inference is local — **$0 API** (no OpenAI, Gemini, AssemblyAI, or Hugging Face Inference API).

### Per audio minute (inference)

| Path | Typical cost |
|---|---|
| DSP / hybrid (default) | **≈ $0.00003–$0.0003** |
| + local `faster-whisper` `tiny.en` | still **≈ $0.00003–$0.0002** |
| Public speech/emotion APIs | **$0** — not used |

Formula: `hourly_instance_price × (wall_minutes_per_audio_minute / 60)`.

Example: $0.05/hour CPU, 0.1× real-time (6 s of CPU per audio minute), full machine:

`0.05 × (0.1 / 60) ≈ $0.000083` — about **35× below** the cap.

Measured hybrid RTF on CPU is typically **0.02–0.14×** (see [latency-analysis.md](docs/latency-analysis.md)). Stay on CPU DSP/hybrid without large transformers to remain under $0.003. A pessimistic 2× real-time on a $0.10/hour box is ~$0.0033 — slightly over the cap.

### Monthly host (AWS Singapore `ap-southeast-1`, on-demand Linux)

| Workload | Instance | Compute | Disk (gp3) | Ballpark / month |
|---|---|---|---|---|
| Trial: hybrid + whisper, Ollama off | **t3.medium** (2 vCPU, 4 GB) | ~$39 | 30 GB ~$2.40 | **~$42–50** |
| Foundation models and/or Ollama `llama3.2:1b` | **t3.large** (2 vCPU, 8 GB) | ~$77 | 50–80 GB ~$4–6 | **~$80–90** |

Also budget: Elastic IP (free while attached), tiny egress for the dashboard, **$0** model API. Caddy and Ollama are free software.

A $12–24/month CPU VPS (non-AWS) is enough for the DSP/hybrid path and lands in the same **$0.00003–$0.0003 / audio minute** range.

Full breakdown: [docs/cost-analysis.md](docs/cost-analysis.md).

## Deploy (AWS EC2 / VPS)

One instance running Compose behind Caddy HTTPS. Use the prod override so backend/Ollama ports stay private.

```bash
# On the host (after clone into /opt/autoace):
./deploy/ec2-setup.sh all --domain your.domain --evaluator-password 'strong-secret'

# Or compose only:
docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d --build
```

Change `EVALUATOR_PASSWORD`, `SESSION_SECRET`, and `CORS_ORIGINS` on the host. Do not send audio to third-party APIs.

Full steps (instance size, security group, `.env`, Caddy, verify): [docs/deploy-ec2.md](docs/deploy-ec2.md).

## Documentation

- [Deploy on AWS EC2](docs/deploy-ec2.md)
- [Technical memo](docs/technical-memo.md)
- [Validation results](docs/validation-results.md)
- [Cost analysis](docs/cost-analysis.md)
- [Latency analysis](docs/latency-analysis.md)
- [Privacy](docs/privacy.md)
- [Limitations](docs/limitations.md)
- [Data](data/README.md)
