# AutoAce AI — Voice Tone & Background Noise Trial

Local Docker implementation of the AutoAce technical trial: analyze call audio, return the required JSON schema, and expose a batch dashboard.

Production-call audio is confidential. It is processed only on the machine running this stack. No public ML APIs are used.

## Quick start (Docker)

```bash
cp .env.example .env
docker compose up --build
```

First boot also starts an **Ollama** service and pulls the small model in `OLLAMA_MODEL` (default `llama3.2:1b`) into a Docker volume. Hybrid analysis still ignores it until you set `ENABLE_OLLAMA=1` in `.env`.

- Dashboard: http://localhost:3000
- API: http://localhost:8000/health
- Ollama (optional debug): http://localhost:11434
- Login: `EVALUATOR_EMAIL` / `EVALUATOR_PASSWORD` from `.env`  
  Defaults: `evaluator@autoace.local` / `changeme`

## Local Python (without Docker)

Requires FFmpeg on PATH (recommended) and Python 3.11+.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.
export DATA_DIR=../data
python -m autoace.scripts.generate_demo
python -m autoace.scripts.inspect_data
python -m autoace.scripts.evaluate --data ../data/demo --approach hybrid
uvicorn autoace.api.main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

## Labeled production calls

Place files in `data/labeled/` (gitignored):

```text
data/labeled/
├── labels.csv
└── *.wav / *.mp3 / ...
```

Then:

```bash
PYTHONPATH=backend python -m autoace.scripts.inspect_data
PYTHONPATH=backend python -m autoace.scripts.evaluate --data data/labeled --approach hybrid --out docs/validation-raw.json
```

## Batch upload

Upload a ZIP or folder containing audio files plus `labels.csv` with columns `name,result_json`. Hidden evaluation sets may leave `result_json` empty. Invalid files are reported and skipped; the rest of the batch continues.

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

Optional heavy models (still local, still no audio upload):

```text
ENABLE_FOUNDATION_MODELS=1
```

Requires extra packages (`torch`, `transformers`, `torchaudio`) and cached weights under `HF_HOME`.

## Tests

```bash
PYTHONPATH=backend pytest -q
```

## Deploy (AWS EC2 / VPS)

Recommended: one EC2 (or any VPS) running the existing Compose stack behind Caddy HTTPS. Use the prod override so backend/Ollama ports stay private.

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
