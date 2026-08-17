# Privacy and external API disclosure

## Production audio

Production-call audio is confidential.

## Where audio is processed

On the host running the FastAPI worker (Docker `backend` container or local Python). Files land in `DATA_DIR` (`data/uploads`, `data/work`). They are not sent to third-party HTTP APIs.

## External APIs

| Provider | Used for audio? | Notes |
|---|---|---|
| OpenAI / Gemini / AssemblyAI / similar | **No** | Not integrated |
| Hugging Face Hub | Only if `ENABLE_FOUNDATION_MODELS=1` | Weight download to local disk; inference is local |
| Torch Hub / torchaudio | Only if foundation models enabled | Local weights |
| Hugging Face Hub (`faster-whisper` model repo) | Only if `ENABLE_TRANSCRIPTION=1` | Quantized model weight download to local disk; transcription runs locally, transcript never leaves the host |
| Ollama (local daemon) | Only if `ENABLE_OLLAMA=1` | Local HTTP only. Docker Compose runs `ollama/ollama` on the compose network (`http://ollama:11434`, default model `llama3.2:1b`); host runs use `127.0.0.1:11434`. Transcript + acoustic summary stay on-host; no cloud LLM |

## Data retention (trial default)

- Uploaded batches remain on local disk until you delete `data/uploads`.
- SQLite index: `data/batches.db`.
- No cloud object store is configured.

## Whether audio leaves AutoAce-controlled infrastructure

In this local-Docker phase: **no**, unless you later host the VM with a vendor that can access the disk. Do not enable public model APIs.

If you later enable foundation weight download, only **model files** are fetched, not customer audio.
