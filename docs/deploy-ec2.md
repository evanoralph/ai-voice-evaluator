# Deploy AutoAce on AWS EC2

Single-instance Docker Compose deploy: frontend + backend + optional Ollama. Call audio stays on the EC2 EBS volume (`DATA_DIR`); do not send audio to third-party APIs.

## Architecture

```text
Internet → :443 Caddy (TLS) → 127.0.0.1:3000 frontend → /api → backend:8000
                                                      ↘ ollama:11434 (optional)
Backend data: ./data on EBS (uploads, SQLite)
```

Use the production override so backend `8000` and Ollama `11434` are **not** published on the host.

## Instance sizing

| Workload | Instance | Disk |
|---|---|---|
| Trial demo: hybrid DSP + optional whisper (`ENABLE_OLLAMA=0`, foundation off) | **t3.medium** (2 vCPU, 4 GB) | 30 GB gp3 |
| Foundation models and/or Ollama `llama3.2:1b` | **t3.large** (2 vCPU, 8 GB) | 50–80 GB gp3 |

Prefer **x86_64** (`t3.*`). AMI: **Ubuntu 24.04 LTS** (steps below) or Amazon Linux 2023. Optional Elastic IP for stable DNS.

## Security group

| Direction | Port | Source |
|---|---|---|
| Inbound | 22 | Your IP only |
| Inbound | 80 | `0.0.0.0/0` (HTTP → ACME / redirect) |
| Inbound | 443 | `0.0.0.0/0` |
| Inbound | 8000, 11434 | **Do not open** |

## 1. Launch EC2

1. Create a key pair and the security group above.
2. Launch Ubuntu 24.04, attach enough gp3 root (or data) volume.
3. Associate an Elastic IP (recommended).
4. Point your domain’s **A** record at that IP.

## 2–6. Automated setup script (recommended)

After the instance is up and DNS points at it, run [deploy/ec2-setup.sh](../deploy/ec2-setup.sh) on the host. It covers bootstrap → clone → `.env` → Compose → Caddy → verify, with `deploy_ec2_*` logs on every step.

```bash
# From a fresh Ubuntu host (clone first, or pass --repo-url):
git clone <your-repo-url> /opt/autoace
cd /opt/autoace
chmod +x deploy/ec2-setup.sh

# Full path (Docker + .env + stack + Caddy + health checks)
./deploy/ec2-setup.sh all \
  --domain your.domain \
  --evaluator-password 'your-strong-secret'

# Or one phase at a time:
./deploy/ec2-setup.sh bootstrap
./deploy/ec2-setup.sh env --domain your.domain --evaluator-password '…'
./deploy/ec2-setup.sh up
./deploy/ec2-setup.sh caddy --domain your.domain
./deploy/ec2-setup.sh verify --domain your.domain
```

Typical flow after you have the repo on the host:

```bash
sudo mkdir -p /opt && sudo chown "$USER:$USER" /opt
git clone <your-repo-url> /opt/autoace
cd /opt/autoace
./deploy/ec2-setup.sh all --domain your.domain --evaluator-password '…'
```

Amazon Linux 2023 is supported in the script (user `ec2-user`). After `bootstrap`, re-login (or `newgrp docker`) so the docker group applies.

Manual steps below remain if you prefer not to use the script.

### Manual: Bootstrap the host

```bash
echo "deploy_ec2_bootstrap_start"
sudo apt update && sudo apt install -y docker.io docker-compose-v2 git curl
sudo usermod -aG docker ubuntu
# Log out and back in so the docker group applies, then:
sudo mkdir -p /opt/autoace
sudo chown ubuntu:ubuntu /opt/autoace
cd /opt
git clone <your-repo-url> autoace
cd /opt/autoace
echo "deploy_ec2_bootstrap_done"
```

On Amazon Linux 2023, install Docker + the Compose plugin per AWS docs, then use user `ec2-user` instead of `ubuntu`.

### Manual: Production `.env`

```bash
cp .env.example .env
# Edit .env — never commit it
```

Set at least:

| Variable | Production value |
|---|---|
| `EVALUATOR_PASSWORD` | Strong secret |
| `SESSION_SECRET` | Long random string |
| `CORS_ORIGINS` | `https://your.domain` (must match the public site) |
| `ENABLE_FOUNDATION_MODELS` | `0` unless on t3.large+ |
| `ENABLE_OLLAMA` | `0` until Ollama is healthy; then `1` if desired |
| `ENABLE_TRANSCRIPTION` | As needed (`faster-whisper` is in the image) |

Upload `.env` via `scp` if you prefer not to edit on the host:

```bash
scp -i your.pem .env ubuntu@<elastic-ip>:/opt/autoace/.env
```

### Manual: Start the stack (prod override)

```bash
cd /opt/autoace
echo "deploy_ec2_compose_up_start"
docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d --build
echo "deploy_ec2_compose_up_done"
docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml ps
```

First boot with Ollama pulls `OLLAMA_MODEL` (default `llama3.2:1b`) into the `ollama_models` volume — several minutes and GB of disk.

### Manual: HTTPS with Caddy

```bash
echo "deploy_ec2_caddy_install_start"
sudo apt install -y caddy
sudo cp /opt/autoace/deploy/Caddyfile /etc/caddy/Caddyfile
# Replace your.domain.example with your real domain
sudo nano /etc/caddy/Caddyfile
sudo systemctl enable --now caddy
sudo systemctl reload caddy
echo "deploy_ec2_caddy_install_done"
```

Caddyfile proxies to `127.0.0.1:3000` (see [deploy/Caddyfile](../deploy/Caddyfile)).

### Manual: Verify

Backend is **not** on the host network in prod. Check via the frontend proxy or `docker compose exec`:

```bash
echo "deploy_ec2_verify_start"
# Via loopback frontend → /api rewrite → backend
curl -sS http://127.0.0.1:3000/api/health
# Inside the backend container
docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml exec backend \
  python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health').read().decode())"
# Public HTTPS (after DNS + Caddy)
curl -sS https://your.domain/
curl -sS https://your.domain/api/health
echo "deploy_ec2_verify_done"
```

Login with `EVALUATOR_EMAIL` / `EVALUATOR_PASSWORD` from `.env`.

## Auto-deploy (push to `main`)

On every push to `main`, [`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml) SSHs into the instance, runs `deploy/ec2-setup.sh redeploy` (`git fetch` + `reset --hard origin/main` + Compose `up -d --build`), then verifies health. `.env`, `data/`, Caddy, and Ollama volumes are left alone.

### One-time GitHub secrets

In the repo: **Settings → Secrets and variables → Actions**:

| Secret | Example |
|---|---|
| `EC2_HOST` | Elastic IP or `ec2-….compute.amazonaws.com` |
| `EC2_USER` | `ubuntu` (or `ec2-user` on Amazon Linux) |
| `EC2_SSH_KEY` | Full private key PEM for SSH (prefer a **dedicated deploy key**, not a key committed to the repo) |
| `EC2_DOMAIN` | Optional public hostname for HTTPS verify after deploy |

### One-time EC2 checks

1. `/opt/autoace` is a git clone of this repo and can reach `origin` (`git fetch` works — deploy key or HTTPS token if the repo is private).
2. Security group: GitHub Actions uses changing IPs. For this trial, allow **inbound TCP 22** with **key-only** auth (do not open `8000` / `11434`). Tighten later with a bastion or self-hosted runner if needed.
3. Confirm manual redeploy once: `cd /opt/autoace && bash deploy/ec2-setup.sh redeploy`

### After secrets are set

Push (or merge) to `main`, then open **Actions → Deploy EC2**. On the host, `docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml ps` should show rebuilt containers. Logs are prefixed `deploy_gha_*` (workflow) and `deploy_ec2_*` (script).

## Ops / privacy

- Uploads and SQLite live under `/opt/autoace/data` on EBS — survive reboot; snapshot EBS for backup.
- Rotate `EVALUATOR_PASSWORD` and `SESSION_SECRET` after sharing with evaluators.
- Optional CloudWatch: disk and CPU alarms so model pulls do not fill the volume.
- Cost: roughly **$30–70/mo** for t3.medium–large + EBS in typical regions; **$0** per-audio-minute API cost (local inference). See [cost-analysis.md](cost-analysis.md) and [privacy.md](privacy.md).

## Local vs prod compose

| | Local | EC2 prod |
|---|---|---|
| Command | `docker compose up --build` | `docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d --build` |
| Frontend | `0.0.0.0:3000` | `127.0.0.1:3000` only |
| Backend / Ollama host ports | Published for debug | Not published |
