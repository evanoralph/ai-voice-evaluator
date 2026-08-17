#!/usr/bin/env bash
# AutoAce EC2 / VPS setup — mirrors docs/deploy-ec2.md (steps 2–6).
# Run on the instance after launch (Ubuntu 24.04 or Amazon Linux 2023).
#
# Examples:
#   sudo -u ubuntu bash deploy/ec2-setup.sh all --domain example.com --repo-url https://github.com/you/voice-ai.git
#   bash deploy/ec2-setup.sh up          # compose only (repo already at /opt/autoace)
#   bash deploy/ec2-setup.sh redeploy    # git reset to origin/main + compose up
#   bash deploy/ec2-setup.sh verify --domain example.com
#
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/autoace}"
COMPOSE_FILES=(-f docker-compose.yml -f deploy/docker-compose.prod.yml)
DOMAIN=""
REPO_URL=""
EVALUATOR_PASSWORD=""
SKIP_BOOTSTRAP=0
PHASE="all"

usage() {
  cat <<'EOF'
Usage: deploy/ec2-setup.sh <phase> [options]

Phases:
  bootstrap   Install Docker, Compose plugin, git; prepare /opt/autoace
  clone       Clone REPO_URL into APP_DIR (if empty)
  env         Create .env from .env.example (prod defaults)
  up          docker compose prod up -d --build
  redeploy    git fetch + reset --hard origin/main, then up (keeps .env/data)
  caddy       Install Caddy, install Caddyfile for --domain
  verify      Health checks (loopback + optional HTTPS)
  all         bootstrap → clone → env → up → caddy → verify

Options:
  --domain DOMAIN         Public hostname (required for caddy / all HTTPS verify)
  --repo-url URL          Git remote to clone into APP_DIR
  --app-dir PATH          Install path (default: /opt/autoace)
  --evaluator-password P  Set EVALUATOR_PASSWORD in .env (else prompt / keep)
  --skip-bootstrap        With "all", skip package install
  -h, --help              Show this help

Logs are prefixed with deploy_ec2_* for easy grepping.
EOF
}

log() { echo "deploy_ec2_$*"; }

die() {
  log "error msg=$*"
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "missing command: $1"
}

detect_os() {
  if [[ -f /etc/os-release ]]; then
    # shellcheck source=/dev/null
    . /etc/os-release
    echo "${ID:-unknown}"
  else
    echo "unknown"
  fi
}

default_app_user() {
  local os_id
  os_id="$(detect_os)"
  case "$os_id" in
    amzn|amazon) echo "ec2-user" ;;
    *) echo "ubuntu" ;;
  esac
}

parse_args() {
  if [[ $# -lt 1 ]]; then
    usage
    exit 1
  fi
  PHASE="$1"
  shift

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --domain)
        DOMAIN="${2:-}"
        shift 2
        ;;
      --repo-url)
        REPO_URL="${2:-}"
        shift 2
        ;;
      --app-dir)
        APP_DIR="${2:-}"
        shift 2
        ;;
      --evaluator-password)
        EVALUATOR_PASSWORD="${2:-}"
        shift 2
        ;;
      --skip-bootstrap)
        SKIP_BOOTSTRAP=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "unknown option: $1"
        ;;
    esac
  done
}

phase_bootstrap() {
  log "bootstrap_start"
  local os_id app_user
  os_id="$(detect_os)"
  app_user="$(default_app_user)"
  log "bootstrap_os id=$os_id app_user=$app_user"

  case "$os_id" in
    ubuntu|debian)
      sudo apt-get update
      sudo apt-get install -y docker.io docker-compose-v2 git curl
      ;;
    amzn|amazon)
      sudo dnf install -y docker git curl
      # Compose plugin (Amazon Linux 2023)
      if ! docker compose version >/dev/null 2>&1; then
        log "bootstrap_compose_plugin_install"
        sudo mkdir -p /usr/local/lib/docker/cli-plugins
        sudo curl -fsSL \
          "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-$(uname -m)" \
          -o /usr/local/lib/docker/cli-plugins/docker-compose
        sudo chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
      fi
      sudo systemctl enable --now docker
      ;;
    *)
      die "unsupported OS id=$os_id (use Ubuntu 24.04 or Amazon Linux 2023)"
      ;;
  esac

  if id "$app_user" >/dev/null 2>&1; then
    sudo usermod -aG docker "$app_user" || true
    log "bootstrap_docker_group user=$app_user (re-login may be required)"
  fi

  sudo mkdir -p "$APP_DIR"
  if id "$app_user" >/dev/null 2>&1; then
    sudo chown "$app_user:$app_user" "$APP_DIR"
  fi

  log "bootstrap_done app_dir=$APP_DIR"
}

phase_clone() {
  log "clone_start app_dir=$APP_DIR"
  if [[ -f "$APP_DIR/docker-compose.yml" ]]; then
    log "clone_skip reason=already_present"
    return 0
  fi
  if [[ -z "$REPO_URL" ]]; then
    die "APP_DIR empty and --repo-url not set (clone or copy the repo into $APP_DIR first)"
  fi
  need_cmd git
  local parent
  parent="$(dirname "$APP_DIR")"
  sudo mkdir -p "$parent"
  if [[ -d "$APP_DIR/.git" ]]; then
    log "clone_pull"
    git -C "$APP_DIR" pull --ff-only
  else
    log "clone_git url=$REPO_URL"
    git clone "$REPO_URL" "$APP_DIR"
  fi
  log "clone_done"
}

ensure_in_app_dir() {
  if [[ ! -f "$APP_DIR/docker-compose.yml" ]]; then
    die "missing $APP_DIR/docker-compose.yml — run clone or set --app-dir"
  fi
  cd "$APP_DIR"
  log "workdir path=$PWD"
}

random_secret() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 32
  else
    head -c 32 /dev/urandom | xxd -p -c 64
  fi
}

set_env_kv() {
  local key="$1"
  local value="$2"
  local file="$3"
  if grep -q "^${key}=" "$file"; then
    # Escape sed specials in value lightly
    local escaped
    escaped="$(printf '%s' "$value" | sed -e 's/[\/&]/\\&/g')"
    sed -i.bak "s|^${key}=.*|${key}=${escaped}|" "$file"
    rm -f "${file}.bak"
  else
    printf '%s=%s\n' "$key" "$value" >>"$file"
  fi
}

phase_env() {
  log "env_start"
  ensure_in_app_dir

  if [[ ! -f .env.example ]]; then
    die "missing .env.example"
  fi

  if [[ -f .env ]]; then
    log "env_exists path=$APP_DIR/.env (keeping; applying prod keys if domain set)"
  else
    cp .env.example .env
    log "env_created from=.env.example"
  fi

  # Foundation stays off on small instances (torch not in image). Transcription + Ollama
  # match local hybrid quality; docs/deploy-ec2.md sizing: enable Ollama on t3.large+.
  set_env_kv "ENABLE_FOUNDATION_MODELS" "0" .env
  set_env_kv "ENABLE_TRANSCRIPTION" "1" .env
  # Keep ENABLE_OLLAMA as set in .env / .env.example unless operator already chose.
  if ! grep -qE '^ENABLE_OLLAMA=' .env; then
    set_env_kv "ENABLE_OLLAMA" "0" .env
  fi
  log "env_flags ENABLE_FOUNDATION_MODELS=$(grep -E '^ENABLE_FOUNDATION_MODELS=' .env | cut -d= -f2-) ENABLE_TRANSCRIPTION=$(grep -E '^ENABLE_TRANSCRIPTION=' .env | cut -d= -f2-) ENABLE_OLLAMA=$(grep -E '^ENABLE_OLLAMA=' .env | cut -d= -f2-)"

  if [[ -n "$DOMAIN" ]]; then
    set_env_kv "CORS_ORIGINS" "https://${DOMAIN}" .env
    log "env_cors CORS_ORIGINS=https://${DOMAIN}"
  else
    log "env_cors_skip reason=no_domain"
  fi

  if grep -qE '^SESSION_SECRET=(replace-with-a-long-random-string)?$' .env \
    || grep -q '^SESSION_SECRET=replace-with-a-long-random-string' .env; then
    local secret
    secret="$(random_secret)"
    set_env_kv "SESSION_SECRET" "$secret" .env
    log "env_session_secret rotated"
  else
    log "env_session_secret keep"
  fi

  if [[ -n "$EVALUATOR_PASSWORD" ]]; then
    set_env_kv "EVALUATOR_PASSWORD" "$EVALUATOR_PASSWORD" .env
    log "env_evaluator_password set_from_flag"
  elif grep -qE '^EVALUATOR_PASSWORD=changeme$' .env; then
    log "env_evaluator_password_warn still=changeme (set --evaluator-password or edit .env)"
  fi

  chmod 600 .env || true
  log "env_done"
}

compose_cmd() {
  docker compose "${COMPOSE_FILES[@]}" "$@"
}

phase_up() {
  log "compose_up_start"
  ensure_in_app_dir
  need_cmd docker

  if ! docker info >/dev/null 2>&1; then
    die "docker not usable (permission or daemon). Try: newgrp docker, or sudo, or re-login"
  fi

  if [[ ! -f .env ]]; then
    die "missing .env — run env phase first"
  fi
  if ! grep -qE '^CORS_ORIGINS=https?://' .env; then
    die "CORS_ORIGINS must be set in .env (e.g. https://your.domain)"
  fi

  compose_cmd up -d --build
  compose_cmd ps
  log "compose_up_done"
}

phase_redeploy() {
  log "redeploy_start"
  ensure_in_app_dir
  need_cmd git

  if [[ ! -d .git ]]; then
    die "not a git repo at $APP_DIR — clone first"
  fi

  local before after
  before="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  log "redeploy_git_before sha=$before"

  log "redeploy_git_fetch"
  git fetch origin
  log "redeploy_git_reset ref=origin/main"
  git reset --hard origin/main

  after="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  log "redeploy_git_after sha=$after"

  phase_up
  log "redeploy_done sha=$after"
}

phase_caddy() {
  log "caddy_install_start"
  if [[ -z "$DOMAIN" ]]; then
    die "caddy requires --domain"
  fi
  ensure_in_app_dir

  local os_id
  os_id="$(detect_os)"
  case "$os_id" in
    ubuntu|debian)
      sudo apt-get update
      sudo apt-get install -y caddy
      ;;
    amzn|amazon)
      # Official Caddy repo install for RHEL-like
      if ! command -v caddy >/dev/null 2>&1; then
        log "caddy_install_dnf"
        sudo dnf install -y 'dnf-command(copr)'
        sudo dnf copr enable -y @caddy/caddy
        sudo dnf install -y caddy
      fi
      ;;
    *)
      die "unsupported OS for caddy install: $os_id"
      ;;
  esac

  if [[ ! -f deploy/Caddyfile ]]; then
    die "missing deploy/Caddyfile"
  fi

  local tmp
  tmp="$(mktemp)"
  sed "s/your\\.domain\\.example/${DOMAIN}/g" deploy/Caddyfile >"$tmp"
  sudo cp "$tmp" /etc/caddy/Caddyfile
  rm -f "$tmp"
  log "caddy_config domain=$DOMAIN path=/etc/caddy/Caddyfile"

  sudo systemctl enable --now caddy
  sudo systemctl reload caddy
  log "caddy_install_done"
}

phase_verify() {
  log "verify_start"
  ensure_in_app_dir

  log "verify_loopback_frontend_api"
  if curl -fsS "http://127.0.0.1:3000/api/health"; then
    echo
    log "verify_loopback_ok"
  else
    log "verify_loopback_fail"
  fi

  log "verify_backend_container"
  if compose_cmd exec -T backend \
    python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health').read().decode())"; then
    log "verify_backend_ok"
  else
    log "verify_backend_fail"
  fi

  if [[ -n "$DOMAIN" ]]; then
    log "verify_https domain=$DOMAIN"
    curl -fsS "https://${DOMAIN}/" >/dev/null && log "verify_https_root_ok" || log "verify_https_root_fail"
    curl -fsS "https://${DOMAIN}/api/health" && echo && log "verify_https_api_ok" || log "verify_https_api_fail"
  else
    log "verify_https_skip reason=no_domain"
  fi

  log "verify_done"
}

run_all() {
  log "all_start"
  if [[ "$SKIP_BOOTSTRAP" -eq 0 ]]; then
    phase_bootstrap
  else
    log "bootstrap_skip"
  fi
  phase_clone
  phase_env
  phase_up
  if [[ -n "$DOMAIN" ]]; then
    phase_caddy
  else
    log "caddy_skip reason=no_domain"
  fi
  phase_verify
  log "all_done"
  log "next login with EVALUATOR_EMAIL / EVALUATOR_PASSWORD from $APP_DIR/.env"
}

main() {
  parse_args "$@"
  log "script_start phase=$PHASE app_dir=$APP_DIR domain=${DOMAIN:-none}"

  case "$PHASE" in
    bootstrap) phase_bootstrap ;;
    clone) phase_clone ;;
    env) phase_env ;;
    up) phase_up ;;
    redeploy) phase_redeploy ;;
    caddy) phase_caddy ;;
    verify) phase_verify ;;
    all) run_all ;;
    -h|--help|help)
      usage
      ;;
    *)
      die "unknown phase: $PHASE (see --help)"
      ;;
  esac

  log "script_done phase=$PHASE"
}

main "$@"
