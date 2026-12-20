#!/usr/bin/env bash
set -euo pipefail

# Run on an Ubuntu 24.04 Ampere A1 VM after uploading this repository.
if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "Expected Oracle Ampere A1 (aarch64); got $(uname -m)" >&2
  exit 1
fi

cd "$(dirname "$0")/.."
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io
fi
sudo systemctl enable --now docker

secret_dir="$HOME/.config/smart-ticket-triage"
mkdir -p "$secret_dir"
chmod 700 "$secret_dir"
env_file="$secret_dir/app.env"
password_file="$secret_dir/admin-password"

if [[ ! -f "$env_file" ]]; then
  umask 077
  admin_password="$(openssl rand -hex 24)"
  inbound_key="$(openssl rand -hex 32)"
  printf '%s\n' "ADMIN_PASSWORD=$admin_password" "INBOUND_API_KEY=$inbound_key" \
    'AUTH_COOKIE_SECURE=false' 'ACTIVE_MODEL_PATH=Qwen/Qwen3-0.6B' \
    'DB_PATH=/var/data/triage.db' 'CONTINUAL_DIR=/var/data/continual' \
    'HF_HOME=/var/data/huggingface' > "$env_file"
  printf '%s\n' "$admin_password" > "$password_file"
  chmod 600 "$env_file" "$password_file"
fi

sudo docker build -t smart-ticket-triage:latest .
sudo docker volume create smart-ticket-triage-data >/dev/null
if sudo docker container inspect smart-ticket-triage >/dev/null 2>&1; then
  sudo docker rm -f smart-ticket-triage >/dev/null
fi
sudo docker run -d \
  --name smart-ticket-triage \
  --restart unless-stopped \
  --env-file "$env_file" \
  -p 127.0.0.1:8000:10000 \
  -v smart-ticket-triage-data:/var/data \
  smart-ticket-triage:latest >/dev/null

echo "App container started. First model download can take several minutes."
echo "Check: sudo docker logs -f smart-ticket-triage"
echo "Read admin password on this VM: cat '$password_file'"
echo "Connect from your PC with an SSH tunnel to 127.0.0.1:8000."
