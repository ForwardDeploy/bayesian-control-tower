#!/usr/bin/env bash
# Build the image, run it on the bundled synthetic traces, and run the end-to-end tests against it.
set -euo pipefail
cd "$(dirname "$0")/.."

image=bayesian-control-tower:e2e
name="bct-e2e-$$"
port=$(uv run python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
url="http://127.0.0.1:$port"
token=$(uv run python -c 'import secrets; print(secrets.token_hex(32))')

docker build -t "$image" .
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$name" -p "127.0.0.1:$port:8000" -e PUBLIC_URL="$url" -e AUTH_TOKENS="$token" \
  -v "$PWD/examples/synthetic:/data:ro" "$image" >/dev/null

for _ in $(seq 60); do
  if curl -fsS "$url/.well-known/agent-card.json" >/dev/null 2>&1; then
    BCT_E2E_URL="$url" BCT_E2E_TOKEN="$token" uv run pytest --no-cov tests/test_e2e.py
    exit
  fi
  [ "$(docker inspect -f '{{.State.Running}}' "$name")" = true ] || break
  sleep 1
done
echo "The container did not become ready. Its log:" >&2
docker logs "$name" >&2
exit 1
