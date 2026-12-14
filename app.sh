#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -d .venv/bin ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
PYTHON="${HMDA_PYTHON:-python}"

# Published v2 artifacts, mounted from the Domino Dataset. Left unset on
# purpose: backend.reports_v2 probes the known Dataset mount points, which
# differ between an App and a Workspace. Set it to override.
# The registered LightGBM model served as a Domino Model API. The Classifier
# page calls this; there is no local model and no fallback.
export HMDA_MODEL_API_ID="${HMDA_MODEL_API_ID:-6b177804974c7f6cdf69e37a}"

# The analyst is the hmda-analyst Agent deployment; this App is its front end.
# Analyst calls therefore belong in the Agent's Performance tab, so this is the
# Agent's id, not the App's. domino.agents' init_tracing() pins
# `agent_experiment_<DOMINO_APP_ID>` only when is_agent() is true, and is_agent()
# reads exactly these two variables. Domino does not set them for us; without
# them every span is emitted against experiment 0, whose artifact location
# rejects it, so tracing looks enabled and records nothing.
export DOMINO_AGENT_IS_PROD="${DOMINO_AGENT_IS_PROD:-true}"
export DOMINO_APP_ID="${DOMINO_APP_ID:-6b2065c879c7ab7dd8acc206}"

APP_LISTEN_PORT="${PORT:-8888}"
[[ "$APP_LISTEN_PORT" =~ ^[0-9]+$ ]] && (( APP_LISTEN_PORT > 0 && APP_LISTEN_PORT < 65536 )) || { echo 'PORT must be 1-65535'; exit 1; }

for file in backend/main.py frontend/package.json; do
  [[ -f "$file" ]] || { echo "Missing application file: $file"; exit 1; }
done
"$PYTHON" -c 'import fastapi, uvicorn, requests' || { echo 'Install backend/requirements.txt in the App environment.'; exit 1; }

# Reports must be present; a missing endpoint degrades the Classifier only, so
# it is reported but does not block startup.
"$PYTHON" -m scripts.validate_app || { echo 'Report artifacts unavailable. Mount the HMDA-Loan-Analysis Dataset.'; exit 1; }

if [[ ! -f frontend/dist/index.html || "${HMDA_BUILD_FRONTEND:-0}" == 1 ]]; then
  command -v npm >/dev/null || { echo 'Node.js/npm required to build the frontend, or commit a built frontend/dist bundle.'; exit 1; }
  echo 'Building HMDA frontend'
  (cd frontend && npm ci --cache "${NPM_CONFIG_CACHE:-/tmp/hmda-npm-cache}" && npm run build)
fi

echo "Starting HMDA Mortgage Intelligence on 0.0.0.0:$APP_LISTEN_PORT"
echo "Reports: ${HMDA_REPORT_V2_DIR:-auto-detected from Dataset mounts}"
echo "Model API: ${HMDA_MODEL_API_ID:-unset}"
echo "Traces: agent_experiment_$DOMINO_APP_ID"
exec "$PYTHON" -m uvicorn backend.main:app --host 0.0.0.0 --port "$APP_LISTEN_PORT"
