#!/usr/bin/env bash
# Launch script for the HMDA analyst agent, deployed as a Domino Agent.
# Domino Agents share the Apps hosting model, so this serves HTTP on 8888.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -d .venv/bin ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
PYTHON="${HMDA_PYTHON:-python}"

# This Agent's own id. app.sh exports the same value, so the analyst reports
# one trace stream whether it is reached through the App or through this
# deployment's chat page. domino.agents' is_agent() reads exactly these two
# variables, and Domino does not set them.
export DOMINO_AGENT_IS_PROD="${DOMINO_AGENT_IS_PROD:-true}"
export DOMINO_APP_ID="${DOMINO_APP_ID:-6b2065c879c7ab7dd8acc206}"

PORT_TO_BIND="${PORT:-8888}"
[[ "$PORT_TO_BIND" =~ ^[0-9]+$ ]] && (( PORT_TO_BIND > 0 && PORT_TO_BIND < 65536 )) \
  || { echo 'PORT must be 1-65535'; exit 1; }

"$PYTHON" -c 'import fastapi, uvicorn' \
  || { echo 'Install backend/requirements.txt in the Agent environment.'; exit 1; }

# The agent answers only from published reports. Failing here beats deploying an
# agent that starts cleanly and then cannot read a single piece of evidence.
"$PYTHON" -c 'from backend.reports_v2 import Reports; assert Reports().comparison' \
  || { echo 'Published reports unavailable. Mount the HMDA-Loan-Analysis Dataset on this Agent.'; exit 1; }

echo "Starting HMDA analyst agent on 0.0.0.0:$PORT_TO_BIND"
echo "Traces: agent_experiment_$DOMINO_APP_ID"
echo "Provider: $("$PYTHON" -c 'from backend.llm_provider import provider_status; print(provider_status()["provider_label"])')"
exec "$PYTHON" -m uvicorn backend.agent_service:app --host 0.0.0.0 --port "$PORT_TO_BIND"
