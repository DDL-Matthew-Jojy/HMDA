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

# The Analyst page sends questions to the hmda-analyst Agent, which traces them
# in its own Performance tab. This App answers only when the agent cannot be
# reached, and those answers are traced here, in the named experiment v1 used.
# A deployment that pins an experiment opts out of Domino's agent routing, which
# is correct: this App is not the Agent and should not report as one.
export HMDA_TRACE_EXPERIMENT="${HMDA_TRACE_EXPERIMENT:-HMDA Analyst Agent}"

# The analyst answers in this container, which is what produces the full trace:
# hmda_analyst_request, each llm_tool_selection, the tool that ran, and
# answer_synthesis. The analyst is also deployed as a Model API
# (hmda-analyst-api, 6b20a8120822e667684f7e73) and the app can forward to it by
# setting HMDA_ANALYST_API_ID, but that container cannot reach the tracking
# server, so a forwarded question traces as one opaque span instead of the tree.
# Set it to demonstrate the separate deployment; leave it unset for the traces.

# No HMDA_ANALYST_AGENT_URL. This cluster serves no app-to-app route:
# /apps-internal/<id> is 404 for every deployment, there is no in-cluster DNS,
# and the SDK has no agent invocation API. The Analyst tab loads the agent's
# own page instead, so questions asked there run in the agent. The contextual
# analyst answers here and traces to the experiment above.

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
echo "Traces: experiment \"$HMDA_TRACE_EXPERIMENT\" (agent answers trace in the agent)"
exec "$PYTHON" -m uvicorn backend.main:app --host 0.0.0.0 --port "$APP_LISTEN_PORT"
