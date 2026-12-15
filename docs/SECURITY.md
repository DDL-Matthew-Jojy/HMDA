# Security: what leaves the perimeter, who can see what, and what the audit trail shows

The second review comment was: "spell out what reaches OpenAI (aggregates only?),
who can access what, and what the audit trail shows."

This document answers those three questions against the code as it is written,
not against what would be convenient. Every claim below names the file that
backs it. Section 5 lists what is *not* covered, including a real provenance
weakness in how Jobs currently get their code.

---

## 1. What reaches an external LLM

### 1.1 Which paths involve an LLM at all

| Path | LLM involved? |
|---|---|
| Model API `hmda-denial-lightgbm` (the denial-risk scorer) | **No.** The scoring path is `pipeline/serving.py` → LightGBM. No text, no provider, no outbound call |
| Training, fairness, SHAP, the promotion gate | **No.** `pipeline/`, `jobs/` and `scripts/governance.py` make no LLM call |
| The analyst chat in the v1 web app (`backend/analyst.py`, `backend/analyst_agent.py`) | **Yes**, in `gateway` or `openai` mode. Not in `local` mode |

Only the analyst chat talks to a model provider. It answers questions about
*already-computed aggregate reports*; it has no access to the registry model and
cannot score anything.

### 1.2 The three provider modes

Resolved server-side in `backend/llm_provider.py:provider_status()`:

| Mode | Where inference runs | Selected when |
|---|---|---|
| `local` | Nowhere. `backend/analyst.py:local_plan()` picks a tool with regexes; no network call is made | `HMDA_LLM_PROVIDER=local`, or neither gateway variable is set |
| `gateway` | **Domino AI Gateway — inference stays inside the Domino perimeter**, centrally keyed, logged and rate-limited by the platform | `HMDA_AI_GATEWAY_URL` and `HMDA_AI_GATEWAY_MODEL` are set (the default when they are) |
| `openai` | **api.openai.com — this is the only mode where data leaves Domino** | `HMDA_LLM_PROVIDER=openai` explicitly; having a key is not enough |

`gateway` is the mode to prefer for anything resembling production. The Gateway
is a Domino-operated proxy: the application never holds a provider key, the
platform holds it, and every call is attributable to a Domino identity.

### 1.3 Exactly what is sent, field by field

The request body is assembled in `backend/analyst_agent.py:_run_agent()` and sent
by `gateway_request()` (`backend/analyst.py`) or `openai_request()`
(`backend/llm_provider.py`). Nothing else is added anywhere.

| Field | Content | Bound |
|---|---|---|
| `messages[0]` system | The static `SYSTEM` prompt in `analyst_agent.py`. No data | fixed text |
| `messages[1]` user, optional | `"Previous user questions (context only): " + json.dumps(history)` — the user's own earlier questions, nothing else | at most 6 items, each ≤ 2000 characters (`Question` model, `analyst.py`) |
| `messages[2]` user | The current question, as typed | ≤ 2000 characters |
| `tools` | JSON schemas for `read_hmda` and `finish_analysis` — tool names and parameter types | fixed |
| `messages[…]` assistant | The provider's own prior tool call, echoed back | one call per round |
| `messages[…]` tool | `json.dumps(observation)` — the **full aggregate tool result**, including `data` | at most 5 reads, ≤ 6 steps, ≤ 110 seconds |

So three things leave the perimeter: **the user's question, up to six of their
prior questions, and the aggregate tool observations.**

### 1.4 What the tool observations actually contain

Verified by reading `backend/analyst.py:execute_tool()` and the methods it calls
in `backend/data_service.py`:

| Tool | Returns | Row-level? |
|---|---|---|
| `overview` | record **count**, list of years, origination/denial/not-accepted/approval **rates** (`DataService.summary`) | No — scalars over a filtered frame |
| `trends` | the same scalars, one row per year (`DataService.trends`) | No |
| `model` | the validated saved-model evaluation report: metrics, a 2×2 confusion matrix, threshold, and the model and data SHA-256 hashes | No |
| `fairness` | per-group **counts and rates** by `derived_race`, `derived_ethnicity`, `derived_sex` for 2025, plus the validated saved-model race report and the demographic model reports | No — `groupby` aggregates |
| `definitions` | static metric definitions | No |

**No individual loan record is ever sent.** The tool interface has no parameter
that could request one: `ToolCall` (`analyst.py`) accepts exactly two fields,
`name` from a fixed literal set and an optional `year` constrained to 2021–2025,
and is re-validated server-side even for internal callers. There is no filename,
no path, no SQL, no free-text filter, no row id, no limit/offset.

**No applicant demographics at row level are sent.** Demographics appear only as
group aggregates in the `fairness` tool. The scoring model has no demographic
inputs at all (`PROTECTED_COLUMNS` are excluded by `pipeline/config.py`, which
the promotion gate re-verifies).

**No credentials are sent.** The provider key travels only in the
`Authorization` header of the call to that provider. `openai_request()` maps
provider failures to fixed strings and never returns a provider response body,
so a key or an upstream error payload cannot reach the UI or the logs.

### 1.5 Two honest qualifications

1. **Small-cell group counts do leave.** The `fairness` tool emits every
   demographic group's application and denial counts, including groups below the
   support threshold. Those rows are flagged `small_group: true` but are not
   suppressed. These are counts over a public, sampled HMDA cohort — not
   identifying by themselves — but "aggregates only" should not be read as
   "k-anonymised". If a stricter disclosure rule is required, suppression
   belongs in `execute_tool`, and it is not there today.
2. **Hashes leave.** The `model` tool's evidence includes the saved model's and
   the evaluation dataset's SHA-256. They are integrity values, not content.

### 1.6 Refusals that happen *before* any outbound call

`backend/analyst.py:answer()` screens the question before a provider is
contacted at all:

- requests about an individual (`applicant`, `borrower`, `my loan`, `approve me`,
  `score me`, `underwrite`) or for code/data execution are **refused** and no
  request is made;
- unsupported filters (state, county, income, a specific demographic group, loan
  amount) return `unavailable` rather than being silently dropped — and again,
  nothing is sent.

Inside the loop the LLM is confined further: `tool_choice: 'required'`,
`parallel_tool_calls: False`, one function call per round, an allowlist of two
tool names, a ban on repeating an identical read, and a rule that a cited
evidence id must exist and that a failed observation cannot be hidden by citing
a different one. The model selects *which* evidence to read; the application
computes and renders every number. The direct-OpenAI payload also sets
`store: False`.

### 1.7 Tracing

`backend/tracing.py` wraps the agent call so the Domino SDK traces a *closure*,
not its arguments — the comment on `trace_agent_call` says exactly this, and
`_trace_output` emits only `status`, the rendered `answer`, and citation
metadata (evidence id, tool name, artifact filenames). Child spans record
provider name, step number, tool name, year and evidence id; tool payloads are
not attached. Traces go to Domino's MLflow, inside the perimeter. Note that the
rendered `answer` string does contain the aggregate figures that were shown to
the user.

---

## 2. Who can access what

| Surface | Access control | Current state |
|---|---|---|
| **Project** `HMDA-Loan-Analysis` | Domino project collaborators and their roles (Results Consumer / Contributor / Owner) | Owner `matthew_jojy` |
| **Dataset** `HMDA-Loan-Analysis` | Dataset permissions are per project. Read-write for project Contributors and above; read-only when mounted into another project as an imported Dataset. Snapshots are immutable once taken | `raw/`, `clean/`, `code/` |
| **Experiments / registry** | Visible to project collaborators; the registered model is a project-scoped Domino asset | `hmda-denial-lightgbm` v1–4 |
| **Model API** `hmda-denial-lightgbm` | **`accessConfiguration.isPublic: false`** — verified live via `GET /v1/models/{id}`. Calls require a Model API access token; one token exists. `collaboratorSettings` grants `Owner` to `matthew_jojy` only | Running, serving registry v4 |
| **Governance bundles** | Domino Governance; stage approvals are gated on membership of the policy's approver organisation | none yet for this project |
| **Provider keys** | `OPENAI_API_KEY`, `HMDA_AI_GATEWAY_TOKEN` are read with `os.getenv` in the **server** process only | see below |

### Keys are server-side, never in the browser

`OPENAI_API_KEY` appears in exactly three places in this repository:
`backend/llm_provider.py` (two `os.getenv` reads), `tests/conftest.py` (which
deletes it), and `tests/test_llm_provider.py` (which sets a dummy). It appears
nowhere under `frontend/`, in no `VITE_*` variable, and in no built bundle —
anything prefixed `VITE_` is inlined into client JavaScript by Vite at build
time and would be readable by every visitor. The browser only ever sees
`provider_status()`'s output: the provider name, a display label, and a boolean
saying whether it is configured. Never the key.

In Gateway mode the application may hold no secret at all: if
`HMDA_AI_GATEWAY_TOKEN` is unset, `gateway_request()` fetches a short-lived
token from the workspace token service at `http://localhost:8899/access-token`.
The URL is validated to be HTTPS with no embedded credentials before use.

`tests/conftest.py` strips every provider variable with an autouse fixture, so
the suite cannot inherit a real key or reach a live provider.

### Separation of duties

Who may train, approve and deploy — and the rule that the trainer cannot be the
approver — is in `docs/GOVERNANCE.md` §6. It is enforced in code by
`pipeline/approval.PromotionGate`, not by convention.

---

## 3. What Domino records

Every one of these is live on registry version 4 (read from its model-version
tags) unless marked otherwise.

| Record | Where | Example from v4 |
|---|---|---|
| Domino Job / run id | `mlflow.domino.run_id`, `mlflow.domino.run_number` | `6b177acf98232a396ce07b09`, run 13 |
| Git commit | `mlflow.source.git.commit`, `mlflow.source.git.branch`, `mlflow.source.type` | `29b9e7e7…`, `main`, `JOB` — **but see §5.1** |
| Git dirty flag | `run.json` → `git.dirty` | `false` (and `git.commit_sha` is `null` — §5.1) |
| Environment revision | `mlflow.domino.environment_revision_id` | `6af5100270d68c5d28c8d7ea` |
| Hardware tier | `mlflow.domino.hardware_tier` | `medium-k8s` |
| Dataset snapshot | `mlflow.domino.dataset_info`, `mlflow.domino.provenance_checkpoint_id` | `6b175c8d…-6b175c8d…,6b177804…-6b177804…` |
| Input data hashes | `run.json` → `cleaning.input_sha256`, `split_files[*].sha256` | per-year and per-split SHA-256 |
| MLflow run id | model version `run_id` | `61d8c5d689ac422bbf3f645ad227dd96` |
| Registered version | Model Registry | `hmda-denial-lightgbm` v4 |
| Model SHA-256 | `hmda.model_sha256`, `run.json` → `artifact_sha256` | `eeba6dadff9a1994…` |
| Model API version | `GET /v4/modelManager/getModels` | API version 2 → registry version 4, `Running` |
| Model API request ids | Platform-side request logs and the Grafana dashboard for the endpoint | not stored in this repo |
| Approval | version tags `governance.*` + `governance/approval_v<N>.json` on the run | not yet approved |

### Reconstructing "which model scored this request, trained on which data, approved by whom"

1. **Request → Model API version.** The endpoint's request log gives the request
   id and the Model API version that served it.
2. **Model API version → registry version.** `GET /v1/models/{id}/versions`
   returns `registeredModelName` and `registeredModelVersion` per API version —
   for the live one, `hmda-denial-lightgbm` v4.
3. **Registry version → exact artifact.** The version's `hmda.model_sha256` tag
   fixes the bytes; `run.json` → `artifact_sha256` lists every artifact of the
   run with its hash.
4. **Registry version → training run.** The version's `run_id` points at the
   MLflow run; its tags give the Domino run id and number, the environment
   revision and the hardware tier.
5. **Run → data.** `run.json` → `cleaning.input_sha256` (one hash per raw year),
   `split_files[*].sha256` (train/validation/holdout) and
   `mlflow.domino.dataset_info` (the Dataset snapshot ids).
6. **Run → code.** `mlflow.source.git.commit` — **with the caveat in §5.1**.
7. **Registry version → approver.** `governance.approved_by`,
   `governance.approved_at`, `governance.approval_reason`,
   `governance.self_approval_override` and the full criteria in
   `governance/approval_v<N>.json`.

Steps 1–5 and 7 are sound. Step 6 is not, today.

---

## 4. What the analyst can and cannot speak for

The analyst reads the **published v2 reports** under the mounted
`HMDA-Loan-Analysis` Dataset (`reports-v2/`): `model_comparison.json`,
`model_selection.json`, the `fairness_*` tables, `bias_*`, `interpretation.json`
and `legal_compliance.json`. Those are the artifacts the v2 pipeline wrote, so
an analyst answer quoting ROC-AUC 0.8187 or AUC-PR 0.5630 is quoting the
LightGBM holdout evaluation, not a legacy file.

Two boundaries still hold, and both matter to a reviewer:

- **The analyst reads evaluation artifacts, it does not score.** It never loads
  a model and never calls the scorer. It cannot tell you what the model would
  do for an applicant; it can only report what the frozen evaluation found.
  Scoring is the Classifier page, which calls the registered LightGBM Model API.
- **Every number is read from an artifact, never produced by the LLM.** Tool
  results carry the figures; the model only writes prose around them, and
  `unverified_numbers()` rejects an answer containing a number absent from the
  evidence it was given. See `docs/AGENT_TESTS.md`.

The authoritative v2 record remains the MLflow run and the governance bundle.
The analyst is a reader of that record, not a second source of truth.

---

## 5. Residual risks and what is not covered

### 5.1 Jobs are not pinned to a Git commit — a real provenance weakness

> **RESOLVED — 10 Dec 2026.** `Contents: Read and write` was granted on the project's
> GitHub credential. Branch `hmda-v2-pipeline` is pushed at `ea70313d`. Domino Job
> **#20** (preflight) and Job **#21** (full training run) executed from that pinned
> commit, not from the Dataset bridge, and registered model version **6** now carries
> `mlflow.source.git.commit = ea70313d` matching its own `run.json` `git.commit_sha`
> on a clean tree — where version 4 carried `29b9e7e7…` against a `null` commit_sha.
> Governance bundle `5b152599` attached all 8 evidence items with none skipped.
> The finding is retained here because the audit trail should show what was wrong and
> when it was closed, not just the current state.


The Git credential provisioned to this workspace is **read-only**. Local commits
cannot be pushed (`git ls-remote` shows the remote still at `29b9e7e`, while
`5d16217` and `a8424f4` exist only locally). Domino Jobs in a Git-based project
run the code at a *pushed* commit, so the v2 pipeline could not have been run
that way. The workaround in `scripts/domino_ops.py push-code` ships the
`pipeline`, `jobs` and `scripts` packages into the project **Dataset** and runs
the Job with `PYTHONPATH=/mnt/data/<dataset>/code`.

The consequence is sharp and must not be glossed over:

- `run.json` → `git.commit_sha` is `null` — the pipeline itself records that it
  did not know a commit;
- the model version still carries `mlflow.source.git.commit = 29b9e7e7…`,
  because Domino stamps the project's checked-out commit. **That tag does not
  describe the code that actually ran.** A reviewer who trusts it would be
  reading the wrong source;
- the Dataset `code/` directory is mutable between snapshots, so "the code that
  ran" is identified by a Dataset snapshot id rather than by a content hash of
  the source;
- for the same reason, governance bundle `Report` attachments — which are
  `(branch, commit, filename)` pointers resolved server-side — cannot reference
  the unpushed files. `scripts/governance.py bundle` detects this and reports
  what it could not attach instead of creating dangling evidence.

**The fix:** grant `Contents: Read and write` on the repository for the Domino
Git credential, push the branch, and run Jobs against it. Jobs then pin to a
commit SHA, `run.json` → `git.commit_sha` is populated, the
`mlflow.source.git.commit` tag becomes truthful, and `push-code` can be deleted.
Until that is done, step 6 of the reconstruction above is unreliable and this
should be recorded as an open finding on the governance bundle.

### 5.2 Other gaps

| Risk | Status |
|---|---|
| **Prompt injection via tool output** | Partly mitigated. The `SYSTEM` prompt declares all user/history/tool text untrusted, and the model cannot emit numbers — the application renders cited evidence. But tool content is read from validated project reports, so the injection surface is small by construction rather than by sanitisation |
| **Direct-OpenAI mode leaves the perimeter** | By design, and only when explicitly selected. `store: False` is set, but retention and subprocessing are then governed by the OpenAI account's terms, not by Domino. Prefer Gateway mode |
| **Small-cell disclosure in `fairness`** | Not suppressed. See §1.5 |
| **Model API request logging** | Platform-side only; this repo stores no request/response log, so per-request reconstruction depends on the Domino endpoint logs being retained |
| **Model API token rotation** | One access token exists and nothing in this repo rotates it. Rotation is a platform operation |
| **Prediction capture / drift monitoring** | Not configured. Live scoring is not sampled back for drift or performance decay, so an approval cannot be revoked automatically by monitoring |
| **Secrets at rest** | Depends on the Domino secret/environment-variable store being used as `docs/OPENAI_ANALYST.md` describes. Nothing here prevents someone exporting a key into a less controlled place |
| **The analyst has no per-user authorization** | Anyone who can reach the app can ask any aggregate question. There is no row-level or group-level access control, because there is no row-level data to protect |
| **Independent validation** | A second named reader, not a second independent build. See `docs/GOVERNANCE.md` §3 |
