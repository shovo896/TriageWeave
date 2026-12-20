<div align="center">

# 🧵 TriageWeave

### Every customer message, understood and ready for review.

An AI assisted support inbox powered by Qwen3-0.6B, FastAPI, and SQLite.

[![CI](https://github.com/shovo896/TriageWeave/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/shovo896/TriageWeave/actions/workflows/ci-cd.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/Storage-SQLite-003B57?logo=sqlite&logoColor=white)

[Get started](#run-locally) · [See an example](#example) · [Explore the API](#api-map)

</div>

---

TriageWeave collects support tickets, identifies **category, sentiment, and urgency**, and produces a short summary. Agents work from one browser inbox and can confirm or correct the labels. SQLite stores the tickets and audit trail; a three layer cache speeds up repeat analysis. A small student classifier learns from valid model predictions and verified agent feedback.

## Why it is useful

| | Capability | What it means for an agent |
| --- | --- | --- |
| 📥 | **One inbox** | Customer messages arrive through the API. Open and analyze them without retyping. |
| 🧭 | **Clear priorities** | See the category, sentiment, urgency, and a short summary together. |
| ⚡ | **Faster repeats** | Memory, SQLite, and recent generation history avoid unnecessary model calls. |
| 🧠 | **Learns from review** | The student classifier updates from new predictions; corrections provide verified labels. |
| 🔒 | **Controlled access** | Admin sessions protect the workspace. An optional key can accept incoming tickets. |

```mermaid
flowchart LR
    A[Customer message] --> B[Ticket API]
    B --> C[SQLite inbox]
    C --> D[Agent clicks Analyze]
    D --> E[Cache or Qwen]
    E --> F[Category, sentiment, urgency, summary]
    F --> G[Agent confirms or corrects]
    G --> H[Verified feedback + learner]
```

Categories are `billing`, `shipping`, `technical`, `refund`, and `general`. Sentiment is `positive`, `neutral`, or `negative`; urgency is `high`, `medium`, or `low`.

## Example

A customer channel sends:

```json
{"customer_message":"My order has not arrived yet"}
```

After an agent analyzes the ticket, the result has this shape (illustrative labels and summary):

```json
{
  "category": "shipping",
  "sentiment": "negative",
  "urgency": "medium",
  "summary": "The customer says their order has not arrived."
}
```

The agent can confirm the labels or correct any field. The app saves that feedback and applies verified labels to future analyses of the same ticket text.

## Run locally

You need **Python 3.11**, enough RAM and disk space for the CPU model, and internet access for the first model download. Open **PowerShell**:

```powershell
git clone https://github.com/shovo896/TriageWeave.git
cd TriageWeave
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_api.ps1
```

The start script asks you to set an admin password of at least 12 characters if `ADMIN_PASSWORD` is unset. On first startup, Hugging Face downloads Qwen; this can take a while. Then open **http://127.0.0.1:8000/** and sign in. API docs are at **http://127.0.0.1:8000/docs** after login.

For a quick live check, open **http://127.0.0.1:8000/health/live**. The detailed `/health` endpoint requires login.

### Try the workflow

1. Send a customer message to `POST /api/v1/tickets` from a channel or integration.
2. Open the browser inbox, select the new ticket, and click **Analyze ticket**.
3. Review the category, sentiment, urgency, and summary. Confirm the labels or correct only the fields that are wrong.
4. Reopen the ticket to see the saved analysis and verified labels.

With the server running, open a **second PowerShell window** to create a sample ticket using your admin password:

```powershell
$base = 'http://127.0.0.1:8000'
$password = Read-Host 'Admin password'
$login = Invoke-RestMethod "$base/auth/login" -Method Post -ContentType 'application/json' -Body (@{password = $password} | ConvertTo-Json) -SessionVariable triageSession
$ticket = Invoke-RestMethod "$base/api/v1/tickets" -Method Post -WebSession $triageSession -Headers @{'X-CSRF-Token' = $login.csrf_token} -ContentType 'application/json' -Body (@{customer_message = 'My order has not arrived yet'} | ConvertTo-Json)
$ticket
```

API writes from a logged-in browser require the session's `X-CSRF-Token` header. For a separate intake service, set an `INBOUND_API_KEY` of at least 24 characters and send `Authorization: Bearer <key>` to `POST /api/v1/tickets`. That key can create tickets only; it cannot read the inbox or submit feedback.

## API map

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/tickets` | Receive a customer message. |
| `GET /api/v1/tickets` | List inbox tickets. |
| `GET /api/v1/tickets/{id}` | Read a ticket and its latest analysis. |
| `POST /api/v1/tickets/{id}/triage` | Analyze an inbox ticket. |
| `POST /api/v1/triage` | Analyze text directly with `{"ticket_text":"..."}`. |
| `PUT /api/v1/triage/{log_id}/feedback` | Confirm with `{"is_correct":true}` or correct selected labels, for example `{"category":"refund"}`. |
| `GET /api/v1/learning` | Inspect learner and idle replay status. |
| `GET /api/v1/cache` | Inspect cache statistics. |
| `GET /health` | Inspect model and database status. |

The triage response includes a `log_id`, `result`, timing, cache details, and learning details. The feedback endpoint uses that `log_id`, which is different from an inbox ticket ID. See the interactive `/docs` page for complete request and response schemas.

## How learning and caching work

On a cache miss, Qwen generates the summary and initial labels. A small classifier learns from valid Qwen labels, while later agent feedback supplies verified labels. The classifier may provide future labels after enough distinct examples and a confidence threshold; **Qwen still writes every summary**. The Qwen weights themselves are not updated. Idle replay runs only while the API process is running and has new examples to consolidate.

The cache uses recent in-memory responses, persistent SQLite entries, and recent saved generations. A repeated exact message can return quickly; a stale saved generation may be served while a refresh is queued. Every triage request still receives its own audit log. A verified correction is applied to future responses for that exact ticket text.

This is online learning from model-generated labels plus human corrections, not a guarantee of improving accuracy. Check quality against a separate human-labeled evaluation set before depending on its predictions.

## Configuration

The app uses environment variables. Defaults are suitable for local use:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ADMIN_PASSWORD` | Prompted by `run_api.ps1` | Required admin password, minimum 12 characters. |
| `INBOUND_API_KEY` | Unset | Optional ticket intake key, minimum 24 characters. |
| `ACTIVE_MODEL_PATH` | `Qwen/Qwen3-0.6B` | Hugging Face model ID or local model directory. |
| `DB_PATH` | `data/triage.db` | SQLite database path. |
| `CONTINUAL_ENABLED` | `true` | Enable student classifier training. |
| `CONTINUAL_DIR` | `artifacts/continual` | Learner checkpoint directory. |
| `CACHE_TTL_SECONDS` | `3600` | Fresh cache lifetime. |
| `SLEEP_LEARNING_ENABLED` | `true` | Enable idle replay while the server is running. |
| `AUTH_COOKIE_SECURE` | `false` | Set to `true` when serving over HTTPS. |

Run **one API worker** so the SQLite store, learner checkpoint, and background maintenance share one process. Keep `data/` and `artifacts/continual/` on persistent storage when deploying.

## Project layout

```text
app/                 FastAPI routes, model, cache, auth, feedback, persistence
web/                 Plain HTML, CSS, and JavaScript inbox
tests/               Automated tests
scripts/             Pruning, benchmark, and VM helper scripts
.github/workflows/   CI checks and optional Render deploy hook
```

The frontend has **no Node build step** and is served by FastAPI at `/`. SQLite requires no separate database service.

## Deployment

The Docker image runs the API and frontend together on one worker. Set `ADMIN_PASSWORD` and keep SQLite, learner checkpoints, and the Hugging Face cache on persistent storage. For HTTPS, set `AUTH_COOKIE_SECURE=true`. The GitHub Actions workflow tests the app and builds the image; it triggers Render only when the `RENDER_DEPLOY_HOOK_URL` repository secret is configured. The included `render.yaml` is an optional starting point for a Render web service.

For local use, `run_api.ps1` binds to `127.0.0.1:8000`.

## Tests

Run the automated checks with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
