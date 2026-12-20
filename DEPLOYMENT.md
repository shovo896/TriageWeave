# Frontend and deployment

The lightweight frontend is served by FastAPI at `/`. It uses plain HTML, CSS,
and JavaScript, so there is no Node build or separate frontend server. Start
locally with `./run_api.ps1`, then visit http://127.0.0.1:8000/.

Customer channels create tickets through `POST /api/v1/tickets` with
`{"customer_message":"..."}`. Agents open the inbox; they never retype the
customer message. Select a ticket to see its message and latest analysis in one
place. Unprocessed tickets have an **Analyze ticket** action. Feedback is linked
to that analysis. Existing analysis logs appear once as legacy inbox tickets.

The GitHub Actions workflow runs the Python tests, Python syntax check, and
JavaScript syntax check and builds the Docker image on pull requests and pushes to `main`. After a passing
`main` build, it triggers Render when the repository secret
`RENDER_DEPLOY_HOOK_URL` is set. Without that secret, CI still runs and the
deploy step explicitly skips. This repository does not deploy itself merely
because the workflow exists; commit and push it to GitHub first.

For Render, create a Blueprint from `render.yaml` or configure a Docker web
service from this repo with the same settings. Use a compute plan with enough
memory for PyTorch and the 0.6B Qwen model. Attach the persistent disk at
`/var/data`; SQLite, learner checkpoints, and the Hugging Face model cache
must all live there. The free ephemeral filesystem will lose these on redeploy.
The Docker command uses one worker because the learner checkpoint permits one
writer and the SQLite disk is attached to one service instance. First startup
downloads the model and can take several minutes; later restarts use the disk
cache. Set a Render deploy hook for that service in GitHub's repository secret
`RENDER_DEPLOY_HOOK_URL` after creating it.

Render's persistent disks require a paid web service. The chosen instance also
needs enough memory for the CPU model; verify capacity before deploying.

The app is bound to localhost by `run_api.ps1` for local use. The Docker
container binds to all interfaces for Render. Set `ADMIN_PASSWORD` in Render
when the Blueprint asks for it (at least 12 characters). Do not commit the
password. Browser sessions use an HttpOnly cookie, a per-session CSRF token,
and a 12-hour expiry. The frontend shows a login screen. `/health/live` is the
only public status endpoint and does not expose ticket data; `/health`, inbox,
feedback, learning data, and API docs require login.

For a separate customer-channel integration, optionally set `INBOUND_API_KEY`
(at least 24 characters) in Render and send `Authorization: Bearer <key>` only
to `POST /api/v1/tickets`. This key cannot read tickets or send feedback. Set
`AUTH_COOKIE_SECURE=true` on Render; `render.yaml` already does this. Local
`run_api.ps1` prompts for a password when none is set. Render deployment has
not been performed by this setup.
