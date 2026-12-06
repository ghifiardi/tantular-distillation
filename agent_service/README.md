# Document API prototype

Set `TANTULAR_GATEWAY_KEY` and a separate `AGENT_API_KEY` in the environment, then run `python -m agent_service.app` from the `tantular-distillation` root (it fails with `No module named 'agent_service'` from any other folder). The service listens on localhost port 8080 (`PORT` overrides it). `TANTULAR_MODEL` (default `ghifidanukusumo/tantular:latest`) and `TANTULAR_BASE_URL` (default `https://openai.ina17.com/v1`) are optional overrides. The service appends `/chat/completions` to the base URL, so a custom one must include the `/v1` path. Use a different value for `AGENT_API_KEY` than for the gateway key; the service refuses to start if the two are equal.

Send `POST /v1/document-tasks` with `Authorization: Bearer <AGENT_API_KEY>` and JSON such as `{"task":"Summarize in Indonesian", "document":"..."}`. The response contains `output` and `model`.

Requests larger than 256,000 bytes, or sent without a `Content-Length` header (for example chunked uploads), are rejected. Model replies are capped at 1,024 tokens, so long summaries or translations may be cut off.

Error responses are JSON with an `error` field:

| Status | Cause |
|---|---|
| 400 | `task` or `document` missing, empty, or not a string; body is not valid JSON |
| 401 | Missing or wrong bearer key, or `AGENT_API_KEY` not set |
| 404 | Any path other than `/v1/document-tasks` |
| 413 | Body over 256,000 bytes or no `Content-Length` |
| 502 | Gateway call failed, timed out (300 s), or returned an empty reply |
| 503 | `TANTULAR_GATEWAY_KEY` not set |

Methods other than `POST` get the standard library's 501 response (HTML, not JSON).

This is a local prototype with one shared key, not a production multi-tenant service. It has no persistent jobs, tools, billing, rate limiting, tenant isolation, or deployment configuration. The gateway operator can see submitted documents; use only data authorized for that gateway. Do not expose this server directly to the internet.

---

# Task API (v1): analyze supplied data with registered tools

`POST /v1/document-tasks` above is unchanged. The task API is a separate local service that other applications call to analyze data they supply. It lives in `agent_service/node/`.

## Implementation decision

The document prototype is a stdlib Python server that forwards one request to the model. The data tools already exist as validated, dependency-free JavaScript (`Landing Page Tantular/site/public/dashboard/core.mjs`), and XLSX/SQLite reading already exists as `local-dashboard/data_worker.py`. Rewriting either in Python would fork the tool contracts, so the task API is a small Node 22 service (stdlib only, `node:sqlite`, no new dependency) that imports `core.mjs` directly and calls `data_worker.py` for XLSX and read-only SQLite. The Python document endpoint is untouched and keeps its own port.

Prerequisites: Node 22.13+ (`node:sqlite`; it prints an ExperimentalWarning), Python 3, run from the `tantular-distillation` root.

## Run it

```bash
# 1. Pick a client key and keep it in a file you control (do not overwrite existing env files):
umask 077; printf 'AGENT_API_KEY=%s\n' "$(openssl rand -hex 24)" >> ~/.tantular-agent.env   # append-only
# 2. Load it plus the upstream gateway key (already exported if you ran the document service):
set -a; . ~/.tantular-agent.env; set +a        # TANTULAR_GATEWAY_KEY must also be exported
# 3. Foreground (default port 8787, not 8080):
node agent_service/node/main.mjs
# Background:  nohup node agent_service/node/main.mjs > ~/.tantular-agent.log 2>&1 &
# Port taken?  AGENT_TASKS_PORT=8791 node agent_service/node/main.mjs   (EADDRINUSE prints this hint)
```

| Variable | Meaning |
|---|---|
| `AGENT_API_KEY` | One client, id `default`. |
| `AGENT_CLIENTS_FILE` | JSON `{"clients":[{"id":"acme","key_sha256":"<64 hex>"}]}`; stable ids, only digests on disk. Hash a key with `printf %s "$KEY" \| shasum -a 256`. |
| `AGENT_CONNECTORS_FILE` | Optional read-only SQLite connectors (below). |
| `AGENT_STATE_DIR` | SQLite state; default `~/.tantular-agent-service` (outside the repo, mode 0700). |
| `AGENT_TASKS_PORT` | Default 8787, bound to 127.0.0.1 only. |
| `TANTULAR_GATEWAY_KEY`, `TANTULAR_BASE_URL`, `TANTULAR_MODEL`, `TANTULAR_AUTH` (`bearer`\|`x-bf-vk`) | Upstream inference, same names and defaults as the document service. This is a different adapter from the dashboard's `TANTULAR_UPSTREAM_*`; the model id that works can differ between gateways (the dashboard's model-list check needed the `Ollama-lokal-all-model/` prefix; the document endpoint accepted the bare id), so set `TANTULAR_MODEL` to whatever your gateway accepts. |

With no client credentials every request is 401. Without `TANTULAR_GATEWAY_KEY`, sources work and task submission returns 503.

## Local vs cloud, and consent

Local: authentication, storage, parsing, every tool execution, dashboard recomputation, artifacts. Cloud (the configured gateway): the operator rules, allowlisted instruction text, the task and optional `context`, a schema profile (column names, types, null/distinct counts, numeric min/max) and aggregate tool results (group labels and computed values). Raw rows are never sent. A task is refused (`400 consent_required`) unless the request sets `"consent": {"cloud_inference": true}`; the consent is stored with the task and audited. Anyone operating the gateway can see what is sent, so submit only data you are allowed to share with it. Group labels come from your data, so a high-cardinality text column used as `groupBy` exposes up to 100 values per query.

## Endpoints (all JSON; `Authorization: Bearer <client key>`)

| Method and path | Purpose |
|---|---|
| `GET /healthz` | Unauthenticated liveness. |
| `POST /v1/sources` | Register a source. CSV: `{"name","format":"csv","content":"<text>"}`. XLSX: `{"name","format":"xlsx","content":"<base64>","sheet"?}` (first sheet by default). Connector: `{"connector_id","table"}`. Returns `201 {id,name,kind,profile,warnings}`. |
| `GET /v1/sources/{id}` | Source metadata and profile (owner only). |
| `POST /v1/tasks` | `{"source_id","task","context"?,"output"?:{"dashboard":true},"budgets"?:{"max_steps","max_tool_calls","timeout_seconds"},"consent":{"cloud_inference":true}}` → `202` task. |
| `GET /v1/tasks/{id}` | Task with `status`: `queued`, `running`, `succeeded`, `failed`, `cancelled`. |
| `POST /v1/tasks/{id}/cancel` | Cancels queued or running tasks (idempotent); `409` once succeeded/failed. |
| `GET /v1/tasks/{id}/artifacts/{name}` | `dashboard.json` (spec, tool-computed results, validation) and `report.html` (static, script-free report with a sandboxing CSP; it is not an interactive dashboard). |

Succeeded `result`: `analysis` (`authored_by: "model"`), `evidence[]` (`call_id`, `step`, `tool`, `arguments`, `ok`, `result`), `dashboard` (`spec`, `results`, `validation`) or `null`, `warnings[]` (including truncated query results), `instructions_loaded[]` (tool, file, sha256), `usage`, `source`. Failed tasks carry `error {code, message, partial?}`; `partial` holds the evidence, per-step timings and (when computed) dashboard results gathered before the failure. `usage.timings` and `usage.elapsed_ms` are reported on success. A blank final reply gets one summary reminder (if a step remains); if it is still blank the task fails with `narrative_empty` and no narrative is generated. Codes: `timeout`, `step_budget_exceeded`, `tool_budget_exceeded`, `no_tool_evidence`, `dashboard_not_built`, `narrative_empty`, `model_unreachable`, `model_http_error`, `model_invalid`, `interrupted_by_restart`, `internal_error`.

Limits: JSON bodies 256 KB, sources 7.6 MB request (5 MB XLSX, 2 MB CSV, 10,000 rows, 50 columns; larger sources are rejected, never truncated), 20 stored sources per client, 3 active tasks per client, 20 queued, 2 running at once, 120 requests/minute per client, budgets capped at 10 steps, 20 tool calls, 300 s (defaults 8 / 16 / 120 s).

```bash
export BASE=http://127.0.0.1:8787 KEY=...   # your client key
SRC=$(curl -s $BASE/v1/sources -H "Authorization: Bearer $KEY" -d '{"name":"sales.csv","format":"csv","content":"region,revenue\nJakarta,100\nBandung,50\n"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
TASK=$(curl -s $BASE/v1/tasks -H "Authorization: Bearer $KEY" -d "{\"source_id\":\"$SRC\",\"task\":\"Revenue by region, with a dashboard\",\"consent\":{\"cloud_inference\":true}}" | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
curl -s $BASE/v1/tasks/$TASK -H "Authorization: Bearer $KEY"                      # poll until succeeded
curl -s $BASE/v1/tasks/$TASK/artifacts/report.html -H "Authorization: Bearer $KEY" -o report.html
```

An external application calls these routes from its own backend (the key must not ship to a browser) and polls `GET /v1/tasks/{id}`.

## Tools, instructions and safety rules

The model can call only `analyze`, `explore_data`, `write_query`, `sql_queries` (plus `build_dashboard` and `validate_data` when a dashboard is requested, and `data_context_extractor` when `context` is given). `.mcp.json` is not read and no MCP server is started. Instruction text is loaded per task from the allowlisted `reference/*/SKILL.md` files, verified against `provenance.json` digests, and reported in `instructions_loaded`. The model never sees the `csv` initializer, cannot replace source data, and its text is never executed. Source values, context and tool output are labelled as data in the system prompt. Dashboard totals are recomputed by the tools from the stored source after the loop; narrative text is model-written and is labelled as such. If a requested dashboard is not built after two reminders, the task fails.

## Connectors (read-only SQLite)

`AGENT_CONNECTORS_FILE` points to `{"connectors":[{"id":"sales-db","kind":"sqlite","path":"/abs/sales.sqlite","clients":["acme"],"tables":["sales"]}]}`. Callers name a `connector_id` and `table`; they can never supply paths. Only listed clients and tables work, the file is opened read-only, and tables over 10,000 rows fail. PostgreSQL connectors are not implemented in this service. Nothing is discovered automatically.

## Persistence and restart

Sources, tasks, results, artifacts and a local audit log (events, client ids, task ids; no keys, documents or model text) are stored in SQLite. On startup, tasks left `running` are marked `failed` with `interrupted_by_restart` and are not replayed; tasks still `queued` run once.

## Prototype limits

Client keys are static credentials with owner-scoped data, not a tenant platform: there is no key rotation, quota billing, encryption at rest (source rows are stored in plaintext SQLite under the state dir), TLS, or deployment config. Keep it on loopback. Sources are single tables with no joins.
