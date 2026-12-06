// Entry point: node agent_service/node/main.mjs  (from the repository root)
// Logs are JSON lines on stderr: {ts, component, event, pid, ...}. Startup states inference mode,
// configured allowance, historical usage and remaining allowance as SEPARATE events.
import { mkdirSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { openStore } from './store.mjs';
import { createService, loadClients } from './server.mjs';
import { loadConnectors } from './sources.mjs';
import { createModel, modelConfig } from './model.mjs';
import { createWorkflow } from './workflow/service.mjs';
import { filePrincipals, staticPrincipals } from './workflow/principals.mjs';
import { parseSchedules } from './workflow/schedules.mjs';
import { FIXTURES } from './workflow/fixtures.mjs';

const jlog = (component, event, fields = {}) => process.stderr.write(`${JSON.stringify({ ts: new Date().toISOString(), component, event, pid: process.pid, ...fields })}\n`);
process.on('uncaughtException', e => { jlog('agent', 'fatal', { error: e?.name, message: String(e?.message).slice(0, 300) }); process.exit(1); });
process.on('unhandledRejection', e => { jlog('agent', 'fatal', { error: e?.name, message: String(e?.message).slice(0, 300) }); process.exit(1); });

const int = (name, dflt, min, max) => {
  const v = process.env[name] === undefined ? dflt : Number(process.env[name]);
  if (!Number.isInteger(v) || v < min || v > max) throw new Error(`${name} must be an integer from ${min} to ${max}.`);
  return v;
};
const stateDir = process.env.AGENT_STATE_DIR || join(homedir(), '.tantular-agent-service');
mkdirSync(stateDir, { recursive: true, mode: 0o700 });
const clients = await loadClients();
if (!clients.length) jlog('agent', 'warning', { message: 'No client credentials configured (AGENT_API_KEY or AGENT_CLIENTS_FILE): every request will get 401.' });
const config = modelConfig();
if (!config) jlog('agent', 'notice', { message: 'TANTULAR_GATEWAY_KEY is not set: no model is configured; v1 task submission returns 503.' });
const dbFile = join(stateDir, 'service.sqlite');
const store = openStore(dbFile);
const model = config ? createModel(config) : null;

const inference = { max_requests: int('WORKFLOW_INFERENCE_MAX_REQUESTS', 0, 0, 1000), request_seconds: int('WORKFLOW_INFERENCE_REQUEST_SECONDS', 90, 5, 300), active_seconds: int('WORKFLOW_INFERENCE_ACTIVE_SECONDS', 300, 5, 3600) };
const maxModelAttempts = int('WORKFLOW_MAX_MODEL_ATTEMPTS', 1, 1, 3);
const schedulesText = process.env.WORKFLOW_SCHEDULES_FILE ? readFileSync(process.env.WORKFLOW_SCHEDULES_FILE, 'utf8') : null;
const schedules = schedulesText !== null ? parseSchedules(JSON.parse(schedulesText), { fixtures: FIXTURES }) : [];
const tickSeconds = int('WORKFLOW_SCHEDULER_TICK_SECONDS', 30, 1, 3600);
const workflow = createWorkflow({
  dbFile, model, inference, maxModelAttempts, schedules, schedulerTickMs: tickSeconds * 1000,
  principals: process.env.AGENT_CLIENTS_FILE ? filePrincipals(process.env.AGENT_CLIENTS_FILE) : staticPrincipals(),
  modelProfile: config ? { model: config.model, reasoning_effort: config.reasoningEffort ?? null, endpoint_host: new URL(config.base).host } : null,
  log: (...a) => jlog('workflow', 'error', { detail: a.map(String).join(' ').slice(0, 500) }),
  events: e => jlog('workflow', e.event, e),
});

// Startup accounting: four separate facts, never merged into one "remaining" number.
const enabled = !!model && inference.max_requests > 0;
jlog('workflow', 'inference_mode', { mode: enabled ? 'enabled' : 'disabled', reason: enabled ? null : !model ? 'no model configured (TANTULAR_GATEWAY_KEY unset)' : 'WORKFLOW_INFERENCE_MAX_REQUESTS=0', model: config?.model ?? null });
jlog('workflow', 'configured_allowance', { max_requests: inference.max_requests, request_seconds: inference.request_seconds, active_seconds: inference.active_seconds, max_model_attempts: maxModelAttempts, applies: enabled });
const used = workflow.inferenceUsage();
jlog('workflow', 'historical_usage', { requests: used.requests, active_seconds: Number((used.active_ms / 1000).toFixed(3)), state_dir: stateDir, note: 'recorded in this state database; history, not an allowance' });
jlog('workflow', 'remaining_allowance', enabled
  ? { requests: Math.max(0, inference.max_requests - used.requests), active_seconds: Number(Math.max(0, inference.active_seconds - used.active_ms / 1000).toFixed(3)) }
  : { requests: null, active_seconds: null, note: 'inference disabled: no model requests will be made' });
jlog('workflow', 'schedules', { count: schedules.length, ids: schedules.map(s => s.id), file_sha256: schedulesText === null ? null : createHash('sha256').update(schedulesText).digest('hex'),
  bounds: schedules.filter(s => s.until || s.max_slots).map(s => ({ id: s.id, until: s.until ?? null, max_slots: s.max_slots ?? null })), tick_seconds: tickSeconds, unattended_inference: false, auto_approval: false });

const service = createService({ store, clients, connectors: await loadConnectors(process.env.AGENT_CONNECTORS_FILE), model, extension: workflow, log: (...a) => jlog('agent', 'error', { detail: a.map(String).join(' ').slice(0, 500) }) });
const port = Number(process.env.AGENT_TASKS_PORT || 8787);
service.server.on('error', e => { jlog('agent', 'listen_error', { code: e.code ?? e.name, port, hint: e.code === 'EADDRINUSE' ? 'Port in use: set AGENT_TASKS_PORT.' : null }); process.exit(1); });
service.server.listen(port, '127.0.0.1', () => jlog('agent', 'listening', { host: '127.0.0.1', port, state_dir: stateDir, ui: `/app/` }));

// Clean shutdown: stop accepting, stop the scheduler, abort in-flight work, close the database.
// A hard deadline guarantees the process exits even if something hangs.
const graceMs = int('AGENT_SHUTDOWN_GRACE_MS', 10_000, 100, 120_000);
let stopping = false;
function shutdown(reason) {
  if (stopping) return;
  stopping = true;
  jlog('agent', 'shutdown_started', { reason, grace_ms: graceMs });
  setTimeout(() => { jlog('agent', 'shutdown_forced', { grace_ms: graceMs }); process.exit(1); }, graceMs).unref();
  service.close().then(() => { store.close(); jlog('agent', 'shutdown_complete'); process.exit(0); },
    e => { jlog('agent', 'shutdown_error', { message: String(e?.message).slice(0, 300) }); process.exit(1); });
}
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => shutdown(sig));
// Orphan prevention: when started by the supervisor, shut down cleanly if it disappears
// (launchd also kills the job's process group; this covers any other way the supervisor dies).
const supervisorPid = Number(process.env.AGENT_SUPERVISOR_PID || 0);
if (supervisorPid) setInterval(() => {
  if (process.ppid !== supervisorPid) { jlog('agent', 'supervisor_lost', { expected_ppid: supervisorPid, ppid: process.ppid }); shutdown('supervisor_lost'); }
}, 1000).unref();
