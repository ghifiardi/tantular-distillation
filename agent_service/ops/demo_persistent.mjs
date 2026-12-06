// Live demonstration of persistent local operation (synthetic data, zero inference):
// scheduled run creation → pending approval survives a forced restart (SIGKILL) → explicit
// approvals → published once → replayed decision + second forced restart publish nothing more →
// next schedule slot created exactly once → clean shutdown. Writes logs, a report and a DB snapshot.
// Usage (from the repo root): node agent_service/ops/demo_persistent.mjs <out-dir> [port]
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, readFileSync, appendFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import { createEvalClient } from '../tools/eval_http.mjs';

const [outDir, portArg] = process.argv.slice(2);
if (!outDir) { console.error('usage: demo_persistent.mjs <out-dir> [port]'); process.exit(2); }
const port = Number(portArg ?? 8799);
const DEMO = join(homedir(), '.tantular-virtual-office-demo');
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const stateDir = join(DEMO, `state-persistent-demo-${stamp}`);
mkdirSync(stateDir, { recursive: true, mode: 0o700 }); mkdirSync(outDir, { recursive: true });
const keys = JSON.parse(readFileSync(join(DEMO, 'keys.json'), 'utf8'));
const logFile = join(outDir, 'service-and-supervisor.log.jsonl');
const schedFile = join(stateDir, 'schedules.json');
const EVERY = 30;
const anchor = new Date(Math.floor((Date.now() - 5_000) / 1000) * 1000).toISOString();
writeFileSync(schedFile, JSON.stringify({ schedules: [{ id: 'demo-penjualan-30s', every_seconds: EVERY, anchor, grace_seconds: 60, fixture_id: 'penjualan-baseline', requested_by: 'keu-pemohon',
  inputs: { amount_column: 'revenue', group_column: 'region', currency: 'IDR', scale: 2, period: { start: '2026-11-01', end: '2026-11-30', label: 'November 2026', column: null }, number_format: 'en', display_locale: 'id-ID', narrative: { finance: false, executive: false } } }] }, null, 1));

const steps = [];
const step = (name, data = {}) => { const e = { t: new Date().toISOString(), step: name, ...data }; steps.push(e); console.log(JSON.stringify(e)); };
const lines = [];
const env = { PATH: process.env.PATH, HOME: process.env.HOME, AGENT_STATE_DIR: stateDir, AGENT_CLIENTS_FILE: join(DEMO, 'clients.json'), AGENT_TASKS_PORT: String(port),
  WORKFLOW_INFERENCE_MAX_REQUESTS: '0', WORKFLOW_SCHEDULES_FILE: schedFile, WORKFLOW_SCHEDULER_TICK_SECONDS: '2', SUPERVISOR_BACKOFF_MIN_MS: '500' };
const sup = spawn(process.execPath, [fileURLToPath(new URL('./supervise.mjs', import.meta.url))], { env, stdio: ['ignore', 'ignore', 'pipe'] });
let buf = '';
sup.stderr.on('data', d => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { const l = buf.slice(0, i); buf = buf.slice(i + 1); appendFileSync(logFile, `${l}\n`); try { lines.push(JSON.parse(l)); } catch { /* non-JSON */ } } });
const supExit = new Promise(r => sup.on('exit', (code, signal) => r({ code, signal })));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const waitLog = async (pred, ms = 30_000) => { for (const end = Date.now() + ms; Date.now() < end;) { if (lines.filter(pred).length) return lines.filter(pred); await sleep(50); } throw new Error('log condition not reached'); };
const count = pred => lines.filter(pred).length;
const client = createEvalClient({ base: `http://127.0.0.1:${port}`, keys, deadlineMs: 300_000, pollMs: 1000 });
const get = (p, who = 'keu-pemohon') => client.call('GET', p, undefined, who);
const until = (p, pred) => client.until(p, pred, 'keu-pemohon');
const decide = (ap, who = 'dir-penyetuju') => client.call('POST', `/v1/approvals/${ap.id}/decision`, { decision: 'approve', payload_sha256: ap.payload_sha256, reason: 'Demo operasi persisten (sintetis)' }, who);
const killChild = async label => {
  const listening = count(l => l.event === 'listening');
  const pid = lines.filter(l => l.event === 'child_started').at(-1).child_pid;
  process.kill(pid, 'SIGKILL');
  step(`forced_restart_${label}`, { killed_pid: pid, signal: 'SIGKILL' });
  await waitLog(l => l.event === 'child_exited' && l.child_pid === pid);
  for (const end = Date.now() + 30_000; Date.now() < end && count(l => l.event === 'listening') === listening;) await sleep(50);
  const restarted = lines.filter(l => l.event === 'child_started').at(-1).child_pid;
  step(`recovered_${label}`, { new_pid: restarted, restart_delay_ms: lines.filter(l => l.event === 'restart_scheduled').at(-1).delay_ms });
};

let failure = null, report = {};
try {
  await waitLog(l => l.event === 'listening');
  step('started', { port, state_dir: stateDir, inference_mode: lines.find(l => l.event === 'inference_mode'), historical_usage: lines.find(l => l.event === 'historical_usage'), remaining_allowance: lines.find(l => l.event === 'remaining_allowance') });
  const sched1 = await until('/v1/workflow-schedules', r => r.slots.some(s => s.status === 'created'));
  const slot1 = sched1.slots.find(s => s.status === 'created');
  step('scheduled_run_created', { slot: slot1.slot, run_id: slot1.run_id });
  let run = await until(`/v1/workflow-runs/${slot1.run_id}`, r => r.steps[3].status === 'awaiting_approval');
  const pending = run.approvals.find(a => a.gate === 4);
  step('awaiting_release_approval', { approval_id: pending.id, expires_at: pending.expires_at });

  await killChild('1_while_approval_pending');
  run = await get(`/v1/workflow-runs/${slot1.run_id}`);
  const after = run.approvals.find(a => a.gate === 4);
  const sched = await get('/v1/workflow-schedules');
  const audit1 = (await get(`/v1/workflow-runs/${slot1.run_id}/audit`)).events;
  step('after_restart_1', { same_approval: after.id === pending.id, status: after.status, expires_unchanged: after.expires_at === pending.expires_at,
    slot1_rows: sched.slots.filter(s => s.slot === slot1.slot).length, automatic_approvals: audit1.filter(e => e.event === 'approval.approved').length });

  await decide(after);
  run = await until(`/v1/workflow-runs/${slot1.run_id}`, r => r.steps[6].status === 'awaiting_approval');
  const pub = run.approvals.find(a => a.gate === 7);
  await decide(pub);
  run = await until(`/v1/workflow-runs/${slot1.run_id}`, r => r.status === 'succeeded');
  step('published', { outbox_rows: run.outbox.length, deliverable: run.deliverable_status });
  let replay;
  try { await decide(pub); replay = 'accepted (unexpected)'; } catch (e) { replay = `${e.status} ${String(e.message).match(/"code":"(\w+)"/)?.[1] ?? e.code}`; }
  step('publish_decision_replayed', { result: replay });

  await killChild('2_after_publication');
  const ob = await get(`/v1/workflow-runs/${slot1.run_id}/outbox`);
  const audit2 = (await get(`/v1/workflow-runs/${slot1.run_id}/audit`)).events;
  step('after_restart_2', { outbox_rows: ob.outbox.length, outbox_published_events: audit2.filter(e => e.event === 'outbox.published').length });

  const sched2 = await until('/v1/workflow-schedules', r => r.slots.filter(s => s.status === 'created').length >= 2);
  const bySlot = {}; for (const s of sched2.slots) bySlot[s.slot] = (bySlot[s.slot] ?? 0) + 1;
  step('next_slot', { slots: sched2.slots.map(s => ({ slot: s.slot, status: s.status, run_id: s.run_id })), max_rows_per_slot: Math.max(...Object.values(bySlot)) });
  const runs = (await get('/v1/workflow-runs')).runs;
  step('run_inventory', { runs: runs.map(r => ({ id: r.id, status: r.status, deliverable: r.deliverable_status })), created_slots: sched2.slots.filter(s => s.status === 'created').length });
} catch (e) { failure = { code: e.code ?? 'error', message: String(e.message).slice(0, 300) }; step('failure', failure); }

sup.kill('SIGTERM');
const ended = await supExit;
step('stopped', { supervisor_exit: ended, shutdown_complete: count(l => l.event === 'shutdown_complete'), supervisor_exit_logged: count(l => l.event === 'supervisor_exit') });

const db = new DatabaseSync(join(stateDir, 'service.sqlite'), { readOnly: true });
const n = sql => db.prepare(sql).get().n;
report = { complete: !failure, failure, port, state_dir: stateDir, schedule: JSON.parse(readFileSync(schedFile, 'utf8')), steps,
  final: { inference_requests: n('SELECT COUNT(*) AS n FROM wf_inference'), runs: n('SELECT COUNT(*) AS n FROM wf_runs'), outbox_rows: n('SELECT COUNT(*) AS n FROM wf_outbox'),
    slots: db.prepare('SELECT schedule_id, slot, status, run_id FROM wf_schedule_slots ORDER BY slot').all().map(r => ({ ...r })),
    approvals_by_status: db.prepare('SELECT status, COUNT(*) AS n FROM wf_approvals GROUP BY status').all().map(r => ({ ...r })),
    approved_by: db.prepare("SELECT DISTINCT decided_by FROM wf_approvals WHERE decided_by IS NOT NULL").all().map(r => r.decided_by),
    child_starts: count(l => l.event === 'child_started'), sigkill_exits: count(l => l.event === 'child_exited' && l.signal === 'SIGKILL') } };
db.close();
writeFileSync(join(outDir, 'demo-report.json'), JSON.stringify(report, null, 1));
console.log(JSON.stringify(report.final));
process.exitCode = failure ? 1 : 0;
