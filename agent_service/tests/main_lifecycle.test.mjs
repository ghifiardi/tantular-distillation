// Process-level tests of the real entry point: separated startup accounting logs, clean SIGTERM
// shutdown, and crash recovery under the supervisor (SIGKILL → restart → healthy). Inference disabled.
import test, { after, afterEach } from 'node:test';
import { track, stopTracked } from './helpers/procs.mjs';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import net from 'node:net';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { openStore } from '../node/store.mjs';
import { openWorkflowStore } from '../node/workflow/wfstore.mjs';

const MAIN = fileURLToPath(new URL('../node/main.mjs', import.meta.url));
const SUPERVISOR = fileURLToPath(new URL('../ops/supervise.mjs', import.meta.url));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const freePort = () => new Promise(r => { const s = net.createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });

function spawnLogged(args, env) {
  const p = track(spawn(process.execPath, ['--disable-warning=ExperimentalWarning', ...args], { env, stdio: ['ignore', 'ignore', 'pipe'] }));
  const lines = []; let buf = '';
  p.stderr.on('data', d => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { const l = buf.slice(0, i); buf = buf.slice(i + 1); try { lines.push(JSON.parse(l)); } catch { /* ignore */ } } });
  const exited = new Promise(r => p.on('exit', (code, signal) => r({ code, signal })));
  return { p, lines, exited };
}
afterEach(stopTracked); after(stopTracked);
const waitFor = async (pred, ms = 10_000) => { for (const end = Date.now() + ms; Date.now() < end;) { if (pred()) return true; await sleep(25); } return false; };
function setup() {
  const dir = mkdtempSync(join(tmpdir(), 'main-life-'));
  const clients = join(dir, 'clients.json');
  writeFileSync(clients, JSON.stringify({ clients: [{ id: 'req', key_sha256: createHash('sha256').update('k-life-0001').digest('hex'), tenant: 't', roles: ['requester', 'viewer'] }] }));
  const env = { PATH: process.env.PATH, HOME: process.env.HOME, AGENT_STATE_DIR: join(dir, 'state'), AGENT_CLIENTS_FILE: clients, WORKFLOW_INFERENCE_MAX_REQUESTS: '0' };
  return { dir, env };
}

test('startup logs separate inference mode, configured allowance, historical usage and remaining allowance; SIGTERM exits cleanly', async () => {
  const { dir, env } = setup();
  try {
    // Pre-populate historical usage in this state: recorded history must be shown, not treated as allowance.
    const { mkdirSync } = await import('node:fs'); mkdirSync(env.AGENT_STATE_DIR, { recursive: true });
    const dbFile = join(env.AGENT_STATE_DIR, 'service.sqlite');
    openStore(dbFile).close();
    const ws = openWorkflowStore(dbFile);
    for (const ms of [30890, 6967, 25247]) ws.db.prepare("INSERT INTO wf_inference (run_id, step_seq, attempt, started_at, finished_at, elapsed_ms, outcome) VALUES ('wfr_hist', 2, 1, 'x', 'x', ?, 'ok')").run(ms);
    ws.close();
    const port = await freePort();
    const m = spawnLogged([MAIN], { ...env, AGENT_TASKS_PORT: String(port) });
    assert.ok(await waitFor(() => m.lines.some(l => l.event === 'listening')), JSON.stringify(m.lines));
    const ev = name => m.lines.find(l => l.event === name);
    assert.deepEqual([ev('inference_mode').mode, ev('inference_mode').reason], ['disabled', 'no model configured (TANTULAR_GATEWAY_KEY unset)']);
    assert.equal(ev('configured_allowance').max_requests, 0); assert.equal(ev('configured_allowance').applies, false);
    assert.equal(ev('historical_usage').requests, 3); assert.equal(ev('historical_usage').active_seconds, 63.104);
    assert.equal(ev('remaining_allowance').requests, null); assert.equal(ev('remaining_allowance').active_seconds, null, 'no "remaining" number while disabled');
    assert.equal(ev('schedules').auto_approval, false); assert.equal(ev('schedules').unattended_inference, false);
    assert.equal((await fetch(`http://127.0.0.1:${port}/healthz`)).status, 200);
    m.p.kill('SIGTERM');
    const { code } = await m.exited;
    assert.equal(code, 0);
    assert.ok(m.lines.some(l => l.event === 'shutdown_started') && m.lines.some(l => l.event === 'shutdown_complete'));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('under the supervisor: SIGKILL of the service is followed by an automatic restart; SIGTERM stops everything cleanly', async () => {
  const { dir, env } = setup();
  try {
    const port = await freePort();
    const s = spawnLogged([SUPERVISOR], { ...env, AGENT_TASKS_PORT: String(port), SUPERVISOR_BACKOFF_MIN_MS: '200' });
    assert.ok(await waitFor(() => s.lines.filter(l => l.event === 'listening').length === 1));
    const first = s.lines.find(l => l.event === 'child_started').child_pid;
    process.kill(first, 'SIGKILL');
    assert.ok(await waitFor(() => s.lines.filter(l => l.event === 'listening').length === 2), 'restarted and listening again');
    const exitLine = s.lines.find(l => l.event === 'child_exited');
    assert.equal(exitLine.signal, 'SIGKILL'); assert.equal(exitLine.expected, false);
    assert.notEqual(s.lines.filter(l => l.event === 'child_started')[1].child_pid, first);
    assert.equal((await fetch(`http://127.0.0.1:${port}/healthz`)).status, 200);
    s.p.kill('SIGTERM');
    const { code } = await s.exited;
    assert.equal(code, 0);
    assert.ok(s.lines.some(l => l.event === 'shutdown_complete') && s.lines.some(l => l.event === 'supervisor_exit'));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
