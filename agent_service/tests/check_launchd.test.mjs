// Process-level tests of ops/check-launchd.mjs and orphan prevention, WITHOUT launchd (test mode:
// the supervisor pid is passed in). Inference disabled; loopback only.
import test, { after, afterEach } from 'node:test';
import { track, stopTracked } from './helpers/procs.mjs';
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, openSync, rmSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import net from 'node:net';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { FIXTURES } from '../node/workflow/fixtures.mjs';

const SUP = fileURLToPath(new URL('../ops/supervise.mjs', import.meta.url));
const CHECK = fileURLToPath(new URL('../ops/check-launchd.mjs', import.meta.url));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const freePort = () => new Promise(r => { const s = net.createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
const KEYS = { req: 'k-chk-req-00001', appr: 'k-chk-appr-0001' };

function setup() {
  const base = mkdtempSync(join(tmpdir(), 'chk-'));
  mkdirSync(join(base, 'logs')); mkdirSync(join(base, 'state'), { mode: 0o700 });
  const clients = join(base, 'clients.json');
  writeFileSync(clients, JSON.stringify({ clients: [
    { id: 'req', key_sha256: createHash('sha256').update(KEYS.req).digest('hex'), tenant: 't', roles: ['requester', 'viewer'] },
    { id: 'appr', key_sha256: createHash('sha256').update(KEYS.appr).digest('hex'), tenant: 't', roles: ['approver', 'viewer'] }] }));
  return { base, clients };
}
async function startSup({ base, clients }, port) {
  const log = openSync(join(base, 'logs', 'service.log'), 'a');
  const p = track(spawn(process.execPath, [SUP], { stdio: ['ignore', log, log], env: { PATH: process.env.PATH, HOME: process.env.HOME, AGENT_STATE_DIR: join(base, 'state'), AGENT_CLIENTS_FILE: clients, AGENT_TASKS_PORT: String(port), WORKFLOW_INFERENCE_MAX_REQUESTS: '0', SUPERVISOR_BACKOFF_MIN_MS: '200' } }));
  for (let i = 0; i < 200; i++) { try { if ((await fetch(`http://127.0.0.1:${port}/healthz`)).status === 200) break; } catch { /* starting */ } await sleep(50); }
  return p;
}
afterEach(stopTracked); after(stopTracked);
// launchd state comes from REAL-format `launchctl print` text (sanitized fixtures), parsed by the same code path.
const FIX = new URL('./fixtures/launchctl/', import.meta.url);
const ldRunning = (base, pid) => { const f = join(base, 'launchctl-running.txt'); writeFileSync(f, readFileSync(new URL('print-running.txt', FIX), 'utf8').replace(/^\tpid = \d+$/m, `\tpid = ${pid}`)); return ['--launchctl-output', f]; };
const ldStopped = () => ['--launchctl-output', fileURLToPath(new URL('print-not-running.txt', FIX))];
// Scope 'other copies' to test state directories, so a real installation on this machine does not fail the tests.
const runCheck = (base, port, args) => { try { return { code: 0, out: execFileSync(process.execPath, ['--disable-warning=ExperimentalWarning', CHECK, '--base', base, '--port', String(port), '--others-under', join(tmpdir(), 'chk-'), ...args], { encoding: 'utf8' }) }; } catch (e) { return { code: e.status, out: e.stdout }; } };
const call = async (port, m, p, b, who = 'req') => (await fetch(`http://127.0.0.1:${port}${p}`, { method: m, headers: { authorization: `Bearer ${KEYS[who]}`, 'content-type': 'application/json' }, body: b && JSON.stringify(b) })).json();
const gone = async pid => { for (let i = 0; i < 100; i++) { try { process.kill(pid, 0); } catch { return true; } await sleep(50); } return false; };

test('check passes on a healthy service; restart-only approval check holds across a restart and fails on any decision', async () => {
  const env = setup(); const port = await freePort();
  try {
    let sup = await startSup(env, port);
    let r = runCheck(env.base, port, ldRunning(env.base, sup.pid));
    assert.equal(r.code, 0, r.out);
    for (const line of ['PASS  exactly one supervisor', 'PASS  exactly one service process', `PASS  listener: exactly one socket on port ${port}, bound to exactly 127.0.0.1, owned by the service: 127.0.0.1:${port}`,
      'PASS  loopback /healthz', 'PASS  latest start: inference_mode = disabled', 'PASS  latest start: remaining_allowance is null (disabled): {"requests":null,"active_seconds":null}', 'PASS  zero inference requests']) assert.ok(r.out.includes(line), `${line}\n${r.out}`);
    const src = await call(port, 'POST', '/v1/workflow-sources', { fixture_id: 'penjualan-baseline' });
    const run = await call(port, 'POST', '/v1/workflow-runs', { source_id: src.id, ...FIXTURES[0].suggested, narrative: { finance: false, executive: false } });
    const at = async g => { for (let i = 0; i < 200; i++) { const x = await call(port, 'GET', `/v1/workflow-runs/${run.id}`); if (x.steps[g - 1].status === 'awaiting_approval') return x; await sleep(30); } throw new Error('gate'); };
    let x = await at(4);
    r = runCheck(env.base, port, ldRunning(env.base, sup.pid));                         // baseline: 1 pending
    assert.match(r.out, /INFO  pending approvals: \[\{"id":"apr_/);
    sup.kill('SIGTERM'); await new Promise(y => sup.on('exit', y));
    r = runCheck(env.base, port, ['--expect', 'stopped', '--restart-only', ...ldStopped()]);
    assert.equal(r.code, 0, r.out);
    sup = await startSup(env, port);
    r = runCheck(env.base, port, ['--restart-only', ...ldRunning(env.base, sup.pid)]);
    assert.equal(r.code, 0, r.out);
    assert.ok(r.out.includes('PASS  restart-only: every pending approval is still pending, same expiry and payload digest: 1 preserved'), r.out);
    assert.ok(r.out.includes('PASS  restart-only: no approval decisions since the baseline: none'), r.out);
    // A decision inside a restart-only window is reported.
    await call(port, 'POST', `/v1/approvals/${x.approvals[0].id}/decision`, { decision: 'approve', payload_sha256: x.approvals[0].payload_sha256 }, 'appr');
    r = runCheck(env.base, port, ['--restart-only', ...ldRunning(env.base, sup.pid)]);
    assert.equal(r.code, 1);
    assert.match(r.out, /FAIL  restart-only: no approval decisions since the baseline: approval\.approved by appr/);
    // Default mode accepts a principal's API decision.
    x = await at(7);
    r = runCheck(env.base, port, ldRunning(env.base, sup.pid));                         // new baseline: gate 7 pending
    await call(port, 'POST', `/v1/approvals/${x.approvals.find(a => a.gate === 7).id}/decision`, { decision: 'approve', payload_sha256: x.approvals.find(a => a.gate === 7).payload_sha256 }, 'appr');
    r = runCheck(env.base, port, ldRunning(env.base, sup.pid));
    assert.equal(r.code, 0, r.out);
    assert.ok(r.out.includes('PASS  every approval that left "pending" was decided by a principal via the API, expired, or was voided: 1 checked'), r.out);
    assert.ok(r.out.includes('PASS  at most one outbox row per run (no duplicate publication): 1 row(s) total'), r.out);
    sup.kill('SIGTERM'); await new Promise(y => sup.on('exit', y));
  } finally { rmSync(env.base, { recursive: true, force: true }); }
});

test('adversarial: a shell mentioning the scripts is not a service copy; an IPv6 decoy listener on the same port fails the listener check', async () => {
  const env = setup(); const port = await freePort();
  const repo = fileURLToPath(new URL('../..', import.meta.url)).replace(/\/$/, '');
  try {
    const sup = await startSup(env, port);
    const shell = track(spawn('/bin/sh', ['-c', `sleep 4; echo ${repo}/agent_service/node/main.mjs ${repo}/agent_service/ops/supervise.mjs`], { env: { ...process.env, AGENT_STATE_DIR: join(env.base, 'state') }, stdio: 'ignore' }));
    await sleep(200);
    let r = runCheck(env.base, port, ldRunning(env.base, sup.pid));
    assert.equal(r.code, 0, r.out);
    assert.ok(r.out.includes(`PASS  no other copies of the service running (state directories under ${join(tmpdir(), 'chk-')}): none`), r.out);
    shell.kill();
    const decoy = net.createServer(); let bound = true;
    await new Promise(res => { decoy.once('error', () => { bound = false; res(); }); decoy.listen(port, '::1', res); });
    assert.ok(bound, 'the IPv6 loopback decoy must bind on this host (otherwise the listener check is untested)');
    {
      r = runCheck(env.base, port, ldRunning(env.base, sup.pid));
      assert.equal(r.code, 1, r.out);
      assert.match(r.out, new RegExp(`FAIL  listener: .*\\[::1\\]:${port}`));
      await new Promise(res => decoy.close(res));
    }
    r = runCheck(env.base, port, ldRunning(env.base, sup.pid));
    assert.equal(r.code, 0, r.out);
    sup.kill('SIGTERM'); await new Promise(y => sup.on('exit', y));
  } finally { rmSync(env.base, { recursive: true, force: true }); }
});

test('regression: launchd "not running" while the service is up fails the running check (substring matching passed it)', async () => {
  const env = setup(); const port = await freePort();
  try {
    const sup = await startSup(env, port);
    let r = runCheck(env.base, port, ldStopped());   // running expected, launchctl says "not running"
    assert.equal(r.code, 1, r.out);
    assert.match(r.out, /FAIL  launchd state is exactly "running" with a valid pid: state=not running pid=-; expected state=running with a valid pid/);
    r = runCheck(env.base, port, ldRunning(env.base, sup.pid));
    assert.equal(r.code, 0, r.out);
    assert.ok(r.out.includes(`PASS  launchd state is exactly "running" with a valid pid: state=running pid=${sup.pid}`), r.out);
  } finally { rmSync(env.base, { recursive: true, force: true }); }
});

test('no orphan: if the supervisor is SIGKILLed (no launchd to reap the group), the service shuts itself down', async () => {
  const env = setup(); const port = await freePort();
  try {
    const sup = await startSup(env, port);
    const childPid = Number(execFileSync('pgrep', ['-P', String(sup.pid)], { encoding: 'utf8' }).trim().split('\n')[0]);
    sup.kill('SIGKILL');
    assert.ok(await gone(childPid), 'child exited after losing its supervisor');
    const log = readFileSync(join(env.base, 'logs', 'service.log'), 'utf8');
    assert.match(log, /"event":"supervisor_lost"/); assert.match(log, /"event":"shutdown_complete"/);
    const r = runCheck(env.base, port, ['--expect', 'stopped', ...ldStopped()]);
    assert.equal(r.code, 0, r.out);
    assert.ok(r.out.includes('PASS  no orphan service process for this installation: none'));
    assert.ok(r.out.includes(`PASS  port ${port} has no listener: free`), r.out);
  } finally { rmSync(env.base, { recursive: true, force: true }); }
});
