// Supervisor tests with a stub child: restart after failure with bounded backoff, backoff reset after
// stable uptime, clean stop (SIGTERM forwarded, exit 0, no restart), forced stop of a stubborn child.
import test, { after, afterEach } from 'node:test';
import { track, stopTracked } from './helpers/procs.mjs';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const SUPERVISOR = fileURLToPath(new URL('../ops/supervise.mjs', import.meta.url));
const STUB = fileURLToPath(new URL('./fixtures/child_process_stub.mjs', import.meta.url));
const sleep = ms => new Promise(r => setTimeout(r, ms));

function runSupervisor(env) {
  const dir = mkdtempSync(join(tmpdir(), 'sup-test-'));
  const childLog = join(dir, 'child.jsonl');
  const p = track(spawn(process.execPath, [SUPERVISOR], { env: { ...process.env, SUPERVISOR_CHILD: STUB, CHILD_LOG: childLog, ...env }, stdio: ['ignore', 'ignore', 'pipe'] }));
  const lines = [];
  let buf = '';
  p.stderr.on('data', d => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { const l = buf.slice(0, i); buf = buf.slice(i + 1); try { lines.push(JSON.parse(l)); } catch { /* not ours */ } } });
  const exited = new Promise(r => p.on('exit', (code, signal) => r({ code, signal })));
  const childEvents = () => existsSync(childLog) ? readFileSync(childLog, 'utf8').trim().split('\n').filter(Boolean).map(l => JSON.parse(l)) : [];
  const cleanup = () => rmSync(dir, { recursive: true, force: true });
  return { p, lines, exited, childEvents, cleanup };
}
afterEach(stopTracked); after(stopTracked);
const waitFor = async (pred, ms = 5000) => { for (const end = Date.now() + ms; Date.now() < end;) { if (pred()) return true; await sleep(20); } return false; };

test('restarts a crashing child with bounded exponential backoff', async () => {
  const s = runSupervisor({ CHILD_LIFE_MS: '30', SUPERVISOR_BACKOFF_MIN_MS: '50', SUPERVISOR_BACKOFF_MAX_MS: '200', SUPERVISOR_STABLE_MS: '10000' });
  try {
    assert.ok(await waitFor(() => s.lines.filter(l => l.event === 'child_started').length >= 5, 8000), 'restarted repeatedly');
    const delays = s.lines.filter(l => l.event === 'restart_scheduled').map(l => l.delay_ms);
    assert.deepEqual(delays.slice(0, 4), [50, 100, 200, 200], 'doubles, capped at the maximum');
    assert.ok(s.lines.filter(l => l.event === 'child_exited').every(l => l.code === 1 && l.expected === false));
    s.p.kill('SIGTERM');
    const { code } = await s.exited;
    assert.equal(code, 0);
  } finally { s.cleanup(); }
});

test('backoff resets after a stable run', async () => {
  const s = runSupervisor({ CHILD_LIFE_MS: '150', SUPERVISOR_BACKOFF_MIN_MS: '40', SUPERVISOR_BACKOFF_MAX_MS: '1000', SUPERVISOR_STABLE_MS: '100' });
  try {
    assert.ok(await waitFor(() => s.lines.filter(l => l.event === 'restart_scheduled').length >= 3, 8000));
    assert.ok(s.lines.filter(l => l.event === 'restart_scheduled').slice(0, 3).every(l => l.delay_ms === 40));
    s.p.kill('SIGTERM'); await s.exited;
  } finally { s.cleanup(); }
});

test('clean stop: SIGTERM is forwarded, the supervisor exits 0 and does not restart', async () => {
  const s = runSupervisor({ CHILD_LIFE_MS: '60000', SUPERVISOR_STOP_GRACE_MS: '3000' });
  try {
    assert.ok(await waitFor(() => s.childEvents().some(e => e.event === 'start')));
    s.p.kill('SIGTERM');
    const { code } = await s.exited;
    assert.equal(code, 0);
    assert.ok(s.childEvents().some(e => e.event === 'term'), 'child received SIGTERM');
    assert.equal(s.lines.filter(l => l.event === 'child_started').length, 1, 'no restart after a requested stop');
    assert.ok(s.lines.some(l => l.event === 'child_exited' && l.expected === true && l.code === 0));
    assert.ok(!s.lines.some(l => l.event === 'child_stop_forced'));
  } finally { s.cleanup(); }
});

test('a child that ignores SIGTERM is killed after the grace period', async () => {
  const s = runSupervisor({ CHILD_LIFE_MS: '60000', CHILD_IGNORE_TERM: '1', SUPERVISOR_STOP_GRACE_MS: '300' });
  try {
    assert.ok(await waitFor(() => s.childEvents().some(e => e.event === 'start')));
    const t0 = Date.now();
    s.p.kill('SIGTERM');
    const { code } = await s.exited;
    assert.equal(code, 0);
    assert.ok(s.lines.some(l => l.event === 'child_stop_forced'));
    assert.ok(s.lines.some(l => l.event === 'child_exited' && l.signal === 'SIGKILL'));
    assert.ok(Date.now() - t0 < 3000);
  } finally { s.cleanup(); }
});
