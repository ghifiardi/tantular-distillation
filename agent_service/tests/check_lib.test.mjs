// Unit tests for ops/check-lib.mjs: process attribution, listener-address strictness, approval comparison.
import test from 'node:test';
import assert from 'node:assert/strict';
import { parsePs, classify, parseLsofListen, evaluateListener, evaluateApprovals } from '../ops/check-lib.mjs';

const REPO = '/Users/x/2026/Reference & Knowledge/tantular-distillation';
const STATE = '/Users/x/.tantular-virtual-office/state';

test('process attribution: node + script argument + exact state dir; shells that merely mention the scripts are ignored', () => {
  const env = [
    `100 1 100 /usr/local/bin/node ${REPO}/agent_service/ops/supervise.mjs PATH=/usr/bin AGENT_STATE_DIR=${STATE} HOME=/Users/x`,
    `101 100 100 /usr/local/bin/node --disable-warning=ExperimentalWarning ${REPO}/agent_service/node/main.mjs AGENT_STATE_DIR=${STATE} AGENT_SUPERVISOR_PID=100`,
    `200 50 200 /bin/zsh -c shasum ${REPO}/agent_service/node/main.mjs ${REPO}/agent_service/ops/supervise.mjs AGENT_STATE_DIR=${STATE}`,
    `300 1 300 /usr/local/bin/node ${REPO}/agent_service/node/main.mjs AGENT_STATE_DIR=${STATE}2`,
    `400 1 400 /usr/local/bin/node ${REPO}/agent_service/node/main.mjs.bak AGENT_STATE_DIR=${STATE}`,
  ].join('\n');
  const comm = '100 /usr/local/bin/node\n101 /usr/local/bin/node\n200 /bin/zsh\n300 /usr/local/bin/node\n400 /usr/local/bin/node';
  const c = classify(parsePs(env, comm), STATE);
  assert.deepEqual(c.supervisors.map(p => p.pid), [100]);
  assert.deepEqual(c.services.map(p => p.pid), [101]);
  assert.deepEqual(c.others.map(p => p.pid), [300], 'other state dir counted as another copy; zsh text and main.mjs.bak are not service processes');
});

test('lsof -F parsing yields one entry per listening socket', () => {
  assert.deepEqual(parseLsofListen('p101\nf20\nPTCP\nn127.0.0.1:8796\np555\nf7\nPTCP\nn*:8796\nf8\nPTCP\nn[::1]:8796\n'),
    [{ pid: 101, name: '127.0.0.1:8796' }, { pid: 555, name: '*:8796' }, { pid: 555, name: '[::1]:8796' }]);
});

test('listener must be exactly one socket on 127.0.0.1:<port>, owned by the service, with no other service listeners', () => {
  const ok = s => evaluateListener({ portSockets: s, serviceSockets: s.filter(x => x.pid === 101), port: 8796, servicePid: 101 });
  assert.equal(ok([{ pid: 101, name: '127.0.0.1:8796' }]).ok, true);
  for (const [socks, why] of [
    [[{ pid: 101, name: '*:8796' }], 'wildcard'],
    [[{ pid: 101, name: '0.0.0.0:8796' }], 'all interfaces'],
    [[{ pid: 101, name: '127.0.0.10:8796' }], 'not exactly 127.0.0.1'],
    [[{ pid: 101, name: '[::1]:8796' }], 'IPv6 loopback only'],
    [[{ pid: 101, name: '127.0.0.1:8796' }, { pid: 101, name: '[::]:8796' }], 'second (IPv6 wildcard) socket'],
    [[{ pid: 101, name: '127.0.0.1:8796' }, { pid: 555, name: '[::1]:8796' }], 'decoy on the same port'],
    [[{ pid: 555, name: '127.0.0.1:8796' }], 'owned by another process'],
    [[], 'no listener'],
  ]) assert.equal(ok(socks).ok, false, why);
  const extra = evaluateListener({ portSockets: [{ pid: 101, name: '127.0.0.1:8796' }], serviceSockets: [{ pid: 101, name: '127.0.0.1:8796' }, { pid: 101, name: '*:9000' }], port: 8796, servicePid: 101 });
  assert.equal(extra.ok, false); assert.match(extra.detail, /also listens on \*:9000/);
});

const A = (id, status, extra = {}) => ({ id, run_id: 'wfr_1', gate_seq: 4, status, expires_at: '2026-11-30T02:00:00Z', payload_sha256: 'p'.repeat(64), decided_by: null, ...extra });
const baseline = { audit_seq: 10, pending: [{ id: 'apr_aaaaaaaaaaaa1', expires_at: '2026-11-30T02:00:00Z', payload_sha256: 'p'.repeat(64) }] };

test('restart-only approvals: baseline required; everything still pending, unchanged; no decisions since baseline', () => {
  const R = (args) => evaluateApprovals({ restartOnly: true, decisionEvents: [], ...args });
  assert.equal(R({ baseline: null, current: [] })[0].ok, false, 'no baseline');
  assert.ok(R({ baseline, current: [A('apr_aaaaaaaaaaaa1', 'requested')] }).every(r => r.ok));
  assert.equal(R({ baseline, current: [A('apr_aaaaaaaaaaaa1', 'consumed', { decided_by: 'dir' })], decisionEvents: [{ seq: 11, principal: 'dir', event: 'approval.approved', detail: 'apr_aaaaaaaaaaaa1 gate=4' }] }).filter(r => !r.ok).length, 2, 'a decision during a restart window fails both checks');
  assert.equal(R({ baseline, current: [A('apr_aaaaaaaaaaaa1', 'requested', { expires_at: '2026-11-30T03:00:00Z' })] })[0].ok, false, 'expiry changed');
  assert.equal(R({ baseline, current: [A('apr_aaaaaaaaaaaa1', 'requested', { payload_sha256: 'q'.repeat(64) })] })[0].ok, false, 'payload digest changed');
  assert.equal(R({ baseline, current: [A('apr_aaaaaaaaaaaa1', 'expired')] })[0].ok, false, 'expired during a restart window is reported');
  assert.equal(R({ baseline, current: [] })[0].ok, false, 'lost');
  assert.equal(R({ baseline, current: [A('apr_aaaaaaaaaaaa1', 'requested')], decisionEvents: [{ seq: 9, principal: 'dir', event: 'approval.approved', detail: 'apr_old' }] })[1].ok, true, 'decisions before the baseline do not count');
});

test('default approvals: leaving "pending" requires a principal decision via the API, expiry, or voiding', () => {
  const D = (current, decisionEvents = []) => evaluateApprovals({ restartOnly: false, baseline, current, decisionEvents })[0].ok;
  assert.equal(D([A('apr_aaaaaaaaaaaa1', 'consumed', { decided_by: 'dir' })], [{ seq: 11, principal: 'dir', event: 'approval.approved', detail: 'apr_aaaaaaaaaaaa1 gate=4' }]), true);
  assert.equal(D([A('apr_aaaaaaaaaaaa1', 'consumed', { decided_by: null })]), false, 'no principal');
  assert.equal(D([A('apr_aaaaaaaaaaaa1', 'approved', { decided_by: 'dir' })]), false, 'decided_by set but no API decision event');
  assert.equal(D([A('apr_aaaaaaaaaaaa1', 'approved', { decided_by: 'dir' })], [{ seq: 11, principal: 'other', event: 'approval.approved', detail: 'apr_aaaaaaaaaaaa1' }]), false, 'event by a different principal');
  assert.equal(D([A('apr_aaaaaaaaaaaa1', 'expired')]), true);
  assert.equal(D([A('apr_aaaaaaaaaaaa1', 'void')]), true);
  assert.equal(D([]), false, 'missing');
});

// ---- launchd state: exact normalized states, using REAL `launchctl print` output (sanitized fixtures) ----
import { readFileSync } from 'node:fs';
import { parseLaunchctlPrint, evaluateLaunchdState } from '../ops/check-lib.mjs';
const fixture = name => readFileSync(new URL(`./fixtures/launchctl/${name}`, import.meta.url), 'utf8');
const NOT_RUNNING = fixture('print-not-running.txt'), RUNNING = fixture('print-running.txt');
const verdicts = out => { const p = parseLaunchctlPrint(out); return { p, running: evaluateLaunchdState(p, 'running').ok, stopped: evaluateLaunchdState(p, 'stopped').ok }; };

test('launchd real output: state=not running, no PID → passes the stopped check, fails the running check', () => {
  assert.match(NOT_RUNNING, /^\tstate = not running$/m); assert.doesNotMatch(NOT_RUNNING, /^\tpid = /m);
  assert.match(NOT_RUNNING, /^\t\tstate = active$/m, 'fixture keeps the nested state lines that must be ignored');
  const v = verdicts({ status: 0, stdout: NOT_RUNNING });
  assert.equal(v.p.state, 'not running'); assert.equal(v.p.pid, null);
  assert.equal(v.stopped, true); assert.equal(v.running, false, 'the substring bug: "not running" contains "running"');
});

test('launchd real output: state=running, valid PID → passes the running check, fails the stopped check', () => {
  const v = verdicts({ status: 0, stdout: RUNNING });
  assert.equal(v.p.state, 'running'); assert.equal(v.p.pid, 702); assert.equal(v.p.last_exit, '(never exited)');
  assert.equal(v.running, true); assert.equal(v.stopped, false);
});

test('launchd real output: label not loaded (exit 113, "Could not find service") → stopped passes, running fails', () => {
  const v = verdicts({ status: 113, stdout: '', stderr: 'Bad request.\nCould not find service "com.tantular.virtual-office" in domain for user gui: 501\n' });
  assert.equal(v.p.state, 'not loaded'); assert.equal(v.stopped, true); assert.equal(v.running, false);
});

test('launchd unknown or unparseable output fails verification in both modes', () => {
  const cases = {
    'empty output': { status: 0, stdout: '' },
    'garbage': { status: 0, stdout: 'hello\nworld\n' },
    'top-level state removed (nested "state = active" must not be used)': { status: 0, stdout: RUNNING.replace(/^\tstate = running\n/m, '') },
    'state with extra indentation only': { status: 0, stdout: RUNNING.replace(/^\tstate = running$/m, '\t\tstate = running') },
    'other state string': { status: 0, stdout: NOT_RUNNING.replace(/^\tstate = not running$/m, '\tstate = spawn scheduled') },
    'state casing differs': { status: 0, stdout: RUNNING.replace(/^\tstate = running$/m, '\tstate = Running') },
    'state with suffix': { status: 0, stdout: RUNNING.replace(/^\tstate = running$/m, '\tstate = running (stale)') },
    'other exit status': { status: 5, stdout: '', stderr: 'Input/output error' },
    'exit 113 without the not-found message': { status: 113, stdout: '', stderr: 'Bad request.' },
    'spawn failure': { status: -1, stdout: '', stderr: '' },
  };
  for (const [name, out] of Object.entries(cases)) {
    const v = verdicts(out);
    assert.equal(v.p.state, 'unknown', name);
    assert.equal(v.running, false, `${name}: running`); assert.equal(v.stopped, false, `${name}: stopped`);
  }
});

test('launchd: running requires a valid pid; stopped forbids any pid line', () => {
  for (const bad of ['0', '-1', 'abc', '']) assert.equal(verdicts({ status: 0, stdout: RUNNING.replace(/^\tpid = 702$/m, `\tpid = ${bad}`) }).running, false, `pid "${bad}"`);
  assert.equal(verdicts({ status: 0, stdout: RUNNING.replace(/^\tpid = 702\n/m, '') }).running, false, 'running without a pid line');
  assert.equal(verdicts({ status: 0, stdout: NOT_RUNNING.replace(/^\tstate = not running$/m, '\tstate = not running\n\tpid = 1234') }).stopped, false, 'not running but a pid line present');
});
