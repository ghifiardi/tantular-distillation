// Offline tests for the operational-qualification tools (ops/oq). Real fixtures: a pmset excerpt and the
// launchd service log from 2026-11-29. Backup/restore run on temporary state with a fake HOME.
import test, { after, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync, appendFileSync, existsSync, readdirSync, chmodSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import net from 'node:net';
import { fileURLToPath } from 'node:url';
import { parsePmset, sleepIntervals, classifySlot, percentile, lifecycleTimings, CRITERIA } from '../ops/oq/oq-lib.mjs';
import { openStore } from '../node/store.mjs';
import { createService } from '../node/server.mjs';
import { createWorkflow } from '../node/workflow/service.mjs';
import { staticPrincipals } from '../node/workflow/principals.mjs';
import { parseSchedules } from '../node/workflow/schedules.mjs';
import { FIXTURES } from '../node/workflow/fixtures.mjs';
import { stopTracked, track } from './helpers/procs.mjs';
afterEach(stopTracked); after(stopTracked);

const fx = n => readFileSync(new URL(`./fixtures/oq/${n}`, import.meta.url), 'utf8');
const OPS = p => fileURLToPath(new URL(`../ops/oq/${p}`, import.meta.url));
const node = (script, args, env = process.env) => { try { return { code: 0, out: execFileSync(process.execPath, ['--disable-warning=ExperimentalWarning', script, ...args], { encoding: 'utf8', env }) }; } catch (e) { return { code: e.status, out: `${e.stdout}${e.stderr}` }; } };
const freePort = () => new Promise(r => { const s = net.createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });

test('real power log: the 13:01:00Z slot fell in a 455 s sleep; the run was created 0.6 s after the DarkWake', () => {
  const events = parsePmset(fx('pmset-2026-11-29-excerpt.txt'));
  const iv = sleepIntervals(events);
  const cov = { from: events[0].ms, to: events.at(-1).ms };
  const s = classifySlot({ slotMs: Date.parse('2026-11-29T13:01:00Z'), createdMs: Date.parse('2026-11-29T13:07:29.599Z') }, { intervals: iv, coverage: cov });
  assert.equal(s.class, 'sleep_affected');
  assert.equal(new Date(s.first_wake_ms).toISOString(), '2026-11-29T13:07:29.000Z');
  assert.ok(s.latency_from_first_wake_s >= 0 && s.latency_from_first_wake_s < 1 && s.latency_from_first_wake_s <= CRITERIA.sleep_slot_latency_from_wake_max_s);
  assert.equal(Math.floor(s.latency_s), 389, 'latency from the slot itself: 6 min 29.6 s');
  const longest = iv.find(i => i.from === Date.parse('2026-11-29T19:59:54+07:00'));
  assert.equal((longest.to - longest.from) / 1000, 455);
  // An awake slot inside the full wake from 13:08:45Z, and a slot outside the log's coverage.
  assert.equal(classifySlot({ slotMs: Date.parse('2026-11-29T13:09:00Z'), createdMs: Date.parse('2026-11-29T13:09:20Z') }, { intervals: iv, coverage: { ...cov, to: Date.parse('2026-11-29T13:20:00Z') } }).class, 'awake');
  assert.equal(classifySlot({ slotMs: Date.parse('2026-11-29T15:00:00Z'), createdMs: Date.parse('2026-11-29T15:00:10Z') }, { intervals: iv, coverage: cov }).class, 'unknown');
  assert.ok(events.every(e => ['Sleep', 'Wake', 'DarkWake'].includes(e.kind)) && events.length < fx('pmset-2026-11-29-excerpt.txt').trim().split('\n').length, "'Wake Requests' lines are not wake events");
  assert.equal(percentile([1, 2, 3, 4, 100], 95), 100); assert.equal(percentile([5, 1, 3], 50), 3);
});

test('real launchd log: start→listening, clean shutdowns and two crash recoveries are measured', () => {
  const events = fx('service-launchd-2026-11-29.jsonl').split('\n').filter(Boolean).map(l => JSON.parse(l));
  const L = lifecycleTimings(events);
  assert.equal(L.starts.length, 7); assert.ok(L.starts.every(s => s.seconds <= CRITERIA.start_to_listening_max_s));
  assert.equal(L.shutdowns.length, 6); assert.ok(L.shutdowns.every(s => s.outcome === 'shutdown_complete' && s.seconds <= CRITERIA.shutdown_max_s));
  assert.equal(L.crashes.length, 2);
  assert.deepEqual(L.crashes.map(c => [c.last_event, Math.round(c.to_listening_s)]), [['shutdown_complete', 7], ['shutdown_complete', 7]]);
  assert.equal(L.problems.length, 0);
});

// A temporary state with one published scheduled run, built through the real service code.
async function publishedState(dir) {
  const KEYS = { 'keu-pemohon': 'k-oq-req-000001', 'dir-penyetuju': 'k-oq-appr-00001' };
  const home = join(dir, 'home'); mkdirSync(join(home, '.tantular-virtual-office-demo'), { recursive: true });
  writeFileSync(join(home, '.tantular-virtual-office-demo', 'keys.json'), JSON.stringify(KEYS));
  writeFileSync(join(home, '.tantular-virtual-office-demo', 'clients.json'), JSON.stringify({ clients: [
    { id: 'keu-pemohon', key_sha256: createHash('sha256').update(KEYS['keu-pemohon']).digest('hex'), tenant: 'demo', roles: ['requester', 'viewer'] },
    { id: 'dir-penyetuju', key_sha256: createHash('sha256').update(KEYS['dir-penyetuju']).digest('hex'), tenant: 'demo', roles: ['approver', 'viewer'] }] }));
  const state = join(dir, 'state'); mkdirSync(state);
  const file = join(state, 'service.sqlite');
  const clock = { now: Date.parse('2026-11-30T01:00:05Z') };
  const store = openStore(file);
  const wf = createWorkflow({ dbFile: file, clock: () => clock.now, schedulerTickMs: 0,
    principals: staticPrincipals([{ id: 'keu-pemohon', tenant: 'demo', roles: ['requester', 'viewer'] }, { id: 'dir-penyetuju', tenant: 'demo', roles: ['approver', 'viewer'] }]),
    schedules: parseSchedules({ schedules: [{ id: 'oq', every_seconds: 900, anchor: '2026-11-30T01:00:00Z', grace_seconds: 900, fixture_id: 'penjualan-baseline', requested_by: 'keu-pemohon', inputs: { ...structuredClone(FIXTURES[0].suggested), narrative: { finance: false, executive: false } } }] }, { fixtures: FIXTURES }) });
  const svc = createService({ store, clients: [{ id: 'dir-penyetuju', digest: createHash('sha256').update(KEYS['dir-penyetuju']).digest() }], limits: { requestsPerMinute: 1e6 }, log: () => {}, extension: wf });
  await new Promise(r => svc.server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${svc.server.address().port}`;
  const call = async (m, p, b) => (await fetch(base + p, { method: m, headers: { authorization: `Bearer ${KEYS['dir-penyetuju']}`, 'content-type': 'application/json' }, body: b && JSON.stringify(b) })).json();
  const [{ run_id }] = await wf.schedulerTick();
  for (const gate of [4, 7]) {
    let r; for (let i = 0; i < 200; i++) { r = await call('GET', `/v1/workflow-runs/${run_id}`); if (r.steps[gate - 1].status === 'awaiting_approval') break; await new Promise(x => setTimeout(x, 15)); }
    const ap = r.approvals.find(a => a.gate === gate);
    await call('POST', `/v1/approvals/${ap.id}/decision`, { decision: 'approve', payload_sha256: ap.payload_sha256 });
  }
  for (let i = 0; i < 200 && (await call('GET', `/v1/workflow-runs/${run_id}`)).status !== 'succeeded'; i++) await new Promise(x => setTimeout(x, 15));
  await svc.close(); store.close();
  return { state, home, run_id };
}

test('backup is online, verified and manifest-described; restore runs in scratch and verifies through the API; tampering is caught', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-'));
  try {
    const { state, home, run_id } = await publishedState(dir);
    const env = { ...process.env, HOME: home };
    assert.match(node(OPS('oq-backup.mjs'), ['--state-dir', state, '--out', join(state, 'bk')], env).out, /refusing: the backup must not be inside the state directory/);
    const bk = join(dir, 'backup');
    let r = node(OPS('oq-backup.mjs'), ['--state-dir', state, '--out', bk], env);
    assert.equal(r.code, 0, r.out);
    for (const l of ['PASS  backup integrity_check: ok', 'PASS  audit sequence contiguous', 'PASS  every stored artifact matches its sha256', 'PASS  zero inference rows: 0']) assert.ok(r.out.includes(l), `${l}\n${r.out}`);
    const manifest = JSON.parse(readFileSync(join(bk, 'manifest.json'), 'utf8'));
    assert.deepEqual(manifest.published_runs, [run_id]); assert.equal(manifest.counts.wf_outbox, 1);
    assert.ok(!manifest.files.includes('keys.json') && manifest.files.includes('clients.digests.json'), 'raw keys are never copied');
    const br = JSON.parse(readFileSync(join(bk, 'backup-report.json'), 'utf8'));
    assert.ok(br.checks.length === 6 && br.checks.every(c => c.ok === true), 'backup checks are saved for C10');
    const sumsSha = createHash('sha256').update(readFileSync(join(bk, 'SHA256SUMS'))).digest('hex');
    assert.equal(br.sums_sha256, sumsSha, 'backup report binds its SHA256SUMS (V1)'); assert.equal(br.out_dir, bk);
    const port = await freePort();
    r = node(OPS('oq-restore-verify.mjs'), ['--backup', bk, '--port', String(port), '--live-state-dir', state], env);
    assert.equal(r.code, 0, r.out);
    for (const l of ['PASS  backup files match SHA256SUMS', 'PASS  restored row counts equal the manifest', 'PASS  restored service starts and listens', 'PASS  restored service: inference disabled',
      `PASS  run ${run_id.slice(0, 12)} restored as published`, `PASS  run ${run_id.slice(0, 12)}: exactly one outbox row, digest preserved`, `PASS  run ${run_id.slice(0, 12)}: every artifact served with its stored digest`,
      'PASS  restored service shuts down cleanly', `PASS  port ${port} is free after the restore test`, 'PASS  zero inference rows after the restore test']) assert.ok(r.out.includes(l), `${l}\n${r.out}`);
    const rr = JSON.parse(readFileSync(join(bk, 'restore-report.json'), 'utf8'));
    assert.equal(rr.sums_sha256, sumsSha, 'restore report binds the SHA256SUMS it verified (V1)'); assert.equal(rr.backup, bk);
    // The analyzer accepts this pair for C10 only from the same directory.
    const log0 = join(dir, 'empty.log'); writeFileSync(log0, '');
    const an = d => JSON.parse((node(OPS('oq-analyze.mjs'), ['--state-dir', state, '--log', log0, '--backup', d, '--out', join(dir, 'c10.json')]), readFileSync(join(dir, 'c10.json'), 'utf8'))).criteria.find(c => c.id === 'C10');
    assert.equal(an(bk).status, 'PASS');
    const other = join(dir, 'other-backup'); mkdirSync(other);
    for (const f of ['backup-report.json', 'restore-report.json', 'SHA256SUMS']) writeFileSync(join(other, f), readFileSync(join(bk, f)));
    assert.equal(an(other).status, 'FAIL', 'reports copied into another directory do not pass');
    // Tamper: one appended byte must fail the checksum before anything starts.
    appendFileSync(join(bk, 'service.sqlite'), Buffer.from([0]));
    r = node(OPS('oq-restore-verify.mjs'), ['--backup', bk, '--port', String(port), '--live-state-dir', state], env);
    assert.equal(r.code, 1); assert.match(r.out, /FAIL  backup files match SHA256SUMS: service\.sqlite/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

// ---- restore child lifetime (item 5): it never outlives the verifier -------------------------------------
const portBusy = port => new Promise(r => { const s = net.createConnection({ port, host: '127.0.0.1' }); s.once('connect', () => { s.destroy(); r(true); }); s.once('error', () => r(false)); });
const waitFor = async (pred, ms) => { for (const end = Date.now() + ms; Date.now() < end;) { if (await pred()) return true; await new Promise(r => setTimeout(r, 50)); } return false; };

test('restore test: SIGTERM, SIGINT, parent loss and errors all stop the throwaway service and free its port', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-rv-'));
  try {
    const { state, home } = await publishedState(dir);
    const env = { ...process.env, HOME: home };
    const bk = join(dir, 'backup');
    assert.equal(node(OPS('oq-backup.mjs'), ['--state-dir', state, '--out', bk], env).code, 0);
    for (const [sig, code] of [['SIGTERM', 143], ['SIGINT', 130]]) {
      const port = await freePort();
      const v = track(spawn(process.execPath, ['--disable-warning=ExperimentalWarning', OPS('oq-restore-verify.mjs'), '--backup', bk, '--port', String(port), '--live-state-dir', state, '--hold-ms', '30000'], { env, stdio: ['ignore', 'pipe', 'pipe'] }));
      let out = ''; v.stdout.on('data', d => { out += d; });
      assert.ok(await waitFor(() => out.includes('every artifact served'), 15_000), out);
      assert.equal(await portBusy(port), true, 'throwaway service is up');
      v.kill(sig);
      const ex = await new Promise(r => v.on('exit', (c, s) => r({ c, s })));
      assert.equal(ex.c, code, `${sig}: ${out}`);
      assert.equal(await portBusy(port), false, `${sig}: port free as soon as the verifier has exited`);
      const rep = JSON.parse(readFileSync(join(bk, 'restore-report.json'), 'utf8'));
      assert.equal(rep.interrupted, sig); assert.equal(rep.port_free, true);
      assert.ok(rep.results.some(x => x.ok === false && x.name === `interrupted by ${sig}`), 'an interrupted run is recorded as a failure, never as verified');
    }
    // Parent loss: the verifier is killed outright; the child notices (AGENT_SUPERVISOR_PID) and shuts down.
    {
      const port = await freePort();
      const v = track(spawn(process.execPath, ['--disable-warning=ExperimentalWarning', OPS('oq-restore-verify.mjs'), '--backup', bk, '--port', String(port), '--live-state-dir', state, '--hold-ms', '30000'], { env, stdio: ['ignore', 'pipe', 'ignore'] }));
      let out = ''; v.stdout.on('data', d => { out += d; });
      assert.ok(await waitFor(() => out.includes('every artifact served'), 15_000), out);
      v.kill('SIGKILL');
      await new Promise(r => v.on('exit', r));
      assert.ok(await waitFor(async () => !(await portBusy(port)), 6_000), 'orphaned throwaway service stopped itself after its parent was killed');
    }
    // Error path: the API checks throw (no key for the viewer); the child is still stopped and the port freed.
    {
      const port = await freePort();
      const keys = join(dir, 'nokeys.json'); writeFileSync(keys, '{}');
      const r = node(OPS('oq-restore-verify.mjs'), ['--backup', bk, '--port', String(port), '--live-state-dir', state, '--keys', keys], env);
      assert.equal(r.code, 1, r.out);
      assert.match(r.out, /FAIL {2}restore verification ran without error/);
      assert.match(r.out, /PASS {2}restored service shuts down cleanly/);
      assert.match(r.out, new RegExp(`PASS  port ${port} is free after the restore test`));
      assert.equal(await portBusy(port), false);
    }
  } finally { await stopTracked(); rmSync(dir, { recursive: true, force: true }); }
});

// ---- analyzer CLI: exit codes and the expected grid --------------------------------------------------------
const pmLine = (iso, kind) => { const d = new Date(Date.parse(iso) + 7 * 3600_000).toISOString(); return `${d.slice(0, 10)} ${d.slice(11, 19)} +0700 ${kind.padEnd(19)}\tsynthetic`; };

test('analyzer: a baseline reports INSUFFICIENT EVIDENCE (exit 3), never success; an unreadable input is an execution error (exit 2)', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-an-'));
  try {
    const { state } = await publishedState(dir);
    const log = join(dir, 'service.log'); writeFileSync(log, fx('service-launchd-2026-11-29.jsonl'));
    const pm = join(dir, 'pmset.txt'); writeFileSync(pm, `# captured_at 2026-11-30T02:00:00Z\n${pmLine('2026-11-30T00:55:00Z', 'Wake')}\n`);
    let r = node(OPS('oq-analyze.mjs'), ['--state-dir', state, '--log', log, '--pmset', pm, '--out', join(dir, 'oq.json')]);
    assert.equal(r.code, 3, r.out);
    assert.match(r.out, /BASELINE ONLY \(no OQ window\): not a qualification verdict\./);
    assert.doesNotMatch(r.out, /OQ QUALIFIED|OQ NOT QUALIFIED/, 'a baseline states no qualification verdict either way');
    assert.match(r.out, /INSUFFICIENT EVIDENCE \(baseline\) +C1 /); assert.match(r.out, /INSUFFICIENT EVIDENCE \(baseline\) +C9 /); assert.match(r.out, /INSUFFICIENT EVIDENCE \(baseline\) +C10 /);
    assert.match(r.out, /PASS \(baseline\) +C8 integrity/);
    assert.match(r.out, /INSUFFICIENT EVIDENCE \(baseline\) +C4 /, 'one run is not enough for a p95 (V2)');
    assert.doesNotMatch(r.out, /^PASS +C/m, 'no unscoped PASS line without a window');
    const res = JSON.parse(readFileSync(join(dir, 'oq.json'), 'utf8'));
    assert.equal(res.overall, 'INSUFFICIENT_EVIDENCE'); assert.equal(res.criteria.length, 11);
    assert.equal(res.scope, 'baseline');
    r = node(OPS('oq-analyze.mjs'), ['--state-dir', state, '--log', log, '--pmset', join(dir, 'missing.txt')]);
    assert.equal(r.code, 2); assert.match(r.out, /EXECUTION ERROR/);
    r = node(OPS('oq-analyze.mjs'), ['--state-dir', join(dir, 'nostate'), '--log', log, '--pmset', pm]);
    assert.equal(r.code, 2); assert.match(r.out, /EXECUTION ERROR.*state database not found/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('analyzer with a window: a slot the scheduler never recorded while awake is shown and fails C3 (exit 1)', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-gr-'));
  try {
    const file = join(dir, 'service.sqlite');
    const schedule = { id: 'oq-penjualan-15m', every_seconds: 900, anchor: '2026-11-20T00:00:00.000Z', until: '2026-11-20T01:00:00.000Z', max_slots: 4, grace_seconds: 900, fixture_id: 'penjualan-baseline', requested_by: 'keu-pemohon',
      inputs: { ...structuredClone(FIXTURES[0].suggested), narrative: { finance: false, executive: false } } };
    const clock = { now: Date.parse('2026-11-20T00:00:04Z') };
    const store = openStore(file);
    const wf = createWorkflow({ dbFile: file, clock: () => clock.now, schedulerTickMs: 0, limits: { activeRunsPerTenant: 100 },
      principals: staticPrincipals([{ id: 'keu-pemohon', tenant: 'demo', roles: ['requester', 'viewer'] }]), schedules: parseSchedules({ schedules: [schedule] }, { fixtures: FIXTURES }) });
    for (const t of ['00:00:04', '00:15:04', '00:45:04']) { clock.now = Date.parse(`2026-11-20T${t}Z`); assert.equal((await wf.schedulerTick())[0].result, 'created'); } // 00:30 never ticked
    await new Promise(r => setTimeout(r, 300)); await wf.close?.(); store.close();
    const window = { version: 1, schedule_id: schedule.id, schedule, anchor: schedule.anchor, until: schedule.until, max_slots: 4, every_seconds: 900, grace_seconds: 900, started_at: '2026-11-19T23:55:00.000Z',
      conditions: [{ id: 'A', from: schedule.anchor, to: '2026-11-20T00:30:00.000Z' }, { id: 'B', from: '2026-11-20T00:30:00.000Z', to: schedule.until }],
      baseline: { at: '2026-11-19T23:55:00.000Z', log_bytes: 0, db_bytes: 0 } };
    writeFileSync(join(dir, 'window.json'), JSON.stringify(window));
    const log = join(dir, 'service.log'); writeFileSync(log, '');
    const pm = join(dir, 'pm.txt'); writeFileSync(pm, `# captured_at 2026-11-20T03:00:00Z\n${pmLine('2026-11-19T23:00:00Z', 'Wake')}\n`);
    const r = node(OPS('oq-analyze.mjs'), ['--state-dir', dir, '--log', log, '--pmset', pm, '--window', join(dir, 'window.json'), '--now', '2026-11-20T03:00:00Z', '--out', join(dir, 'a.json')]);
    assert.equal(r.code, 1, r.out);
    assert.match(r.out, /FAIL +C3 expected slot grid complete and covered/);
    assert.match(r.out, /no unrecorded slot while the machine was awake \(scheduler failure\): 2026-11-20T00:30:00.000Z awake 900 s/);
    assert.match(r.out, /OQ NOT QUALIFIED: \d+ criterion\/criteria FAIL/);
    const a = JSON.parse(readFileSync(join(dir, 'a.json'), 'utf8'));
    assert.deepEqual(a.slots.map(s => [s.slot.slice(11, 16), s.status, s.condition]), [['00:00', 'created', 'A'], ['00:15', 'created', 'A'], ['00:30', 'unrecorded', 'B'], ['00:45', 'created', 'B']]);
    assert.deepEqual(a.by_condition, { A: { awake: 2 }, B: { unrecorded_unexplained: 1, awake: 1 } });
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('analyzer: an observation ending before the deadline is never qualified, and --now in the future is an execution error', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-end-'));
  try {
    const file = join(dir, 'service.sqlite');
    const schedule = { id: 'oq-penjualan-15m', every_seconds: 900, anchor: '2026-11-20T00:00:00.000Z', until: '2026-11-20T00:30:00.000Z', max_slots: 2, grace_seconds: 900, fixture_id: 'penjualan-baseline', requested_by: 'keu-pemohon',
      inputs: { ...structuredClone(FIXTURES[0].suggested), narrative: { finance: false, executive: false } } };
    const clock = { now: 0 };
    const store = openStore(file);
    const wf = createWorkflow({ dbFile: file, clock: () => clock.now, schedulerTickMs: 0, limits: { activeRunsPerTenant: 100 },
      principals: staticPrincipals([{ id: 'keu-pemohon', tenant: 'demo', roles: ['requester', 'viewer'] }]), schedules: parseSchedules({ schedules: [schedule] }, { fixtures: FIXTURES }) });
    for (const t of ['00:00:04', '00:15:04']) { clock.now = Date.parse(`2026-11-20T${t}Z`); assert.equal((await wf.schedulerTick())[0].result, 'created'); }
    await new Promise(r => setTimeout(r, 300)); await wf.close?.(); store.close();
    writeFileSync(join(dir, 'window.json'), JSON.stringify({ version: 1, schedule_id: schedule.id, schedule, anchor: schedule.anchor, until: schedule.until, max_slots: 2, every_seconds: 900, grace_seconds: 900, started_at: '2026-11-19T23:55:00.000Z',
      conditions: [{ id: 'A', from: schedule.anchor, to: schedule.until }], baseline: { at: '2026-11-19T23:55:00.000Z', log_bytes: 0, db_bytes: 0 } }));
    const log = join(dir, 'service.log'); writeFileSync(log, '');
    const pm = join(dir, 'pm.txt'); writeFileSync(pm, `# captured_at 2026-11-20T00:29:59Z\n${pmLine('2026-11-19T23:00:00Z', 'Wake')}\n`);
    const run = now => node(OPS('oq-analyze.mjs'), ['--state-dir', dir, '--log', log, '--pmset', pm, '--window', join(dir, 'window.json'), '--now', now, '--out', join(dir, 'a.json')]);
    // Both slots recorded before the deadline; the power log ends one second before it, although the analysis runs later.
    let r = run('2026-11-20T01:00:00Z');
    assert.notEqual(r.code, 0, r.out); assert.doesNotMatch(r.out, /OQ QUALIFIED/);
    assert.match(r.out, /observed through 2026-11-20T00:29:59.000Z/);
    assert.match(r.out, /MISS  observation reaches the deadline .*observed through 2026-11-20T00:29:59.000Z \(last power-log capture\); until 2026-11-20T00:30:00.000Z/);
    const a = JSON.parse(readFileSync(join(dir, 'a.json'), 'utf8'));
    assert.equal(a.slots.filter(s => s.status === 'pending').length, 0, 'nothing pending, yet not observed to the end');
    r = run(new Date(Date.now() + 3_600_000).toISOString());
    assert.equal(r.code, 2); assert.match(r.out, /EXECUTION ERROR.*--now is in the future/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

// ---- window tool (item 1) ----------------------------------------------------------------------------------
function fakeInstall(dir) {
  const base = join(dir, 'base'); mkdirSync(join(base, 'state'), { recursive: true }); mkdirSync(join(base, 'logs'));
  const daily = `${JSON.stringify({ schedules: [{ id: 'terkendali-penjualan', every_seconds: 86400, anchor: '2026-11-29T13:01:00.000Z', grace_seconds: 900, fixture_id: 'penjualan-baseline', requested_by: 'keu-pemohon',
    inputs: { ...structuredClone(FIXTURES[0].suggested), narrative: { finance: false, executive: false } } }] }, null, 1)}\n`;
  writeFileSync(join(base, 'schedules.json'), daily);
  writeFileSync(join(base, 'logs', 'service.log'), `${JSON.stringify({ ts: '2026-11-29T12:00:00.000Z', event: 'schedules', file_sha256: createHash('sha256').update(daily).digest('hex') })}\n`);
  openStore(join(base, 'state', 'service.sqlite')).close();
  const plist = join(dir, 'fake.plist'); writeFileSync(plist, '<plist>ProcessType Background</plist>\n');
  return { base, daily, plist, args: ['--base', base, '--plist', plist] };
}

test('window tool: bounded start (≤ 48 h, ≤ 192 slots), byte-identical restoration, and restoration reported pending until reloaded', () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-win-'));
  try {
    const { base, daily, plist, args } = fakeInstall(dir);
    const W = (...a) => node(OPS('oq-window.mjs'), [...a, ...args]);
    assert.match(W('start', '--hours', '49').out, /--hours must be > 0 and ≤ 48/);
    assert.match(W('start', '--every-minutes', '10').out, /288 slots; the maximum is 192/);
    assert.match(W('status').out, /no OQ window has been started/);
    let r = W('start', '--now', '2026-12-01T00:00:00Z');
    assert.equal(r.code, 0, r.out);
    const w = JSON.parse(readFileSync(join(base, 'oq', 'window.json'), 'utf8'));
    assert.equal(w.max_slots, 192); assert.equal(w.anchor, '2026-12-01T00:05:00.000Z'); assert.equal(w.until, '2026-12-03T00:05:00.000Z');
    assert.deepEqual(w.conditions.map(c => [c.id, c.from, c.to]), [['A', '2026-12-01T00:05:00.000Z', '2026-12-02T00:05:00.000Z'], ['B', '2026-12-02T00:05:00.000Z', '2026-12-03T00:05:00.000Z']]);
    assert.equal(readFileSync(join(base, 'oq', 'schedules.original.json'), 'utf8'), daily, 'original preserved byte for byte');
    const oq = JSON.parse(readFileSync(join(base, 'schedules.json'), 'utf8')).schedules;
    assert.deepEqual(oq.map(s => [s.id, s.until, s.max_slots]), [['oq-penjualan-15m', w.until, 192]], 'the service itself enforces the bound');
    assert.match(r.out, /caffeinate -i -t 86700/);
    assert.equal(readFileSync(plist, 'utf8'), '<plist>ProcessType Background</plist>\n', 'plist untouched');
    assert.match(W('start').out, /one window at a time/);
    const status = now => JSON.parse(W('status', '--now', now).out);
    assert.equal(status('2026-12-01T00:01:00Z').state, 'prepared');
    appendFileSync(join(base, 'logs', 'service.log'), `${JSON.stringify({ ts: '2026-12-01T00:02:00.000Z', event: 'schedules', file_sha256: w.oq_schedule_sha256 })}\n`);
    assert.equal(status('2026-12-01T00:03:00Z').state, 'active');
    assert.equal(W('status', '--now', '2026-12-01T00:03:00Z', '--expect', 'restored').code, 1);
    assert.equal(status('2026-12-03T00:05:00Z').state, 'deadline_passed_restoration_pending');
    assert.match(W('restore', '--reason', 'completed', '--now', '2026-12-02T00:00:00Z').out, /use --reason aborted/);
    // Tampered preserved copy: refuse rather than restore something else.
    const copy = join(base, 'oq', 'schedules.original.json');
    writeFileSync(copy, daily.replace('86400', '3600'));
    assert.equal(W('restore', '--reason', 'aborted', '--now', '2026-12-02T00:00:00Z').code, 1);
    writeFileSync(copy, daily);
    r = W('restore', '--reason', 'aborted', '--now', '2026-12-02T00:00:00Z');
    assert.equal(r.code, 0, r.out);
    assert.equal(readFileSync(join(base, 'schedules.json'), 'utf8'), daily, 'byte-identical restoration');
    assert.equal(status('2026-12-02T00:00:30Z').state, 'restored_reload_pending');
    appendFileSync(join(base, 'logs', 'service.log'), `${JSON.stringify({ ts: '2026-12-02T00:01:00.000Z', event: 'schedules', file_sha256: createHash('sha256').update(daily).digest('hex') })}\n`);
    const fin = status('2026-12-02T00:02:00Z');
    assert.equal(fin.state, 'restored'); assert.equal(fin.restore_reason, 'aborted'); assert.equal(fin.plist_unchanged, true);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

// ---- drill recorder (items 4, 6) ---------------------------------------------------------------------------
function fakeCheck(dir) {
  const f = join(dir, 'fake-check.mjs');
  writeFileSync(f, `import { writeFileSync } from 'node:fs';
const a = process.argv.slice(2), memo = a[a.indexOf('--memo') + 1];
const restart = a.includes('--restart-only');
const ids = (restart ? process.env.FAKE_PENDING_AFTER : process.env.FAKE_PENDING_BEFORE) ?? '';
writeFileSync(memo, JSON.stringify({ pending: ids ? ids.split(',').map(id => ({ id })) : [] }));
console.log((restart ? 'restart-only ' : 'baseline ') + 'check');
process.exit(Number((restart ? process.env.FAKE_POST_EXIT : process.env.FAKE_PRE_EXIT) ?? 0));\n`);
  return f;
}

test('drill recorder: recovery from the issued time; approvals compared; failures and open drills are explicit', () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-dr-'));
  try {
    const { base, args } = fakeInstall(dir);
    assert.equal(node(OPS('oq-window.mjs'), ['start', ...args]).code, 0);
    const chk = fakeCheck(dir), log = join(base, 'logs', 'service.log');
    const D = (env, ...a) => node(OPS('oq-drill.mjs'), [...a, '--base', base, '--check-script', chk, '--wait-seconds', '2'], { ...process.env, ...env });
    const drills = join(base, 'oq', 'drills');
    const latest = () => JSON.parse(readFileSync(join(drills, readdirSync(drills).filter(f => /^drill-.*-(crash|graceful)\.json$/.test(f)).sort().at(-1)), 'utf8'));
    let r, rec;
    // a. the action itself failed (e.g. launchctl error) and the service never came back.
    assert.equal(D({}, 'begin', '--kind', 'crash').code, 0);
    r = D({}, 'end', '--command-exit', '113');
    assert.equal(r.code, 1); rec = latest(); assert.equal(rec.command_exit, 113); assert.equal(rec.recovery_s, null); assert.match(r.out, /NOT listening within 2 s/);
    // b. an unhealthy baseline refuses the drill before any action (no issued_at).
    r = D({ FAKE_PRE_EXIT: '1' }, 'begin', '--kind', 'crash');
    assert.equal(r.code, 1); assert.match(r.out, /do not run the action/);
    rec = latest(); assert.equal(rec.status, 'precheck_failed'); assert.equal(rec.issued_at, undefined);
    // 1. crash drill, pending approval preserved, listening 12 s after the issue.
    r = D({ FAKE_PENDING_BEFORE: 'ap1' }, 'begin', '--kind', 'crash');
    assert.equal(r.code, 0, r.out);
    assert.match(D({}, 'begin', '--kind', 'graceful').out, /another drill is open/);
    const issued = Date.parse(latest().issued_at);
    const ev = (s, event, pid) => `${JSON.stringify({ ts: new Date(issued + s * 1000).toISOString(), event, pid })}\n`;
    appendFileSync(log, ev(2, 'schedule_slot', 5) + ev(6, 'supervisor_started', 50) + ev(12, 'listening', 51));
    r = D({ FAKE_PENDING_AFTER: 'ap1' }, 'end', '--command-exit', '0');
    assert.equal(r.code, 0, r.out);
    rec = latest();
    assert.equal(rec.status, 'ended'); assert.equal(rec.recovery_s, 12); assert.equal(rec.supervisor_pid, 50); assert.deepEqual(rec.pending_before, ['ap1']); assert.equal(rec.ok, true);
    assert.ok(!existsSync(join(drills, 'open.json')));
    // 2. approvals changed across the restart → recorded as failed, exit 1.
    assert.equal(D({ FAKE_PENDING_BEFORE: 'ap1,ap2' }, 'begin', '--kind', 'graceful').code, 0);
    appendFileSync(log, `${JSON.stringify({ ts: new Date(Date.parse(latest().issued_at) + 100).toISOString(), event: 'listening', pid: 61 })}\n`);
    r = D({ FAKE_PENDING_AFTER: 'ap1', FAKE_POST_EXIT: '1' }, 'end', '--command-exit', '0');
    assert.equal(r.code, 1, r.out); rec = latest(); assert.equal(rec.ok, false); assert.equal(rec.post_check_exit, 1);
    assert.match(D({}, 'end', '--command-exit', '0').out, /no open drill/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

// ---- Phase scripts (items 5, 6): failures propagate and stop dependent steps -----------------------------
test('phase 0 script: baseline + isolated restore; the installation and its check baseline are unchanged; failures stop later steps', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-p0-'));
  try {
    const { state, home } = await publishedState(dir);
    const base = join(dir, 'base'); mkdirSync(base);
    writeFileSync(join(base, 'schedules.json'), '{"schedules":[]}\n'); writeFileSync(join(base, 'check-last.json'), '{"pending":[{"id":"keep-me"}]}');
    const plist = join(dir, 'p.plist'); writeFileSync(plist, '<plist/>');
    const log = join(dir, 'service.log'); writeFileSync(log, fx('service-launchd-2026-11-29.jsonl'));
    const pmBin = join(dir, 'fake-pmset'); writeFileSync(pmBin, `#!/bin/sh\ncat '${fileURLToPath(new URL('./fixtures/oq/pmset-2026-11-29-excerpt.txt', import.meta.url))}'\n`); chmodSync(pmBin, 0o755);
    const failPm = join(dir, 'fail-pmset'); writeFileSync(failPm, '#!/bin/sh\necho boom >&2\nexit 7\n'); chmodSync(failPm, 0o755);
    const env = o => ({ ...process.env, HOME: home, NODE: process.execPath, OQ_BASE: base, OQ_STATE_DIR: state, OQ_LOG: log, OQ_PLIST: plist, OQ_CHECK_SCRIPT: fakeCheck(dir), OQ_PMSET_BIN: pmBin, OQ_RESTORE_PORT: String(o.port ?? 1), ...o });
    const run = e => spawnSync('bash', [OPS('oq-phase0.sh')], { env: e, encoding: 'utf8' });
    const phaseDir = out => /Phase 0 folder: (.+)/.exec(out)[1];
    const steps = d => readFileSync(join(d, 'steps.txt'), 'utf8');
    // Happy path.
    let r = run(env({ port: await freePort() }));
    assert.equal(r.status, 0, r.stdout + r.stderr);
    let d = phaseDir(r.stdout);
    assert.match(steps(d), /^check 0\nbackup 0\nrestore 0\npmset 0\nanalyze 3\n/m, 'insufficient evidence (3) is expected for a baseline and does not stop the phase');
    assert.match(r.stdout, /PHASE 0 COMPLETE/);
    assert.equal(readFileSync(join(base, 'check-last.json'), 'utf8'), '{"pending":[{"id":"keep-me"}]}', 'the installation\'s check baseline is not overwritten');
    assert.ok(existsSync(join(d, 'check-memo.json')), 'Phase 0 used its own memo');
    assert.ok(existsSync(join(d, 'backup', 'restore-report.json')), 'the restore test ran on the backup this phase created');
    assert.equal(JSON.parse(readFileSync(join(d, 'backup', 'restore-report.json'), 'utf8')).backup, join(d, 'backup'));
    // A failing check stops before the backup.
    await new Promise(x => setTimeout(x, 1100)); // distinct stamp
    r = run(env({ FAKE_PRE_EXIT: '1' }));
    assert.equal(r.status, 1); d = phaseDir(r.stdout);
    assert.equal(steps(d).split('\n')[0], 'check 1'); assert.match(steps(d), /STOPPED at check \(exit 1\)/); assert.ok(!existsSync(join(d, 'backup')));
    // A failing backup stops before the restore test.
    await new Promise(x => setTimeout(x, 1100));
    r = run(env({ OQ_STATE_DIR: join(dir, 'no-state') }));
    assert.notEqual(r.status, 0); d = phaseDir(r.stdout);
    assert.doesNotMatch(steps(d), /^restore /m); assert.match(steps(d), /STOPPED at backup/);
    // A failing power-log capture stops before the analysis.
    await new Promise(x => setTimeout(x, 1100));
    r = run(env({ OQ_PMSET_BIN: failPm, port: await freePort() }));
    assert.equal(r.status, 1); d = phaseDir(r.stdout);
    assert.match(steps(d), /pmset 1\nSTOPPED at pmset/); assert.doesNotMatch(steps(d), /^analyze /m);
    // An analysis execution error is distinguished from insufficient evidence.
    await new Promise(x => setTimeout(x, 1100));
    r = run(env({ OQ_LOG: join(dir, 'missing.log'), port: await freePort() }));
    assert.equal(r.status, 2, r.stdout + r.stderr); d = phaseDir(r.stdout);
    assert.match(steps(d), /analyze 2\nSTOPPED at analyze \(exit 2\): EXECUTION ERROR/);
    assert.equal(readFileSync(join(base, 'check-last.json'), 'utf8'), '{"pending":[{"id":"keep-me"}]}');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('power-log capture: a failing pmset writes nothing and exits 1; a capture carries its time', () => {
  const dir = mkdtempSync(join(tmpdir(), 'oq-pm-'));
  try {
    const bad = join(dir, 'bad'); writeFileSync(bad, '#!/bin/sh\nexit 3\n'); chmodSync(bad, 0o755);
    let r = node(OPS('oq-capture-pmset.mjs'), ['--out-dir', join(dir, 'o'), '--pmset-bin', bad]);
    assert.equal(r.code, 1); assert.ok(!existsSync(join(dir, 'o')));
    const empty = join(dir, 'empty'); writeFileSync(empty, '#!/bin/sh\necho nothing\n'); chmodSync(empty, 0o755);
    assert.equal(node(OPS('oq-capture-pmset.mjs'), ['--out-dir', join(dir, 'o'), '--pmset-bin', empty]).code, 1);
    const good = join(dir, 'good'); writeFileSync(good, `#!/bin/sh\ncat '${fileURLToPath(new URL('./fixtures/oq/pmset-2026-11-29-excerpt.txt', import.meta.url))}'\n`); chmodSync(good, 0o755);
    r = node(OPS('oq-capture-pmset.mjs'), ['--out-dir', join(dir, 'o'), '--pmset-bin', good]);
    assert.equal(r.code, 0, r.out);
    const f = readdirSync(join(dir, 'o'))[0];
    assert.match(readFileSync(join(dir, 'o', f), 'utf8'), /^# captured_at \d{4}-\d{2}-\d{2}T/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
