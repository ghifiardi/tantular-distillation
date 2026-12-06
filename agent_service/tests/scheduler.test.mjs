// Scheduled workflow creation and persistence: one run per slot (durable, across restarts and
// concurrent ticks), missed/unauthorized/limit outcomes, pending approvals preserved without
// automatic approval, and no duplicate publication across restarts. Zero inference throughout.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { openStore } from '../node/store.mjs';
import { createService } from '../node/server.mjs';
import { createWorkflow } from '../node/workflow/service.mjs';
import { staticPrincipals } from '../node/workflow/principals.mjs';
import { parseSchedules, latestSlot } from '../node/workflow/schedules.mjs';
import { FIXTURES } from '../node/workflow/fixtures.mjs';

const sha = s => createHash('sha256').update(s).digest();
const KEYS = { req: 'k-sched-req-0001', appr: 'k-sched-appr-001', other: 'k-sched-oth-0001' };
const CLIENTS = Object.entries(KEYS).map(([id, k]) => ({ id, digest: sha(k) }));
const PRINCIPALS = () => staticPrincipals([{ id: 'req', tenant: 't', roles: ['requester', 'viewer'] }, { id: 'appr', tenant: 't', roles: ['approver', 'viewer'] }, { id: 'other', tenant: 'u', roles: ['viewer'] }]);
const T0 = Date.parse('2026-11-30T01:00:05Z');
const SCHEDULE = (over = {}) => ({ id: 'harian', every_seconds: 60, anchor: '2026-11-30T01:00:00Z', grace_seconds: 30, fixture_id: 'penjualan-baseline', requested_by: 'req',
  inputs: { ...structuredClone(FIXTURES[0].suggested), narrative: { finance: false, executive: false } }, ...over });
const schedules = (...s) => parseSchedules({ schedules: s }, { fixtures: FIXTURES });

async function start(file, { sched = schedules(SCHEDULE()), clock, principals = PRINCIPALS(), limits = {}, faults } = {}) {
  const store = openStore(file);
  const wf = createWorkflow({ dbFile: file, principals, schedules: sched, schedulerTickMs: 0, clock: () => clock.now, limits, faults: p => faults?.(p) });
  const svc = createService({ store, clients: CLIENTS, limits: { requestsPerMinute: 1e6 }, log: () => {}, extension: wf });
  await new Promise(r => svc.server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${svc.server.address().port}`;
  const call = async (m, p, b, who = 'req') => { const res = await fetch(base + p, { method: m, headers: { authorization: `Bearer ${KEYS[who]}`, 'content-type': 'application/json' }, body: b && JSON.stringify(b) }); const t = await res.text(); let j = null; try { j = JSON.parse(t); } catch { /* text */ } return { status: res.status, json: j }; };
  const until = async (id, pred) => { for (let i = 0; i < 400; i++) { const r = (await call('GET', `/v1/workflow-runs/${id}`)).json; if (pred(r)) return r; await new Promise(x => setTimeout(x, 15)); } throw new Error('timeout'); };
  const db = wf.store.db;
  const count = (sql, ...a) => db.prepare(sql).get(...a).n;
  return { wf, call, until, db, count, principals, stop: async () => { await svc.close(); store.close(); } };
}
const withFile = async fn => { const dir = mkdtempSync(join(tmpdir(), 'sched-')); try { await fn(join(dir, 's.sqlite')); } finally { rmSync(dir, { recursive: true, force: true }); } };

test('schedule validation: no unattended inference, known fixture, bounded interval, zoned anchor', () => {
  assert.equal(schedules(SCHEDULE()).length, 1);
  const bad = [[{ inputs: { ...SCHEDULE().inputs, narrative: { finance: true, executive: false } } }, /no unattended inference/],
    [{ fixture_id: 'nope' }, /fixture_id/], [{ every_seconds: 5 }, /every_seconds/], [{ anchor: '2026-11-30T01:00:00' }, /anchor/],
    [{ inputs: { ...SCHEDULE().inputs, source_id: 'src_x' } }, /without source_id/], [{ extra: 1 }, /unknown/]];
  for (const [over, re] of bad) assert.throws(() => schedules(SCHEDULE(over)), re);
  assert.throws(() => schedules(SCHEDULE(), SCHEDULE()), /unique/);
  const sc = schedules(SCHEDULE())[0];
  assert.equal(latestSlot(sc, Date.parse('2026-11-30T00:59:59Z')), null);
  assert.equal(new Date(latestSlot(sc, Date.parse('2026-11-30T01:02:30Z'))).toISOString(), '2026-11-30T01:02:00.000Z');
});

test('one run per slot: repeated and concurrent ticks never duplicate; the next slot creates exactly one more', async () => withFile(async file => {
  const clock = { now: T0 };
  const t = await start(file, { clock });
  try {
    const [a, b] = await Promise.all([t.wf.schedulerTick(), t.wf.schedulerTick()]);
    assert.equal(a, b, 'overlapping ticks share one pass');
    assert.equal(a[0].result, 'created');
    for (let i = 0; i < 3; i++) assert.equal((await t.wf.schedulerTick())[0].result, 'exists');
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_runs'), 1);
    clock.now += 60_000;
    assert.equal((await t.wf.schedulerTick())[0].result, 'created');
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_runs'), 2);
    const slots = (await t.call('GET', '/v1/workflow-schedules')).json.slots;
    assert.deepEqual(slots.map(s => [s.slot, s.status]), [['2026-11-30T01:01:00.000Z', 'created'], ['2026-11-30T01:00:00.000Z', 'created']]);
    assert.ok(slots.every(s => s.run_id?.startsWith('wfr_')));
    const run = (await t.call('GET', `/v1/workflow-runs/${slots[1].run_id}`)).json;
    assert.equal(run.requested_by, 'req'); assert.deepEqual(run.inputs.narrative, { finance: false, executive: false });
    assert.equal((await t.call('GET', '/v1/workflow-schedules', undefined, 'other')).json.slots.length, 0, 'tenant-scoped');
  } finally { await t.stop(); }
}));

test('two service instances on the same database tick concurrently: still one run per slot', async () => withFile(async file => {
  const clock = { now: T0 };
  const a = await start(file, { clock }), b = await start(file, { clock });
  try {
    const [ra, rb] = await Promise.all([a.wf.schedulerTick(), b.wf.schedulerTick()]);
    assert.deepEqual([ra[0].result, rb[0].result].sort(), ['created', 'exists']);
    assert.equal(a.count('SELECT COUNT(*) AS n FROM wf_runs'), 1);
    assert.equal(a.count('SELECT COUNT(*) AS n FROM sources'), 1, 'the losing instance wrote nothing');
  } finally { await a.stop(); await b.stop(); }
}));

test('durable across restart; a crash before the slot row commits rolls back the run and the source', async () => withFile(async file => {
  const clock = { now: T0 };
  let t = await start(file, { clock, faults: p => { if (p === 'Tsched.before_slot') throw new Error('injected crash'); } });
  await assert.rejects(t.wf.schedulerTick(), /injected crash/);
  assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_runs') + t.count('SELECT COUNT(*) AS n FROM sources') + t.count('SELECT COUNT(*) AS n FROM wf_schedule_slots'), 0, 'all or nothing');
  await t.stop();
  t = await start(file, { clock });
  assert.equal((await t.wf.schedulerTick())[0].result, 'created');
  await t.stop();
  t = await start(file, { clock }); // restart again within the same slot
  try {
    assert.equal((await t.wf.schedulerTick())[0].result, 'exists');
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_runs'), 1);
  } finally { await t.stop(); }
}));

test('missed, unauthorized and active-limit slots are recorded durably and create no run', async () => withFile(async file => {
  const clock = { now: T0 + 45_000 }; // 45 s after the slot, grace 30 s
  const t = await start(file, { clock, limits: { activeRunsPerTenant: 1 } });
  try {
    assert.equal((await t.wf.schedulerTick())[0].result, 'missed');
    clock.now = T0 + 60_000;
    assert.equal((await t.wf.schedulerTick())[0].result, 'created');
    clock.now += 60_000;
    assert.equal((await t.wf.schedulerTick())[0].result, 'skipped_active_limit', 'the first run waits at its gate');
    clock.now += 60_000;
    t.principals.revoke('req', 'requester');
    assert.equal((await t.wf.schedulerTick())[0].result, 'skipped_unauthorized');
    assert.equal((await t.wf.schedulerTick())[0].result, 'exists', 'not retried within the slot');
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_runs'), 1);
    assert.deepEqual(t.db.prepare('SELECT status FROM wf_schedule_slots ORDER BY slot').all().map(r => r.status), ['missed', 'created', 'skipped_active_limit', 'skipped_unauthorized']);
  } finally { await t.stop(); }
}));

test('pending approvals survive restarts and are never approved automatically; publication happens once', async () => withFile(async file => {
  const clock = { now: T0 };
  let t = await start(file, { clock });
  const [{ run_id }] = await t.wf.schedulerTick();
  let r = await t.until(run_id, x => x.steps[3].status === 'awaiting_approval');
  const pending = r.approvals.find(a => a.gate === 4);
  await t.stop();
  for (let i = 0; i < 2; i++) { t = await start(file, { clock }); await t.wf.idle(); if (i === 0) await t.stop(); } // restart twice
  try {
    r = (await t.call('GET', `/v1/workflow-runs/${run_id}`)).json;
    const same = r.approvals.find(a => a.gate === 4);
    assert.equal(same.id, pending.id); assert.equal(same.status, 'requested'); assert.equal(same.expires_at, pending.expires_at);
    assert.equal(t.count("SELECT COUNT(*) AS n FROM wf_audit WHERE event IN ('approval.approved','approval.consumed')"), 0, 'no automatic approval');
    assert.equal((await t.call('POST', `/v1/approvals/${same.id}/decision`, { decision: 'approve', payload_sha256: same.payload_sha256 }, 'appr')).status, 200);
    r = await t.until(run_id, x => x.steps[6].status === 'awaiting_approval');
    const pub = r.approvals.find(a => a.gate === 7);
    assert.equal((await t.call('POST', `/v1/approvals/${pub.id}/decision`, { decision: 'approve', payload_sha256: pub.payload_sha256 }, 'appr')).status, 200);
    r = await t.until(run_id, x => x.status === 'succeeded');
    assert.equal(r.outbox.length, 1);
    assert.equal((await t.call('POST', `/v1/approvals/${pub.id}/decision`, { decision: 'approve', payload_sha256: pub.payload_sha256 }, 'appr')).json.code, 'approval_not_pending');
    await t.stop();
    t = await start(file, { clock }); await t.wf.idle(); t.wf.kick(run_id); await t.wf.idle();
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_outbox WHERE run_id = ?', run_id), 1, 'no duplicate publication after restart');
    // A pending approval that is never decided expires; it is not approved.
    clock.now += 60_000;
    const [{ run_id: second }] = await t.wf.schedulerTick();
    const r2 = await t.until(second, x => x.steps[3].status === 'awaiting_approval');
    clock.now += (r2.approval_ttl_seconds + 1) * 1000;
    const r3 = await t.until(second, x => x.status === 'failed');
    assert.equal(r3.error.code, 'approval_expired'); assert.equal(r3.approvals[0].status, 'expired'); assert.equal(r3.outbox.length, 0);
  } finally { await t.stop(); }
}));

// ---- bounded (OQ) schedules: the window is enforced by the service itself, across restarts and sleep ----------
test('bounded schedule validation: until after the anchor with a zone; max_slots a positive integer', () => {
  const ok = schedules(SCHEDULE({ until: '2026-11-30T01:05:00Z', max_slots: 5 }))[0];
  assert.equal(ok.until_ms, Date.parse('2026-11-30T01:05:00Z')); assert.equal(ok.max_slots, 5);
  for (const [over, re] of [[{ until: '2026-11-30T01:00:00Z' }, /until/], [{ until: '2026-11-30T02:00:00' }, /until/], [{ until: 5 }, /until/], [{ max_slots: 0 }, /max_slots/], [{ max_slots: 1.5 }, /max_slots/]])
    assert.throws(() => schedules(SCHEDULE(over)), re);
  const daily = schedules(SCHEDULE())[0];
  assert.equal(daily.until, undefined, 'an unbounded (daily) schedule is unchanged'); assert.equal(daily.max_slots, undefined);
});

test('bounded schedule: no run at or after the deadline or beyond max_slots, across a restart and a sleep spanning the deadline', async () => withFile(async file => {
  // 1-minute slots from 01:00; until 01:04 → grid 01:00..01:03 (4 slots); grace 30 s.
  const sc = schedules(SCHEDULE({ until: '2026-11-30T01:04:00Z' }))[0];
  const clock = { now: T0 };
  let t = await start(file, { clock, sched: [sc], limits: { activeRunsPerTenant: 100 } });
  try {
    assert.equal((await t.wf.schedulerTick())[0].result, 'created');            // 01:00
    clock.now = Date.parse('2026-11-30T01:01:05Z'); assert.equal((await t.wf.schedulerTick())[0].result, 'created');
  } finally { await t.stop(); }
  t = await start(file, { clock, sched: [sc], limits: { activeRunsPerTenant: 100 } }); // restart: the bound comes from the schedule file again
  try {
    clock.now = Date.parse('2026-11-30T01:02:05Z'); assert.equal((await t.wf.schedulerTick())[0].result, 'created');
  } finally { await t.stop(); }
  // A deadline between grid points (01:03:30): slot 01:03 is in the grid; the machine sleeps from 01:02:50 and wakes at
  // 01:03:45, inside the 300 s grace but after the deadline → recorded skipped_window_closed, never run.
  const wide = schedules(SCHEDULE({ until: '2026-11-30T01:03:30Z', grace_seconds: 300 }))[0];
  t = await start(file, { clock, sched: [wide], limits: { activeRunsPerTenant: 100 } });
  try {
    clock.now = Date.parse('2026-11-30T01:03:45Z');
    const r = (await t.wf.schedulerTick())[0];
    assert.equal(r.result, 'skipped_window_closed', 'inside the grid but past the deadline: recorded, never run');
    assert.equal(r.slot, '2026-11-30T01:03:00.000Z');
    for (const m of ['01:04:05', '01:05:05', '02:00:05']) { clock.now = Date.parse(`2026-11-30T${m}Z`); assert.equal((await t.wf.schedulerTick())[0].result, 'window_closed'); }
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_runs'), 3, 'only the three slots before the deadline created runs');
    assert.equal(t.count("SELECT COUNT(*) AS n FROM wf_schedule_slots WHERE slot >= '2026-11-30T01:03:30.000Z'"), 0, 'nothing recorded outside the grid');
    assert.equal(t.count("SELECT COUNT(*) AS n FROM wf_schedule_slots WHERE run_id IS NOT NULL AND created_at >= '2026-11-30T01:03:30.000Z'"), 0);
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_inference'), 0);
    const view = (await t.call('GET', '/v1/workflow-schedules')).json.schedules[0];
    assert.equal(view.until, '2026-11-30T01:03:30Z');
  } finally { await t.stop(); }
}));

test('bounded schedule: max_slots stops creation even before until', async () => withFile(async file => {
  const sc = schedules(SCHEDULE({ max_slots: 2 }))[0];
  const clock = { now: T0 };
  const t = await start(file, { clock, sched: [sc], limits: { activeRunsPerTenant: 100 } });
  try {
    assert.equal((await t.wf.schedulerTick())[0].result, 'created');
    clock.now += 60_000; assert.equal((await t.wf.schedulerTick())[0].result, 'created');
    clock.now += 60_000; assert.equal((await t.wf.schedulerTick())[0].result, 'window_closed');
    clock.now += 3_600_000; assert.equal((await t.wf.schedulerTick())[0].result, 'window_closed');
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_runs'), 2);
  } finally { await t.stop(); }
}));

test('bounded schedule: the deadline passing while the fixture is ingested creates no run', async () => withFile(async file => {
  const sc = schedules(SCHEDULE({ until: '2026-11-30T01:01:00Z', grace_seconds: 300 }))[0];
  // The tick reads the clock once (before the deadline); every later read (ingest, the in-transaction re-check) is after it.
  let reads = 0, armed = false;
  const clock = { get now() { if (armed && reads++ > 0) return Date.parse('2026-11-30T01:01:00.100Z'); return Date.parse('2026-11-30T01:00:59.900Z'); } };
  const t = await start(file, { clock, sched: [sc], limits: { activeRunsPerTenant: 100 } });
  try {
    armed = true;
    const r = (await t.wf.schedulerTick())[0];
    assert.equal(r.result, 'window_closed_during_ingest');
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_runs'), 0);
    assert.equal(t.count('SELECT COUNT(*) AS n FROM sources'), 0, 'the source insert rolled back with the run');
    assert.equal(t.count('SELECT COUNT(*) AS n FROM wf_schedule_slots'), 0);
    armed = false; reads = 0;
    const later = { now: Date.parse('2026-11-30T01:01:30Z') };
    Object.defineProperty(clock, 'now', { get: () => later.now });
    assert.equal((await t.wf.schedulerTick())[0].result, 'window_closed', 'after the deadline the next tick creates nothing');
  } finally { await t.stop(); }
}));
