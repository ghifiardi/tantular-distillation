// Regression tests for the OQ analysis logic (ops/oq/oq-lib.mjs), one per failure case found in review:
// coverage to capture time, first-vs-last wake, missed-slot validation, window growth deltas, merged rotated
// power logs, C9 drills, empty evidence never passing, the expected slot grid, condition attribution,
// crash recovery from the drill's issue time, and the window lifecycle (restoration pending).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { CRITERIA, PASS, FAIL, INSUFFICIENT, parsePmset, mergePowerLogs, sleepIntervals, classifySlot, checkMissed, checkUnrecorded, joinGrid, tallyByCondition,
  lifecycleTimings, recoveryAfter, evaluateCriteria, exitCodeFor, judge, windowStatus, REQUIRED_BACKUP_CHECKS, REQUIRED_RESTORE_CHECKS, requiredRestoreRunChecks } from '../ops/oq/oq-lib.mjs';
import { parseSchedules, slotGrid } from '../node/workflow/schedules.mjs';
import { FIXTURES } from '../node/workflow/fixtures.mjs';

const fx = n => readFileSync(new URL(`./fixtures/oq/${n}`, import.meta.url), 'utf8');
const T = s => Date.parse(s);
const line = (iso, kind) => { // a pmset line in local +0700 format
  const d = new Date(T(iso) + 7 * 3600_000).toISOString();
  return `${d.slice(0, 10)} ${d.slice(11, 19)} +0700 ${kind.padEnd(19)}\tsynthetic`;
};
const RUN = 'wfr_0123456789abcdef';
const fullBackupChecks = () => REQUIRED_BACKUP_CHECKS.map(name => ({ ok: true, name }));
const fullRestoreChecks = (runs = [RUN]) => [...REQUIRED_RESTORE_CHECKS.map(n => (n instanceof RegExp ? 'port 8795 is free after the restore test' : n)), ...runs.flatMap(requiredRestoreRunChecks)].map(name => ({ ok: true, name }));
const power = text => { const m = mergePowerLogs([{ name: 'p', text }]); return { intervals: sleepIntervals(m.events), coverage: m.coverage, merged: m }; };

test('defect 1: a long awake period after the last power event is covered up to the capture time', () => {
  const body = [line('2026-12-01T00:00:00Z', 'Wake')].join('\n');
  const withCapture = power(`# captured_at 2026-12-02T00:00:00Z\n${body}\n`);
  const slot = { slotMs: T('2026-12-01T12:00:00Z'), createdMs: T('2026-12-01T12:00:04Z') };
  assert.equal(classifySlot(slot, withCapture).class, 'awake', '24 h of caffeinate with no power events is still covered');
  const noCapture = power(`${body}\n`);
  assert.equal(noCapture.merged.warnings.length, 1);
  assert.equal(classifySlot(slot, noCapture).class, 'unknown', 'without a capture time coverage ends at the last event (conservative)');
  assert.equal(classifySlot({ slotMs: T('2026-12-02T00:00:10Z'), createdMs: T('2026-12-02T00:00:12Z') }, withCapture).class, 'unknown', 'after the capture is not covered');
});

test('defect 2: sleep-affected latency is judged from the FIRST wake; the last wake is only recorded', () => {
  // Slot 01:00 asleep; a short DarkWake at 01:02 (10 s), asleep again, full wake at 01:10; recorded at 01:10:01.
  const p = power(`# captured_at 2026-12-01T02:00:00Z\n${[line('2026-12-01T00:50:00Z', 'Sleep'), line('2026-12-01T01:02:00Z', 'DarkWake'), line('2026-12-01T01:02:10Z', 'Sleep'), line('2026-12-01T01:10:00Z', 'Wake')].join('\n')}\n`);
  const s = classifySlot({ slotMs: T('2026-12-01T01:00:00Z'), createdMs: T('2026-12-01T01:10:01Z') }, p);
  assert.equal(s.class, 'sleep_affected'); assert.equal(s.wakes, 2);
  assert.equal(s.latency_from_first_wake_s, 481); assert.equal(s.latency_from_last_wake_s, 1);
  assert.equal(s.awake_s_after_first_wake, 11, 'diagnostic: awake time between the first wake and the record');
  const r = evaluateCriteria({ window: { max_slots: 1 }, slots: [{ ...s, slot: '2026-12-01T01:00:00.000Z', condition: 'B', status: 'created' }] });
  const c2 = r.criteria.find(c => c.id === 'C2');
  assert.equal(c2.status, FAIL, 'measuring from the last wake would have hidden a 481 s delay');
  assert.match(c2.checks[1].detail, /481 s from first wake \(1 s from last\)/);
  // The real 2026-11-29 slot still passes: its first wake is the DarkWake 0.6 s before the run.
  const real = mergePowerLogs([{ name: 'real', text: fx('pmset-2026-11-29-excerpt.txt') }]);
  const rs = classifySlot({ slotMs: T('2026-11-29T13:01:00Z'), createdMs: T('2026-11-29T13:07:29.599Z') }, { intervals: sleepIntervals(real.events), coverage: real.coverage });
  assert.equal(new Date(rs.first_wake_ms).toISOString(), '2026-11-29T13:07:29.000Z'); assert.ok(rs.latency_from_first_wake_s < 1);
});

test('defect 3: a missed slot is valid only if the machine slept through its grace period', () => {
  const p = power(`# captured_at 2026-12-01T03:00:00Z\n${[line('2026-12-01T00:00:00Z', 'Wake'), line('2026-12-01T00:59:00Z', 'Sleep'), line('2026-12-01T01:30:00Z', 'Wake')].join('\n')}\n`);
  assert.equal(checkMissed({ slotMs: T('2026-12-01T01:00:00Z'), graceS: 900 }, p).verdict, 'missed_expected');
  const bad = checkMissed({ slotMs: T('2026-12-01T00:30:00Z'), graceS: 900 }, p);
  assert.equal(bad.verdict, 'missed_while_awake'); assert.equal(bad.awake_s, 900);
  assert.equal(checkMissed({ slotMs: T('2026-12-01T02:55:00Z'), graceS: 900 }, p).verdict, 'unknown', 'grace extends past the capture');
  const r = evaluateCriteria({ window: { max_slots: 2 }, slots: [{ slot: 'x', condition: 'B', status: 'missed', ...bad }] });
  assert.equal(r.criteria.find(c => c.id === 'C2').status, FAIL);
});

test('defect 4: growth is projected from window deltas, not total sizes', () => {
  const start = T('2026-12-01T00:00:00Z');
  const g = (startLog, endLog, days = 2, db = [1e6, 1.2e6]) => evaluateCriteria({ growth: { start: { at: new Date(start).toISOString(), log_bytes: startLog, db_bytes: db[0] }, end: { log_bytes: endLog, db_bytes: db[1] }, days } }).criteria.find(c => c.id === 'C11');
  // 9 MiB of pre-existing log, +20 KiB during the window: totals/days would project 135 MiB; the delta projects 300 KiB.
  assert.equal(g(9 * 1024 * 1024, 9 * 1024 * 1024 + 20 * 1024).status, PASS);
  assert.equal(g(0, 1024 * 1024).status, FAIL, '+1 MiB in 2 days → 15 MiB in 30 days');
  assert.equal(g(5000, 100).status, INSUFFICIENT, 'a shrinking log (rotated or replaced) cannot be projected');
  assert.equal(g(0, 10, 0.5).status, INSUFFICIENT, 'less than a day observed');
  assert.equal(evaluateCriteria({}).criteria.find(c => c.id === 'C11').status, INSUFFICIENT, 'no baseline');
});

test('defect 5: rotated power logs are merged; a gap between saves stays uncovered', () => {
  const a = `# captured_at 2026-12-01T06:00:00Z\n${[line('2026-12-01T00:00:00Z', 'Wake'), line('2026-12-01T05:00:00Z', 'Sleep'), line('2026-12-01T05:30:00Z', 'Wake')].join('\n')}\n`;
  const b = `# captured_at 2026-12-01T12:00:00Z\n${[line('2026-12-01T05:30:00Z', 'Wake'), line('2026-12-01T08:00:00Z', 'Sleep'), line('2026-12-01T08:10:00Z', 'Wake')].join('\n')}\n`;
  const c = `# captured_at 2026-12-01T20:00:00Z\n${[line('2026-12-01T15:00:00Z', 'Wake')].join('\n')}\n`; // rotated: 12:00–15:00 lost
  const m = mergePowerLogs([{ name: 'a', text: a }, { name: 'b', text: b }, { name: 'c', text: c }]);
  assert.equal(m.events.length, 6, 'the duplicated 05:30 wake counted once');
  assert.deepEqual(m.coverage.map(x => [new Date(x.from).toISOString(), new Date(x.to).toISOString()]), [['2026-12-01T00:00:00.000Z', '2026-12-01T12:00:00.000Z'], ['2026-12-01T15:00:00.000Z', '2026-12-01T20:00:00.000Z']]);
  const p = { intervals: sleepIntervals(m.events), coverage: m.coverage };
  assert.equal(classifySlot({ slotMs: T('2026-12-01T08:05:00Z'), createdMs: T('2026-12-01T08:10:01Z') }, p).class, 'sleep_affected', 'second file supplies the sleep');
  assert.equal(classifySlot({ slotMs: T('2026-12-01T13:00:00Z'), createdMs: T('2026-12-01T13:00:03Z') }, p).class, 'unknown', 'inside the rotation gap');
  assert.equal(classifySlot({ slotMs: T('2026-12-01T16:00:00Z'), createdMs: T('2026-12-01T16:00:03Z') }, p).class, 'awake');
});

const drill = (o = {}) => ({ file: `drill-${Math.random()}.json`, kind: 'graceful', status: 'ended', issued_at: '2026-12-01T01:00:00.000Z', command_exit: 0, recovery_s: 4, post_check_exit: 0, pending_before: ['a1'], pending_after: ['a1'], ...o });
const goodDrills = () => [drill(), drill(), drill(), drill({ kind: 'crash', recovery_s: 8 }), drill({ kind: 'crash', recovery_s: 9, pending_before: [], pending_after: [] })];

test('defect 6 / C9: drill results are evaluated — changed approvals, an open drill or missing drills never pass', () => {
  const pub = [1, 2, 3].map(i => ({ run_id: `wfr_${i}aaaaaaaaaaaa`, outbox_rows: 1 }));
  const c9 = o => evaluateCriteria({ drills: goodDrills(), published: pub, ...o }).criteria.find(c => c.id === 'C9');
  assert.equal(c9({}).status, PASS);
  assert.equal(c9({ drills: [...goodDrills().slice(1), drill({ pending_after: [] })] }).status, FAIL, 'a pending approval disappeared across a restart');
  assert.equal(c9({ drills: [...goodDrills(), drill({ status: 'begun' })] }).status, FAIL, 'a drill without an end record');
  assert.equal(c9({ drills: [...goodDrills().slice(1), drill({ post_check_exit: 1 })] }).status, FAIL, 'restart-only check failed');
  assert.equal(c9({ drills: [...goodDrills().slice(1), drill({ recovery_s: null })] }).status, FAIL, 'never listening again');
  assert.equal(c9({ drills: goodDrills().slice(0, 4) }).status, INSUFFICIENT, 'only 4 of 5 required drills');
  assert.equal(c9({ published: pub.slice(0, 2) }).status, INSUFFICIENT, 'only 2 of 3 approved runs');
  assert.equal(c9({ published: [...pub.slice(0, 2), { run_id: 'wfr_dupdupdupdup', outbox_rows: 2 }] }).status, FAIL, 'duplicate publication');
  assert.equal(c9({ drills: goodDrills().map(d => ({ ...d, pending_before: [], pending_after: [] })) }).status, INSUFFICIENT, 'no drill with a pending approval');
  assert.equal(c9({ drills: [...goodDrills(), { file: 'x', kind: 'crash', status: 'precheck_failed' }] }).status, PASS, 'a drill refused at its baseline check never ran an action');
});

test('empty observation sets never pass; overall success needs all 11 criteria; exit codes separate FAIL from missing evidence', () => {
  const r = evaluateCriteria({});
  assert.equal(r.criteria.length, 11);
  assert.deepEqual(r.criteria.map(c => c.id), ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11']);
  assert.ok(r.criteria.every(c => c.status === INSUFFICIENT), JSON.stringify(r.criteria.map(c => [c.id, c.status])));
  assert.equal(r.overall, INSUFFICIENT); assert.equal(exitCodeFor(r.overall), 3);
  assert.equal(judge([]), INSUFFICIENT); assert.equal(judge([{ ok: true }, { ok: null }]), INSUFFICIENT); assert.equal(judge([{ ok: null }, { ok: false }]), FAIL);
  assert.equal(exitCodeFor(FAIL), 1); assert.equal(exitCodeFor(PASS), 0);
  // Required counts: 2 graceful drills is not enough for C7; 1 crash drill is not enough for C6.
  const L = { starts: [{ seconds: 1 }], shutdowns: [{ outcome: 'shutdown_complete', seconds: 0.1 }], crashes: [], problems: [] };
  const two = evaluateCriteria({ window: { max_slots: 1 }, lifecycle: L, drills: [drill(), drill(), drill({ kind: 'crash' })] });
  assert.equal(two.criteria.find(c => c.id === 'C7').status, INSUFFICIENT);
  assert.equal(two.criteria.find(c => c.id === 'C6').status, INSUFFICIENT);
  assert.equal(two.criteria.find(c => c.id === 'C5').status, INSUFFICIENT, 'one start is not enough (V2)');
  // C10 needs both reports, from this backup.
  const ok = [{ ok: true, name: 'x' }];
  assert.equal(evaluateCriteria({ backup: { at: '2026-12-01T00:00:00Z', checks: ok } }).criteria.find(c => c.id === 'C10').status, INSUFFICIENT);
  const bound = { backup_dir: '/b', backup_sums_sha256: 'h', backup_manifest: { created_at: '2026-12-01T00:00:00Z', published_runs: [RUN] } };
  assert.equal(evaluateCriteria({ ...bound, backup: { at: '2026-12-01T00:00:00Z', out_dir: '/b', sums_sha256: 'h', checks: fullBackupChecks() }, restore: { at: '2026-12-01T00:01:00Z', backup: '/b', sums_sha256: 'h', results: fullRestoreChecks() } }).criteria.find(c => c.id === 'C10').status, PASS);
  assert.equal(evaluateCriteria({ ...bound, backup: { at: '2026-12-01T00:00:00Z', out_dir: '/b', sums_sha256: 'h', checks: fullBackupChecks() }, restore: { at: '2026-12-01T00:01:00Z', backup: '/b', sums_sha256: 'h', results: [...fullRestoreChecks(), { ok: false, name: 'interrupted by SIGINT' }] } }).criteria.find(c => c.id === 'C10').status, FAIL);
});

function bounded({ until = '2026-12-01T02:00:00Z', anchor = '2026-12-01T00:00:00Z' } = {}) {
  const schedule = { id: 'oq-t', every_seconds: 900, anchor, until, max_slots: 8, grace_seconds: 900, fixture_id: 'penjualan-baseline', requested_by: 'keu-pemohon', inputs: { ...structuredClone(FIXTURES[0].suggested), narrative: { finance: false, executive: false } } };
  const [sc] = parseSchedules({ schedules: [schedule] }, { fixtures: FIXTURES });
  const window = { schedule_id: 'oq-t', schedule, anchor, until, max_slots: 8, every_seconds: 900, grace_seconds: 900, started_at: '2026-11-30T23:55:00Z',
    conditions: [{ id: 'A', from: anchor, to: '2026-12-01T01:00:00Z' }, { id: 'B', from: '2026-12-01T01:00:00Z', to: until }] };
  return { window, grid: slotGrid(sc) };
}

test('item 3: absent slots stay visible — unrecorded while awake fails C3; while asleep is explained; not yet due is pending', () => {
  const { window, grid } = bounded();
  assert.equal(grid.length, 8);
  // Awake all along except 01:20–01:50 asleep. Rows: 00:00, 00:15, 00:45 (00:30 missing while awake), 01:00, 01:15; 01:30 unrecorded asleep; 01:45 created on wake.
  const p = power(`# captured_at 2026-12-01T03:00:00Z\n${[line('2026-11-30T23:00:00Z', 'Wake'), line('2026-12-01T01:20:00Z', 'Sleep'), line('2026-12-01T01:50:00Z', 'Wake')].join('\n')}\n`);
  const row = (hm, s = 5, status = 'created') => ({ slot: `2026-12-01T${hm}:00.000Z`, status, run_id: status === 'created' ? `wfr_${hm}` : null, created_at: new Date(T(`2026-12-01T${hm}:00Z`) + s * 1000).toISOString() });
  const rows = [row('00:00'), row('00:15'), row('00:45'), row('01:00'), row('01:15'), { ...row('01:45'), created_at: '2026-12-01T01:50:00.700Z' }];
  const j = joinGrid({ window, grid, rows, nowMs: T('2026-12-01T03:00:00Z'), power: p });
  assert.equal(j.slots.length, 8, 'every expected slot appears');
  const by = Object.fromEntries(j.slots.map(s => [s.slot.slice(11, 16), s]));
  assert.equal(by['00:30'].status, 'unrecorded'); assert.equal(by['00:30'].verdict, 'unrecorded_unexplained');
  assert.equal(by['01:30'].verdict, 'unrecorded_asleep');
  assert.equal(by['01:45'].class, 'sleep_affected'); assert.ok(by['01:45'].latency_from_first_wake_s < 1);
  assert.equal(by['00:00'].condition, 'A'); assert.equal(by['01:45'].condition, 'B');
  const t = tallyByCondition(j.slots);
  assert.deepEqual(t.A, { awake: 3, unrecorded_unexplained: 1 }); assert.deepEqual(t.B, { awake: 2, unrecorded_asleep: 1, sleep_affected: 1 });
  const c3 = evaluateCriteria({ window, slots: j.slots }).criteria.find(c => c.id === 'C3');
  assert.equal(c3.status, FAIL); assert.match(c3.checks[3].detail, /2026-12-01T00:30:00.000Z awake 900 s/);
  // Analysed mid-window: later slots are pending, so C3 cannot pass yet.
  const mid = joinGrid({ window, grid, rows: rows.slice(0, 2), nowMs: T('2026-12-01T00:20:00Z'), power: p });
  assert.equal(mid.slots.filter(s => s.status === 'pending').length, 6);
  assert.equal(evaluateCriteria({ window, slots: mid.slots }).criteria.find(c => c.id === 'C3').status, INSUFFICIENT);
  // Rows outside the grid are reported for C8's window-bounds check.
  const extra = joinGrid({ window, grid, rows: [...rows, row('02:00')], nowMs: T('2026-12-01T03:00:00Z'), power: p });
  assert.equal(extra.out_of_grid.length, 1);
  const I = { runs_in_window: 1, inference_rows: 0, duplicate_slots: 0, duplicate_outbox: 0, decisions_without_principal: 0, run_outcomes: {}, unexpected_run_outcomes: [], runs_after_deadline: 0 };
  assert.equal(evaluateCriteria({ window, slots: extra.slots, out_of_grid: extra.out_of_grid, integrity: I }).criteria.find(c => c.id === 'C8').status, FAIL);
  assert.equal(evaluateCriteria({ window, slots: j.slots, out_of_grid: [], integrity: I }).criteria.find(c => c.id === 'C8').status, PASS);
  assert.equal(checkUnrecorded({ slotMs: T('2026-12-01T05:00:00Z'), nextMs: T('2026-12-01T05:15:00Z') }, p).verdict, 'unknown');
});

test('item 3: C1 counts only condition-A awake slots; condition-A sleep is attributed, not mixed into C1', () => {
  const awakeA = Array.from({ length: 20 }, (_, i) => ({ slot: `a${i}`, condition: 'A', status: 'created', class: 'awake', latency_s: 3 + i }));
  const c1 = s => evaluateCriteria({ window: { max_slots: 30 }, slots: s }).criteria.find(c => c.id === 'C1');
  assert.equal(c1(awakeA).status, PASS);
  assert.equal(c1(awakeA.slice(1)).status, INSUFFICIENT, '19 samples');
  assert.equal(c1([...awakeA.slice(1), { slot: 'b', condition: 'B', class: 'awake', latency_s: 2 }]).status, INSUFFICIENT, 'a condition-B awake slot does not count for A');
  const withSleep = c1([...awakeA, { slot: 's', condition: 'A', class: 'sleep_affected', latency_s: 600 }]);
  assert.equal(withSleep.status, PASS); assert.match(withSleep.checks[0].detail, /condition A sleep-affected.*: 1/);
  assert.equal(c1([...awakeA.slice(1), { slot: 'z', condition: 'A', class: 'awake', latency_s: 120 }]).status, FAIL, 'max 120 s > 90 s');
});

test('item 4: crash recovery is measured from the drill\'s issue time; a late log line would under-state it', () => {
  const issued = T('2026-12-01T01:00:00Z');
  const ev = (s, event, pid = 1) => ({ ts: new Date(issued + s * 1000).toISOString(), event, pid });
  // The old service logs a line 3 s AFTER the crash action was issued (e.g. a slot record flushed late).
  const events = [ev(-60, 'supervisor_started', 10), ev(-59, 'listening', 11), ev(3, 'schedule_slot', 11), ev(10, 'supervisor_started', 20), ev(16, 'listening', 21)];
  const L = lifecycleTimings(events);
  assert.equal(L.crashes.length, 1); assert.equal(L.crashes[0].to_listening_s, 13, 'log-only: 13 s, looks within 15 s');
  const r = recoveryAfter(events, issued);
  assert.equal(r.recovery_s, 16); assert.equal(r.supervisor_pid, 20); assert.equal(r.service_pid, 21);
  const win = { max_slots: 1 };
  const c6 = evaluateCriteria({ window: win, lifecycle: L, drills: [drill({ kind: 'crash', recovery_s: r.recovery_s, issued_at: new Date(issued).toISOString() }), drill({ kind: 'crash', recovery_s: 5, issued_at: new Date(issued).toISOString() })] }).criteria.find(c => c.id === 'C6');
  assert.equal(c6.status, FAIL, '16 s > 15 s from the issued action'); assert.match(c6.checks[1].detail, /16 s/);
  // A crash in the log with no drill near it is unplanned → FAIL, even when recovery was fast.
  const c6b = evaluateCriteria({ window: win, lifecycle: L, drills: [drill({ kind: 'crash', issued_at: '2026-12-01T05:00:00Z', recovery_s: 5 }), drill({ kind: 'crash', issued_at: '2026-12-01T06:00:00Z', recovery_s: 5 })] }).criteria.find(c => c.id === 'C6');
  assert.equal(c6b.status, FAIL); assert.match(c6b.checks.at(-1).detail, /2026-12-01T01:00:10/);
  assert.equal(recoveryAfter(events.slice(0, 3), issued), null, 'no listening after the issue → no recovery');
});

test('item 1: window lifecycle — restoration pending is reported until the original schedule is restored AND loaded', () => {
  const w = { until: '2026-12-03T00:00:00Z', started_at: '2026-12-01T00:00:00Z', oq_schedule_sha256: 'oq', original: { sha256: 'orig' } };
  const st = (o, sha, events = [], now = '2026-12-02T00:00:00Z') => windowStatus({ window: { ...w, ...o }, scheduleFileSha: sha, scheduleEvents: events, nowMs: T(now) }).state;
  assert.equal(st({}, 'oq'), 'prepared');
  assert.equal(st({}, 'oq', [{ ts: '2026-12-01T00:00:30Z', file_sha256: 'oq' }]), 'active');
  assert.equal(st({}, 'oq', [{ ts: '2026-11-30T00:00:30Z', file_sha256: 'oq' }]), 'prepared', 'a load before the window started does not count');
  assert.equal(st({}, 'oq', [{ ts: '2026-12-01T00:00:30Z', file_sha256: 'oq' }], '2026-12-03T00:00:00Z'), 'deadline_passed_restoration_pending');
  assert.equal(st({ restored_at: '2026-12-03T01:00:00Z' }, 'orig', [{ ts: '2026-11-29T00:00:00Z', file_sha256: 'orig' }], '2026-12-03T02:00:00Z'), 'restored_reload_pending', 'an old load of the original does not count');
  assert.equal(st({ restored_at: '2026-12-03T01:00:00Z' }, 'orig', [{ ts: '2026-12-03T01:00:05Z', file_sha256: 'orig' }], '2026-12-03T02:00:00Z'), 'restored');
  assert.equal(st({}, 'other'), 'inconsistent'); assert.equal(st({}, 'orig'), 'inconsistent');
  assert.equal(st({ restored_at: '2026-12-03T01:00:00Z' }, 'oq'), 'inconsistent');
});

test('bounds are part of the criteria: 48 h and 192 slots at most', () => {
  assert.equal(CRITERIA.window_max_hours, 48); assert.equal(CRITERIA.window_max_slots, 192);
  const { grid } = bounded({ anchor: '2026-12-01T00:00:00Z', until: '2026-12-03T00:00:00Z' });
  assert.equal(grid.length, 8, 'max_slots caps the grid even when until is later');
});

// ---- verdict fixes after Phase 0 (2026-11-30): V1 C10 provenance, V2 minimum samples, V3 baseline scope ----------
const fxJson = n => JSON.parse(fx(n));
test('V1: C10 binds the restore test to THIS backup — same directory, same SHA256SUMS digest, after it, not interrupted', () => {
  const dir = '/oq/phase2/backup', M = { created_at: '2026-12-03T01:00:00.000Z', published_runs: [RUN] };
  const B = (o = {}) => ({ at: '2026-12-03T01:00:00.000Z', out_dir: dir, sums_sha256: 'aa', checks: fullBackupChecks(), ...o });
  const R = (o = {}) => ({ at: '2026-12-03T01:00:01.000Z', backup: dir, sums_sha256: 'aa', results: fullRestoreChecks(), ...o });
  const c10 = (b, r, sums = 'aa', d = dir, m = M) => evaluateCriteria({ backup: b, restore: r, backup_dir: d, backup_sums_sha256: sums, backup_manifest: m }).criteria.find(c => c.id === 'C10');
  assert.equal(c10(B(), R()).status, PASS);
  const prov = c => c.checks[2];
  let c = c10(B(), R({ backup: '/oq/phase0/backup' }));
  assert.equal(c.status, FAIL, 'a restore report copied from another backup no longer passes on timestamps alone'); assert.match(prov(c).detail, /restore report names \/oq\/phase0\/backup/);
  assert.equal(c10(B({ out_dir: '/elsewhere' }), R()).status, FAIL);
  c = c10(B(), R(), 'bb'); assert.equal(c.status, FAIL); assert.match(prov(c).detail, /SHA256SUMS digest differs/);
  assert.equal(c10(B(), R({ sums_sha256: 'bb' })).status, FAIL, 'the restore test verified a different SHA256SUMS');
  assert.equal(c10(B(), R({ at: '2026-12-03T00:59:00.000Z' })).status, FAIL, 'restore report older than the backup');
  assert.equal(c10(B(), R({ interrupted: 'SIGINT' })).status, FAIL);
  assert.equal(c10(B(), R(), null).status, INSUFFICIENT, 'no SHA256SUMS in the analysed directory');
  // The real Phase 0 reports predate the binding: honestly INSUFFICIENT (they passed on timestamps before).
  const realB = fxJson('phase0-2026-11-30-backup-report.json'), realR = fxJson('phase0-2026-11-30-restore-report.json');
  assert.equal(realB.sums_sha256, undefined); assert.equal(realR.sums_sha256, undefined);
  const realDir = realR.backup;
  const sums = createHash('sha256').update(fx('phase0-2026-11-30-SHA256SUMS')).digest('hex');
  const realM = fxJson('phase0-2026-11-30-manifest.json');
  c = c10(realB, realR, sums, realDir, realM);
  assert.equal(c.checks[0].ok, true); assert.equal(c.checks[1].ok, true);
  assert.equal(c.status, INSUFFICIENT); assert.match(prov(c).detail, /predates the SHA256SUMS binding/);
  assert.equal(c10(realB, { ...realR, sums_sha256: sums }, sums, realDir, realM).status, INSUFFICIENT, 'both reports must carry the digest');
  assert.equal(c10({ ...realB, sums_sha256: sums }, { ...realR, sums_sha256: sums }, sums, realDir, realM).status, PASS, 'with the binding, the same real reports pass (they contain every required check)');
});

test('V2: a percentile or "every" over a handful of samples is not evidence (C4 n=2 from Phase 0, C5, C7)', () => {
  const c = (id, o) => evaluateCriteria(o).criteria.find(x => x.id === id);
  // Phase 0: deterministic latencies n 2 (p95 1.1 s) printed PASS.
  assert.equal(c('C4', { deterministic: [0.9, 1.1] }).status, INSUFFICIENT);
  assert.equal(c('C4', { deterministic: Array(CRITERIA.min_deterministic_runs).fill(1) }).status, PASS);
  assert.equal(c('C4', { deterministic: [...Array(18).fill(1), 9, 9] }).status, FAIL, 'p95 over 20 runs above 5 s (2 of 20 slow)');
  const L = n => ({ starts: Array.from({ length: n }, () => ({ seconds: 0.2 })), shutdowns: Array.from({ length: n }, () => ({ outcome: 'shutdown_complete', seconds: 0.004 })), crashes: [], problems: [] });
  assert.equal(c('C5', { lifecycle: L(4) }).status, INSUFFICIENT); assert.equal(c('C5', { lifecycle: L(5) }).status, PASS);
  const drills3 = [drill(), drill(), drill()];
  assert.equal(c('C7', { lifecycle: L(2), drills: drills3 }).status, INSUFFICIENT, 'two shutdowns');
  const c7 = c('C7', { lifecycle: L(3), drills: drills3 });
  assert.equal(c7.status, PASS); assert.match(c7.checks[2].detail, /max 0\.004 s/, 'milliseconds are shown, not rounded to "0 s"');
});

test('V3: without a window every verdict is scoped "baseline" and the overall result can never be qualification', () => {
  const r = evaluateCriteria({ deterministic: Array(20).fill(1), lifecycle: { starts: Array(5).fill({ seconds: 0.2 }), shutdowns: [], crashes: [], problems: [] },
    integrity: { runs_in_window: 2, inference_rows: 0, duplicate_slots: 0, duplicate_outbox: 0, decisions_without_principal: 0, run_outcomes: {}, unexpected_run_outcomes: [], runs_after_deadline: 0, outbox_rows: 1 } });
  assert.equal(r.scope, 'baseline'); assert.ok(r.criteria.every(c => c.scope === 'baseline'));
  assert.notEqual(r.overall, PASS);
  const c8 = r.criteria.find(c => c.id === 'C8');
  assert.equal(c8.status, PASS);
  assert.equal(c8.checks[0].name, 'runs observed (baseline: all history, no window)', 'not "in the window"');
  assert.equal(c8.checks[3].detail, '0 run(s) with duplicates; 1 outbox row(s) in total', 'a bare "0" read as "0 outbox rows"');
  const { window } = bounded();
  assert.equal(evaluateCriteria({ window }).scope, 'window');
});

// ---- pre-Phase-1 corrections (operator review, 2026-11-30): C10 required checks, graceful+crash pending, observation end ----
test('C10 requires the named checks: empty or unrelated lists are missing evidence, a failing required check fails', () => {
  const dir = '/oq/phase2/backup', at = '2026-12-03T01:00:00.000Z';
  const M = { created_at: at, published_runs: [RUN] };
  const c10 = (checks, results, m = M) => evaluateCriteria({ backup: { at, out_dir: dir, sums_sha256: 'aa', checks }, restore: { at: '2026-12-03T01:00:01.000Z', backup: dir, sums_sha256: 'aa', results },
    backup_dir: dir, backup_sums_sha256: 'aa', backup_manifest: m }).criteria.find(c => c.id === 'C10');
  // Case 1: matching backup identity with empty check arrays → INSUFFICIENT EVIDENCE.
  let c = c10([], []);
  assert.equal(c.checks[2].ok, true, 'identity matches'); assert.equal(c.status, INSUFFICIENT);
  assert.match(c.checks[0].detail, /missing 6 of 6 required/); assert.match(c.checks[1].detail, /missing 11 of 11 required/);
  // Case 2: matching identity with only an unrelated passing check → INSUFFICIENT EVIDENCE.
  c = c10([{ ok: true, name: 'something else entirely' }], [{ ok: true, name: 'something else entirely' }]);
  assert.equal(c.status, INSUFFICIENT);
  // ... and each report missing a single required check is still insufficient.
  assert.equal(c10(fullBackupChecks().slice(1), fullRestoreChecks()).status, INSUFFICIENT, 'integrity_check absent');
  assert.equal(c10(fullBackupChecks(), fullRestoreChecks().filter(x => !/every artifact served/.test(x.name))).status, INSUFFICIENT, 'per-run artifact check absent');
  assert.equal(c10(fullBackupChecks(), fullRestoreChecks([RUN]), { ...M, published_runs: [RUN, 'wfr_fedcba9876543210'] }).status, INSUFFICIENT, 'a published run of the manifest was not checked');
  // Case 3: a required check fails → FAIL.
  const failing = fullBackupChecks().map(x => (x.name === 'online backup ≤ 5 s' ? { ...x, ok: false } : x));
  c = c10(failing, fullRestoreChecks()); assert.equal(c.status, FAIL); assert.match(c.checks[0].detail, /failing: online backup ≤ 5 s/);
  assert.equal(c10(fullBackupChecks(), fullRestoreChecks().map(x => (x.name === 'restored service shuts down cleanly' ? { ...x, ok: false } : x))).status, FAIL);
  assert.equal(c10([], [{ ok: false, name: 'zero inference rows after the restore test' }]).status, FAIL, 'a failure outranks missing checks');
  // Case 4: complete, matching, passing reports → PASS.
  c = c10(fullBackupChecks(), fullRestoreChecks()); assert.equal(c.status, PASS);
  // Identity still matters with complete checks; no manifest or no published run is insufficient.
  assert.equal(c10(fullBackupChecks(), fullRestoreChecks(), { ...M, created_at: '2026-01-01T00:00:00Z' }).status, FAIL, 'manifest from another backup');
  assert.equal(c10(fullBackupChecks(), fullRestoreChecks(), null).status, INSUFFICIENT);
  assert.equal(c10(fullBackupChecks(), fullRestoreChecks([]), { ...M, published_runs: [] }).status, INSUFFICIENT);
});

test('C9 requires a graceful AND a crash drill each preserving a pending approval', () => {
  const pub = [1, 2, 3].map(i => ({ run_id: `wfr_${i}aaaaaaaaaaaa`, outbox_rows: 1 }));
  const c9 = drills => evaluateCriteria({ drills, published: pub }).criteria.find(c => c.id === 'C9');
  const g = (p = ['a1']) => drill({ kind: 'graceful', pending_before: p, pending_after: p });
  const k = (p = ['a1']) => drill({ kind: 'crash', pending_before: p, pending_after: p });
  assert.equal(c9([g(), g([]), g([]), k(), k([])]).status, PASS);
  // Regression: otherwise sufficient evidence, but all graceful drills have empty pending sets → INSUFFICIENT EVIDENCE.
  const c = c9([g([]), g([]), g([]), k(), k()]);
  assert.equal(c.status, INSUFFICIENT);
  assert.equal(c.checks.find(x => x.name === 'at least one graceful drill preserving a pending approval').ok, null);
  assert.equal(c.checks.find(x => x.name === 'at least one crash drill preserving a pending approval').ok, true);
  assert.equal(c9([g(), g(), g(), k([]), k([])]).status, INSUFFICIENT, 'and symmetrically for crash drills');
  // A pending approval that was NOT preserved does not count as the required evidence (and fails the drill).
  assert.equal(c9([drill({ kind: 'graceful', pending_before: ['a1'], pending_after: [] }), g([]), g([]), k(), k()]).status, FAIL);
});

function qualifyingObs(endIso) {
  const { window, grid } = bounded();
  const slots = grid.map((t, i) => ({ slot: new Date(t).toISOString(), index: i, condition: 'A', status: 'created', class: 'awake', latency_s: 3 }));
  for (let i = 0; i < 20; i++) slots.push({ slot: `x${i}`, condition: 'A', status: 'created', class: 'awake', latency_s: 3 });
  for (let i = 0; i < 3; i++) slots.push({ slot: `y${i}`, condition: 'B', status: 'created', class: 'sleep_affected', latency_s: 300, latency_from_first_wake_s: 1, latency_from_last_wake_s: 1 });
  const L = { starts: Array(5).fill({ seconds: 0.2 }), shutdowns: Array(5).fill({ outcome: 'shutdown_complete', seconds: 0.004 }), crashes: [], problems: [] };
  const g = drill({ kind: 'graceful' }), k = drill({ kind: 'crash', recovery_s: 8 });
  const at = '2026-12-01T02:30:00.000Z', dir = '/b';
  return { window, slots, out_of_grid: [], deterministic: Array(20).fill(1), lifecycle: L, drills: [g, g, g, k, k],
    integrity: { runs_in_window: 8, inference_rows: 0, duplicate_slots: 0, duplicate_outbox: 0, decisions_without_principal: 0, run_outcomes: {}, unexpected_run_outcomes: [], runs_after_deadline: 0, outbox_rows: 3 },
    published: [1, 2, 3].map(i => ({ run_id: `wfr_${i}aaaaaaaaaaaa`, outbox_rows: 1 })),
    backup: { at, out_dir: dir, sums_sha256: 'h', checks: fullBackupChecks() }, restore: { at: '2026-12-01T02:30:01.000Z', backup: dir, sums_sha256: 'h', results: fullRestoreChecks() },
    backup_dir: dir, backup_sums_sha256: 'h', backup_manifest: { created_at: at, published_runs: [RUN] },
    growth: { start: { at: '2026-11-30T00:00:00Z', log_bytes: 0, db_bytes: 0 }, end: { log_bytes: 1000, db_bytes: 1000 }, days: 2 },
    observation_end_ms: Date.parse(endIso), observation_end_source: 'analysis time' };
}

test('the observation must reach the deadline: all slots recorded is not enough', () => {
  // Control: the same evidence observed through the deadline qualifies.
  const okRes = evaluateCriteria(qualifyingObs('2026-12-01T02:00:00.000Z'));
  assert.deepEqual(okRes.criteria.filter(c => c.status !== PASS).map(c => [c.id, c.status]), []);
  assert.equal(okRes.overall, PASS);
  // Regression: all slots recorded and other criteria satisfied, but observation ends just before the deadline → INSUFFICIENT.
  const early = evaluateCriteria(qualifyingObs('2026-12-01T01:59:59.999Z'));
  assert.equal(early.overall, INSUFFICIENT, 'never "OQ QUALIFIED"'); assert.equal(exitCodeFor(early.overall), 3);
  const c3 = early.criteria.find(c => c.id === 'C3');
  assert.equal(c3.status, INSUFFICIENT);
  assert.ok(c3.checks.find(x => x.name === 'window complete (no slot still pending)').ok, 'no slot is pending, yet the window has not ended');
  assert.match(c3.checks.find(x => x.name.startsWith('observation reaches the deadline')).detail, /observed through 2026-12-01T01:59:59.999Z.*until 2026-12-01T02:00:00Z/);
  assert.deepEqual(early.criteria.filter(c => c.status !== PASS).map(c => c.id), ['C3']);
  // No endpoint at all is also insufficient.
  assert.equal(evaluateCriteria({ ...qualifyingObs('2026-12-01T03:00:00Z'), observation_end_ms: undefined }).overall, INSUFFICIENT);
});
