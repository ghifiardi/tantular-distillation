// Pure helpers for the operational-qualification (OQ) tools. Unit-tested in tests/oq.test.mjs.
// See docs/VIRTUAL_OFFICE_OPERATIONAL_QUALIFICATION_PLAN.md (§2 measurements, §6 criteria).

/** Pass/fail thresholds and required evidence counts. */
export const CRITERIA = Object.freeze({
  awake_slot_latency_p95_s: 45, awake_slot_latency_max_s: 90,     // scheduler tick is 30 s
  sleep_slot_latency_from_wake_max_s: 60,                          // FIRST wake after the slot → slot recorded
  min_awake_slots: 20, min_sleep_affected_slots: 3,                // condition A awake / condition B sleep-affected
  scheduler_tick_s: 30, unrecorded_awake_tolerance_s: 60,          // awake ≥ 2 ticks inside a slot interval ⇒ the slot must be recorded
  deterministic_p95_s: 5,                                          // run created → release approval requested
  start_to_listening_max_s: 5, crash_to_listening_max_s: 15, shutdown_max_s: 2,
  min_graceful_drills: 3, min_crash_drills: 2, min_approved_runs: 3, // required drill and approval evidence
  min_deterministic_runs: 20, min_starts: 5, min_shutdowns: 3,      // a percentile or 'every' over a handful of samples is not evidence
  min_growth_days: 1,
  log_bytes_30d_max: 10 * 1024 * 1024, db_bytes_30d_max: 100 * 1024 * 1024,
  window_max_hours: 48, window_max_slots: 192,
});

export const PASS = 'PASS', FAIL = 'FAIL', INSUFFICIENT = 'INSUFFICIENT_EVIDENCE';

/** Checks a backup report must contain, by name (as written by oq-backup.mjs). */
export const REQUIRED_BACKUP_CHECKS = Object.freeze(['backup integrity_check', 'audit sequence contiguous', 'every stored artifact matches its sha256',
  'every retained raw source matches its sha256', 'zero inference rows', 'online backup ≤ 5 s']);
/** Checks a restore report must contain (oq-restore-verify.mjs); per published run of the backup's manifest, three more. */
export const REQUIRED_RESTORE_CHECKS = Object.freeze(['backup files match SHA256SUMS', 'restored row counts equal the manifest', 'restored service starts and listens on 127.0.0.1',
  'restored service: inference disabled', '/healthz', 'restored service shuts down cleanly', /^port \d+ is free after the restore test$/, 'zero inference rows after the restore test']);
export const requiredRestoreRunChecks = runId => [`run ${runId.slice(0, 12)} restored as published`, `run ${runId.slice(0, 12)}: exactly one outbox row, digest preserved`, `run ${runId.slice(0, 12)}: every artifact served with its stored digest`];

/**
 * Judge a report's checks against the required names: any failing check (required or not) → false; otherwise any
 * required name absent → null (an empty or unrelated list is missing evidence, not a pass); otherwise true.
 */
export function requiredChecks(list, required) {
  if (!Array.isArray(list)) return { ok: null, detail: 'no check list' };
  const failing = list.filter(c => c?.ok !== true).map(c => c?.name ?? '?');
  const matches = (req, name) => (req instanceof RegExp ? req.test(name ?? '') : req === name);
  const missing = required.filter(req => !list.some(c => matches(req, c?.name))).map(String);
  if (failing.length) return { ok: false, detail: `failing: ${failing.join('; ')}` };
  if (missing.length) return { ok: null, detail: `missing ${missing.length} of ${required.length} required: ${missing.join('; ')}` };
  return { ok: true, detail: `${required.length} required checks pass (${list.length} in the report)` };
}

// ---- power log ---------------------------------------------------------------------------------

/** `pmset -g log` text → [{ms, kind}] for Sleep / Wake / DarkWake lines only. */
export function parsePmset(text) {
  const out = [];
  for (const line of text.split('\n')) {
    // The type column is space-padded and tab-terminated; this excludes 'Wake Requests', 'WakeDetails', 'WakeTime'
    // (a 'Wake Requests' line follows each Sleep within seconds and must not end the sleep interval).
    const m = /^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) ([+-]\d{2})(\d{2}) (Sleep|Wake|DarkWake) *\t/.exec(line);
    if (m) out.push({ ms: Date.parse(`${m[1]}T${m[2]}${m[3]}:${m[4]}`), kind: m[5] });
  }
  return out.sort((a, b) => a.ms - b.ms);
}

/** `# captured_at <ISO>` header written by oq-capture-pmset.mjs, or null. */
export function capturedAt(text) {
  const m = /^# captured_at (\S+)$/m.exec(text);
  const ms = m ? Date.parse(m[1]) : NaN;
  return Number.isFinite(ms) ? ms : null;
}

/**
 * Merge several saved power logs (macOS rotates its log; save it more than once during a long window).
 * Each file covers [its first event, its capture time]: the machine was awake when the log was saved, so the
 * last recorded state lasts until then. Without a capture header, coverage ends at the file's last event.
 * Events are de-duplicated; coverage is the union of the per-file intervals, so a rotation gap stays a gap.
 */
export function mergePowerLogs(files) {
  const seen = new Map(), perFile = [], warnings = [];
  for (const { name, text } of files) {
    const ev = parsePmset(text), cap = capturedAt(text);
    if (!ev.length) { warnings.push(`${name}: no Sleep/Wake/DarkWake events`); perFile.push({ name, from: null, to: null, captured: cap }); continue; }
    if (cap === null) warnings.push(`${name}: no "# captured_at" header; coverage ends at its last event`);
    else if (cap < ev.at(-1).ms) warnings.push(`${name}: captured_at precedes its last event; using the last event`);
    for (const e of ev) seen.set(`${e.ms}|${e.kind}`, e);
    perFile.push({ name, from: ev[0].ms, to: Math.max(cap ?? -Infinity, ev.at(-1).ms), captured: cap, events: ev.length });
  }
  const events = [...seen.values()].sort((a, b) => a.ms - b.ms);
  const ivs = perFile.filter(f => f.from !== null).map(f => ({ from: f.from, to: f.to })).sort((a, b) => a.from - b.from);
  const coverage = [];
  for (const iv of ivs) { const last = coverage.at(-1); if (last && iv.from <= last.to) last.to = Math.max(last.to, iv.to); else coverage.push({ ...iv }); }
  return { events, coverage, files: perFile, warnings };
}

/** Sleep intervals [{from, to}]: each Sleep until the next Wake/DarkWake (to = null if no wake follows). */
export function sleepIntervals(events) {
  const out = [];
  for (let i = 0; i < events.length; i++) {
    if (events[i].kind !== 'Sleep' || (i > 0 && events[i - 1].kind === 'Sleep')) continue; // consecutive Sleep lines: one interval
    const wake = events.slice(i + 1).find(e => e.kind !== 'Sleep');
    out.push({ from: events[i].ms, to: wake ? wake.ms : null });
  }
  return out;
}

const asCoverage = c => (c === null || c === undefined ? [] : Array.isArray(c) ? c : [c]);
/** True when [from, to] lies inside one coverage interval. */
export const covered = (coverage, from, to) => asCoverage(coverage).some(c => from >= c.from && to <= c.to);
/** Awake milliseconds inside [from, to) given the sleep intervals (open sleep = asleep to the end). */
export function awakeMs(intervals, from, to) {
  let asleep = 0;
  for (const iv of intervals) { const a = Math.max(from, iv.from), b = Math.min(to, iv.to ?? Infinity); if (b > a) asleep += b - a; }
  return Math.max(0, to - from - asleep);
}

/**
 * Classify one recorded slot by the time the scheduler recorded it (run created, or skipped_* row written).
 *   awake           no sleep overlapped [slot, recorded]  → judged on recorded − slot
 *   sleep_affected  a sleep overlapped [slot, recorded]   → judged on recorded − FIRST wake after the slot
 *                   (the last wake is kept for diagnosis: measuring from it would hide repeated short wakes)
 *   unknown         the power log does not cover [slot, recorded] → cannot qualify
 */
export function classifySlot({ slotMs, createdMs }, { intervals, coverage }) {
  const latency_s = (createdMs - slotMs) / 1000;
  if (!covered(coverage, slotMs, createdMs)) return { class: 'unknown', latency_s };
  const overlapping = intervals.filter(iv => iv.from < createdMs && (iv.to === null || iv.to > slotMs));
  if (!overlapping.length) return { class: 'awake', latency_s };
  const wakes = overlapping.map(iv => iv.to).filter(t => t !== null && t >= slotMs && t <= createdMs).sort((a, b) => a - b);
  const first = wakes.length ? wakes[0] : null, last = wakes.length ? wakes.at(-1) : null;
  return { class: 'sleep_affected', latency_s, first_wake_ms: first, last_wake_ms: last, wakes: wakes.length,
    latency_from_first_wake_s: first === null ? null : (createdMs - first) / 1000,
    latency_from_last_wake_s: last === null ? null : (createdMs - last) / 1000,
    awake_s_after_first_wake: first === null ? null : awakeMs(intervals, first, createdMs) / 1000 };
}

/**
 * A `missed` row is correct only if the machine had no chance to create the run within grace:
 * awake time inside [slot, slot + grace] must be below the tolerance (two scheduler ticks).
 */
export function checkMissed({ slotMs, graceS }, { intervals, coverage }, tolS = CRITERIA.unrecorded_awake_tolerance_s) {
  const end = slotMs + graceS * 1000;
  if (!covered(coverage, slotMs, end)) return { verdict: 'unknown' };
  const awake_s = awakeMs(intervals, slotMs, end) / 1000;
  return { verdict: awake_s < tolS ? 'missed_expected' : 'missed_while_awake', awake_s };
}

/**
 * An expected slot with no row is explained only if the machine was (almost) never awake while it was the
 * latest slot, i.e. during [slot, next slot): the scheduler only records the latest due slot.
 */
export function checkUnrecorded({ slotMs, nextMs }, { intervals, coverage }, tolS = CRITERIA.unrecorded_awake_tolerance_s) {
  if (!covered(coverage, slotMs, nextMs)) return { verdict: 'unknown' };
  const awake_s = awakeMs(intervals, slotMs, nextMs) / 1000;
  return { verdict: awake_s < tolS ? 'unrecorded_asleep' : 'unrecorded_unexplained', awake_s };
}

export function percentile(values, p) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.ceil((p / 100) * s.length) - 1)];
}

// ---- expected grid -----------------------------------------------------------------------------

/** Condition id (A/B/…) of a slot time from the window's condition intervals, or null. */
export const conditionOf = (window, slotMs) => (window.conditions ?? []).find(c => slotMs >= Date.parse(c.from) && slotMs < Date.parse(c.to))?.id ?? null;

/**
 * Join the expected grid with the recorded rows. Every expected slot appears exactly once:
 *   pending          not yet judgeable at nowMs (grace + tolerance not elapsed)
 *   created/skipped_* recorded with a time → classified awake / sleep_affected / unknown
 *   missed           checked against the power log (missed_expected / missed_while_awake / unknown)
 *   unrecorded       no row → unrecorded_asleep / unrecorded_unexplained / unknown (never silently dropped)
 * Rows outside the grid are returned separately (out_of_grid).
 */
export function joinGrid({ window, grid, rows, nowMs, power }) {
  const every = window.every_seconds * 1000, until = Date.parse(window.until), grace = window.grace_seconds;
  const byslot = new Map(rows.map(r => [Date.parse(r.slot), r]));
  const gridSet = new Set(grid);
  const out = grid.map((slotMs, k) => {
    const base = { slot: new Date(slotMs).toISOString(), index: k, condition: conditionOf(window, slotMs) };
    const nextMs = Math.min(slotMs + every, until);
    const row = byslot.get(slotMs);
    if (!row) {
      if (nowMs < Math.max(nextMs, slotMs + grace * 1000) + CRITERIA.unrecorded_awake_tolerance_s * 1000) return { ...base, status: 'pending' };
      return { ...base, status: 'unrecorded', ...checkUnrecorded({ slotMs, nextMs }, power) };
    }
    const createdMs = Date.parse(row.created_at);
    const rec = { ...base, status: row.status, run_id: row.run_id ?? null, recorded_at: row.created_at };
    if (row.status === 'missed') return { ...rec, ...checkMissed({ slotMs, graceS: grace }, power) };
    if (row.status === 'skipped_window_closed') return { ...rec, verdict: createdMs >= until ? 'deadline_respected' : 'recorded_before_deadline' };
    return { ...rec, ...classifySlot({ slotMs, createdMs }, power) };
  });
  const outOfGrid = rows.filter(r => !gridSet.has(Date.parse(r.slot)));
  return { slots: out, out_of_grid: outOfGrid };
}

/** Per-condition tallies, so awake and sleep-affected observations stay attributable. */
export function tallyByCondition(slots) {
  const t = {};
  for (const s of slots) {
    const c = s.condition ?? '-'; t[c] ??= {};
    const k = s.class ?? s.verdict ?? s.status; t[c][k] = (t[c][k] ?? 0) + 1;
  }
  return t;
}

// ---- service log -------------------------------------------------------------------------------

/** Start → listening, shutdown duration and crash gaps from JSON-line service logs. */
export function lifecycleTimings(events) {
  const ms = e => Date.parse(e.ts);
  const starts = [], shutdowns = [], crashes = [], problems = [];
  let lastSup = null, supExited = true;
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    if (e.event === 'supervisor_started') {
      // Crash: the previous supervisor never logged supervisor_exit. The log alone only bounds the gap from its last
      // logged event (which may precede the crash); recovery is judged from the drill's recorded issue time instead.
      if (lastSup !== null && !supExited) crashes.push({ old_supervisor: lastSup, from_ms: i > 0 ? ms(events[i - 1]) : null, last_event: events[i - 1]?.event ?? null, new_supervisor: e.pid, start_ms: ms(e) });
      lastSup = e.pid; supExited = false;
      const listen = events.slice(i + 1).find(x => x.event === 'listening' || x.event === 'supervisor_started');
      if (listen?.event === 'listening') starts.push({ supervisor: e.pid, seconds: (ms(listen) - ms(e)) / 1000 });
    }
    if (e.event === 'supervisor_exit') supExited = true;
    if (e.event === 'shutdown_started') {
      const done = events.slice(i + 1).find(x => x.pid === e.pid && (x.event === 'shutdown_complete' || x.event === 'shutdown_forced' || x.event === 'shutdown_error'));
      shutdowns.push({ pid: e.pid, reason: e.reason, outcome: done?.event ?? 'missing', seconds: done ? (ms(done) - ms(e)) / 1000 : null });
    }
    if (['fatal', 'listen_error', 'shutdown_forced', 'shutdown_error'].includes(e.event)) problems.push({ ts: e.ts, event: e.event });
  }
  for (const c of crashes) {
    const listen = events.find(x => x.event === 'listening' && ms(x) >= c.start_ms);
    c.listening_ms = listen ? ms(listen) : null;
    c.to_listening_s = listen && c.from_ms !== null ? (ms(listen) - c.from_ms) / 1000 : null; // lower bound only
  }
  return { starts, shutdowns, crashes, problems };
}

/** First `listening` event strictly after issuedMs, with the supervisor that started it. */
export function recoveryAfter(events, issuedMs) {
  const ms = e => Date.parse(e.ts);
  const listen = events.find(e => e.event === 'listening' && ms(e) > issuedMs);
  if (!listen) return null;
  const sup = [...events].filter(e => e.event === 'supervisor_started' && ms(e) > issuedMs && ms(e) <= ms(listen)).at(-1);
  return { listening_at: listen.ts, recovery_s: (ms(listen) - issuedMs) / 1000, service_pid: listen.pid, supervisor_pid: sup?.pid ?? null };
}

// ---- window state ------------------------------------------------------------------------------

/**
 * OQ window lifecycle from the persisted window record, the current schedules-file digest and the
 * `schedules` startup events of the service log ({ts, file_sha256}).
 *   prepared                         OQ schedule written; the service has not loaded it yet
 *   active                           the service loaded the OQ schedule and the deadline has not passed
 *   deadline_passed_restoration_pending  the window is over (the service creates no OQ runs) but the original
 *                                    schedule is not restored yet
 *   restored_reload_pending          original file restored; the service has not reloaded it yet
 *   restored                         the service loaded the original schedule after the restoration
 *   inconsistent                     the schedules file is neither the OQ nor the original schedule
 */
export function windowStatus({ window, scheduleFileSha, scheduleEvents, nowMs }) {
  const until = Date.parse(window.until);
  const loadedAfter = (sha, t) => scheduleEvents.some(e => e.file_sha256 === sha && Date.parse(e.ts) >= t);
  if (window.restored_at) {
    if (scheduleFileSha !== window.original.sha256) return { state: 'inconsistent', detail: 'restored, but the schedules file is not the original' };
    return loadedAfter(window.original.sha256, Date.parse(window.restored_at)) ? { state: 'restored' } : { state: 'restored_reload_pending', detail: 'restart the service (launchctl) to load the original schedule' };
  }
  if (scheduleFileSha === window.original.sha256) return { state: 'inconsistent', detail: 'the original schedule is in place but no restoration was recorded' };
  if (scheduleFileSha !== window.oq_schedule_sha256) return { state: 'inconsistent', detail: 'the schedules file is neither the OQ schedule nor the original' };
  if (nowMs >= until) return { state: 'deadline_passed_restoration_pending', detail: 'no OQ runs are created after the deadline; run oq-window.mjs restore --reason completed' };
  return loadedAfter(window.oq_schedule_sha256, Date.parse(window.started_at)) ? { state: 'active' } : { state: 'prepared', detail: 'restart the service (launchctl) to load the OQ schedule' };
}

// ---- criteria ----------------------------------------------------------------------------------

/** A criterion's status from its checks: any false → FAIL; else any null → INSUFFICIENT; none → INSUFFICIENT. */
export function judge(checks) {
  if (!checks.length) return INSUFFICIENT;
  if (checks.some(c => c.ok === false)) return FAIL;
  if (checks.some(c => c.ok === null)) return INSUFFICIENT;
  return PASS;
}
const r1 = x => (x === null || x === undefined ? null : Math.round(x * 10) / 10);
const r3 = x => (x === null || x === undefined ? null : Math.round(x * 1000) / 1000); // sub-second durations (shutdowns are milliseconds)
const need = (n, min) => (n >= min ? true : null);

/**
 * Evaluate C1–C11. Every criterion needs positive evidence: an empty observation set is INSUFFICIENT, never PASS.
 * obs: { window, slots, out_of_grid, deterministic, lifecycle, drills, integrity, published, backup, restore, growth }
 */
export function evaluateCriteria(obs) {
  const C = CRITERIA, out = [];
  const add = (id, name, checks) => out.push({ id, name, status: judge(checks), checks });
  const win = obs.window, slots = obs.slots ?? [];
  const noWindow = { ok: null, name: 'OQ window record present', detail: 'no --window: the expected slot grid is unknown' };

  // C1 awake latency, condition A
  {
    const a = slots.filter(s => s.condition === 'A' && s.class === 'awake'), lat = a.map(s => s.latency_s);
    const aSleep = slots.filter(s => s.condition === 'A' && s.class === 'sleep_affected').length;
    add('C1', 'awake slot latency (condition A)', win ? [
      { ok: need(a.length, C.min_awake_slots), name: `condition A awake slots ≥ ${C.min_awake_slots}`, detail: `${a.length} (condition A sleep-affected, i.e. idle-sleep prevention not effective: ${aSleep})` },
      { ok: lat.length ? percentile(lat, 95) <= C.awake_slot_latency_p95_s : null, name: `p95 ≤ ${C.awake_slot_latency_p95_s} s`, detail: lat.length ? `p50 ${r1(percentile(lat, 50))} s, p95 ${r1(percentile(lat, 95))} s` : 'no samples' },
      { ok: lat.length ? Math.max(...lat) <= C.awake_slot_latency_max_s : null, name: `max ≤ ${C.awake_slot_latency_max_s} s`, detail: lat.length ? `${r1(Math.max(...lat))} s` : 'no samples' },
    ] : [noWindow]);
  }
  // C2 sleep-affected and missed slots
  {
    const sa = slots.filter(s => s.class === 'sleep_affected'), saB = sa.filter(s => s.condition === 'B');
    const late = sa.filter(s => s.latency_from_first_wake_s === null || s.latency_from_first_wake_s > C.sleep_slot_latency_from_wake_max_s);
    const missed = slots.filter(s => s.status === 'missed');
    const missedBad = missed.filter(s => s.verdict === 'missed_while_awake'), missedUnknown = missed.filter(s => s.verdict === 'unknown');
    add('C2', 'sleep-affected and missed slots', win ? [
      { ok: need(saB.length, C.min_sleep_affected_slots), name: `condition B sleep-affected slots ≥ ${C.min_sleep_affected_slots}`, detail: `${saB.length} (all conditions: ${sa.length})` },
      { ok: sa.length ? late.length === 0 : null, name: `every sleep-affected slot recorded ≤ ${C.sleep_slot_latency_from_wake_max_s} s after its FIRST wake`, detail: late.length ? late.map(s => `${s.slot} [${s.condition}]: ${r1(s.latency_from_first_wake_s)} s from first wake (${r1(s.latency_from_last_wake_s)} s from last)`).join('; ') : sa.length ? `max ${r1(Math.max(...sa.map(s => s.latency_from_first_wake_s)))} s` : 'no samples' },
      { ok: missedBad.length ? false : missedUnknown.length ? null : true, name: 'every missed slot was asleep through its grace period', detail: `${missed.length} missed; ${missedBad.length} while awake${missedBad.length ? ` (${missedBad.map(s => s.slot).join(', ')})` : ''}; ${missedUnknown.length} not covered by the power log` },
    ] : [noWindow]);
  }
  // C3 coverage and completeness of the expected grid
  {
    const pending = slots.filter(s => s.status === 'pending'), unknown = slots.filter(s => s.class === 'unknown' || s.verdict === 'unknown');
    const unexplained = slots.filter(s => s.verdict === 'unrecorded_unexplained'), asleep = slots.filter(s => s.verdict === 'unrecorded_asleep');
    add('C3', 'expected slot grid complete and covered', win ? [
      { ok: slots.length ? true : null, name: 'expected slots', detail: `${slots.length} of max ${win.max_slots}` },
      { ok: pending.length ? null : true, name: 'window complete (no slot still pending)', detail: `${pending.length} pending` },
      (() => {
        // Every slot can be recorded before the deadline; only an observation that reaches the deadline proves the window ended.
        const end = obs.observation_end_ms, until = Date.parse(win.until);
        const ok = Number.isFinite(end) && Number.isFinite(until) ? (end >= until ? true : null) : null;
        return { ok, name: 'observation reaches the deadline (analysis time and power-log coverage both at or after until)', detail: Number.isFinite(end) ? `observed through ${new Date(end).toISOString()}${obs.observation_end_source ? ` (${obs.observation_end_source})` : ''}; until ${win.until}` : 'no observation endpoint' };
      })(),
      { ok: unexplained.length ? false : true, name: 'no unrecorded slot while the machine was awake (scheduler failure)', detail: unexplained.length ? unexplained.map(s => `${s.slot} awake ${r1(s.awake_s)} s`).join('; ') : `0 (unrecorded while asleep: ${asleep.length})` },
      { ok: unknown.length ? null : true, name: 'every judged slot covered by the power log', detail: `${unknown.length} unknown${unknown.length ? `: ${unknown.slice(0, 5).map(s => s.slot).join(', ')}${unknown.length > 5 ? ', …' : ''}` : ''}` },
    ] : [noWindow]);
  }
  // C4 deterministic latency
  {
    const d = obs.deterministic ?? [];
    add('C4', 'deterministic latency', [
      { ok: need(d.length, C.min_deterministic_runs), name: `runs that reached the release gate ≥ ${C.min_deterministic_runs}`, detail: String(d.length) },
      { ok: d.length ? percentile(d, 95) <= C.deterministic_p95_s : null, name: `created → release approval requested p95 ≤ ${C.deterministic_p95_s} s`, detail: d.length ? `n ${d.length}, p95 ${r3(percentile(d, 95))} s` : 'no runs reached the release gate' }]);
  }
  const L = obs.lifecycle ?? { starts: [], shutdowns: [], crashes: [], problems: [] };
  const drills = obs.drills ?? [];
  const done = drills.filter(d => d.status === 'ended'), open = drills.filter(d => d.status === 'begun'); // precheck_failed drills never ran an action
  const crashD = done.filter(d => d.kind === 'crash'), gracefulD = done.filter(d => d.kind === 'graceful');
  // C5 start
  add('C5', 'start → listening', [
    { ok: need(L.starts.length, C.min_starts), name: `starts observed ≥ ${C.min_starts}`, detail: String(L.starts.length) },
    { ok: L.starts.length ? L.starts.every(s => s.seconds <= C.start_to_listening_max_s) : null, name: `every start ≤ ${C.start_to_listening_max_s} s`, detail: L.starts.length ? `${L.starts.length} start(s), max ${r3(Math.max(...L.starts.map(s => s.seconds)))} s` : 'no starts observed' }]);
  // C6 crash recovery, from the drill's recorded issue time
  {
    const slow = crashD.filter(d => d.recovery_s === null || d.recovery_s > C.crash_to_listening_max_s);
    const planned = c => crashD.some(d => c.start_ms >= Date.parse(d.issued_at) && c.start_ms <= Date.parse(d.issued_at) + 60_000);
    const unplanned = L.crashes.filter(c => !planned(c));
    add('C6', 'crash recovery (drills)', [
      { ok: need(crashD.length, C.min_crash_drills), name: `crash drills ≥ ${C.min_crash_drills}`, detail: String(crashD.length) },
      { ok: crashD.length ? slow.length === 0 : null, name: `each crash drill: issued → listening ≤ ${C.crash_to_listening_max_s} s`, detail: crashD.length ? crashD.map(d => `${r1(d.recovery_s)} s`).join(', ') : 'no drills' },
      { ok: crashD.length ? crashD.every(d => d.post_check_exit === 0) : null, name: 'each crash drill: restart-only check passed (one instance, no orphan)', detail: crashD.map(d => d.post_check_exit).join(',') || 'no drills' },
      { ok: crashD.length ? crashD.some(d => (d.pending_before ?? []).length > 0) || null : null, name: 'at least one crash drill with a pending approval', detail: crashD.map(d => (d.pending_before ?? []).length).join(',') || 'no drills' },
      win ? { ok: unplanned.length === 0, name: 'no unplanned crash in the service log', detail: unplanned.length ? unplanned.map(c => new Date(c.start_ms).toISOString()).join(', ') : '0' }
        : { ok: L.crashes.length ? null : true, name: 'no unplanned crash in the service log', detail: `${L.crashes.length} crash(es); without a window they cannot be attributed to drills` },
    ]);
  }
  // C7 shutdown
  add('C7', 'graceful shutdown', [
    { ok: need(gracefulD.length, C.min_graceful_drills), name: `graceful restart drills ≥ ${C.min_graceful_drills}`, detail: String(gracefulD.length) },
    { ok: need(L.shutdowns.length, C.min_shutdowns), name: `shutdowns observed ≥ ${C.min_shutdowns}`, detail: String(L.shutdowns.length) },
    { ok: L.shutdowns.length ? L.shutdowns.every(s => s.outcome === 'shutdown_complete' && s.seconds <= C.shutdown_max_s) : null, name: `every shutdown clean ≤ ${C.shutdown_max_s} s`, detail: L.shutdowns.length ? `${L.shutdowns.length} shutdown(s), max ${r3(Math.max(...L.shutdowns.map(s => s.seconds ?? 99)))} s` : 'no shutdowns observed' },
    { ok: L.problems.length === 0, name: 'no fatal, listen_error, shutdown_forced or shutdown_error', detail: JSON.stringify(L.problems) },
  ]);
  // C8 integrity, including the window bounds
  {
    const I = obs.integrity;
    add('C8', 'integrity', I ? [
      { ok: I.runs_in_window > 0 ? true : null, name: win ? 'runs observed in the window' : 'runs observed (baseline: all history, no window)', detail: String(I.runs_in_window) },
      { ok: I.inference_rows === 0, name: 'zero inference rows', detail: String(I.inference_rows) },
      { ok: I.duplicate_slots === 0, name: '≤ 1 row per schedule slot', detail: `${I.duplicate_slots} slot(s) with duplicates` },
      { ok: I.duplicate_outbox === 0, name: '≤ 1 outbox row per run', detail: `${I.duplicate_outbox} run(s) with duplicates${I.outbox_rows !== undefined ? `; ${I.outbox_rows} outbox row(s) in total` : ''}` },
      { ok: I.decisions_without_principal === 0, name: 'every decision by a principal', detail: `${I.decisions_without_principal} without a principal` },
      { ok: I.unexpected_run_outcomes.length === 0, name: 'run outcomes only published, expired/rejected, cancelled or in progress', detail: JSON.stringify(I.run_outcomes) },
      ...(win ? [
        { ok: (obs.out_of_grid ?? []).length === 0, name: `window bounds: no slot row outside the grid (≤ ${win.max_slots} slots, before ${win.until})`, detail: (obs.out_of_grid ?? []).map(r => `${r.slot}:${r.status}`).join(', ') || '0' },
        { ok: I.runs_after_deadline === 0, name: 'window bounds: no OQ run created at or after the deadline', detail: String(I.runs_after_deadline) },
      ] : []),
    ] : [{ ok: null, name: 'state database read', detail: 'missing' }]);
  }
  // C9 approvals across restarts + approved runs
  {
    const pub = obs.published ?? [];
    const badDrills = done.filter(d => d.post_check_exit !== 0 || d.command_exit !== 0 || d.recovery_s === null || JSON.stringify([...(d.pending_before ?? [])].sort()) !== JSON.stringify([...(d.pending_after ?? [])].sort()));
    add('C9', 'approvals across restarts; approved runs end to end', [
      { ok: need(done.length, C.min_crash_drills + C.min_graceful_drills), name: `completed drills ≥ ${C.min_crash_drills + C.min_graceful_drills}`, detail: `${done.length} (graceful ${gracefulD.length}, crash ${crashD.length})` },
      { ok: open.length === 0, name: 'no drill begun without an end record', detail: open.map(d => d.file).join(', ') || '0' },
      { ok: done.length ? badDrills.length === 0 : null, name: 'every drill: action succeeded, service listening again, restart-only check passed, pending approvals identical before and after', detail: badDrills.map(d => d.file).join(', ') || `${done.length} ok` },
      ...['graceful', 'crash'].map(kind => {
        const ds = done.filter(d => d.kind === kind);
        const preserving = ds.filter(d => (d.pending_before ?? []).length > 0 && !badDrills.includes(d));
        return { ok: preserving.length ? true : null, name: `at least one ${kind} drill preserving a pending approval`, detail: ds.length ? `pending before per ${kind} drill: ${ds.map(d => (d.pending_before ?? []).length).join(',')}; preserved in ${preserving.length}` : `no ${kind} drills` };
      }),
      { ok: need(pub.length, C.min_approved_runs), name: `approved (published) runs ≥ ${C.min_approved_runs}`, detail: String(pub.length) },
      { ok: pub.length ? pub.every(p => p.outbox_rows === 1) : null, name: 'each published run has exactly 1 outbox row', detail: pub.map(p => `${p.run_id.slice(0, 12)}:${p.outbox_rows}`).join(', ') || 'none' },
    ]);
  }
  // C10 backup and restore
  {
    const B = obs.backup, R = obs.restore, dir = obs.backup_dir ?? null, sums = obs.backup_sums_sha256 ?? null, M = obs.backup_manifest ?? null;
    // Provenance: both reports must name the analysed directory and bind the same SHA256SUMS digest as the files there now.
    let prov = null, provDetail = '-';
    if (B && R) {
      const issues = [];
      if (B.out_dir !== dir) issues.push(`backup report names ${B.out_dir ?? 'no directory'}`);
      if (R.backup !== dir) issues.push(`restore report names ${R.backup ?? 'no directory'}`);
      if (!(Date.parse(R.at) >= Date.parse(B.at))) issues.push('restore report is older than the backup');
      if (R.interrupted) issues.push(`restore test interrupted by ${R.interrupted}`);
      if (M && M.created_at !== B.at) issues.push('manifest.json is not the one this backup report describes');
      const missing = !B.sums_sha256 || !R.sums_sha256 || !sums;
      if (!missing && (B.sums_sha256 !== sums || R.sums_sha256 !== sums)) issues.push('SHA256SUMS digest differs between the reports and the backup directory');
      prov = issues.length ? false : missing ? null : true;
      provDetail = issues.length ? issues.join('; ') : missing ? 'a report predates the SHA256SUMS binding (re-run backup and restore test)' : `${dir}; SHA256SUMS ${sums.slice(0, 12)}…; ${B.at} → ${R.at}`;
    }
    add('C10', 'backup and restore', [
      (() => { const j = B ? requiredChecks(B.checks, REQUIRED_BACKUP_CHECKS) : { ok: null, detail: 'no backup-report.json' };
        return { ok: j.ok, name: `backup report: the ${REQUIRED_BACKUP_CHECKS.length} required checks present and passing (≤ 5 s, integrity, digests, zero inference)`, detail: j.detail }; })(),
      (() => {
        if (!R) return { ok: null, name: 'restore verification: the required checks present and passing', detail: 'no restore-report.json' };
        if (!M || !Array.isArray(M.published_runs)) return { ok: R.results?.some?.(c => c?.ok !== true) ? false : null, name: 'restore verification: the required checks present and passing', detail: 'no manifest.json: the per-run checks cannot be determined' };
        if (!M.published_runs.length) return { ok: null, name: 'restore verification: the required checks present and passing', detail: 'the backup has no published run, so no publication was restored' };
        const req = [...REQUIRED_RESTORE_CHECKS, ...M.published_runs.flatMap(requiredRestoreRunChecks)], j = requiredChecks(R.results, req);
        return { ok: j.ok, name: `restore verification: the ${req.length} required checks present and passing (${M.published_runs.length} published run(s))`, detail: j.detail };
      })(),
      { ok: prov, name: 'restore verification is of this backup (same directory, same SHA256SUMS, after it, not interrupted)', detail: provDetail },
    ]);
  }
  // C11 growth over the window
  {
    const G = obs.growth;
    const checks = [];
    if (!G) checks.push({ ok: null, name: 'growth baseline recorded at window start', detail: 'no window baseline' });
    else {
      checks.push({ ok: need(G.days, C.min_growth_days), name: `observed ≥ ${C.min_growth_days} day`, detail: `${r1(G.days)} d` });
      const ld = G.end.log_bytes - G.start.log_bytes, dd = G.end.db_bytes - G.start.db_bytes;
      checks.push({ ok: ld >= 0 ? true : null, name: 'log size did not shrink (no rotation/replacement during the window)', detail: `${ld} B` });
      if (G.days >= C.min_growth_days && ld >= 0) {
        checks.push({ ok: ld / G.days * 30 <= C.log_bytes_30d_max, name: 'log growth projected over 30 days ≤ 10 MiB', detail: `+${ld} B over ${r1(G.days)} d → ${Math.round(ld / G.days * 30 / 1024)} KiB` });
        checks.push({ ok: dd / G.days * 30 <= C.db_bytes_30d_max, name: 'database growth projected over 30 days ≤ 100 MiB', detail: `+${dd} B over ${r1(G.days)} d → ${Math.round(dd / G.days * 30 / 1024)} KiB` });
      }
    }
    add('C11', 'growth (window deltas)', checks);
  }
  // Without a window the analysis is a BASELINE over all history: verdicts are observations, never qualification.
  for (const c of out) c.scope = win ? 'window' : 'baseline';
  let overall = out.some(c => c.status === FAIL) ? FAIL : out.every(c => c.status === PASS) ? PASS : INSUFFICIENT;
  if (!win && overall === PASS) overall = INSUFFICIENT; // defensive: unreachable today (C1–C3 need a window)
  if (win && overall === PASS && !(obs.observation_end_ms >= Date.parse(win.until))) overall = INSUFFICIENT; // defensive: C3 already requires it
  return { criteria: out, overall, scope: win ? 'window' : 'baseline', observation_end: Number.isFinite(obs.observation_end_ms) ? new Date(obs.observation_end_ms).toISOString() : null };
}

/** Process exit code for an analysis outcome: 0 qualified, 1 a criterion failed, 3 insufficient evidence (2 = execution error). */
export const exitCodeFor = overall => (overall === PASS ? 0 : overall === FAIL ? 1 : 3);
