// Schedule definitions for unattended workflow creation. Pure validation and slot arithmetic;
// the durable side (one row per schedule slot, UNIQUE) lives in the workflow store.
//
// A schedule fires on slots anchor + k·every. Each tick considers only the LATEST due slot:
// it is created if it is within grace, recorded as `missed` if older, and never backfilled.
// Scheduled runs never request inference (narratives must be false), and they stop at the
// approval gates like any other run: nothing is approved automatically.
//
// Optional bounds (used by the operational qualification): `until` (zoned ISO, exclusive) and
// `max_slots`. A bounded schedule has slots k = 0 .. max_slots-1 with slot < until, and no run is
// created at or after `until` (even for an earlier slot still within grace). Both are pure
// arithmetic on the schedule file and the clock, so they hold across restarts and sleep.
const ID = /^[a-z0-9_-]{1,40}$/;
const KEYS = ['id', 'every_seconds', 'anchor', 'grace_seconds', 'fixture_id', 'requested_by', 'inputs', 'enabled', 'until', 'max_slots'];

export function parseSchedules(raw, { fixtures }) {
  if (raw === null || typeof raw !== 'object' || !Array.isArray(raw.schedules)) throw new Error('Schedules file must be {"schedules":[...]}.');
  const seen = new Set();
  return raw.schedules.map((s, i) => {
    const where = `schedules[${i}]`;
    if (s === null || typeof s !== 'object' || Array.isArray(s) || Object.keys(s).some(k => !KEYS.includes(k))) throw new Error(`${where}: unknown or malformed fields.`);
    if (!ID.test(s.id ?? '') || seen.has(s.id)) throw new Error(`${where}: id must be unique and match [a-z0-9_-]{1,40}.`);
    seen.add(s.id);
    if (!Number.isInteger(s.every_seconds) || s.every_seconds < 10 || s.every_seconds > 7 * 86400) throw new Error(`${where}: every_seconds must be an integer from 10 to 604800.`);
    const anchor = Date.parse(s.anchor ?? '');
    if (!Number.isFinite(anchor) || !/(Z|[+-]\d{2}:\d{2})$/.test(s.anchor)) throw new Error(`${where}: anchor must be an ISO timestamp with a zone.`);
    const grace = s.grace_seconds ?? 900;
    if (!Number.isInteger(grace) || grace < 0 || grace > 86400) throw new Error(`${where}: grace_seconds must be an integer from 0 to 86400.`);
    if (!fixtures.some(f => f.id === s.fixture_id)) throw new Error(`${where}: fixture_id must name a built-in synthetic fixture.`);
    if (!ID.test(s.requested_by ?? '')) throw new Error(`${where}: requested_by must be a principal id.`);
    if (s.inputs === null || typeof s.inputs !== 'object' || Array.isArray(s.inputs) || Object.hasOwn(s.inputs, 'source_id')) throw new Error(`${where}: inputs must be a run request without source_id.`);
    if (s.inputs.narrative?.finance !== false || s.inputs.narrative?.executive !== false) throw new Error(`${where}: scheduled runs must set narrative.finance and narrative.executive to false (no unattended inference).`);
    if (s.enabled !== undefined && typeof s.enabled !== 'boolean') throw new Error(`${where}: enabled must be a boolean.`);
    let untilMs = null;
    if (s.until !== undefined) {
      untilMs = Date.parse(s.until);
      if (typeof s.until !== 'string' || !Number.isFinite(untilMs) || !/(Z|[+-]\d{2}:\d{2})$/.test(s.until) || untilMs <= anchor) throw new Error(`${where}: until must be an ISO timestamp with a zone, after the anchor.`);
    }
    if (s.max_slots !== undefined && (!Number.isInteger(s.max_slots) || s.max_slots < 1 || s.max_slots > 100000)) throw new Error(`${where}: max_slots must be an integer from 1 to 100000.`);
    return Object.freeze({ id: s.id, every_seconds: s.every_seconds, anchor: s.anchor, anchor_ms: anchor, grace_seconds: grace, fixture_id: s.fixture_id, requested_by: s.requested_by, inputs: structuredClone(s.inputs), enabled: s.enabled !== false,
      ...(untilMs !== null ? { until: s.until, until_ms: untilMs } : {}), ...(s.max_slots !== undefined ? { max_slots: s.max_slots } : {}) });
  });
}

/** Latest slot time (ms) at or before now, or null before the anchor. */
export function latestSlot(schedule, nowMs) {
  if (nowMs < schedule.anchor_ms) return null;
  const every = schedule.every_seconds * 1000;
  return schedule.anchor_ms + Math.floor((nowMs - schedule.anchor_ms) / every) * every;
}
export const nextSlot = (schedule, nowMs) => (nowMs < schedule.anchor_ms ? schedule.anchor_ms : latestSlot(schedule, nowMs) + schedule.every_seconds * 1000);

/** Slot index k for slot time slotMs (anchor + k·every). */
export const slotIndex = (schedule, slotMs) => Math.round((slotMs - schedule.anchor_ms) / (schedule.every_seconds * 1000));

/**
 * Window bound for a bounded schedule: null when a run may be created for slotMs at nowMs, otherwise
 *   'after_window'      slot ≥ until or index ≥ max_slots: outside the grid, nothing is recorded;
 *   'deadline_passed'   the slot is inside the grid but now ≥ until: recorded, never run.
 */
export function windowBound(schedule, slotMs, nowMs) {
  if (schedule.until_ms !== undefined && slotMs >= schedule.until_ms) return 'after_window';
  if (schedule.max_slots !== undefined && slotIndex(schedule, slotMs) >= schedule.max_slots) return 'after_window';
  if (schedule.until_ms !== undefined && nowMs >= schedule.until_ms) return 'deadline_passed';
  return null;
}

/** Expected slot grid of a bounded schedule: [slotMs], at most max_slots, all < until. */
export function slotGrid(schedule) {
  if (schedule.until_ms === undefined && schedule.max_slots === undefined) throw new Error('slotGrid needs a bounded schedule (until or max_slots).');
  const out = [], every = schedule.every_seconds * 1000;
  for (let k = 0; ; k++) {
    const t = schedule.anchor_ms + k * every;
    if ((schedule.until_ms !== undefined && t >= schedule.until_ms) || (schedule.max_slots !== undefined && k >= schedule.max_slots)) break;
    out.push(t);
  }
  return out;
}
