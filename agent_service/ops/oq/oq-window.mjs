// OQ window: persist a bounded qualification window, preserve the original schedule, and restore it.
//   node --disable-warning=ExperimentalWarning agent_service/ops/oq/oq-window.mjs start  [--in-minutes 5] [--every-minutes 15] [--hours 48] [--condition-a-hours 24]
//   node --disable-warning=ExperimentalWarning agent_service/ops/oq/oq-window.mjs status [--expect STATE]
//   node --disable-warning=ExperimentalWarning agent_service/ops/oq/oq-window.mjs restore --reason completed|aborted
// Common: [--base ~/.tantular-virtual-office] [--oq-dir <base>/oq] [--schedules <base>/schedules.json] [--plist FILE] [--log FILE] [--now ISO]
//
// start   refuses if a window already exists; copies the original schedules file (sha256 recorded), writes the
//         bounded OQ schedule (until + max_slots, enforced by the service itself across restarts and sleep),
//         and records the growth baseline. It never touches launchd: the operator restarts the service.
// status  prepared | active | deadline_passed_restoration_pending |
//         restored_reload_pending | restored | inconsistent   (exit 1 if --expect does not match)
// restore puts the byte-identical original back (verified by sha256). "completed" is refused before the deadline.
// Neither command changes the plist, ProcessType, inference settings or the database.
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { parseSchedules, slotGrid } from '../../node/workflow/schedules.mjs';
import { FIXTURES } from '../../node/workflow/fixtures.mjs';
import { CRITERIA, windowStatus } from './oq-lib.mjs';

const argv = process.argv.slice(2), cmd = argv[0];
const opt = (n, d) => { const i = argv.indexOf(`--${n}`); return i >= 0 ? argv[i + 1] : d; };
const base = opt('base', join(homedir(), '.tantular-virtual-office'));
const oqDir = opt('oq-dir', join(base, 'oq'));
const schedFile = opt('schedules', join(base, 'schedules.json'));
const plist = opt('plist', join(homedir(), 'Library', 'LaunchAgents', 'com.tantular.virtual-office.plist'));
const logFile = opt('log', join(base, 'logs', 'service.log'));
const stateDir = opt('state-dir', join(base, 'state'));
const nowMs = opt('now', null) ? Date.parse(opt('now')) : Date.now();
const windowFile = join(oqDir, 'window.json');
const sha = b => createHash('sha256').update(b).digest('hex');
const die = (msg, code = 2) => { console.error(`refusing: ${msg}`); process.exit(code); };
const atomicWrite = (file, text) => { const tmp = `${file}.tmp-${process.pid}`; writeFileSync(tmp, text, { mode: 0o600 }); renameSync(tmp, file); };
const scheduleEvents = () => (existsSync(logFile) ? readFileSync(logFile, 'utf8').split('\n').map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(e => e?.event === 'schedules' && e.file_sha256) : []);
const dbBytes = () => { const db = new DatabaseSync(join(stateDir, 'service.sqlite'), { readOnly: true }); try { return db.prepare('PRAGMA page_count').get().page_count * db.prepare('PRAGMA page_size').get().page_size; } finally { db.close(); } };

if (!Number.isFinite(nowMs)) die('--now must be an ISO timestamp');

if (cmd === 'start') {
  if (existsSync(windowFile)) die(`${windowFile} exists: one window at a time (use a new --oq-dir after restoring)`);
  const inMin = Number(opt('in-minutes', '5')), every = Number(opt('every-minutes', '15')), hours = Number(opt('hours', '48')), aHours = Number(opt('condition-a-hours', '24'));
  if (!Number.isInteger(inMin) || inMin < 2 || inMin > 60) die('--in-minutes must be an integer from 2 to 60');
  if (!Number.isInteger(every) || every < 5 || every > 1440) die('--every-minutes must be an integer from 5 to 1440');
  if (!(hours > 0 && hours <= CRITERIA.window_max_hours)) die(`--hours must be > 0 and ≤ ${CRITERIA.window_max_hours}`);
  if (!(aHours >= 0 && aHours <= hours)) die('--condition-a-hours must be from 0 to --hours');
  const maxSlots = Math.floor(hours * 60 / every);
  if (maxSlots < 1 || maxSlots > CRITERIA.window_max_slots) die(`the window would have ${maxSlots} slots; the maximum is ${CRITERIA.window_max_slots}`);
  if (!existsSync(schedFile)) die(`${schedFile} not found: there is no original schedule to preserve`);
  const originalText = readFileSync(schedFile, 'utf8');
  const original = parseSchedules(JSON.parse(originalText), { fixtures: FIXTURES }); // must be valid to be restorable
  if (original.some(s => s.until || s.max_slots)) die('the current schedules file is already bounded (an OQ schedule?); restore the original first');
  if (!existsSync(stateDir) || !existsSync(logFile)) die('state directory or service log missing: is the service installed?');
  mkdirSync(oqDir, { recursive: true, mode: 0o700 });
  const copy = join(oqDir, 'schedules.original.json');
  if (existsSync(copy) && sha(readFileSync(copy)) !== sha(originalText)) die(`${copy} exists and differs from the current schedules file`);
  copyFileSync(schedFile, copy);
  if (sha(readFileSync(copy)) !== sha(originalText)) die('copy verification failed', 1);
  const anchorMs = Math.ceil((nowMs + inMin * 60_000) / 60_000) * 60_000;
  const untilMs = anchorMs + maxSlots * every * 60_000; // = anchor + hours (rounded down to whole slots)
  const f = FIXTURES.find(x => x.id === 'penjualan-baseline');
  const schedule = { id: 'oq-penjualan-15m', every_seconds: every * 60, anchor: new Date(anchorMs).toISOString(), until: new Date(untilMs).toISOString(), max_slots: maxSlots, grace_seconds: 900,
    fixture_id: f.id, requested_by: 'keu-pemohon', inputs: { ...structuredClone(f.suggested), narrative: { finance: false, executive: false } } };
  if (every !== 15) schedule.id = `oq-penjualan-${every}m`;
  const doc = { schedules: [schedule] };
  const [parsed] = parseSchedules(doc, { fixtures: FIXTURES });
  const grid = slotGrid(parsed);
  if (grid.length !== maxSlots) die(`internal: grid ${grid.length} ≠ max_slots ${maxSlots}`, 1);
  const oqText = `${JSON.stringify(doc, null, 1)}\n`;
  const splitMs = anchorMs + aHours * 3_600_000;
  const window = {
    version: 1, schedule_id: schedule.id, schedule, anchor: schedule.anchor, until: schedule.until, max_slots: maxSlots, every_seconds: schedule.every_seconds, grace_seconds: 900,
    conditions: [{ id: 'A', description: 'awake: idle sleep prevented (caffeinate -i)', from: schedule.anchor, to: new Date(Math.min(splitMs, untilMs)).toISOString() },
      { id: 'B', description: 'normal power policy (sleep allowed)', from: new Date(Math.min(splitMs, untilMs)).toISOString(), to: schedule.until }].filter(c => c.from < c.to),
    started_at: new Date(nowMs).toISOString(),
    original: { path: schedFile, copy, sha256: sha(originalText), ids: original.map(s => s.id) },
    oq_schedule_sha256: sha(oqText),
    plist_sha256: existsSync(plist) ? sha(readFileSync(plist)) : null,
    baseline: { at: new Date(nowMs).toISOString(), log_bytes: statSync(logFile).size, db_bytes: dbBytes() },
  };
  writeFileSync(windowFile, `${JSON.stringify(window, null, 1)}\n`, { mode: 0o600, flag: 'wx' });
  atomicWrite(schedFile, oqText);
  if (sha(readFileSync(schedFile)) !== window.oq_schedule_sha256) die('schedules file verification failed', 1);
  const aSeconds = Math.max(0, Math.round((splitMs - nowMs) / 1000));
  console.log(`window ${schedule.id}: ${maxSlots} slots every ${every} min, ${schedule.anchor} → ${schedule.until} (deadline; no OQ run is created at or after it)`);
  console.log(`condition A until ${window.conditions[0]?.to ?? '-'}; condition B until ${schedule.until}`);
  console.log(`original schedule preserved: ${copy} (sha256 ${window.original.sha256.slice(0, 16)}…)`);
  console.log(`state: prepared. Restart the service to load it, then confirm with: oq-window.mjs status --expect active`);
  console.log(`condition A (own terminal, keep it open): caffeinate -i -t ${aSeconds}`);
  process.exit(0);
}

if (!existsSync(windowFile)) die(`${windowFile} not found: no OQ window has been started`);
const window = JSON.parse(readFileSync(windowFile, 'utf8'));
const currentSha = () => (existsSync(schedFile) ? sha(readFileSync(schedFile)) : null);

if (cmd === 'status') {
  const st = windowStatus({ window, scheduleFileSha: currentSha(), scheduleEvents: scheduleEvents(), nowMs });
  const plistNow = existsSync(plist) ? sha(readFileSync(plist)) : null;
  console.log(JSON.stringify({ state: st.state, detail: st.detail ?? null, schedule_id: window.schedule_id, until: window.until, max_slots: window.max_slots,
    restored_at: window.restored_at ?? null, restore_reason: window.restore_reason ?? null, aborted_at: window.aborted_at ?? null,
    plist_unchanged: window.plist_sha256 === null ? null : plistNow === window.plist_sha256 }, null, 1));
  const expect = opt('expect', null);
  process.exit(expect && expect !== st.state ? 1 : 0);
}

if (cmd === 'restore') {
  const reason = opt('reason', null);
  if (!['completed', 'aborted'].includes(reason)) die('--reason completed|aborted is required');
  if (window.restored_at) { console.log(`already restored at ${window.restored_at} (${window.restore_reason}); nothing to do`); process.exit(0); }
  if (reason === 'completed' && nowMs < Date.parse(window.until)) die(`the window runs until ${window.until}; use --reason aborted to end it early`);
  const copyText = readFileSync(window.original.copy);
  if (sha(copyText) !== window.original.sha256) die('the preserved original no longer matches its recorded sha256', 1);
  const cur = currentSha();
  if (cur !== window.oq_schedule_sha256 && cur !== window.original.sha256) die('the schedules file is neither the OQ schedule nor the original; inspect it before restoring', 1);
  atomicWrite(window.original.path, copyText);
  if (sha(readFileSync(window.original.path)) !== window.original.sha256) die('restored file verification failed', 1);
  const t = new Date(nowMs).toISOString();
  const next = { ...window, restored_at: t, restore_reason: reason, ...(reason === 'aborted' ? { aborted_at: window.aborted_at ?? t } : {}) };
  atomicWrite(windowFile, `${JSON.stringify(next, null, 1)}\n`);
  console.log(`original schedule restored (${window.original.ids.join(', ')}; sha256 verified). state: restored_reload_pending.`);
  console.log('Restart the service to load it, then confirm with: oq-window.mjs status --expect restored');
  process.exit(0);
}

die('usage: oq-window.mjs start|status|restore …');
