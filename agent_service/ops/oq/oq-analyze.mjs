// Read-only OQ analysis. Judges C1–C11 as PASS, FAIL or INSUFFICIENT_EVIDENCE; writes only --out.
//   node --disable-warning=ExperimentalWarning agent_service/ops/oq/oq-analyze.mjs \
//     [--window <oq>/window.json] --pmset FILE [--pmset FILE ...] [--drills <oq>/drills] [--backup DIR] \
//     [--base ~/.tantular-virtual-office] [--state-dir DIR] [--log FILE] [--now ISO] [--out result.json]
// Exit codes: 0 every criterion PASS (qualified) · 1 at least one criterion FAIL · 3 no FAIL but evidence
// missing (INSUFFICIENT_EVIDENCE; expected for the Phase 0 baseline) · 2 execution error (the analysis itself failed).
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import { parseSchedules, slotGrid } from '../../node/workflow/schedules.mjs';
import { FIXTURES } from '../../node/workflow/fixtures.mjs';
import { CRITERIA, PASS, FAIL, mergePowerLogs, sleepIntervals, joinGrid, tallyByCondition, lifecycleTimings, evaluateCriteria, exitCodeFor } from './oq-lib.mjs';

function main() {
  const argv = process.argv.slice(2);
  const opt = (n, d) => { const i = argv.indexOf(`--${n}`); return i >= 0 ? argv[i + 1] : d; };
  const many = n => argv.flatMap((a, i) => (a === `--${n}` ? [argv[i + 1]] : []));
  const base = opt('base', join(homedir(), '.tantular-virtual-office'));
  const stateDir = opt('state-dir', join(base, 'state')), logFile = opt('log', join(base, 'logs', 'service.log'));
  const windowFile = opt('window', null), drillsDir = opt('drills', null), backupDir = opt('backup', null) && resolve(opt('backup')), out = opt('out', null);
  const nowMs = opt('now', null) ? Date.parse(opt('now')) : Date.now();
  if (!Number.isFinite(nowMs)) throw new Error('--now must be an ISO timestamp');
  if (nowMs > Date.now() + 5_000) throw new Error('--now is in the future: an observation cannot end after the analysis runs');
  const pmsetFiles = many('pmset');
  const readJson = f => JSON.parse(readFileSync(f, 'utf8'));

  // Window (persisted by oq-window.mjs start): the expected grid, the conditions and the growth baseline.
  const window = windowFile ? readJson(windowFile) : null;
  const sinceMs = window ? Date.parse(window.started_at) : -Infinity;
  const sinceIso = window ? window.started_at : '0000';
  let grid = [], schedule = null;
  if (window) {
    [schedule] = parseSchedules({ schedules: [window.schedule] }, { fixtures: FIXTURES });
    if (schedule.id !== window.schedule_id || schedule.until !== window.until || schedule.max_slots !== window.max_slots) throw new Error('window.json is internally inconsistent');
    grid = slotGrid(schedule);
  }

  // Power logs (several saves are merged; gaps stay gaps).
  const power = mergePowerLogs(pmsetFiles.map(f => ({ name: f, text: readFileSync(f, 'utf8') })));
  const intervals = sleepIntervals(power.events);

  // Database (read-only)
  const dbFile = join(stateDir, 'service.sqlite');
  if (!existsSync(dbFile)) throw new Error(`state database not found: ${dbFile}`);
  const db = new DatabaseSync(dbFile, { readOnly: true });
  const all = (sql, ...a) => db.prepare(sql).all(...a).map(r => ({ ...r }));
  const n = (sql, ...a) => db.prepare(sql).get(...a).n;
  let joined = { slots: [], out_of_grid: [] };
  if (window) {
    const rows = all('SELECT schedule_id, slot, status, run_id, created_at FROM wf_schedule_slots WHERE schedule_id = ? ORDER BY slot', window.schedule_id);
    joined = joinGrid({ window, grid, rows, nowMs, power: { intervals, coverage: power.coverage } });
  }
  const deterministic = all('SELECT r.created_at AS c, a.requested_at AS q FROM wf_runs r JOIN wf_approvals a ON a.run_id = r.id AND a.gate_seq = 4 WHERE r.created_at >= ?', sinceIso).map(x => (Date.parse(x.q) - Date.parse(x.c)) / 1000);
  const runOutcomes = {};
  for (const r of all("SELECT status, COALESCE(json_extract(error_json, '$.code'), '-') AS code FROM wf_runs WHERE created_at >= ?", sinceIso)) { const k = `${r.status}${r.code !== '-' ? `:${r.code}` : ''}`; runOutcomes[k] = (runOutcomes[k] ?? 0) + 1; }
  const allowed = ['succeeded', 'failed:approval_expired', 'failed:approval_rejected', 'awaiting_approval', 'running', 'queued', 'cancelled'];
  const integrity = {
    runs_in_window: Object.values(runOutcomes).reduce((a, b) => a + b, 0),
    inference_rows: n('SELECT COUNT(*) AS n FROM wf_inference'),
    duplicate_slots: all('SELECT schedule_id, slot FROM wf_schedule_slots GROUP BY 1,2 HAVING COUNT(*) > 1').length,
    duplicate_outbox: all('SELECT run_id FROM wf_outbox GROUP BY run_id HAVING COUNT(*) > 1').length,
    decisions_without_principal: n("SELECT COUNT(*) AS n FROM wf_approvals WHERE status IN ('approved','consumed','rejected') AND decided_by IS NULL"),
    run_outcomes: runOutcomes, unexpected_run_outcomes: Object.keys(runOutcomes).filter(k => !allowed.includes(k)),
    outbox_rows: n('SELECT COUNT(*) AS n FROM wf_outbox'),
    runs_after_deadline: window ? n('SELECT COUNT(*) AS n FROM wf_schedule_slots WHERE schedule_id = ? AND run_id IS NOT NULL AND created_at >= ?', window.schedule_id, window.until) : 0,
  };
  const published = all("SELECT r.id AS run_id, (SELECT COUNT(*) FROM wf_outbox o WHERE o.run_id = r.id) AS outbox_rows FROM wf_runs r WHERE r.deliverable_status = 'published' AND r.created_at >= ?", sinceIso);
  const pageBytes = db.prepare('PRAGMA page_count').get().page_count * db.prepare('PRAGMA page_size').get().page_size;
  db.close();

  // Service log (lifecycle inside the window)
  if (!existsSync(logFile)) throw new Error(`service log not found: ${logFile}`);
  const events = readFileSync(logFile, 'utf8').split('\n').map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(e => e && Date.parse(e.ts) >= sinceMs && Date.parse(e.ts) <= nowMs);
  const lifecycle = lifecycleTimings(events);

  // Drill records (oq-drill.mjs), backup and restore reports
  const drills = drillsDir && existsSync(drillsDir) ? readdirSync(drillsDir).filter(f => /^drill-.*\.json$/.test(f)).sort().map(f => ({ file: f, ...readJson(join(drillsDir, f)) })) : [];
  const backup = backupDir && existsSync(join(backupDir, 'backup-report.json')) ? readJson(join(backupDir, 'backup-report.json')) : null;
  const restore = backupDir && existsSync(join(backupDir, 'restore-report.json')) ? readJson(join(backupDir, 'restore-report.json')) : null;
  const backupManifest = backupDir && existsSync(join(backupDir, 'manifest.json')) ? readJson(join(backupDir, 'manifest.json')) : null;
  const backupSums = backupDir && existsSync(join(backupDir, 'SHA256SUMS')) ? createHash('sha256').update(readFileSync(join(backupDir, 'SHA256SUMS'))).digest('hex') : null;

  // Growth: deltas from the window baseline, not totals.
  const growth = window?.baseline ? { start: window.baseline, end: { at: new Date(nowMs).toISOString(), log_bytes: statSync(logFile).size, db_bytes: pageBytes }, days: (nowMs - Date.parse(window.baseline.at)) / 86_400_000 } : null;

  const res = evaluateCriteria({ window, slots: joined.slots, out_of_grid: joined.out_of_grid, deterministic, lifecycle, drills, integrity, published, backup, restore, backup_dir: backupDir, backup_sums_sha256: backupSums, backup_manifest: backupManifest, growth,
    // Observation endpoint: the analysis time, bounded by how far the power log actually reaches.
    observation_end_ms: power.coverage.length ? Math.min(nowMs, Math.max(...power.coverage.map(c => c.to))) : null,
    observation_end_source: power.coverage.length ? (Math.max(...power.coverage.map(c => c.to)) < nowMs ? 'last power-log capture' : 'analysis time') : null });
  const word = s => (s === PASS ? 'PASS' : s === FAIL ? 'FAIL' : 'INSUFFICIENT EVIDENCE');
  const label = s => (window ? word(s) : `${word(s)} (baseline)`); // no window: observations over all history, never a qualification verdict
  for (const w of power.warnings) console.log(`WARN  power log: ${w}`);
  if (!pmsetFiles.length) console.log('WARN  power log: none supplied (--pmset); every judged slot is "unknown"');
  if (window) console.log(`INFO  window ${window.schedule_id}: ${window.anchor} → ${window.until}, ${grid.length} expected slots; observed through ${res.observation_end ?? 'unknown'}; by condition ${JSON.stringify(tallyByCondition(joined.slots))}`);
  else console.log('INFO  no --window: BASELINE analysis over all history. Verdicts marked (baseline) are observations, not qualification; C1–C3 and C11 need a window.');
  for (const c of res.criteria) {
    console.log(`${label(c.status).padEnd(window ? 21 : 32)} ${c.id} ${c.name}`);
    for (const k of c.checks) console.log(`    ${k.ok === true ? 'ok  ' : k.ok === false ? 'FAIL' : 'MISS'}  ${k.name}: ${k.detail}`);
  }
  const counts = { PASS: res.criteria.filter(c => c.status === PASS).length, FAIL: res.criteria.filter(c => c.status === FAIL).length };
  counts.INSUFFICIENT = res.criteria.length - counts.PASS - counts.FAIL;
  if (!window) console.log(`\nBASELINE ONLY (no OQ window): not a qualification verdict. ${counts.PASS} observed passing, ${counts.FAIL} failing, ${counts.INSUFFICIENT} without evidence.`);
  else console.log(res.overall === PASS ? '\nOQ QUALIFIED: all 11 criteria PASS'
    : res.overall === FAIL ? `\nOQ NOT QUALIFIED: ${counts.FAIL} criterion/criteria FAIL, ${counts.INSUFFICIENT} with insufficient evidence`
      : `\nOQ NOT QUALIFIED (incomplete): ${counts.INSUFFICIENT} criterion/criteria with insufficient evidence, 0 FAIL`);
  if (out) writeFileSync(out, JSON.stringify({ at: new Date(nowMs).toISOString(), scope: res.scope, window: windowFile, criteria_thresholds: CRITERIA, overall: res.overall, criteria: res.criteria,
    by_condition: tallyByCondition(joined.slots), slots: joined.slots, out_of_grid: joined.out_of_grid, lifecycle, drills, power: { files: power.files, coverage: power.coverage.map(c => ({ from: new Date(c.from).toISOString(), to: new Date(c.to).toISOString() })), warnings: power.warnings },
    sleep_intervals: intervals.map(iv => ({ from: new Date(iv.from).toISOString(), to: iv.to && new Date(iv.to).toISOString() })), growth }, null, 1));
  return exitCodeFor(res.overall);
}

try { process.exitCode = main(); }
catch (e) { console.error(`EXECUTION ERROR (analysis did not run to completion): ${e?.message ?? e}`); process.exitCode = 2; }
