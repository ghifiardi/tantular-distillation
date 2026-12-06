// Records one restart drill with its own timestamps, so recovery is measured from the moment the action was issued
// (the service's last log line can come after the crash and would under-state recovery). It never runs launchctl:
// the operator runs the action between `begin` and `end`, on one command line:
//   node … oq-drill.mjs begin --kind crash && { launchctl kill SIGKILL gui/$(id -u)/com.tantular.virtual-office; node … oq-drill.mjs end --command-exit $?; }
// begin  refuses while another drill is open or outside the OQ window; runs the launchd check (baseline memo in the
//        drill folder, so the installation's own check-last.json is not touched); records pending approvals;
//        records issued_at as its LAST action, immediately before the shell runs the action.
// end    waits for the first `listening` after issued_at (recovery_s), runs `check-launchd --restart-only` against the
//        drill's baseline, records pending approvals after, and closes the drill. Exit 0 only if everything passed.
// Common: [--base ~/.tantular-virtual-office] [--oq-dir <base>/oq] [--log FILE] [--wait-seconds 60] [--check-script FILE (tests)]
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { recoveryAfter } from './oq-lib.mjs';

const argv = process.argv.slice(2), cmd = argv[0];
const opt = (n, d) => { const i = argv.indexOf(`--${n}`); return i >= 0 ? argv[i + 1] : d; };
const base = opt('base', join(homedir(), '.tantular-virtual-office'));
const oqDir = opt('oq-dir', join(base, 'oq')), drills = join(oqDir, 'drills'), openFile = join(drills, 'open.json');
const logFile = opt('log', join(base, 'logs', 'service.log'));
const checkScript = opt('check-script', fileURLToPath(new URL('../check-launchd.mjs', import.meta.url)));
const checkArgs = argv.flatMap((a, i) => (a === '--check-arg' ? [argv[i + 1]] : []));
const die = (msg, code = 2) => { console.error(`refusing: ${msg}`); process.exit(code); };
const readJson = f => JSON.parse(readFileSync(f, 'utf8'));
const check = (memo, extra, outFile) => {
  const r = spawnSync(process.execPath, ['--disable-warning=ExperimentalWarning', checkScript, '--base', base, '--log', logFile, '--memo', memo, ...checkArgs, ...extra], { encoding: 'utf8' });
  writeFileSync(outFile, `${r.stdout ?? ''}${r.stderr ?? ''}`);
  process.stdout.write(r.stdout ?? '');
  return r.status ?? -1;
};
const pendingIds = memo => (existsSync(memo) ? (readJson(memo).pending ?? []).map(p => p.id).sort() : null);

if (cmd === 'begin') {
  const kind = opt('kind', null);
  if (!['graceful', 'crash'].includes(kind)) die('--kind graceful|crash is required');
  if (existsSync(openFile)) die(`another drill is open (${readJson(openFile).file}); finish it with "end" first`);
  const wf = join(oqDir, 'window.json');
  if (!existsSync(wf)) die(`${wf} not found: drills belong to an OQ window`);
  const w = readJson(wf);
  if (w.restored_at || Date.now() >= Date.parse(w.until) || Date.now() < Date.parse(w.started_at)) die('the OQ window is not open');
  mkdirSync(drills, { recursive: true, mode: 0o700 });
  const stamp = new Date().toISOString().replace(/[:.]/g, '-'), id = `drill-${stamp}-${kind}`;
  const memo = join(drills, `${id}.memo.json`);
  const pre = check(memo, [], join(drills, `${id}.pre-check.txt`));
  const record = { kind, status: pre === 0 ? 'begun' : 'precheck_failed', pre_check_exit: pre, pending_before: pendingIds(memo), memo: `${id}.memo.json` };
  if (pre !== 0) { writeFileSync(join(drills, `${id}.json`), JSON.stringify(record, null, 1)); die('the baseline check failed; the drill was not started (do not run the action)', 1); }
  record.issued_at = new Date().toISOString(); // last action: the shell runs the drill action next
  writeFileSync(join(drills, `${id}.json`), JSON.stringify(record, null, 1));
  writeFileSync(openFile, JSON.stringify({ file: `${id}.json` }));
  console.log(`drill ${id} begun; issued_at ${record.issued_at}; pending approvals ${record.pending_before.length}`);
  process.exit(0);
}

if (cmd === 'end') {
  if (!existsSync(openFile)) die('no open drill');
  const raw = opt('command-exit', null), commandExit = Number(raw);
  if (raw === null || !Number.isInteger(commandExit)) die('--command-exit <the action\'s exit status> is required');
  const file = join(drills, readJson(openFile).file), rec = readJson(file);
  const issuedMs = Date.parse(rec.issued_at), waitMs = Number(opt('wait-seconds', '60')) * 1000;
  const readLog = () => (existsSync(logFile) ? readFileSync(logFile, 'utf8').split('\n').map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : []);
  let rcv = null;
  for (const end = Date.now() + waitMs; Date.now() < end && !(rcv = recoveryAfter(readLog(), issuedMs));) await new Promise(r => setTimeout(r, 250));
  rcv ??= recoveryAfter(readLog(), issuedMs);
  const memo = join(drills, rec.memo);
  const post = check(memo, ['--restart-only'], join(drills, rec.memo.replace('.memo.json', '.post-check.txt')));
  const after = pendingIds(memo);
  const done = { ...rec, status: 'ended', ended_at: new Date().toISOString(), command_exit: commandExit,
    listening_at: rcv?.listening_at ?? null, recovery_s: rcv?.recovery_s ?? null, supervisor_pid: rcv?.supervisor_pid ?? null, service_pid: rcv?.service_pid ?? null,
    post_check_exit: post, pending_after: after };
  done.ok = commandExit === 0 && rcv !== null && post === 0 && JSON.stringify(after) === JSON.stringify(rec.pending_before);
  writeFileSync(file, JSON.stringify(done, null, 1));
  rmSync(openFile);
  console.log(`drill ${rec.kind}: action exit ${commandExit}; ${rcv ? `listening ${rcv.recovery_s} s after issue` : `NOT listening within ${waitMs / 1000} s`}; restart-only check exit ${post}; pending ${rec.pending_before.length} → ${after?.length ?? '?'}; ${done.ok ? 'OK' : 'FAILED'}`);
  process.exit(done.ok ? 0 : 1);
}

die('usage: oq-drill.mjs begin --kind graceful|crash | end --command-exit N');
