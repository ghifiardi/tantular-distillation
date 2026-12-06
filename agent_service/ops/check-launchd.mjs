// Read-only verification of the launchd-managed agent service. Prints PASS/FAIL/INFO lines; exits 1 on any FAIL.
//   sh agent_service/ops/check-launchd.sh [--expect running|stopped] [--restart-only] [--port 8796] [--base ~/.tantular-virtual-office] [--memo FILE]
// - Processes count only if the executable is node, the script is an argument, and AGENT_STATE_DIR is this
//   installation's state (ps -E). A shell whose command text merely mentions the scripts is not a process of ours.
// - The port must have exactly one listening socket, bound to exactly 127.0.0.1:<port>, owned by the service,
//   and the service may own no other listening socket.
// - Approvals are compared with the previous check (<base>/check-last.json, or --memo FILE). --restart-only: nothing may have
//   been decided since that baseline; every pending approval must still be pending with the same expiry and digest.
// Never modifies the service or its state; it only writes check-last.json for the next comparison.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir, userInfo } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { spawnSync } from 'node:child_process';
import { parsePs, classify, parseLsofListen, evaluateListener, evaluateApprovals, parseLaunchctlPrint, evaluateLaunchdState, stateDirOf } from './check-lib.mjs';

const argv = process.argv.slice(2);
const opt = (name, dflt) => { const i = argv.indexOf(`--${name}`); return i >= 0 ? argv[i + 1] : dflt; };
const expect = opt('expect', 'running');
const restartOnly = argv.includes('--restart-only');
const label = opt('label', 'com.tantular.virtual-office');
const port = Number(opt('port', '8796'));
const base = opt('base', join(homedir(), '.tantular-virtual-office'));
const stateDir = opt('state-dir', join(base, 'state'));
const logFile = opt('log', join(base, 'logs', 'service.log'));
// Tests only: read launchctl-print text (real format) from a file instead of running launchctl.
const launchctlFile = opt('launchctl-output', null), launchctlStatus = Number(opt('launchctl-status', '0'));
const results = [];
const check = (ok, name, detail = '') => results.push({ ok: !!ok, name, detail });
const info = (name, detail) => results.push({ ok: null, name, detail });
const sh = (cmd, args) => { try { return execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }); } catch (e) { return e.stdout ?? ''; } };

// 1. launchd: exact normalized state (running | not running | not loaded | unknown); unknown always fails.
let ld;
if (launchctlFile) { const t = readFileSync(launchctlFile, 'utf8'); ld = launchctlStatus === 0 ? { status: 0, stdout: t, stderr: '' } : { status: launchctlStatus, stdout: '', stderr: t }; }
else { const r = spawnSync('launchctl', ['print', `gui/${userInfo().uid}/${label}`], { encoding: 'utf8' }); ld = { status: r.status ?? -1, stdout: r.stdout ?? '', stderr: r.stderr ?? '' }; }
const launchd = parseLaunchctlPrint(ld);
const ldPid = launchd.pid;
info('launchd', `state=${launchd.state}${launchd.raw && launchd.raw !== launchd.state ? ` (raw "${launchd.raw}")` : ''} pid=${ldPid ?? '-'} last_exit=${launchd.last_exit ?? '-'}${launchctlFile ? ' [from file]' : ''}${restartOnly ? ' (restart-only check)' : ''}`);
const LD = evaluateLaunchdState(launchd, expect);

// 2. processes and listener
const procs = parsePs(sh('ps', ['-E', '-ww', '-axo', 'pid=,ppid=,pgid=,command=']), sh('ps', ['-axo', 'pid=,comm=']));
const { supervisors: sups, services: mains, others: allOthers } = classify(procs, stateDir);
// Default: every other copy on the machine counts. Tests may scope this (--others-under <prefix>) so that a
// real installation running on the same machine is reported as INFO instead of failing the test.
const othersUnder = opt('others-under', null);
const others = othersUnder ? allOthers.filter(p => (stateDirOf(p.cmd) ?? '').startsWith(othersUnder)) : allOthers;
if (othersUnder && allOthers.length > others.length) info('other copies outside --others-under (not counted)', `${allOthers.length - others.length}`);
const portSockets = parseLsofListen(sh('lsof', ['-nP', `-iTCP:${port}`, '-sTCP:LISTEN', '-FpPn']));
if (expect === 'running') {
  check(LD.ok, 'launchd state is exactly "running" with a valid pid', LD.detail);
  check(sups.length === 1 && sups[0].pid === ldPid, 'exactly one supervisor, and it is the launchd job', sups.map(p => p.pid).join(',') || 'none');
  check(mains.length === 1 && mains[0].ppid === ldPid, 'exactly one service process, child of the supervisor', mains.map(p => `${p.pid}(ppid ${p.ppid})`).join(',') || 'none');
  check(mains.length === 1 && mains[0].pgid === sups[0]?.pgid, 'service is in the job process group (launchd reaps it)', mains.map(p => `pgid ${p.pgid}`).join(','));
  const servicePid = mains[0]?.pid ?? -1;
  const serviceSockets = servicePid > 0 ? parseLsofListen(sh('lsof', ['-nP', '-a', '-p', String(servicePid), '-iTCP', '-sTCP:LISTEN', '-FpPn'])) : [];
  const L = evaluateListener({ portSockets, serviceSockets, port, servicePid });
  check(L.ok, `listener: exactly one socket on port ${port}, bound to exactly 127.0.0.1, owned by the service`, L.detail);
  let health = null; try { health = (await fetch(`http://127.0.0.1:${port}/healthz`, { signal: AbortSignal.timeout(3000) })).status; } catch { /* down */ }
  check(health === 200, 'loopback /healthz', String(health));
} else {
  check(LD.ok, 'launchd state is exactly "not running" or "not loaded", with no pid', LD.detail);
  check(sups.length === 0, 'no supervisor process for this installation', sups.map(p => p.pid).join(',') || 'none');
  check(mains.length === 0, 'no orphan service process for this installation', mains.map(p => `${p.pid}(ppid ${p.ppid})`).join(',') || 'none');
  check(portSockets.length === 0, `port ${port} has no listener`, portSockets.map(s => `${s.pid}@${s.name}`).join(', ') || 'free');
}
check(others.length === 0, `no other copies of the service running (${othersUnder ? `state directories under ${othersUnder}` : 'any state directory'})`, others.map(p => `${p.pid}`).join(',') || 'none');

// 3. logs of the latest service start
if (existsSync(logFile)) {
  const lines = readFileSync(logFile, 'utf8').split('\n').map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
  const lastStart = lines.map(l => l.event).lastIndexOf('inference_mode');
  const startup = lastStart >= 0 ? lines.slice(lastStart, lastStart + 8) : [];
  const ev = n => startup.find(l => l.event === n);
  check(ev('inference_mode')?.mode === 'disabled', 'latest start: inference_mode = disabled', ev('inference_mode')?.reason ?? 'no startup log');
  const ca = ev('configured_allowance');
  check(ca?.max_requests === 0 && ca?.applies === false, 'latest start: configured_allowance max_requests 0, applies false', ca ? JSON.stringify({ max_requests: ca.max_requests, applies: ca.applies }) : 'event missing');
  const hu = ev('historical_usage');
  info('latest start: historical_usage (history, not allowance)', hu ? JSON.stringify({ requests: hu.requests, active_seconds: hu.active_seconds }) : 'event missing');
  const ra = ev('remaining_allowance');
  check(!!ra && ra.requests === null && ra.active_seconds === null, 'latest start: remaining_allowance is null (disabled)', ra ? JSON.stringify({ requests: ra.requests, active_seconds: ra.active_seconds }) : 'event missing');
  const sc = ev('schedules');
  info('latest start: schedules', sc ? JSON.stringify({ count: sc.count, ids: sc.ids }) : 'event missing');
  const counts = {}; for (const l of lines) if (['child_started', 'child_exited', 'shutdown_complete', 'supervisor_lost', 'shutdown_forced', 'fatal', 'listen_error'].includes(l.event)) counts[l.event] = (counts[l.event] ?? 0) + 1;
  info('log event totals', JSON.stringify(counts));
  const lastExitLine = [...lines].reverse().find(l => l.event === 'child_exited');
  if (lastExitLine) info('last child exit', JSON.stringify({ code: lastExitLine.code, signal: lastExitLine.signal, expected: lastExitLine.expected, ts: lastExitLine.ts }));
} else check(false, 'log file exists', logFile);

// 4. state database (read-only): zero inference, approvals, schedules, outbox
const dbFile = join(stateDir, 'service.sqlite');
const memo = opt('memo', join(base, 'check-last.json')); // --memo: compare against / write another baseline file (OQ drills, Phase 0)
if (existsSync(dbFile)) {
  const db = new DatabaseSync(dbFile, { readOnly: true });
  const has = t => !!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?").get(t);
  const all = (sql, ...a) => db.prepare(sql).all(...a).map(r => ({ ...r }));
  const inf = has('wf_inference') ? db.prepare('SELECT COUNT(*) AS n FROM wf_inference').get().n : 0;
  check(inf === 0, 'zero inference requests recorded in this state', String(inf));
  const approvals = has('wf_approvals') ? all('SELECT id, run_id, gate_seq, status, expires_at, payload_sha256, decided_by FROM wf_approvals') : [];
  const pending = approvals.filter(a => a.status === 'requested');
  const auditSeq = has('wf_audit') ? db.prepare('SELECT COALESCE(MAX(seq), 0) AS s FROM wf_audit').get().s : 0;
  const decisionEvents = has('wf_audit') ? all("SELECT seq, principal, event, detail FROM wf_audit WHERE event IN ('approval.approved','approval.rejected') ORDER BY seq") : [];
  info('pending approvals', JSON.stringify(pending.map(p => ({ id: p.id.slice(0, 12), gate: p.gate_seq, expires_at: p.expires_at }))));
  if (has('wf_runs')) info('runs by status', JSON.stringify(all('SELECT status, COUNT(*) AS n FROM wf_runs GROUP BY status')));
  if (has('wf_schedule_slots')) {
    info('schedule slots', JSON.stringify(all('SELECT schedule_id, slot, status FROM wf_schedule_slots ORDER BY slot').map(s => ({ schedule: s.schedule_id, slot: s.slot, status: s.status }))));
    check(all('SELECT schedule_id, slot, COUNT(*) AS n FROM wf_schedule_slots GROUP BY 1,2 HAVING n > 1').length === 0, 'at most one row per schedule slot');
  }
  if (has('wf_outbox')) check(all('SELECT run_id, COUNT(*) AS n FROM wf_outbox GROUP BY run_id HAVING n > 1').length === 0, 'at most one outbox row per run (no duplicate publication)', `${db.prepare('SELECT COUNT(*) AS n FROM wf_outbox').get().n} row(s) total`);
  db.close();
  const baseline = existsSync(memo) ? JSON.parse(readFileSync(memo, 'utf8')) : null;
  for (const r of evaluateApprovals({ baseline: baseline?.pending ? baseline : null, current: approvals, decisionEvents, restartOnly })) results.push(r);
  writeFileSync(memo, JSON.stringify({ at: new Date().toISOString(), audit_seq: auditSeq, pending: pending.map(p => ({ id: p.id, expires_at: p.expires_at, payload_sha256: p.payload_sha256 })) }, null, 1));
} else {
  info('state database', `not created yet (${dbFile})`);
  if (restartOnly) check(false, 'restart-only: baseline from a check before the restart', 'no state database');
}

for (const r of results) console.log(`${r.ok === null ? 'INFO' : r.ok ? 'PASS' : 'FAIL'}  ${r.name}${r.detail !== '' && r.detail !== undefined ? `: ${r.detail}` : ''}`);
const failed = results.filter(r => r.ok === false).length;
console.log(failed ? `\n${failed} check(s) FAILED` : '\nAll checks passed');
process.exitCode = failed ? 1 : 0;
