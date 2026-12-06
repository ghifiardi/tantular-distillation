// Pure helpers for check-launchd.mjs (unit-tested in tests/check_lib.test.mjs).
import { basename } from 'node:path';

const SCRIPT = /\/agent_service\/(ops\/supervise|node\/main)\.mjs(?=\s|$)/;

/** ps -E -ww -axo pid=,ppid=,pgid=,command=  +  ps -axo pid=,comm=  →  processes with executable name. */
export function parsePs(envListing, commListing) {
  const comm = new Map(commListing.split('\n').map(l => /^\s*(\d+)\s+(.*)$/.exec(l)).filter(Boolean).map(m => [+m[1], m[2].trim()]));
  return envListing.split('\n').map(l => /^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/.exec(l)).filter(Boolean)
    .map(m => ({ pid: +m[1], ppid: +m[2], pgid: +m[3], cmd: m[4], exe: comm.get(+m[1]) ?? '' }));
}

/** Only real service processes: the executable is node and the script is an argument (not just text in a shell command). */
export function classify(procs, stateDir) {
  const cands = procs.filter(p => basename(p.exe) === 'node' && SCRIPT.test(p.cmd));
  const ours = p => new RegExp(`(^|\\s)AGENT_STATE_DIR=${stateDir.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(\\s|$)`).test(p.cmd);
  const kind = p => SCRIPT.exec(p.cmd)[1] === 'ops/supervise' ? 'supervisor' : 'service';
  return {
    supervisors: cands.filter(p => ours(p) && kind(p) === 'supervisor'),
    services: cands.filter(p => ours(p) && kind(p) === 'service'),
    others: cands.filter(p => !ours(p)),
  };
}

/** AGENT_STATE_DIR from a `ps -E` command line, or null. */
export const stateDirOf = cmd => /(?:^|\s)AGENT_STATE_DIR=(\S+)/.exec(cmd)?.[1] ?? null;

/** lsof -nP ... -sTCP:LISTEN -FpPn  →  [{pid, name}] (one entry per listening socket). */
export function parseLsofListen(out) {
  const socks = []; let pid = null;
  for (const line of out.split('\n')) {
    if (line.startsWith('p')) pid = Number(line.slice(1));
    else if (line.startsWith('n') && pid !== null) socks.push({ pid, name: line.slice(1) });
  }
  return socks;
}

/**
 * The port must have exactly one listening socket, bound to exactly 127.0.0.1:<port> (not *, 0.0.0.0, ::
 * or another address) and owned by the service; the service itself may own no other listening socket.
 */
export function evaluateListener({ portSockets, serviceSockets, port, servicePid }) {
  const problems = [];
  if (portSockets.length !== 1) problems.push(`${portSockets.length} listening sockets on port ${port}: ${portSockets.map(s => `${s.pid}@${s.name}`).join(', ') || 'none'}`);
  for (const s of portSockets) {
    if (s.name !== `127.0.0.1:${port}`) problems.push(`socket ${s.name} is not exactly 127.0.0.1:${port}`);
    if (s.pid !== servicePid) problems.push(`socket ${s.name} owned by pid ${s.pid}, not the service (${servicePid})`);
  }
  const extra = serviceSockets.filter(s => s.name !== `127.0.0.1:${port}`);
  if (extra.length) problems.push(`service also listens on ${extra.map(s => s.name).join(', ')}`);
  return { ok: problems.length === 0, detail: problems.length ? problems.join('; ') : `127.0.0.1:${port} (pid ${servicePid}), no other listening sockets` };
}

/**
 * Approval comparison against the previous check.
 * default: a previously pending approval may disappear only if a principal decided it through the API
 *   (decided_by set AND a matching approval.approved/rejected audit event by that principal), or it
 *   expired, or it was voided by cancellation.
 * restartOnly: nothing may be decided at all: every previous pending approval is still pending with the
 *   same expiry and payload digest, and no decision events were recorded since the baseline.
 */
export function evaluateApprovals({ baseline, current, decisionEvents, restartOnly }) {
  const results = [];
  if (!baseline) {
    if (restartOnly) results.push({ ok: false, name: 'restart-only: baseline from a check before the restart', detail: 'none found; run a check before restarting' });
    return results;
  }
  const byId = new Map(current.map(a => [a.id, a]));
  const newDecisions = decisionEvents.filter(e => e.seq > baseline.audit_seq);
  if (restartOnly) {
    const changed = baseline.pending.filter(p => { const a = byId.get(p.id); return !a || a.status !== 'requested' || a.expires_at !== p.expires_at || a.payload_sha256 !== p.payload_sha256; });
    results.push({ ok: changed.length === 0, name: 'restart-only: every pending approval is still pending, same expiry and payload digest',
      detail: changed.length ? changed.map(p => `${p.id.slice(0, 12)} → ${byId.get(p.id)?.status ?? 'missing'}`).join(', ') : `${baseline.pending.length} preserved` });
    results.push({ ok: newDecisions.length === 0, name: 'restart-only: no approval decisions since the baseline', detail: newDecisions.length ? newDecisions.map(e => `${e.event} by ${e.principal}`).join(', ') : 'none' });
    return results;
  }
  const unexplained = [];
  for (const p of baseline.pending) {
    const a = byId.get(p.id);
    if (!a) { unexplained.push(`${p.id.slice(0, 12)} missing`); continue; }
    if (a.status === 'requested' || a.status === 'expired' || a.status === 'void') continue;
    const ev = newDecisions.find(e => e.detail?.startsWith(a.id) && e.principal && e.principal === a.decided_by);
    if (!a.decided_by || !ev) unexplained.push(`${p.id.slice(0, 12)} ${a.status} without a recorded principal decision`);
  }
  results.push({ ok: unexplained.length === 0, name: 'every approval that left "pending" was decided by a principal via the API, expired, or was voided', detail: unexplained.join(', ') || `${baseline.pending.length} checked` });
  return results;
}

/**
 * Normalize `launchctl print gui/<uid>/<label>` into an exact state. Only top-level keys (exactly one tab)
 * count: nested blocks (endpoints, event triggers) have their own `state =` lines that must be ignored.
 *   running      top-level "state = running"
 *   not running  top-level "state = not running" (loaded, no process)
 *   not loaded   exit status 113 with "Could not find service" (the label is not bootstrapped)
 *   unknown      anything else: other state strings, no state line, empty output, other errors
 */
export function parseLaunchctlPrint({ status, stdout = '', stderr = '' }) {
  if (status !== 0) {
    if (status === 113 && /Could not find service/.test(stderr)) return { state: 'not loaded', pid: null, pid_raw: null, raw: null, last_exit: null };
    return { state: 'unknown', pid: null, pid_raw: null, raw: `exit ${status}: ${stderr.trim().slice(0, 120)}`, last_exit: null };
  }
  const top = key => { const m = new RegExp(`^\\t${key} = (.*)$`, 'm').exec(stdout); return m ? m[1].trim() : null; };
  const raw = top('state');
  const pidRaw = top('pid');
  const pid = pidRaw !== null && /^[1-9]\d*$/.test(pidRaw) ? Number(pidRaw) : null;
  const state = raw === 'running' || raw === 'not running' ? raw : 'unknown';
  return { state, pid, pid_raw: pidRaw, raw, last_exit: top('last exit code') };
}

/** Exact-state verdicts. running: state running AND a valid pid. stopped: not running or not loaded, AND no pid line. */
export function evaluateLaunchdState(parsed, expect) {
  const { state, pid, pid_raw, raw } = parsed;
  const shown = `state=${state}${raw && raw !== state ? ` (raw "${raw}")` : ''} pid=${pid ?? (pid_raw ?? '-')}`;
  if (expect === 'running') {
    const ok = state === 'running' && pid !== null;
    return { ok, detail: ok ? shown : `${shown}; expected state=running with a valid pid` };
  }
  const ok = (state === 'not running' || state === 'not loaded') && (pid_raw ?? null) === null;
  return { ok, detail: ok ? shown : `${shown}; expected state=not running or not loaded, with no pid` };
}
