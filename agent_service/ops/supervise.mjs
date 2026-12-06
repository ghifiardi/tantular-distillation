// Minimal process supervisor for the agent service (stdlib only).
//   node agent_service/ops/supervise.mjs        (run from the repository root; env is passed through)
// - Starts the child (default: agent_service/node/main.mjs) and restarts it after ANY unexpected exit,
//   with exponential backoff (SUPERVISOR_BACKOFF_MIN_MS..MAX_MS) reset after SUPERVISOR_STABLE_MS of uptime.
// - SIGTERM/SIGINT: forward SIGTERM to the child, SIGKILL after SUPERVISOR_STOP_GRACE_MS, then exit 0.
// - JSON-line logs on stderr ({component:"supervisor"}); child stdout/stderr are passed through unchanged.
// Under launchd, KeepAlive{SuccessfulExit=false} restarts the supervisor itself if it ever dies.
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const env = process.env;
const num = (name, dflt) => { const v = env[name] === undefined ? dflt : Number(env[name]); if (!Number.isFinite(v) || v < 0) throw new Error(`${name} must be a non-negative number`); return v; };
const CHILD = env.SUPERVISOR_CHILD || fileURLToPath(new URL('../node/main.mjs', import.meta.url));
const MIN = num('SUPERVISOR_BACKOFF_MIN_MS', 1000), MAX = num('SUPERVISOR_BACKOFF_MAX_MS', 30_000);
const STABLE = num('SUPERVISOR_STABLE_MS', 60_000), GRACE = num('SUPERVISOR_STOP_GRACE_MS', 15_000);
const jlog = (event, fields = {}) => process.stderr.write(`${JSON.stringify({ ts: new Date().toISOString(), component: 'supervisor', event, pid: process.pid, ...fields })}\n`);

let child = null, stopping = false, backoff = MIN, starts = 0, restartTimer = null, killTimer = null;

function start() {
  restartTimer = null;
  if (stopping) return;
  starts++;
  const startedAt = Date.now();
  // AGENT_SUPERVISOR_PID lets the child detect a lost supervisor and shut itself down (no orphans).
  child = spawn(process.execPath, ['--disable-warning=ExperimentalWarning', CHILD], { stdio: 'inherit', env: { ...env, AGENT_SUPERVISOR_PID: String(process.pid) } });
  jlog('child_started', { child_pid: child.pid, start: starts, child: CHILD });
  child.on('exit', (code, signal) => {
    const uptime = Date.now() - startedAt;
    clearTimeout(killTimer);
    jlog('child_exited', { child_pid: child.pid, code, signal, uptime_ms: uptime, expected: stopping });
    child = null;
    if (stopping) { jlog('supervisor_exit', { code: 0, starts }); process.exit(0); }
    backoff = uptime >= STABLE ? MIN : Math.min(MAX, starts === 1 ? MIN : backoff * 2);
    jlog('restart_scheduled', { delay_ms: backoff, next_start: starts + 1 });
    restartTimer = setTimeout(start, backoff);
  });
  child.on('error', e => jlog('spawn_error', { message: String(e?.message).slice(0, 200) }));
}

function stop(signal) {
  if (stopping) return;
  stopping = true;
  jlog('stop_requested', { signal, child_pid: child?.pid ?? null, grace_ms: GRACE });
  if (restartTimer) { clearTimeout(restartTimer); restartTimer = null; }
  if (!child) { jlog('supervisor_exit', { code: 0, starts }); process.exit(0); }
  child.kill('SIGTERM');
  killTimer = setTimeout(() => { if (child) { jlog('child_stop_forced', { child_pid: child.pid }); child.kill('SIGKILL'); } }, GRACE);
}
process.on('SIGTERM', () => stop('SIGTERM'));
process.on('SIGINT', () => stop('SIGINT'));
jlog('supervisor_started', { child: CHILD, backoff_min_ms: MIN, backoff_max_ms: MAX, stable_ms: STABLE, stop_grace_ms: GRACE });
start();
