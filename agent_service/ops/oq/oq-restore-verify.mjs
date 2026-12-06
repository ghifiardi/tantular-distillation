// Isolated restore test in a scratch directory: never touches the live state or the installed service.
//   node --disable-warning=ExperimentalWarning agent_service/ops/oq/oq-restore-verify.mjs --backup DIR [--port 8795]
// 1. verify the backup's SHA256SUMS (tamper detection) and that counts equal the manifest;
// 2. copy the database into <backup>/restore-test-<stamp>/ and start a throwaway service there
//    (127.0.0.1:<port>, inference disabled, no schedules);
// 3. through the API: published runs are succeeded, each outbox payload digest and every current artifact
//    digest equal the restored database; /healthz OK;
// 4. SIGTERM → clean shutdown; the port is free afterwards; zero inference rows. Writes <backup>/restore-report.json.
// The throwaway service never outlives this process: it is stopped (and awaited) on success, on any error, and on
// SIGINT/SIGTERM/SIGHUP; if this process is killed outright, the child sees its parent disappear
// (AGENT_SUPERVISOR_PID) and shuts itself down within about a second.
// Exit codes: 0 verified · 1 a check failed · 130/143/129 interrupted (after the child was stopped).
import { spawn } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { homedir } from 'node:os';
import { join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import net from 'node:net';
import { DatabaseSync } from 'node:sqlite';

const argv = process.argv.slice(2);
const opt = (n, d) => { const i = argv.indexOf(`--${n}`); return i >= 0 ? argv[i + 1] : d; };
const backup = opt('backup', null);
if (!backup) { console.error('--backup DIR is required'); process.exit(2); }
const bdir = resolve(backup), port = Number(opt('port', '8795'));
const holdMs = Number(opt('hold-ms', '0')); // tests only: keep the throwaway service up after the API checks
const live = resolve(opt('live-state-dir', join(homedir(), '.tantular-virtual-office', 'state')));
const viewer = opt('principal', 'keu-pemohon');
const sha = b => createHash('sha256').update(b).digest('hex');
const results = []; const rec = (ok, name, d = '') => { results.push({ ok, name, detail: d }); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${d !== '' ? `: ${d}` : ''}`); };
let sumsSha = null; // digest of the SHA256SUMS this run verified: binds the report to that backup (read by oq-analyze, C10)
const writeReport = extra => writeFileSync(join(bdir, 'restore-report.json'), JSON.stringify({ at: new Date().toISOString(), backup: bdir, sums_sha256: sumsSha, port, ...extra, results }, null, 1));
let interrupted = null;
const finish = () => { if (interrupted) return; /* the signal handler reports and exits */ writeReport({}); const f = results.filter(r => !r.ok).length; console.log(f ? `\n${f} check(s) FAILED` : '\nRestore verified'); process.exit(f ? 1 : 0); };
const portBusy = () => new Promise(r => { const s = net.createConnection({ port, host: '127.0.0.1' }); s.once('connect', () => { s.destroy(); r(true); }); s.once('error', () => r(false)); });

// 1. integrity of the backup itself
const manifest = JSON.parse(readFileSync(join(bdir, 'manifest.json'), 'utf8'));
const sumsText = readFileSync(join(bdir, 'SHA256SUMS'), 'utf8'); sumsSha = sha(sumsText);
const sums = sumsText.trim().split('\n').map(l => l.split('  '));
const badSums = sums.filter(([h, f]) => !existsSync(join(bdir, f)) || sha(readFileSync(join(bdir, f))) !== h).map(([, f]) => f);
rec(badSums.length === 0, 'backup files match SHA256SUMS', badSums.join(', ') || `${sums.length} files`);
if (badSums.length) finish();
const scratch = join(bdir, `restore-test-${new Date().toISOString().replace(/[:.]/g, '-')}`);
if (resolve(scratch) === live || resolve(scratch).startsWith(live + sep)) { rec(false, 'scratch is outside the live state directory', scratch); finish(); }
mkdirSync(scratch, { recursive: true, mode: 0o700 });
copyFileSync(join(bdir, 'service.sqlite'), join(scratch, 'service.sqlite'));
let db = new DatabaseSync(join(scratch, 'service.sqlite'), { readOnly: true });
const counts = Object.fromEntries(Object.keys(manifest.counts).map(t => [t, db.prepare(`SELECT COUNT(*) AS n FROM ${t}`).get().n]));
const mism = Object.keys(counts).filter(t => counts[t] !== manifest.counts[t]);
rec(mism.length === 0, 'restored row counts equal the manifest', mism.join(', ') || JSON.stringify(counts));
const expected = manifest.published_runs.map(id => ({ id,
  outbox: db.prepare('SELECT payload_sha256 FROM wf_outbox WHERE run_id = ?').get(id)?.payload_sha256 ?? null,
  artifacts: db.prepare('SELECT name, sha256 FROM wf_artifacts WHERE run_id = ? AND superseded_at IS NULL').all(id).map(a => ({ ...a })) }));
db.close();

// 2. throwaway service on the restored copy
if (await portBusy()) { rec(false, `port ${port} is free before the restore test`, 'in use'); finish(); }
const main = fileURLToPath(new URL('../../node/main.mjs', import.meta.url));
const env = { PATH: process.env.PATH, HOME: process.env.HOME, AGENT_STATE_DIR: scratch, AGENT_SUPERVISOR_PID: String(process.pid),
  AGENT_CLIENTS_FILE: opt('clients', existsSync(join(bdir, 'clients.digests.json')) ? join(bdir, 'clients.digests.json') : join(homedir(), '.tantular-virtual-office-demo', 'clients.json')),
  AGENT_TASKS_PORT: String(port), WORKFLOW_INFERENCE_MAX_REQUESTS: '0' };
const child = spawn(process.execPath, ['--disable-warning=ExperimentalWarning', main], { env, stdio: ['ignore', 'ignore', 'pipe'] });
const lines = []; let buf = '';
child.stderr.on('data', d => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { try { lines.push(JSON.parse(buf.slice(0, i))); } catch { /* ignore */ } buf = buf.slice(i + 1); } });
let exitInfo = null;
const exited = new Promise(r => child.on('exit', (code, signal) => { exitInfo = { code, signal }; r(exitInfo); }));
const until = async (pred, ms) => { for (const end = Date.now() + ms; Date.now() < end;) { if (await pred()) return true; await new Promise(r => setTimeout(r, 50)); } return false; };

/** Stop the child (SIGTERM, then SIGKILL after 15 s), await its exit, and confirm the port is free. Idempotent. */
let stopping = null;
function stopChild() {
  stopping ??= (async () => {
    if (!exitInfo) child.kill('SIGTERM');
    let ex = await Promise.race([exited, new Promise(r => setTimeout(() => r(null), 15_000))]);
    if (!ex) { child.kill('SIGKILL'); ex = await exited; }
    const free = await until(async () => !(await portBusy()), 5_000);
    return { ex, free, clean: ex.code === 0 && lines.some(l => l.event === 'shutdown_complete') };
  })();
  return stopping;
}
// Interruption: stop and await the child first, record why, then exit with the conventional code.
for (const [sig, code] of [['SIGINT', 130], ['SIGTERM', 143], ['SIGHUP', 129]]) {
  process.on(sig, async () => {
    if (interrupted) return; interrupted = sig;
    const s = await stopChild();
    rec(false, `interrupted by ${sig}`, `child exit ${JSON.stringify(s.ex)}, port ${port} ${s.free ? 'free' : 'STILL IN USE'}`);
    writeReport({ interrupted: sig, child_stopped: true, port_free: s.free });
    process.exit(code);
  });
}
process.on('uncaughtException', e => { try { child.kill('SIGTERM'); } catch { /* gone */ } console.error(`EXECUTION ERROR: ${e?.message}`); process.exit(1); });

try {
  const keys = JSON.parse(readFileSync(opt('keys', join(homedir(), '.tantular-virtual-office-demo', 'keys.json')), 'utf8'));
  rec(await until(() => lines.some(l => l.event === 'listening'), 15_000), 'restored service starts and listens on 127.0.0.1', String(port));
  const im = lines.find(l => l.event === 'inference_mode');
  rec(im?.mode === 'disabled', 'restored service: inference disabled', im?.reason ?? 'no event');
  const get = async p => { const r = await fetch(`http://127.0.0.1:${port}${p}`, { headers: { authorization: `Bearer ${keys[viewer]}` }, signal: AbortSignal.timeout(5000) }); return { status: r.status, text: await r.text() }; };
  rec((await get('/healthz')).status === 200, '/healthz', '200');
  for (const e of expected) {
    const run = JSON.parse((await get(`/v1/workflow-runs/${e.id}`)).text);
    rec(run.status === 'succeeded' && run.deliverable_status === 'published', `run ${e.id.slice(0, 12)} restored as published`, `${run.status}/${run.deliverable_status}`);
    const ob = JSON.parse((await get(`/v1/workflow-runs/${e.id}/outbox`)).text).outbox;
    rec(ob.length === 1 && ob[0].payload_sha256 === e.outbox, `run ${e.id.slice(0, 12)}: exactly one outbox row, digest preserved`, `${ob.length} row(s)`);
    const bad = [];
    for (const a of e.artifacts) { const r = await get(`/v1/workflow-runs/${e.id}/artifacts/${a.name}`); if (r.status !== 200 || sha(r.text) !== a.sha256) bad.push(a.name); }
    rec(bad.length === 0, `run ${e.id.slice(0, 12)}: every artifact served with its stored digest`, bad.join(', ') || `${e.artifacts.length} artifacts`);
  }
  if (holdMs > 0) await new Promise(r => setTimeout(r, holdMs));
} catch (err) { rec(false, 'restore verification ran without error', String(err?.message).slice(0, 200)); }
finally {
  const s = await stopChild();
  rec(s.clean, 'restored service shuts down cleanly', JSON.stringify(s.ex));
  rec(s.free, `port ${port} is free after the restore test`, s.free ? 'free' : 'in use');
}
db = new DatabaseSync(join(scratch, 'service.sqlite'), { readOnly: true });
const inf = db.prepare('SELECT COUNT(*) AS n FROM wf_inference').get().n; db.close();
rec(inf === 0, 'zero inference rows after the restore test', String(inf));
finish();
