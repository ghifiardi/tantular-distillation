// Online backup of the service database (read-only on the source) plus verification and a manifest.
//   node --disable-warning=ExperimentalWarning agent_service/ops/oq/oq-backup.mjs [--state-dir DIR] [--out DIR]
// Default out: ~/.tantular-virtual-office/backups/<UTC stamp>/. Never writes to the state directory.
// Writes manifest.json, SHA256SUMS and backup-report.json (the checks, read by oq-analyze for C10). Exit 1 if a check fails.
// Copies configuration (plist, schedules, client DIGESTS). The raw demo key file is never copied.
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const argv = process.argv.slice(2);
const opt = (n, d) => { const i = argv.indexOf(`--${n}`); return i >= 0 ? argv[i + 1] : d; };
const base = join(homedir(), '.tantular-virtual-office');
const stateDir = resolve(opt('state-dir', join(base, 'state')));
const outDir = resolve(opt('out', join(base, 'backups', new Date().toISOString().replace(/[:.]/g, '-'))));
if (existsSync(outDir)) { console.error(`refusing: ${outDir} already exists`); process.exit(2); }
if (outDir.startsWith(stateDir)) { console.error('refusing: the backup must not be inside the state directory'); process.exit(2); }
mkdirSync(outDir, { recursive: true, mode: 0o700 });
const sha = buf => createHash('sha256').update(buf).digest('hex');
export const TABLES = ['sources', 'source_raw', 'wf_runs', 'wf_steps', 'wf_artifacts', 'wf_approvals', 'wf_budget', 'wf_inference', 'wf_outbox', 'wf_idempotency', 'wf_audit', 'wf_schedule_slots'];

const t0 = Date.now();
const src = new DatabaseSync(join(stateDir, 'service.sqlite'), { readOnly: true });
const dest = join(outDir, 'service.sqlite');
src.exec(`VACUUM INTO '${dest.replace(/'/g, "''")}'`);
src.close();
const durationMs = Date.now() - t0;

const db = new DatabaseSync(dest, { readOnly: true });
const has = t => !!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?").get(t);
const integrity = db.prepare('PRAGMA integrity_check').get().integrity_check;
const counts = Object.fromEntries(TABLES.filter(has).map(t => [t, db.prepare(`SELECT COUNT(*) AS n FROM ${t}`).get().n]));
const audit = has('wf_audit') ? db.prepare('SELECT COALESCE(MIN(seq),0) AS lo, COALESCE(MAX(seq),0) AS hi, COUNT(*) AS n FROM wf_audit').get() : { lo: 0, hi: 0, n: 0 };
const auditContiguous = audit.n === 0 || audit.hi - audit.lo + 1 === audit.n;
const artifactsBad = has('wf_artifacts') ? db.prepare('SELECT id, body, sha256 FROM wf_artifacts').all().filter(a => sha(a.body) !== a.sha256).length : 0;
const rawBad = has('source_raw') ? db.prepare('SELECT text, text_sha256 FROM source_raw').all().filter(r => sha(r.text) !== r.text_sha256).length : 0;
const published = has('wf_runs') ? db.prepare("SELECT id FROM wf_runs WHERE deliverable_status = 'published' ORDER BY created_at").all().map(r => r.id) : [];
db.close();

const configs = [[join(homedir(), 'Library', 'LaunchAgents', 'com.tantular.virtual-office.plist'), 'com.tantular.virtual-office.plist'], [join(base, 'schedules.json'), 'schedules.json'], [join(homedir(), '.tantular-virtual-office-demo', 'clients.json'), 'clients.digests.json']];
for (const [from, to] of configs) if (existsSync(from)) copyFileSync(from, join(outDir, to));
const files = ['service.sqlite', ...configs.map(c => c[1]).filter(f => existsSync(join(outDir, f)))];
const sums = files.map(f => `${sha(readFileSync(join(outDir, f)))}  ${f}`).join('\n') + '\n';
writeFileSync(join(outDir, 'SHA256SUMS'), sums);
const manifest = { created_at: new Date().toISOString(), source_state_dir: stateDir, duration_ms: durationMs, integrity, counts, audit: { ...audit, contiguous: auditContiguous }, artifacts_digest_mismatches: artifactsBad, raw_source_digest_mismatches: rawBad, published_runs: published, files };
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 1));

const checks = [
  [integrity === 'ok', 'backup integrity_check', integrity],
  [auditContiguous, 'audit sequence contiguous', `${audit.lo}..${audit.hi} (${audit.n} rows)`],
  [artifactsBad === 0, 'every stored artifact matches its sha256', `${counts.wf_artifacts ?? 0} artifacts, ${artifactsBad} mismatches`],
  [rawBad === 0, 'every retained raw source matches its sha256', `${rawBad} mismatches`],
  [(counts.wf_inference ?? 0) === 0, 'zero inference rows', String(counts.wf_inference ?? 0)],
  [durationMs <= 5000, 'online backup ≤ 5 s', `${durationMs} ms`],
];
writeFileSync(join(outDir, 'backup-report.json'), JSON.stringify({ at: manifest.created_at, out_dir: outDir, sums_sha256: sha(sums), checks: checks.map(([ok, name, detail]) => ({ ok, name, detail })) }, null, 1));
for (const [ok, name, d] of checks) console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}: ${d}`);
console.log(`\nbackup: ${outDir}\ncounts: ${JSON.stringify(counts)}`);
process.exitCode = checks.every(c => c[0]) ? 0 : 1;
