// Saves the macOS power log with its capture time, for oq-analyze (several saves are merged; macOS rotates the log).
//   node --disable-warning=ExperimentalWarning agent_service/ops/oq/oq-capture-pmset.mjs --out-dir DIR
// Writes DIR/pmset-<UTC stamp>.txt starting with "# captured_at <ISO>". The capture time extends coverage: the
// machine was awake when the log was saved, so its last recorded state lasted until then.
// Exit 1 (nothing written) if pmset fails or the log has no Sleep/Wake/DarkWake lines. Read-only otherwise.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parsePmset } from './oq-lib.mjs';

const argv = process.argv.slice(2);
const opt = (n, d) => { const i = argv.indexOf(`--${n}`); return i >= 0 ? argv[i + 1] : d; };
const outDir = opt('out-dir', null);
if (!outDir) { console.error('--out-dir DIR is required'); process.exit(2); }
const bin = opt('pmset-bin', 'pmset'); // tests only
let text;
const at = new Date();
try { text = execFileSync(bin, ['-g', 'log'], { encoding: 'utf8', maxBuffer: 512 * 1024 * 1024, stdio: ['ignore', 'pipe', 'pipe'] }); }
catch (e) { console.error(`pmset failed (exit ${e.status ?? '?'}): ${String(e.stderr ?? e.message).slice(0, 300)}`); process.exit(1); }
const events = parsePmset(text);
if (!events.length) { console.error('pmset output has no Sleep/Wake/DarkWake lines; nothing written'); process.exit(1); }
mkdirSync(outDir, { recursive: true, mode: 0o700 });
const file = join(outDir, `pmset-${at.toISOString().replace(/[:.]/g, '-')}.txt`);
if (existsSync(file)) { console.error(`${file} exists`); process.exit(1); }
writeFileSync(file, `# captured_at ${at.toISOString()}\n${text}`, { mode: 0o600, flag: 'wx' });
console.log(`saved ${file}: ${events.length} sleep/wake events, ${new Date(events[0].ms).toISOString()} → captured ${at.toISOString()}`);
