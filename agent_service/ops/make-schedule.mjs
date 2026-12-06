// Writes ONE controlled synthetic schedule whose first slot is N minutes from now (default 10).
// Default cadence is daily (--every-minutes 1440); the OQ plan uses --every-minutes 15 for a bounded window. Validated before writing;
// refuses to overwrite unless --force. Never requests inference (narratives false).
//   node agent_service/ops/make-schedule.mjs --in-minutes 10 [--every-minutes 1440] [--id terkendali-penjualan] [--out FILE] [--force]
import { existsSync, writeFileSync, mkdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { parseSchedules } from '../node/workflow/schedules.mjs';
import { FIXTURES } from '../node/workflow/fixtures.mjs';
const argv = process.argv.slice(2);
const opt = (n, d) => { const i = argv.indexOf(`--${n}`); return i >= 0 ? argv[i + 1] : d; };
const minutes = Number(opt('in-minutes', '10'));
if (!Number.isInteger(minutes) || minutes < 2 || minutes > 180) { console.error('--in-minutes must be an integer from 2 to 180'); process.exit(2); }
const every = Number(opt('every-minutes', '1440'));
if (!Number.isInteger(every) || every < 5 || every > 10080) { console.error('--every-minutes must be an integer from 5 to 10080'); process.exit(2); }
const id = opt('id', 'terkendali-penjualan');
const out = opt('out', join(homedir(), '.tantular-virtual-office', 'schedules.json'));
if (existsSync(out) && !argv.includes('--force')) { console.error(`${out} exists; pass --force to replace it`); process.exit(2); }
const anchorMs = Math.ceil((Date.now() + minutes * 60_000) / 60_000) * 60_000; // whole minute
const f = FIXTURES.find(x => x.id === 'penjualan-baseline');
const doc = { schedules: [{ id, every_seconds: every * 60, anchor: new Date(anchorMs).toISOString(), grace_seconds: 900, fixture_id: f.id, requested_by: 'keu-pemohon',
  inputs: { ...structuredClone(f.suggested), narrative: { finance: false, executive: false } } }] };
parseSchedules(doc, { fixtures: FIXTURES });
mkdirSync(dirname(out), { recursive: true, mode: 0o700 });
writeFileSync(out, `${JSON.stringify(doc, null, 1)}\n`, { mode: 0o600 });
const local = new Date(anchorMs).toLocaleString('id-ID', { timeZone: 'Asia/Jakarta', dateStyle: 'short', timeStyle: 'short' });
console.log(`wrote ${out}\nschedule ${id}: first slot ${new Date(anchorMs).toISOString()} (${local} WIB), then every ${every} min; grace 15 min; requester keu-pemohon; narratives off`);
