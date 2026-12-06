// Bounded source ingestion. Callers send content or name an operator-approved connector; they
// never send filesystem paths or URLs. Oversized sources fail instead of being truncated.
import { spawn } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { parseCSV, profile } from '../../Landing Page Tantular/site/public/dashboard/core.mjs';

const WORKER = fileURLToPath(new URL('../../Landing Page Tantular/site/local-dashboard/data_worker.py', import.meta.url));
export class InputError extends Error { constructor(message, code = 'invalid_source') { super(message); this.code = code; } }

function runWorker(request, python = process.env.AGENT_PYTHON || 'python3') {
  return new Promise((resolve, reject) => {
    // -I: isolated mode, so nothing in the cwd can shadow the standard library.
    const child = spawn(python, ['-I', WORKER], { stdio: ['pipe', 'pipe', 'pipe'], cwd: '/' });
    let out = '', size = 0;
    const timer = setTimeout(() => { child.kill(); reject(new InputError('Source read timed out.', 'source_timeout')); }, 10_000);
    child.stdout.on('data', b => { size += b.length; if (size > 8_000_000) { child.kill(); reject(new InputError('Source result exceeds 8 MB.')); } else out += b; });
    child.stderr.resume();
    child.stdin.on('error', () => {});
    child.on('error', () => { clearTimeout(timer); reject(new InputError('Python 3 is required for XLSX and SQLite sources.', 'worker_unavailable')); });
    child.on('close', () => {
      clearTimeout(timer);
      try { const r = JSON.parse(out); if (r.error) reject(new InputError(r.error)); else resolve(r); }
      catch { reject(new InputError('Source reader failed.')); }
    });
    child.stdin.end(JSON.stringify(request));
  });
}

const originOf = (kind, extra = {}) => ({ kind, ...extra });

/** body: {name, format:'csv', content} | {name, format:'xlsx', content:<base64>, sheet?} | {connector_id, table} */
export async function ingest(body, { connectors = [], client }) {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) throw new InputError('Body must be a JSON object.');
  if (Object.hasOwn(body, 'path') || Object.hasOwn(body, 'url') || Object.hasOwn(body, 'file')) throw new InputError('Filesystem paths and URLs are not accepted. Send content or a connector_id.');
  if (body.connector_id !== undefined) {
    const c = connectors.find(x => x.id === body.connector_id && x.clients.includes(client));
    if (!c) throw new InputError('Unknown connector.', 'unknown_connector');
    if (typeof body.table !== 'string' || (c.tables && !c.tables.includes(body.table))) throw new InputError('Table is not approved for this connector.', 'table_not_approved');
    const { data } = await runWorker({ action: 'sqlite', path: c.path, table: body.table });
    return finish(data, originOf('connector', { connector_id: c.id, table: body.table }));
  }
  const name = typeof body.name === 'string' && body.name.trim() ? body.name.trim().slice(0, 150) : null;
  if (!name) throw new InputError('name is required (1–150 characters).');
  if (body.format === 'csv') {
    if (typeof body.content !== 'string') throw new InputError('content must be CSV text.');
    try { return finish(parseCSV(body.content, name), originOf('upload')); } catch (e) { throw new InputError(e.message); }
  }
  if (body.format === 'xlsx') {
    if (typeof body.content !== 'string' || !/^[A-Za-z0-9+/=\r\n]+$/.test(body.content) || body.content.length > 6_800_000) throw new InputError('content must be base64 XLSX data (≤5 MB).');
    if (body.sheet !== undefined && (typeof body.sheet !== 'string' || body.sheet.length > 100)) throw new InputError('sheet must be a worksheet name.');
    const file = body.content.replace(/\s+/g, '');
    // The reader lists sheets first; without an explicit sheet the first one is used.
    const sheet = body.sheet ?? (await runWorker({ action: 'xlsx', file, name })).sheets[0];
    const r = await runWorker({ action: 'xlsx', file, name, sheet });
    return { ...finish(r.data, originOf('upload')), warnings: r.warnings ?? [] };
  }
  throw new InputError('format must be csv or xlsx.');
}

function finish(data, origin) {
  if (!data?.columns || !Array.isArray(data.rows) || data.rows.length < 1) throw new InputError('Source has no data rows.');
  return { name: data.name, kind: data.kind ?? 'csv', origin: JSON.stringify(origin), dataset: data, profile: profile(data) };
}

/** Operator-owned connector config: sqlite only, explicit table allowlists, explicit client grants. */
export async function loadConnectors(file) {
  if (!file) return [];
  const raw = JSON.parse(await readFile(file, 'utf8'));
  return (raw.connectors ?? []).map(c => {
    if (c.kind !== 'sqlite' || typeof c.id !== 'string' || typeof c.path !== 'string' || !Array.isArray(c.clients) || !Array.isArray(c.tables) || !c.tables.length) throw new Error(`Connector ${c.id ?? '?'} needs kind "sqlite", id, path, clients[] and a non-empty tables[] allowlist.`);
    return { id: c.id, kind: 'sqlite', path: c.path, clients: c.clients, tables: c.tables };
  });
}
