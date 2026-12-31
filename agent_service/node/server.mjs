// Tantular agent task API: sources, tasks, artifacts. Loopback only; every route but /healthz
// requires a configured client credential, and every row is scoped to its owner.
import http from 'node:http';
import { createHash, timingSafeEqual } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { runTask, resolveBudgets, TaskError } from './engine.mjs';
import { ingest, InputError } from './sources.mjs';
import { renderReport } from './artifacts.mjs';
import { TERMINAL } from './store.mjs';

const sha = s => createHash('sha256').update(s).digest();
const ID = /^[a-z0-9_-]{1,40}$/;
export const LIMITS = { jsonBytes: 256_000, sourceBytes: 7_600_000, sourcesPerClient: 20, activePerClient: 3, queued: 20, concurrent: 2, requestsPerMinute: 120 };

/** Clients come from AGENT_CLIENTS_FILE ({"clients":[{"id","key_sha256"}]}) and/or AGENT_API_KEY (client "default"). */
export async function loadClients(env = process.env) {
  const out = [];
  if (env.AGENT_CLIENTS_FILE) {
    const raw = JSON.parse(await readFile(env.AGENT_CLIENTS_FILE, 'utf8'));
    for (const c of raw.clients ?? []) {
      if (!ID.test(c.id ?? '') || !/^[0-9a-f]{64}$/.test(c.key_sha256 ?? '')) throw new Error('Each client needs an id ([a-z0-9_-]) and a 64-hex key_sha256.');
      out.push({ id: c.id, digest: Buffer.from(c.key_sha256, 'hex') });
    }
  }
  if (env.AGENT_API_KEY) out.push({ id: 'default', digest: sha(env.AGENT_API_KEY) });
  if (new Set(out.map(c => c.id)).size !== out.length) throw new Error('Duplicate client ids.');
  return out;
}

class HttpError extends Error { constructor(status, code, message) { super(message); this.status = status; this.code = code; } }

// `extension` (optional, additive): {publicRoute(req,res,path), route(req,res,client,path,helpers), close()} — used by the
// workflow module for new routes only. It cannot shadow a v1 route: it is consulted only after every v1 route misses.
export function createService({ store, clients, connectors = [], model = null, limits = {}, log = (...a) => console.error('[agent]', ...a), extension = null }) {
  const L = { ...LIMITS, ...limits };
  const pending = [], running = new Map(), windows = new Map(), inflight = new Set();

  // ---- worker pool -------------------------------------------------------------------------
  function pump() {
    while (running.size < L.concurrent && pending.length) {
      const job = execute(pending.shift()).finally(() => inflight.delete(job));
      inflight.add(job);
    }
  }
  async function execute(id) {
    const row = store.taskById(id);
    if (!row || !store.start(id)) return;
    const controller = new AbortController();
    running.set(id, controller);
    store.audit(row.owner, 'task.started', id);
    const timer = setTimeout(() => controller.abort(new TaskError('timeout', 'The task exceeded its time budget.')), row.request.budgets.timeout_seconds * 1000);
    try {
      const source = store.sourceById(row.source_id);
      const result = await runTask({ source, request: row.request, model, signal: controller.signal });
      controller.signal.throwIfAborted();
      if (result.dashboard) {
        const report = renderReport({ taskId: id, source: result.source, dashboard: result.dashboard, warnings: result.warnings });
        store.putArtifact(id, 'dashboard.json', 'application/json', JSON.stringify({ spec: result.dashboard.spec, results: result.dashboard.results, validation: result.dashboard.validation }, null, 2));
        store.putArtifact(id, 'report.html', 'text/html; charset=utf-8', report);
      }
      if (store.finish(id, 'succeeded', { result })) store.audit(row.owner, 'task.succeeded', id);
    } catch (raw) {
      const error = controller.signal.aborted ? controller.signal.reason : raw;
      if (error?.code === 'cancelled') return;
      const known = error instanceof TaskError || ['model_unreachable', 'model_http_error', 'model_invalid'].includes(error?.code);
      const body = known ? { code: error.code, message: error.message, ...(error.partial ? { partial: error.partial } : {}) } : { code: 'internal_error', message: 'The task failed unexpectedly. See the service log.' };
      if (!known) log('task failed', id, error?.name);
      if (store.finish(id, 'failed', { error: body })) store.audit(row.owner, 'task.failed', id, body.code);
    } finally { clearTimeout(timer); running.delete(id); pump(); }
  }
  function recover() {
    for (const { id, owner } of store.failInterrupted()) store.audit(owner, 'task.interrupted', id);
    for (const id of store.queuedIds()) pending.push(id);
    pump();
  }

  // ---- http helpers ------------------------------------------------------------------------
  const send = (res, status, value, headers = {}) => {
    const body = typeof value === 'string' ? value : JSON.stringify(value);
    res.writeHead(status, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body), 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', ...headers });
    res.end(body);
  };
  const readBody = (req, max) => new Promise((resolve, reject) => {
    const declared = Number(req.headers['content-length'] ?? 0);
    if (declared > max) return reject(new HttpError(413, 'too_large', 'Request body too large.'));
    const chunks = []; let size = 0, failed = false;
    req.on('data', c => { size += c.length; if (size > max) { failed = true; reject(new HttpError(413, 'too_large', 'Request body too large.')); } else if (!failed) chunks.push(c); });
    req.on('end', () => { if (failed) return; try { resolve(size ? JSON.parse(Buffer.concat(chunks)) : {}); } catch { reject(new HttpError(400, 'invalid_json', 'Body must be valid JSON.')); } });
    req.on('error', () => reject(new HttpError(400, 'bad_request', 'Request failed.')));
  });
  function authenticate(req) {
    const m = /^Bearer (.{1,512})$/.exec(req.headers.authorization ?? '');
    if (!m || !clients.length) return null;
    const digest = sha(m[1]);
    let found = null;
    for (const c of clients) if (timingSafeEqual(c.digest, digest)) found = c; // no early exit
    return found;
  }
  function throttle(client) {
    const minute = Math.floor(Date.now() / 60_000), w = windows.get(client.id);
    if (!w || w.minute !== minute) { windows.set(client.id, { minute, n: 1 }); return; }
    if (++w.n > L.requestsPerMinute) throw new HttpError(429, 'rate_limited', 'Too many requests. Retry in a minute.');
  }

  const taskView = (t) => ({
    id: t.id, status: t.status, source_id: t.source_id, created_at: t.created_at, started_at: t.started_at, finished_at: t.finished_at,
    request: { task: t.request.task, context: t.request.context ?? null, output: t.request.output, budgets: t.request.budgets, consent: t.request.consent },
    result: t.result, error: t.error,
    artifacts: t.status === 'succeeded' ? store.artifactNames(t.id).map(a => ({ name: a.name, media_type: a.media_type, url: `/v1/tasks/${t.id}/artifacts/${a.name}` })) : [],
  });

  // ---- routes ------------------------------------------------------------------------------
  async function route(req, res, client, path) {
    const method = req.method;
    throttle(client);
    if (method === 'POST' && path === '/v1/sources') {
      if (store.countSources(client.id) >= L.sourcesPerClient) throw new HttpError(429, 'source_limit', `At most ${L.sourcesPerClient} stored sources per client.`);
      const body = await readBody(req, L.sourceBytes);
      let s;
      try { s = await ingest(body, { connectors, client: client.id }); } catch (e) { if (e instanceof InputError) throw new HttpError(400, e.code, e.message); throw e; }
      // Re-check right before the insert, with no await in between: concurrent slow uploads that
      // all passed the first check cannot then all write past the limit.
      if (store.countSources(client.id) >= L.sourcesPerClient) throw new HttpError(429, 'source_limit', `At most ${L.sourcesPerClient} stored sources per client.`);
      const id = store.addSource({ owner: client.id, name: s.name, kind: s.kind, origin: s.origin, profile: s.profile, dataset: s.dataset });
      store.audit(client.id, 'source.created', null, `${id} ${s.kind} rows=${s.dataset.rows.length}`);
      return send(res, 201, { id, name: s.name, kind: s.kind, profile: s.profile, warnings: s.warnings ?? [] });
    }
    let m = /^\/v1\/sources\/([\w-]+)$/.exec(path);
    if (method === 'GET' && m) {
      const s = store.source(client.id, m[1]);
      if (!s) throw new HttpError(404, 'not_found', 'Source not found.');
      return send(res, 200, { id: s.id, name: s.name, kind: s.kind, profile: s.profile, created_at: s.created_at });
    }
    if (method === 'POST' && path === '/v1/tasks') {
      const b = await readBody(req, L.jsonBytes);
      if (b === null || typeof b !== 'object' || Array.isArray(b) || Object.keys(b).some(k => !['source_id', 'task', 'context', 'output', 'budgets', 'consent'].includes(k))) throw new HttpError(400, 'invalid_request', 'Unknown or malformed request fields.');
      if (typeof b.task !== 'string' || !b.task.trim() || b.task.length > 4000) throw new HttpError(400, 'invalid_request', 'task must be 1–4,000 characters.');
      if (b.context !== undefined && (typeof b.context !== 'string' || b.context.length > 4000)) throw new HttpError(400, 'invalid_request', 'context must be a string of at most 4,000 characters.');
      if (b.output !== undefined && (typeof b.output !== 'object' || b.output === null || Object.keys(b.output).some(k => k !== 'dashboard') || (b.output.dashboard !== undefined && typeof b.output.dashboard !== 'boolean'))) throw new HttpError(400, 'invalid_request', 'output may only contain a boolean dashboard.');
      if (b.consent?.cloud_inference !== true) throw new HttpError(400, 'consent_required', 'Set consent.cloud_inference to true: the task, a schema profile and aggregate tool results are sent to the configured Tantular model. Source rows stay local.');
      let budgets;
      try { budgets = resolveBudgets(b.budgets); } catch (e) { throw new HttpError(400, 'invalid_budget', e.message); }
      if (typeof b.source_id !== 'string' || !store.source(client.id, b.source_id)) throw new HttpError(404, 'not_found', 'Source not found.');
      if (!model) throw new HttpError(503, 'model_not_configured', 'The Tantular model is not configured on this service (TANTULAR_GATEWAY_KEY).');
      if (store.activeCount(client.id) >= L.activePerClient || store.queuedCount() >= L.queued) throw new HttpError(429, 'too_many_tasks', 'Too many queued or running tasks. Retry later.');
      const request = { task: b.task, ...(b.context ? { context: b.context } : {}), output: { dashboard: b.output?.dashboard !== false }, budgets, consent: { cloud_inference: true } };
      const id = store.addTask({ owner: client.id, source_id: b.source_id, request });
      store.audit(client.id, 'task.created', id, 'cloud_inference_consent=true');
      pending.push(id); pump();
      return send(res, 202, taskView(store.task(client.id, id)), { location: `/v1/tasks/${id}` });
    }
    m = /^\/v1\/tasks\/([\w-]+)$/.exec(path);
    if (method === 'GET' && m) {
      const t = store.task(client.id, m[1]);
      if (!t) throw new HttpError(404, 'not_found', 'Task not found.');
      return send(res, 200, taskView(t));
    }
    m = /^\/v1\/tasks\/([\w-]+)\/cancel$/.exec(path);
    if (method === 'POST' && m) {
      const t = store.task(client.id, m[1]);
      if (!t) throw new HttpError(404, 'not_found', 'Task not found.');
      if (t.status === 'cancelled') return send(res, 200, taskView(t));
      if (TERMINAL.includes(t.status)) throw new HttpError(409, 'already_finished', `Task already ${t.status}.`);
      if (store.finish(t.id, 'cancelled', { error: { code: 'cancelled', message: 'Cancelled by the client.' } })) {
        store.audit(client.id, 'task.cancelled', t.id);
        const i = pending.indexOf(t.id); if (i >= 0) pending.splice(i, 1);
        running.get(t.id)?.abort(new TaskError('cancelled', 'Cancelled by the client.'));
      }
      return send(res, 200, taskView(store.task(client.id, t.id)));
    }
    m = /^\/v1\/tasks\/([\w-]+)\/artifacts\/([\w.-]+)$/.exec(path);
    if (method === 'GET' && m) {
      const t = store.task(client.id, m[1]);
      const a = t?.status === 'succeeded' ? store.artifact(client.id, m[1], m[2]) : null;
      if (!a) throw new HttpError(404, 'not_found', 'Artifact not found.');
      return send(res, 200, a.body, { 'content-type': a.media_type, 'content-disposition': `attachment; filename="${a.name}"`, 'content-security-policy': "default-src 'none'; sandbox" });
    }
    if (extension && await extension.route(req, res, client, path, { send, readBody, HttpError })) return;
    throw new HttpError(404, 'not_found', 'Not found.');
  }

  const server = http.createServer(async (req, res) => {
    try {
      const path = new URL(req.url, 'http://x').pathname;
      if (req.method === 'GET' && path === '/healthz') return send(res, 200, { ok: true });
      if (extension && await extension.publicRoute(req, res, path)) return;
      const client = authenticate(req);
      if (!client) { store.audit(null, 'auth.rejected'); return send(res, 401, { error: 'Unauthorized', code: 'unauthorized' }, { 'www-authenticate': 'Bearer' }); }
      await route(req, res, client, path);
    } catch (e) {
      if (e instanceof HttpError) return send(res, e.status, { error: e.message, code: e.code });
      log('request error', e?.name);
      send(res, 500, { error: 'Internal error', code: 'internal_error' });
    }
  });
  server.requestTimeout = 60_000;
  recover();
  return { server, pending, running, async close() {
    pending.length = 0;
    for (const c of running.values()) c.abort(new TaskError('shutdown', 'Service stopping.'));
    await Promise.allSettled([...inflight]);
    await new Promise(r => { server.close(r); server.closeAllConnections?.(); });
    await extension?.close?.();
  } };
}
