// Offline tests for the bounded evaluation HTTP client: prolonged rate limiting, an unresponsive
// server, polling under a deadline, and no POST retries. Loopback test servers only.
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { createEvalClient } from '../tools/eval_http.mjs';
import { LIMITS } from '../node/server.mjs';

async function server(handler) {
  const hits = { n: 0 }, sockets = new Set();
  const s = http.createServer((req, res) => { hits.n++; handler(req, res); });
  s.on('connection', c => { sockets.add(c); c.on('close', () => sockets.delete(c)); });
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  return { base: `http://127.0.0.1:${s.address().port}`, hits, close: () => new Promise(r => { for (const c of sockets) c.destroy(); s.close(r); }) };
}
const keys = { a: 'k' };
const code = async p => { try { await p; return 'resolved'; } catch (e) { return e.code; } };

test('the service rate limit is unchanged (the driver adapts to it, not the other way round)', () => {
  assert.equal(LIMITS.requestsPerMinute, 120);
});

test('prolonged 429: GET backoff is bounded by the shared deadline', async () => {
  const s = await server((req, res) => { res.writeHead(429, { 'content-type': 'application/json' }); res.end('{"code":"rate_limited"}'); });
  try {
    const c = createEvalClient({ base: s.base, keys, deadlineMs: 1200, backoffMs: 200 });
    const t0 = Date.now();
    assert.equal(await code(c.call('GET', '/x', undefined, 'a')), 'eval_deadline_exceeded');
    const ms = Date.now() - t0;
    assert.ok(ms >= 1100 && ms < 2500, `stopped at the deadline (${ms} ms)`);
    assert.ok(s.hits.n <= 1200 / 200 + 2, `bounded number of requests (${s.hits.n})`);
    assert.ok(c.stats.rate_limited === s.hits.n && c.stats.backoff_ms <= 1200);
  } finally { await s.close(); }
});

test('a 429 on POST is never retried', async () => {
  const s = await server((req, res) => { res.writeHead(429); res.end(); });
  try {
    const c = createEvalClient({ base: s.base, keys, deadlineMs: 5000, backoffMs: 100 });
    assert.equal(await code(c.call('POST', '/v1/workflow-runs', {}, 'a')), 'eval_rate_limited');
    assert.equal(s.hits.n, 1);
  } finally { await s.close(); }
});

test('unresponsive server: the per-request timeout fires first, or the deadline when it is sooner', async () => {
  const s = await server(() => { /* accept and never respond */ });
  try {
    let c = createEvalClient({ base: s.base, keys, deadlineMs: 10_000, requestTimeoutMs: 300 });
    let t0 = Date.now();
    assert.equal(await code(c.call('GET', '/x', undefined, 'a')), 'eval_request_timeout');
    assert.ok(Date.now() - t0 < 1500);
    c = createEvalClient({ base: s.base, keys, deadlineMs: 400, requestTimeoutMs: 10_000 });
    t0 = Date.now();
    assert.equal(await code(c.call('GET', '/x', undefined, 'a')), 'eval_deadline_exceeded');
    assert.ok(Date.now() - t0 < 1500);
  } finally { await s.close(); }
});

test('a server that answers headers but stalls the body is bounded too', async () => {
  const s = await server((req, res) => { res.writeHead(200, { 'content-type': 'application/json' }); res.write('{"status":'); /* never ends */ });
  try {
    const c = createEvalClient({ base: s.base, keys, deadlineMs: 10_000, requestTimeoutMs: 300 });
    assert.equal(await code(c.call('GET', '/x', undefined, 'a')), 'eval_request_timeout');
  } finally { await s.close(); }
});

test('polling stops at the deadline when the condition never holds; it never exceeds the poll rate', async () => {
  const s = await server((req, res) => { res.writeHead(200, { 'content-type': 'application/json' }); res.end('{"status":"running"}'); });
  try {
    const c = createEvalClient({ base: s.base, keys, deadlineMs: 900, pollMs: 200 });
    assert.equal(await code(c.until('/v1/workflow-runs/x', r => r.status === 'succeeded', 'a')), 'eval_deadline_exceeded');
    assert.ok(s.hits.n <= 900 / 200 + 2, `polls bounded (${s.hits.n})`);
  } finally { await s.close(); }
});
