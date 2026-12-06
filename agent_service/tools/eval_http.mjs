// Bounded HTTP client for evaluation drivers. Every request and every 429 backoff draws from one
// shared deadline, so a rate-limited or unresponsive service can never keep a driver alive
// indefinitely. Only GETs are retried after a 429; POSTs (runs, decisions) are never retried.
// The driver must never stop the service in response to an error from this client.
export class EvalHttpError extends Error { constructor(code, message, status = null) { super(message); this.code = code; this.status = status; } }

export function createEvalClient({ base, keys, deadlineMs, requestTimeoutMs = 15_000, backoffMs = 5_000, pollMs = 2_000,
  fetchImpl = fetch, now = Date.now, sleep = ms => new Promise(r => setTimeout(r, ms)) }) {
  if (!Number.isFinite(deadlineMs) || deadlineMs <= 0) throw new Error('deadlineMs must be a positive number');
  const deadline = now() + deadlineMs;
  const left = () => deadline - now();
  const stats = { requests: 0, rate_limited: 0, backoff_ms: 0 };
  const expired = what => new EvalHttpError('eval_deadline_exceeded', `Evaluation deadline (${deadlineMs} ms) exceeded ${what}.`);

  async function call(method, path, body, who) {
    for (;;) {
      const remaining = left();
      if (remaining <= 0) throw expired(`before ${method} ${path}`);
      const perRequest = Math.min(requestTimeoutMs, remaining);
      const signal = AbortSignal.timeout(perRequest);
      let res, text;
      stats.requests++;
      try {
        res = await fetchImpl(base + path, { method, signal, headers: { authorization: `Bearer ${keys[who]}`, 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });
        text = await res.text(); // the same signal bounds reading the body
      } catch (e) {
        if (signal.aborted) throw perRequest < requestTimeoutMs ? expired(`during ${method} ${path}`) : new EvalHttpError('eval_request_timeout', `${method} ${path} did not complete within ${requestTimeoutMs} ms.`);
        throw new EvalHttpError('eval_network_error', `${method} ${path} failed: ${e?.code ?? e?.name ?? 'error'}`);
      }
      if (res.status === 429) {
        stats.rate_limited++;
        if (method !== 'GET') throw new EvalHttpError('eval_rate_limited', `${method} ${path} was rate limited; POSTs are not retried.`, 429);
        const wait = Math.min(backoffMs, left());
        if (wait <= 0) throw expired(`while rate limited on ${path}`);
        stats.backoff_ms += wait;
        await sleep(wait);
        continue;
      }
      let json = null; try { json = JSON.parse(text); } catch { /* non-JSON artifact */ }
      if (!res.ok) throw new EvalHttpError('eval_http_error', `${method} ${path} → ${res.status} ${text.slice(0, 200)}`, res.status);
      return json ?? text;
    }
  }
  async function until(path, pred, who) {
    for (;;) {
      const r = await call('GET', path, undefined, who);
      if (pred(r)) return r;
      const wait = Math.min(pollMs, left());
      if (wait <= 0) throw expired(`waiting on ${path}`);
      await sleep(wait);
    }
  }
  return { call, until, left, stats };
}
