// Upstream Tantular inference (OpenAI-compatible, non-streaming). Receives only what the engine
// builds: instructions, a schema profile, the task and aggregate tool results. Keys never leave here.
const LOOPBACK = ['localhost', '127.0.0.1', '[::1]'];

export function modelConfig(env = process.env) {
  const key = String(env.TANTULAR_GATEWAY_KEY ?? '').trim();
  if (!key) return null;
  const base = String(env.TANTULAR_BASE_URL || 'https://openai.ina17.com/v1').trim().replace(/\/+$/, '');
  const url = new URL(base);
  // Plain http is allowed for loopback only (local gateways, tests).
  if (url.username || url.password || url.search || url.hash || (url.protocol !== 'https:' && !(url.protocol === 'http:' && LOOPBACK.includes(url.hostname)))) throw new Error('TANTULAR_BASE_URL must be https (or loopback http) without credentials or query.');
  const model = String(env.TANTULAR_MODEL || 'ghifidanukusumo/tantular:latest').trim();
  if (!/^[A-Za-z0-9._/:-]{1,180}$/.test(model)) throw new Error('TANTULAR_MODEL has unsupported characters.');
  const reasoningEffort = String(
    env.TANTULAR_REASONING_EFFORT ?? ''
  ).trim();

  if (
    reasoningEffort &&
    !['none', 'minimal', 'low', 'medium', 'high'].includes(reasoningEffort)
  ) {
    throw new Error(
      'TANTULAR_REASONING_EFFORT has an unsupported value.'
    );
  }

  return {
    base,
    key,
    model,
    auth: env.TANTULAR_AUTH === 'x-bf-vk' ? 'x-bf-vk' : 'bearer',
    ...(reasoningEffort ? { reasoningEffort } : {})
  };
}

export function createModel(config, fetcher = fetch) {
  const headers = { 'content-type': 'application/json', ...(config.auth === 'x-bf-vk' ? { 'x-bf-vk': config.key } : { authorization: `Bearer ${config.key}` }) };
  return async function model({ messages, tools, signal }) {
    const timeout = AbortSignal.timeout(120_000);
    let response;
    try {
      response = await fetcher(`${config.base}/chat/completions`, {
        method: 'POST', headers, redirect: 'error', signal: AbortSignal.any([signal, timeout]),
        body: JSON.stringify({
          model: config.model,
          messages,
          tools,
          stream: false,
          temperature: 0,
          max_tokens: 4096,
          ...(config.reasoningEffort
            ? { reasoning_effort: config.reasoningEffort }
            : {})
        }),
      });
    } catch (error) {
      if (signal.aborted) throw error;
      throw Object.assign(new Error('Model gateway request failed.'), { code: 'model_unreachable' });
    }
    if (!response.ok) throw Object.assign(new Error(`Model gateway returned ${response.status}.`), { code: 'model_http_error' });
    const text = await response.text();
    if (text.length > 1_000_000) throw Object.assign(new Error('Model response exceeded the local limit.'), { code: 'model_invalid' });
    try { const message = JSON.parse(text).choices[0].message; if (!message) throw 0; return message; }
    catch { throw Object.assign(new Error('Model gateway returned an unreadable reply.'), { code: 'model_invalid' }); }
  };
}
