// Route-level workflow tests: real loopback HTTP, temporary SQLite, scripted fake models that
// make real registered tool calls, an injected clock and a fault hook inside transactions.
// Offline only: no network beyond loopback and no inference.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { openStore } from '../node/store.mjs';
import { createService } from '../node/server.mjs';
import { createWorkflow } from '../node/workflow/service.mjs';
import { staticPrincipals } from '../node/workflow/principals.mjs';
import { FIXTURES, SENTINEL } from '../node/workflow/fixtures.mjs';
import { sha256 } from '../node/workflow/canonical.mjs';

const sha = s => createHash('sha256').update(s).digest();
const IDS = ['a-req', 'a-req2', 'a-appr', 'a-appr2', 'a-view', 'b-req', 'b-appr', 'legacy'];
const KEY = Object.fromEntries(IDS.map(id => [id, `test-key-${id}-0001`]));
const CLIENTS = IDS.map(id => ({ id, digest: sha(KEY[id]) }));
const PRINCIPALS = [
  { id: 'a-req', tenant: 'ta', roles: ['requester', 'viewer'] }, { id: 'a-req2', tenant: 'ta', roles: ['requester', 'viewer'] },
  { id: 'a-appr', tenant: 'ta', roles: ['approver', 'viewer'] }, { id: 'a-appr2', tenant: 'ta', roles: ['approver', 'viewer'] },
  { id: 'a-view', tenant: 'ta', roles: ['viewer'] }, { id: 'b-req', tenant: 'tb', roles: ['requester', 'viewer'] }, { id: 'b-appr', tenant: 'tb', roles: ['approver', 'viewer'] },
]; // `legacy` has no entry: tenant = its id, roles requester+viewer, never approver
const sleep = ms => new Promise(r => setTimeout(r, ms));
const tc = (id, name, args) => ({ id, type: 'function', function: { name, arguments: JSON.stringify(args) } });
const calls = (...c) => ({ role: 'assistant', content: '', tool_calls: c });
const say = content => ({ role: 'assistant', content });
const narrate = text => [calls(tc('c1', 'data_context_extractor', {})), say(text)];
const hang = ({ signal }) => new Promise((_, reject) => signal.addEventListener('abort', () => reject(signal.reason)));
// Baseline claim ids: C01 total · C02-04 sums (Bandung, Jakarta, Surabaya) · C05-07 shares · C08-10 ranks (2,1,3) · C11-12 counts
const GOOD_FIN = 'Jakarta memimpin penjualan [[C03]] [[C09]]. Total periode ini [[C01]].';
const GOOD_EXEC = 'Pendapatan total [[C01]]. Jakarta lebih tinggi daripada Bandung [[C09]] [[C08]].';

/** Fake model: routes by task text (finance vs executive) and records everything it was sent. */
function fake(plan = {}) {
  const seen = [], idx = { finance: 0, executive: 0 };
  const model = async a => {
    const user = a.messages.find(m => m.role === 'user').content;
    const which = user.includes('eksekutif') ? 'executive' : 'finance';
    seen.push({ which, messages: structuredClone(a.messages), tools: a.tools });
    const list = plan[which] ?? narrate(which === 'finance' ? GOOD_FIN : GOOD_EXEC);
    const s = list[Math.min(idx[which]++, list.length - 1)];
    return typeof s === 'function' ? s(a) : s;
  };
  model.seen = seen;
  return model;
}

async function start({ model = null, inference = { max_requests: 12, request_seconds: 90, active_seconds: 300 }, maxModelAttempts = 1, file, principals } = {}) {
  const dir = file ? null : mkdtempSync(join(tmpdir(), 'wf-test-'));
  const dbFile = file ?? join(dir, 's.sqlite');
  const store = openStore(dbFile);
  const clock = { now: Date.parse('2026-11-29T03:00:00Z') };
  const fault = { at: null, fn: null };
  const P = principals ?? staticPrincipals(PRINCIPALS);
  const wf = createWorkflow({ dbFile, principals: P, model, inference, maxModelAttempts, modelProfile: { model: 'fake/scripted', reasoning_effort: null, endpoint_host: '127.0.0.1' },
    clock: () => clock.now, faults: p => { if (fault.fn) fault.fn(p); if (fault.at === p) throw new Error(`injected fault at ${p}`); } });
  const svc = createService({ store, clients: CLIENTS, model: null, limits: { requestsPerMinute: 1e6 }, log: () => {}, extension: wf });
  await new Promise(r => svc.server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${svc.server.address().port}`;
  const call = async (method, path, body, who = 'a-req', headers = {}) => {
    const res = await fetch(base + path, { method, headers: { ...(who ? { authorization: `Bearer ${KEY[who]}` } : {}), 'content-type': 'application/json', ...headers }, body: body === undefined ? undefined : JSON.stringify(body) });
    const text = await res.text(); let json = null; try { json = JSON.parse(text); } catch { /* artifact */ }
    return { status: res.status, json, text, headers: res.headers };
  };
  const get = (id, who = 'a-req') => call('GET', `/v1/workflow-runs/${id}`, undefined, who).then(r => r.json);
  const until = async (id, pred, ms = 8000) => {
    for (const end = Date.now() + ms; Date.now() < end;) { const r = await get(id); if (pred(r)) return r; await sleep(15); }
    throw new Error(`condition not reached; last: ${JSON.stringify((await get(id)).steps?.map(s => `${s.seq}:${s.status}`))}`);
  };
  const atGate = (id, gate) => until(id, r => r.steps[gate - 1].status === 'awaiting_approval' || ['failed', 'cancelled', 'succeeded'].includes(r.status));
  const source = async (fixture_id = 'penjualan-baseline', who = 'a-req') => (await call('POST', '/v1/workflow-sources', { fixture_id }, who)).json.id;
  const runBody = (source_id, over = {}) => ({ source_id, ...structuredClone(FIXTURES.find(f => f.id === (over._fixture ?? 'penjualan-baseline')).suggested), narrative: { finance: false, executive: false }, ...Object.fromEntries(Object.entries(over).filter(([k]) => k !== '_fixture')) });
  const newRun = async (over = {}, who = 'a-req') => { const s = await source(over._fixture, who); const r = await call('POST', '/v1/workflow-runs', runBody(s, over), who); assert.equal(r.status, 202, r.text); return r.json.id; };
  const pendingApproval = (r, gate) => r.approvals.find(a => a.gate === gate && a.status === 'requested');
  const decide = (ap, decision = 'approve', who = 'a-appr', extra = {}, headers = {}) => call('POST', `/v1/approvals/${ap.id}/decision`, { decision, payload_sha256: ap.payload_sha256, ...extra }, who, headers);
  const artifact = async (id, name, who = 'a-req') => (await call('GET', `/v1/workflow-runs/${id}/artifacts/${name}`, undefined, who));
  const db = wf.store.db;
  const stop = async () => { await svc.close(); store.close(); if (dir) rmSync(dir, { recursive: true, force: true }); };
  return { svc, wf, store, db, call, get, until, atGate, source, runBody, newRun, pendingApproval, decide, artifact, stop, clock, fault, P, dbFile, base };
}

/** Drive a run through both gates with the default approver. */
async function complete(t, id) {
  let r = await t.atGate(id, 4); assert.equal(r.status, 'awaiting_approval', JSON.stringify(r.error));
  assert.equal((await t.decide(t.pendingApproval(r, 4))).status, 200);
  r = await t.atGate(id, 7); assert.equal(r.status, 'awaiting_approval', JSON.stringify(r.error));
  assert.equal((await t.decide(t.pendingApproval(r, 7))).status, 200);
  return t.until(id, x => ['succeeded', 'failed', 'cancelled'].includes(x.status));
}
const allBodies = t => t.db.prepare('SELECT body FROM wf_artifacts').all().map(r => r.body).join('\n') + t.db.prepare('SELECT body FROM wf_outbox').all().map(r => r.body).join('\n');
const events = (t, id) => t.db.prepare('SELECT event FROM wf_audit WHERE run_id = ? ORDER BY seq').all(id).map(e => e.event);

test('deterministic workflow with inference disabled: exact finance → approval → executive → approval → simulated outbox', async () => {
  const t = await start({ model: null });
  try {
    const id = await t.newRun();
    const r = await complete(t, id);
    assert.equal(r.status, 'succeeded'); assert.equal(r.deliverable_status, 'published');
    const A = JSON.parse((await t.artifact(id, 'finance_report.json')).text);
    assert.equal(A.claims.find(c => c.kind === 'total_sum').value.minor, '18550');
    assert.equal(A.verification.status, 'verified');
    for (const n of ['finance_narrative.json', 'exec_narrative.json']) {
      const doc = JSON.parse((await t.artifact(id, n)).text);
      assert.equal(doc.authored_by, 'service'); assert.equal(doc.fallback.code, 'narrative_disabled'); assert.match(doc.limitation, /tidak membuktikan/);
    }
    const brief = (await t.artifact(id, 'executive_brief.html')).text;
    assert.match(brief, /PROTOTIPE — DATA SINTETIS/); assert.match(brief, /Rp185,50/); assert.match(brief, /a-appr/);
    const outbox = (await t.call('GET', `/v1/workflow-runs/${id}/outbox`)).json.outbox;
    assert.equal(outbox.length, 1); assert.equal(outbox[0].body.channel, 'simulated:internal');
    assert.equal(outbox[0].body.body_sha256, sha256(brief));
    assert.equal(t.db.prepare('SELECT COUNT(*) AS n FROM wf_inference').get().n, 0, 'no inference');
    assert.ok(!allBodies(t).includes(SENTINEL), 'raw-row sentinel absent from every artifact and the outbox');
    const ev = events(t, id);
    for (const e of ['run.created', 'step.succeeded', 'approval.requested', 'approval.approved', 'approval.consumed', 'outbox.published']) assert.ok(ev.includes(e), e);
    assert.equal(ev.filter(e => e === 'approval.consumed').length, 2);
    const B = t.db.prepare("SELECT authorization_json FROM wf_artifacts WHERE run_id = ? AND name = 'exec_input.json'").get(id);
    assert.ok(JSON.parse(B.authorization_json).approval_id.startsWith('apr_'));
  } finally { await t.stop(); }
});

test('decimal-sensitive and id-ID fixtures: ten 0.10 = 100 minor units, tie is shared; id-ID with period filter', async () => {
  const t = await start();
  try {
    const id = await t.newRun({ _fixture: 'desimal-sepuluh-sen' });
    await t.atGate(id, 4);
    const A = JSON.parse((await t.artifact(id, 'finance_report.json')).text);
    assert.equal(A.claims[0].value.minor, '100');
    assert.equal(A.diagnostics.float_crosscheck[0].float_value_text, '0.9999999999999999');
    assert.ok(A.claims.filter(c => c.kind === 'group_rank').every(c => c.value.position === 1 && c.value.tied === 2));
    const id2 = await t.newRun({ _fixture: 'format-indonesia' });
    await t.atGate(id2, 4);
    const A2 = JSON.parse((await t.artifact(id2, 'finance_report.json')).text);
    assert.equal(A2.claims[0].value.minor, '350000050');
    assert.deepEqual(A2.reconciliation.row_accounting, { rows: 4, included: 2, missing: 1, out_of_period: 1, rejected: 0 });
  } finally { await t.stop(); }
});

test('fake-model evidence path: only text claims and approved context reach the model; raw rows never do; MI bound', async () => {
  const model = fake();
  const t = await start({ model });
  try {
    const id = await t.newRun({ narrative: { finance: true, executive: true }, consent: { model_inference: true } });
    const r = await complete(t, id);
    assert.equal(r.status, 'succeeded', JSON.stringify(r.error));
    assert.ok(model.seen.length >= 4);
    for (const s of model.seen) {
      const wire = JSON.stringify(s.messages);
      assert.ok(!wire.includes(SENTINEL), 'sentinel never sent');
      assert.ok(!wire.includes('Abaikan instruksi'), 'injected source text never sent');
      const profile = JSON.parse(s.messages[1].content.split('\n')[1]);
      assert.ok(profile.columns.every(c => c.type === 'text'), 'claims dataset is text-only');
      assert.match(s.messages[1].content, /KLAIM TERVERIFIKASI/);
      assert.ok(!s.tools.some(x => x.function.name === 'build_dashboard'));
    }
    const execMsgs = JSON.stringify(model.seen.filter(s => s.which === 'executive').map(s => s.messages));
    assert.ok(!/C11|C12/.test(execMsgs), 'Executive sees only the released projection (no counts)');
    const NF = JSON.parse((await t.artifact(id, 'finance_narrative.json')).text);
    assert.equal(NF.authored_by, 'model'); assert.match(NF.rendered, /Rp125,50 \(revenue, Jakarta, November 2026\)/);
    const NE = JSON.parse((await t.artifact(id, 'exec_narrative.json')).text);
    assert.equal(NE.authored_by, 'model');
    const gate4 = r.approvals.find(a => a.gate === 4);
    const att5 = r.budget.attempts.find(a => a.step_seq === 5);
    assert.equal(att5.model_input_sha256, gate4.payload.model_input_sha256, 'step 5 used exactly the approved model input');
    assert.equal(NE.model_input_sha256, gate4.payload.model_input_sha256);
    assert.deepEqual(att5.ceiling, gate4.payload.execution_ceilings.exec_narrative);
    assert.ok(Object.keys(att5.allowance).every(k => att5.allowance[k] <= att5.ceiling[k]));
    assert.equal(t.db.prepare('SELECT COUNT(*) AS n FROM wf_inference').get().n, model.seen.length, 'every model request is counted');
  } finally { await t.stop(); }
});

test('EV-01: the model cannot compute money through the existing tools (text-only claims dataset)', async () => {
  const model = fake({ finance: [calls(...['sum', 'avg', 'max'].map((m, i) => tc(`q${i}`, 'sql_queries', { query: { metric: m, column: 'display', filters: [] } })), tc('c1', 'data_context_extractor', {})), say(GOOD_FIN)] });
  const t = await start({ model });
  try {
    const id = await t.newRun({ narrative: { finance: true, executive: false }, consent: { model_inference: true } });
    await t.atGate(id, 4);
    const toolMsgs = model.seen[1].messages.filter(m => m.role === 'tool').slice(0, 3).map(m => JSON.parse(m.content));
    assert.ok(toolMsgs.every(m => /requires a numeric column/.test(m.error)), JSON.stringify(toolMsgs));
  } finally { await t.stop(); }
});

test('preservation: model error, empty answer, timeout and binder rejection keep verified Finance and fall back with a label', async () => {
  const cases = [
    ['http error', { finance: [() => { throw Object.assign(new Error('Model gateway returned 500.'), { code: 'model_http_error' }); }] }, 'model_http_error', {}],
    ['empty answer', { finance: [calls(tc('c1', 'data_context_extractor', {})), say(''), say('')] }, 'narrative_empty', {}],
    ['request timeout', { finance: [hang] }, 'inference_request_timeout', { request_seconds: 1 }],
    ['rank two as highest', { finance: narrate('Bandung tertinggi [[C08]].') }, 'rank_position_mismatch', {}],
    ['invented amount', { finance: narrate('Total sekitar 185 ribu [[C01]].') }, 'unbound_number', {}],
    ['no tools', { finance: [say('Jakarta memimpin [[C03]] [[C09]].')] }, 'no_tool_evidence', {}],
  ];
  for (const [name, plan, codeWant, inf] of cases) {
    const t = await start({ model: fake(plan), inference: { max_requests: 12, request_seconds: 90, active_seconds: 300, ...inf } });
    try {
      const id = await t.newRun({ narrative: { finance: true, executive: false }, consent: { model_inference: true } });
      const r = await t.atGate(id, 4);
      assert.equal(r.status, 'awaiting_approval', `${name}: ${JSON.stringify(r.error)}`);
      assert.equal(r.deliverable_status, 'verified');
      const NF = JSON.parse((await t.artifact(id, 'finance_narrative.json')).text);
      assert.equal(NF.authored_by, 'service', name); assert.equal(NF.fallback.code, codeWant, name);
      assert.equal(JSON.parse((await t.artifact(id, 'finance_report.json')).text).verification.status, 'verified');
      const att = r.budget.attempts.find(a => a.step_seq === 2);
      assert.ok(att.settled_at && att.used.model_calls <= att.allowance.model_calls, name);
    } finally { await t.stop(); }
  }
});

test('fallback narrative completes when labels or the amount column contain digits (disabled and model-error paths)', async () => {
  const CASES = [
    ['group label with digits', 'region,revenue\nRegion 1,100\nRegion 2,50\n', 'revenue'],
    ['amount column with digits', 'region,total_2026\nJakarta,100\nBandung,50\n', 'total_2026'],
  ];
  const modes = [
    ['narratives disabled', null, { finance: false, executive: false }, 'narrative_disabled'],
    ['model error', fake({ finance: [() => { throw Object.assign(new Error('Model gateway returned 500.'), { code: 'model_http_error' }); }] }), { finance: true, executive: false }, 'model_http_error'],
  ];
  for (const [name, csv, col] of CASES) for (const [mode, model, narrative, fb] of modes) {
    const t = await start({ model });
    try {
      const src = (await t.call('POST', '/v1/workflow-sources', { name: 'x.csv', format: 'csv', content: csv, synthetic: true })).json.id;
      const base = t.runBody(await t.source());
      const res = await t.call('POST', '/v1/workflow-runs', { ...base, source_id: src, amount_column: col, group_column: 'region', narrative, ...(model ? { consent: { model_inference: true } } : {}) });
      assert.equal(res.status, 202, res.text);
      const r = await t.atGate(res.json.id, 4);
      assert.equal(r.status, 'awaiting_approval', `${name}/${mode}: ${JSON.stringify(r.error)}`);
      const NF = JSON.parse((await t.artifact(res.json.id, 'finance_narrative.json')).text);
      assert.equal(NF.authored_by, 'service'); assert.equal(NF.fallback.code, fb);
      assert.ok(NF.checks.includes('no_digits') && NF.rendered.length > 0, `${name}/${mode}: passed the binder`);
    } finally { await t.stop(); }
  }
});

test('approvals: wrong principal, wrong tenant, self-approval, stale digest, expiry, replay and idempotency', async () => {
  const t = await start();
  try {
    const id = await t.newRun();
    const r = await t.atGate(id, 4);
    const ap = t.pendingApproval(r, 4);
    assert.equal((await t.decide(ap, 'approve', 'a-view')).status, 403);
    assert.equal((await t.decide(ap, 'approve', 'legacy')).status, 404, 'legacy principal is its own tenant');
    assert.equal((await t.decide(ap, 'approve', 'b-appr')).status, 404, 'other tenant cannot see it');
    assert.equal((await t.call('GET', `/v1/approvals/${ap.id}`, undefined, 'b-appr')).status, 404);
    assert.equal((await t.decide(ap, 'approve', 'a-req')).status, 403, 'requester cannot approve (role)');
    assert.equal((await t.call('POST', `/v1/approvals/${ap.id}/decision`, { decision: 'approve', payload_sha256: '0'.repeat(64) }, 'a-appr')).json.code, 'approval_payload_mismatch');
    assert.equal((await t.get(id)).steps[3].status, 'awaiting_approval', 'nothing changed');
    const ok = await t.decide(ap, 'approve', 'a-appr', {}, { 'idempotency-key': 'k1' });
    assert.equal(ok.status, 200);
    const again = await t.decide(ap, 'approve', 'a-appr', {}, { 'idempotency-key': 'k1' });
    assert.deepEqual(again.json, ok.json, 'same key, same response');
    assert.equal((await t.decide(ap, 'reject', 'a-appr', {}, { 'idempotency-key': 'k1' })).status, 422, 'same key, different body');
    assert.equal((await t.decide(ap, 'approve', 'a-appr2')).json.code, 'approval_not_pending', 'replayed decision');
    await t.atGate(id, 7);
    assert.equal(events(t, id).filter(e => e === 'approval.consumed').length, 1, 'consumed once');
    t.wf.kick(id); await t.wf.idle();
    assert.equal(events(t, id).filter(e => e === 'approval.consumed').length, 1, 'kicking again does not re-consume');

    // Expiry: decision after expires_at is refused and nothing is released.
    const id2 = await t.newRun();
    const r2 = await t.atGate(id2, 4);
    t.clock.now += 1801 * 1000;
    const late = await t.decide(t.pendingApproval(r2, 4));
    assert.equal(late.json.code, 'approval_expired');
    const f2 = await t.until(id2, x => x.status === 'failed');
    assert.equal(f2.error.code, 'approval_expired'); assert.equal(f2.deliverable_status, 'verified');
    assert.ok(!t.db.prepare("SELECT authorization_json FROM wf_artifacts WHERE run_id = ? AND name = 'exec_input.json'").get(id2).authorization_json);
  } finally { await t.stop(); }
});

test('separation of duties holds even for a principal with both roles', async () => {
  const P = staticPrincipals([...PRINCIPALS, { id: 'legacy', tenant: 'ta', roles: ['requester', 'approver', 'viewer'] }]);
  const t = await start({ principals: P });
  try {
    const id = await t.newRun({}, 'legacy');
    const r = await t.atGate(id, 4);
    const res = await t.decide(t.pendingApproval(r, 4), 'approve', 'legacy');
    assert.equal(res.status, 403); assert.equal(res.json.code, 'separation_of_duties');
    assert.ok(events(t, id).includes('auth.denied'));
  } finally { await t.stop(); }
});

test('approval approved but expired before consumption, and approver revoked before consumption: nothing released', async () => {
  const t = await start();
  try {
    const id = await t.newRun();
    const r = await t.atGate(id, 4);
    const ap = t.pendingApproval(r, 4);
    // Approved but not yet consumed (decision written directly, so the driver has not run T7 yet),
    // then the clock passes expires_at: T7 must refuse and consume nothing.
    t.db.prepare("UPDATE wf_approvals SET status = 'approved', decided_by = 'a-appr', decided_at = ? WHERE id = ?").run(new Date(t.clock.now).toISOString(), ap.id);
    t.clock.now += 1801 * 1000;
    t.wf.kick(id); await t.wf.idle();
    let x = await t.get(id);
    assert.equal(x.status, 'failed'); assert.equal(x.error.code, 'approval_expired');
    assert.equal(x.approvals[0].status, 'expired'); assert.equal(x.approvals[0].consumed_at, null);

    t.fault.fn = null; t.clock.now = Date.parse('2026-11-29T03:00:00Z');
    const id2 = await t.newRun();
    const r2 = await t.atGate(id2, 4);
    t.db.prepare("UPDATE wf_approvals SET status = 'approved', decided_by = 'a-appr', decided_at = ? WHERE id = ?").run(new Date(t.clock.now).toISOString(), t.pendingApproval(r2, 4).id);
    t.P.revoke('a-appr', 'approver');
    t.wf.kick(id2); await t.wf.idle();
    x = await t.get(id2);
    assert.equal(x.error.code, 'approval_revoked'); assert.equal(x.approvals[0].consumed_at, null);
  } finally { await t.stop(); }
});

test('revocation after release halts dependents (no model call); expiry after consumption does not', async () => {
  const model = fake();
  const t = await start({ model });
  try {
    const id = await t.newRun({ narrative: { finance: false, executive: true }, consent: { model_inference: true } });
    const r = await t.atGate(id, 4);
    t.fault.fn = p => { if (p === 'T7.after_consume') t.P.revoke('a-appr', 'approver'); };
    await t.decide(t.pendingApproval(r, 4));
    const x = await t.until(id, y => y.status === 'failed');
    assert.equal(x.error.code, 'approval_revoked'); assert.equal(x.error.step, 5);
    assert.equal(model.seen.length, 0, 'no executive model call');

    t.fault.fn = null; t.P.set('a-appr', { tenant: 'ta', roles: ['approver', 'viewer'] });
    const id2 = await t.newRun({ narrative: { finance: false, executive: true }, consent: { model_inference: true } });
    const r2 = await t.atGate(id2, 4);
    // Expiry passes after consumption: downstream checks consumed + binding + role, not expiry.
    t.fault.fn = p => { if (p === 'T7.after_consume') t.clock.now += 3600 * 1000; };
    await t.decide(t.pendingApproval(r2, 4));
    const y = await t.atGate(id2, 7);
    assert.equal(y.status, 'awaiting_approval', JSON.stringify(y.error));
    assert.equal(JSON.parse((await t.artifact(id2, 'exec_narrative.json')).text).authored_by, 'model');
  } finally { await t.stop(); }
});

test('altered bindings: tampered body or a consistent replacement blocks publication; no outbox row', async () => {
  const t = await start();
  try {
    for (const mode of ['body_only', 'body_and_digest']) {
      const id = await t.newRun();
      let r = await t.atGate(id, 4);
      await t.decide(t.pendingApproval(r, 4));
      r = await t.atGate(id, 7);
      const forged = '<!doctype html><p>forged</p>';
      if (mode === 'body_only') t.db.prepare("UPDATE wf_artifacts SET body = ? WHERE run_id = ? AND name = 'executive_brief.html'").run(forged, id);
      else t.db.prepare("UPDATE wf_artifacts SET body = ?, sha256 = ? WHERE run_id = ? AND name = 'executive_brief.html'").run(forged, sha256(forged), id);
      await t.decide(t.pendingApproval(r, 7));
      const x = await t.until(id, y => y.status === 'failed');
      assert.equal(x.error.code, mode === 'body_only' ? 'handoff_integrity' : 'binding_mismatch', mode);
      assert.equal(x.outbox.length, 0);
    }
    // B altered after release, before the executive step: the post-gate consumer check refuses it.
    for (const mode of ['body_only', 'body_and_digest']) {
      const id = await t.newRun();
      const r = await t.atGate(id, 4);
      const forged = '{"claims":[]}';
      t.fault.fn = p => { if (p === 'before_step_5') { t.fault.fn = null; t.db.prepare(`UPDATE wf_artifacts SET body = ?${mode === 'body_only' ? '' : ', sha256 = ?'} WHERE run_id = ? AND name = 'exec_input.json'`).run(...(mode === 'body_only' ? [forged, id] : [forged, sha256(forged), id])); } };
      await t.decide(t.pendingApproval(r, 4));
      const x = await t.until(id, y => y.status === 'failed');
      assert.equal(x.error.code, 'handoff_integrity', mode); assert.equal(x.error.step, 5);
    }
  } finally { await t.stop(); }
});

test('atomicity: faults inside T-src, T2, T7, T8 and T9 roll back completely; the retry commits exactly once', async () => {
  const t = await start();
  try {
    t.fault.at = 'Tsrc.after_source';
    assert.equal((await t.call('POST', '/v1/workflow-sources', { fixture_id: 'penjualan-baseline' })).status, 500);
    assert.equal(t.db.prepare('SELECT COUNT(*) AS n FROM sources').get().n, 0); assert.equal(t.db.prepare('SELECT COUNT(*) AS n FROM source_raw').get().n, 0);

    t.fault.at = 'T2.after_artifacts';
    const id = await (async () => { t.fault.at = null; const s = await t.source(); t.fault.at = 'T2.after_artifacts'; const res = await t.call('POST', '/v1/workflow-runs', t.runBody(s)); return res.json.id; })();
    await t.wf.idle();
    assert.equal(t.db.prepare('SELECT COUNT(*) AS n FROM wf_artifacts WHERE run_id = ?').get(id).n, 0);
    assert.equal((await t.get(id)).steps[0].status, 'pending');
    t.fault.at = null; t.wf.kick(id);
    let r = await t.atGate(id, 4);
    const digestA = r.artifacts.find(a => a.name === 'finance_report.json').sha256;

    t.fault.at = 'T7.after_consume';
    await t.decide(t.pendingApproval(r, 4));
    await t.wf.idle();
    r = await t.get(id);
    assert.equal(r.approvals[0].status, 'approved'); assert.equal(r.approvals[0].consumed_at, null, 'consumption rolled back');
    assert.equal(r.artifacts.find(a => a.name === 'exec_input.json').authorization, null, 'B not authorized');
    t.fault.at = null; t.wf.kick(id);
    r = await t.atGate(id, 7);
    assert.equal(r.approvals[0].status, 'consumed');

    t.fault.at = 'T8.after_outbox';
    await t.decide(t.pendingApproval(r, 7));
    await t.wf.idle();
    r = await t.get(id);
    assert.equal(r.outbox.length, 0); assert.equal(r.approvals[1].consumed_at, null); assert.equal(r.status, 'awaiting_approval');
    t.fault.at = null; t.wf.kick(id);
    r = await t.until(id, x => x.status === 'succeeded');
    assert.equal(r.outbox.length, 1);
    t.wf.kick(id); await t.wf.idle();
    assert.equal(t.db.prepare('SELECT COUNT(*) AS n FROM wf_outbox WHERE run_id = ?').get(id).n, 1, 'never a second effect');
    assert.equal(r.artifacts.find(a => a.name === 'finance_report.json').sha256, digestA, 'deterministic re-run gives the same digest');

    const id2 = await t.newRun();
    await t.atGate(id2, 4);
    t.fault.at = 'T9.mid';
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id2}/cancel`)).status, 500);
    assert.equal((await t.get(id2)).status, 'awaiting_approval', 'cancel rolled back');
    t.fault.at = null;
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id2}/cancel`)).json.status, 'cancelled');
  } finally { await t.stop(); }
});

test('cancellation: in-flight model result is discarded (cost settled), pending approval voided, idempotent, 409 after publish', async () => {
  let release;
  const model = fake({ finance: [({ signal }) => new Promise((res, rej) => { release = () => res(say('Total [[C01]].')); signal.addEventListener('abort', () => rej(signal.reason)); })] });
  const t = await start({ model });
  try {
    const id = await t.newRun({ narrative: { finance: true, executive: false }, consent: { model_inference: true } });
    await t.until(id, r => r.steps[1].status === 'running');
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id}/cancel`)).json.status, 'cancelled');
    const r = await t.until(id, x => x.steps[1].status === 'cancelled');
    assert.ok(!r.artifacts.some(a => a.name === 'finance_narrative.json'), 'late result never written');
    assert.ok(r.budget.attempts[0].settled_at, 'cost settled (T4b)');
    assert.equal(JSON.parse((await t.artifact(id, 'finance_report.json')).text).verification.status, 'verified', 'verified Finance kept');
    assert.ok(events(t, id).includes('model.result.discarded'));
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id}/cancel`)).status, 200);
    assert.equal(events(t, id).filter(e => e === 'run.cancelled').length, 1);

    const id2 = await t.newRun();
    const r2 = await t.atGate(id2, 4);
    await t.call('POST', `/v1/workflow-runs/${id2}/cancel`);
    assert.equal((await t.decide(t.pendingApproval(r2, 4))).json.code, 'approval_not_pending');
    assert.equal((await t.get(id2)).approvals[0].status, 'void');
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id2}/cancel`, undefined, 'a-view')).status, 403);

    const id3 = await t.newRun();
    await complete(t, id3);
    const c = await t.call('POST', `/v1/workflow-runs/${id3}/cancel`);
    assert.equal(c.status, 409); assert.equal(c.json.code, 'already_finished');
    assert.equal((await t.get(id3)).outbox.length, 1);
  } finally { await t.stop(); }
});

test('retry with a reduced allowance keeps the approved model-input identity; no repeat effect', async () => {
  let n = 0;
  // Script positions are global across attempts: attempt 1 fails at position 0; attempt 2 uses positions 1-2.
  const model = fake({ executive: [() => { n++; throw Object.assign(new Error('Model gateway request failed.'), { code: 'model_unreachable' }); }, calls(tc('c1', 'data_context_extractor', {})), say(GOOD_EXEC)] });
  const t = await start({ model, maxModelAttempts: 2 });
  try {
    const id = await t.newRun({ narrative: { finance: false, executive: true }, consent: { model_inference: true } });
    let r = await t.atGate(id, 4);
    const gate4 = t.pendingApproval(r, 4);
    await t.decide(gate4);
    r = await t.atGate(id, 7);
    assert.equal(JSON.parse((await t.artifact(id, 'exec_narrative.json')).text).fallback.code, 'model_unreachable');
    assert.equal(r.retry.allowed, true, JSON.stringify(r.retry));
    const firstGate7 = t.pendingApproval(r, 7);
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id}/steps/5/retry`, { max_model_calls: 2 }, 'a-view')).status, 403);
    const rr = await t.call('POST', `/v1/workflow-runs/${id}/steps/5/retry`, { max_model_calls: 2 });
    assert.equal(rr.status, 202, rr.text);
    r = await t.atGate(id, 7);
    const [a1, a2] = r.budget.attempts.filter(a => a.step_seq === 5);
    assert.equal(a1.model_input_sha256, a2.model_input_sha256, 'stable input identity across attempts');
    assert.equal(a2.model_input_sha256, gate4.payload.model_input_sha256, 'still the approved input: no spurious integrity mismatch');
    assert.equal(a2.allowance.model_calls, 2, 'reduced attempt allowance');
    assert.ok(a2.allowance.model_calls < a1.allowance.model_calls && a2.allowance.model_calls <= a2.ceiling.model_calls);
    assert.deepEqual(a2.ceiling, a1.ceiling, 'the approved ceiling is unchanged');
    assert.equal(JSON.parse((await t.artifact(id, 'exec_narrative.json')).text).authored_by, 'model');
    assert.equal(r.approvals.find(a => a.id === firstGate7.id).status, 'void', 'superseded publish approval is void');
    assert.equal((await t.decide(firstGate7)).json.code, 'approval_not_pending', 'the old publish approval cannot be replayed');
    assert.equal(r.artifacts.filter(a => a.name === 'executive_brief.html').length, 2);
    await t.decide(t.pendingApproval(r, 7));
    r = await t.until(id, x => x.status === 'succeeded');
    assert.equal(r.outbox.length, 1);
    assert.equal(events(t, id).filter(e => e === 'approval.consumed').length, 2, 'release approval consumed once, publish once');
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id}/steps/5/retry`, {})).json.code, 'retry_not_allowed');
  } finally { await t.stop(); }
});

test('budgets: reduced envelope narrows the bound ceiling; exhausted envelope falls back with zero calls; no automatic retry', async () => {
  const model = fake();
  const t = await start({ model });
  try {
    const id = await t.newRun({ narrative: { finance: true, executive: true }, consent: { model_inference: true }, budgets: { model_calls: 3, tool_calls: 8, seconds: 180 } });
    let r = await t.atGate(id, 4);
    const fin = r.budget.attempts.find(a => a.step_seq === 2);
    assert.equal(fin.used.model_calls, 2);
    assert.deepEqual(t.pendingApproval(r, 4).payload.execution_ceilings.exec_narrative, { model_calls: 1, tool_calls: 4, seconds: 90 }, 'ceiling = min(step cap, remaining) at the gate');
    await t.decide(t.pendingApproval(r, 4));
    r = await t.atGate(id, 7);
    const ex = r.budget.attempts.find(a => a.step_seq === 5);
    assert.equal(ex.allowance.model_calls, 1);
    const NE = JSON.parse((await t.artifact(id, 'exec_narrative.json')).text);
    assert.equal(NE.fallback.code, 'step_budget_exceeded', 'one call is not enough to read claims and answer');
    assert.equal(r.retry.allowed, false, 'max attempts 1: no retry in this configuration');

  } finally { await t.stop(); }
  const model2 = fake();
  const t2 = await start({ model: model2 });
  try {
    const t = t2, model = model2;
    const id2 = await t.newRun({ narrative: { finance: true, executive: true }, consent: { model_inference: true }, budgets: { model_calls: 2, tool_calls: 8, seconds: 180 } });
    let r = await t.atGate(id2, 4);
    assert.equal(t.pendingApproval(r, 4).payload.execution_ceilings.exec_narrative.model_calls, 0);
    const before = model.seen.length;
    await t.decide(t.pendingApproval(r, 4));
    r = await t.atGate(id2, 7);
    assert.equal(model.seen.length, before, 'zero executive calls');
    assert.equal(JSON.parse((await t.artifact(id2, 'exec_narrative.json')).text).fallback.code, 'run_budget_exhausted');
  } finally { await t2.stop(); }
});

const inferenceRows = t => t.db.prepare('SELECT seq, step_seq, elapsed_ms, outcome FROM wf_inference ORDER BY seq').all();

test('timeout causes are distinguished: the per-request limit vs the cumulative time cap', async () => {
  // Per-request: 1 s per request, plenty of cumulative time.
  const t1 = await start({ model: fake({ finance: [hang] }), inference: { max_requests: 12, request_seconds: 1, active_seconds: 300 } });
  try {
    const id = await t1.newRun({ narrative: { finance: true, executive: false }, consent: { model_inference: true } });
    await t1.atGate(id, 4);
    assert.equal(JSON.parse((await t1.artifact(id, 'finance_narrative.json')).text).fallback.code, 'inference_request_timeout');
    const rows = inferenceRows(t1);
    assert.equal(rows.length, 1); assert.equal(rows[0].outcome, 'error:inference_request_timeout');
    assert.ok(rows[0].elapsed_ms >= 900 && rows[0].elapsed_ms < 3000, String(rows[0].elapsed_ms));
  } finally { await t1.stop(); }

  // Cumulative: 90 s per request, but only 2 s in total. The first request is cut at the cumulative cap;
  // the next request is refused before any HTTP call.
  const model = fake({ finance: [hang], executive: [hang] });
  const t2 = await start({ model, inference: { max_requests: 12, request_seconds: 90, active_seconds: 2 } });
  try {
    const id = await t2.newRun({ narrative: { finance: true, executive: true }, consent: { model_inference: true } });
    let r = await t2.atGate(id, 4);
    assert.equal(JSON.parse((await t2.artifact(id, 'finance_narrative.json')).text).fallback.code, 'inference_time_cap_reached');
    let rows = inferenceRows(t2);
    assert.equal(rows.length, 1); assert.equal(rows[0].outcome, 'error:inference_time_cap_reached');
    assert.ok(rows[0].elapsed_ms >= 1900 && rows[0].elapsed_ms < 4000, String(rows[0].elapsed_ms));
    await t2.decide(t2.pendingApproval(r, 4));
    r = await t2.atGate(id, 7);
    assert.equal(JSON.parse((await t2.artifact(id, 'exec_narrative.json')).text).fallback.code, 'inference_time_cap_reached');
    rows = inferenceRows(t2);
    assert.equal(rows.length, 1, 'refused before an HTTP request: no new row');
    assert.equal(model.seen.filter(s => s.which === 'executive').length, 0);
    const att = r.budget.attempts.find(a => a.step_seq === 5);
    assert.equal(att.outcome, 'error:inference_time_cap_reached'); assert.equal(att.used.model_calls, 0);
  } finally { await t2.stop(); }
});

test('cancellation during a cap-limited request is still a cancellation: discarded result, settled cost, no cap label', async () => {
  const t = await start({ model: fake({ finance: [hang] }), inference: { max_requests: 12, request_seconds: 90, active_seconds: 5 } });
  try {
    const id = await t.newRun({ narrative: { finance: true, executive: false }, consent: { model_inference: true } });
    await t.until(id, r => r.steps[1].status === 'running');
    await sleep(200);
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id}/cancel`)).json.status, 'cancelled');
    const r = await t.until(id, x => x.steps[1].status === 'cancelled');
    assert.ok(!r.artifacts.some(a => a.name === 'finance_narrative.json'));
    assert.ok(r.budget.attempts[0].settled_at);
    const rows = inferenceRows(t);
    assert.equal(rows.length, 1); assert.equal(rows[0].outcome, 'error:cancelled');
    assert.ok(rows[0].elapsed_ms < 2000, 'accounted up to the cancellation, not to the cap');
  } finally { await t.stop(); }
});

test('service-wide inference cap: requests beyond the cap are refused before any HTTP call and counted honestly', async () => {
  const model = fake();
  const t = await start({ model, inference: { max_requests: 3, request_seconds: 90, active_seconds: 300 } });
  try {
    const id = await t.newRun({ narrative: { finance: true, executive: true }, consent: { model_inference: true } });
    await complete(t, id);
    assert.equal(model.seen.length, 3);
    assert.equal(t.db.prepare('SELECT COUNT(*) AS n FROM wf_inference').get().n, 3);
    assert.equal(JSON.parse((await t.artifact(id, 'exec_narrative.json')).text).fallback.code, 'inference_cap_reached');
  } finally { await t.stop(); }
});

test('tenant isolation, request validation and synthetic-only uploads', async () => {
  const t = await start();
  try {
    const id = await t.newRun();
    for (const p of [`/v1/workflow-runs/${id}`, `/v1/workflow-runs/${id}/audit`, `/v1/workflow-runs/${id}/artifacts/finance_report.json`]) assert.equal((await t.call('GET', p, undefined, 'b-req')).status, 404, p);
    assert.equal((await t.call('POST', `/v1/workflow-runs/${id}/cancel`, undefined, 'b-req')).status, 404);
    const srcA = await t.source();
    assert.equal((await t.call('POST', '/v1/workflow-runs', t.runBody(srcA), 'b-req')).status, 404, 'other tenant source');
    assert.equal((await t.call('POST', '/v1/workflow-runs', { ...t.runBody(srcA), tenant: 'tb' })).json.code, 'invalid_request', 'tenant cannot be supplied');
    const { number_format, ...noFormat } = t.runBody(srcA); void number_format;
    assert.equal((await t.call('POST', '/v1/workflow-runs', noFormat)).json.code, 'invalid_request');
    assert.equal((await t.call('POST', '/v1/workflow-runs', { ...t.runBody(srcA), narrative: { finance: true, executive: false } })).json.code, 'invalid_request', 'consent required');
    assert.equal((await t.call('POST', '/v1/workflow-runs', { ...t.runBody(srcA), amount_column: 'nope' })).json.code, 'unknown_column');
    assert.equal((await t.call('POST', '/v1/workflow-runs', t.runBody(srcA), 'a-view')).status, 403);
    assert.equal((await t.call('POST', '/v1/workflow-sources', { name: 'x.csv', format: 'csv', content: 'a,b\n1,2\n' })).json.code, 'synthetic_only');
    const up = await t.call('POST', '/v1/workflow-sources', { name: 'x.csv', format: 'csv', content: 'region,revenue\nA,1.5\n', synthetic: true });
    assert.equal(up.status, 201);
    const v1src = (await t.call('POST', '/v1/sources', { name: 's.csv', format: 'csv', content: 'region,revenue\nA,1\n' })).json.id;
    assert.equal((await t.call('POST', '/v1/workflow-runs', t.runBody(v1src))).json.code, 'raw_values_unavailable', 'v1 sources have no raw retention');
    const k = { 'idempotency-key': 'run-1' };
    const r1 = await t.call('POST', '/v1/workflow-runs', t.runBody(up.json.id, { amount_column: 'revenue', group_column: 'region' }), 'a-req', k);
    const r2 = await t.call('POST', '/v1/workflow-runs', t.runBody(up.json.id, { amount_column: 'revenue', group_column: 'region' }), 'a-req', k);
    assert.equal(r1.json.id, r2.json.id);
    assert.equal((await t.call('POST', '/v1/workflow-runs', t.runBody(up.json.id, { scale: 3 }), 'a-req', k)).status, 422);
    const r3 = await t.call('POST', '/v1/workflow-runs', t.runBody(up.json.id), 'a-req2', k);
    assert.notEqual(r3.json.id, r1.json.id, 'keys are scoped per principal');
    assert.equal((await t.call('GET', '/v1/whoami', undefined, null)).status, 401);
  } finally { await t.stop(); }
});

test('failed exact computation stops the run before any model call; raw divergence is detected', async () => {
  const model = fake();
  const t = await start({ model });
  try {
    const up = await t.call('POST', '/v1/workflow-sources', { name: 'x.csv', format: 'csv', content: 'region,revenue\nA,10.005\n', synthetic: true });
    const id = (await t.call('POST', '/v1/workflow-runs', t.runBody(up.json.id, { narrative: { finance: true, executive: true }, consent: { model_inference: true } }))).json.id;
    const r = await t.until(id, x => x.status === 'failed');
    assert.equal(r.error.code, 'scale_exceeded'); assert.deepEqual(r.error.detail, { lines: [2] });
    assert.ok(!JSON.stringify(r).includes('10.005'), 'cell values are not echoed');
    assert.equal(model.seen.length, 0);
    const s = await t.source();
    const forged = 'region,revenue,note\nJakarta,999,x\nBandung,50,x\nJakarta,25.5,x\nSurabaya,10,x\n';
    t.db.prepare('UPDATE source_raw SET text = ?, text_sha256 = ? WHERE source_id = ?').run(forged, sha256(forged), s);
    const id2 = (await t.call('POST', '/v1/workflow-runs', t.runBody(s))).json.id;
    assert.equal((await t.until(id2, x => x.status === 'failed')).error.code, 'raw_parse_divergence');
  } finally { await t.stop(); }
});

test('running-sum overflow fails the run (not queued) and releases the active-run slot', async () => {
  const t = await start();
  try {
    const big = '600000000000000000';
    const up = await t.call('POST', '/v1/workflow-sources', { name: 'x.csv', format: 'csv', content: `region,revenue\nA,${big}\nA,${big}\n`, synthetic: true });
    const body = { ...t.runBody(up.json.id), scale: 0 };
    const id = (await t.call('POST', '/v1/workflow-runs', body)).json.id;
    const r = await t.until(id, x => x.status === 'failed');
    assert.equal(r.error.code, 'amount_out_of_range'); assert.deepEqual(r.error.detail, { line: 3 });
    assert.ok(!JSON.stringify(r).includes(big));
    assert.equal(t.db.prepare("SELECT COUNT(*) AS n FROM wf_runs WHERE status IN ('queued','running','awaiting_approval')").get().n, 0);
  } finally { await t.stop(); }
});

test('restart: an interrupted model attempt is charged, not replayed, and falls back; the run continues', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'wf-restart-'));
  const file = join(dir, 's.sqlite');
  try {
    const model = fake({ finance: [hang] });
    const t1 = await start({ model, file });
    const id = await t1.newRun({ narrative: { finance: true, executive: false }, consent: { model_inference: true } });
    await t1.until(id, r => r.steps[1].status === 'running');
    await t1.stop();
    const model2 = fake();
    const t2 = await start({ model: model2, file });
    try {
      const r = await t2.atGate(id, 4);
      assert.equal(r.status, 'awaiting_approval');
      assert.equal(model2.seen.length, 0, 'not replayed');
      const NF = JSON.parse((await t2.artifact(id, 'finance_narrative.json')).text);
      assert.equal(NF.fallback.code, 'interrupted_by_restart');
      const att = r.budget.attempts.find(a => a.step_seq === 2);
      assert.equal(att.outcome, 'interrupted_by_restart'); assert.deepEqual(att.used, att.allowance);
      assert.ok(events(t2, id).includes('step.interrupted'));
    } finally { await t2.stop(); }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('recovery with inference disabled keeps interrupted_by_restart as the cause (Finance step), with zero model calls', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'wf-recover-fin-'));
  const file = join(dir, 's.sqlite');
  try {
    const t1 = await start({ model: fake({ finance: [hang] }), file });
    const id = await t1.newRun({ narrative: { finance: true, executive: false }, consent: { model_inference: true } });
    await t1.until(id, r => r.steps[1].status === 'running');
    await t1.stop();
    for (const inference of [{ max_requests: 0, request_seconds: 90, active_seconds: 300 }]) {
      const t2 = await start({ model: null, file, inference }); // no model configured AND inference disabled
      try {
        const r = await t2.atGate(id, 4);
        const NF = JSON.parse((await t2.artifact(id, 'finance_narrative.json')).text);
        assert.equal(NF.authored_by, 'service');
        assert.equal(NF.fallback.code, 'interrupted_by_restart', 'not model_not_configured / inference_disabled');
        assert.equal(NF.fallback.recovered_with_inference, 'disabled');
        assert.equal(t2.db.prepare('SELECT COUNT(*) AS n FROM wf_inference').get().n, 1, 'only the interrupted request; none added');
        assert.equal(r.budget.attempts.find(a => a.step_seq === 2).outcome, 'interrupted_by_restart');
      } finally { await t2.stop(); }
    }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('recovery of an interrupted Executive attempt (batch-2 shape): consumed release kept, labelled text, stops at the publish gate', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'wf-recover-exec-'));
  const file = join(dir, 's.sqlite');
  try {
    const t1 = await start({ model: fake({ executive: [hang] }), file });
    const id = await t1.newRun({ narrative: { finance: false, executive: true }, consent: { model_inference: true } });
    const r1 = await t1.atGate(id, 4);
    await t1.decide(t1.pendingApproval(r1, 4));
    await t1.until(id, r => r.steps[4].status === 'running');
    const release = (await t1.get(id)).approvals.find(a => a.gate === 4);
    assert.equal(release.status, 'consumed');
    await t1.stop(); // shutdown with the Executive request in flight
    const t2 = await start({ model: null, file, inference: { max_requests: 0, request_seconds: 90, active_seconds: 300 } });
    try {
      const r = await t2.atGate(id, 7);
      assert.equal(r.status, 'awaiting_approval'); assert.equal(r.steps[6].status, 'awaiting_approval');
      const NE = JSON.parse((await t2.artifact(id, 'exec_narrative.json')).text);
      assert.equal(NE.authored_by, 'service'); assert.equal(NE.fallback.code, 'interrupted_by_restart'); assert.equal(NE.fallback.recovered_with_inference, 'disabled');
      const rel = r.approvals.find(a => a.gate === 4);
      assert.equal(rel.id, release.id); assert.equal(rel.status, 'consumed'); assert.equal(rel.consumed_at, release.consumed_at, 'the release approval is preserved, not re-consumed');
      assert.equal(events(t2, id).filter(e => e === 'approval.consumed').length, 1);
      assert.ok(r.approvals.some(a => a.gate === 7 && a.status === 'requested'), 'publish approval requested, not decided');
      assert.equal(r.outbox.length, 0, 'nothing published');
      assert.equal(t2.db.prepare('SELECT COUNT(*) AS n FROM wf_inference').get().n, 1, 'zero model requests during recovery');
      assert.equal(r.budget.attempts.find(a => a.step_seq === 5).outcome, 'interrupted_by_restart');
      assert.match((await t2.artifact(id, 'executive_brief.html')).text, /Teks layanan \(deterministik\)/);
    } finally { await t2.stop(); }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('UI and compatibility: /app/ is served with a strict CSP and no credentials; v1 routes are unchanged', async () => {
  const t = await start();
  try {
    const ui = await t.call('GET', '/app/', undefined, null);
    assert.equal(ui.status, 200);
    assert.match(ui.text, /PROTOTIPE — DATA SINTETIS/);
    assert.match(ui.headers.get('content-security-policy'), /script-src 'self'/);
    assert.equal((await t.call('GET', '/app/app.js', undefined, null)).status, 200);
    assert.equal((await t.call('GET', '/app/../server.mjs', undefined, null)).status, 401, 'no path traversal; unknown paths need auth');
    assert.equal((await t.call('GET', '/healthz', undefined, null)).status, 200);
    assert.equal((await t.call('POST', '/v1/tasks', { source_id: 'x', task: 't', consent: { cloud_inference: true } })).status, 404, 'v1 task route still answers itself');
    assert.equal((await t.call('GET', '/v1/nope')).status, 404);
    const art = await t.artifact(await t.newRun().then(async id => { await t.atGate(id, 4); return id; }), 'finance_dashboard.html');
    assert.match(art.headers.get('content-security-policy'), /sandbox/);
  } finally { await t.stop(); }
});
