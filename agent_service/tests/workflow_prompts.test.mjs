// Prompt revision fixtures (finance_brief@1.1.0, exec_brief@1.1.0). Offline: the binder and the
// approval controls are unchanged; these tests pin prompt versions, check the prompt's own
// examples against the binder, replay the drafts observed in the 2026-11-29 local evaluation as
// regression fixtures, and prove that runs and approvals bind the revised prompt.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { PROMPTS, PROMPT_HISTORY, EXAMPLES, EXAMPLE_HISTORY, EXAMPLE_CLAIMS } from '../node/workflow/prompts.mjs';
import { bindNarrative } from '../node/workflow/binder.mjs';
import { tokenizeCsv } from '../node/workflow/csvraw.mjs';
import { computeFinance, EXEC_KINDS } from '../node/workflow/claims.mjs';
import { FIXTURES } from '../node/workflow/fixtures.mjs';
import { DEFINITION } from '../node/workflow/service.mjs';
import { createWorkflow } from '../node/workflow/service.mjs';
import { staticPrincipals } from '../node/workflow/principals.mjs';
import { openStore } from '../node/store.mjs';
import { createService } from '../node/server.mjs';
import { parseCSV } from '../../Landing Page Tantular/site/public/dashboard/core.mjs';

// Pinned digests: editing a prompt's text without a new version fails here.
const PINNED = {
  '1.0.0': { finance: 'a5001f9008ea85ce57bdfc15c9e324a9e8eade8d4f7efaf43b0e71ff5cc33cb9', executive: '8d813ed51c84cc82ea0ab94009cc2211b56b13427c1b395c3683653ee6e101f3' },
  '1.1.0': { finance: '275760c4b73a1f4abcf843c833b193993fec4a653a2543bb4c10d9dc24a6c5e0', executive: '864724180c51f144aa9f9cfef0c69d249999500b95431a5cb8e09f8759aa016f' },
  '1.2.0': { finance: 'dc489a2405cf816303fbbb6d7e54c313097fd144b9482f6315741cf37d3102e5', executive: '27dee12178ea097b03b13ea156bc18d93402a97ec539eb38fa8baa38f778f185' },
};
const ACTIVE = '1.2.0';

test('prompt versions are pinned by digest; the active version is 1.2.0 and the definition binds it', () => {
  for (const [v, pins] of Object.entries(PINNED)) for (const k of ['finance', 'executive']) {
    const p = PROMPT_HISTORY[v][k];
    assert.equal(p.sha256, pins[k], `${v} ${k}`);
    assert.equal(createHash('sha256').update(p.text, 'utf8').digest('hex'), pins[k]);
  }
  assert.equal(PROMPTS.finance.template, `finance_brief@${ACTIVE}`);
  assert.equal(PROMPTS.executive.template, `exec_brief@${ACTIVE}`);
  assert.equal(DEFINITION.version, '1.2.0');
  assert.deepEqual(DEFINITION.prompts, { finance: { template: `finance_brief@${ACTIVE}`, sha256: PINNED[ACTIVE].finance }, executive: { template: `exec_brief@${ACTIVE}`, sha256: PINNED[ACTIVE].executive } });
});

test('1.1.0 and 1.2.0 say the service supplies every value and require type-appropriate placeholders', () => {
  for (const v of ['1.1.0', '1.2.0']) for (const k of ['finance', 'executive']) {
    const t = PROMPT_HISTORY[v][k].text, EXAMPLES = EXAMPLE_HISTORY[v];
    for (const phrase of ['periode dan tahunnya', 'nominal', 'persentase', 'jumlah baris', 'kata peringkat', 'JANGAN menulis periode, bulan, tahun',
      'Klaim pendapatan (total_sum, group_sum) BUKAN periode', 'Klaim pangsa (group_share) BUKAN peringkat', 'kutip klaim group_rank',
      'Peringkat bersama (seri)', 'Jangan membandingkan dengan periode lain', 'jangan mengutip C91–C96']) assert.ok(t.includes(phrase), `${k}: ${phrase}`);
    for (const kind of ['total_sum', 'group_sum', 'group_share', 'group_rank']) assert.ok(t.includes(`- ${kind}:`), `${k}: ${kind}`);
    for (const v of EXAMPLES.valid) assert.ok(t.includes(v), `${k} valid example`);
    for (const e of EXAMPLES.invalid) assert.ok(t.includes(e.text) && t.includes(e.why), `${k} invalid example`);
  }
  assert.ok(PROMPTS.finance.text.includes('- row_count, missing_count:'));
  assert.ok(!PROMPTS.executive.text.includes('row_count'), 'Executive prompt lists only the released claim kinds');
});

test('1.2.0 keeps rank wording inside placeholders and limits each superlative sentence to one group', () => {
  const added = ['Jangan pernah menulis sendiri "peringkat N dari M"', 'hanya boleh menyebut SATU kelompok dan harus mengutip klaim group_rank kelompok itu',
    'Medan memimpin dengan [[C92]] dan menempati peringkat 1 dari 2 [[C94]].', 'Medan memimpin [[C92]] [[C94]], diikuti Makassar [[C95]] [[C96]].', 'Medan memimpin [[C92]] [[C94]]. Makassar mencatat [[C95]] [[C96]].'];
  for (const k of ['finance', 'executive']) {
    for (const phrase of added) {
      assert.ok(PROMPT_HISTORY['1.2.0'][k].text.includes(phrase), `1.2.0 ${k}: ${phrase}`);
      assert.ok(!PROMPT_HISTORY['1.1.0'][k].text.includes(phrase), `1.1.0 ${k} is unchanged`);
    }
    assert.ok(PROMPT_HISTORY['1.2.0'][k].text.startsWith(`TUGAS (${k === 'finance' ? 'finance' : 'exec'}_brief@1.2.0)`));
  }
});

test('prompt examples (1.1.0 and 1.2.0) agree with the unchanged binder; the semantic-only example documents the limitation', () => {
  for (const EXAMPLES of Object.values(EXAMPLE_HISTORY)) {
  for (const v of EXAMPLES.valid) assert.equal(bindNarrative(v, EXAMPLE_CLAIMS).ok, true, v);
  for (const e of EXAMPLES.invalid) {
    const b = bindNarrative(e.text, EXAMPLE_CLAIMS);
    assert.equal(b.ok ? 'ok' : b.code, e.binder, e.text);
    if (e.semantic_only) assert.equal(b.ok, true, 'a revenue claim used as a period is not detected by the binder: only the human gate catches it');
  }
  }
  const ids = new Set(EXAMPLE_CLAIMS.map(c => c.claim_id));
  assert.ok([...ids].every(id => Number(id.slice(1)) > 63), 'example ids cannot collide with real claims (≤20 groups → ≤C63)');
});

const claimsFor = (fixtureId, projection) => {
  const f = FIXTURES.find(x => x.id === fixtureId);
  const claims = computeFinance(tokenizeCsv(f.csv), f.suggested, parseCSV(f.csv)).claims;
  return projection === 'exec_projection' ? claims.filter(c => EXEC_KINDS.includes(c.kind)) : claims;
};
const observed = JSON.parse(readFileSync(new URL('./fixtures/observed_drafts_2026-11-29.json', import.meta.url), 'utf8'));
const observed110 = JSON.parse(readFileSync(new URL('./fixtures/observed_drafts_2026-11-29_prompt-1.1.0.json', import.meta.url), 'utf8'));
for (const d of [...observed.drafts, ...observed110.drafts]) test(`regression: observed ${d.fixture} ${d.narrative} draft (${d.prompt}) is rejected as ${d.expected_first}`, () => {
  const claims = claimsFor(d.fixture, d.claims_from);
  const b = bindNarrative(d.draft, claims);
  assert.equal(b.ok, false); assert.equal(b.code, d.expected_first);
  for (const s of d.expected_per_sentence) { const r = bindNarrative(s.sentence, claims); assert.equal(r.ok ? 'ok' : r.code, s.result, s.sentence); }
});

for (const a of observed110.analysis_only) test(`analysis only (not model output): ${a.edit} → still ${a.expected}`, () => {
  assert.match(a.label, /ANALYSIS ONLY/);
  const r = bindNarrative(a.text, claimsFor('penjualan-baseline', 'finance_report'));
  assert.equal(r.ok ? 'ok' : r.code, a.expected, a.why);
});

test('documented limitation: a superlative applies to every group named in its sentence (comparison checking unchanged)', () => {
  const claims = claimsFor('penjualan-baseline', 'finance_report'); // C03 Jakarta sum, C09 Jakarta rank 1, C02 Bandung sum, C08 Bandung rank 2
  assert.equal(bindNarrative('Jakarta memimpin [[C03]] [[C09]], diikuti Bandung [[C02]] [[C08]].', claims).code, 'rank_position_mismatch', 'correct prose, rejected: fail-closed false positive');
  assert.equal(bindNarrative('Jakarta memimpin [[C03]] [[C09]]. Bandung mencatat [[C02]] [[C08]].', claims).ok, true, 'the 1.2.0 one-group-per-superlative form passes');
});

test('regression: the observed revenue-claim-as-period sentence passes the binder when nothing else is wrong (limitation)', () => {
  const claims = claimsFor('desimal-sepuluh-sen', 'exec_projection');
  assert.equal(bindNarrative('Total klaim yang diverifikasi untuk periode [[C01]] tersebar di wilayah Bogor dan Depok [[C02]] [[C03]].', claims).ok, true,
    'prompt 1.1.0 forbids it; the binder cannot tell — approval review remains the control');
});

// ---- binding through runs and approvals, and cumulative accounting ---------------------------
const sha = s => createHash('sha256').update(s).digest();
const KEYS = { req: 'k-req-000000001', appr: 'k-appr-00000001' };
const CLIENTS = [{ id: 'req', digest: sha(KEYS.req) }, { id: 'appr', digest: sha(KEYS.appr) }];
const tc = (id, name, args) => ({ id, type: 'function', function: { name, arguments: JSON.stringify(args) } });
async function start(file, { model, max_requests }) {
  const store = openStore(file);
  const wf = createWorkflow({ dbFile: file, model, principals: staticPrincipals([{ id: 'req', tenant: 't', roles: ['requester', 'viewer'] }, { id: 'appr', tenant: 't', roles: ['approver', 'viewer'] }]),
    modelProfile: { model: 'fake/scripted', reasoning_effort: null, endpoint_host: '127.0.0.1' }, inference: { max_requests, request_seconds: 90, active_seconds: 300 } });
  const svc = createService({ store, clients: CLIENTS, limits: { requestsPerMinute: 1e6 }, log: () => {}, extension: wf });
  await new Promise(r => svc.server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${svc.server.address().port}`;
  const call = async (m, p, b, who = 'req') => { const res = await fetch(base + p, { method: m, headers: { authorization: `Bearer ${KEYS[who]}`, 'content-type': 'application/json' }, body: b && JSON.stringify(b) }); const t = await res.text(); try { return JSON.parse(t); } catch { return t; } };
  const until = async (id, pred) => { for (let i = 0; i < 400; i++) { const r = await call('GET', `/v1/workflow-runs/${id}`); if (pred(r)) return r; await new Promise(x => setTimeout(x, 15)); } throw new Error('timeout'); };
  const run = async () => {
    const src = await call('POST', '/v1/workflow-sources', { fixture_id: 'penjualan-baseline' });
    const f = FIXTURES[0].suggested;
    const r = await call('POST', '/v1/workflow-runs', { source_id: src.id, ...f, narrative: { finance: true, executive: true }, consent: { model_inference: true } });
    return until(r.id, x => x.steps[3].status === 'awaiting_approval' || x.status === 'failed');
  };
  return { wf, call, until, run, stop: async () => { await svc.close(); store.close(); } };
}

test('runs and approvals bind the revised prompt; inference accounting is cumulative across restarts', async () => {
  const seen = [];
  const model = async a => { seen.push(structuredClone(a.messages)); return a.messages.some(m => m.role === 'tool') ? { role: 'assistant', content: 'Total pendapatan [[C01]].' } : { role: 'assistant', content: '', tool_calls: [tc('c1', 'data_context_extractor', {})] }; };
  const dir = mkdtempSync(join(tmpdir(), 'wf-prompts-'));
  const file = join(dir, 's.sqlite');
  try {
    let t = await start(file, { model, max_requests: 12 });
    const r = await t.run();
    assert.equal(seen[0].find(m => m.role === 'user').content, PROMPTS.finance.text, `the model received finance_brief@${ACTIVE} verbatim`);
    const gate4 = r.approvals.find(a => a.gate === 4);
    assert.deepEqual(gate4.payload.model_task, { template: `exec_brief@${ACTIVE}`, sha256: PINNED[ACTIVE].executive }, 'the release approval names the Executive prompt it authorizes');
    assert.equal(gate4.payload.workflow.version, '1.2.0');
    const NF = await t.call('GET', `/v1/workflow-runs/${r.id}/artifacts/finance_narrative.json`);
    assert.deepEqual(NF.prompt, { template: `finance_brief@${ACTIVE}`, sha256: PINNED[ACTIVE].finance });
    assert.equal(NF.authored_by, 'model');
    await t.call('POST', `/v1/approvals/${gate4.id}/decision`, { decision: 'approve', payload_sha256: gate4.payload_sha256 }, 'appr');
    const r2 = await t.until(r.id, x => x.steps[6].status === 'awaiting_approval' || x.status === 'failed');
    const NE = await t.call('GET', `/v1/workflow-runs/${r.id}/artifacts/exec_narrative.json`);
    assert.deepEqual(NE.prompt, { template: `exec_brief@${ACTIVE}`, sha256: PINNED[ACTIVE].executive });
    assert.equal(r2.budget.attempts.find(a => a.step_seq === 5).model_input_sha256, gate4.payload.model_input_sha256);
    assert.deepEqual(t.wf.inferenceUsage().requests, 4);
    await t.stop();

    // Restart on the same state: the earlier 4 requests still count. A cap of 5 leaves exactly 1.
    t = await start(file, { model, max_requests: 5 });
    assert.equal(t.wf.inferenceUsage().requests, 4, 'not reset by a restart');
    const before = seen.length;
    const r3 = await t.run();
    assert.equal(seen.length - before, 1, 'only the remaining request was allowed');
    const NF3 = await t.call('GET', `/v1/workflow-runs/${r3.id}/artifacts/finance_narrative.json`);
    assert.equal(NF3.fallback.code, 'inference_cap_reached');
    assert.equal(t.wf.inferenceUsage().requests, 5);
    await t.stop();
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
