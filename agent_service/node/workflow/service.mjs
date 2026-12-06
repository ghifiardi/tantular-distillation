// Finance → Executive workflow (finance_exec.revenue_brief@1.2.0) as an additive extension of the
// v1 task API. New routes only; v1 routes, the seven model tools and engine.mjs are unchanged.
//
// Steps: 1 compute_finance → 2 finance_narrative → 3 build_exec_input → 4 gate_release_to_exec
//        → 5 exec_narrative → 6 render_brief → 7 gate_publish_internal (publishes to a local outbox)
import { randomUUID, createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { runTask } from '../engine.mjs';
import { ingest, InputError } from '../sources.mjs';
import { selectTools, loadInstructions } from '../instructions.mjs';
import { TOOLS } from '../../../Landing Page Tantular/site/public/dashboard/core.mjs';
import { canonical, digest, sha256 } from './canonical.mjs';
import { NUMBER_FORMATS } from './money.mjs';
import { tokenizeCsv, checkAgainstDataset, RawError } from './csvraw.mjs';
import { computeFinance, claimsDataset, claimsContext, StepError, EXEC_KINDS, validDate } from './claims.mjs';
import { bindNarrative, serviceTemplate, LIMITATION, BINDER_VERSION } from './binder.mjs';
import { renderFinanceDashboard, renderExecutiveBrief } from './render.mjs';
import { openWorkflowStore, Conflict } from './wfstore.mjs';
import { FIXTURES } from './fixtures.mjs';
import { PROMPTS } from './prompts.mjs';
import { latestSlot, nextSlot, windowBound } from './schedules.mjs';

export const STEPS = Object.freeze([
  { seq: 1, name: 'compute_finance', kind: 'deterministic' },
  { seq: 2, name: 'finance_narrative', kind: 'model' },
  { seq: 3, name: 'build_exec_input', kind: 'deterministic' },
  { seq: 4, name: 'gate_release_to_exec', kind: 'gate', action: 'release_to_executive' },
  { seq: 5, name: 'exec_narrative', kind: 'model' },
  { seq: 6, name: 'render_brief', kind: 'deterministic' },
  { seq: 7, name: 'gate_publish_internal', kind: 'gate', action: 'publish_internal' },
]);
// Per-step execution ceilings (engine caps: steps ≤ 10, tool calls ≤ 20, timeout ≤ 300 s).
export const STEP_CEILINGS = Object.freeze({ finance_narrative: { model_calls: 3, tool_calls: 4, seconds: 90 }, exec_narrative: { model_calls: 3, tool_calls: 4, seconds: 90 } });
export const DEFINITION = Object.freeze({
  // 1.1.0: narrative prompts revised. 1.2.0: prompts revised again (rank wording, one group per superlative);
  // cap-limited aborts now distinguish the cumulative cap from the per-request limit. Binder and approvals unchanged.
  id: 'finance_exec.revenue_brief', version: '1.2.0', steps: STEPS, step_ceilings: STEP_CEILINGS, binder: BINDER_VERSION,
  prompts: { finance: { template: PROMPTS.finance.template, sha256: PROMPTS.finance.sha256 }, executive: { template: PROMPTS.executive.template, sha256: PROMPTS.executive.sha256 } },
  policy: { external_distribution: 'simulated_outbox_only', financial_transactions: 'prohibited', raw_rows_to_model: 'prohibited', model_authored_numbers: 'prohibited', separation_of_duties: 'required' },
});
export const DEFINITION_SHA = digest(DEFINITION);
const TERMINAL = ['succeeded', 'failed', 'cancelled'];
const ENVELOPE_DEFAULT = { model_calls: 6, tool_calls: 8, seconds: 180 };
const ENVELOPE_MAX = { model_calls: 12, tool_calls: 20, seconds: 300 };
const ENGINE_SHA = createHash('sha256').update(readFileSync(fileURLToPath(new URL('../engine.mjs', import.meta.url)))).digest('hex');
const UI_DIR = fileURLToPath(new URL('./ui/', import.meta.url));
const UI_FILES = { '/app/': ['index.html', 'text/html; charset=utf-8'], '/app/app.js': ['app.js', 'text/javascript; charset=utf-8'], '/app/app.css': ['app.css', 'text/css; charset=utf-8'] };
const UI_CSP = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/** Narrative tasks: the versioned prompts (prompts.mjs). Their template id and digest are part of MI. */
export const TASKS = PROMPTS;

class Refusal extends Error { constructor(code, message) { super(message); this.code = code; } }
const err = (code, message) => Object.assign(new Error(message), { code });

/**
 * @param {object} o
 * @param {string} o.dbFile          same SQLite file as the v1 store (opened after it)
 * @param {{get(id):{id,tenant,roles}}} o.principals
 * @param {Function|null} o.model    OpenAI-style adapter (createModel) or a scripted fake
 * @param {object|null} o.modelProfile {model, reasoning_effort, endpoint_host}: part of the model-input identity
 * @param {object} o.inference       {max_requests, request_seconds, active_seconds}: hard service-wide caps
 */
export function createWorkflow({ dbFile, principals, model = null, modelProfile = null, inference = { max_requests: 0, request_seconds: 90, active_seconds: 300 },
  maxModelAttempts = 1, clock = () => Date.now(), faults = () => {}, log = () => {}, limits = {},
  schedules = [], schedulerTickMs = 30_000, events = () => {} }) {
  const L = { activeRunsPerTenant: 3, sourcesPerClient: 20, approvalTtlMax: 1800, ...limits };
  const S = openWorkflowStore(dbFile, { faults });
  const { q, tx, must } = S;
  const nowIso = () => new Date(clock()).toISOString();
  const P = id => principals.get(id);
  const busy = new Set(), again = new Set(), controllers = new Map(), inflight = new Set();
  let closed = false, inferenceChain = Promise.resolve();

  const audit = (tenant, runId, principal, event, detail = null) =>
    q('INSERT INTO wf_audit (at, tenant, run_id, principal, event, detail) VALUES (?,?,?,?,?,?)').run(nowIso(), tenant, runId, principal, event, detail === null ? null : String(detail).slice(0, 500));

  // ---- reads ------------------------------------------------------------------------------
  const parseRun = r => r && { ...r, inputs: JSON.parse(r.inputs_json), envelope: JSON.parse(r.envelope_json), ceilings: JSON.parse(r.ceilings_json), error: r.error_json ? JSON.parse(r.error_json) : null };
  const runById = id => parseRun(q('SELECT * FROM wf_runs WHERE id = ?').get(id));
  const runFor = (tenant, id) => parseRun(q('SELECT * FROM wf_runs WHERE id = ? AND tenant = ?').get(id, tenant));
  const steps = id => q('SELECT * FROM wf_steps WHERE run_id = ? ORDER BY seq').all(id);
  const current = (runId, name) => q('SELECT * FROM wf_artifacts WHERE run_id = ? AND name = ? AND superseded_at IS NULL').get(runId, name);
  const approvalFor = (runId, gate) => q("SELECT * FROM wf_approvals WHERE run_id = ? AND gate_seq = ? AND status != 'void' ORDER BY requested_at DESC, rowid DESC LIMIT 1").get(runId, gate);
  /** Consumer check: tenant, stored digest and body digest must agree, or nothing downstream runs. */
  function verified(run, name) {
    const a = current(run.id, name);
    if (!a || a.tenant !== run.tenant || sha256(a.body) !== a.sha256) throw new Refusal('handoff_integrity', `Artifact ${name} is missing or does not match its digest.`);
    return a;
  }
  function budget(run) {
    const rows = q('SELECT * FROM wf_budget WHERE run_id = ? ORDER BY step_seq, attempt').all(run.id).map(r => ({ ...r, ceiling: JSON.parse(r.ceiling_json), allowance: JSON.parse(r.allowance_json), used: r.used_json ? JSON.parse(r.used_json) : null }));
    const spent = { model_calls: 0, tool_calls: 0, seconds: 0 };
    for (const r of rows) for (const k of Object.keys(spent)) spent[k] += (r.used ?? r.allowance)[k]; // unsettled reservations count in full
    const remaining = Object.fromEntries(Object.keys(spent).map(k => [k, Math.max(0, run.envelope[k] - spent[k])]));
    return { envelope: run.envelope, spent, remaining, attempts: rows.map(r => ({ step_seq: r.step_seq, attempt: r.attempt, ceiling: r.ceiling, allowance: r.allowance, used: r.used, outcome: r.outcome, model_input_sha256: r.model_input_sha256, reserved_at: r.reserved_at, settled_at: r.settled_at })) };
  }

  // ---- model input identity ------------------------------------------------------------------
  /** Stable identity of what a model step sees. Budgets are deliberately NOT part of it. */
  async function modelInput(dataset, context, task) {
    const names = selectTools({ dashboard: false, hasContext: true });
    const schemas = TOOLS.filter(t => names.includes(t.function.name)).map(t => { const c = structuredClone(t); delete c.function.parameters.properties.csv; return c; });
    const { loaded } = await loadInstructions(names);
    const components = { schema: 'tantular.model_input/1', dataset_sha256: digest(dataset), context_sha256: sha256(context), task_template: task.template, task_sha256: sha256(task.text),
      tool_names: names, tool_schemas_sha256: digest(schemas), instructions: loaded.map(({ tool, sha256: s }) => ({ tool, sha256: s })), engine_sha256: ENGINE_SHA, model_profile: modelProfile };
    return { sha256: digest(components), components };
  }

  // ---- inference guard: service-wide caps enforced outside the adapter ------------------------
  function guarded(run, seq, attempt, counter, attemptSignal) {
    return async ({ messages, tools, signal }) => {
      let release; const turn = new Promise(r => { release = r; });
      const prior = inferenceChain; inferenceChain = prior.then(() => turn);
      await prior; // sequential: one hosted request at a time across all runs
      let rowSeq = null; const t0 = Date.now();
      try {
        signal.throwIfAborted();
        const limit = tx(() => {
          const n = q('SELECT COUNT(*) AS n FROM wf_inference').get().n;
          if (n >= inference.max_requests) throw err('inference_cap_reached', `The service inference cap (${inference.max_requests} requests) is reached.`);
          const used = q('SELECT COALESCE(SUM(elapsed_ms),0) AS ms FROM wf_inference').get().ms;
          const left = inference.active_seconds * 1000 - used;
          if (left <= 0) throw err('inference_time_cap_reached', `The service inference time cap (${inference.active_seconds} s) is reached.`);
          rowSeq = Number(q('INSERT INTO wf_inference (run_id, step_seq, attempt, started_at) VALUES (?,?,?,?)').run(run.id, seq, attempt, nowIso()).lastInsertRowid);
          // Which limit binds this request: the per-request limit, or what is left of the cumulative cap.
          return { ms: Math.min(inference.request_seconds * 1000, left), cumulative: left <= inference.request_seconds * 1000 };
        });
        counter.calls++;
        if (counter.calls === 1) counter.tools_sha256 = digest(tools);
        const timeout = AbortSignal.timeout(limit.ms);
        try { return await model({ messages, tools, signal: AbortSignal.any([signal, timeout]) }); }
        catch (e) {
          if (attemptSignal.aborted) throw attemptSignal.reason; // cancellation, attempt timeout or shutdown: unchanged
          if (timeout.aborted) throw limit.cumulative
            ? err('inference_time_cap_reached', `The cumulative inference time cap (${inference.active_seconds} s) was reached during this request.`)
            : err('inference_request_timeout', `The inference request exceeded its ${inference.request_seconds} s limit.`);
          throw e;
        }
      } catch (e) { counter.last_code = e?.code ?? 'error'; throw e; }
      finally {
        if (rowSeq !== null) q('UPDATE wf_inference SET finished_at = ?, elapsed_ms = ?, outcome = ? WHERE seq = ?').run(nowIso(), Date.now() - t0, counter.last_code ? `error:${counter.last_code}` : 'ok', rowSeq);
        counter.last_code = undefined;
        release();
      }
    };
  }

  // ---- run driver ----------------------------------------------------------------------------
  function kick(id) {
    if (closed) return;
    const p = advance(id).catch(e => log('workflow error', id, e?.code ?? e?.name, e?.message)).finally(() => inflight.delete(p));
    inflight.add(p);
  }
  async function advance(id) {
    if (busy.has(id)) { again.add(id); return; }
    busy.add(id);
    try { do { again.delete(id); while (!closed && await stepOnce(id)); } while (again.has(id) && !closed); }
    finally { busy.delete(id); }
  }
  async function stepOnce(id) {
    const run = runById(id);
    if (!run || TERMINAL.includes(run.status)) return false;
    const step = q("SELECT * FROM wf_steps WHERE run_id = ? AND status IN ('pending','running','awaiting_approval') ORDER BY seq LIMIT 1").get(id);
    if (!step || step.status === 'running') return false;
    const def = STEPS[step.seq - 1];
    faults(`before_step_${step.seq}`); // test hook, outside any transaction
    try {
      if (step.status === 'awaiting_approval') return resolveGate(run, step, def);
      if (def.kind === 'gate') return await openGate(run, step, def);
      if (def.kind === 'deterministic') return await runDeterministic(run, step, def);
      await runModelStep(run, step, def);
      return true;
    } catch (e) {
      if (e instanceof Conflict) { log('conditional update did not apply', id, e.message); return false; } // never spin: the next kick re-reads state
      if (e instanceof Refusal || e instanceof StepError || e instanceof RawError) { failRun(run, step, { code: e.code, message: e.message, ...(e.detail ? { detail: e.detail } : {}) }); return false; }
      throw e;
    }
  }
  function failRun(run, step, error) {
    try {
      tx(() => {
        must(q("UPDATE wf_steps SET status = 'failed', error_json = ?, finished_at = ? WHERE run_id = ? AND seq = ? AND status IN ('pending','running','awaiting_approval')").run(JSON.stringify(error), nowIso(), run.id, step.seq), 'step fail');
        must(q("UPDATE wf_runs SET status = 'failed', error_json = ?, updated_at = ? WHERE id = ? AND status NOT IN ('succeeded','failed','cancelled')").run(JSON.stringify({ step: step.seq, ...error }), nowIso(), run.id), 'run fail');
        q("UPDATE wf_approvals SET status = 'void', voided_at = ? WHERE run_id = ? AND status IN ('requested','approved')").run(nowIso(), run.id);
        audit(run.tenant, run.id, null, 'run.failed', `step=${step.seq} code=${error.code}`);
      });
    } catch (e) { if (!(e instanceof Conflict)) throw e; }
  }
  const insertArtifact = (run, seq, attempt, name, mediaType, body) =>
    q('INSERT INTO wf_artifacts (run_id, tenant, name, step_seq, attempt, media_type, body, sha256, created_at) VALUES (?,?,?,?,?,?,?,?,?)').run(run.id, run.tenant, name, seq, attempt, mediaType, body, sha256(body), nowIso());
  const stepDone = (run, seq, from) => must(q(`UPDATE wf_steps SET status = 'succeeded', finished_at = ? WHERE run_id = ? AND seq = ? AND status = ? AND (SELECT cancel_requested_at FROM wf_runs WHERE id = ?) IS NULL`).run(nowIso(), run.id, seq, from, run.id), `step ${seq} done`);
  const touchRun = (run, extra = '') => q(`UPDATE wf_runs SET status = 'running', updated_at = ?${extra} WHERE id = ? AND status IN ('queued','running','awaiting_approval')`).run(nowIso(), run.id);

  // ---- deterministic steps (T2) ----------------------------------------------------------------
  async function runDeterministic(run, step, def) {
    const out = await DET[def.name](run);           // computed outside any transaction
    tx(() => {
      for (const a of out.artifacts) insertArtifact(run, step.seq, 1, a.name, a.media_type, a.body);
      faults('T2.after_artifacts');
      stepDone(run, step.seq, 'pending');
      touchRun(run, out.deliverable ? `, deliverable_status = '${out.deliverable}'` : '');
      audit(run.tenant, run.id, null, 'step.succeeded', `${def.name} ${out.artifacts.map(a => `${a.name}=${sha256(a.body).slice(0, 12)}`).join(' ')}`);
    });
    return true;
  }
  const DET = {
    async compute_finance(run) {
      const raw = q('SELECT * FROM source_raw WHERE source_id = ? AND tenant = ?').get(run.source_id, run.tenant);
      if (!raw) throw new Refusal('raw_values_unavailable', 'The source has no retained raw text; re-upload it through the workflow source route.');
      if (sha256(raw.text) !== raw.text_sha256) throw new Refusal('handoff_integrity', 'Retained raw source does not match its digest.');
      const src = q('SELECT * FROM sources WHERE id = ?').get(run.source_id);
      const dataset = JSON.parse(src.dataset);
      const tok = tokenizeCsv(raw.text);
      checkAgainstDataset(tok, dataset);
      const f = computeFinance(tok, run.inputs, dataset);
      const report = { schema: 'tantular.finance_report/1', run_id: run.id, tenant: run.tenant, workflow: { id: DEFINITION.id, version: DEFINITION.version, definition_sha256: DEFINITION_SHA },
        source: { id: src.id, name: src.name, format: 'csv', raw_sha256: raw.text_sha256, rows: tok.records.length, synthetic: !!raw.synthetic }, inputs: run.inputs,
        results: { total: f.claims[0].claim_id, groups: f.groups.map(g => ({ group: g, claims: f.claims.filter(c => c.group === g).map(c => c.claim_id) })) },
        claims: f.claims,
        reconciliation: { sum_of_groups_equals_total: f.groups.length > 0, row_accounting: f.accounting, status: 'ok' },
        diagnostics: { float_crosscheck: f.float_crosscheck, warnings: f.warnings },
        verification: { status: 'verified', checks: ['raw_digest', 'tokenizer_agrees_with_stored_dataset', 'grammar_' + run.inputs.number_format, 'scale_exact', 'bounds', 'row_accounting', 'groups_sum_to_total'] } };
      const body = canonical(report);
      return { deliverable: 'verified', artifacts: [
        { name: 'finance_report.json', media_type: 'application/json', body },
        { name: 'finance_dashboard.html', media_type: 'text/html; charset=utf-8', body: renderFinanceDashboard({ report, sha: sha256(body) }) }] };
    },
    async build_exec_input(run) {
      const a = verified(run, 'finance_report.json');
      const report = JSON.parse(a.body);
      const claims = report.claims.filter(c => EXEC_KINDS.includes(c.kind));
      const input = { schema: 'tantular.exec_input/1', parent: { name: 'finance_report.json', sha256: a.sha256 }, projection: 'exec_projection@1.0.0', claims,
        excluded: ['source', 'diagnostics', 'row_count', 'missing_count', 'inputs.amount source rows'] };
      return { artifacts: [{ name: 'exec_input.json', media_type: 'application/json', body: canonical(input) }] };
    },
    async render_brief(run) {
      const b = verified(run, 'exec_input.json');
      postGateCheck(run, b);
      const ne = verified(run, 'exec_narrative.json');
      const release = approvalFor(run.id, 4);
      const html = renderExecutiveBrief({ run, input: JSON.parse(b.body), inputSha: b.sha256, narrative: JSON.parse(ne.body), release });
      const outbox = { schema: 'tantular.outbox/1', channel: 'simulated:internal', run_id: run.id, subject: `Ringkasan eksekutif — ${run.inputs.period.label}`, body_artifact: 'executive_brief.html', body_media_type: 'text/html', body_sha256: sha256(html) };
      return { artifacts: [{ name: 'executive_brief.html', media_type: 'text/html; charset=utf-8', body: html }, { name: 'outbox_payload.json', media_type: 'application/json', body: canonical(outbox) }] };
    },
  };

  /** Post-gate consumer check (§6.4): consumed + binding matches + decider not revoked. Expiry is NOT rechecked. */
  function postGateCheck(run, artifact) {
    const ap = q("SELECT * FROM wf_approvals WHERE run_id = ? AND gate_seq = 4 AND status = 'consumed'").get(run.id);
    if (!ap || ap.consumed_by_step !== 4) throw new Refusal('approval_required', 'The release approval has not been consumed.');
    const payload = JSON.parse(ap.payload_json);
    const auth = artifact.authorization_json ? JSON.parse(artifact.authorization_json) : null;
    if (!auth || auth.approval_id !== ap.id || payload.bindings[artifact.name] !== artifact.sha256) throw new Refusal('handoff_integrity', `${artifact.name} is not authorized by the consumed release approval.`);
    const d = P(ap.decided_by);
    if (!d || d.tenant !== run.tenant || !d.roles.includes('approver')) throw new Refusal('approval_revoked', 'The release approver no longer holds the approver role.');
    return { ap, payload };
  }

  // ---- model steps (T3, T4a, T4b) --------------------------------------------------------------
  async function runModelStep(run, step, def) {
    const which = def.name === 'finance_narrative' ? 'finance' : 'executive';
    const task = TASKS[which];
    const claimsName = which === 'finance' ? 'finance_report.json' : 'exec_input.json';
    const ca = verified(run, claimsName);
    let gate = null;
    if (which === 'executive') gate = postGateCheck(run, ca); // throws → run fails, no model call
    const claims = JSON.parse(ca.body).claims;
    let fallback = null, mi = null, dataset = null, context = null, allowance = null, ceiling = null;
    // An interrupted attempt keeps its ORIGINAL cause, whatever the configuration at recovery time
    // (a recovery with inference disabled must not relabel it model_not_configured/inference_disabled).
    const inferenceNow = model && inference.max_requests > 0 ? 'enabled' : 'disabled';
    if (step.fallback_reason) fallback = { code: step.fallback_reason, message: 'The model attempt was interrupted by a service stop and was not replayed.', recovered_with_inference: inferenceNow };
    else if (!run.inputs.narrative[which]) fallback = { code: 'narrative_disabled' };
    else if (!model) fallback = { code: 'model_not_configured' };
    else if (inference.max_requests <= 0) fallback = { code: 'inference_disabled' };
    if (!fallback) { try { context = claimsContext(claims); } catch (e) { if (!(e instanceof StepError)) throw e; fallback = { code: e.code }; } }
    if (!fallback) {
      dataset = claimsDataset(claims, claimsName, ca.sha256, run.created_at);
      mi = await modelInput(dataset, context, task);
      if (which === 'executive' && mi.sha256 !== gate.payload.model_input_sha256) throw new Refusal('handoff_integrity', 'The Executive model input does not match the approved model-input digest.');
      ceiling = which === 'finance' ? run.ceilings.finance_narrative : gate.payload.execution_ceilings?.exec_narrative;
      if (!ceiling) fallback = { code: 'no_execution_ceiling' };
    }
    if (!fallback) {
      const rem = budget(run).remaining;
      const req = step.requested_allowance_json ? JSON.parse(step.requested_allowance_json) : {};
      allowance = Object.fromEntries(Object.keys(ceiling).map(k => [k, Math.min(ceiling[k], rem[k], req[k] ?? Infinity)]));
      if (Object.keys(ceiling).some(k => allowance[k] > ceiling[k])) throw new Error('allowance exceeds ceiling'); // invariant
      if (allowance.model_calls < 1 || allowance.tool_calls < 1 || allowance.seconds < 5) fallback = { code: 'run_budget_exhausted' };
    }
    if (fallback) return commitNarrative(run, step, which, { claims, claimsArtifact: ca, fallback, mi, attempt: step.attempt });

    const attempt = step.attempt + 1;
    tx(() => {
      must(q(`UPDATE wf_steps SET status = 'running', attempt = ?, started_at = ?, requested_allowance_json = NULL WHERE run_id = ? AND seq = ? AND status = 'pending' AND (SELECT cancel_requested_at FROM wf_runs WHERE id = ?) IS NULL`).run(attempt, nowIso(), run.id, step.seq, run.id), 'model start');
      q('INSERT INTO wf_budget (run_id, step_seq, attempt, ceiling_json, allowance_json, model_input_sha256, reserved_at) VALUES (?,?,?,?,?,?,?)').run(run.id, step.seq, attempt, JSON.stringify(ceiling), JSON.stringify(allowance), mi.sha256, nowIso());
      touchRun(run);
      audit(run.tenant, run.id, null, 'model.attempt.started', `${def.name} attempt=${attempt} mi=${mi.sha256.slice(0, 12)} allowance=${JSON.stringify(allowance)}`);
    });
    const controller = new AbortController();
    controllers.set(run.id, controller);
    const timer = setTimeout(() => controller.abort(err('attempt_timeout', 'The narrative attempt exceeded its time allowance.')), allowance.seconds * 1000);
    const counter = { calls: 0 };
    const t0 = Date.now();
    let result = null, error = null;
    try {
      result = await runTask({ source: { id: dataset.name, name: dataset.name, dataset }, model: guarded(run, step.seq, attempt, counter, controller.signal), signal: controller.signal,
        request: { task: task.text, context, output: { dashboard: false }, budgets: { max_steps: allowance.model_calls, max_tool_calls: allowance.tool_calls, timeout_seconds: Math.max(5, allowance.seconds) } } });
    } catch (e) { error = controller.signal.aborted ? controller.signal.reason : e; }
    finally { clearTimeout(timer); controllers.delete(run.id); }
    if (error?.code === 'shutdown') return; // left running: restart recovery charges the attempt and falls back
    const used = { model_calls: counter.calls, tool_calls: result?.usage?.tool_calls ?? error?.partial?.tool_calls ?? 0, seconds: Math.ceil((Date.now() - t0) / 1000) };
    const overrun = Object.keys(allowance).filter(k => used[k] > allowance[k]);
    let fb = null, template = null;
    if (error) fb = { code: error?.code ?? 'model_error', message: String(error?.message ?? '').slice(0, 200) };
    else if (counter.tools_sha256 !== mi.components.tool_schemas_sha256) fb = { code: 'model_input_mismatch', message: 'The tools sent to the model differ from the bound tool schemas.' };
    else template = result.analysis.text;
    const outcome = error ? `error:${fb.code}` : 'completed';
    const settle = () => q('UPDATE wf_budget SET used_json = ?, outcome = ?, settled_at = ? WHERE run_id = ? AND step_seq = ? AND attempt = ? AND settled_at IS NULL')
      .run(JSON.stringify({ ...used, tokens: 'unknown', ...(overrun.length ? { overrun } : {}) }), outcome, nowIso(), run.id, step.seq, attempt);
    const latest = runById(run.id);
    if (latest.cancel_requested_at) {
      // T4b: a late result after cancellation only settles cost; it never writes an artifact.
      tx(() => { settle(); q("UPDATE wf_steps SET status = 'cancelled', finished_at = ? WHERE run_id = ? AND seq = ? AND status = 'running'").run(nowIso(), run.id, step.seq); audit(run.tenant, run.id, null, 'model.result.discarded', `attempt=${attempt} after cancellation`); });
      return;
    }
    return commitNarrative(run, step, which, { claims, claimsArtifact: ca, fallback: fb, template, mi, attempt, settle, from: 'running' });
  }

  function commitNarrative(run, step, which, { claims, claimsArtifact, fallback, template = null, mi, attempt, settle = null, from = 'pending' }) {
    const locale = run.inputs.display_locale;
    let doc;
    if (!fallback && template !== null) {
      const b = bindNarrative(template, claims, { locale });
      if (b.ok) doc = { authored_by: 'model', fallback: null, template, rendered: b.rendered, claim_refs: b.claim_refs, checks: b.checks };
      else { fallback = { code: b.code, message: b.message, sentence: b.sentence }; doc = { rejected_template: template }; }
    }
    if (fallback) {
      const t = serviceTemplate(claims, locale);
      const b = bindNarrative(t, claims, { locale });
      if (!b.ok) { // terminal, never a run stuck in `running`; a model attempt's cost is still settled
        if (settle) tx(settle);
        throw new StepError('service_template_failed', `The service fallback narrative failed the binder: ${b.code}.`);
      }
      doc = { ...(doc ?? {}), authored_by: 'service', fallback, template: t, rendered: b.rendered, claim_refs: b.claim_refs, checks: b.checks };
    }
    const name = which === 'finance' ? 'finance_narrative.json' : 'exec_narrative.json';
    const body = canonical({ schema: 'tantular.bound_narrative/1', step: step.seq, attempt, binder: BINDER_VERSION, ...doc, rendered_by: 'service',
      claims_artifact: { name: claimsArtifact.name, sha256: claimsArtifact.sha256 }, model_input_sha256: mi?.sha256 ?? null,
      prompt: mi ? { template: mi.components.task_template, sha256: mi.components.task_sha256 } : null, limitation: LIMITATION });
    tx(() => {
      if (settle) settle();
      insertArtifact(run, step.seq, attempt, name, 'application/json', body);
      faults('T4a.after_artifact');
      stepDone(run, step.seq, from);
      touchRun(run);
      audit(run.tenant, run.id, null, doc.authored_by === 'model' ? 'narrative.model_bound' : 'narrative.service_fallback', `${name}${fallback ? ` code=${fallback.code}` : ''}`);
    });
  }

  // ---- gates (T5, T7, T8) -----------------------------------------------------------------------
  async function exportCeiling(run) {
    if (!run.inputs.narrative.executive || !model || inference.max_requests <= 0) return { mi: null, ceiling: null };
    const b = verified(run, 'exec_input.json');
    const claims = JSON.parse(b.body).claims;
    let context;
    try { context = claimsContext(claims); } catch (e) { if (e instanceof StepError) return { mi: null, ceiling: null }; throw e; }
    const mi = await modelInput(claimsDataset(claims, 'exec_input.json', b.sha256, run.created_at), context, TASKS.executive);
    const rem = budget(run).remaining, cap = STEP_CEILINGS.exec_narrative;
    return { mi: mi.sha256, task: { template: TASKS.executive.template, sha256: TASKS.executive.sha256 }, ceiling: Object.fromEntries(Object.keys(cap).map(k => [k, Math.min(cap[k], rem[k])])) };
  }
  async function openGate(run, step, def) {
    const names = def.seq === 4 ? ['finance_report.json', 'finance_dashboard.html', 'finance_narrative.json', 'exec_input.json'] : ['exec_input.json', 'exec_narrative.json', 'executive_brief.html', 'outbox_payload.json'];
    const bindings = Object.fromEntries(names.map(n => [n, verified(run, n).sha256]));
    const extra = def.seq === 4 ? await exportCeiling(run) : null;
    const id = `apr_${randomUUID()}`;
    const payload = { schema: 'tantular.approval_payload/1', approval_id: id, tenant: run.tenant, run_id: run.id, workflow: { id: DEFINITION.id, version: DEFINITION.version, definition_sha256: DEFINITION_SHA },
      gate: def.seq, action: def.action, requested_by: run.requested_by, separation_of_duties: true, bindings,
      ...(def.seq === 4 ? { model_input_sha256: extra.mi, model_task: extra.task ?? null, execution_ceilings: { exec_narrative: extra.ceiling } } : {}),
      expires_at: new Date(clock() + run.approval_ttl_seconds * 1000).toISOString() };
    tx(() => {
      q("INSERT INTO wf_approvals (id, tenant, run_id, gate_seq, action, payload_json, payload_sha256, status, requested_by, requested_at, expires_at) VALUES (?,?,?,?,?,?,?,'requested',?,?,?)")
        .run(id, run.tenant, run.id, def.seq, def.action, canonical(payload), digest(payload), run.requested_by, nowIso(), payload.expires_at);
      must(q(`UPDATE wf_steps SET status = 'awaiting_approval', started_at = ? WHERE run_id = ? AND seq = ? AND status = 'pending' AND (SELECT cancel_requested_at FROM wf_runs WHERE id = ?) IS NULL`).run(nowIso(), run.id, def.seq, run.id), 'gate open');
      q("UPDATE wf_runs SET status = 'awaiting_approval', updated_at = ? WHERE id = ?").run(nowIso(), run.id);
      audit(run.tenant, run.id, null, 'approval.requested', `${id} gate=${def.seq} action=${def.action} payload=${digest(payload).slice(0, 12)}`);
    });
    return false;
  }
  function expire(run, step, ap) {
    tx(() => {
      must(q("UPDATE wf_approvals SET status = 'expired' WHERE id = ? AND status IN ('requested','approved')").run(ap.id), 'expire');
      must(q("UPDATE wf_steps SET status = 'failed', error_json = ?, finished_at = ? WHERE run_id = ? AND seq = ? AND status = 'awaiting_approval'").run(JSON.stringify({ code: 'approval_expired' }), nowIso(), run.id, step.seq), 'gate fail');
      q("UPDATE wf_runs SET status = 'failed', error_json = ?, updated_at = ? WHERE id = ?").run(JSON.stringify({ step: step.seq, code: 'approval_expired', message: 'The approval expired before it was used.' }), nowIso(), run.id);
      audit(run.tenant, run.id, null, 'approval.expired', ap.id);
    });
  }
  function resolveGate(run, step, def) {
    const ap = approvalFor(run.id, step.seq);
    if (!ap) return false;
    const expired = clock() >= Date.parse(ap.expires_at);
    if (ap.status === 'requested') { if (expired) expire(run, step, ap); return false; }
    if (ap.status === 'rejected') { failRun(run, step, { code: 'approval_rejected', message: 'The approver rejected this gate.', reason: ap.reason }); return false; }
    if (ap.status !== 'approved') return false;
    // Consumption conditions (§6.3), checked against stored bodies immediately before the transaction.
    if (expired) { expire(run, step, ap); return false; }
    const d = P(ap.decided_by);
    if (!d || d.tenant !== run.tenant || !d.roles.includes('approver')) throw new Refusal('approval_revoked', 'The approver no longer holds the approver role.');
    const payload = JSON.parse(ap.payload_json);
    if (digest(payload) !== ap.payload_sha256 || payload.run_id !== run.id || payload.tenant !== run.tenant || payload.gate !== step.seq) throw new Refusal('approval_payload_mismatch', 'The stored approval payload is inconsistent.');
    for (const [name, want] of Object.entries(payload.bindings)) if (verified(run, name).sha256 !== want) throw new Refusal('binding_mismatch', `${name} changed after it was approved.`);
    if (def.seq === 7) postGateCheck(run, verified(run, 'exec_input.json')); // halt_dependents: the release approver must still hold the role
    const consume = () => must(q("UPDATE wf_approvals SET status = 'consumed', consumed_at = ?, consumed_by_step = ? WHERE id = ? AND status = 'approved' AND consumed_at IS NULL").run(nowIso(), step.seq, ap.id), 'consume');
    if (def.seq === 4) {
      tx(() => { // T7 release
        consume();
        faults('T7.after_consume');
        must(q('UPDATE wf_artifacts SET authorization_json = ? WHERE run_id = ? AND name = ? AND superseded_at IS NULL AND sha256 = ?').run(JSON.stringify({ approval_id: ap.id, binding: 'exec_input.json' }), run.id, 'exec_input.json', payload.bindings['exec_input.json']), 'authorize B');
        stepDone(run, 4, 'awaiting_approval');
        touchRun(run, ", deliverable_status = 'released'");
        audit(run.tenant, run.id, ap.decided_by, 'approval.consumed', `${ap.id} gate=4 release_to_executive`);
      });
      return true;
    }
    const d7 = verified(run, 'outbox_payload.json');
    tx(() => { // T8 publish: consume + outbox + terminal state, all or nothing
      consume();
      q('INSERT INTO wf_outbox (run_id, step_seq, payload_sha256, body, created_at) VALUES (?,?,?,?,?)').run(run.id, 7, d7.sha256, d7.body, nowIso());
      faults('T8.after_outbox');
      stepDone(run, 7, 'awaiting_approval');
      must(q("UPDATE wf_runs SET status = 'succeeded', deliverable_status = 'published', updated_at = ? WHERE id = ? AND status = 'awaiting_approval' AND cancel_requested_at IS NULL").run(nowIso(), run.id), 'publish');
      audit(run.tenant, run.id, ap.decided_by, 'approval.consumed', `${ap.id} gate=7 publish_internal`);
      audit(run.tenant, run.id, ap.decided_by, 'outbox.published', `simulated:internal payload=${d7.sha256.slice(0, 12)}`);
    });
    return false;
  }

  function expireDue() {
    for (const ap of q("SELECT * FROM wf_approvals WHERE status IN ('requested','approved') AND expires_at <= ?").all(nowIso())) kick(ap.run_id);
  }

  // ---- recovery (T10) ---------------------------------------------------------------------------
  function recover() {
    tx(() => {
      for (const s of q("SELECT s.run_id, s.seq, r.tenant FROM wf_steps s JOIN wf_runs r ON r.id = s.run_id WHERE s.status = 'running'").all()) {
        // No automatic retry: the interrupted attempt is charged in full and the step falls back to service text.
        q("UPDATE wf_budget SET used_json = allowance_json, outcome = 'interrupted_by_restart', settled_at = ? WHERE run_id = ? AND step_seq = ? AND settled_at IS NULL").run(nowIso(), s.run_id, s.seq);
        q("UPDATE wf_steps SET status = CASE WHEN (SELECT cancel_requested_at FROM wf_runs WHERE id = ?) IS NULL THEN 'pending' ELSE 'cancelled' END, fallback_reason = 'interrupted_by_restart' WHERE run_id = ? AND seq = ?").run(s.run_id, s.run_id, s.seq);
        audit(s.tenant, s.run_id, null, 'step.interrupted', `seq=${s.seq}`);
      }
      q("UPDATE wf_inference SET finished_at = ?, elapsed_ms = COALESCE(elapsed_ms, 0), outcome = 'interrupted' WHERE finished_at IS NULL").run(nowIso());
    });
    for (const r of q("SELECT id FROM wf_runs WHERE status IN ('queued','running','awaiting_approval')").all()) kick(r.id);
  }

  // ---- views --------------------------------------------------------------------------------------
  function runView(run) {
    const arts = q('SELECT name, step_seq, attempt, media_type, sha256, authorization_json, superseded_at, created_at FROM wf_artifacts WHERE run_id = ? ORDER BY id').all(run.id);
    return { id: run.id, tenant: run.tenant, status: run.status, deliverable_status: run.deliverable_status, requested_by: run.requested_by, created_at: run.created_at, updated_at: run.updated_at,
      workflow: { id: run.workflow_id, version: run.workflow_version, definition_sha256: run.definition_sha256 }, source_id: run.source_id, inputs: run.inputs, error: run.error,
      ceilings: run.ceilings, approval_ttl_seconds: run.approval_ttl_seconds,
      steps: steps(run.id).map(s => ({ seq: s.seq, name: s.name, kind: s.kind, status: s.status, attempt: s.attempt, error: s.error_json ? JSON.parse(s.error_json) : null, fallback_reason: s.fallback_reason })),
      approvals: q('SELECT * FROM wf_approvals WHERE run_id = ? ORDER BY requested_at, rowid').all(run.id).map(approvalView),
      artifacts: arts.map(a => ({ name: a.name, step_seq: a.step_seq, attempt: a.attempt, media_type: a.media_type, sha256: a.sha256, authorization: a.authorization_json ? JSON.parse(a.authorization_json) : null, superseded: !!a.superseded_at, created_at: a.created_at,
        ...(a.superseded_at ? {} : { url: `/v1/workflow-runs/${run.id}/artifacts/${a.name}` }) })),
      budget: budget(run), outbox: q('SELECT step_seq, payload_sha256, created_at FROM wf_outbox WHERE run_id = ?').all(run.id),
      retry: retryState(run) };
  }
  const approvalView = a => ({ id: a.id, run_id: a.run_id, gate: a.gate_seq, action: a.action, status: a.status, requested_by: a.requested_by, requested_at: a.requested_at, expires_at: a.expires_at,
    decided_by: a.decided_by, decided_at: a.decided_at, reason: a.reason, consumed_at: a.consumed_at, consumed_by_step: a.consumed_by_step, voided_at: a.voided_at, payload: JSON.parse(a.payload_json), payload_sha256: a.payload_sha256 });
  function retryState(run) {
    const s5 = q('SELECT * FROM wf_steps WHERE run_id = ? AND seq = 5').get(run.id);
    const ap7 = approvalFor(run.id, 7);
    const ne = current(run.id, 'exec_narrative.json');
    const doc = ne ? JSON.parse(ne.body) : null;
    const reasons = [];
    if (run.status !== 'awaiting_approval' || ap7?.status !== 'requested') reasons.push('publish_gate_not_pending');
    if (!doc || doc.authored_by !== 'service' || ['narrative_disabled', 'model_not_configured'].includes(doc.fallback?.code)) reasons.push('no_failed_model_narrative');
    if ((s5?.attempt ?? 0) >= maxModelAttempts) reasons.push('max_attempts_reached');
    if (budget(run).remaining.model_calls < 1) reasons.push('run_budget_exhausted');
    return { allowed: reasons.length === 0, reasons, attempts: s5?.attempt ?? 0, max_attempts: maxModelAttempts };
  }

  // ---- shared inserts (call inside tx) -----------------------------------------------------------
  function insertSourceRows(id, me, clientId, s, content, how) {
    q('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)').run(id, clientId, s.name, s.kind, s.origin, JSON.stringify(s.profile), JSON.stringify(s.dataset), nowIso());
    faults('Tsrc.after_source');
    q('INSERT INTO source_raw VALUES (?,?,?,?,?,?,?,?)').run(id, me.tenant, 'csv', content, sha256(content), 'tantular-csv@1', 1, nowIso());
    audit(me.tenant, null, me.id, 'source.created', `${id} rows=${s.dataset.rows.length} raw=${sha256(content).slice(0, 12)} ${how}`);
  }
  function insertRunRows(id, me, inputs, origin = null) {
    const { source_id, budgets, approval, ...accepted } = inputs;
    const at = nowIso();
    const ceilings = { finance_narrative: Object.fromEntries(Object.entries(STEP_CEILINGS.finance_narrative).map(([k, v]) => [k, Math.min(v, budgets[k])])) };
    q("INSERT INTO wf_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,'queued','none',NULL,NULL,?,?)").run(id, me.tenant, me.id, DEFINITION.id, DEFINITION.version, DEFINITION_SHA, source_id, JSON.stringify(accepted), JSON.stringify(budgets), JSON.stringify(ceilings), approval.ttl_seconds, at, at);
    for (const st of STEPS) q("INSERT INTO wf_steps (run_id, seq, name, kind, status) VALUES (?,?,?,?,'pending')").run(id, st.seq, st.name, st.kind);
    audit(me.tenant, id, me.id, 'run.created', `source=${source_id} narrative=${JSON.stringify(accepted.narrative)} envelope=${JSON.stringify(budgets)}${origin ? ` ${origin}` : ''}`);
  }
  const activeRuns = tenant => q("SELECT COUNT(*) AS n FROM wf_runs WHERE tenant = ? AND status IN ('queued','running','awaiting_approval')").get(tenant).n;

  // ---- scheduler: durable one-run-per-slot creation; never approves, never requests inference -----
  class SchedError extends Error { constructor(status, code, message) { super(message); this.code = code; } }
  const isUnique = e => /UNIQUE constraint failed/.test(String(e?.message));
  let ticking = null, schedTimer = null;
  function schedulerTick() {
    if (ticking) return ticking; // overlapping ticks share one pass: bounded work
    ticking = (async () => { const out = []; for (const sc of schedules) if (sc.enabled) out.push(await tickOne(sc)); return out; })()
      .finally(() => { ticking = null; });
    return ticking;
  }
  async function tickOne(sc) {
    const now = clock(), slotMs = latestSlot(sc, now);
    if (slotMs === null) return { schedule: sc.id, result: 'before_anchor' };
    const bound = windowBound(sc, slotMs, now);
    if (bound === 'after_window') return { schedule: sc.id, result: 'window_closed' };
    const slot = new Date(slotMs).toISOString();
    const exists = () => !!q('SELECT 1 FROM wf_schedule_slots WHERE schedule_id = ? AND slot = ?').get(sc.id, slot);
    if (exists()) return { schedule: sc.id, slot, result: 'exists' };
    const me = P(sc.requested_by);
    const record = (status, detail = null) => {
      try {
        tx(() => {
          q('INSERT INTO wf_schedule_slots VALUES (?,?,?,?,?,?,?)').run(sc.id, slot, status, null, me.tenant, detail, nowIso());
          audit(me.tenant, null, sc.requested_by, `schedule.${status}`, `${sc.id} slot=${slot}${detail ? ` ${detail}` : ''}`);
        });
      } catch (e) { if (isUnique(e)) return { schedule: sc.id, slot, result: 'exists' }; throw e; }
      events({ event: 'schedule_slot', schedule: sc.id, slot, result: status, detail });
      return { schedule: sc.id, slot, result: status, detail };
    };
    if (bound === 'deadline_passed') return record('skipped_window_closed', `deadline ${sc.until} passed`);
    if (now - slotMs > sc.grace_seconds * 1000) return record('missed', `older than grace ${sc.grace_seconds}s`);
    if (!me.roles.includes('requester')) return record('skipped_unauthorized', `${sc.requested_by} lacks the requester role`);
    if (activeRuns(me.tenant) >= L.activeRunsPerTenant) return record('skipped_active_limit', `${L.activeRunsPerTenant} active runs`);
    const f = FIXTURES.find(x => x.id === sc.fixture_id);
    let s, inputs;
    try {
      s = await ingest({ name: `${f.id}.csv`, format: 'csv', content: f.csv }, { client: sc.requested_by }); // outside any transaction
      inputs = validateRun({ ...sc.inputs, source_id: 'src_scheduled' }, SchedError);
      for (const c of [inputs.amount_column, inputs.group_column, inputs.period.column].filter(Boolean)) if (!s.dataset.columns.includes(c)) throw new SchedError(400, 'unknown_column', `Column "${c}" is not in the fixture.`);
    } catch (e) { return record('skipped_invalid', String(e.message).slice(0, 200)); }
    const srcId = `src_${randomUUID()}`, runId = `wfr_${randomUUID()}`;
    try {
      tx(() => { // source + run + slot: all or nothing; the slot's PRIMARY KEY is the durable duplicate guard
        if (exists()) throw new Conflict('slot already recorded');
        if (windowBound(sc, slotMs, clock()) !== null) throw new Conflict('window_closed');
        insertSourceRows(srcId, me, sc.requested_by, s, f.csv, `fixture=${f.id} schedule=${sc.id}`);
        insertRunRows(runId, me, { ...inputs, source_id: srcId }, `schedule=${sc.id} slot=${slot}`);
        faults('Tsched.before_slot');
        q('INSERT INTO wf_schedule_slots VALUES (?,?,?,?,?,?,?)').run(sc.id, slot, 'created', runId, me.tenant, null, nowIso());
        audit(me.tenant, runId, sc.requested_by, 'schedule.run_created', `${sc.id} slot=${slot}`);
      });
    } catch (e) {
      if (e instanceof Conflict && e.message.endsWith('window_closed')) return { schedule: sc.id, slot, result: 'window_closed_during_ingest' }; // next tick records it
      if (e instanceof Conflict || isUnique(e)) return { schedule: sc.id, slot, result: 'exists' }; throw e;
    }
    events({ event: 'schedule_slot', schedule: sc.id, slot, result: 'created', run_id: runId });
    kick(runId);
    return { schedule: sc.id, slot, result: 'created', run_id: runId };
  }

  // ---- HTTP ---------------------------------------------------------------------------------------
  async function publicRoute(req, res, path) {
    if (req.method !== 'GET') return false;
    if (path === '/' || path === '/app') { res.writeHead(302, { location: '/app/' }); res.end(); return true; }
    const f = UI_FILES[path]; if (!f) return false;
    const body = await readFile(UI_DIR + f[0]);
    res.writeHead(200, { 'content-type': f[1], 'content-length': body.length, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', 'content-security-policy': UI_CSP, 'referrer-policy': 'no-referrer', 'x-frame-options': 'DENY' });
    res.end(body);
    return true;
  }

  async function route(req, res, client, path, { send, readBody, HttpError }) {
    const m = (re) => re.exec(path);
    const me = P(client.id);
    const need = role => { if (!me.roles.includes(role)) { audit(me.tenant, null, me.id, 'auth.denied', `${req.method} ${path} needs ${role}`); throw new HttpError(403, 'forbidden', `This action requires the ${role} role.`); } };
    const viewer = () => { if (!me.roles.some(r => ['requester', 'approver', 'viewer'].includes(r))) throw new HttpError(403, 'forbidden', 'No workflow role.'); };
    const strict = (b, keys, where = 'body') => { if (b === null || typeof b !== 'object' || Array.isArray(b) || Object.keys(b).some(k => !keys.includes(k))) throw new HttpError(400, 'invalid_request', `Unknown or malformed fields in ${where}.`); };
    const idemKey = () => { const k = req.headers['idempotency-key']; if (k === undefined) return null; if (typeof k !== 'string' || !/^[A-Za-z0-9_.:-]{1,100}$/.test(k)) throw new HttpError(400, 'invalid_request', 'Idempotency-Key must be 1–100 characters [A-Za-z0-9_.:-].'); return k; };
    const replay = (routeKey, key, body) => {
      if (!key) return null;
      const r = q('SELECT * FROM wf_idempotency WHERE tenant = ? AND principal = ? AND route = ? AND key = ?').get(me.tenant, me.id, routeKey, key);
      if (!r) return null;
      if (r.request_sha256 !== digest(body)) throw new HttpError(422, 'idempotency_key_reused', 'This Idempotency-Key was used with a different request body.');
      return { status: r.status, body: JSON.parse(r.response_json) };
    };
    const remember = (routeKey, key, body, status, response) => { if (key) q('INSERT INTO wf_idempotency VALUES (?,?,?,?,?,?,?,?)').run(me.tenant, me.id, routeKey, key, digest(body), status, JSON.stringify(response), nowIso()); };

    if (req.method === 'GET' && path === '/v1/whoami') return send(res, 200, { principal: me.id, tenant: me.tenant, roles: me.roles }), true;
    if (req.method === 'GET' && path === '/v1/workflows') { viewer(); return send(res, 200, { workflows: [{ ...DEFINITION, definition_sha256: DEFINITION_SHA, inference: { enabled: !!model && inference.max_requests > 0, max_model_attempts: maxModelAttempts } }] }), true; }
    if (req.method === 'GET' && path === '/v1/workflow-fixtures') { viewer(); return send(res, 200, { fixtures: FIXTURES.map(f => ({ id: f.id, title: f.title, suggested: f.suggested, preview: f.csv.split('\n').slice(0, 6).join('\n') })) }), true; }

    if (req.method === 'POST' && path === '/v1/workflow-sources') {
      need('requester');
      const b = await readBody(req, 2_100_000);
      strict(b, ['fixture_id', 'name', 'format', 'content', 'synthetic']);
      let name, content;
      if (b.fixture_id !== undefined) {
        const f = FIXTURES.find(x => x.id === b.fixture_id);
        if (!f || Object.keys(b).length !== 1) throw new HttpError(400, 'invalid_request', 'Unknown fixture_id (send it alone).');
        name = `${f.id}.csv`; content = f.csv;
      } else {
        if (b.synthetic !== true) throw new HttpError(400, 'synthetic_only', 'This prototype accepts synthetic example data only: set synthetic to true to confirm the CSV contains no real customer records.');
        if (b.format !== 'csv') throw new HttpError(400, 'invalid_request', 'Only format "csv" is accepted in this slice.');
        name = b.name; content = b.content;
      }
      if (q('SELECT COUNT(*) AS n FROM sources WHERE owner = ?').get(client.id).n >= L.sourcesPerClient) throw new HttpError(429, 'source_limit', `At most ${L.sourcesPerClient} stored sources per client.`);
      let s;
      try { s = await ingest({ name, format: 'csv', content }, { client: client.id }); tokenizeCsv(content); }
      catch (e) { if (e instanceof InputError || e instanceof RawError) throw new HttpError(400, e.code === 'raw_parse_failed' ? 'invalid_source' : e.code, e.message); throw e; }
      const id = `src_${randomUUID()}`;
      tx(() => insertSourceRows(id, me, client.id, s, content, b.fixture_id ? `fixture=${b.fixture_id}` : 'upload')); // T-src
      return send(res, 201, { id, name: s.name, profile: s.profile, synthetic: true }), true;
    }

    if (req.method === 'POST' && path === '/v1/workflow-runs') {
      need('requester');
      const b = await readBody(req, 64_000);
      const key = idemKey();
      const prior = replay('runs', key, b);
      if (prior) return send(res, prior.status, prior.body), true;
      const inputs = validateRun(b, HttpError);
      const src = q('SELECT id, owner, dataset FROM sources WHERE id = ?').get(inputs.source_id);
      if (!src || P(src.owner).tenant !== me.tenant) throw new HttpError(404, 'not_found', 'Source not found.');
      if (!q('SELECT 1 FROM source_raw WHERE source_id = ?').get(src.id)) throw new HttpError(409, 'raw_values_unavailable', 'This source was created without raw retention; create it through /v1/workflow-sources.');
      const cols = JSON.parse(src.dataset).columns;
      for (const c of [inputs.amount_column, inputs.group_column, inputs.period.column].filter(Boolean)) if (!cols.includes(c)) throw new HttpError(400, 'unknown_column', `Column "${c}" is not in the source.`);
      if (activeRuns(me.tenant) >= L.activeRunsPerTenant) throw new HttpError(429, 'too_many_runs', 'Too many active workflow runs for this tenant.');
      const id = `wfr_${randomUUID()}`;
      let response;
      tx(() => { // T0
        insertRunRows(id, me, inputs);
        response = runView(runById(id));
        remember('runs', key, b, 202, response);
      });
      kick(id);
      return send(res, 202, response, { location: `/v1/workflow-runs/${id}` }), true;
    }
    if (req.method === 'GET' && path === '/v1/workflow-schedules') {
      viewer();
      const now = clock();
      return send(res, 200, {
        schedules: schedules.filter(sc => P(sc.requested_by).tenant === me.tenant).map(sc => ({ id: sc.id, enabled: sc.enabled, every_seconds: sc.every_seconds, anchor: sc.anchor, grace_seconds: sc.grace_seconds, fixture_id: sc.fixture_id, requested_by: sc.requested_by,
          ...(sc.until ? { until: sc.until } : {}), ...(sc.max_slots ? { max_slots: sc.max_slots } : {}),
          next_slot: new Date(nextSlot(sc, now)).toISOString() })),
        slots: q('SELECT schedule_id, slot, status, run_id, detail, created_at FROM wf_schedule_slots WHERE tenant = ? ORDER BY slot DESC, schedule_id LIMIT 100').all(me.tenant),
      }), true;
    }
    if (req.method === 'GET' && path === '/v1/workflow-runs') {
      viewer(); expireDue();
      return send(res, 200, { runs: q('SELECT id, status, deliverable_status, requested_by, created_at, updated_at, inputs_json FROM wf_runs WHERE tenant = ? ORDER BY created_at DESC LIMIT 50').all(me.tenant).map(r => ({ id: r.id, status: r.status, deliverable_status: r.deliverable_status, requested_by: r.requested_by, created_at: r.created_at, updated_at: r.updated_at, period: JSON.parse(r.inputs_json).period.label })) }), true;
    }
    let x = m(/^\/v1\/workflow-runs\/(wfr_[\w-]+)$/);
    if (req.method === 'GET' && x) { viewer(); expireDue(); const r = runFor(me.tenant, x[1]); if (!r) throw new HttpError(404, 'not_found', 'Run not found.'); return send(res, 200, runView(r)), true; }
    x = m(/^\/v1\/workflow-runs\/(wfr_[\w-]+)\/audit$/);
    if (req.method === 'GET' && x) { viewer(); if (!runFor(me.tenant, x[1])) throw new HttpError(404, 'not_found', 'Run not found.'); return send(res, 200, { events: q('SELECT seq, at, principal, event, detail FROM wf_audit WHERE run_id = ? AND tenant = ? ORDER BY seq').all(x[1], me.tenant) }), true; }
    x = m(/^\/v1\/workflow-runs\/(wfr_[\w-]+)\/outbox$/);
    if (req.method === 'GET' && x) { viewer(); if (!runFor(me.tenant, x[1])) throw new HttpError(404, 'not_found', 'Run not found.'); return send(res, 200, { outbox: q('SELECT step_seq, payload_sha256, body, created_at FROM wf_outbox WHERE run_id = ?').all(x[1]).map(o => ({ ...o, body: JSON.parse(o.body) })) }), true; }
    x = m(/^\/v1\/workflow-runs\/(wfr_[\w-]+)\/artifacts\/([\w.-]+)$/);
    if (req.method === 'GET' && x) {
      viewer();
      const a = runFor(me.tenant, x[1]) ? current(x[1], x[2]) : null;
      if (!a || a.tenant !== me.tenant) throw new HttpError(404, 'not_found', 'Artifact not found.');
      return send(res, 200, a.body, { 'content-type': a.media_type, 'x-artifact-sha256': a.sha256, 'content-disposition': `inline; filename="${a.name}"`, 'content-security-policy': "default-src 'none'; style-src 'unsafe-inline'; sandbox" }), true;
    }
    x = m(/^\/v1\/workflow-runs\/(wfr_[\w-]+)\/cancel$/);
    if (req.method === 'POST' && x) {
      need('requester');
      const run = runFor(me.tenant, x[1]);
      if (!run) throw new HttpError(404, 'not_found', 'Run not found.');
      if (run.status === 'cancelled') return send(res, 200, runView(run)), true;
      if (TERMINAL.includes(run.status)) throw new HttpError(409, 'already_finished', `Run already ${run.status}.`);
      tx(() => { // T9
        must(q("UPDATE wf_runs SET status = 'cancelled', cancel_requested_at = ?, updated_at = ? WHERE id = ? AND status IN ('queued','running','awaiting_approval')").run(nowIso(), nowIso(), run.id), 'cancel');
        faults('T9.mid');
        q("UPDATE wf_steps SET status = 'cancelled', finished_at = ? WHERE run_id = ? AND status IN ('pending','awaiting_approval')").run(nowIso(), run.id);
        q("UPDATE wf_approvals SET status = 'void', voided_at = ? WHERE run_id = ? AND status IN ('requested','approved')").run(nowIso(), run.id);
        audit(me.tenant, run.id, me.id, 'run.cancelled', null);
      });
      controllers.get(run.id)?.abort(err('cancelled', 'Cancelled by the requester.')); // after commit
      return send(res, 200, runView(runById(run.id))), true;
    }
    x = m(/^\/v1\/workflow-runs\/(wfr_[\w-]+)\/steps\/5\/retry$/);
    if (req.method === 'POST' && x) {
      need('requester');
      const run = runFor(me.tenant, x[1]);
      if (!run) throw new HttpError(404, 'not_found', 'Run not found.');
      const b = await readBody(req, 4_000);
      strict(b, ['max_model_calls']);
      if (b.max_model_calls !== undefined && (!Number.isInteger(b.max_model_calls) || b.max_model_calls < 1 || b.max_model_calls > STEP_CEILINGS.exec_narrative.model_calls)) throw new HttpError(400, 'invalid_request', 'max_model_calls must be a positive integer within the step ceiling.');
      const rs = retryState(run);
      if (!rs.allowed) throw new HttpError(409, 'retry_not_allowed', `Retry is not allowed: ${rs.reasons.join(', ')}.`);
      tx(() => {
        must(q("UPDATE wf_approvals SET status = 'void', voided_at = ? WHERE run_id = ? AND gate_seq = 7 AND status = 'requested'").run(nowIso(), run.id), 'void gate 7');
        q("UPDATE wf_artifacts SET superseded_at = ? WHERE run_id = ? AND name IN ('exec_narrative.json','executive_brief.html','outbox_payload.json') AND superseded_at IS NULL").run(nowIso(), run.id);
        q("UPDATE wf_steps SET status = 'pending', finished_at = NULL, fallback_reason = NULL, requested_allowance_json = ? WHERE run_id = ? AND seq = 5").run(b.max_model_calls ? JSON.stringify({ model_calls: b.max_model_calls }) : null, run.id);
        q("UPDATE wf_steps SET status = 'pending', finished_at = NULL WHERE run_id = ? AND seq IN (6,7)").run(run.id);
        must(q("UPDATE wf_runs SET status = 'running', updated_at = ? WHERE id = ? AND status = 'awaiting_approval'").run(nowIso(), run.id), 'retry run');
        audit(me.tenant, run.id, me.id, 'step.retry_requested', `seq=5 next_attempt=${rs.attempts + 1}${b.max_model_calls ? ` max_model_calls=${b.max_model_calls}` : ''}`);
      });
      kick(run.id);
      return send(res, 202, runView(runById(run.id))), true;
    }
    if (req.method === 'GET' && path === '/v1/approvals') {
      viewer(); expireDue();
      return send(res, 200, { approvals: q("SELECT * FROM wf_approvals WHERE tenant = ? ORDER BY requested_at DESC LIMIT 50").all(me.tenant).map(approvalView) }), true;
    }
    x = m(/^\/v1\/approvals\/(apr_[\w-]+)$/);
    if (req.method === 'GET' && x) { viewer(); const a = q('SELECT * FROM wf_approvals WHERE id = ? AND tenant = ?').get(x[1], me.tenant); if (!a) throw new HttpError(404, 'not_found', 'Approval not found.'); return send(res, 200, approvalView(a)), true; }
    x = m(/^\/v1\/approvals\/(apr_[\w-]+)\/decision$/);
    if (req.method === 'POST' && x) {
      const ap = q('SELECT * FROM wf_approvals WHERE id = ? AND tenant = ?').get(x[1], me.tenant);
      if (!ap) throw new HttpError(404, 'not_found', 'Approval not found.');
      need('approver');
      const b = await readBody(req, 8_000);
      strict(b, ['decision', 'payload_sha256', 'reason']);
      const key = idemKey();
      const prior = replay(`decision:${ap.id}`, key, b);
      if (prior) return send(res, prior.status, prior.body), true;
      if (!['approve', 'reject'].includes(b.decision) || typeof b.payload_sha256 !== 'string' || (b.reason !== undefined && (typeof b.reason !== 'string' || b.reason.length > 500))) throw new HttpError(400, 'invalid_request', 'decision (approve|reject), payload_sha256 and an optional reason (≤500 characters) are required.');
      if (ap.requested_by === me.id) { audit(me.tenant, ap.run_id, me.id, 'auth.denied', `${ap.id} separation_of_duties`); throw new HttpError(403, 'separation_of_duties', 'The requester of a run cannot decide its approvals.'); }
      if (b.payload_sha256 !== ap.payload_sha256) throw new HttpError(409, 'approval_payload_mismatch', 'The payload digest does not match the approval request. Reload it and review again.');
      if (clock() >= Date.parse(ap.expires_at) && ap.status === 'requested') {
        const run = runById(ap.run_id), step = q('SELECT * FROM wf_steps WHERE run_id = ? AND seq = ?').get(ap.run_id, ap.gate_seq);
        try { expire(run, step, ap); } catch (e) { if (!(e instanceof Conflict)) throw e; }
        throw new HttpError(409, 'approval_expired', 'The approval request has expired.');
      }
      if (ap.status !== 'requested') throw new HttpError(409, 'approval_not_pending', `The approval is ${ap.status}.`);
      let response;
      tx(() => { // T6
        must(q('UPDATE wf_approvals SET status = ?, decided_by = ?, decided_at = ?, reason = ? WHERE id = ? AND status = ?').run(b.decision === 'approve' ? 'approved' : 'rejected', me.id, nowIso(), b.reason ?? null, ap.id, 'requested'), 'decide');
        audit(me.tenant, ap.run_id, me.id, b.decision === 'approve' ? 'approval.approved' : 'approval.rejected', `${ap.id} gate=${ap.gate_seq} payload=${ap.payload_sha256.slice(0, 12)}${b.reason ? ` reason=${b.reason}` : ''}`);
        response = approvalView(q('SELECT * FROM wf_approvals WHERE id = ?').get(ap.id));
        remember(`decision:${ap.id}`, key, b, 200, response);
      });
      kick(ap.run_id);
      return send(res, 200, response), true;
    }
    return false;
  }

  function validateRun(b, HttpError) {
    const bad = msg => { throw new HttpError(400, 'invalid_request', msg); };
    const strictKeys = (o, keys, where) => { if (o === null || typeof o !== 'object' || Array.isArray(o) || Object.keys(o).some(k => !keys.includes(k))) bad(`Unknown or malformed fields in ${where}.`); };
    strictKeys(b, ['source_id', 'amount_column', 'group_column', 'currency', 'scale', 'period', 'number_format', 'display_locale', 'narrative', 'budgets', 'approval', 'consent'], 'body');
    const str = (v, max) => typeof v === 'string' && v.trim() && v.length <= max;
    if (!str(b.source_id, 100)) bad('source_id is required.');
    if (!str(b.amount_column, 100)) bad('amount_column is required: nothing is inferred from column names.');
    if (b.group_column !== undefined && b.group_column !== null && !str(b.group_column, 100)) bad('group_column must be a column name or null.');
    if (b.group_column && b.group_column === b.amount_column) bad('group_column must differ from amount_column.');
    if (typeof b.currency !== 'string' || !/^[A-Z]{3}$/.test(b.currency)) bad('currency must be an ISO 4217 code such as IDR.');
    if (!Number.isInteger(b.scale) || b.scale < 0 || b.scale > 4) bad('scale must be an integer from 0 to 4.');
    if (!NUMBER_FORMATS.includes(b.number_format)) bad(`number_format must be declared: ${NUMBER_FORMATS.join(' or ')}. It is never inferred.`);
    if (!['id-ID', 'en'].includes(b.display_locale)) bad('display_locale must be id-ID or en.');
    strictKeys(b.period, ['start', 'end', 'label', 'column'], 'period');
    if (!validDate(b.period.start ?? '') || !validDate(b.period.end ?? '') || b.period.start > b.period.end) bad('period.start and period.end must be YYYY-MM-DD dates with start ≤ end.');
    if (!str(b.period.label, 40) || b.period.label.includes('[[')) bad('period.label is required (≤40 characters).');
    if (b.period.column !== undefined && b.period.column !== null && !str(b.period.column, 100)) bad('period.column must be a column name or null.');
    strictKeys(b.narrative, ['finance', 'executive'], 'narrative');
    if (typeof b.narrative.finance !== 'boolean' || typeof b.narrative.executive !== 'boolean') bad('narrative.finance and narrative.executive must be booleans.');
    if ((b.narrative.finance || b.narrative.executive)) {
      strictKeys(b.consent ?? null, ['model_inference'], 'consent');
      if (b.consent.model_inference !== true) bad('consent.model_inference must be true when a narrative is requested: verified claims (no source rows) are sent to the configured model.');
    } else if (b.consent !== undefined) strictKeys(b.consent, ['model_inference'], 'consent');
    const budgets = { ...ENVELOPE_DEFAULT };
    if (b.budgets !== undefined) {
      strictKeys(b.budgets, Object.keys(ENVELOPE_DEFAULT), 'budgets');
      for (const [k, v] of Object.entries(b.budgets)) { if (!Number.isInteger(v) || v < (k === 'seconds' ? 5 : 1) || v > ENVELOPE_MAX[k]) bad(`budgets.${k} must be an integer within 1..${ENVELOPE_MAX[k]}.`); budgets[k] = v; }
    }
    let ttl = L.approvalTtlMax;
    if (b.approval !== undefined) {
      strictKeys(b.approval, ['ttl_seconds'], 'approval');
      if (!Number.isInteger(b.approval.ttl_seconds) || b.approval.ttl_seconds < 60 || b.approval.ttl_seconds > L.approvalTtlMax) bad(`approval.ttl_seconds must be within 60..${L.approvalTtlMax}.`);
      ttl = b.approval.ttl_seconds;
    }
    return { source_id: b.source_id, amount_column: b.amount_column, group_column: b.group_column ?? null, currency: b.currency, scale: b.scale,
      period: { start: b.period.start, end: b.period.end, label: b.period.label.trim(), column: b.period.column ?? null }, number_format: b.number_format, display_locale: b.display_locale,
      narrative: { finance: b.narrative.finance, executive: b.narrative.executive }, budgets, approval: { ttl_seconds: ttl } };
  }

  const sweeper = setInterval(expireDue, 15_000); sweeper.unref();
  recover();
  if (schedules.length && schedulerTickMs > 0) {
    const tick = () => schedulerTick().catch(e => log('scheduler error', e?.code ?? e?.name, String(e?.message).slice(0, 200)));
    schedTimer = setInterval(tick, schedulerTickMs); schedTimer.unref();
    setImmediate(tick);
  }
  return {
    publicRoute, route, kick, store: S, controllers, schedulerTick,
    /** Cumulative inference accounting for this state database (never reset by a restart). */
    inferenceUsage: () => { const r = q('SELECT COUNT(*) AS n, COALESCE(SUM(elapsed_ms),0) AS ms FROM wf_inference').get(); return { requests: r.n, active_ms: r.ms, max_requests: inference.max_requests, active_ms_cap: inference.active_seconds * 1000 }; },
    idle: async () => { while (inflight.size) await Promise.allSettled([...inflight]); },
    async close() {
      closed = true; clearInterval(sweeper); clearInterval(schedTimer);
      for (const c of controllers.values()) c.abort(err('shutdown', 'Service stopping.'));
      await Promise.allSettled([...inflight, ...(ticking ? [ticking] : [])]);
      S.close();
    },
  };
}
