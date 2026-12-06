// Workflow persistence: a second node:sqlite connection to the same WAL file as the v1 store.
// Every multi-row change goes through tx() (BEGIN IMMEDIATE); nothing awaits inside it, so no
// model call, network request or long computation can ever run inside a transaction.
import { DatabaseSync } from 'node:sqlite';

export class Conflict extends Error { constructor(what) { super(`Conditional update did not apply: ${what}`); this.code = 'conflict'; } }

export function openWorkflowStore(file, { faults = () => {} } = {}) {
  const db = new DatabaseSync(file);
  db.exec(`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;
    CREATE TABLE IF NOT EXISTS source_raw (source_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, format TEXT NOT NULL, text TEXT NOT NULL, text_sha256 TEXT NOT NULL, tokenizer TEXT NOT NULL, synthetic INTEGER NOT NULL, created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS wf_runs (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, requested_by TEXT NOT NULL, workflow_id TEXT NOT NULL, workflow_version TEXT NOT NULL, definition_sha256 TEXT NOT NULL,
      source_id TEXT NOT NULL, inputs_json TEXT NOT NULL, envelope_json TEXT NOT NULL, ceilings_json TEXT NOT NULL, approval_ttl_seconds INTEGER NOT NULL,
      status TEXT NOT NULL, deliverable_status TEXT NOT NULL, error_json TEXT, cancel_requested_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS wf_steps (run_id TEXT NOT NULL REFERENCES wf_runs(id), seq INTEGER NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
      attempt INTEGER NOT NULL DEFAULT 0, error_json TEXT, fallback_reason TEXT, requested_allowance_json TEXT, started_at TEXT, finished_at TEXT, PRIMARY KEY (run_id, seq));
    CREATE TABLE IF NOT EXISTS wf_artifacts (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES wf_runs(id), tenant TEXT NOT NULL, name TEXT NOT NULL, step_seq INTEGER NOT NULL,
      attempt INTEGER NOT NULL, media_type TEXT NOT NULL, body TEXT NOT NULL, sha256 TEXT NOT NULL, authorization_json TEXT, superseded_at TEXT, created_at TEXT NOT NULL);
    CREATE UNIQUE INDEX IF NOT EXISTS wf_artifacts_current ON wf_artifacts(run_id, name) WHERE superseded_at IS NULL;
    CREATE TABLE IF NOT EXISTS wf_approvals (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, run_id TEXT NOT NULL REFERENCES wf_runs(id), gate_seq INTEGER NOT NULL, action TEXT NOT NULL,
      payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL, status TEXT NOT NULL, requested_by TEXT NOT NULL, requested_at TEXT NOT NULL, expires_at TEXT NOT NULL,
      decided_by TEXT, decided_at TEXT, reason TEXT, consumed_at TEXT, consumed_by_step INTEGER, voided_at TEXT);
    CREATE TABLE IF NOT EXISTS wf_budget (run_id TEXT NOT NULL, step_seq INTEGER NOT NULL, attempt INTEGER NOT NULL, ceiling_json TEXT NOT NULL, allowance_json TEXT NOT NULL,
      used_json TEXT, outcome TEXT, model_input_sha256 TEXT, reserved_at TEXT NOT NULL, settled_at TEXT, PRIMARY KEY (run_id, step_seq, attempt));
    CREATE TABLE IF NOT EXISTS wf_inference (seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, step_seq INTEGER NOT NULL, attempt INTEGER NOT NULL,
      started_at TEXT NOT NULL, finished_at TEXT, elapsed_ms INTEGER, outcome TEXT);
    CREATE TABLE IF NOT EXISTS wf_outbox (run_id TEXT NOT NULL, step_seq INTEGER NOT NULL, payload_sha256 TEXT NOT NULL, body TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (run_id, step_seq));
    CREATE TABLE IF NOT EXISTS wf_idempotency (tenant TEXT NOT NULL, principal TEXT NOT NULL, route TEXT NOT NULL, key TEXT NOT NULL, request_sha256 TEXT NOT NULL,
      status INTEGER NOT NULL, response_json TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (tenant, principal, route, key));
    CREATE TABLE IF NOT EXISTS wf_schedule_slots (schedule_id TEXT NOT NULL, slot TEXT NOT NULL, status TEXT NOT NULL, run_id TEXT, tenant TEXT NOT NULL, detail TEXT, created_at TEXT NOT NULL, PRIMARY KEY (schedule_id, slot));
    CREATE TABLE IF NOT EXISTS wf_audit (seq INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, tenant TEXT, run_id TEXT, principal TEXT, event TEXT NOT NULL, detail TEXT);`);
  const cache = new Map();
  const q = sql => { let s = cache.get(sql); if (!s) { s = db.prepare(sql); cache.set(sql, s); } return s; };
  let depth = 0;
  function tx(fn) {
    if (depth) throw new Error('Nested transaction.');
    depth++;
    db.exec('BEGIN IMMEDIATE');
    try {
      const out = fn();
      if (out && typeof out.then === 'function') throw new Error('A transaction body must be synchronous.');
      db.exec('COMMIT');
      return out;
    } catch (e) { db.exec('ROLLBACK'); throw e; } finally { depth--; }
  }
  /** Conditional write: anything but exactly one changed row aborts the whole transaction. */
  const must = (result, what) => { if (result.changes !== 1) throw new Conflict(what); return result; };
  return { db, q, tx, must, faults, close: () => db.close() };
}
