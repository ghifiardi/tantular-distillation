// Local persistence (SQLite via node:sqlite). Every read is scoped by owner; a row owned by
// another client is indistinguishable from a missing row.
import { DatabaseSync } from 'node:sqlite';
import { randomUUID } from 'node:crypto';

export const TERMINAL = ['succeeded', 'failed', 'cancelled'];

export function openStore(file) {
  const db = new DatabaseSync(file);
  db.exec(`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;
    CREATE TABLE IF NOT EXISTS sources (id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL, origin TEXT NOT NULL, profile TEXT NOT NULL, dataset TEXT NOT NULL, created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, owner TEXT NOT NULL, source_id TEXT NOT NULL, status TEXT NOT NULL, request TEXT NOT NULL, result TEXT, error TEXT, created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);
    CREATE TABLE IF NOT EXISTS artifacts (task_id TEXT NOT NULL, name TEXT NOT NULL, media_type TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY (task_id, name));
    CREATE TABLE IF NOT EXISTS audit (seq INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, client TEXT, event TEXT NOT NULL, task_id TEXT, detail TEXT);`);
  const now = () => new Date().toISOString();
  const json = v => (v === null || v === undefined ? null : JSON.stringify(v));
  const parse = v => (v === null || v === undefined ? null : JSON.parse(v));
  const task = r => r && ({ id: r.id, owner: r.owner, source_id: r.source_id, status: r.status, request: parse(r.request), result: parse(r.result), error: parse(r.error), created_at: r.created_at, started_at: r.started_at, finished_at: r.finished_at });
  const q = (sql) => db.prepare(sql);
  return {
    close: () => db.close(),
    audit(client, event, taskId = null, detail = null) { q('INSERT INTO audit (at, client, event, task_id, detail) VALUES (?,?,?,?,?)').run(now(), client, event, taskId, detail === null ? null : String(detail).slice(0, 300)); },
    auditRows: () => q('SELECT * FROM audit ORDER BY seq').all(),
    addSource({ owner, name, kind, origin, profile, dataset }) {
      const id = `src_${randomUUID()}`;
      q('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)').run(id, owner, name, kind, origin, JSON.stringify(profile), JSON.stringify(dataset), now());
      return id;
    },
    countSources: owner => q('SELECT COUNT(*) AS n FROM sources WHERE owner = ?').get(owner).n,
    source(owner, id) {
      const r = q('SELECT * FROM sources WHERE id = ? AND owner = ?').get(id, owner);
      return r && { id: r.id, name: r.name, kind: r.kind, origin: r.origin, profile: parse(r.profile), dataset: parse(r.dataset), created_at: r.created_at };
    },
    addTask({ owner, source_id, request }) {
      const id = `task_${randomUUID()}`;
      q('INSERT INTO tasks (id, owner, source_id, status, request, created_at) VALUES (?,?,?,?,?,?)').run(id, owner, source_id, 'queued', JSON.stringify(request), now());
      return id;
    },
    task: (owner, id) => task(q('SELECT * FROM tasks WHERE id = ? AND owner = ?').get(id, owner)),
    // Internal (worker) access: ownership was established when the task was accepted.
    taskById: id => task(q('SELECT * FROM tasks WHERE id = ?').get(id)),
    sourceById(id) { const r = q('SELECT * FROM sources WHERE id = ?').get(id); return r && { id: r.id, owner: r.owner, name: r.name, kind: r.kind, dataset: parse(r.dataset) }; },
    activeCount: owner => q("SELECT COUNT(*) AS n FROM tasks WHERE owner = ? AND status IN ('queued','running')").get(owner).n,
    queuedCount: () => q("SELECT COUNT(*) AS n FROM tasks WHERE status = 'queued'").get().n,
    queuedIds: () => q("SELECT id FROM tasks WHERE status = 'queued' ORDER BY created_at, rowid").all().map(r => r.id),
    // Conditional transitions: a cancelled task can never be overwritten by a late worker result.
    start: id => q("UPDATE tasks SET status = 'running', started_at = ? WHERE id = ? AND status = 'queued'").run(now(), id).changes === 1,
    finish(id, status, { result = null, error = null } = {}) {
      return q("UPDATE tasks SET status = ?, result = ?, error = ?, finished_at = ? WHERE id = ? AND status IN ('queued','running')").run(status, json(result), json(error), now(), id).changes === 1;
    },
    // Restart recovery: running work is failed, never replayed. Returns the ids that were interrupted.
    failInterrupted() {
      const ids = q("SELECT id, owner FROM tasks WHERE status = 'running'").all();
      for (const { id } of ids) this.finish(id, 'failed', { error: { code: 'interrupted_by_restart', message: 'The service restarted while this task was running. It was not replayed; submit it again.' } });
      return ids;
    },
    putArtifact: (taskId, name, mediaType, body) => q('INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?)').run(taskId, name, mediaType, body),
    artifact(owner, taskId, name) {
      return q('SELECT a.name, a.media_type, a.body FROM artifacts a JOIN tasks t ON t.id = a.task_id WHERE a.task_id = ? AND a.name = ? AND t.owner = ?').get(taskId, name, owner);
    },
    artifactNames: taskId => q('SELECT name, media_type FROM artifacts WHERE task_id = ? ORDER BY name').all(taskId),
  };
}
