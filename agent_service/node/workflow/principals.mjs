// Principal registry: {id, tenant, roles}. Read from the same AGENT_CLIENTS_FILE as v1
// (extra fields tenant/roles; v1 ignores them). Re-read when the file changes, so removing a role
// revokes it for queued and future actions. Approver is never implied.
import { readFileSync, statSync } from 'node:fs';

export const ROLES = Object.freeze(['requester', 'approver', 'viewer']);
const ID = /^[a-z0-9_-]{1,40}$/;
const legacy = id => ({ id, tenant: id, roles: ['requester', 'viewer'], legacy: true });

function parse(raw) {
  const out = new Map();
  for (const c of raw.clients ?? []) {
    if (!ID.test(c.id ?? '')) throw new Error('principal id must match [a-z0-9_-]{1,40}');
    if (c.tenant === undefined && c.roles === undefined) { out.set(c.id, legacy(c.id)); continue; }
    if (!ID.test(c.tenant ?? '') || !Array.isArray(c.roles) || c.roles.some(r => !ROLES.includes(r))) throw new Error(`principal ${c.id}: tenant ([a-z0-9_-]) and roles ⊆ ${ROLES.join(',')} are required together`);
    out.set(c.id, { id: c.id, tenant: c.tenant, roles: [...new Set(c.roles)] });
  }
  return out;
}

/** In-memory registry (tests, or no file). */
export function staticPrincipals(list = []) {
  const map = new Map(list.map(p => [p.id, { id: p.id, tenant: p.tenant, roles: [...p.roles] }]));
  return {
    get: id => map.get(id) ?? legacy(id),
    set: (id, p) => map.set(id, { id, ...p }),
    revoke(id, role) { const p = map.get(id); if (p) p.roles = p.roles.filter(r => r !== role); },
  };
}

export function filePrincipals(file) {
  let map = new Map(), mtime = -1, checked = 0;
  const load = () => {
    const now = Date.now(); if (now - checked < 1000) return; checked = now;
    const m = statSync(file).mtimeMs; if (m === mtime) return;
    map = parse(JSON.parse(readFileSync(file, 'utf8'))); mtime = m;
  };
  load();
  return { get(id) { try { load(); } catch { /* keep the last good registry */ } return map.get(id) ?? legacy(id); } };
}
