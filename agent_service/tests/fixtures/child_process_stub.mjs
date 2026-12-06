// Test stub child for the supervisor tests. Records lifecycle events to CHILD_LOG.
// CHILD_LIFE_MS: exit 1 after this many ms (simulated crash). CHILD_IGNORE_TERM=1: ignore SIGTERM.
import { appendFileSync } from 'node:fs';
const log = e => appendFileSync(process.env.CHILD_LOG, `${JSON.stringify({ pid: process.pid, event: e, t: Date.now() })}\n`);
log('start');
process.on('SIGTERM', () => { log('term'); if (process.env.CHILD_IGNORE_TERM !== '1') process.exit(0); });
const life = Number(process.env.CHILD_LIFE_MS ?? 60_000);
setTimeout(() => { log('crash'); process.exit(1); }, life);
setInterval(() => {}, 1000);
