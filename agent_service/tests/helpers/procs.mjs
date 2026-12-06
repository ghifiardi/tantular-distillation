// Tracks processes spawned by process-level tests and stops them even when a test fails or times out,
// so a failing test can never leave a supervisor or service running (SIGTERM, then SIGKILL after 3 s).
const tracked = new Set();
export const track = child => { tracked.add(child); child.on('exit', () => tracked.delete(child)); return child; };
export async function stopTracked() {
  const live = [...tracked].filter(c => c.exitCode === null && c.signalCode === null);
  for (const c of live) { try { c.kill('SIGTERM'); } catch { /* gone */ } }
  const deadline = Date.now() + 3000;
  while (Date.now() < deadline && live.some(c => c.exitCode === null && c.signalCode === null)) await new Promise(r => setTimeout(r, 50));
  for (const c of live) if (c.exitCode === null && c.signalCode === null) { try { c.kill('SIGKILL'); } catch { /* gone */ } }
}
