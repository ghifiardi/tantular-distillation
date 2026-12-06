// Prototype UI for the implemented workflow APIs. No optimistic state: every view is rendered
// from a server response, and every server error is shown verbatim. The access key lives only
// in this closure (never in storage, URLs or cookies). All data is inserted as text, never HTML.
'use strict';
(() => {
  let key = null, me = null, currentRun = null, poll = null, fixtures = [], source = null, workflowInfo = null;
  const $ = id => document.getElementById(id);
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) { if (k === 'class') el.className = v; else if (k.startsWith('on')) el.addEventListener(k.slice(2), v); else if (v !== false && v != null) el.setAttribute(k, v === true ? '' : v); }
    for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    return el;
  };
  const clear = el => { while (el.firstChild) el.firstChild.remove(); return el; };
  const short = s => (s ? `${s.slice(0, 12)}…` : '—');
  const when = s => (s ? new Date(s).toLocaleString('id-ID', { dateStyle: 'short', timeStyle: 'medium' }) : '—');
  const STATUS = { queued: 'antre', running: 'berjalan', awaiting_approval: 'menunggu persetujuan', succeeded: 'selesai', failed: 'gagal', cancelled: 'dibatalkan', pending: 'menunggu', requested: 'diminta', approved: 'disetujui', rejected: 'ditolak', expired: 'kedaluwarsa', consumed: 'dipakai', void: 'batal', none: '—', verified: 'terverifikasi', released: 'dirilis ke Eksekutif', published: 'dipublikasikan (simulasi)' };
  const pill = s => h('span', { class: `pill s-${s}` }, STATUS[s] ?? s);
  const STEP = { compute_finance: 'Hitung keuangan (tepat)', finance_narrative: 'Narasi Keuangan', build_exec_input: 'Siapkan input Eksekutif', gate_release_to_exec: 'Gerbang: rilis ke Eksekutif', exec_narrative: 'Narasi Eksekutif', render_brief: 'Render ringkasan', gate_publish_internal: 'Gerbang: publikasi internal (simulasi)' };

  class ApiError extends Error { constructor(status, body) { super(body?.error ?? `HTTP ${status}`); this.status = status; this.code = body?.code; } }
  async function api(method, path, body, headers = {}) {
    const res = await fetch(path, { method, headers: { authorization: `Bearer ${key}`, ...(body !== undefined ? { 'content-type': 'application/json' } : {}), ...headers }, body: body === undefined ? undefined : JSON.stringify(body), cache: 'no-store', credentials: 'omit' });
    const text = await res.text();
    let json = null; try { json = JSON.parse(text); } catch { /* not JSON */ }
    if (!res.ok) throw new ApiError(res.status, json);
    return json ?? text;
  }
  const showError = (el, e) => { el.hidden = false; el.textContent = e instanceof ApiError ? `${e.status} ${e.code ?? ''}: ${e.message}` : String(e?.message ?? e); };
  const hideError = el => { el.hidden = true; el.textContent = ''; };
  const idem = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2));

  // ---- login -----------------------------------------------------------------------------------
  $('login-form').addEventListener('submit', async ev => {
    ev.preventDefault(); hideError($('login-error'));
    key = $('key').value.trim(); $('key').value = '';
    try {
      me = await api('GET', '/v1/whoami');
      workflowInfo = (await api('GET', '/v1/workflows')).workflows[0];
    } catch (e) { key = null; return showError($('login-error'), e); }
    $('login').hidden = true; $('tabs').hidden = false; $('who').hidden = false;
    clear($('who')).append('Masuk sebagai ', h('b', {}, me.principal), ` · tenant ${me.tenant} · peran: ${me.roles.join(', ')}`);
    for (const b of document.querySelectorAll('#tabs button')) { if (b.dataset.role && !me.roles.includes(b.dataset.role)) b.hidden = true; b.addEventListener('click', () => show(b.dataset.tab)); }
    show(me.roles.includes('requester') ? 'new' : me.roles.includes('approver') ? 'approvals' : 'runs');
  });

  function show(tab, runId) {
    for (const t of ['new', 'runs', 'approvals']) $(`tab-${t}`).hidden = t !== tab;
    $('run').hidden = tab !== 'run';
    for (const b of document.querySelectorAll('#tabs button')) b.classList.toggle('on', b.dataset.tab === tab);
    clearInterval(poll); poll = null;
    if (tab === 'new') loadFixtures();
    if (tab === 'runs') loadRuns();
    if (tab === 'approvals') { loadApprovals(); poll = setInterval(loadApprovals, 3000); }
    if (tab === 'run') { currentRun = runId; loadRun(); poll = setInterval(loadRun, 1500); }
  }

  // ---- new run -----------------------------------------------------------------------------------
  async function loadFixtures() {
    hideError($('new-error'));
    try { fixtures = (await api('GET', '/v1/workflow-fixtures')).fixtures; } catch (e) { return showError($('new-error'), e); }
    const sel = clear($('fixture'));
    for (const f of fixtures) sel.append(h('option', { value: f.id }, f.title));
    sel.onchange = () => { $('fixture-preview').textContent = fixtures.find(f => f.id === sel.value)?.preview ?? ''; };
    sel.onchange();
    const on = workflowInfo?.inference?.enabled;
    $('inference-note').textContent = on ? 'Inferensi model aktif di layanan ini dengan batas permintaan yang ketat.' : 'Inferensi model NONAKTIF di layanan ini: narasi memakai teks layanan berlabel.';
  }
  $('source-form').addEventListener('submit', async ev => {
    ev.preventDefault(); hideError($('new-error'));
    try {
      const file = $('upload').files[0];
      let body;
      if (file) {
        if (!$('synthetic').checked) throw new Error('Centang pernyataan data sintetis untuk unggahan CSV.');
        body = { name: file.name, format: 'csv', content: await file.text(), synthetic: true };
      } else body = { fixture_id: $('fixture').value };
      source = await api('POST', '/v1/workflow-sources', body);
    } catch (e) { return showError($('new-error'), e); }
    const cols = source.profile.columns.map(c => c.name);
    const fill = (id, opts, blank) => { const s = clear($(id)); if (blank) s.append(h('option', { value: '' }, blank)); for (const c of opts) s.append(h('option', { value: c }, c)); };
    fill('amount_column', cols, '— pilih —'); fill('group_column', cols, '(tanpa pengelompokan)'); fill('pcolumn', cols, '(periode dinyatakan, tanpa filter)');
    $('source-info').textContent = `Sumber ${source.name} (${source.id}) · ${source.profile.rowCount} baris · kolom: ${cols.join(', ')}`;
    const f = fixtures.find(x => x.id === $('fixture').value);
    const s = !$('upload').files[0] && f ? f.suggested : null;
    // Fixture suggestions are shown pre-filled but remain explicit, editable choices.
    $('amount_column').value = s?.amount_column ?? ''; $('group_column').value = s?.group_column ?? ''; $('currency').value = s?.currency ?? '';
    $('scale').value = String(s?.scale ?? 2); $('number_format').value = s?.number_format ?? ''; $('display_locale').value = s?.display_locale ?? 'id-ID';
    $('pstart').value = s?.period.start ?? ''; $('pend').value = s?.period.end ?? ''; $('plabel').value = s?.period.label ?? ''; $('pcolumn').value = s?.period.column ?? '';
    $('run-form').hidden = false;
  });
  $('run-form').addEventListener('submit', async ev => {
    ev.preventDefault(); hideError($('new-error'));
    const nfin = $('nfin').checked, nexec = $('nexec').checked;
    const body = { source_id: source.id, amount_column: $('amount_column').value, group_column: $('group_column').value || null, currency: $('currency').value.trim(),
      scale: Number($('scale').value), number_format: $('number_format').value, display_locale: $('display_locale').value,
      period: { start: $('pstart').value, end: $('pend').value, label: $('plabel').value, column: $('pcolumn').value || null },
      narrative: { finance: nfin, executive: nexec }, ...(nfin || nexec ? { consent: { model_inference: $('consent').checked } } : {}) };
    try { const run = await api('POST', '/v1/workflow-runs', body, { 'idempotency-key': idem() }); show('run', run.id); }
    catch (e) { showError($('new-error'), e); }
  });

  // ---- lists ---------------------------------------------------------------------------------------
  async function loadRuns() {
    const tb = clear($('runs-body'));
    try {
      for (const r of (await api('GET', '/v1/workflow-runs')).runs) tb.append(h('tr', { class: 'click', onclick: () => show('run', r.id) }, h('td', {}, h('code', {}, r.id)), h('td', {}, r.period), h('td', {}, pill(r.status)), h('td', {}, pill(r.deliverable_status)), h('td', {}, r.requested_by), h('td', {}, when(r.created_at))));
    } catch (e) { tb.append(h('tr', {}, h('td', { colspan: 6, class: 'error' }, e.message))); }
  }
  async function loadApprovals() {
    const box = $('approvals-body');
    let list;
    try { list = (await api('GET', '/v1/approvals')).approvals; } catch (e) { clear(box).append(h('p', { class: 'error' }, e.message)); return; }
    const pending = list.filter(a => a.status === 'requested'), done = list.filter(a => a.status !== 'requested').slice(0, 10);
    // Keep an open decision form intact while polling.
    if (box.querySelector('textarea:focus')) return;
    clear(box);
    if (!pending.length) box.append(h('p', { class: 'muted' }, 'Tidak ada permintaan persetujuan yang menunggu.'));
    for (const a of pending) box.append(approvalCard(a, true));
    if (done.length) { box.append(h('h2', {}, 'Keputusan terakhir')); for (const a of done) box.append(approvalCard(a, false)); }
  }
  const ACTION = { release_to_executive: 'Rilis hasil Keuangan terverifikasi ke Eksekutif', publish_internal: 'Publikasi internal (outbox simulasi)' };
  function approvalCard(a, actionable) {
    const err = h('p', { class: 'error', hidden: true });
    const reason = h('textarea', { maxlength: 500, placeholder: 'Alasan (opsional, wajib dipertimbangkan saat menolak)' });
    const decide = async decision => {
      hideError(err);
      try { await api('POST', `/v1/approvals/${a.id}/decision`, { decision, payload_sha256: a.payload_sha256, ...(reason.value.trim() ? { reason: reason.value.trim() } : {}) }, { 'idempotency-key': idem() }); loadApprovals(); }
      catch (e) { showError(err, e); }
    };
    const p = a.payload;
    const bindings = h('dl', { class: 'kv' }, Object.entries(p.bindings).flatMap(([n, s]) => [h('dt', {}, n), h('dd', {}, h('code', {}, s), ' ', h('button', { class: 'secondary', type: 'button', onclick: () => openArtifact(a.run_id, n) }, 'Lihat'))]));
    return h('div', { class: 'approval' },
      h('h3', {}, ACTION[a.action] ?? a.action, ' ', pill(a.status)),
      h('dl', { class: 'kv' }, h('dt', {}, 'Run'), h('dd', {}, h('code', {}, a.run_id)), h('dt', {}, 'Pemohon'), h('dd', {}, a.requested_by), h('dt', {}, 'Kedaluwarsa'), h('dd', {}, when(a.expires_at)),
        h('dt', {}, 'Digest payload'), h('dd', {}, h('code', {}, a.payload_sha256)),
        ...(p.model_input_sha256 !== undefined ? [h('dt', {}, 'Input model Eksekutif'), h('dd', {}, p.model_input_sha256 ? h('code', {}, p.model_input_sha256) : 'tidak ada (narasi model nonaktif)'),
          h('dt', {}, 'Batas eksekusi'), h('dd', {}, p.execution_ceilings?.exec_narrative ? `≤${p.execution_ceilings.exec_narrative.model_calls} panggilan model, ≤${p.execution_ceilings.exec_narrative.tool_calls} panggilan alat, ≤${p.execution_ceilings.exec_narrative.seconds} detik` : '—')] : []),
        ...(a.decided_by ? [h('dt', {}, 'Diputuskan'), h('dd', {}, `${a.decided_by} · ${when(a.decided_at)}${a.reason ? ` · “${a.reason}”` : ''}`)] : [])),
      h('p', { class: 'muted' }, 'Artefak yang diikat:'), bindings,
      actionable ? h('div', {}, reason, h('button', { type: 'button', onclick: () => decide('approve') }, 'Setujui payload ini'), h('button', { type: 'button', class: 'danger', onclick: () => decide('reject') }, 'Tolak'), err) : null,
      h('p', {}, h('button', { type: 'button', class: 'secondary', onclick: () => show('run', a.run_id) }, 'Buka run')));
  }

  // ---- run detail -------------------------------------------------------------------------------------
  async function fetchArtifact(runId, name) {
    const res = await fetch(`/v1/workflow-runs/${runId}/artifacts/${name}`, { headers: { authorization: `Bearer ${key}` }, cache: 'no-store', credentials: 'omit' });
    if (!res.ok) throw new ApiError(res.status, await res.json().catch(() => null));
    return { type: res.headers.get('content-type'), text: await res.text(), sha: res.headers.get('x-artifact-sha256') };
  }
  async function openArtifact(runId, name) {
    try {
      const a = await fetchArtifact(runId, name);
      const url = URL.createObjectURL(new Blob([a.text], { type: a.type.startsWith('text/html') ? 'text/html' : 'text/plain' }));
      const w = window.open(url, '_blank', 'noopener'); if (!w) location.assign(url);
    } catch (e) { alert(`${e.status ?? ''} ${e.message}`); }
  }
  const frames = new Map();
  async function frame(runId, name, title, sha) {
    const cacheKey = `${runId}/${name}/${sha}`;
    let el = frames.get(cacheKey);
    if (!el) {
      const a = await fetchArtifact(runId, name);
      // Sandboxed, script-less frame over a blob URL; artifacts carry their own CSP as well.
      el = h('div', {}, h('h2', {}, title), h('iframe', { class: 'artifact', sandbox: '', title, src: URL.createObjectURL(new Blob([a.text], { type: 'text/html' })) }));
      frames.set(cacheKey, el);
    }
    return el;
  }
  async function narrative(runId, name, title) {
    const n = JSON.parse((await fetchArtifact(runId, name)).text);
    const tags = n.authored_by === 'model' ? ['Ditulis model', 'Nilai dirender layanan'] : ['Teks layanan (deterministik)', ...(n.fallback ? [`alasan: ${n.fallback.code}`] : [])];
    return h('div', {}, h('h2', {}, title), h('div', { class: 'note' }, h('p', {}, tags.map(t => h('span', { class: 'pill' }, t)).flatMap(x => [x, ' '])), ...n.rendered.split('\n').map(l => h('p', {}, l))),
      n.rejected_template ? h('p', { class: 'muted' }, `Draf model ditolak pengikat (${n.fallback.code}${n.fallback.sentence ? `: “${n.fallback.sentence}”` : ''}) dan tidak dipakai.`) : null,
      h('p', { class: 'muted' }, n.limitation));
  }
  async function loadRun() {
    const id = currentRun; hideError($('run-error'));
    let r, events;
    try { r = await api('GET', `/v1/workflow-runs/${id}`); events = (await api('GET', `/v1/workflow-runs/${id}/audit`)).events; }
    catch (e) { return showError($('run-error'), e); }
    if (id !== currentRun) return;
    $('run-id').textContent = r.id;
    clear($('run-status')).append('Status ', pill(r.status), ' · deliverable ', pill(r.deliverable_status), ` · periode ${r.inputs.period.label} · ${r.inputs.currency} skala ${r.inputs.scale} · format ${r.inputs.number_format}`);
    if (r.error) showError($('run-error'), new Error(`Langkah ${r.error.step}: ${r.error.code} — ${r.error.message ?? ''}`));
    $('cancel').hidden = !me.roles.includes('requester') || ['succeeded', 'failed', 'cancelled'].includes(r.status);
    $('retry').hidden = !me.roles.includes('requester') || !r.retry.allowed;
    const sb = clear($('steps-body'));
    for (const s of r.steps) sb.append(h('tr', {}, h('td', {}, s.seq), h('td', {}, STEP[s.name] ?? s.name), h('td', {}, s.kind), h('td', {}, pill(s.status)), h('td', {}, s.attempt || '—'), h('td', {}, s.error ? `${s.error.code}` : s.fallback_reason ?? '')));
    // Rebuild the rendered views only when the current artifacts change: re-attaching an iframe reloads it.
    const viewsKey = `${r.id}|${r.artifacts.filter(a => !a.superseded).map(a => a.sha256).join(',')}`;
    const views = $('views'), parts = [];
    if (views.dataset.key !== viewsKey) try {
      const art = n => r.artifacts.find(a => a.name === n && !a.superseded);
      if (art('finance_dashboard.html')) parts.push(await frame(r.id, 'finance_dashboard.html', 'Laporan Keuangan terverifikasi', art('finance_dashboard.html').sha256));
      if (art('finance_narrative.json')) parts.push(await narrative(r.id, 'finance_narrative.json', 'Narasi Keuangan'));
      if (art('exec_narrative.json')) parts.push(await narrative(r.id, 'exec_narrative.json', 'Narasi Eksekutif'));
      if (art('executive_brief.html')) parts.push(await frame(r.id, 'executive_brief.html', 'Ringkasan Eksekutif', art('executive_brief.html').sha256));
      clear(views).append(...parts); views.dataset.key = viewsKey;
    } catch (e) { clear(views).append(h('p', { class: 'error' }, e.message)); }
    const ab = clear($('artifacts-body'));
    for (const a of r.artifacts) ab.append(h('tr', {}, h('td', {}, a.name, a.superseded ? ' (diganti)' : ''), h('td', {}, `${a.step_seq} · #${a.attempt}`), h('td', {}, h('code', { title: a.sha256 }, short(a.sha256))), h('td', {}, a.authorization ? `rilis ${short(a.authorization.approval_id)}` : '—'),
      h('td', {}, a.url ? h('button', { class: 'secondary', type: 'button', onclick: () => openArtifact(r.id, a.name) }, 'Buka') : '')));
    clear($('run-approvals')).append(...(r.approvals.length ? r.approvals.map(a => h('p', {}, `Gerbang ${a.gate} · ${ACTION[a.action] ?? a.action} · `, pill(a.status), a.decided_by ? ` · ${a.decided_by} ${when(a.decided_at)}` : '', a.consumed_at ? ` · dipakai ${when(a.consumed_at)}` : '', ' · payload ', h('code', {}, short(a.payload_sha256)))) : [h('p', { class: 'muted' }, 'Belum ada.')]));
    const b = r.budget;
    clear($('budget')).append(h('p', {}, `Amplop run: ${b.envelope.model_calls} panggilan model, ${b.envelope.tool_calls} panggilan alat, ${b.envelope.seconds} detik · terpakai ${b.spent.model_calls}/${b.spent.tool_calls}/${b.spent.seconds} · sisa ${b.remaining.model_calls}/${b.remaining.tool_calls}/${b.remaining.seconds} · token: tidak diketahui`),
      ...b.attempts.map(t => h('p', { class: 'muted' }, `Langkah ${t.step_seq} percobaan ${t.attempt}: batas ${JSON.stringify(t.ceiling)} · jatah ${JSON.stringify(t.allowance)} · terpakai ${t.used ? JSON.stringify(t.used) : '(berjalan)'} · ${t.outcome ?? ''} · input ${short(t.model_input_sha256)}`)));
    clear($('outbox')).append(...(r.outbox.length ? r.outbox.map(o => h('p', {}, `Langkah ${o.step_seq} · payload `, h('code', {}, o.payload_sha256), ` · ${when(o.created_at)} · kanal simulated:internal (tidak ada pesan eksternal)`)) : [h('p', { class: 'muted' }, 'Kosong.')]));
    const tb = clear($('audit-body'));
    for (const e of events) tb.append(h('tr', {}, h('td', {}, e.seq), h('td', {}, when(e.at)), h('td', {}, e.principal ?? 'layanan'), h('td', {}, e.event), h('td', {}, h('code', {}, e.detail ?? ''))));
    if (['succeeded', 'failed', 'cancelled'].includes(r.status)) { clearInterval(poll); poll = null; }
  }
  $('cancel').addEventListener('click', async () => {
    if (!confirm('Batalkan alur ini? Langkah yang menunggu dan persetujuan yang belum dipakai akan dibatalkan.')) return;
    try { await api('POST', `/v1/workflow-runs/${currentRun}/cancel`); loadRun(); } catch (e) { showError($('run-error'), e); }
  });
  $('retry').addEventListener('click', async () => {
    try { await api('POST', `/v1/workflow-runs/${currentRun}/steps/5/retry`, {}); loadRun(); if (!poll) poll = setInterval(loadRun, 1500); } catch (e) { showError($('run-error'), e); }
  });
})();
