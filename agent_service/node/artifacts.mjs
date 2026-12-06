// Static, script-free HTML report rendered from the validated dashboard spec and tool-computed
// results. It is a report, not an interactive dashboard: the interactive renderer lives in the
// dashboard app, which can load dashboard.json.
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = v => v === null || v === undefined ? '—' : new Intl.NumberFormat('en', { maximumFractionDigits: 2 }).format(v);

export function renderReport({ taskId, source, dashboard, warnings }) {
  const sections = dashboard.spec.widgets.map((w, i) => {
    const r = dashboard.results[i];
    let body;
    if (w.type === 'kpi') body = `<p class="kpi">${esc(fmt(r.rows[0]?.value))}</p>`;
    else if (w.type === 'table') body = `<table><thead><tr><th>Group</th><th>Value</th></tr></thead><tbody>${r.rows.map(x => `<tr><td>${esc(x.label)}</td><td>${esc(fmt(x.value))}</td></tr>`).join('')}</tbody></table>`;
    else {
      const max = Math.max(...r.rows.map(x => Math.abs(x.value ?? 0)), 0) || 1;
      body = r.rows.map(x => `<div class="bar"><span>${esc(x.label)}</span><i style="width:${Math.round(Math.abs(x.value ?? 0) / max * 100)}%"></i><b>${esc(fmt(x.value))}</b></div>`).join('');
    }
    return `<section><h2>${esc(w.title)}</h2>${body}${r.truncated ? '<p class="warn">Limited to the first rows of this result.</p>' : ''}</section>`;
  }).join('');
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><title>${esc(dashboard.spec.title)}</title><style>
body{font:15px system-ui,sans-serif;margin:2rem auto;max-width:48rem;padding:0 1rem;color:#1a1a1a}section{margin:1.5rem 0}.kpi{font-size:2rem;margin:.2rem 0}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:.3rem;text-align:left}.bar{display:flex;align-items:center;gap:.5rem;margin:.2rem 0}.bar span{width:30%}.bar i{height:.9rem;background:#2b6cb0;display:block}.warn{color:#9c4221}small{color:#555}</style></head><body>
<h1>${esc(dashboard.spec.title)}</h1><small>Static report · task ${esc(taskId)} · source ${esc(source.name)} (${source.rows} rows). Values are computed by local tools from the stored source; not an interactive dashboard.</small>
${warnings.map(w => `<p class="warn">${esc(w)}</p>`).join('')}${sections}</body></html>`;
}
