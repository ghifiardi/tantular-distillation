// Deterministic, script-free HTML renderers. Every value shown comes from an exact claim's
// display text; no model builds these pages. All text is escaped.
import { LIMITATION } from './binder.mjs';

export const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const STYLE = `body{font:15px/1.5 system-ui,sans-serif;margin:0;color:#1b1f24;background:#fff}main{max-width:52rem;margin:0 auto;padding:1rem 1.25rem 2rem}
.banner{background:#7a1f1f;color:#fff;font-weight:700;letter-spacing:.04em;padding:.45rem 1rem;text-align:center}
h1{font-size:1.35rem;margin:1rem 0 .25rem}h2{font-size:1.05rem;margin:1.4rem 0 .4rem}small,.muted{color:#57606a}
table{border-collapse:collapse;width:100%;margin:.4rem 0}td,th{border-bottom:1px solid #d0d7de;padding:.35rem .4rem;text-align:left;vertical-align:top}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.kpi{font-size:1.9rem;font-weight:700;margin:.2rem 0}.tag{display:inline-block;border:1px solid #8c959f;border-radius:.3rem;padding:0 .35rem;font-size:.8rem;margin-right:.3rem}
.note{background:#f6f8fa;border-left:3px solid #8c959f;padding:.5rem .75rem;margin:.6rem 0}.warn{background:#fff8c5;border-left-color:#bf8700}code{font-size:.85em;word-break:break-all}`;
const page = (title, body) => `<!doctype html><html lang="id"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><title>${esc(title)}</title><style>${STYLE}</style></head><body><div class="banner">PROTOTIPE — DATA SINTETIS</div><main>${body}</main></body></html>`;

const KIND = { total_sum: 'Total', group_sum: 'Jumlah kelompok', group_share: 'Pangsa', group_rank: 'Peringkat', row_count: 'Baris dihitung', missing_count: 'Baris kosong' };
const claimRows = claims => claims.map(c => `<tr><td><code>${esc(c.claim_id)}</code></td><td>${esc(KIND[c.kind] ?? c.kind)}</td><td>${esc(c.group === 'all' ? 'semua' : c.group)}</td><td class="num">${esc(c.display.text)}</td></tr>`).join('');

export function narrativeBlock(n) {
  if (!n) return '';
  const who = n.authored_by === 'model'
    ? '<span class="tag">Ditulis model</span><span class="tag">Nilai dirender layanan</span>'
    : `<span class="tag">Teks layanan (deterministik)</span>${n.fallback ? `<span class="tag">alasan: ${esc(n.fallback.code)}</span>` : ''}`;
  return `<div class="note">${who}<p>${esc(n.rendered).replace(/\n/g, '<br>')}</p></div>${n.rejected_template ? `<p class="muted">Draf model ditolak oleh pengikat (<code>${esc(n.fallback?.code)}</code>) dan tidak dipakai.</p>` : ''}`;
}

export function renderFinanceDashboard({ report, sha }) {
  const total = report.claims.find(c => c.kind === 'total_sum');
  const groups = report.claims.filter(c => c.kind === 'group_sum');
  const share = g => report.claims.find(c => c.kind === 'group_share' && c.group === g)?.display.text ?? '—';
  const rank = g => report.claims.find(c => c.kind === 'group_rank' && c.group === g)?.display.text ?? '—';
  const a = report.reconciliation.row_accounting;
  const body = `<h1>Laporan Keuangan Terverifikasi</h1>
<small>Run <code>${esc(report.run_id)}</code> · sumber ${esc(report.source.name)} · periode ${esc(report.inputs.period.label)} (${esc(report.inputs.period.start)} s.d. ${esc(report.inputs.period.end)}, ${report.inputs.period.column ? 'difilter dari kolom ' + esc(report.inputs.period.column) : 'dinyatakan pemohon'}) · ${esc(report.inputs.currency)}, skala ${report.inputs.scale} · format angka ${esc(report.inputs.number_format)}</small>
<h2>Total ${esc(total.subject)}</h2><p class="kpi">${esc(total.display.text)}</p>
${groups.length ? `<h2>Per ${esc(report.inputs.group_column)}</h2><table><thead><tr><th>Kelompok</th><th>Jumlah</th><th>Pangsa</th><th>Peringkat</th></tr></thead><tbody>${groups.map(g => `<tr><td>${esc(g.group)}</td><td class="num">${esc(g.display.text)}</td><td class="num">${esc(share(g.group))}</td><td>${esc(rank(g.group))}</td></tr>`).join('')}</tbody></table>` : ''}
<h2>Rekonsiliasi</h2><table><tbody><tr><td>Jumlah kelompok = total</td><td>${report.reconciliation.sum_of_groups_equals_total ? 'ya' : 'tidak berlaku'}</td></tr>
<tr><td>Baris sumber</td><td class="num">${a.rows}</td></tr><tr><td>Dihitung</td><td class="num">${a.included}</td></tr><tr><td>Kosong</td><td class="num">${a.missing}</td></tr><tr><td>Di luar periode</td><td class="num">${a.out_of_period}</td></tr><tr><td>Ditolak</td><td class="num">${a.rejected}</td></tr></tbody></table>
${report.diagnostics.warnings.map(w => `<p class="note warn">${esc(w)}</p>`).join('')}
<h2>Klaim terverifikasi</h2><table><thead><tr><th>ID</th><th>Jenis</th><th>Kelompok</th><th>Nilai</th></tr></thead><tbody>${claimRows(report.claims)}</tbody></table>
<p class="muted">Semua nilai dihitung tepat (bilangan bulat satuan terkecil) oleh layanan dari teks sumber mentah. Halaman ini dirender deterministik; tidak ada model yang membangunnya. Laporan JSON: <code>finance_report.json</code> sha256 <code>${esc(sha)}</code>.</p>`;
  return page(`Laporan Keuangan — ${report.inputs.period.label}`, body);
}

export function renderExecutiveBrief({ run, input, inputSha, narrative, release }) {
  const total = input.claims.find(c => c.kind === 'total_sum');
  const body = `<h1>Ringkasan Eksekutif</h1>
<small>Run <code>${esc(run.id)}</code> · periode ${esc(total.period.label)} · draf internal untuk publikasi simulasi</small>
<h2>Narasi</h2>${narrativeBlock(narrative)}
<h2>Klaim yang dirilis ke Eksekutif</h2><table><thead><tr><th>ID</th><th>Jenis</th><th>Kelompok</th><th>Nilai</th></tr></thead><tbody>${claimRows(input.claims)}</tbody></table>
<h2>Jejak persetujuan</h2><table><tbody><tr><td>Rilis ke Eksekutif</td><td>disetujui oleh <code>${esc(release.decided_by)}</code> pada ${esc(release.decided_at)}; dikonsumsi ${esc(release.consumed_at)}</td></tr>
<tr><td>Input Eksekutif</td><td><code>exec_input.json</code> sha256 <code>${esc(inputSha)}</code></td></tr></tbody></table>
<p class="note">${esc(LIMITATION)}</p>`;
  return page(`Ringkasan Eksekutif — ${total.period.label}`, body);
}
