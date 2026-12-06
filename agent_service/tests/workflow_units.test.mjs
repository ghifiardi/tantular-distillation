// Unit fixtures for the exact-money core, numeric bounds, canonical form and the narrative binder.
// Offline and deterministic: no server, no model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { parseCsvAmount, parseXlsxNumericLexical, formatMinor, formatShare, BOUNDS } from '../node/workflow/money.mjs';
import { canonical, digest } from '../node/workflow/canonical.mjs';
import { tokenizeCsv, checkAgainstDataset } from '../node/workflow/csvraw.mjs';
import { computeFinance } from '../node/workflow/claims.mjs';
import { bindNarrative, serviceTemplate } from '../node/workflow/binder.mjs';
import { renderFinanceDashboard } from '../node/workflow/render.mjs';
import { parseCSV } from '../../Landing Page Tantular/site/public/dashboard/core.mjs';

const code = (fn) => { try { fn(); return 'ok'; } catch (e) { return e.code ?? e.message; } };
const INPUTS = { amount_column: 'revenue', group_column: 'region', currency: 'IDR', scale: 2, number_format: 'en', display_locale: 'id-ID',
  period: { start: '2026-11-01', end: '2026-11-30', label: 'November 2026', column: null } };
const BASE = 'region,revenue,note\nJakarta,100,SECRET-ROW-7731\nBandung,50,x\nJakarta,25.5,y\nSurabaya,10,z\n';
const finance = (csv, over = {}) => { const tok = tokenizeCsv(csv), ds = parseCSV(csv); checkAgainstDataset(tok, ds); return computeFinance(tok, { ...INPUTS, ...over }, ds); };
const claim = (r, kind, group = 'all') => r.claims.find(c => c.kind === kind && c.group === group);

test('CSV-01/02/03 exact sums: baseline 18550, ten 0.10 = 100, 2^53+1 kept exactly; float shown only as diagnostic', () => {
  const r = finance(BASE);
  assert.equal(claim(r, 'total_sum').value.minor, '18550');
  assert.equal(claim(r, 'total_sum').display.text, 'Rp185,50');
  assert.deepEqual(['Bandung', 'Jakarta', 'Surabaya'].map(g => claim(r, 'group_sum', g).value.minor), ['5000', '12550', '1000']);
  assert.deepEqual(['Bandung', 'Jakarta', 'Surabaya'].map(g => claim(r, 'group_rank', g).value.position), [2, 1, 3]);
  const ten = finance(`region,revenue\n${'A,0.10\n'.repeat(10)}`);
  assert.equal(claim(ten, 'total_sum').value.minor, '100');
  assert.equal(ten.float_crosscheck[0].float_value_text, '0.9999999999999999');
  const big = finance('region,revenue\nA,9007199254740993\n', { scale: 0 });
  assert.equal(claim(big, 'total_sum').value.minor, '9007199254740993');
  assert.equal(big.float_crosscheck[0].float_value_text, '9007199254740992');
});

test('CSV-04..08 grammar is declared, strict and never rounds', () => {
  assert.equal(code(() => parseCsvAmount('10.005', 'en', 2)), 'scale_exceeded');
  assert.equal(code(() => parseCsvAmount('10.50', 'en', 1)), 'scale_exceeded', 'excess places are refused even when zero');
  assert.equal(parseCsvAmount('1.000.000', 'id-ID', 2), 100000000n);
  assert.equal(parseCsvAmount('2.500.000,50', 'id-ID', 2), 250000050n);
  assert.equal(code(() => parseCsvAmount('1.000.000', 'en', 2)), 'amount_grammar');
  assert.equal(parseCsvAmount('1.000', 'id-ID', 2), 100000n);
  assert.equal(code(() => parseCsvAmount('1.000', 'en', 2)), 'scale_exceeded', 'under en a lone 1.000 has three decimals');
  assert.equal(parseCsvAmount('1.000', 'en', 3), 1000n, 'one unit at scale 3 (core.mjs would read the number 1)');
  assert.equal(code(() => parseCsvAmount('1,000', 'id-ID', 2)), 'scale_exceeded', 'an en thousand declared as id-ID is refused, not read as 1');
  for (const bad of ['1e3', '+5', '(5)', 'Rp 5', '5 000', '1,000.5,0', '0x10', '١٢٣', '1_000', '.5', '5.']) assert.equal(code(() => parseCsvAmount(bad, 'en', 2)), 'amount_grammar', bad);
  assert.equal(parseCsvAmount('  ', 'en', 2), null);
  assert.equal(parseCsvAmount('-25.50', 'en', 2), -2550n);
});

test('numeric pre-allocation bounds: lexical length, integer digits and magnitude are checked before BigInt', () => {
  assert.equal(code(() => parseCsvAmount('1'.repeat(BOUNDS.csvMaxLexical + 1), 'en', 0)), 'amount_lexical_too_long');
  assert.equal(code(() => parseCsvAmount('1'.repeat(10_000_000), 'en', 0)), 'amount_lexical_too_long', 'a 10 MB digit string is refused by length, without a regex pass or BigInt');
  assert.equal(code(() => parseCsvAmount('1'.repeat(20), 'en', 0)), 'amount_out_of_range');
  assert.equal(code(() => parseCsvAmount('1000000000000000001', 'en', 0)), 'amount_out_of_range');
  assert.equal(parseCsvAmount('1000000000000000000', 'en', 0), 10n ** 18n);
  assert.equal(code(() => finance('region,revenue\nA,999999999999999999\nA,999999999999999999\n', { scale: 0 })), 'amount_out_of_range', 'running sums are bounded');
});

test('XL fixtures (designed, not yet wired): exponent, mantissa and magnitude bounds before 10^n', () => {
  assert.equal(parseXlsxNumericLexical('125.5', 2), 12550n);
  assert.equal(parseXlsxNumericLexical('1.5E3', 2), 150000n);
  assert.equal(parseXlsxNumericLexical('1000', 2), 100000n);
  assert.equal(parseXlsxNumericLexical('12.5e-1', 2), 125n);
  assert.equal(code(() => parseXlsxNumericLexical('0.125', 2)), 'xlsx_not_exact_at_scale');
  assert.equal(code(() => parseXlsxNumericLexical('0.30000000000000004', 2)), 'xlsx_precision_beyond_double');
  assert.equal(code(() => parseXlsxNumericLexical('12345678901234567', 0)), 'xlsx_precision_beyond_double');
  assert.equal(code(() => parseXlsxNumericLexical('1e31', 2)), 'xlsx_exponent_out_of_range');
  assert.equal(code(() => parseXlsxNumericLexical('1e999', 2)), 'xlsx_exponent_out_of_range');
  assert.equal(code(() => parseXlsxNumericLexical('1e9999', 2)), 'xlsx_lexical_invalid', 'exponents longer than three digits never reach Number()');
  assert.equal(code(() => parseXlsxNumericLexical('9e30', 2)), 'amount_out_of_range', 'magnitude refused before computing 10^n');
  assert.equal(code(() => parseXlsxNumericLexical('1'.repeat(33), 0)), 'xlsx_lexical_too_long');
  assert.equal(code(() => parseXlsxNumericLexical('1,5', 2)), 'xlsx_lexical_invalid', 'numeric cells are not locale strings');
});

test('formatting and canonical form use no floats', () => {
  assert.equal(formatMinor(18550n, 2, 'IDR', 'id-ID'), 'Rp185,50');
  assert.equal(formatMinor(-123456789n, 2, 'USD', 'en'), '-US$1,234,567.89');
  assert.equal(formatShare(1n, 8n, 'en'), '12.5%');
  assert.equal(formatShare(1n, 3n, 'id-ID'), '33,3%');
  assert.equal(formatShare(25n, 10000n, 'en'), '0.2%', 'half-even: 0.25 → 0.2');
  assert.equal(formatShare(35n, 10000n, 'en'), '0.4%', 'half-even: 0.35 → 0.4');
  assert.equal(canonical({ b: 1, a: ['x', null, true] }), '{"a":["x",null,true],"b":1}');
  assert.throws(() => canonical({ v: 0.1 }));
  assert.throws(() => canonical({ v: 2 ** 53 }));
  assert.equal(digest({ a: 'é' }), digest({ a: 'é' }), 'NFC');
});

test('raw tokenizer agrees with the shared parser and detects divergence', () => {
  const csv = 'a,b\r\n"x, ""y""",1\n\nz,2\n';
  checkAgainstDataset(tokenizeCsv(csv), parseCSV(csv));
  assert.equal(code(() => checkAgainstDataset(tokenizeCsv('a,b\nx,1\n'), parseCSV('a,b\nx,2\n'))), 'raw_parse_divergence');
});

test('running total and group sums that overflow fail as StepError amount_out_of_range with a line, without values', () => {
  const big = '600000000000000000';
  for (const over of [{ group_column: null }, { group_column: 'region' }]) {
    let err; try { finance(`region,revenue\nA,${big}\nA,${big}\n`, { ...over, scale: 0 }); } catch (e) { err = e; }
    assert.equal(err?.name, 'Error'); assert.equal(err.code, 'amount_out_of_range'); assert.deepEqual(err.detail, { line: 3 });
    assert.ok(err.constructor.name === 'StepError' && !err.message.includes(big));
  }
  // Group sums overflow while the total stays in range (opposite signs across groups).
  assert.equal(code(() => finance(`region,revenue\nA,${big}\nB,-${big}\nA,${big}\nB,-${big}\nA,${big}\n`, { scale: 0 })), 'amount_out_of_range');
});

test('period filter, missing, ties and row accounting', () => {
  const r = finance('tanggal,unit,pendapatan\n2026-11-03,Medan,"1.000.000"\n2026-11-15,Makassar,"2.500.000,50"\n2026-10-30,Medan,"9.999,99"\n2026-11-20,Medan,\n',
    { amount_column: 'pendapatan', group_column: 'unit', number_format: 'id-ID', period: { ...INPUTS.period, column: 'tanggal' } });
  assert.equal(claim(r, 'total_sum').value.minor, '350000050');
  assert.deepEqual(r.accounting, { rows: 4, included: 2, missing: 1, out_of_period: 1, rejected: 0 });
  assert.equal(code(() => finance('t,g,v\n2026-11-31,A,1\n', { amount_column: 'v', group_column: 'g', period: { ...INPUTS.period, column: 't' } })), 'period_value_invalid');
  const tie = finance('g,v\nBogor,0.10\nDepok,0.10\n', { amount_column: 'v', group_column: 'g' });
  assert.deepEqual(['Bogor', 'Depok'].map(g => [claim(tie, 'group_rank', g).value.position, claim(tie, 'group_rank', g).value.tied]), [[1, 2], [1, 2]]);
  assert.equal(code(() => finance('region,revenue\nA,\n')), 'no_amounts');
  assert.equal(code(() => finance('region,revenue\nA,1\nA,x\n')), 'amount_grammar');
});

// Baseline claim ids: C01 total · C02-04 sums (Bandung, Jakarta, Surabaya) · C05-07 shares · C08-10 ranks (2, 1, 3) · C11-12 counts
const claims = finance(BASE).claims;
const bind = t => bindNarrative(t, claims);
const CASES = [
  ['valid superlative with rank 1', 'Jakarta memimpin penjualan [[C03]] [[C09]].', 'ok'],
  ['valid pairwise comparison', 'Jakarta lebih tinggi daripada Bandung [[C09]] [[C08]].', 'ok'],
  ['valid lowest', 'Surabaya terendah [[C10]].', 'ok'],
  ['valid share wording', 'Pangsa Jakarta [[C06]].', 'ok'],
  ['rank two described as highest', 'Bandung tertinggi [[C02]] [[C08]].', 'rank_position_mismatch'],
  ['rank two described as highest (English)', 'Bandung is the highest region [[C08]].', 'rank_position_mismatch'],
  ['rank one described as lowest', 'Jakarta terendah [[C09]].', 'rank_position_mismatch'],
  ['share described as growth', 'Pangsa Jakarta tumbuh [[C06]].', 'unsupported_period_comparison'],
  ['share described as growth (English)', 'Jakarta share grew [[C06]].', 'unsupported_period_comparison'],
  ['share used as evidence for highest', 'Jakarta tertinggi [[C06]].', 'unbound_comparison'],
  ['value used as evidence for highest', 'Jakarta tertinggi [[C03]].', 'unbound_comparison'],
  ['reversed comparison direction', 'Bandung lebih tinggi daripada Jakarta [[C08]] [[C09]].', 'comparison_direction_mismatch'],
  ['reversed comparison direction (less)', 'Jakarta lebih rendah dari Surabaya [[C09]] [[C10]].', 'comparison_direction_mismatch'],
  ['comparison without both ranks', 'Jakarta lebih tinggi daripada Bandung [[C03]] [[C02]].', 'unbound_comparison'],
  ['comparison with one side missing', 'Jakarta lebih tinggi [[C09]].', 'unbound_comparison'],
  ['invented amount', 'Total mencapai 185,50 [[C01]].', 'unbound_number'],
  ['number words', 'Total seratus delapan puluh lima ribu [[C01]].', 'unbound_quantity'],
  ['percent sign', 'Jakarta [[C06]] atau sekitar dua pertiga %.', 'unbound_quantity'],
  ['currency code', 'Pendapatan dalam IDR [[C01]].', 'unbound_quantity'],
  ['swapped group', 'Bandung menghasilkan [[C03]].', 'claim_group_mismatch'],
  ['swapped period', 'Pada Oktober pendapatan total [[C01]].', 'claim_period_mismatch'],
  ['period word without a claim', 'Bulan lalu lebih baik.', 'claim_period_mismatch'],
  ['share word without share claim', 'Kontribusi Jakarta [[C03]].', 'share_without_claim'],
  ['unknown claim', 'Total [[C99]].', 'unknown_claim'],
  ['malformed placeholder', 'Total [[C1]].', 'unknown_claim'],
  ['empty', '   ', 'narrative_empty'],
];
for (const [name, text, want] of CASES) test(`binder: ${name}`, () => {
  const r = bind(text);
  assert.equal(r.ok ? 'ok' : r.code, want, JSON.stringify(r));
  if (r.ok) assert.ok(!/\[\[/.test(r.rendered) && /\d/.test(r.rendered), 'service rendered every value');
});

test('binder: tied ranks cannot be called highest; service template always binds', () => {
  const tie = finance('g,v\nBogor,0.10\nDepok,0.10\n', { amount_column: 'v', group_column: 'g' }).claims;
  const rankB = tie.find(c => c.kind === 'group_rank' && c.group === 'Bogor').claim_id;
  assert.equal(bindNarrative(`Bogor tertinggi [[${rankB}]].`, tie).code, 'tied_rank_superlative');
  for (const c of [claims, tie]) assert.equal(bindNarrative(serviceTemplate(c), c).ok, true);
});

test('service template binds when labels or the amount column name contain digits (and in en-US)', () => {
  for (const [csv, over] of [
    ['region,revenue\nRegion 1,100\nRegion 2,50\n', {}],
    ['region,total_2026\nJakarta,100\nBandung,50\n', { amount_column: 'total_2026' }],
    ['region,total_2026\nZona 10,100\nZona 20,50\n', { amount_column: 'total_2026' }]]) {
    const c = finance(csv, over).claims;
    for (const locale of ['id-ID', 'en-US']) {
      const t = serviceTemplate(c, locale);
      assert.ok(!/\p{Nd}/u.test(t.replace(/\[\[C\d+\]\]/g, '')), 'no free-text digits');
      const b = bindNarrative(t, c, { locale });
      assert.equal(b.ok, true, JSON.stringify(b));
      assert.match(b.rendered, /Region 1|Zona 10|total_2026|Jakarta/, 'labels still appear, via the rendered claims');
    }
  }
  const dig = finance('region,revenue\nRegion 1,100\n').claims;
  assert.equal(bindNarrative('Region 1 memimpin [[C02]].', dig).code, 'unbound_number', 'model text digit rule unchanged');
});

test('rendering escapes source text and model text', () => {
  const r = finance('region,revenue\n<script>alert(1)</script>,1\n');
  const report = { run_id: 'r', source: { name: 'x' }, inputs: INPUTS, claims: r.claims, reconciliation: { sum_of_groups_equals_total: true, row_accounting: r.accounting }, diagnostics: { warnings: [] } };
  const html = renderFinanceDashboard({ report, sha: 'abc' });
  assert.ok(!html.includes('<script>') && html.includes('&lt;script&gt;'));
  assert.ok(html.includes('PROTOTIPE — DATA SINTETIS'));
});
