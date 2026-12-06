// Narrative binder (tantular.bound_narrative/1, binder@2). A model — or the service fallback —
// writes a template with [[Cnn]] placeholders and no numbers. The binder checks the template
// sentence by sentence against operator-specific evidence, then the service renders every value.
//
// LIMITATION (stated in every artifact): the binder proves that each rendered value is a bound
// claim and that each listed comparison operator has matching rank evidence. It does not prove
// that the prose is semantically correct; the human approval gate reviews that.
export const BINDER_VERSION = 'binder@2';
export const LIMITATION = 'Pengikat memastikan setiap nilai berasal dari klaim terverifikasi dan setiap operator perbandingan yang dikenal memiliki bukti peringkat yang sesuai. Ia tidak membuktikan makna kalimat secara keseluruhan; peninjauan manusia pada gerbang persetujuan mencakup hal itu.';

const words = list => list.map(w => w.toLowerCase());
// Versioned lexicons (lexicon@2). Matching is case-insensitive at Unicode word boundaries.
export const LEXICON = Object.freeze({
  numberWords: words(['nol', 'satu', 'dua', 'tiga', 'empat', 'lima', 'enam', 'tujuh', 'delapan', 'sembilan', 'sepuluh', 'sebelas', 'seratus', 'seribu', 'sejuta', 'semiliar', 'puluh', 'belas', 'ratus', 'ribu', 'juta', 'miliar', 'milyar', 'triliun', 'persen', 'setengah', 'separuh', 'seperempat', 'ganda', 'lipat',
    'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'twenty', 'thirty', 'hundred', 'thousand', 'million', 'billion', 'trillion', 'percent', 'half', 'quarter', 'double', 'twice', 'triple', 'dozen']),
  currencyWords: words(['rp', 'idr', 'rupiah', 'usd', 'dolar', 'dollar', 'eur', 'euro', 'sgd']),
  months: words(['januari', 'februari', 'maret', 'april', 'mei', 'juni', 'juli', 'agustus', 'september', 'oktober', 'november', 'desember',
    'january', 'february', 'march', 'june', 'july', 'august', 'october', 'december', 'kuartal', 'quarter', 'semester', 'tahun lalu', 'bulan lalu', 'last year', 'last month']),
  high: words(['tertinggi', 'terbesar', 'terbanyak', 'teratas', 'terdepan', 'memimpin', 'unggul', 'paling tinggi', 'paling besar', 'paling banyak', 'highest', 'largest', 'biggest', 'most', 'top', 'leads', 'leading', 'best']),
  low: words(['terendah', 'terkecil', 'tersedikit', 'terbawah', 'paling rendah', 'paling kecil', 'paling sedikit', 'lowest', 'smallest', 'least', 'bottom', 'worst']),
  greater: words(['lebih tinggi', 'lebih besar', 'lebih banyak', 'melebihi', 'mengungguli', 'higher than', 'greater than', 'more than', 'larger than', 'exceeds', 'exceeded', 'outperformed']),
  less: words(['lebih rendah', 'lebih kecil', 'lebih sedikit', 'kalah dari', 'lower than', 'less than', 'smaller than']),
  // No evidence contract exists for period-over-period change, so these are always refused.
  trend: words(['naik', 'kenaikan', 'tumbuh', 'pertumbuhan', 'bertumbuh', 'meningkat', 'peningkatan', 'turun', 'penurunan', 'menurun', 'merosot', 'anjlok', 'melonjak', 'melambat', 'membaik', 'memburuk',
    'grew', 'grow', 'grows', 'growth', 'increase', 'increased', 'rose', 'rise', 'rising', 'fell', 'fall', 'falling', 'decline', 'declined', 'decrease', 'decreased', 'dropped', 'surged', 'jumped', 'yoy', 'mom', 'year-over-year', 'month-over-month', 'dibanding periode', 'dibandingkan periode']),
  share: words(['pangsa', 'porsi', 'kontribusi', 'proporsi', 'share', 'proportion', 'portion', 'contribution']),
});

const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const wordRe = w => new RegExp(`(?<![\\p{L}\\p{N}])${esc(w).replace(/ /g, '\\s+')}(?![\\p{L}\\p{N}])`, 'iu');
const findAll = (text, w) => { const re = new RegExp(wordRe(w).source, 'giu'); const out = []; let m; while ((m = re.exec(text))) out.push(m.index); return out; };
const firstHit = (text, list) => { for (const w of list) if (wordRe(w).test(text)) return w; return null; };

class BindError extends Error { constructor(code, message, sentence) { super(message); this.code = code; this.sentence = sentence; } }

const PLACEHOLDER = /\[\[(C\d{2,3})\]\]/g;

/**
 * @param {string} template
 * @param {object[]} claims   the bound claims artifact's claims (A.claims or B.claims)
 * @param {{locale?:string}} opts
 * @returns {{ok:true, rendered, claim_refs, checks} | {ok:false, code, message, sentence}}
 */
export function bindNarrative(template, claims, { locale = 'id-ID' } = {}) {
  const checks = [];
  try {
    const t = String(template ?? '').trim();
    if (!t) throw new BindError('narrative_empty', 'The narrative is empty.');
    if (t.length > 2000) throw new BindError('narrative_too_long', 'The narrative exceeds 2,000 characters.');
    const byId = new Map(claims.map(c => [c.claim_id, c]));
    const refs = [...t.matchAll(PLACEHOLDER)].map(m => m[1]);
    const unknown = refs.find(r => !byId.has(r));
    if (unknown) throw new BindError('unknown_claim', `Claim ${unknown} is not in the bound claims artifact.`);
    if (/\[\[|\]\]/.test(t.replace(PLACEHOLDER, ''))) throw new BindError('unknown_claim', 'A malformed claim placeholder was found.');
    checks.push('claims_known');
    const bare = t.replace(PLACEHOLDER, ' ');
    if (/\p{Nd}/u.test(bare)) throw new BindError('unbound_number', 'Digits outside claim placeholders are not allowed.');
    checks.push('no_digits');
    const currencyCodes = [...new Set(claims.map(c => c.currency.toLowerCase()))];
    if (/[%$€£¥]/.test(bare) || firstHit(bare, [...LEXICON.numberWords, ...LEXICON.currencyWords, ...currencyCodes])) throw new BindError('unbound_quantity', 'Quantities, currencies and number words must come from claims.');
    checks.push('no_quantity_words');

    const groups = [...new Set(claims.filter(c => c.group !== 'all').map(c => c.group))];
    const periodLabels = [...new Set(claims.map(c => c.period.label.toLowerCase()))];
    // Sentences: split on terminal punctuation or newlines. Placeholders carry no dots.
    const sentences = t.split(/(?<=[.!?])\s+|\n+/).map(s => s.trim()).filter(Boolean);
    for (const s of sentences) checkSentence(s, { byId, groups, periodLabels });
    checks.push('groups_bound', 'periods_bound', 'operators_bound');

    const rendered = t.replace(PLACEHOLDER, (_, id) => renderClaim(byId.get(id), locale));
    return { ok: true, rendered, claim_refs: [...new Set(refs)], checks, binder: BINDER_VERSION };
  } catch (e) {
    if (!(e instanceof BindError)) throw e;
    return { ok: false, code: e.code, message: e.message, sentence: e.sentence ?? null, checks, binder: BINDER_VERSION };
  }
}

function checkSentence(s, { byId, groups, periodLabels }) {
  const cited = [...s.matchAll(PLACEHOLDER)].map(m => byId.get(m[1]));
  const bare = s.replace(PLACEHOLDER, m => ' '.repeat(m.length)); // keep positions
  // Group mentions with positions; longer labels first so "Jakarta Barat" wins over "Jakarta".
  const mentions = [];
  for (const g of [...groups].sort((a, b) => b.length - a.length)) for (const at of findAll(bare, g)) {
    if (!mentions.some(m => at < m.at + m.len && m.at < at + g.length)) mentions.push({ group: g, at, len: g.length });
  }
  mentions.sort((a, b) => a.at - b.at);
  const mentioned = [...new Set(mentions.map(m => m.group))];
  const citedGroups = new Set(cited.map(c => c.group));
  const stray = mentioned.find(g => !citedGroups.has(g));
  if (stray) throw new BindError('claim_group_mismatch', `"${stray}" is named but no claim for it is cited in the same sentence.`, s);

  const lower = bare.toLowerCase();
  for (const month of LEXICON.months) if (wordRe(month).test(lower)) {
    const ok = cited.length && cited.every(c => wordRe(month).test(c.period.label.toLowerCase()));
    if (!ok) throw new BindError('claim_period_mismatch', `The period word "${month}" does not match the cited claims' period.`, s);
  }
  for (const label of periodLabels) if (lower.includes(label) && !cited.some(c => c.period.label.toLowerCase() === label)) throw new BindError('claim_period_mismatch', 'A period is named without a claim for it.', s);

  const trend = firstHit(lower, LEXICON.trend);
  if (trend) throw new BindError('unsupported_period_comparison', `"${trend}" describes change over time; no period-comparison evidence exists in this workflow version.`, s);

  const ranks = cited.filter(c => c.kind === 'group_rank');
  const rankOf = g => ranks.find(r => r.group === g);
  const superlative = (list, wantLast) => {
    const w = firstHit(lower, list); if (!w) return;
    if (!ranks.length) throw new BindError('unbound_comparison', `"${w}" needs a cited rank claim; a ${cited.some(c => c.kind === 'group_share') ? 'share' : 'value'} claim cannot support it.`, s);
    const targets = mentioned.length ? mentioned : ranks.map(r => r.group);
    for (const g of targets) {
      const r = rankOf(g);
      if (!r) throw new BindError('unbound_comparison', `"${w}" is applied to "${g}" without its rank claim.`, s);
      const want = wantLast ? r.value.of : 1;
      if (r.value.position !== want) throw new BindError('rank_position_mismatch', `"${w}" requires rank ${want} of ${r.value.of}; "${g}" is rank ${r.value.position}.`, s);
      if (r.value.tied > 1) throw new BindError('tied_rank_superlative', `"${g}" shares its rank; "${w}" would hide the tie.`, s);
    }
  };
  superlative(LEXICON.high, false);
  superlative(LEXICON.low, true);

  for (const [list, dir] of [[LEXICON.greater, 'gt'], [LEXICON.less, 'lt']]) {
    for (const w of list) for (const at of findAll(lower, w)) {
      const left = mentions.filter(m => m.at < at), right = mentions.filter(m => m.at > at);
      if (!left.length || !right.length) throw new BindError('unbound_comparison', `"${w}" needs one named group on each side.`, s);
      const a = left[left.length - 1].group, b = right[0].group;
      const ra = rankOf(a), rb = rankOf(b);
      if (!ra || !rb) throw new BindError('unbound_comparison', `"${w}" needs rank claims for both "${a}" and "${b}".`, s);
      const holds = dir === 'gt' ? ra.value.position < rb.value.position : ra.value.position > rb.value.position;
      if (!holds) throw new BindError('comparison_direction_mismatch', `"${a} ${w} ${b}" contradicts their ranks (${ra.value.position} vs ${rb.value.position}).`, s);
    }
  }

  const shareWord = firstHit(lower, LEXICON.share);
  if (shareWord) {
    const shares = new Set(cited.filter(c => c.kind === 'group_share').map(c => c.group));
    const targets = mentioned.length ? mentioned : [];
    if (!shares.size || targets.some(g => !shares.has(g))) throw new BindError('share_without_claim', `"${shareWord}" needs a cited share claim for each named group.`, s);
  }
}

export function renderClaim(c, locale = 'id-ID') {
  const where = c.group === 'all' ? (locale === 'id-ID' ? 'total' : 'total') : c.group;
  const ctx = `(${c.subject}, ${where}, ${c.period.label})`;
  if (c.kind === 'group_share') return `${c.display.text} ${locale === 'id-ID' ? 'dari total' : 'of total'} ${ctx}`;
  return `${c.display.text} ${ctx}`;
}

/**
 * Deterministic service text: the same binder checks it, so a fallback can never assert more than a model could.
 * Source labels (group names, subject/column names) are never written as free text here: they may contain digits,
 * which the binder refuses outside placeholders. renderClaim() already prints subject, group and period with every value.
 */
export function serviceTemplate(claims, locale = 'id-ID') {
  const total = claims.find(c => c.kind === 'total_sum');
  const out = [locale === 'id-ID' ? `Total untuk periode ini adalah [[${total.claim_id}]].` : `Total for the period is [[${total.claim_id}]].`];
  for (const g of claims.filter(c => c.kind === 'group_sum')) {
    const extra = claims.filter(c => c.group === g.group && (c.kind === 'group_share' || c.kind === 'group_rank')).map(c => ` [[${c.claim_id}]]`).join('');
    out.push(`[[${g.claim_id}]]${extra}.`);
  }
  return out.join('\n');
}
