// Exact money. Every amount is a BigInt count of minor units at a declared scale (0..4).
// Lexical length, digit counts and exponents are bounded BEFORE any BigInt is allocated or any
// power of ten is computed, and no excess decimal place is ever rounded into an accepted value.
export class MoneyError extends Error { constructor(code, message) { super(message); this.code = code; } }

export const BOUNDS = Object.freeze({
  maxAbsMinor: 10n ** 18n,   // per cell and per running sum
  csvMaxLexical: 40,         // trimmed CSV cell, before the grammar runs
  maxIntDigits: 19,          // integer digits before BigInt (10^18 has 19)
  xlsxMaxLexical: 32,        // XLSX <v> text, before the grammar runs
  xlsxMaxSignificant: 15,    // Excel's own precision; more is a float artifact
  xlsxMaxExponent: 30,       // |e| bound, checked on a ≤3-digit exponent string
});

// CSV text grammars. The format is declared by the requester, never inferred.
// Rejected: exponents, a leading +, spaces, currency text, parentheses and mixed separators.
const GRAMMAR = Object.freeze({
  en: /^(-?)(0|[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d*)(?:\.(\d+))?$/,
  'id-ID': /^(-?)(0|[1-9]\d{0,2}(?:\.\d{3})+|[1-9]\d*)(?:,(\d+))?$/,
});
export const NUMBER_FORMATS = Object.freeze(Object.keys(GRAMMAR));

const checkRange = v => { if ((v < 0n ? -v : v) > BOUNDS.maxAbsMinor) throw new MoneyError('amount_out_of_range', 'An amount exceeds 10^18 minor units.'); return v; };

/** Trimmed, unquoted CSV cell → BigInt minor units, or null when the cell is empty. */
export function parseCsvAmount(raw, format, scale) {
  if (!Object.hasOwn(GRAMMAR, format)) throw new MoneyError('invalid_number_format', 'Unknown number format.');
  const s = String(raw).trim();
  if (s === '') return null;
  if (s.length > BOUNDS.csvMaxLexical) throw new MoneyError('amount_lexical_too_long', `An amount cell is longer than ${BOUNDS.csvMaxLexical} characters.`);
  const m = GRAMMAR[format].exec(s);
  if (!m) throw new MoneyError('amount_grammar', `An amount cell does not match the declared ${format} number format.`);
  const intDigits = m[2].replace(/[.,]/g, ''), frac = m[3] ?? '';
  // Strict: digits beyond the scale are refused even when they are zeros, so an en-formatted
  // "1,000" declared as id-ID is rejected instead of silently becoming 1.
  if (frac.length > scale) throw new MoneyError('scale_exceeded', `An amount has more than ${scale} decimal places.`);
  if (intDigits.length > BOUNDS.maxIntDigits) throw new MoneyError('amount_out_of_range', 'An amount exceeds 10^18 minor units.');
  const minor = BigInt(intDigits + frac.padEnd(scale, '0'));
  return checkRange(m[1] ? -minor : minor);
}

/**
 * XLSX numeric <v> lexical → BigInt minor units. Designed and tested now; not wired into the
 * first CSV-only slice (the shared worker would first need its opt-in raw-cell output).
 */
export function parseXlsxNumericLexical(v, scale) {
  if (typeof v !== 'string' || v.length === 0) throw new MoneyError('xlsx_lexical_invalid', 'Empty numeric cell text.');
  if (v.length > BOUNDS.xlsxMaxLexical) throw new MoneyError('xlsx_lexical_too_long', `Numeric cell text is longer than ${BOUNDS.xlsxMaxLexical} characters.`);
  const m = /^(-?)(\d+)(?:\.(\d+))?(?:[eE]([-+]?\d{1,3}))?$/.exec(v);
  if (!m) throw new MoneyError('xlsx_lexical_invalid', 'Numeric cell text is not a decimal number.');
  const exp = m[4] === undefined ? 0 : Number(m[4]);           // at most 3 digits: safe
  if (Math.abs(exp) > BOUNDS.xlsxMaxExponent) throw new MoneyError('xlsx_exponent_out_of_range', `Exponent beyond ±${BOUNDS.xlsxMaxExponent}.`);
  const frac = m[3] ?? '';
  let digits = (m[2] + frac).replace(/^0+(?=\d)/, '');
  const significant = digits.replace(/^0+/, '').replace(/0+$/, '').length;
  if (significant > BOUNDS.xlsxMaxSignificant) throw new MoneyError('xlsx_precision_beyond_double', `More than ${BOUNDS.xlsxMaxSignificant} significant digits.`);
  const shift = exp - frac.length + scale;                     // minor = digits × 10^shift; |shift| ≤ 66
  if (shift < 0) {
    const cut = -shift;
    const dropped = digits.length > cut ? digits.slice(-cut) : digits;
    if (/[1-9]/.test(dropped)) throw new MoneyError('xlsx_not_exact_at_scale', `The value is not exact at scale ${scale}.`);
    digits = digits.length > cut ? digits.slice(0, -cut) : '0';
  } else {
    const intLen = (digits === '0' ? 0 : digits.replace(/^0+/, '').length) + shift;
    if (intLen > BOUNDS.maxIntDigits + scale) throw new MoneyError('amount_out_of_range', 'An amount exceeds 10^18 minor units.');
    digits += '0'.repeat(shift);                               // bounded by the check above
  }
  const minor = BigInt(digits);
  return checkRange(m[1] ? -minor : minor);
}

export function addChecked(a, b) { return checkRange(a + b); }

const SYMBOL = Object.freeze({ IDR: 'Rp', USD: 'US$', EUR: '€', SGD: 'S$' });
const SEPARATORS = Object.freeze({ 'id-ID': ['.', ','], en: [',', '.'] });

/** BigInt minor units → display text, e.g. 18550n, 2, IDR, id-ID → "Rp185,50". No floats. */
export function formatMinor(minor, scale, currency, locale) {
  const [group, decimal] = SEPARATORS[locale] ?? SEPARATORS.en;
  const neg = minor < 0n;
  const s = (neg ? -minor : minor).toString().padStart(scale + 1, '0');
  const int = s.slice(0, s.length - scale), frac = scale ? s.slice(-scale) : '';
  const grouped = int.replace(/\B(?=(\d{3})+(?!\d))/g, group);
  const sym = SYMBOL[currency] ?? `${currency} `;
  return `${neg ? '-' : ''}${sym}${grouped}${frac ? decimal + frac : ''}`;
}

/** num/den as a percentage at one decimal place, round half to even. Requires den > 0, num ≥ 0. */
export function formatShare(num, den, locale) {
  const scaled = num * 1000n, q = scaled / den, r = scaled % den;
  const twice = r * 2n;
  const rounded = twice > den || (twice === den && q % 2n === 1n) ? q + 1n : q;
  const [, decimal] = SEPARATORS[locale] ?? SEPARATORS.en;
  return `${rounded / 10n}${decimal}${rounded % 10n}%`;
}
