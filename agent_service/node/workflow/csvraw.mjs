// Raw CSV tokenizer for the exact path. It reproduces the shared dashboard parser
// (core.mjs parseCSV, lines 7-27) but keeps every cell as text, so amounts never pass through
// Number(). checkAgainstDataset proves cell-for-cell agreement with what v1 stored.
const MAX_BYTES = 2_000_000, MAX_ROWS = 10_000;
export class RawError extends Error { constructor(code, message) { super(message); this.code = code; } }

export function tokenizeCsv(text) {
  if (typeof text !== 'string' || new TextEncoder().encode(text).length > MAX_BYTES) throw new RawError('raw_parse_failed', 'CSV limit: 2 MB.');
  const records = []; let row = [], cell = '', quoted = false, closed = false;
  text = text.replace(/^﻿/, '');
  const finish = () => { row.push(cell); if (row.some(v => v !== '')) records.push(row); row = []; cell = ''; closed = false; };
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') { quoted = false; closed = true; }
      else cell += c;
    } else if (c === '"') {
      if (cell || closed) throw new RawError('raw_parse_failed', 'Malformed CSV quotation.');
      quoted = true;
    } else if (c === ',') { row.push(cell); cell = ''; closed = false; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; finish(); }
    else { if (closed) throw new RawError('raw_parse_failed', 'Unexpected text after closing quote.'); cell += c; }
    if (records.length > MAX_ROWS + 1) throw new RawError('raw_parse_failed', 'CSV limit: 10,000 data rows.');
  }
  if (quoted) throw new RawError('raw_parse_failed', 'Unclosed CSV quotation.');
  finish();
  if (records.length < 2) throw new RawError('raw_parse_failed', 'CSV needs column headers and at least one data row.');
  const columns = records.shift().map(v => v.trim());
  return { columns, records };
}

/** Throws raw_parse_divergence unless every cell agrees with the dataset v1 stored. */
export function checkAgainstDataset(tok, dataset) {
  const diverge = () => { throw new RawError('raw_parse_divergence', 'The retained raw source does not match the stored dataset.'); };
  if (tok.columns.length !== dataset.columns.length || tok.columns.some((c, i) => c !== dataset.columns[i])) diverge();
  if (tok.records.length !== dataset.rows.length) diverge();
  tok.records.forEach((rec, i) => {
    if (rec.length !== tok.columns.length) diverge();
    rec.forEach((raw, j) => {
      const t = raw.trim(), v = dataset.rows[i][j];
      if (t === '') { if (v !== null) diverge(); }
      else if (dataset.types[j] === 'number') { if (Number(t) !== v) diverge(); }
      else if (v !== t) diverge();
    });
  });
}
