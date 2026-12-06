// Canonical JSON (tantular.canonical/1) and digests. UTF-8, NFC strings, sorted keys, no
// insignificant whitespace. JSON numbers are allowed only as safe integers (counts, scale):
// money is always a decimal string, so a float can never enter a digest.
import { createHash } from 'node:crypto';

export function canonical(value) {
  if (value === null || typeof value === 'boolean') return JSON.stringify(value);
  if (typeof value === 'number') {
    if (!Number.isSafeInteger(value)) throw new TypeError('canonical: only safe integers may be JSON numbers.');
    return String(value);
  }
  if (typeof value === 'bigint') throw new TypeError('canonical: encode BigInt as a decimal string.');
  if (typeof value === 'string') return JSON.stringify(value.normalize('NFC'));
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (typeof value === 'object') {
    const keys = Object.keys(value).filter(k => value[k] !== undefined).sort();
    return `{${keys.map(k => `${JSON.stringify(k.normalize('NFC'))}:${canonical(value[k])}`).join(',')}}`;
  }
  throw new TypeError(`canonical: unsupported type ${typeof value}.`);
}

export const sha256 = text => createHash('sha256').update(text, 'utf8').digest('hex');
export const digest = value => sha256(canonical(value));
