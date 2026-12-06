// Versioned narrative task prompts. The task text is part of the model-input identity (MI:
// task_template + task_sha256) and the workflow definition digest, so a run and its approvals
// bind the exact prompt version used. Old versions are kept verbatim for the evidence record.
//
// LIMITATION: prompts reduce, but cannot close, the semantic gap. The binder (unchanged) proves
// every rendered value is a bound claim and that the listed operators have rank evidence; it does
// not prove that a placeholder is used in a sensible role (e.g. a revenue claim written where a
// period belongs). The human approval gate remains the control for meaning.
import { sha256 } from './canonical.mjs';

const v100 = {
  finance: { template: 'finance_brief@1.0.0', text: 'Panggil data_context_extractor tanpa argumen untuk membaca KLAIM TERVERIFIKASI. Lalu tulis dua sampai empat kalimat ringkasan keuangan dalam Bahasa Indonesia. Kutip setiap nilai hanya dengan [[Cnn]] dari daftar klaim; layanan yang akan menampilkan nilainya. Jangan menulis angka, persen, mata uang, kata bilangan, nama bulan lain, atau perbandingan antarperiode (naik/turun/tumbuh). Pakai "tertinggi"/"terendah" atau "lebih tinggi dari" hanya bersama klaim peringkat yang sesuai untuk kelompok yang disebut.' },
  executive: { template: 'exec_brief@1.0.0', text: 'Panggil data_context_extractor tanpa argumen untuk membaca KLAIM TERVERIFIKASI yang telah disetujui. Lalu tulis dua sampai empat kalimat ringkasan eksekutif dalam Bahasa Indonesia untuk pimpinan. Kutip setiap nilai hanya dengan [[Cnn]]; layanan yang akan menampilkan nilainya. Jangan menulis angka, persen, mata uang, kata bilangan, nama bulan lain, atau perbandingan antarperiode. Pakai kata superlatif atau perbandingan hanya bersama klaim peringkat yang sesuai.' },
};

// Worked examples use claim ids C91–C96, which no real run can reach (≤20 groups → ≤C63), so a
// copied example id fails as unknown_claim. The same claims are exported for the regression tests.
const P = { start: '2026-11-01', end: '2026-11-30', label: 'November 2026', basis: 'declared' };
const ex = (claim_id, kind, group, value, text) => ({ schema: 'tantular.claim/1', claim_id, kind, group, subject: 'pendapatan', period: P, currency: 'IDR', scale: 2, value, display: { locale: 'id-ID', text } });
export const EXAMPLE_CLAIMS = Object.freeze([
  ex('C91', 'total_sum', 'all', { type: 'minor', minor: '300000' }, 'Rp3.000,00'),
  ex('C92', 'group_sum', 'Medan', { type: 'minor', minor: '200000' }, 'Rp2.000,00'),
  ex('C93', 'group_share', 'Medan', { type: 'rational', num: '200000', den: '300000' }, '66,7%'),
  ex('C94', 'group_rank', 'Medan', { type: 'rank', position: 1, of: 2, tied: 1 }, 'peringkat 1 dari 2'),
  ex('C95', 'group_sum', 'Makassar', { type: 'minor', minor: '100000' }, 'Rp1.000,00'),
  ex('C96', 'group_rank', 'Makassar', { type: 'rank', position: 2, of: 2, tied: 1 }, 'peringkat 2 dari 2'),
]);
/** Examples shown to the model. `binder` is what the unchanged binder returns; `semantic_only` marks an error only the human gate catches. */
const EXAMPLES_110 = Object.freeze({
  valid: [
    'Total pendapatan [[C91]].',
    'Medan memimpin dengan [[C92]] [[C94]].',
    'Medan lebih tinggi daripada Makassar [[C94]] [[C96]].',
    'Pangsa Medan [[C93]].',
  ],
  invalid: [
    { text: 'Total pendapatan November 2026 [[C91]].', why: 'menulis periode dan tahun; layanan yang menuliskannya', binder: 'unbound_number' },
    { text: 'Ringkasan untuk periode [[C91]].', why: 'klaim pendapatan dipakai sebagai periode', binder: 'ok', semantic_only: true },
    { text: 'Medan tertinggi dengan pangsa [[C93]].', why: 'klaim pangsa tidak membuktikan peringkat; pakai [[C94]]', binder: 'unbound_comparison' },
    { text: 'Makassar tertinggi [[C96]].', why: 'klaim peringkat 2 tidak mendukung "tertinggi"', binder: 'rank_position_mismatch' },
    { text: 'Data mencakup tiga wilayah.', why: 'kata bilangan; jumlah kelompok tidak boleh ditulis', binder: 'unbound_quantity' },
    { text: 'Medan dan Makassar masing-masing separuh dari total.', why: 'kata bilangan tanpa klaim', binder: 'unbound_quantity' },
    { text: 'Pendapatan Medan naik [[C92]].', why: 'tidak ada data periode lain untuk perbandingan', binder: 'unsupported_period_comparison' },
  ],
});
// 1.2.0 adds the failure observed with 1.1.0 (copied rank wording) and the one-group rule for superlatives.
const EXAMPLES_120 = Object.freeze({
  valid: [...EXAMPLES_110.valid, 'Medan memimpin [[C92]] [[C94]]. Makassar mencatat [[C95]] [[C96]].'],
  invalid: [...EXAMPLES_110.invalid,
    { text: 'Medan memimpin dengan [[C92]] dan menempati peringkat 1 dari 2 [[C94]].', why: 'menyalin kata peringkat beserta angkanya; kata peringkat hanya lewat [[C94]]', binder: 'unbound_number' },
    { text: 'Medan memimpin [[C92]] [[C94]], diikuti Makassar [[C95]] [[C96]].', why: 'kalimat superlatif menyebut dua kelompok; tulis Makassar di kalimat terpisah tanpa kata superlatif', binder: 'rank_position_mismatch' },
  ],
});
export const EXAMPLE_HISTORY = Object.freeze({ '1.1.0': EXAMPLES_110, '1.2.0': EXAMPLES_120 });
export const EXAMPLES = EXAMPLES_120;

const exampleBlock = (kinds, examples) => {
  const claims = EXAMPLE_CLAIMS.filter(c => kinds.includes(c.kind)).map(c => `${c.claim_id} ${c.kind} | ${c.group === 'all' ? 'semua' : c.group}${c.kind === 'group_rank' ? ` | ${c.display.text}` : ''}`).join('; ');
  return [
    `CONTOH — klaim contoh ${claims}. Ini BUKAN data run ini; jangan mengutip C91–C96.`,
    'Benar:', ...examples.valid.map(t => `- "${t}"`),
    'Salah:', ...examples.invalid.map(e => `- "${e.text}" — ${e.why}.`),
  ].join('\n');
};

const RULES = (audience, kindsLine) => `LAYANAN YANG MENULIS NILAI. Setiap [[Cnn]] diganti oleh layanan dengan nilai tepat beserta konteksnya: nominal, persentase, jumlah baris, kata peringkat (misalnya "peringkat 1 dari 3"), nama kelompok, serta periode dan tahunnya. Karena itu JANGAN menulis periode, bulan, tahun, tanggal, angka, nominal, persen, mata uang, kata bilangan (satu, dua, tiga, empat, separuh, …) atau kata urutan (pertama, kedua, ketiga): semuanya sudah ada di teks klaim.

PAKAI PLACEHOLDER SESUAI JENIS KLAIM (kolom kedua daftar klaim):
${kindsLine}
- Klaim pendapatan (total_sum, group_sum) BUKAN periode: jangan menulis "periode [[Cnn]]".
- Klaim pangsa (group_share) BUKAN peringkat: pangsa terbesar tidak membuktikan "tertinggi". Untuk "tertinggi", "terendah", "memimpin", atau "lebih tinggi/rendah dari", kutip klaim group_rank kelompok yang disebut.
- Peringkat bersama (seri) tidak boleh disebut "tertinggi".
- Jangan membandingkan dengan periode lain (naik, turun, tumbuh, meningkat, dibanding bulan lalu): datanya tidak ada.
- Sebut nama kelompok hanya bersama klaim kelompok itu di kalimat yang sama.

Tulis hanya kalimat ringkasan untuk ${audience}, tanpa pembuka seperti "Berikut ringkasan" dan tanpa menyebut alat.`;

const v110 = {
  finance: {
    template: 'finance_brief@1.1.0',
    text: [
      'TUGAS (finance_brief@1.1.0): ringkasan keuangan.',
      '1. Panggil data_context_extractor tanpa argumen untuk membaca KLAIM TERVERIFIKASI.',
      '2. Tulis dua sampai empat kalimat dalam Bahasa Indonesia.',
      '',
      RULES('tim Keuangan', [
        '- total_sum: total nominal semua kelompok.',
        '- group_sum: nominal satu kelompok.',
        '- group_share: pangsa satu kelompok terhadap total (untuk "pangsa", "porsi", "kontribusi").',
        '- group_rank: posisi peringkat satu kelompok.',
        '- row_count, missing_count: jumlah baris yang dihitung atau kosong.',
      ].join('\n')),
      '',
      exampleBlock(['total_sum', 'group_sum', 'group_share', 'group_rank'], EXAMPLES_110),
    ].join('\n'),
  },
  executive: {
    template: 'exec_brief@1.1.0',
    text: [
      'TUGAS (exec_brief@1.1.0): ringkasan eksekutif untuk pimpinan, dari klaim yang telah disetujui.',
      '1. Panggil data_context_extractor tanpa argumen untuk membaca KLAIM TERVERIFIKASI.',
      '2. Tulis dua sampai empat kalimat dalam Bahasa Indonesia.',
      '',
      RULES('pimpinan', [
        'Klaim Eksekutif hanya berjenis:',
        '- total_sum: total nominal semua kelompok.',
        '- group_sum: nominal satu kelompok.',
        '- group_share: pangsa satu kelompok terhadap total.',
        '- group_rank: posisi peringkat satu kelompok.',
      ].join('\n')),
      '',
      exampleBlock(['total_sum', 'group_sum', 'group_share', 'group_rank'], EXAMPLES_110),
    ].join('\n'),
  },
};

// 1.2.0 = 1.1.0 rules + explicit rank/superlative rules + 1.2.0 examples. The binder is unchanged:
// a superlative still applies to every group named in its sentence, so a multi-group superlative
// sentence is rejected even when correct (documented limitation; deliberately not resolved by
// choosing the nearest group, which would be a guess about grammar).
const RANK_RULES = `PERINGKAT DAN SUPERLATIF:
- Kata peringkat hanya lewat placeholder group_rank. Jangan pernah menulis sendiri "peringkat N dari M", "posisi pertama", atau "urutan kedua": layanan menuliskannya dari [[Cnn]].
- Kalimat yang memakai kata superlatif atau "memimpin" (tertinggi, terendah, terbesar, memimpin, …) hanya boleh menyebut SATU kelompok dan harus mengutip klaim group_rank kelompok itu. Kelompok lain ditulis di kalimat terpisah tanpa kata superlatif.`;
const v120 = Object.fromEntries(['finance', 'executive'].map(k => {
  const t = v110[k].text.replace(k === 'finance' ? 'TUGAS (finance_brief@1.1.0)' : 'TUGAS (exec_brief@1.1.0)', k === 'finance' ? 'TUGAS (finance_brief@1.2.0)' : 'TUGAS (exec_brief@1.2.0)');
  const [head] = t.split('\nCONTOH — ');
  return [k, { template: k === 'finance' ? 'finance_brief@1.2.0' : 'exec_brief@1.2.0', text: `${head}\n${RANK_RULES}\n\n${exampleBlock(['total_sum', 'group_sum', 'group_share', 'group_rank'], EXAMPLES_120)}` }];
}));

const withDigest = p => Object.freeze({ ...p, sha256: sha256(p.text) });
export const PROMPT_HISTORY = Object.freeze({
  '1.0.0': Object.freeze({ finance: withDigest(v100.finance), executive: withDigest(v100.executive) }),
  '1.1.0': Object.freeze({ finance: withDigest(v110.finance), executive: withDigest(v110.executive) }),
  '1.2.0': Object.freeze({ finance: withDigest(v120.finance), executive: withDigest(v120.executive) }),
});
export const PROMPTS = PROMPT_HISTORY['1.2.0'];
