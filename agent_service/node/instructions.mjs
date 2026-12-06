// Explicit instruction loading from an allowlist. Only the seven handoff-approved analysis
// workflows can ever be loaded; each file is verified against reference/provenance.json.
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const REFERENCE = fileURLToPath(new URL('../../Landing Page Tantular/site/local-dashboard/reference/', import.meta.url));
// callable tool name -> reference folder. Nothing outside this map is readable.
export const ALLOWED = Object.freeze({
  analyze: 'analyze', explore_data: 'explore-data', write_query: 'write-query', sql_queries: 'sql-queries',
  build_dashboard: 'build-dashboard', validate_data: 'validate-data', data_context_extractor: 'data-context-extractor',
});
const EXCERPT = 1800;

/** Which workflows apply to this task (the tool set follows the same selection). */
export function selectTools({ dashboard, hasContext }) {
  return ['analyze', 'explore_data', 'write_query', 'sql_queries', ...(dashboard ? ['build_dashboard', 'validate_data'] : []), ...(hasContext ? ['data_context_extractor'] : [])];
}

export async function loadInstructions(tools) {
  const provenance = JSON.parse(await readFile(`${REFERENCE}provenance.json`, 'utf8'));
  const loaded = [], text = [];
  for (const tool of tools) {
    const folder = ALLOWED[tool];
    if (!folder) throw new Error(`Instruction for ${tool} is not allowlisted.`);
    const body = await readFile(`${REFERENCE}${folder}/SKILL.md`);
    const sha256 = createHash('sha256').update(body).digest('hex');
    const expected = provenance.files.find(f => f.name === folder)?.sha256;
    if (sha256 !== expected) throw new Error(`Instruction file ${folder} does not match its recorded digest.`);
    loaded.push({ tool, file: `reference/${folder}/SKILL.md`, sha256 });
    text.push(`### ${tool}\n${body.toString('utf8').replace(/^---[\s\S]*?---\s*/, '').slice(0, EXCERPT)}`);
  }
  return { loaded, text: text.join('\n\n') };
}
