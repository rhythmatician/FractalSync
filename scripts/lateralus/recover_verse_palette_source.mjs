// Recover the studio rehearsal's visible SVG verse-palette operation.
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import vm from 'node:vm';

const [archivedPath] = process.argv.slice(2);
if (!archivedPath) throw Error('Usage: node recover_verse_palette_source.mjs ARCHIVED_REHEARSAL_HTML');
const source = await readFile(archivedPath, 'utf8');
const sha = createHash('sha256').update(source).digest('hex');
if (sha !== '5937095801b0c5460dfd6542c3b83bb28f619a91ae4fba78974d9170e4dd1793') throw Error('Archived rehearsal identity mismatch');
const find = (pattern, label) => { const match = source.match(pattern); if (!match) throw Error(`Missing ${label}`); return match[0]; };
const palettes = find(/const versePalettes=\{[\s\S]*?\n\};/, 'verse palettes');
const timing = find(/const verseTiming=\{[\s\S]*?\n\};/, 'verse timing');
const context = vm.createContext({});
const values = vm.runInContext(`${palettes}\n${timing}\nJSON.stringify({palettes:versePalettes,timing:verseTiming})`, context);
const recovered = JSON.parse(values);
const output = {
  version: 1,
  reference_sha256: 'adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565',
  archived_rehearsal_sha256: sha,
  filter: 'sRGB saturate(0) then per-channel piecewise-linear SVG transfer tables',
  ...recovered,
  weight_shape: 'clamped cubic smoothstep',
  composition: 'nested black-to-white, then red, then yellow',
  output_table_precision: 4,
  scope: 'Historical rehearsal-page presentation; active only in Verse 1 and Verse 2 cues.'
};
await writeFile('docs/research/lateralus/verse-palette-source.json', JSON.stringify(output, null, 2)+'\n');
console.log(`Recovered verse palettes and cue timing from ${sha}`);
