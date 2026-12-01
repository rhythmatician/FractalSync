// Create an editable copy of the two historical handoff paths. This does not
// verify media or apply edits; prepare-matched-export performs those checks.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const [outputArg] = process.argv.slice(2);
if (!outputArg || process.argv.length !== 3) throw Error('usage: node create-offline-join-candidate.mjs OUTPUT_JSON');
const root=resolve(dirname(fileURLToPath(import.meta.url)),'../..');
const evidenceBytes=await readFile(resolve(root,'docs/research/lateralus/offline-join-nodes.json'));
const digest=createHash('sha256').update(evidenceBytes).digest('hex');
assert.equal(digest,'c40b175c36e1b8bff7c9e7ff145088a70b14801c0b0654f05ee4bc8f21d17147','Frozen join evidence changed');
const evidence=JSON.parse(evidenceBytes);
assert.equal(evidence.adjacent_paths.length,2);
const candidate={discrete_palette:evidence.discrete_palette.value,
  adjacent_paths:evidence.adjacent_paths.map(({side,times,knot_jets,interpolation})=>({side,times,knot_jets,interpolation}))};
await writeFile(resolve(outputArg),JSON.stringify(candidate,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({output:resolve(outputArg),paths:candidate.adjacent_paths.length,
  fields:evidence.fields,note:'Edit intermediate knots only. Clip-facing and outer boundary jets are constrained; validate and prepare before export.'}));
