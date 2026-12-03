// Compare sparse width nodes with the actual rehearsal JavaScript evaluator.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { paletteCycleAt } from './rehearsal-palette.js';

const read = path => readFile(new URL(path, import.meta.url));
const [scoreBytes,pageBytes,formulaBytes,assetBytes] = await Promise.all([
  read('../../docs/research/lateralus/choreography-snapshot.json'),read('./rehearsal.html'),
  read('./rehearsal-palette.js'),read('../../docs/research/lateralus/human-gradient-width-nodes.json'),
]);
const score=JSON.parse(scoreBytes), asset=JSON.parse(assetBytes);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
assert.equal(asset.reference_sha256,hash(scoreBytes));
assert.equal(asset.page_sha256,hash(pageBytes));
assert.equal(asset.formula_sha256,hash(formulaBytes));
assert.deepEqual(asset.interpolation,['septic_smoothstep','constant','septic_smoothstep']);
const ease = x => {const u=Math.max(0,Math.min(1,x));return u**4*(35+u*(-84+u*(70-20*u)));};
const nodes=asset.nodes;
assert.equal(nodes.length,4);
let max=0;
for(let i=0;i<score.frames.length;i++){
  const t=i/score.fps;
  let value=asset.outside_value;
  if(t>=nodes[0].time_seconds && t<nodes[1].time_seconds){
    value=nodes[0].value+(nodes[1].value-nodes[0].value)*ease((t-nodes[0].time_seconds)/(nodes[1].time_seconds-nodes[0].time_seconds));
  } else if(t>=nodes[1].time_seconds && t<nodes[2].time_seconds){
    value=nodes[1].value;
  } else if(t>=nodes[2].time_seconds && t<nodes[3].time_seconds){
    value=nodes[2].value+(nodes[3].value-nodes[2].value)*ease((t-nodes[2].time_seconds)/(nodes[3].time_seconds-nodes[2].time_seconds));
  }
  max=Math.max(max,Math.abs(value-paletteCycleAt(t)));
}
assert.ok(max<1e-10,`maximum error ${max}`);
assert.equal(paletteCycleAt(399),288);
assert.equal(paletteCycleAt(402),32);
console.log(JSON.stringify({frames:score.frames.length,max_error:max}));
