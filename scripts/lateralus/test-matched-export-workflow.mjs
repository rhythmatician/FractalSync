// End-to-end check with the user's explicitly supplied historical assets.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, writeFile, mkdir, copyFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const [snapshotArg, clipArg, flag] = process.argv.slice(2);
if (!snapshotArg || !clipArg || (flag && flag!=='--full-hd')) throw Error('usage: node test-matched-export-workflow.mjs SNAPSHOT_DIR CLIP [--full-hd]');
const variant = flag ? [flag] : [];
const root=resolve(dirname(fileURLToPath(import.meta.url)),'../..'), snapshot=resolve(snapshotArg), clip=resolve(clipArg);
const run=promisify(execFile), temp=await mkdtemp(join(tmpdir(),'fractalsync-offline-join-test-'));
assert.ok(resolve(temp).startsWith(resolve(tmpdir())+sep));
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const reference=join(root,'docs/research/lateralus/choreography-snapshot.json');
const scorePath=join(snapshot,'rehearsal.json');
const original=await readFile(scorePath), live=await readFile(reference);
const helper=join(root,'scripts/lateralus/create-offline-join-candidate.mjs');
const prepare=join(root,'scripts/lateralus/prepare-matched-export.mjs');
try {
  const candidate=join(temp,'candidate.json'), output=join(temp,'prepared.json');
  await run(process.execPath,[helper,candidate,...variant],{cwd:root});
  const edited=JSON.parse(await readFile(candidate));
  edited.adjacent_paths[0].knot_jets[1][0][0]+=.01;
  await writeFile(candidate,JSON.stringify(edited));
  const {stdout}=await run(process.execPath,[prepare,snapshot,clip,output,candidate,...variant],{cwd:root,maxBuffer:1024*1024});
  const report=JSON.parse(stdout), prepared=JSON.parse(await readFile(output)), source=JSON.parse(original);
  assert.equal(report.frames,371); assert.equal(report.candidate,true);
  assert.deepEqual(prepared.cues,source.cues);
  let changed=0;
  for(let i=0;i<source.frames.length;i++) {
    const differs=JSON.stringify(source.frames[i])!==JSON.stringify(prepared.frames[i]);
    if(differs) {
      changed++;
      assert.ok((i>=28755&&i<=28992)||(i>=31248&&i<=31380),`unexpected change at ${i}`);
      assert.ok(!(i>28992&&i<31248),'frozen clip interior changed');
    }
  }
  assert.ok(changed>0);
  assert.equal(hash(await readFile(scorePath)),hash(original));
  assert.equal(hash(await readFile(reference)),hash(live));
  edited.adjacent_paths[0].knot_jets.at(-1)[1][4]+=.01;
  const bad=join(temp,'bad.json'),badOutput=join(temp,'bad-output.json');
  await writeFile(bad,JSON.stringify(edited));
  await assert.rejects(run(process.execPath,[prepare,snapshot,clip,badOutput,bad,...variant],{cwd:root}));
  await assert.rejects(readFile(badOutput),{code:'ENOENT'});
  const wrongIdentity=structuredClone(edited);wrongIdentity.matched_export_score_sha256='0'.repeat(64);
  const wrongIdentityPath=join(temp,'wrong-identity.json'),wrongIdentityOutput=join(temp,'wrong-identity-output.json');
  await writeFile(wrongIdentityPath,JSON.stringify(wrongIdentity));
  await assert.rejects(run(process.execPath,[prepare,snapshot,clip,wrongIdentityOutput,wrongIdentityPath,...variant],{cwd:root}));
  await assert.rejects(readFile(wrongIdentityOutput),{code:'ENOENT'});
  const wrongSnapshot=join(temp,'wrong-snapshot'); await mkdir(wrongSnapshot);
  for(const name of ['rehearsal.json','rehearsal.html','julia-rehearsal.frag']) await copyFile(join(snapshot,name),join(wrongSnapshot,name));
  await writeFile(join(wrongSnapshot,'julia-rehearsal.frag'),'wrong shader');
  await assert.rejects(run(process.execPath,[prepare,wrongSnapshot,clip,join(temp,'wrong-output.json'),...variant],{cwd:root}));
  await assert.rejects(run(process.execPath,[prepare,snapshot,clip,join(temp,'wrong-variant.json'),...(flag?[]:['--full-hd'])],{cwd:root}));
  if(flag){
    const wrongClipOutput=join(temp,'wrong-clip-output.json');
    await assert.rejects(run(process.execPath,[prepare,snapshot,join(snapshot,'approved-deep-zoom.mp4'),wrongClipOutput,'--full-hd'],{cwd:root}));
    await assert.rejects(readFile(wrongClipOutput),{code:'ENOENT'});
  }
  console.log(JSON.stringify({adjacent_frames:report.frames,changed_frames:changed,source_preserved:true,invalid_boundary_rejected:true,wrong_candidate_identity_rejected:true,wrong_shader_rejected:true}));
} finally {
  await rm(temp,{recursive:true,force:true});
}
