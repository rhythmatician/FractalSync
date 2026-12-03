// End-to-end 1080p edited-handoff safety check using explicitly supplied assets.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const [snapshotArg,clipArg,ffprobe] = process.argv.slice(2);
if(!snapshotArg||!clipArg||!ffprobe)throw Error('usage: node test-render-validated-handoffs.mjs FULL_HD_SNAPSHOT CLIP FFPROBE');
const root=resolve(dirname(fileURLToPath(import.meta.url)),'../..'), snapshot=resolve(snapshotArg),clip=resolve(clipArg);
const temp=await mkdtemp(join(tmpdir(),'fractalsync-validated-render-test-'));
assert.ok(resolve(temp).startsWith(resolve(tmpdir())+sep));
const run=promisify(execFile),hash=x=>createHash('sha256').update(x).digest('hex');
const livePath=join(root,'docs/research/lateralus/choreography-snapshot.json'), scorePath=join(snapshot,'rehearsal.json');
const [live,source]=await Promise.all([readFile(livePath),readFile(scorePath)]);
const helper=join(root,'scripts/lateralus/create-offline-join-candidate.mjs');
const render=join(root,'scripts/lateralus/render-validated-handoffs.mjs');
try {
  const candidate=join(temp,'candidate.json');
  await run(process.execPath,[helper,candidate,'--full-hd'],{cwd:root});
  const noopOut=join(temp,'noop');
  await assert.rejects(run(process.execPath,[render,snapshot,clip,candidate,noopOut],{cwd:root}));
  await assert.rejects(stat(noopOut),{code:'ENOENT'});
  const edited=JSON.parse(await readFile(candidate));
  const reordered={discrete_palette:edited.discrete_palette,adjacent_paths:edited.adjacent_paths.map(p=>({
    interpolation:p.interpolation,knot_jets:p.knot_jets,times:p.times,side:p.side}))};
  const reorderedPath=join(temp,'reordered.json'),reorderedOut=join(temp,'reordered-output');
  await writeFile(reorderedPath,JSON.stringify(reordered));
  await assert.rejects(run(process.execPath,[render,snapshot,clip,reorderedPath,reorderedOut],{cwd:root}));
  await assert.rejects(stat(reorderedOut),{code:'ENOENT'});
  edited.adjacent_paths[0].knot_jets[1][0][0]+=.01;
  const bad=structuredClone(edited);bad.adjacent_paths[0].knot_jets.at(-1)[1][4]+=.01;
  const badPath=join(temp,'bad.json'),badOut=join(temp,'bad-output');
  await writeFile(badPath,JSON.stringify(bad));
  await assert.rejects(run(process.execPath,[render,snapshot,clip,badPath,badOut],{cwd:root,maxBuffer:1024*1024}));
  await assert.rejects(stat(badOut),{code:'ENOENT'});
  await writeFile(candidate,JSON.stringify(edited));
  const output=join(temp,'rendered');
  const {stdout}=await run(process.execPath,[render,snapshot,clip,candidate,output],{cwd:root,maxBuffer:1024*1024});
  const result=JSON.parse(stdout),manifest=JSON.parse(await readFile(join(output,'manifest.json')));
  assert.equal(result.pre_frames,118);assert.equal(result.post_frames,66);
  assert.equal(manifest.kind,'review_required_full_hd_handoff_segments');
  for(const [name,count] of [['pre.h264',118],['post.h264',66]]){
    const probe=await run(ffprobe,['-v','error','-f','h264','-count_frames','-select_streams','v:0',
      '-show_entries','stream=width,height,nb_read_frames','-of','json',join(output,name)],{cwd:root});
    const stream=JSON.parse(probe.stdout).streams[0];
    assert.equal(stream.width,1920);assert.equal(stream.height,1080);assert.equal(Number(stream.nb_read_frames),count);
  }
  assert.equal(hash(await readFile(scorePath)),hash(source));
  assert.equal(hash(await readFile(livePath)),hash(live));
  await assert.rejects(run(process.execPath,[render,snapshot,clip,candidate,output],{cwd:root,maxBuffer:1024*1024}));
  assert.equal(hash(await readFile(scorePath)),hash(source));
  console.log(JSON.stringify({pre_frames:118,post_frames:66,width:1920,height:1080,
    noop_rejected:true,reordered_noop_rejected:true,invalid_jet_rejected:true,overwrite_rejected:true,source_and_live_preserved:true}));
} finally {await rm(temp,{recursive:true,force:true});}
