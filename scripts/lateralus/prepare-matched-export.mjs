// Explicit, fail-closed preparation for the historical matched export.
// The output is a NEW score; this does not encode video or change live rehearsal.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFile } from 'node:child_process';
import { createReadStream } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const run = promisify(execFile);
const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const inputs = process.argv.slice(2);
const fullHd = inputs.at(-1) === '--full-hd';
if (fullHd) inputs.pop();
const [snapshotArg, clipArg, outputArg, candidateArg] = inputs;
if (!snapshotArg || !clipArg || !outputArg || inputs.length > 4) {
  throw Error('usage: node prepare-matched-export.mjs SNAPSHOT_DIR CLIP OUTPUT_SCORE [CANDIDATE] [--full-hd]');
}
const snapshot = resolve(snapshotArg), clip = resolve(clipArg), output = resolve(outputArg);
const evidencePath = join(root, `docs/research/lateralus/${fullHd?'offline-fullhd-join-nodes.json':'offline-join-nodes.json'}`);
const referencePath = join(root, 'docs/research/lateralus/choreography-snapshot.json');
const scorePath = join(snapshot, 'rehearsal.json');
const pagePath = join(snapshot, 'rehearsal.html');
const shaderPath = join(snapshot, 'julia-rehearsal.frag');
const [evidenceBytes, referenceBytes, scoreBytes, pageBytes, shaderBytes] = await Promise.all([
  readFile(evidencePath), readFile(referencePath), readFile(scorePath), readFile(pagePath), readFile(shaderPath),
]);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
// A changed evidence file needs a reviewed new pinned digest; its own claimed
// hashes cannot authorize a different clip or unrelated export.
assert.equal(hash(evidenceBytes), fullHd
  ? '8353eaed9305d70a959156f52126b0489af3742cc4b65b00c9296db24b9a1849'
  : 'c40b175c36e1b8bff7c9e7ff145088a70b14801c0b0654f05ee4bc8f21d17147', 'Frozen join evidence changed');
const evidence = JSON.parse(evidenceBytes), score = JSON.parse(scoreBytes);
assert.equal(hash(referenceBytes), evidence.reference_sha256, 'Wrong live reference identity');
assert.equal(hash(scoreBytes), evidence.matched_export_score_sha256, 'Wrong historical matched-export score');
assert.equal(hash(pageBytes), evidence.matched_export_page_sha256, 'Wrong matched-export page');
assert.equal(hash(shaderBytes), evidence.matched_export_shader_sha256, 'Wrong matched-export shader');
assert.equal(score.fps, 60);
if (candidateArg) {
  const candidate=JSON.parse(await readFile(resolve(candidateArg)));
  assert.equal(candidate.kind,'historical_offline_join_candidate','Wrong candidate type');
  for(const key of ['reference_sha256','matched_export_score_sha256','offline_clip_sha256','full_hd_clip_sha256'])
    assert.equal(candidate[key],evidence[key],`Candidate ${key} does not match selected export`);
}
if (fullHd) {
  const clipDigest=createHash('sha256');
  for await (const chunk of createReadStream(clip)) clipDigest.update(chunk);
  assert.equal(clipDigest.digest('hex'),evidence.full_hd_clip_sha256,'Full-HD variant requires the verified full-HD clip');
}

const args = ['run','--quiet','--manifest-path',join(root,'runtime-core/Cargo.toml'),
  '--example','validate_offline_join','--',evidencePath,referencePath,scorePath,clip];
if (candidateArg) args.push(resolve(candidateArg));
// Rust streams and hashes the actual clip, checks the real score bytes, enforces
// clip-facing AND outer C2 constraints, and verifies the original 371 frames.
const { stdout } = await run('cargo', args, {cwd:root, maxBuffer:16*1024*1024});
const checked = JSON.parse(stdout);
assert.equal(checked.kind, 'validated_historical_matched_export_joins');
assert.equal(checked.fps, 60);
assert.equal(checked.candidate, Boolean(candidateArg));
assert.equal(checked.discrete_palette, evidence.discrete_palette.value);
assert.equal(checked.adjacent_frames.length, 371);
const columns=[0,1,2,3,4,9,5,6,7,10];
const seen = new Set();
for (const item of checked.adjacent_frames) {
  assert.ok(Number.isInteger(item.frame) && !seen.has(item.frame));
  assert.ok((item.frame>=28755 && item.frame<=28992) || (item.frame>=31248 && item.frame<=31380), 'Override escapes the historical handoff');
  assert.equal(item.values.length, columns.length);
  assert.ok(item.values.every(Number.isFinite));
  assert.equal(score.frames[item.frame][8], checked.discrete_palette);
  for (let i=0;i<columns.length;i++) score.frames[item.frame][columns[i]]=item.values[i];
  seen.add(item.frame);
}
// No existing score is overwritten. The caller must still use the matched page,
// shader and validated clip in an explicit export and revalidate if they change.
await writeFile(output, JSON.stringify(score)+'\n', {flag:'wx'});
console.log(JSON.stringify({kind:'prepared_historical_matched_export_score',output,frames:seen.size,
  variant:fullHd?'full-hd-2026-11-30':'matched-joins',
  matched_export_score_sha256:evidence.matched_export_score_sha256,
  verified_clip_path:clip,matched_page_sha256:evidence.matched_export_page_sha256,
  matched_shader_sha256:evidence.matched_export_shader_sha256,candidate:Boolean(candidateArg),
  note:'Prepared score only; video has not been encoded and live rehearsal was not modified.'}));
