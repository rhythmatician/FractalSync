// Real offline render/encode smoke check; requires Playwright Chromium + FFmpeg.
import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {startServer} from './serve.mjs';
import {runProcess} from './project-files.mjs';

const directory=await mkdtemp(join(tmpdir(),'fractalsync-video-'));
const {server,workspace,origin}=await startServer({directory,port:0});
try {
  await workspace.create({title:'Video fixture',duration_seconds:.5});
  const wavPath=join(directory,'fixture.wav');
  await runProcess('ffmpeg',['-v','error','-nostdin','-f','lavfi','-i','sine=frequency=220:sample_rate=44100:duration=0.5','-c:a','pcm_s16le',wavPath]);
  const {readFile}=await import('node:fs/promises');
  const bytes=await readFile(wavPath);
  const {asset}=await workspace.addAsset({path:wavPath,sha256:createHash('sha256').update(bytes).digest('hex'),byte_length:bytes.length},'Fixture.wav');
  const project=structuredClone(workspace.project);project.assets.push(asset);project.workspace.audio_asset_id=asset.id;
  await workspace.update({project,revision:workspace.revision});
  const output=await workspace.export('video',{origin,fps:8,width:160,height:90});
  const result=JSON.parse(await runProcess('ffprobe',['-v','error','-show_entries','stream=codec_type,codec_name,width,height,nb_frames:format=duration','-of','json',output]));
  const video=result.streams.find(stream=>stream.codec_type==='video');
  const audio=result.streams.find(stream=>stream.codec_type==='audio');
  assert.equal(video.width,160);assert.equal(video.height,90);assert.equal(video.nb_frames,'4');assert.equal(video.codec_name,'h264');assert.equal(audio.codec_name,'aac');
  assert.equal(Number(result.format.duration),.5);
  console.log('Native video passed: four Rust-evaluated frames, exact 160×90 drawing buffer, H.264 + AAC, 0.5 seconds.');
} finally {await new Promise(resolve=>server.close(resolve));await rm(directory,{recursive:true,force:true});}
