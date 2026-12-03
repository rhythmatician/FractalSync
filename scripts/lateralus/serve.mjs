import {createWriteStream,rmSync} from 'node:fs';
import {readFile,writeFile,mkdtemp,readdir,rm} from 'node:fs/promises';
import {resolve,join,dirname,basename,sep} from 'node:path';
import {tmpdir} from 'node:os';
import {pipeline} from 'node:stream/promises';
import {pathToFileURL} from 'node:url';
import {spawn,spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {trajectoryRehearsalPage} from './trajectory-rehearsal.mjs';
const work=resolve('scripts/lateralus');
const root=resolve('frontend');
const {createServer}=await import(pathToFileURL(resolve('frontend/node_modules/vite/dist/node/index.js')));
if (!process.argv[2] || !process.argv[3]) throw Error('Expected a rehearsal JSON path and a studio audio path');
const audio=resolve(process.argv[3]);
const score=resolve(process.argv[2]);
const bands=process.argv[4] ? resolve(process.argv[4]) : null;
const port=Number(process.env.REHEARSAL_PORT || 3191);
const shaderPath=resolve(root,'../shared/shaders/julia.frag');
const backgroundShader=resolve(work,'chorus-background.glsl');
// Freeze the playback and analysis source together. Later file changes cannot
// silently make the displayed score and crossover analysis use different audio.
const audioBytes=await readFile(audio);
const size=audioBytes.length;
const audioHash=createHash('sha256').update(audioBytes).digest('hex');
const referenceBytes=await readFile(score);
const referenceHash=createHash('sha256').update(referenceBytes).digest('hex');
const rehearsalBytes=await readFile(resolve(work,'rehearsal.html'));
const bridgeTraceBytes=await readFile(resolve('docs/research/lateralus/bridge-cyclebank-recovered.json'));
const bridgeTrace=JSON.parse(bridgeTraceBytes.toString('utf8'));
const bridgeAvailable=bridgeTrace.reference_sha256===referenceHash && bridgeTrace.audio_sha256===audioHash;
const sawtoothTraceBytes=await readFile(resolve('docs/research/lateralus/finale-sawtooth-recovered.json'));
const sawtoothTrace=JSON.parse(sawtoothTraceBytes.toString('utf8'));
const sawtoothAvailable=sawtoothTrace.reference_sha256===referenceHash;
const trackingTraceBytes=await readFile(resolve('docs/research/lateralus/poi-tracking-weights.json'));
const trackingTrace=JSON.parse(trackingTraceBytes.toString('utf8'));
const trackingAvailable=trackingTrace.reference_sha256===referenceHash;
const bandText=bands ? await readFile(bands,'utf8') : null;
const bandHash=bandText === null ? null : createHash('sha256').update(bandText).digest('hex');
const routingBandsAvailable=bandHash==='25671e10faee6c6372ed8f46e95fc80035f829254d7e515995aba4560996271a';
let globalBrightnessBytes=null,globalBrightnessEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/global-brightness-splines.json'));
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='01357ebb311152c5f0b19e3e29ba1bf7ef2eaaa8261bf4c5a3d8637e88560bc7' && evidence.reference_sha256===referenceHash && evidence.bands_sha256===bandHash){globalBrightnessBytes=bytes;globalBrightnessEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let globalSaturationBytes=null,globalSaturationEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/global-saturation-splines.json'));
  const source=await readFile(resolve('docs/research/lateralus/saturation-components.json'));
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='df7897949332647c8e5b508daae2a5859e55f9d8805d5d7124a618a3406b6a02' && evidence.reference_sha256===referenceHash && evidence.source_evidence_sha256===createHash('sha256').update(source).digest('hex')){globalSaturationBytes=bytes;globalSaturationEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let globalRotationBytes=null,globalRotationEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/global-rotation-splines.json'));
  const source=await readFile(resolve('docs/research/lateralus/outro-rotation-spline.json'));
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='40f731299ae6856678082ef50ac3fc935c5c717417b9ef2c0babdc7a8719ec22' && evidence.reference_sha256===referenceHash && evidence.source_evidence_sha256===createHash('sha256').update(source).digest('hex')){globalRotationBytes=bytes;globalRotationEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let globalPhaseBytes=null,globalPhaseEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/global-palette-phase-splines.json'));
  const source=await readFile(resolve('docs/research/lateralus/swing-phase-line.json'));
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='492ad391290609091f9fb7580df83653a5fd432bc68a9fa8289f80a3e866d97d' && evidence.reference_sha256===referenceHash && evidence.source_evidence_sha256===createHash('sha256').update(source).digest('hex')){globalPhaseBytes=bytes;globalPhaseEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let earlyStaticZoomCurves=null,earlyStaticZoomSummary=null;
try {
 const [bytes,original]=await Promise.all(['early-static-zoom-curves.json','opening-camera-components.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes);
 if(sha(bytes)==='8f2a1dcc1e9c500c8634a87c48557dc1c86b8bf5cd1cd58d0c8b5b0b6e993658'&&sha(original)==='4974d3091af5de4d2f8b1e31a96fdcbf5f56d7ca7eb549aa0f35c60a310061c5'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash){earlyStaticZoomCurves=evidence.curves;earlyStaticZoomSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),curves:evidence.curves.map(c=>({id:c.id,start_seconds:c.start_seconds,end_seconds:c.end_seconds,reference_start:c.reference_zoom,reference_end:c.reference_zoom,minimum_zoom:c.minimum_zoom})),scope:'recorded_studio_static_camera',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let introZoomHoldBytes=null,introZoomHoldSummary=null;
try {
 const [bytes,original]=await Promise.all(['intro-zoom-hold-curve.json','opening-camera-components.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes);
 if(sha(bytes)==='1ae6590374d499b519fa627bdc603aab275a2777fd9557f1a83ccc713eec44f0'&&sha(original)==='4974d3091af5de4d2f8b1e31a96fdcbf5f56d7ca7eb549aa0f35c60a310061c5'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash){introZoomHoldBytes=bytes;introZoomHoldSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_zoom,reference_end:evidence.reference_zoom,minimum_zoom:evidence.minimum_zoom,scope:'recorded_studio_static_camera',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let outroCenterCurveBytes=null,outroCenterCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['outro-center-curve.json','constant-camera-centers.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='c518b7a3b7fddb41f9fbf23fde5e9b8c3a504593e36acd7e39b5954adc6e185e'&&sha(original)==='b17db8ddd9906e9926fd72c14e66c245d7f757f7b5f964d1eb127cad0731892a'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash&&camera.reference_sha256===referenceHash){outroCenterCurveBytes=bytes;outroCenterCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_center,reference_end:evidence.reference_center,scope:'recorded_studio_center_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let finaleCenterCurveBytes=null,finaleCenterCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['finale-center-curve.json','constant-camera-centers.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='6dda6277a8eae5c0aa57cd2922b58b14e84b47064e99c3f613e24b43e448b1dc'&&sha(original)==='b17db8ddd9906e9926fd72c14e66c245d7f757f7b5f964d1eb127cad0731892a'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash&&camera.reference_sha256===referenceHash){finaleCenterCurveBytes=bytes;finaleCenterCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_center,reference_end:evidence.reference_center,scope:'recorded_studio_center_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let bridgeCenterCurveBytes=null,bridgeCenterCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['bridge-center-curve.json','constant-camera-centers.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='aedb4c2431e84d3853eb39fa7fffa7828e00f08afd5924956a236f34c8f1d4e8'&&sha(original)==='b17db8ddd9906e9926fd72c14e66c245d7f757f7b5f964d1eb127cad0731892a'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash&&camera.reference_sha256===referenceHash){bridgeCenterCurveBytes=bytes;bridgeCenterCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_center,reference_end:evidence.reference_center,scope:'recorded_studio_center_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let openingCenterCurveBytes=null,openingCenterCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['opening-center-curve.json','constant-camera-centers.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='9c54807f1faa08d350e8ebe1b60fb897549c2ffec9ab44487a9e194d8d939f13'&&sha(original)==='b17db8ddd9906e9926fd72c14e66c245d7f757f7b5f964d1eb127cad0731892a'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash&&camera.reference_sha256===referenceHash){openingCenterCurveBytes=bytes;openingCenterCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_center,reference_end:evidence.reference_center,scope:'recorded_studio_center_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let verseBrightnessEighthBytes=null,verseBrightnessEighthSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/verse-brightness-eighth-drives.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='c9246ae9bc8a1eee6996dab290a866a881430c67c8d3433822a2e992b976912c'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){verseBrightnessEighthBytes=bytes;verseBrightnessEighthSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,segments:evidence.segments.map(x=>({id:x.id,start_seconds:x.first_frame/60,end_seconds:x.end_frame_inclusive/60})),reference_gain:evidence.reference_gain,scope:'timed_eighth_cycle',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let verseBrightnessLowBytes=null,verseBrightnessLowSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/verse-brightness-low-drives.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='d7fa04da24dd4e6bd9bf50249d563c243c062c6e718e38e688a6ad3f9d6eb47d'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){verseBrightnessLowBytes=bytes;verseBrightnessLowSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,segments:evidence.segments.map(x=>({id:x.id,start_seconds:x.first_frame/60,end_seconds:x.end_frame_inclusive/60})),reference_gain:evidence.reference_gain,scope:'recorded_studio_weighted_drives',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let chorus1Post1BrightnessBytes=null,chorus1Post1BrightnessSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/chorus1-post1-brightness-drives.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='86a720b8d21fc5ceed4741f40d89a9535f24de0dfcc9e29410bd93b28e2efd22'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){chorus1Post1BrightnessBytes=bytes;chorus1Post1BrightnessSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_low_gain:evidence.reference_low_gain,reference_high_gain:evidence.reference_high_gain,scope:'recorded_studio_weighted_drives',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let post2BrightnessChaosBytes=null,post2BrightnessChaosSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/post2-brightness-chaos-drives.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='23aa2d0d315ea9f08b59b7508b0d0cd0df26f7ec76647802d524d9ed6fe12927'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){post2BrightnessChaosBytes=bytes;post2BrightnessChaosSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_low_gain:evidence.reference_low_gain,reference_high_gain:evidence.reference_high_gain,scope:'recorded_studio_weighted_drives',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let swingBrightnessLowBytes=null,swingBridgeBrightnessTargetBytes=null,swingBrightnessLowSummary=null;
try{const [bytes,targetBytes]=await Promise.all(['swing-brightness-low-drive.json','bridge-swing-brightness-target.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),target=JSON.parse(targetBytes);if(sha(bytes)==='ba2e0beecd35691b63ce0222d17f90f90df59ec3bd6ab922a2423ae859174397'&&sha(targetBytes)==='23b262d7ae8b0044417c5dae59b453def58827b48130c9b71d61a51700476636'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash&&target.reference_sha256===referenceHash&&target.bands_sha256===bandHash&&target.swing_source_sha256===sha(bytes)){swingBrightnessLowBytes=bytes;swingBridgeBrightnessTargetBytes=targetBytes;swingBrightnessLowSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha(bytes),target_source_sha256:sha(targetBytes),start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,bridge_target_start_seconds:target.first_frame/60,target_source_time:target.target_frame/60,target_low_input:target.target_low_input,bridge_sensitivity:target.bridge_sensitivity,reference_gain:evidence.reference_gain,scope:'recorded_studio_future_target',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let chorus1Post1BrightnessBaseBytes=null,chorus1Post1BrightnessBaseSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/chorus1-post1-brightness-base-source.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='afaf136a76789daa889541972b5aae77d6a356f8b6d9eedc4bc177374c6aca27'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){chorus1Post1BrightnessBaseBytes=bytes;chorus1Post1BrightnessBaseSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_gain:evidence.reference_target,scope:'recorded_studio_warped_source_base',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let bridgeBrightnessBaseBytes=null,bridgeBrightnessBaseSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/bridge-brightness-base-source.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='303986eefb851d4f1c8475151ba57a4f31bdfc5630c41047b42b0fdeaf95e103'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){bridgeBrightnessBaseBytes=bytes;bridgeBrightnessBaseSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_gain:evidence.reference_base,scope:'recorded_studio_future_target_base',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let heldBrightnessFadeBytes=null,heldBrightnessFadeSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/held-brightness-fade-inputs.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='473155803618f781c36e6b4ba807767770cae887cf2e3c2a233e9e515d9598e4'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){heldBrightnessFadeBytes=bytes;heldBrightnessFadeSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_gain:evidence.reference_depth,scope:'recorded_studio_timed_fade',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let heldBrightnessLowBytes=null,heldBrightnessLowSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/held-brightness-low-drive.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='cff7dfed0a3e45b3a2a7e239d5e10bc4acbbdc8a064acf2e93bd0b9e06d226e7'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){heldBrightnessLowBytes=bytes;heldBrightnessLowSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_gain:evidence.reference_gain,scope:'recorded_studio_weighted_drives',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let post2BrightnessRawLowBytes=null,post2BrightnessRawLowSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/post2-brightness-raw-low-drive.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='7345d40257a3ac77af3f403172ce10832749bd88839c33f63db60ee90fd5a957'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){post2BrightnessRawLowBytes=bytes;post2BrightnessRawLowSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_gain:evidence.reference_gain,scope:'recorded_studio_weighted_drives',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let instrumentalSwellMidBytes=null,instrumentalSwellMidSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/instrumental-swell-mid-inputs.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='58c2b5ddb0460783f8a519402202dca8b7fae36d81bdb7d194e2054447a5ecf1'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){instrumentalSwellMidBytes=bytes;instrumentalSwellMidSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_gain:evidence.reference_mid_gain,crash_seconds:evidence.crash_frame/60,scope:'recorded_studio_future_normalized_swell',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let instrumentalBrightnessHighBytes=null,instrumentalBrightnessHighSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/instrumental-brightness-high-drive.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='f0e0beac74ba979ceb04fb8eb1011452494f17033024473859eb6969f3db620e'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){instrumentalBrightnessHighBytes=bytes;instrumentalBrightnessHighSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_gain:evidence.reference_gain,scope:'recorded_studio_weighted_drives',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let chorus2BrightnessHighBytes=null,chorus2BrightnessHighSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/chorus2-brightness-high-drive.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='d9d98a905950496f1aee6fa7f5552c1350afcfb54cc7fafff3abc44b6b9d42ad'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){chorus2BrightnessHighBytes=bytes;chorus2BrightnessHighSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_gain:evidence.reference_gain,scope:'recorded_studio_weighted_drives',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let finaleBrightnessDrivesBytes=null,finaleBrightnessDrivesSummary=null;
try{const bytes=await readFile(resolve('docs/research/lateralus/finale-brightness-drives.json'));const sha=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);if(sha==='5a66aac9bea2abe04a0cf2dd294be4433f1931703c76d04dd79c308000f596d3'&&evidence.reference_sha256===referenceHash&&evidence.bands_sha256===bandHash){finaleBrightnessDrivesBytes=bytes;finaleBrightnessDrivesSummary={reference_sha256:referenceHash,bands_sha256:bandHash,source_sha256:sha,start_seconds:evidence.first_frame/60,end_seconds:evidence.end_frame_inclusive/60,reference_low_gain:evidence.reference_low_gain,reference_kick_gain:evidence.reference_kick_gain,scope:'recorded_studio_weighted_drives',offline_export_supported:false};}}catch(error){if(error.code!=='ENOENT')throw error}
let post1SaturationCurveBytes=null,post1SaturationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['post1-saturation-curve.json','constant-saturation.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='c7a40dfa047734af328099977316918cc313e5b03658e3d0c253e224ccb56f90'&&sha(original)==='d121dc8fc47eca39f57edc365b9a747b2735aae242e483f2eb722029fcc57b92'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){post1SaturationCurveBytes=bytes;post1SaturationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_saturation,reference_end:evidence.reference_saturation,scope:'recorded_studio_saturation_deviation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let post2SaturationCurveBytes=null,post2SaturationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['post2-saturation-curve.json','constant-saturation.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='3c47e5e54e697e212fddf88d6032e58d3a0e96889fef85c893282be23e78193f'&&sha(original)==='d121dc8fc47eca39f57edc365b9a747b2735aae242e483f2eb722029fcc57b92'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){post2SaturationCurveBytes=bytes;post2SaturationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_saturation,reference_end:evidence.reference_saturation,scope:'recorded_studio_saturation_deviation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let swingSaturationCurveBytes=null,swingSaturationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['swing-saturation-curve.json','constant-saturation.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='0563809714df5302fcad67c91d9e0691ddca140e97ce9c5f9b33c27052ec187d'&&sha(original)==='d121dc8fc47eca39f57edc365b9a747b2735aae242e483f2eb722029fcc57b92'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){swingSaturationCurveBytes=bytes;swingSaturationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_saturation,reference_end:evidence.reference_saturation,scope:'recorded_studio_saturation_deviation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let bridgeSaturationCurveBytes=null,bridgeSaturationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['bridge-saturation-curve.json','constant-saturation.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='b8146dc1a3b5cc1a303c74aa78d8bb2954820e3fa1c3d288703d4a287da6ac02'&&sha(original)==='d121dc8fc47eca39f57edc365b9a747b2735aae242e483f2eb722029fcc57b92'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){bridgeSaturationCurveBytes=bytes;bridgeSaturationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_saturation,reference_end:evidence.reference_saturation,scope:'recorded_studio_saturation_deviation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let middleSaturationCurveBytes=null,middleSaturationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['middle-saturation-curve.json','constant-saturation.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='cef35d987120736441c99cfebcc0ef1b1c6c3c7d9b5b3aef5edc125b6ff060af'&&sha(original)==='d121dc8fc47eca39f57edc365b9a747b2735aae242e483f2eb722029fcc57b92'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){middleSaturationCurveBytes=bytes;middleSaturationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_saturation,reference_end:evidence.reference_saturation,scope:'recorded_studio_saturation_deviation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let finaleSaturationCurveBytes=null,finaleSaturationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['finale-saturation-curve.json','constant-saturation.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='35befc5853c9feb745b961ca296000cabadf953d0ca95c512daa2cbb040830c2'&&sha(original)==='d121dc8fc47eca39f57edc365b9a747b2735aae242e483f2eb722029fcc57b92'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){finaleSaturationCurveBytes=bytes;finaleSaturationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_saturation,reference_end:evidence.reference_saturation,scope:'recorded_studio_saturation_deviation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let openingSaturationCurveBytes=null,openingSaturationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['opening-saturation-curve.json','constant-saturation.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='d5b6f27996820e8634bc3c6b72afdc939eb9ab0b3227667d81f5e7b1e875eab2'&&sha(original)==='d121dc8fc47eca39f57edc365b9a747b2735aae242e483f2eb722029fcc57b92'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){openingSaturationCurveBytes=bytes;openingSaturationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_saturation,reference_end:evidence.reference_saturation,scope:'recorded_studio_saturation_deviation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let humanHoldPhaseCurveBytes=null,humanHoldPhaseCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['human-hold-phase-curve.json','constant-palette-phase.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='cce01b40da002b4bc3bf8e617767460a238a2a210b2fb5f3bdd6629fe396ffec'&&sha(original)==='0de3ee8d48ba5415c986f90cd652d7cf6d1a2d3c85831dca29e5ca253992c2f5'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){humanHoldPhaseCurveBytes=bytes;humanHoldPhaseCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_phase,reference_end:evidence.reference_phase,scope:'recorded_studio_inherited_phase_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let bridgePhaseCurveCurveBytes=null,bridgePhaseCurveCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['bridge-phase-curve.json','constant-palette-phase.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='c8f669254095e6105f6ae61a63cb7739e76c03611ab3654ca61387478f50bc7f'&&sha(original)==='0de3ee8d48ba5415c986f90cd652d7cf6d1a2d3c85831dca29e5ca253992c2f5'&&evidence.source_sha256===sha(original)&&camera.reference_sha256===referenceHash&&evidence.reference_sha256===referenceHash){bridgePhaseCurveCurveBytes=bytes;bridgePhaseCurveCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_phase,reference_end:evidence.reference_phase,scope:'recorded_studio_inherited_phase_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let pinchRotationCurveBytes=null,pinchRotationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['pinch-rotation-curve.json','pinch-camera.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='6d9de52ff43935386434d458c000b81fbe43cc53bf5af97dfe3e71b7511055fe'&&sha(original)==='d0a45ee6fe5f005c60e5ed2d0cdcaff7956380f9b6aaf4aa89d09bec61b0ddcc'&&evidence.source_sha256===sha(original)&&evidence.generator_sha256===camera.generator_sha256&&evidence.reference_sha256===referenceHash){pinchRotationCurveBytes=bytes;pinchRotationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_angle,reference_end:evidence.reference_angle,minimum_zoom:evidence.minimum_zoom,scope:'recorded_studio_inherited_rotation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let solo1ZoomCurveBytes=null,solo1ZoomCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['solo1-zoom-curve.json','chorus2-solo-camera.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes),camera=JSON.parse(original);
 if(sha(bytes)==='345c14f7c4639bbc6c2689be7c72797f737e25b253a5e790e98748b9a9ca20e3'&&sha(original)==='26150ddd94ec1d8b0f4c33fef91aed769345e256fcba16f44a241413b0fd40c0'&&evidence.source_sha256===sha(original)&&evidence.generator_sha256===camera.generator_sha256&&evidence.reference_sha256===referenceHash){solo1ZoomCurveBytes=bytes;solo1ZoomCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_zoom,reference_end:evidence.reference_zoom,minimum_zoom:evidence.minimum_zoom,scope:'recorded_studio_log_zoom_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let solo2ZoomCurveBytes=null,solo2ZoomCurveSummary=null;
try {
 const [bytes,original,gate]=await Promise.all(['solo2-zoom-curve.json','human-solo-camera.json','swing-long-rotation-inputs.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes);
 if(sha(bytes)==='d97beff7985873118d91fe0abe7a928c25d609ac4f22773cc76df715c6f1f6fb'&&sha(original)==='ed21ddaa11c13c655036bdc24636f379f006834aa2682cd283255dd5de5bf462'&&sha(gate)==='0c057227d48a11241e87a888c9c4f91d0cf2a8b7a18779e5bd505c137baf47e8'&&evidence.source_sha256===sha(original)&&evidence.gate_sha256===sha(gate)&&evidence.reference_sha256===referenceHash){solo2ZoomCurveBytes=bytes;solo2ZoomCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_zoom,reference_end:evidence.reference_zoom,minimum_zoom:evidence.minimum_zoom,scope:'recorded_studio_log_zoom_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let solo2RotationCurveBytes=null,solo2RotationCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['solo2-rotation-curve.json','human-solo-camera.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes);
 if(sha(bytes)==='b2b910e3b83ed0e95fa88af2be085260bf85f7785cc2025045a761fcc918903d'&&sha(original)==='ed21ddaa11c13c655036bdc24636f379f006834aa2682cd283255dd5de5bf462'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash){solo2RotationCurveBytes=bytes;solo2RotationCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_start,reference_end:evidence.reference_end,state_at_start:evidence.state_at_start,rate:evidence.rate,amplitude:evidence.amplitude,period:evidence.period,age_origin:evidence.age_origin,scope:'recorded_studio_rotation_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let finalePhaseCurveBytes=null,finalePhaseCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['finale-phase-line-nodes.json','finale-phase-components.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes);
 if(sha(bytes)==='94c257ca2355661ebb54723266086fb885d7d0179fa01005aa57508c75733f0f'&&sha(original)==='c9f1ba21966dbee5e4808a0d61b80864d70fed8bb60b00a28b85d0152d3b29f8'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash){finalePhaseCurveBytes=bytes;finalePhaseCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_start,reference_end:evidence.reference_end,source_origin_seconds:evidence.source_origin_seconds,source_span_seconds:evidence.source_span_seconds,power_coefficients:evidence.power_coefficients,scope:'recorded_studio_linear_phase',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let solo2PhaseCurveBytes=null,solo2PhaseCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['solo2-phase-polynomial.json','solo2-phase-components.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes);
 if(sha(bytes)==='2bb01dfec9ea5971c9f0fa8a654257637b4723d5e4657c8326d8b54c6510d330'&&sha(original)==='b9373eef22b3f9073a619032183555da83cd7a7f62f571169fd3eca70a82ca08'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash){solo2PhaseCurveBytes=bytes;solo2PhaseCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_start,reference_end:evidence.reference_end,source_origin_seconds:evidence.source_origin_seconds,source_span_seconds:evidence.source_span_seconds,power_coefficients:evidence.power_coefficients,scope:'recorded_studio_discrete_integral',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let swingSeedCurveBytes=null,swingSeedCurveSummary=null;
try {
 const [bytes,original]=await Promise.all(['swing-seed-nodes.json','swing-seed-spline.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));const sha=x=>createHash('sha256').update(x).digest('hex');const evidence=JSON.parse(bytes);
 if(sha(bytes)==='e75dd8f0e8a4c4a803399a0176757c2af3ca5fa3c6f18ea2fce4dc41006bd521'&&sha(original)==='a605365885f4d68e4999bbeedf1e8a18f3333f5103f9f6353893902e1397ab63'&&evidence.source_sha256===sha(original)&&evidence.reference_sha256===referenceHash){swingSeedCurveBytes=bytes;swingSeedCurveSummary={reference_sha256:referenceHash,source_sha256:sha(bytes),start_seconds:evidence.start_seconds,end_seconds:evidence.end_seconds,reference_start:evidence.reference_start,reference_end:evidence.reference_end,scope:'recorded_studio_seed_curve',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let swingTameBytes=null,swingTameSummary=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/swing-tame-inputs.json'));const hash=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);
 if(hash==='27665de83b7a302245fd59e6f4972e5aa231399aa48d252b5b35de84b2923013'&&evidence.reference_sha256===referenceHash){swingTameBytes=bytes;swingTameSummary={reference_sha256:referenceHash,source_sha256:hash,duration_seconds:14,min:8,max:18,start_seconds:381,end_seconds:399,scope:'recorded_studio_seed',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let bridgeZoomBytes=null,bridgeZoomSummary=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/bridge-zoom-baseline.json'));const hash=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);
 if(hash==='d1b3994d07654c6021500c3ecb8fdde7f2383b25e6ddf57ebaf21b542138c369'&&evidence.reference_sha256===referenceHash&&evidence.cyclebank_sha256===createHash('sha256').update(bridgeTraceBytes).digest('hex')){bridgeZoomBytes=bytes;bridgeZoomSummary={reference_sha256:referenceHash,source_sha256:hash,target:1.35,min:1.2,max:1.5,scope:'recorded_studio_live_rehearsal',offline_export_supported:false,rotation_floor_guard:2.5};}
}catch(error){if(error.code!=='ENOENT')throw error}
let bridgePhaseAnchorBytes=null,bridgePhaseAnchorSummary=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/bridge-phase-anchor-inputs.json'));const hash=createHash('sha256').update(bytes).digest('hex');const evidence=JSON.parse(bytes);
 if(hash==='c26cd2e9b5fe4502c343515a15a1dc4c155b86e0a2a8568032368313edb8f009'&&evidence.reference_sha256===referenceHash){bridgePhaseAnchorBytes=bytes;bridgePhaseAnchorSummary={reference_sha256:referenceHash,source_sha256:hash,gain:0.05,min:0,max:1.5,sample_seconds:300,scope:'recorded_studio_live_rehearsal',offline_export_supported:false};}
}catch(error){if(error.code!=='ENOENT')throw error}
let swingRotationBytes=null,swingLiveRollBytes=null,swingRotationSummary=null;
try {
 const [a,b,c]=await Promise.all(['swing-long-rotation-inputs.json','swing-live-roll-geometry.json','live-spiral-inputs.json'].map(n=>readFile(resolve('docs/research/lateralus',n))));
 const sha=bytes=>createHash('sha256').update(bytes).digest('hex');const sa=JSON.parse(a),sb=JSON.parse(b);
 if(sha(a)==='0c057227d48a11241e87a888c9c4f91d0cf2a8b7a18779e5bd505c137baf47e8'&&sha(b)==='a144e03de7aa2c6cadb1fbef0114be67fcf592a5ce6fbf954350ee846f69ffcb'&&sa.reference_sha256===referenceHash&&sb.reference_sha256===referenceHash&&sb.source_sha256===sha(c)){
  swingRotationBytes=a;swingLiveRollBytes=b;swingRotationSummary={reference_sha256:referenceHash,source_sha256:sha(a),geometry_sha256:sha(b),target:-1.1,min:-1.2,max:-1.0,scope:'live_rehearsal_only',offline_export_supported:false};
 }
}catch(error){if(error.code!=='ENOENT')throw error}
let swingZoomEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/swing-zoom-spline.json'));
  const camera=JSON.parse(await readFile(resolve('docs/research/lateralus/bridge-swing-camera.json')));
  const evidence=JSON.parse(bytes);
  if(evidence.reference_sha256===referenceHash && camera.reference_sha256===referenceHash && camera.spline_sha256===createHash('sha256').update(bytes).digest('hex'))swingZoomEvidence=evidence;
}catch(error){if(error.code!=='ENOENT')throw error}
let introZoomBytes=null,introZoomEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/intro-zoom-spline.json'));
  const source=await readFile(resolve('docs/research/lateralus/opening-camera-components.json'));
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='e008a71822dcee1336b3d23f666ecd3a35d1f1b9d7c333620c222799afe1fd93' && evidence.reference_sha256===referenceHash && evidence.source_sha256===createHash('sha256').update(source).digest('hex')){introZoomBytes=bytes;introZoomEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let swingCenterBytes=null,swingCenterEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/swing-center-envelopes.json'));
  const source=await readFile(resolve('docs/research/lateralus/swing-camera-target.json'));
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='4223e212b1d040192468dc5e699d3fac6549ffd23cf73f9f5612a14d3097c535' && evidence.reference_sha256===referenceHash && evidence.source_sha256===createHash('sha256').update(source).digest('hex')){swingCenterBytes=bytes;swingCenterEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let humanPhaseBytes=null,humanPhaseEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/human-phase-slowdown.json'));
  const source=await readFile(resolve('docs/research/lateralus/human-palette-score.json'));
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='6c4f344cdfa785e457456d808d8d60b0798159eca3ba4ce9f1369a84ba577743' && evidence.reference_sha256===referenceHash && evidence.source_sha256===createHash('sha256').update(source).digest('hex')){humanPhaseBytes=bytes;humanPhaseEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let paletteModeBytes=null,paletteModeEvidence=null;
try {
  const bytes=await readFile(resolve('docs/research/lateralus/palette-mode-nodes.json'));
  const source=await readFile(resolve('docs/research/lateralus/palette-mode-components.json'));
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='f9aebbd56c7af2849545ad9d9fc2fb3f19c5bf414a73320b9b14e80f6607a053' && evidence.reference_sha256===referenceHash && evidence.source_sha256===createHash('sha256').update(source).digest('hex')){paletteModeBytes=bytes;paletteModeEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let gradientWidthBytes=null,gradientWidthEvidence=null;
let versePaletteBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/verse-palette-source.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='4f4bdc742f84e56e6e9ae3ab9ad4ef603092292794609737154e6116f61273d5' && JSON.parse(bytes).reference_sha256===referenceHash)versePaletteBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
  const bytes=await readFile(resolve('docs/research/lateralus/human-gradient-width-nodes.json'));
  const formula=await readFile(resolve(work,'rehearsal-palette.js'));const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')==='aad140ff238d1fe1f81d4054e47d205f0c51ff9ac78986c85194f3c256e3987e' && evidence.reference_sha256===referenceHash && evidence.page_sha256===createHash('sha256').update(rehearsalBytes).digest('hex') && evidence.formula_sha256===createHash('sha256').update(formula).digest('hex')){gradientWidthBytes=bytes;gradientWidthEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let chorus1TraceBytes=null,chorus1Available=false;
let finalePhaseSweepBytes=null;
let chorus1KickZoomBytes=null;
let chorus1LeadinKickBytes=null;
let verse1CyanBytes=null;
let verse1MagentaBytes=null;
let verse1WanderBytes=null;
let verse1ArticulationBytes=null;
let verse1RestBytes=null;
let post2ArcBytes=null;
let post2ReactiveBytes=null;
let solo1GainsBytes=null;
let solo2JointBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/solo2-joint-source.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='c200daaae571c07a30a24479a1a4563f812c8cda909282dad55d595f037109b4' && JSON.parse(bytes).reference_sha256===referenceHash)solo2JointBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/solo1-gains-inputs.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='e4bccefd6d090c377bccfab8530886d82df811299739a8471202c73f6087fc03' && JSON.parse(bytes).reference_sha256===referenceHash)solo1GainsBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/post2-reactive-source.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='8152e4782a13b34f2530a18ca4c63865395bdb764d54311798fe8bfe5c41e1b1' && JSON.parse(bytes).reference_sha256===referenceHash)post2ReactiveBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let post2JoinBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/post2-join-source.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='ec18fc9482060f29cf89fe87e6c2a49264a75531a05c7c00746c4c170fc8e59a' && JSON.parse(bytes).reference_sha256===referenceHash)post2JoinBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/post2-cardioid-source.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='ffe20dd144506659963b7f3591cc70ce08c76c9a6279f1a627d9b0e3d86b953e' && JSON.parse(bytes).reference_sha256===referenceHash)post2ArcBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let verse2RestCompositionValid=false;
try {
 const proof=await readFile(resolve('docs/research/lateralus/verse2-rest-composition.json'));
 verse2RestCompositionValid=createHash('sha256').update(proof).digest('hex')==='4b5b10ff6d401427d50812d7488babb3790c87adda24f9630a7adf84262490e4';
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/verse-rest-gain-inputs.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='c8d4f50d908415e3418ae02c2c015e8ba6d5ed8735ee00e39f02851619ef0d42' && JSON.parse(bytes).reference_sha256===referenceHash)verse1RestBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/verse1-articulation-inputs.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='eac055005d4cbcca68d1fe88524e44ad30cf4feae81807f6ad8631cd35436032' && JSON.parse(bytes).reference_sha256===referenceHash)verse1ArticulationBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/verse1-wander-gain-inputs.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='2b419c29c882511f589da660dd4b0e3b27412e595bddebc779af00fb49ff6c3a' && JSON.parse(bytes).reference_sha256===referenceHash)verse1WanderBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/verse1-magenta-gain-inputs.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='144ecc072054aff5ff0c283c8e94c406f7746ccbe95ff4c447f786a9ab44d5e1' && JSON.parse(bytes).reference_sha256===referenceHash)verse1MagentaBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let verse1CyanClockValid=false;
try {
 const proof=await readFile(resolve('docs/research/lateralus/verse1-cyan-clock-proof.json'));
 verse1CyanClockValid=createHash('sha256').update(proof).digest('hex')==='754dcbf4ae206c7de2d3145a2948d1b5d9201c8fef1d151b5c922d5cb1c9bcbb';
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/verse1-cyan-gain-inputs.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='1b934dc7de48cdd8614681e378312a62c935272393bfe1b097b9df0bd8b3c14a' && JSON.parse(bytes).reference_sha256===referenceHash)verse1CyanBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/chorus1-leadin-kick-inputs.json'));
 if(createHash('sha256').update(bytes).digest('hex')==='9013105655681eab3c99e0b2b5a46e3cca395278baf492b1c7a25eef6fae3325' && JSON.parse(bytes).reference_sha256===referenceHash)chorus1LeadinKickBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/chorus1-camera-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='6e56752ec8630ac0a6c655d1c6d6c8c917c0dc0b6f2d48821fe6565db1fb5261' && evidence.reference_sha256===referenceHash)chorus1KickZoomBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let instrumentalZoomBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/opening-camera-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='4974d3091af5de4d2f8b1e31a96fdcbf5f56d7ca7eb549aa0f35c60a310061c5' && evidence.reference_sha256===referenceHash)instrumentalZoomBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let pre2GuitarZoomBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/pre2-post2-camera.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='d732abf9fa8c3b4305a5c82a20b7f147b1c7e24c7fdd43cff40a2e9422e2a503' && evidence.reference_sha256===referenceHash)pre2GuitarZoomBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let finaleKickBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/finale-camera-kick-inputs.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='ba350894e5210dc8e95eda552a25c5c67665280f99684a4ef88883ee07c9829e' && evidence.reference_sha256===referenceHash)finaleKickBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let outroRollTimingBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/outro-rotation-spline.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='815d1ea55cfcab1a1b09723a58762c2be6cbc6a9a3ba95ab06a6906d894ab790' && evidence.reference_sha256===referenceHash)outroRollTimingBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let finaleCameraWarpBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/finale-camera-warp.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='c4ce34b6878b112682dd1b71f267989601d9ef78d5d28f3987bc93e8a9080a00' && evidence.reference_sha256===referenceHash)finaleCameraWarpBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let chorus2HandoffZoomBytes=null;
let chorus2ZoomSourceBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/chorus2-zoom-inputs.json'));
 const source=await readFile(resolve('docs/research/lateralus/chorus2-solo-camera.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='b08613c5adb5b8b89cc921aea2aea3273bb5695385cc7071ed412d203425313e' && evidence.reference_sha256===referenceHash && evidence.camera_source_sha256===createHash('sha256').update(source).digest('hex'))chorus2ZoomSourceBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/chorus2-handoff-zoom-spline.json'));
 const evidence=JSON.parse(bytes);
 const source=await readFile(resolve('docs/research/lateralus',evidence.source_file));
 if(createHash('sha256').update(bytes).digest('hex')==='4382c120b813f353f16a47af0964067cbf65ce7dfde9722ab8986437658c5a0e' && evidence.reference_sha256===referenceHash && evidence.source_sha256===createHash('sha256').update(source).digest('hex'))chorus2HandoffZoomBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let humanRunawayBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/human-runaway-inputs.json'));
 const spline=await readFile(resolve('docs/research/lateralus/human-seed-spline.json'));
 const release=await readFile(resolve('docs/research/lateralus/human-release-inputs.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='5206c5b2fa7bb31a879f63825d7bde14a46c3561eb73789ef9b915cb45abcd27' && evidence.reference_sha256===referenceHash && evidence.spline_sha256===createHash('sha256').update(spline).digest('hex') && evidence.release_sha256===createHash('sha256').update(release).digest('hex') && trackingAvailable)humanRunawayBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let chorusSweepBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/chorus-sweep-source.json'));
 const source=await readFile(resolve('docs/research/lateralus/early-phase-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='c796bad34cd5a4948b1d8d7e8346adc5f8b9de8cb4786eb9570fee8c42d9adb0' && evidence.reference_sha256===referenceHash && evidence.source_sha256===createHash('sha256').update(source).digest('hex'))chorusSweepBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let pinchHeldDriftBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/pinch-drift-inputs.json'));
 const spiral=await readFile(resolve('docs/research/lateralus/choreography-live-spiral-c-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='ddb8b0a94adb6631a4a5f99282baa434f19b839cdd96edc7fa0fdace3a1db1ec' && evidence.reference_sha256===referenceHash && evidence.spiral_evidence_sha256===createHash('sha256').update(spiral).digest('hex'))pinchHeldDriftBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let bridgeSixBytes=null;
let swingStartBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/swing-seed-spline.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='a605365885f4d68e4999bbeedf1e8a18f3333f5103f9f6353893902e1397ab63' && evidence.reference_sha256===referenceHash)swingStartBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let bridgeThumpBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/bridge-thump-inputs.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='a0775e0f8e3b035aeb149f73e3442b1fa8daee2e758a266c80b78bf86bb6580e' && evidence.reference_sha256===referenceHash)bridgeThumpBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let bridgeLowBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/bridge-low-inputs.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='d51038a93fed1bbd20af3fd19d149254f7a30bcf9b907308128ded2bd8cbbbba' && evidence.reference_sha256===referenceHash)bridgeLowBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/choreography-bridge-c-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='87b7d320f4e2cfd7aff9e7a5b04f85e6c7fed8bf24e080b600fb95f7b3cde08d' && evidence.reference_sha256===referenceHash)bridgeSixBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let chorus2RadialBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/chorus2-composite-inputs.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='8e3613147b84ac140076ec572d8e982433d7aa30abb0eef96554875c65768621' && evidence.reference_sha256===referenceHash && trackingAvailable)chorus2RadialBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let pinchPhaseMidBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/pinch-phase-inputs.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='4b5271189c5676a0ec7ffb298799b3b679b583abcdb7fb03f097a8a0f5498882' && evidence.reference_sha256===referenceHash)pinchPhaseMidBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let pitstopBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/pitstop-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='d6d6dee45662cf52969ac6009c8b84aa593ecba3ffc35397990dca3615aa0bc1' && evidence.reference_sha256===referenceHash)pitstopBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let introSeedRadialBytes=null;
let introOrbitBytes=null,introSwellBytes=null;
try {
 const orbit=await readFile(resolve('docs/research/lateralus/intro-orbit-inputs.json'));
 const swell=await readFile(resolve('docs/research/lateralus/intro-swell-inputs.json'));
 if(createHash('sha256').update(orbit).digest('hex')==='aeba1697be514b01d07b785ad95255542c4e97a55b32cc3a3084044f55662150' && createHash('sha256').update(swell).digest('hex')==='e8b5178be71812aee87e4abed3d6954d9e9f4652e57b5b2f09ab07a048569b12' && JSON.parse(orbit).reference_sha256===referenceHash && JSON.parse(swell).reference_sha256===referenceHash){introOrbitBytes=orbit;introSwellBytes=swell;}
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/intro-seed-radial.json'));
 const evidence=JSON.parse(bytes);
 let valid=createHash('sha256').update(bytes).digest('hex')==='007b0bcd1a71598d4bafa60503e06d103580f6ea0d2fee5e2d82a155dcd9b465' && evidence.reference_sha256===referenceHash;
 for(const [name,hash] of Object.entries(evidence.source_sha256))valid&&=createHash('sha256').update(await readFile(resolve('docs/research/lateralus',name))).digest('hex')===hash;
 if(valid)introSeedRadialBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let post1GainBytes=null;
let post1EntryBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/post1-entry-source.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='ddfb5731853e49c3cb887c39fce15ea2c66c756d5c3a5a951b64591f18a2f392' && evidence.reference_sha256===referenceHash)post1EntryBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/post1-gain-response.json'));
 const evidence=JSON.parse(bytes);
 let valid=createHash('sha256').update(bytes).digest('hex')==='3cdfcbe1e83043f4d3dfe4612d4718ae36cc79919cc55183512e7be3a80213fe' && evidence.reference_sha256===referenceHash;
 for(const [name,hash] of Object.entries(evidence.source_sha256))valid&&=createHash('sha256').update(await readFile(resolve('docs/research/lateralus',name))).digest('hex')===hash;
 if(valid)post1GainBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let outroSeedBytes=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/choreography-pinch-held-c-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='0d1cd0f46daa4184d0aabc35414da4a6327e91ba82643c673addefe1c0fb0de1' && evidence.reference_sha256===referenceHash)outroSeedBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
let outroZoomKickBytes=null,outroZoomKickEvidence=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/outro-camera-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='29f11c01bcd0e910319a48e9bfb6e3afd2caf554d27105ea7196085a8ba0c14d' && evidence.reference_sha256===referenceHash){outroZoomKickBytes=bytes;outroZoomKickEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
let solo2PhaseBytes=null,solo2PhaseEvidence=null;
try {
 const bytes=await readFile(resolve('docs/research/lateralus/solo2-phase-unit.json'));
 const source=await readFile(resolve('docs/research/lateralus/solo2-phase-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='7a12846ea9a99c85034f5acc1010426f8f5068b01b5fcaac2801ab8b8aa8ccc9' && evidence.reference_sha256===referenceHash && evidence.source_sha256===createHash('sha256').update(source).digest('hex')){solo2PhaseBytes=bytes;solo2PhaseEvidence=evidence;}
}catch(error){if(error.code!=='ENOENT')throw error}
try {
 const bytes=await readFile(resolve('docs/research/lateralus/finale-phase-components.json'));
 const evidence=JSON.parse(bytes);
 if(createHash('sha256').update(bytes).digest('hex')==='c9f1ba21966dbee5e4808a0d61b80864d70fed8bb60b00a28b85d0152d3b29f8' && evidence.reference_sha256===referenceHash) finalePhaseSweepBytes=bytes;
}catch(error){if(error.code!=='ENOENT')throw error}
try{
  const bytes=await readFile(resolve('docs/research/lateralus/choreography-chorus1-source-trace.json'));
  const trace=JSON.parse(bytes),hash=createHash('sha256').update(bytes).digest('hex');
  if(hash==='bc6902ed1ced0af51ff7c109b02679a37a08d371d13cf023d0dc0030f41545b6'&&trace.reference_sha256===referenceHash&&trace.bands_sha256===bandHash&&trace.source_bands_sha256==='7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884'){chorus1TraceBytes=bytes;chorus1Available=true}
}catch(error){if(error.code!=='ENOENT')throw error}
// Verse 2 replays use the exact historical generator inputs. Freeze all bytes
// before accepting requests so a changed source cannot silently alter a preview.
const verse2SourceDir=resolve(process.env.FRACTALSYNC_VERSE2_SOURCE_DIR || '../FractalSync/tmp/live-setlist');
const verse2Specs=[
  ['bands.txt',join(verse2SourceDir,'lateralus-full-bands-guitar.txt'),'7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884'],
  ['finale.json',join(verse2SourceDir,'lateralus-finale-rehearsal.json'),'7420389af27402db53fc9bed1bbf0b5a6f09bb17e0fbdb413ec2187fadcfc6c3'],
  ['routes.json',join(verse2SourceDir,'map-geodesic-screen.json'),'22644906fbdf88bf8cc3f6a9f5a6f7b735bee200cbd45e4b1c170d1063277c6a'],
  ['phrases.json',resolve('docs/research/lateralus/annotations/studio-rehearsal-phrases.json'),'8cdb4b741b72c0ffdb89aa85a92de45665ac100b8dd66c22c375da9b04dd0760'],
  ['studio-vocal-onsets.json',resolve('docs/research/lateralus/annotations/studio-vocal-onsets.json'),'f94c36957cb0fbe8410341c283acad6cb37351180914d26169c61c70308df48c'],
];
let verse2Sources=null;
try {
  const entries=await Promise.all(verse2Specs.map(async ([name,path,hash])=>{
    const bytes=await readFile(path);
    if(createHash('sha256').update(bytes).digest('hex')!==hash) throw Error(`Verse 2 source mismatch: ${name}`);
    return [name,bytes];
  }));
  if(referenceHash==='adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565') verse2Sources=entries;
} catch(error) { if(error.code!=='ENOENT' && !error.message.startsWith('Verse 2 source mismatch:')) throw error; }
async function verse2Replays(routing){
  const dir=await mkdtemp(join(tmpdir(),'fractalsync-verse2-'));
  try {
    await Promise.all(verse2Sources.map(([name,bytes])=>writeFile(join(dir,name),bytes)));
    await writeFile(join(dir,'routing.json'),JSON.stringify(routing));
    const args=['run','--release','--quiet','-p','runtime_core','--example','rehearse_lateralus_full','--',
      join(dir,'bands.txt'),join(dir,'finale.json'),join(dir,'phrases.json'),join(dir,'routes.json')];
    await capture('cargo',[...args,join(dir,'baseline.json')],'');
    await capture('cargo',[...args,join(dir,'edited.json'),join(dir,'routing.json')],'');
    const [baseline,edited]=await Promise.all(['baseline.json','edited.json'].map(async name=>JSON.parse(await readFile(join(dir,name),'utf8')).frames));
    return {baseline,edited};
  } finally { await rm(dir,{recursive:true,force:true}); }
}
const scoreInfo=JSON.parse(referenceBytes.toString('utf8'));
// Optional, fingerprinted excerpt: the stem starts at studio time 201 s.
let guitarStemBytes=null;
try {
  const bytes=await readFile(resolve('../FractalSync/tmp/live-setlist/prechorus2-studio-stems/other.wav'));
  if(createHash('sha256').update(bytes).digest('hex')==='34843aa2b98435110bd960a9ccc51370c5764cfeff9a840ee2b0c34c163b12c7' && referenceHash==='adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565' && audioHash==='c94dfa6f30e65fbd84080721fca8602c9e9685fffb6ed0c8809bd7eb5da11525') guitarStemBytes=bytes;
} catch(error) { if(error.code!=='ENOENT') throw error; }

const ffmpeg=process.env.FFMPEG_PATH || 'ffmpeg';
const ffprobe=process.env.FFPROBE_PATH || (process.env.FFMPEG_PATH ? join(dirname(ffmpeg),process.platform==='win32'?'ffprobe.exe':'ffprobe') : 'ffprobe');
const executableAvailable=program=>spawnSync(program,['-version'],{windowsHide:true,stdio:'ignore'}).status===0;
const ffmpegReady=executableAvailable(ffmpeg)&&executableAvailable(ffprobe);
const crossoverError=!bandText?'Provide the reference RMS bands to enable crossover analysis.':!ffmpegReady?'FFmpeg and ffprobe are required; set FFMPEG_PATH and FFPROBE_PATH or add them to PATH.':null;
let audioPromise=null,pcmDirectory=null,retunedCache=null;

function capture(program,args,input,timeoutMs=120000){
  return new Promise((accept,reject)=>{
    const child=spawn(program,args,{cwd:resolve('.'),windowsHide:true});let out='',err='',done=false;
    child.stdout.setEncoding('utf8');child.stderr.setEncoding('utf8');
    child.stdout.on('data',chunk=>out+=chunk);child.stderr.on('data',chunk=>err+=chunk);
    const timeout=setTimeout(()=>{if(!done)child.kill();},timeoutMs);
    child.on('error',error=>{if(done)return;done=true;clearTimeout(timeout);reject(error)});
    child.on('close',code=>{if(done)return;done=true;clearTimeout(timeout);code===0?accept(out):reject(new Error(err.trim()||`${program} failed or timed out`))});
    child.stdin.on('error',()=>{});child.stdin.end(input);
  });
}
function decodeToFile(path,channels){
  return new Promise((accept,reject)=>{
    const terms=Array.from({length:channels},(_,i)=>`${1/channels}*c${i}`).join('+');
    const child=spawn(ffmpeg,['-v','error','-i','pipe:0','-map','0:a:0','-af',`pan=mono|c0=${terms}`,'-ac','1','-f','f32le','-acodec','pcm_f32le','pipe:1'],{windowsHide:true});
    let err='';child.stderr.setEncoding('utf8');child.stderr.on('data',chunk=>err+=chunk);
    const ended=new Promise((done,fail)=>{child.on('error',fail);child.on('close',code=>code===0?done():fail(new Error(err.trim()||'Audio decoding failed')))});
    child.stdin.on('error',()=>{});child.stdin.end(audioBytes);
    Promise.all([pipeline(child.stdout,createWriteStream(path)),ended]).then(accept,reject);
  });
}
function calibratedAudio(){
  if(crossoverError)return Promise.reject(new Error(crossoverError));
  if(audioPromise)return audioPromise;
  audioPromise=(async()=>{
    const raw=await capture(ffprobe,['-v','error','-select_streams','a:0','-show_entries','stream=sample_rate,channels','-of','json','-i','pipe:0'],audioBytes);
    const stream=JSON.parse(raw).streams?.[0], sampleRate=Number(stream?.sample_rate), channels=Number(stream?.channels);
    if(!Number.isFinite(sampleRate)||sampleRate<12000||sampleRate>384000||!Number.isInteger(channels)||channels<1||channels>8)throw Error('Unsupported audio sample rate or channel count.');
    pcmDirectory=await mkdtemp(join(tmpdir(),'fractalsync-editor-'));const path=join(pcmDirectory,'source.f32le');
    await decodeToFile(path,channels);
    const result=await capture('cargo',['run','--release','--quiet','-p','runtime_core','--example','crossover_calibrate'],JSON.stringify({pcm_path:path,sample_rate:sampleRate,fps:scoreInfo.fps,frame_count:scoreInfo.frames.length,bands:bandText}));
    const calibration=JSON.parse(result);
    return {path,sampleRate,normalizers:calibration.normalizers,maximumDifference:calibration.maximum_difference};
  })().catch(error=>{audioPromise=null;throw error});
  return audioPromise;
}
function crossoverEdited(value){
  if(value==null)return false;
  if(typeof value!=='object'||!Array.isArray(value.low_hz?.keyframes)||!Array.isArray(value.high_hz?.keyframes))return true;
  return value.low_hz.keyframes.some(k=>k.value!==180)||value.high_hz.keyframes.some(k=>k.value!==1600);
}
function retune(curves){
  const key=JSON.stringify(curves);
  if(retunedCache?.key===key)return retunedCache.promise;
  const promise=(async()=>{
    const pcm=await calibratedAudio();
    const result=await capture('cargo',['run','--release','--quiet','-p','runtime_core','--example','crossover_retune'],JSON.stringify({pcm_path:pcm.path,sample_rate:pcm.sampleRate,fps:scoreInfo.fps,frame_count:scoreInfo.frames.length,normalizers:pcm.normalizers,crossovers:curves}));
    JSON.parse(result);return {json:result,sampleRate:pcm.sampleRate};
  })();
  retunedCache={key,promise};promise.catch(()=>{if(retunedCache?.promise===promise)retunedCache=null});return promise;
}
process.once('exit',()=>{
  if(pcmDirectory&&resolve(pcmDirectory).startsWith(resolve(tmpdir())+sep)&&basename(pcmDirectory).startsWith('fractalsync-editor-'))rmSync(pcmDirectory,{recursive:true,force:true});
});
const server=await createServer({root,configFile:false,appType:'custom',server:{host:'127.0.0.1',port,strictPort:true}});
const files={
  '/performance-live':['text/html; charset=utf-8',resolve(work,'performance-live.html')],
  '/performance':['text/html; charset=utf-8',resolve(work,'performance.html')],
  '/__performance_demo.json':['application/json',resolve('docs/examples/performance-demo.json')],
  '/__performance_shader.frag':['text/plain',shaderPath],
  '/__parameter-contribution-canvas.mjs':['text/javascript; charset=utf-8',resolve(work,'parameter-contribution-canvas.mjs')],
  '/__routing-parameter-inspector.mjs':['text/javascript; charset=utf-8',resolve(work,'routing-parameter-inspector.mjs')],
  '/__regionless-envelope-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'regionless-envelope-lane.mjs')],
  '/__typed-route-envelope-lanes.mjs':['text/javascript; charset=utf-8',resolve(work,'typed-route-envelope-lanes.mjs')],
  '/__lane-side-inspector.mjs':['text/javascript; charset=utf-8',resolve(work,'lane-side-inspector.mjs')],
  '/__timeline-lane-sizing.mjs':['text/javascript; charset=utf-8',resolve(work,'timeline-lane-sizing.mjs')],
  '/rehearsal':['text/html; charset=utf-8',resolve(work,'rehearsal.html')],
  '/__patchbay-prototype.mjs':['text/javascript; charset=utf-8',resolve(work,'patchbay-prototype.mjs')],
  '/__brightness-offset-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'brightness-offset-lane.mjs')],
  '/__rotation-source-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'rotation-source-lane.mjs')],
  '/__phase-source-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'phase-source-lane.mjs')],
  '/__early-static-zoom-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'early-static-zoom-lane.mjs')],
  '/__intro-zoom-hold-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'intro-zoom-hold-lane.mjs')],
  '/__chorus1-post1-brightness-base-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus1-post1-brightness-base-lane.mjs')],
 '/__bridge-brightness-base-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-brightness-base-lane.mjs')],
 '/__held-brightness-fade-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'held-brightness-fade-lane.mjs')],
 '/__instrumental-swell-mid-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'instrumental-swell-mid-lane.mjs')],
 '/__swing-brightness-low-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'swing-brightness-low-lane.mjs')],
 '/__held-brightness-low-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'held-brightness-low-lane.mjs')],
 '/__post2-brightness-raw-low-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post2-brightness-raw-low-lane.mjs')],
 '/__instrumental-brightness-high-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'instrumental-brightness-high-lane.mjs')],
 '/__chorus1-post1-brightness-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus1-post1-brightness-lane.mjs')],
 '/__chorus2-brightness-high-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus2-brightness-high-lane.mjs')],
 '/__post2-brightness-chaos-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post2-brightness-chaos-lane.mjs')],
 '/__verse-brightness-eighth-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'verse-brightness-eighth-lane.mjs')],
 '/__verse-brightness-low-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'verse-brightness-low-lane.mjs')],
 '/__finale-brightness-drives-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'finale-brightness-drives-lane.mjs')],
 '/__post1-saturation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post1-saturation-curve-lane.mjs')],
 '/__post2-saturation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post2-saturation-curve-lane.mjs')],
 '/__swing-saturation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'swing-saturation-curve-lane.mjs')],
 '/__bridge-saturation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-saturation-curve-lane.mjs')],
 '/__middle-saturation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'middle-saturation-curve-lane.mjs')],
 '/__finale-saturation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'finale-saturation-curve-lane.mjs')],
 '/__opening-saturation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'opening-saturation-curve-lane.mjs')],
 '/__human-hold-phase-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'human-hold-phase-curve-lane.mjs')],
 '/__bridge-phase-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-phase-curve-lane.mjs')],
 '/__outro-center-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'outro-center-curve-lane.mjs')],
 '/__finale-center-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'finale-center-curve-lane.mjs')],
 '/__bridge-center-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-center-curve-lane.mjs')],
 '/__opening-center-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'opening-center-curve-lane.mjs')],
 '/__pinch-rotation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'pinch-rotation-curve-lane.mjs')],
 '/__solo1-zoom-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo1-zoom-curve-lane.mjs')],
  '/__solo2-zoom-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo2-zoom-curve-lane.mjs')],
  '/__solo2-rotation-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo2-rotation-curve-lane.mjs')],
  '/__finale-phase-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'finale-phase-curve-lane.mjs')],
  '/__solo2-phase-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo2-phase-curve-lane.mjs')],
  '/__swing-seed-curve-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'swing-seed-curve-lane.mjs')],
  '/__swing-tame-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'swing-tame-lane.mjs')],
  '/__solo2-rotation-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo2-rotation-lane.mjs')],
  '/__solo2-zoom-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo2-zoom-lane.mjs')],
  '/__bridge-zoom-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-zoom-lane.mjs')],
  '/__bridge-phase-anchor-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-phase-anchor-lane.mjs')],
  '/__swing-rotation-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'swing-rotation-lane.mjs')],
  '/__swing-zoom-source-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'swing-zoom-source-lane.mjs')],
  '/__intro-zoom-source-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'intro-zoom-source-lane.mjs')],
  '/__swing-center-source-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'swing-center-source-lane.mjs')],
  '/__human-phase-source-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'human-phase-source-lane.mjs')],
  '/__palette-mode-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'palette-mode-lane.mjs')],
  '/__gradient-width-source-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'gradient-width-source-lane.mjs')],
 '/__finale-phase-sweep-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'finale-phase-sweep-lane.mjs')],
 '/__solo2-phase-cycles-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo2-phase-cycles-lane.mjs')],
 '/__outro-zoom-kick-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'outro-zoom-kick-lane.mjs')],
 '/__outro-seed-gains-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'outro-seed-gains-lane.mjs')],
 '/__post1-orbit-gain-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post1-orbit-gain-lane.mjs')],
 '/__intro-seed-radial-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'intro-seed-radial-lane.mjs')],
 '/__intro-angle-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'intro-angle-lane.mjs')],
 '/__pitstop-gains-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'pitstop-gains-lane.mjs')],
 '/__pinch-phase-mid-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'pinch-phase-mid-lane.mjs')],
 '/__chorus2-radial-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus2-radial-lane.mjs')],
 '/__pinch-seed-high-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'pinch-seed-high-lane.mjs')],
 '/__outro-phase-gains-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'outro-phase-gains-lane.mjs')],
 '/__bridge-six-seed-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-six-seed-lane.mjs')],
 '/__bridge-low-seed-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-low-seed-lane.mjs')],
 '/__bridge-thump-seed-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-thump-seed-lane.mjs')],
 '/__bridge-anchor-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'bridge-anchor-lane.mjs')],
 '/__swing-start-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'swing-start-lane.mjs')],
 '/__pinch-held-drift-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'pinch-held-drift-lane.mjs')],
 '/__outro-destination-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'outro-destination-lane.mjs')],
 '/__chorus-sweeps-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus-sweeps-lane.mjs')],
 '/__human-runaway-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'human-runaway-lane.mjs')],
 '/__chorus2-handoff-timing-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus2-handoff-timing-lane.mjs')],
 '/__finale-camera-advance-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'finale-camera-advance-lane.mjs')],
 '/__outro-roll-timing-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'outro-roll-timing-lane.mjs')],
 '/__outro-pullback-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'outro-pullback-lane.mjs')],
 '/__finale-kick-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'finale-kick-lane.mjs')],
 '/__pre2-guitar-zoom-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'pre2-guitar-zoom-lane.mjs')],
 '/__chorus2-kick-zoom-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus2-kick-zoom-lane.mjs')],
 '/__instrumental-zoom-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'instrumental-zoom-lane.mjs')],
 '/__chorus1-kick-zoom-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus1-kick-zoom-lane.mjs')],
 '/__chorus1-leadin-kick-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus1-leadin-kick-lane.mjs')],
 '/__verse1-cyan-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'verse1-cyan-lane.mjs')],
 '/__verse1-magenta-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'verse1-magenta-lane.mjs')],
 '/__verse1-wander-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'verse1-wander-lane.mjs')],
 '/__verse1-articulation-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'verse1-articulation-lane.mjs')],
 '/__verse1-rest-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'verse1-rest-lane.mjs')],
 '/__verse-palette-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'verse-palette-lane.mjs')],
 '/__post2-arc-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post2-arc-lane.mjs')],
 '/__post2-join-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post2-join-lane.mjs')],
 '/__post2-radius-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post2-radius-lane.mjs')],
 '/__post2-reactive-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post2-reactive-lane.mjs')],
 '/__solo1-gains-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo1-gains-lane.mjs')],
 '/__solo2-gains-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'solo2-gains-lane.mjs')],
 '/__chorus1-timeline-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'chorus1-timeline-lane.mjs')],
 '/__saturation-base-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'saturation-base-lane.mjs')],
 '/__human-hue-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'human-hue-lane.mjs')],
 '/__post2-fade-timing-lane.mjs':['text/javascript; charset=utf-8',resolve(work,'post2-fade-timing-lane.mjs')],
  '/__patchbay-prototype.css':['text/css; charset=utf-8',resolve(work,'patchbay-prototype.css')],
  '/__offline-boundary-inspector.mjs':['text/javascript; charset=utf-8',resolve(work,'offline-boundary-inspector.mjs')],
  '/__offline-boundary-inspector.css':['text/css; charset=utf-8',resolve(work,'offline-boundary-inspector.css')],
  '/__offline-join-nodes.json':['application/json',resolve('docs/research/lateralus/offline-join-nodes.json')],
  '/choreography':['text/html; charset=utf-8',resolve(work,'editor.html')],
  '/verse2-ab':['text/html; charset=utf-8',resolve(work,'verse2-ab.html')],
  '/guitar-band-ab':['text/html; charset=utf-8',resolve(work,'guitar-band-ab.html')],
  '/__rehearsal-palette.js':['text/javascript; charset=utf-8',resolve(work,'rehearsal-palette.js')],
  '/__choreography-recovery.json':['application/json',resolve(work,'choreography-recovery.json')],
  '/__recovered-seed-mappings.json':['application/json',resolve('docs/research/lateralus/recovered-seed-mappings.json')],
  '/__outro-camera-components.json':['application/json',resolve('docs/research/lateralus/outro-camera-components.json')],
  '/__verse2-brightness.json':['application/json',resolve('docs/research/lateralus/choreography-verse2-brightness-components.json')],
  '/__verse2-seed-components.json':['application/json',resolve('docs/research/lateralus/choreography-verse2-c-components.json')],
  '/__brightness-base-fits.json':['application/json',resolve('docs/research/lateralus/choreography-brightness-base-fits.json')],
  '/__brightness-prior-sparse-migration.json':['application/json',resolve('docs/research/lateralus/brightness-prior-sparse-migration.json')],
};
server.middlewares.use(async(req,res,next)=>{
  try {
    const url=req.url?.split('?')[0];
if(url==='/__offline-fullhd-join-nodes.json'){
  let bytes;try{bytes=await readFile(resolve('docs/research/lateralus/offline-fullhd-join-nodes.json'));}
  catch(error){if(error.code==='ENOENT'){res.writeHead(404);return res.end('Full-HD boundary evidence unavailable.');}throw error;}
  const evidence=JSON.parse(bytes);
  if(createHash('sha256').update(bytes).digest('hex')!=='8353eaed9305d70a959156f52126b0489af3742cc4b65b00c9296db24b9a1849'||evidence.reference_sha256!==referenceHash){
    res.writeHead(409);return res.end('Full-HD boundary evidence does not match the active reference.');
  }
  res.setHeader('Content-Type','application/json');return res.end(bytes);
}
if(url==='/__verse2-ab.json'){
  let comparison;try{comparison=JSON.parse(await readFile(resolve('tmp/verse2-fit-ab.json'),'utf8'))}catch(error){if(error.code==='ENOENT'){res.writeHead(404);return res.end('Comparison has not been generated.')}throw error}
  const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
  const trace=await readFile(resolve('docs/research/lateralus/choreography-verse2-c-components.json'));
  const fit=await readFile(resolve('docs/research/lateralus/choreography-verse2-path.json'));
  if(comparison.reference_sha256!==referenceHash||comparison.trace_sha256!==hash(trace)||comparison.fit_sha256!==hash(fit)){res.writeHead(409);return res.end('Comparison evidence does not match the active reference.');}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({...comparison,expected_reference_sha256:referenceHash}));
}
if(url==='/__guitar-band-ab.json'){
  let comparison;try{comparison=JSON.parse(await readFile(resolve('../FractalSync/tmp/live-setlist/guitar-band-comparison.json'),'utf8'))}catch(error){if(error.code==='ENOENT'){res.writeHead(404);return res.end('Comparison has not been generated.')}throw error}
  if(comparison.reference_sha256!==referenceHash||comparison.audio_sha256!==audioHash){res.writeHead(409);return res.end('Comparison does not match this score and audio.');}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(comparison));
}
if (url === '/__camera-history.json') {
  const directory=resolve('docs/research/lateralus'),artifacts=[];
  for(const name of ['human-solo-camera.json','pinch-camera.json','chorus1-camera-components.json','chorus2-solo-camera.json','opening-camera-components.json','bridge-swing-camera.json','bridge-zoom-baseline.json','pre2-post2-camera.json','human-held-camera.json','finale-camera-drives.json','camera-evidence-coverage.json'])try{const artifact=JSON.parse(await readFile(join(directory,name),'utf8'));if(artifact.cyclebank_sha256&&artifact.cyclebank_sha256!==createHash('sha256').update(bridgeTraceBytes).digest('hex'))continue;if(artifact.trace_sha256&&artifact.trace_sha256!==createHash('sha256').update(bridgeTraceBytes).digest('hex'))continue;if(artifact.spline_sha256&&artifact.spline_sha256!==createHash('sha256').update(await readFile(join(directory,'swing-zoom-spline.json'))).digest('hex'))continue;if(artifact.reference_sha256===referenceHash&&(!artifact.bands_sha256||artifact.bands_sha256==='7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884')&&(!artifact.input_sha256?.bands||artifact.input_sha256.bands==='7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884'))artifacts.push({...artifact,kind:name==='camera-evidence-coverage.json'?'coverage':name==='human-solo-camera.json'?'human_solo':name==='human-held-camera.json'?'human_held':name.startsWith('pinch')?'pinch':name.startsWith('chorus2')?'chorus2':name.startsWith('opening')?'opening':name.startsWith('bridge-zoom')?'bridge_baseline':name.startsWith('bridge')?'bridge_swing':name.startsWith('pre2')?'pre2_post2':name.startsWith('finale')?'finale_camera':'chorus1'});}catch(error){if(error.code!=='ENOENT')throw error;}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({reference_sha256:referenceHash,artifacts}));
}
if (url === '/__palette-human-traces.json') {
  const data=JSON.parse(await readFile(resolve('docs/research/lateralus/palette-human-traces.json'),'utf8'));
  const [page,module]=await Promise.all([readFile(resolve(work,'rehearsal.html')),readFile(resolve(work,'rehearsal-palette.js'))]);
  const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
  if(data.reference_sha256!==referenceHash||data.rehearsal_html_sha256!==hash(page)||data.palette_module_sha256!==hash(module)){res.writeHead(409);return res.end('Historical palette traces do not match this rehearsal.');}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(data));
}
if(url==='/__palette-phase-evidence.json'){
  const directory=resolve('docs/research/lateralus'),names=['early-phase-components.json','bridge-phase-components.json','swing-phase-components.json','human-palette-score.json','solo2-phase-components.json','finale-phase-components.json','pinch-outro-phase-components.json','saturation-components.json'];
  const artifacts=[];let swingHash=null;
  try{swingHash=createHash('sha256').update(await readFile(join(directory,'swing-phase-components.json'))).digest('hex')}catch(error){if(error.code!=='ENOENT')throw error}
  for(const name of names)try{const item=JSON.parse(await readFile(join(directory,name),'utf8'));if(item.reference_sha256===referenceHash&&(!item.bands_sha256||item.bands_sha256===bandHash||item.bands_sha256==='7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884')&&(!item.swing_phase_sha256||item.swing_phase_sha256===swingHash))artifacts.push({...item,kind:name})}catch(error){if(error.code!=='ENOENT')throw error}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({reference_sha256:referenceHash,artifacts}));
}
if(url==='/__human-gradient-width-nodes.json'){
 if(!gradientWidthEvidence){res.writeHead(409);return res.end('Gradient width evidence does not match the score and original rehearsal page.');}
 res.setHeader('Content-Type','application/json');return res.end(gradientWidthBytes);
}
if(url==='/__verse-palette.json'){
 if(!versePaletteBytes){res.writeHead(409);return res.end('Verse palette source does not match the score.');}
 res.setHeader('Content-Type','application/json');return res.end(versePaletteBytes);
}
if(url==='/__post2-arc.json'){
 if(!post2ArcBytes||!chorus1Available){res.writeHead(409);return res.end('Post 2 arc source does not match the score and studio bands.');}
 res.setHeader('Content-Type','application/json');return res.end(post2ArcBytes);
}
if(url==='/__post2-join.json'){
 if(!post2JoinBytes||!chorus1Available){res.writeHead(409);return res.end('Post 2 join source does not match the score and studio bands.');}
 res.setHeader('Content-Type','application/json');return res.end(post2JoinBytes);
}
if(url==='/__post2-reactive.json'){
 if(!post2ReactiveBytes||!post2ArcBytes||!post2JoinBytes||!chorus1Available){res.writeHead(409);return res.end('Post 2 reactive evidence does not match the score and studio bands.');}
 res.setHeader('Content-Type','application/json');return res.end(post2ReactiveBytes);
}
if(url==='/__solo1-gains.json'){
 if(!solo1GainsBytes||!chorus1Available||!trackingAvailable){res.writeHead(409);return res.end('Solo 1 gains evidence does not match the score, studio bands and tracking.');}
 res.setHeader('Content-Type','application/json');return res.end(solo1GainsBytes);
}
if(url==='/__solo2-gains.json'){
 if(!solo2JointBytes||!chorus1Available){res.writeHead(409);return res.end('Solo 2 joint evidence does not match the score and studio bands.');}
 res.setHeader('Content-Type','application/json');return res.end(solo2JointBytes);
}
if(url==='/__swing-center-envelopes.json'){
 if(!swingCenterEvidence){res.writeHead(409);return res.end('Swing center source evidence does not match the score.');}
 res.setHeader('Content-Type','application/json');return res.end(swingCenterBytes);
}
if(url==='/__palette-mode-nodes.json'){
 if(!paletteModeEvidence){res.writeHead(409);return res.end('Stored palette mode evidence does not match the score.');}
 res.setHeader('Content-Type','application/json');return res.end(paletteModeBytes);
}
if(url==='/__intro-zoom-spline.json'){
 if(!introZoomEvidence){res.writeHead(409);return res.end('Intro zoom source evidence does not match the score.');}
 res.setHeader('Content-Type','application/json');return res.end(introZoomBytes);
}
if(url==='/__human-phase-slowdown.json'){
 if(!humanPhaseEvidence){res.writeHead(409);return res.end('Human phase source evidence does not match the score.');}
 res.setHeader('Content-Type','application/json');return res.end(humanPhaseBytes);
}
if(url==='/__global-palette-phase-splines.json'){
 if(!globalPhaseEvidence){res.writeHead(409);return res.end('Global palette phase evidence does not match the score.');}
 res.setHeader('Content-Type','application/json');return res.end(globalPhaseBytes);
}
if(url==='/__global-rotation-splines.json'){
 if(!globalRotationEvidence){res.writeHead(409);return res.end('Global rotation evidence does not match the score.');}
 res.setHeader('Content-Type','application/json');return res.end(globalRotationBytes);
}
 if(url==='/__outro-roll-timing.json'){
  if(!outroRollTimingBytes){res.writeHead(409);return res.end('Outro roll evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(outroRollTimingBytes);
 }
 if(url==='/__chorus1-kick-zoom.json'){
  if(!chorus1KickZoomBytes){res.writeHead(409);return res.end('Chorus 1 kick zoom evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(chorus1KickZoomBytes);
 }
 if(url==='/__chorus1-leadin-kick.json'){
  if(!chorus1LeadinKickBytes){res.writeHead(409);return res.end('Chorus 1 lead-in kick evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(chorus1LeadinKickBytes);
 }
 if(url==='/__verse1-cyan.json'){
  if(!verse1CyanBytes||!chorus1Available){res.writeHead(409);return res.end('Verse 1 cyan evidence does not match the score and studio bands.');}
  res.setHeader('Content-Type','application/json');return res.end(verse1CyanBytes);
 }
 if(url==='/__verse1-magenta.json'){
  if(!verse1MagentaBytes||!chorus1Available){res.writeHead(409);return res.end('Verse 1 magenta evidence does not match the score and studio bands.');}
  res.setHeader('Content-Type','application/json');return res.end(verse1MagentaBytes);
 }
 if(url==='/__verse1-wander.json'){
  if(!verse1WanderBytes||!chorus1Available){res.writeHead(409);return res.end('Verse 1 wander evidence does not match the score and studio bands.');}
  res.setHeader('Content-Type','application/json');return res.end(verse1WanderBytes);
 }
 if(url==='/__verse1-articulation.json'){
  if(!verse1ArticulationBytes||!chorus1Available){res.writeHead(409);return res.end('Verse 1 articulation evidence does not match the score and studio bands.');}
  res.setHeader('Content-Type','application/json');return res.end(verse1ArticulationBytes);
 }
 if(url==='/__verse1-rest.json'){
  if(!verse1RestBytes||!chorus1Available){res.writeHead(409);return res.end('Verse rest evidence does not match the score and studio bands.');}
  res.setHeader('Content-Type','application/json');return res.end(verse1RestBytes);
 }
 if(url==='/__instrumental-zoom.json'){
  if(!instrumentalZoomBytes){res.writeHead(409);return res.end('Instrumental chorus zoom evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(instrumentalZoomBytes);
 }
 if(url==='/__chorus2-kick-zoom.json'){
  if(!pre2GuitarZoomBytes||!chorus2ZoomSourceBytes){res.writeHead(409);return res.end('Chorus 2 kick evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({pre:JSON.parse(pre2GuitarZoomBytes),chorus:JSON.parse(chorus2ZoomSourceBytes)}));
 }
 if(url==='/__pre2-guitar-zoom.json'){
  if(!pre2GuitarZoomBytes){res.writeHead(409);return res.end('Pre-chorus 2 guitar zoom evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(pre2GuitarZoomBytes);
 }
 if(url==='/__finale-kick.json'){
  if(!finaleKickBytes||!finaleCameraWarpBytes){res.writeHead(409);return res.end('Finale kick/warp evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(finaleKickBytes);
 }
 if(url==='/__finale-camera-warp.json'){
  if(!finaleCameraWarpBytes){res.writeHead(409);return res.end('Finale camera advance evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(finaleCameraWarpBytes);
 }
 if(url==='/__chorus2-zoom-inputs.json'){
  if(!chorus2ZoomSourceBytes){res.writeHead(409);return res.end('Chorus 2 zoom source does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(chorus2ZoomSourceBytes);
 }
 if(url==='/__chorus2-handoff-zoom.json'){
  if(!chorus2HandoffZoomBytes){res.writeHead(409);return res.end('Chorus 2 handoff zoom evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(chorus2HandoffZoomBytes);
 }
 if(url==='/__human-runaway.json'){
  if(!humanRunawayBytes){res.writeHead(409);return res.end('Human runaway or tracking evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(humanRunawayBytes);
 }
 if(url==='/__chorus-sweep-source.json'){
  if(!chorusSweepBytes){res.writeHead(409);return res.end('Chorus phase evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(chorusSweepBytes);
 }
 if(url==='/__outro-destination.json'){
  if(!outroSeedBytes){res.writeHead(409);return res.end('Outro destination evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(outroSeedBytes);
 }
 if(url==='/__pinch-held-drift.json'){
  if(!pinchHeldDriftBytes||!outroSeedBytes){res.writeHead(409);return res.end('Pinch/held drift evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(outroSeedBytes);
 }
 if(url==='/__swing-start.json'){
  if(!swingStartBytes){res.writeHead(409);return res.end('Swing start evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(swingStartBytes);
 }
 if(url==='/__bridge-anchor.json'){
  if(!bridgeSixBytes){res.writeHead(409);return res.end('Bridge anchor evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(bridgeSixBytes);
 }
 if(url==='/__bridge-thump-seed.json'){
  if(!bridgeThumpBytes){res.writeHead(409);return res.end('Bridge thump evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(bridgeThumpBytes);
 }
 if(url==='/__bridge-low-seed.json'){
  if(!bridgeLowBytes){res.writeHead(409);return res.end('Bridge low-band evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(bridgeLowBytes);
 }
 if(url==='/__bridge-six-seed.json'){
  if(!bridgeSixBytes){res.writeHead(409);return res.end('Bridge six pulse evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(bridgeSixBytes);
 }
 if(url==='/__pinch-seed-high.json'){
  if(!outroSeedBytes){res.writeHead(409);return res.end('Pinch seed evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(outroSeedBytes);
 }
 if(url==='/__chorus2-radial.json'){
  if(!chorus2RadialBytes){res.writeHead(409);return res.end('Chorus 2 radial or tracking evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(chorus2RadialBytes);
 }
 if(url==='/__pinch-phase-mid.json'){
  if(!pinchPhaseMidBytes){res.writeHead(409);return res.end('Pinch phase evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(pinchPhaseMidBytes);
 }
 if(url==='/__pitstop-gains.json'){
  if(!pitstopBytes){res.writeHead(409);return res.end('Pit-stop evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(pitstopBytes);
 }
 if(url==='/__intro-seed-radial.json'){
  if(!introSeedRadialBytes){res.writeHead(409);return res.end('Intro radial evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(introSeedRadialBytes);
 }
 if(url==='/__intro-angle.json'){
  if(!introOrbitBytes||!introSwellBytes){res.writeHead(409);return res.end('Intro orbit evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({orbit:JSON.parse(introOrbitBytes),swell:JSON.parse(introSwellBytes)}));
 }
 if(url==='/__post1-orbit-gain.json'){
  if(!post1GainBytes){res.writeHead(409);return res.end('Post 1 orbit evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(post1GainBytes);
 }
 if(url==='/__outro-seed-gains.json'){
  if(!outroSeedBytes){res.writeHead(409);return res.end('Held-chord seed evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(outroSeedBytes);
 }
 if(url==='/__outro-zoom-kick.json'){
  if(!outroZoomKickBytes){res.writeHead(409);return res.end('Outro kick evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(outroZoomKickBytes);
 }
 if(url==='/__solo2-phase-cycles.json'){
  if(!solo2PhaseBytes){res.writeHead(409);return res.end('Solo 2 phase evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(solo2PhaseBytes);
 }
 if(url==='/__finale-phase-sweep.json'){
  if(!finalePhaseSweepBytes){res.writeHead(409);return res.end('Finale phase sweep evidence does not match the score.');}
  res.setHeader('Content-Type','application/json');return res.end(finalePhaseSweepBytes);
 }
 if(url==='/__global-saturation-splines.json'){
 if(!globalSaturationEvidence){res.writeHead(409);return res.end('Global saturation evidence does not match the score.');}
 res.setHeader('Content-Type','application/json');return res.end(globalSaturationBytes);
}
if(url==='/__routing-document.json'){
 if(!pre2GuitarZoomBytes||!chorus2ZoomSourceBytes||!routingBandsAvailable){res.writeHead(409);return res.end('Typed routing fixture requires the authenticated studio score and sources.');}
 const value=JSON.parse(await capture('cargo',['run','--quiet','-p','runtime_core','--example','pre2_routing_document'],''));
 value.migrations=[{id:'chorus2_zoom_v1',label:'Extend verified camera zoom coverage',endpoint:'/__routing-migrate-chorus2',from_end_frame_exclusive:13862,to_end_frame_exclusive:17340,fps:60,description:'Preserves route identities, depths and bypass; clips activation to verified source coverage.',source_coverage:[{source_id:'studio.guitar.zoom_response',first_frame:12213,end_frame_exclusive:13862},{source_id:'studio.kick.zoom_response',first_frame:12213,end_frame_exclusive:14073}]}];
 value.migrations.push({id:'chorus2_zoom_bindings_v1',label:'Enable verified zoom source controls',endpoint:'/__routing-upgrade-chorus2-baseline',fps:60,from_end_frame_exclusive:17340,to_end_frame_exclusive:17340,from_authored_kind:'analytic',to_authored_kind:'bound_analytic',description:'Preserves routes and exposes six coupled original source controls as constant values. The timing constraints and zoom floor remain enforced.'});
 value.migrations.push({id:'chorus2_depth_range_v1',label:'Enable nonnegative source depth range',endpoint:'/__routing-upgrade-chorus2-depths',fps:60,from_end_frame_exclusive:17340,to_end_frame_exclusive:17340,requires_depth_range_upgrade:true,depth_max_after:Number.MAX_VALUE,source_ids:value.document.sources.map(source=>source.id),description:'Widens authenticated route depth bounds while preserving values. Physical zoom and rotation constraints still apply.'});
 if(chorus2BrightnessHighBytes)for(const end of [13862,17340])value.migrations.push({id:`chorus2_brightness_provider_${end}`,label:'Add verified brightness source',endpoint:'/__routing-add-chorus2-brightness',fps:60,from_end_frame_exclusive:end,to_end_frame_exclusive:end,requires_absent_parameter:'color.brightness',description:'Adds the sampled reference base and separate held-low and high-band contributions to the shared graph. Only the high-band depth is editable.'});
 value.imports=[{id:'legacy_zoom_routes_v1',label:'Import existing guitar and kick controls',endpoint:'/__routing-import-legacy-zoom',fields:['pre2_guitar_zoom','chorus2_kick_zoom'],fps:60,required_end_frame_exclusive:17340,description:'Preserves gain, interpolation and keys. Existing target-route edits are rejected; preview and replace imported controls atomically.'}];
 value.imports.push({id:'legacy_zoom_handoff_v1',label:'Import existing zoom handoff controls',endpoint:'/__routing-import-legacy-handoff',parameter_id:'camera.zoom',atomic:true,fields:['chorus2_handoff_zoom'],fps:60,required_end_frame_exclusive:17340,description:'Imports all six coupled timing and zoom values into the canonical zoom source. Existing baseline edits are rejected; preview before replacing the legacy control.'});
 value.provider_batches=[{id:'verified_brightness_sources_v1',label:'Add verified brightness sources',endpoint:'/__routing-batch-providers',atomic:true,anchor_parameter_id:'camera.zoom',providers:[],fps:60,description:'Adds selected verified brightness source segments; gaps remain unavailable. The batch applies only if every requested source passes provenance and parity checks. Frozen offline footage is unchanged.'}];
 if(chorus2BrightnessHighBytes)value.provider_batches[0].providers.push({id:'chorus2_high_brightness',label:'Chorus 2 high-band brightness',source_ids:['studio.high.brightness_response','studio.held_low.brightness_response'],first_frame:13862,end_frame_exclusive:14918});
 if(finaleBrightnessDrivesBytes)value.provider_batches[0].providers.push({id:'finale_brightness',label:'Finale low and kick brightness',source_ids:['studio.finale.low.brightness_response','studio.finale.kick.brightness_response'],first_frame:26340,end_frame_exclusive:30047});
 if(heldBrightnessLowBytes)value.provider_batches[0].providers.push({id:'held_brightness_low',label:'Held chord low brightness',source_ids:['studio.held.low.brightness_response'],first_frame:31860,end_frame_exclusive:33856});
 if(post2BrightnessRawLowBytes)value.provider_batches[0].providers.push({id:'post2_brightness_raw_low',label:'Post2 raw-low brightness',source_ids:['studio.post2.raw_low.brightness_response','studio.post2.chaos_low.brightness_response','studio.post2.chaos_high.brightness_response'],first_frame:16303,end_frame_exclusive:17160});
 if(value.provider_batches[0].providers.length===0)value.provider_batches=[];
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(value));
}
if((url==='/__routing-import-legacy-zoom'||url==='/__routing-import-legacy-handoff') && req.method==='POST'){
 if(!pre2GuitarZoomBytes||!chorus2ZoomSourceBytes||!routingBandsAvailable){res.writeHead(409);return res.end('Typed routing fixture requires the authenticated studio score and sources.');}
 let data='';for await(const chunk of req){data+=chunk;if(data.length>1_000_000){res.writeHead(413);return res.end('Routing document too large');}}
 const example=url==='/__routing-import-legacy-handoff'?'import_legacy_handoff_routing':'import_legacy_zoom_routing';
 try{const value=await capture('cargo',['run','--quiet','-p','runtime_core','--example',example],data);res.setHeader('Content-Type','application/json');return res.end(value);}catch(error){res.writeHead(400);return res.end(String(error.message));}
}
if(url==='/__routing-batch-providers' && req.method==='POST'){
 if(!pre2GuitarZoomBytes||!chorus2ZoomSourceBytes||!routingBandsAvailable){res.writeHead(409);return res.end('Batch requires authenticated score and studio sources.');}
 let data='';for await(const chunk of req){data+=chunk;if(data.length>1_000_000){res.writeHead(413);return res.end('Routing document too large');}}
 let request;try{request=JSON.parse(data)}catch{res.writeHead(400);return res.end('Invalid batch JSON');}
 if(!Array.isArray(request?.providers)){res.writeHead(400);return res.end('Invalid batch providers');}
 if((request.providers.includes('chorus2_high_brightness')&&!chorus2BrightnessHighBytes)||(request.providers.includes('finale_brightness')&&!finaleBrightnessDrivesBytes)||(request.providers.includes('held_brightness_low')&&!heldBrightnessLowBytes)||(request.providers.includes('post2_brightness_raw_low')&&!post2BrightnessRawLowBytes)){res.writeHead(409);return res.end('Selected batch source is unavailable or mismatched.');}
 try{const value=await capture('cargo',['run','--quiet','-p','runtime_core','--example','batch_migrate_routing'],data,180000);res.setHeader('Content-Type','application/json');return res.end(value);}catch(error){res.writeHead(400);return res.end(String(error.message));}
}
if(url==='/__routing-add-chorus2-brightness' && req.method==='POST'){
 if(!pre2GuitarZoomBytes||!chorus2ZoomSourceBytes||!routingBandsAvailable||!chorus2BrightnessHighBytes){res.writeHead(409);return res.end('Typed brightness fixture requires authenticated score and studio sources.');}
 let data='';for await(const chunk of req){data+=chunk;if(data.length>1_000_000){res.writeHead(413);return res.end('Routing document too large');}}
 try{const value=await capture('cargo',['run','--quiet','-p','runtime_core','--example','add_chorus2_brightness_routing'],data);res.setHeader('Content-Type','application/json');return res.end(value);}catch(error){res.writeHead(400);return res.end(String(error.message));}
}
if(url==='/__routing-migrate-chorus2' && req.method==='POST'){
 if(!pre2GuitarZoomBytes||!chorus2ZoomSourceBytes||!routingBandsAvailable){res.writeHead(409);return res.end('Typed routing fixture requires the authenticated studio score and sources.');}
 let data='';for await(const chunk of req){data+=chunk;if(data.length>1_000_000){res.writeHead(413);return res.end('Routing document too large');}}
 try{const value=await capture('cargo',['run','--quiet','-p','runtime_core','--example','migrate_pre2_routing'],data);res.setHeader('Content-Type','application/json');return res.end(value);}catch(error){res.writeHead(400);return res.end(String(error.message));}
}
if((url==='/__routing-upgrade-chorus2-baseline'||url==='/__routing-upgrade-chorus2-depths') && req.method==='POST'){
 if(!pre2GuitarZoomBytes||!chorus2ZoomSourceBytes||!routingBandsAvailable){res.writeHead(409);return res.end('Typed routing fixture requires the authenticated studio score and sources.');}
 let data='';for await(const chunk of req){data+=chunk;if(data.length>1_000_000){res.writeHead(413);return res.end('Routing document too large');}}
 const example=url==='/__routing-upgrade-chorus2-depths'?'upgrade_chorus2_depths':'upgrade_chorus2_baseline';
 try{const value=await capture('cargo',['run','--quiet','-p','runtime_core','--example',example],data);res.setHeader('Content-Type','application/json');return res.end(value);}catch(error){res.writeHead(400);return res.end(String(error.message));}
}
if(url==='/__global-brightness-splines.json'){
 if(!globalBrightnessEvidence){res.writeHead(409);return res.end('Global brightness evidence does not match the score and bands.');}
 res.setHeader('Content-Type','application/json');return res.end(globalBrightnessBytes);
}
if(url==='/__recovered-zoom-splines.mjs'){res.setHeader('Content-Type','text/javascript');return res.end(await readFile(resolve('scripts/lateralus/recovered-zoom-splines.mjs')));}
if(url==='/__recovered-zoom-splines.json'){
 const directory=resolve('docs/research/lateralus'), result=[];
 for(const [name,id,label] of [['intro-zoom-spline.json','intro-zoom','Intro'],['chorus2-handoff-zoom-spline.json','chorus2-handoff-zoom','Chorus 2 handoff']]){
  const item=JSON.parse(await readFile(join(directory,name),'utf8')),source=await readFile(join(directory,item.source_file));
  if(item.reference_sha256!==referenceHash||item.source_sha256!==createHash('sha256').update(source).digest('hex')){res.writeHead(409);return res.end('Recovered zoom evidence does not match reference.');}
  result.push({...item,id,label});
 }
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(result));
}
if(url==='/__swing-zoom-spline.json'){
  const directory=resolve('docs/research/lateralus');
  const [bytes,bridgeBytes]=await Promise.all([readFile(join(directory,'swing-zoom-spline.json')),readFile(join(directory,'bridge-swing-camera.json'))]);
  const spline=JSON.parse(bytes),bridge=JSON.parse(bridgeBytes);
  if(spline.reference_sha256!==referenceHash||bridge.reference_sha256!==referenceHash||bridge.spline_sha256!==createHash('sha256').update(bytes).digest('hex')){res.writeHead(409);return res.end('Swing spline evidence does not match this reference.');}
  res.setHeader('Content-Type','application/json');return res.end(bytes);
}
if(url==='/__swing-seed-spline.json'){
  const bytes=await readFile(resolve('docs/research/lateralus/swing-seed-spline.json'));
  const spline=JSON.parse(bytes);
  if(spline.reference_sha256!==referenceHash||createHash('sha256').update(bytes).digest('hex')!=='a605365885f4d68e4999bbeedf1e8a18f3333f5103f9f6353893902e1397ab63'){res.writeHead(409);return res.end('Swing seed spline evidence does not match this reference.');}
  res.setHeader('Content-Type','application/json');return res.end(bytes);
}
if(url==='/__human-seed-spline.json'){
  const directory=resolve('docs/research/lateralus'),[bytes,source]=await Promise.all([readFile(join(directory,'human-seed-spline.json')),readFile(join(directory,'human-held-camera.json'))]);
  const spline=JSON.parse(bytes);
  if(spline.reference_sha256!==referenceHash||spline.source_evidence_sha256!==createHash('sha256').update(source).digest('hex')){res.writeHead(409);return res.end('Human seed spline evidence does not match this reference.');}
  res.setHeader('Content-Type','application/json');return res.end(bytes);
}
if(url==='/__constant-camera-spans.json'){
  const directory=resolve('docs/research/lateralus'),artifacts=[];for(const name of ['constant-camera-centers.json','constant-camera-zoom.json','constant-camera-rotation.json','constant-saturation.json','constant-palette-phase.json'])try{const item=JSON.parse(await readFile(join(directory,name),'utf8'));if(item.reference_sha256!==referenceHash)continue;if(name==='constant-saturation.json'&&item.source_sha256!==createHash('sha256').update(await readFile(join(directory,'saturation-components.json'))).digest('hex'))continue;let valid=true;for(const span of item.spans)if(span.source_file&&(!/^[a-z0-9-]+\.json$/.test(span.source_file)||span.source_sha256!==createHash('sha256').update(await readFile(join(directory,span.source_file))).digest('hex')))valid=false;if(valid)artifacts.push(item)}catch(error){if(error.code!=='ENOENT')throw error}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({reference_sha256:referenceHash,artifacts}));
}
if (url === '/__verse2-lyric-cues.json') {
  const data=JSON.parse(await readFile(resolve('docs/research/lateralus/choreography-verse2-route-review.json'),'utf8'));
  const cues=data.lyric_cues.map((cue,i)=>({id:'lyric-'+(i+1),time:cue.onset,syllables:cue.period,status:cue.status,basis:cue.basis}));
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({reference_sha256:data.reference_sha256,bands_sha256:data.bands_sha256,source_bands_sha256:data.source_bands_sha256,cues}));
}
if (url === '/__seed-components.json') {
  const directory=resolve('docs/research/lateralus');
  const names=(await readdir(directory)).filter(name=>/^choreography-.*-c-components\.json$/.test(name));
  const artifacts=await Promise.all(names.map(name=>readFile(join(directory,name),'utf8').then(JSON.parse)));
  let spiralHash=null;try{spiralHash=createHash('sha256').update(await readFile(join(directory,'choreography-live-spiral-c-components.json'))).digest('hex')}catch(error){if(error.code!=='ENOENT')throw error;}
  for(let i=artifacts.length-1;i>=0;i--)if(artifacts[i].spiral_evidence_sha256&&artifacts[i].spiral_evidence_sha256!==spiralHash)artifacts.splice(i,1);
  const originalVerseHash=createHash('sha256').update(await readFile(join(directory,'choreography-verse2-c-components.json'))).digest('hex');
  for(let i=artifacts.length-1;i>=0;i--)if(artifacts[i].original_evidence_sha256&&artifacts[i].original_evidence_sha256!==originalVerseHash)artifacts.splice(i,1);
  const partialChorusHash=createHash('sha256').update(await readFile(join(directory,'choreography-chorus1-c-components.json'))).digest('hex');
  for(let i=artifacts.length-1;i>=0;i--)if(artifacts[i].partial_evidence_sha256&&artifacts[i].partial_evidence_sha256!==partialChorusHash)artifacts.splice(i,1);
  const priorNames=['choreography-verse2-detail-c-components.json','choreography-verse1-prechorus-c-components.json','choreography-chorus2-c-components.json','choreography-solo1-c-components.json','choreography-solo2-c-components.json'];
  const priorHashes=new Set(await Promise.all(priorNames.map(async name=>createHash('sha256').update(await readFile(join(directory,name))).digest('hex'))));
  for(let i=artifacts.length-1;i>=0;i--)if(artifacts[i].prior_evidence_sha256&&!priorHashes.has(artifacts[i].prior_evidence_sha256))artifacts.splice(i,1);
  const preferred=['choreography-verse2-full-c-components.json','choreography-verse2-detail-c-components.json','choreography-human-full-c-components.json','choreography-postchorus2-full-c-components.json','choreography-pitstop-full-c-components.json','choreography-fixed-spiral-c-components.json','choreography-chorus1-full-c-components.json','choreography-verse1-full-c-components.json','choreography-chorus2-full-c-components.json','choreography-solo1-full-c-components.json','choreography-solo2-full-c-components.json'];
  for(const name of preferred){const index=names.indexOf(name);if(index<0)continue;const item=JSON.parse(await readFile(join(directory,name),'utf8')),encoded=JSON.stringify(item);if(item.reference_sha256!==referenceHash||(item.bands_sha256??null)!==bandHash||!artifacts.some(a=>JSON.stringify(a)===encoded))continue;for(let i=artifacts.length-1;i>=0;i--){const old=artifacts[i];if(old.start_seconds===item.start_seconds&&old.end_seconds===item.end_seconds&&JSON.stringify(old)!==encoded)artifacts.splice(i,1)}}
  const hasFixed=artifacts.some(a=>a.start_seconds===499.68333333333334&&a.signals.some(s=>s.id==='spiral_re')),hasWind=artifacts.some(a=>a.start_seconds===483.21666666666664&&a.signals.some(s=>s.id==='saw_re')),hasPinch=artifacts.some(a=>a.start_seconds===517.05&&a.signals.some(s=>s.id==='exit_re'));if(hasFixed&&hasWind&&hasPinch){const index=artifacts.findIndex(a=>a.signals.some(s=>s.id==='spiral_overlay_re'));if(index>=0)artifacts.splice(index,1)}
  for(const filename of ['pitstop-components.json','finale-components.json']) try { const p=JSON.parse(await readFile(join(directory,filename),'utf8'));const signals=[];for(const [source,id,label] of [['authored','seed_base','Recorded automation'],['cyan_request','cyan','Cyan contribution'],['magenta_request','magenta','Magenta contribution'],['constraint_correction','limiter','Constraint correction']])for(const [axis,index] of [['re',0],['im',1]])signals.push({id:id+'_'+axis,label:label+' '+axis,source:p.source+' recorded studio contribution',units:'complex c',values:p.frames.map(f=>f[source][index])});for(const [id,key,label] of [['cyan_request','cyan_scalar','Cyan request'],['magenta_request','magenta_scalar','Magenta request']])if(p.frames.every(f=>typeof f[key]==='number'))signals.push({id,label,source:p.source+' recorded studio scalar',units:p.scalar_units,values:p.frames.map(f=>f[key])});artifacts.push({reference_sha256:p.reference_sha256,bands_sha256:p.bands_sha256,source:p.source,start_seconds:p.first_frame/p.fps,end_seconds:(p.first_frame+p.frames.length)/p.fps,sample_rate_hz:p.fps,signals}) } catch(error){if(error.code!=='ENOENT')throw error;}
  if(artifacts.some(a=>a.start_seconds===432&&a.signals.some(s=>s.id==='timed_baseline_re')))for(const a of artifacts)if(a.start_seconds===432&&a.source==='recorded_studio_gaussian_noncausal')a.signals=a.signals.filter(s=>s.id==='cyan_request'||s.id==='magenta_request');
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({artifacts}));
}
if (url === '/__brightness-components.json') {
  const directory=resolve('docs/research/lateralus');
  const names=(await readdir(directory)).filter(name=>/^choreography-.*-brightness-components\.json$/.test(name));
  const artifacts=await Promise.all(names.map(name=>readFile(join(directory,name),'utf8').then(JSON.parse)));
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({artifacts}));
}
if (url === '/__choreography-waveforms.json') {
  res.setHeader('Content-Type','application/json');
  return res.end(JSON.stringify({reference_sha256:referenceHash,audio_sha256:audioHash,waveforms:[{id:'studio_mix',label:'Studio MP3 mix',source:'Studio MP3 playback source',url:'/__studio.mp3',start_seconds:0},...(guitarStemBytes?[{id:'guitar_stem',label:'Guitar-dominant other stem',source:'Demucs other.wav excerpt (verified SHA-256), aligned at 3:21',url:'/__guitar-stem.wav',start_seconds:201}]:[])]}));
}
if (url === '/__guitar-stem.wav' && guitarStemBytes) {
  res.setHeader('Content-Type','audio/wav');return res.end(guitarStemBytes);
}
if (url === '/__choreography-signals.json') {
  const signals=[];
  for (const name of ['choreography-historical-signals.json','choreography-bass-signal.json']) {
    try {
      const artifact=JSON.parse(await readFile(resolve('docs/research/lateralus',name),'utf8'));
      if (artifact.reference_sha256===referenceHash && Array.isArray(artifact.signals)) signals.push(...artifact.signals);
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
  }
  res.setHeader('Content-Type','application/json');
  return res.end(JSON.stringify({reference_sha256:referenceHash,signals}));
}
if (url === '/__rehearsal.json') {
  res.setHeader('Content-Type','application/json');
  return res.end(referenceBytes);
}
if (url === '/__choreography-metadata') {
  res.setHeader('Content-Type','application/json');
    return res.end(JSON.stringify({reference_sha256:referenceHash,bands_sha256:bandHash,bands_available:bandText !== null,audio_sha256:audioHash,crossover_available:!crossoverError,crossover_error:crossoverError,bridge_available:bridgeAvailable,finale_sawtooth_available:sawtoothAvailable,poi_tracking_available:trackingAvailable,swing_rotation_available:swingRotationSummary!==null,bridge_phase_anchor_available:bridgePhaseAnchorSummary!==null,bridge_zoom_available:bridgeZoomSummary!==null && swingRotationSummary!==null,solo2_zoom_available:swingRotationSummary!==null,solo2_rotation_available:swingRotationSummary!==null,swing_tame_available:swingTameSummary!==null,swing_seed_curve_available:swingSeedCurveSummary!==null,solo2_phase_curve_available:solo2PhaseCurveSummary!==null,finale_phase_curve_available:finalePhaseCurveSummary!==null,solo2_rotation_curve_available:solo2RotationCurveSummary!==null,solo2_zoom_curve_available:solo2ZoomCurveSummary!==null,chorus1_post1_brightness_base_available:chorus1Post1BrightnessBaseSummary!==null,bridge_brightness_base_available:bridgeBrightnessBaseSummary!==null,held_brightness_fade_available:heldBrightnessFadeSummary!==null,instrumental_swell_mid_available:instrumentalSwellMidSummary!==null,swing_brightness_low_available:swingBrightnessLowSummary!==null,held_brightness_low_available:heldBrightnessLowSummary!==null,post2_brightness_raw_low_available:post2BrightnessRawLowSummary!==null,instrumental_brightness_high_available:instrumentalBrightnessHighSummary!==null,chorus1_post1_brightness_available:chorus1Post1BrightnessSummary!==null,chorus2_brightness_high_available:chorus2BrightnessHighSummary!==null,post2_brightness_chaos_available:post2BrightnessChaosSummary!==null,verse_brightness_eighth_available:verseBrightnessEighthSummary!==null,verse_brightness_low_available:verseBrightnessLowSummary!==null,finale_brightness_drives_available:finaleBrightnessDrivesSummary!==null,post1_saturation_curve_available:post1SaturationCurveSummary!==null,post2_saturation_curve_available:post2SaturationCurveSummary!==null,swing_saturation_curve_available:swingSaturationCurveSummary!==null,bridge_saturation_curve_available:bridgeSaturationCurveSummary!==null,middle_saturation_curve_available:middleSaturationCurveSummary!==null,finale_saturation_curve_available:finaleSaturationCurveSummary!==null,opening_saturation_curve_available:openingSaturationCurveSummary!==null,human_hold_phase_curve_available:humanHoldPhaseCurveSummary!==null,bridge_phase_curve_available:bridgePhaseCurveCurveSummary!==null,outro_center_curve_available:outroCenterCurveSummary!==null,finale_center_curve_available:finaleCenterCurveSummary!==null,bridge_center_curve_available:bridgeCenterCurveSummary!==null,opening_center_curve_available:openingCenterCurveSummary!==null,pinch_rotation_curve_available:pinchRotationCurveSummary!==null,solo1_zoom_curve_available:solo1ZoomCurveSummary!==null,intro_zoom_hold_available:introZoomHoldSummary!==null,early_static_zoom_available:earlyStaticZoomSummary!==null,poi_tracking_scope:trackingAvailable?'chorus2_and_human_only':'none',chorus1_gains_available:chorus1Available,verse2_routing_available:verse2Sources!==null}));
}
if(url==='/__swing-rotation-source.json'){
  if(!swingRotationSummary){res.writeHead(409);return res.end('Swing rotation source unavailable or mismatched.');}
  res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(swingRotationSummary));
}
if(url==='/__bridge-phase-anchor-source.json'){
 if(!bridgePhaseAnchorSummary){res.writeHead(409);return res.end('Bridge phase anchor source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(bridgePhaseAnchorSummary));
}
if(url==='/__bridge-zoom-source.json'){
 if(!bridgeZoomSummary||!swingRotationSummary){res.writeHead(409);return res.end('Bridge zoom sources unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(bridgeZoomSummary));
}
if(url==='/__solo2-zoom-source.json'){
 if(!swingRotationSummary){res.writeHead(409);return res.end('Solo 2 zoom sources unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({reference_sha256:referenceHash,rotation_source_sha256:swingRotationSummary.source_sha256,geometry_sha256:swingRotationSummary.geometry_sha256,target:3.7,min:3,max:5,scope:'recorded_studio_live_rehearsal',offline_export_supported:false,rotation_floor_guard:2.5}));
}
if(url==='/__solo2-rotation-source.json'){
 if(!swingRotationSummary){res.writeHead(409);return res.end('Solo 2 rotation sources unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({reference_sha256:referenceHash,rotation_source_sha256:swingRotationSummary.source_sha256,geometry_sha256:swingRotationSummary.geometry_sha256,rate:0.46,min:0.44,max:0.48,unit:'radians_per_second',scope:'recorded_studio_live_rehearsal',offline_export_supported:false,rotation_floor_guard:2.5}));
}
if(url==='/__swing-tame-source.json'){
 if(!swingTameSummary){res.writeHead(409);return res.end('Swing tame source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(swingTameSummary));
}
if(url==='/__swing-seed-curve-source.json'){
 if(!swingSeedCurveSummary){res.writeHead(409);return res.end('Swing seed curve source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(swingSeedCurveSummary));
}
if(url==='/__solo2-phase-curve-source.json'){
 if(!solo2PhaseCurveSummary){res.writeHead(409);return res.end('Solo 2 phase curve source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(solo2PhaseCurveSummary));
}
if(url==='/__finale-phase-curve-source.json'){
 if(!finalePhaseCurveSummary){res.writeHead(409);return res.end('Finale phase curve source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(finalePhaseCurveSummary));
}
if(url==='/__solo2-rotation-curve-source.json'){
 if(!solo2RotationCurveSummary){res.writeHead(409);return res.end('Solo 2 rotation curve source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(solo2RotationCurveSummary));
}
if(url==='/__solo2-zoom-curve-source.json'){
 if(!solo2ZoomCurveSummary){res.writeHead(409);return res.end('Solo 2 zoom curve source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(solo2ZoomCurveSummary));
}
if(url==='/__intro-zoom-hold-source.json'){
 if(!introZoomHoldSummary){res.writeHead(409);return res.end('Intro zoom hold source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(introZoomHoldSummary));
}
if(url==='/__early-static-zoom-source.json'){
 if(!earlyStaticZoomSummary){res.writeHead(409);return res.end('Early static zoom sources unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(earlyStaticZoomSummary));
}
if(url==='/__chorus1-post1-brightness-base-source.json'){if(!chorus1Post1BrightnessBaseSummary){res.writeHead(409);return res.end('Chorus1/Post1 brightness base source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(chorus1Post1BrightnessBaseSummary));}
if(url==='/__bridge-brightness-base-source.json'){if(!bridgeBrightnessBaseSummary){res.writeHead(409);return res.end('Bridge brightness base source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(bridgeBrightnessBaseSummary));}
if(url==='/__held-brightness-fade-source.json'){if(!heldBrightnessFadeSummary){res.writeHead(409);return res.end('Held brightness fade source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(heldBrightnessFadeSummary));}
if(url==='/__instrumental-swell-mid-source.json'){if(!instrumentalSwellMidSummary){res.writeHead(409);return res.end('Instrumental swell source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(instrumentalSwellMidSummary));}
if(url==='/__swing-brightness-low-source.json'){if(!swingBrightnessLowSummary){res.writeHead(409);return res.end('Swing brightness source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(swingBrightnessLowSummary));}
if(url==='/__held-brightness-low-source.json'){if(!heldBrightnessLowSummary){res.writeHead(409);return res.end('Held brightness source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(heldBrightnessLowSummary));}
if(url==='/__post2-brightness-raw-low-source.json'){if(!post2BrightnessRawLowSummary){res.writeHead(409);return res.end('Post2 raw brightness source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(post2BrightnessRawLowSummary));}
if(url==='/__instrumental-brightness-high-source.json'){if(!instrumentalBrightnessHighSummary){res.writeHead(409);return res.end('Instrumental brightness source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(instrumentalBrightnessHighSummary));}
if(url==='/__chorus1-post1-brightness-source.json'){if(!chorus1Post1BrightnessSummary){res.writeHead(409);return res.end('Chorus1/Post1 brightness source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(chorus1Post1BrightnessSummary));}
if(url==='/__chorus2-brightness-high-source.json'){if(!chorus2BrightnessHighSummary){res.writeHead(409);return res.end('Chorus2 brightness source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(chorus2BrightnessHighSummary));}
if(url==='/__post2-brightness-chaos-source.json'){if(!post2BrightnessChaosSummary){res.writeHead(409);return res.end('Post2 brightness source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(post2BrightnessChaosSummary));}
if(url==='/__verse-brightness-eighth-source.json'){if(!verseBrightnessEighthSummary){res.writeHead(409);return res.end('Verse eighth source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(verseBrightnessEighthSummary));}
if(url==='/__verse-brightness-low-source.json'){if(!verseBrightnessLowSummary){res.writeHead(409);return res.end('Verse brightness source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(verseBrightnessLowSummary));}
if(url==='/__finale-brightness-drives-source.json'){if(!finaleBrightnessDrivesSummary){res.writeHead(409);return res.end('Finale brightness drives unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(finaleBrightnessDrivesSummary));}
if(url==='/__post1-saturation-curve-source.json'){if(!post1SaturationCurveSummary){res.writeHead(409);return res.end('Post1 saturation source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(post1SaturationCurveSummary));}
if(url==='/__post2-saturation-curve-source.json'){if(!post2SaturationCurveSummary){res.writeHead(409);return res.end('Post2 saturation source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(post2SaturationCurveSummary));}
if(url==='/__swing-saturation-curve-source.json'){if(!swingSaturationCurveSummary){res.writeHead(409);return res.end('Swing saturation source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(swingSaturationCurveSummary));}
if(url==='/__bridge-saturation-curve-source.json'){if(!bridgeSaturationCurveSummary){res.writeHead(409);return res.end('Bridge saturation source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(bridgeSaturationCurveSummary));}
if(url==='/__middle-saturation-curve-source.json'){if(!middleSaturationCurveSummary){res.writeHead(409);return res.end('Middle saturation source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(middleSaturationCurveSummary));}
if(url==='/__finale-saturation-curve-source.json'){if(!finaleSaturationCurveSummary){res.writeHead(409);return res.end('Finale saturation source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(finaleSaturationCurveSummary));}
if(url==='/__opening-saturation-curve-source.json'){if(!openingSaturationCurveSummary){res.writeHead(409);return res.end('Opening saturation source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(openingSaturationCurveSummary));}
if(url==='/__human-hold-phase-curve-source.json'){if(!humanHoldPhaseCurveSummary){res.writeHead(409);return res.end('Human held phase source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(humanHoldPhaseCurveSummary));}
if(url==='/__bridge-phase-curve-source.json'){if(!bridgePhaseCurveCurveSummary){res.writeHead(409);return res.end('Bridge phase source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(bridgePhaseCurveCurveSummary));}
if(url==='/__outro-center-curve-source.json'){if(!outroCenterCurveSummary){res.writeHead(409);return res.end('Outro center source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(outroCenterCurveSummary));}
if(url==='/__finale-center-curve-source.json'){if(!finaleCenterCurveSummary){res.writeHead(409);return res.end('Finale center source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(finaleCenterCurveSummary));}
if(url==='/__bridge-center-curve-source.json'){if(!bridgeCenterCurveSummary){res.writeHead(409);return res.end('Bridge center source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(bridgeCenterCurveSummary));}
if(url==='/__opening-center-curve-source.json'){if(!openingCenterCurveSummary){res.writeHead(409);return res.end('Opening center source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(openingCenterCurveSummary));}
if(url==='/__pinch-rotation-curve-source.json'){if(!pinchRotationCurveSummary){res.writeHead(409);return res.end('Pinch rotation source unavailable or mismatched.');}res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(pinchRotationCurveSummary));}
if(url==='/__solo1-zoom-curve-source.json'){
 if(!solo1ZoomCurveSummary){res.writeHead(409);return res.end('Solo 1 zoom curve source unavailable or mismatched.');}
 res.setHeader('Content-Type','application/json');return res.end(JSON.stringify(solo1ZoomCurveSummary));
}
if (url === '/__choreography-preview' && req.method === 'POST') {
  let data='';
  for await (const chunk of req) {
    data += chunk;
    if (data.length > 1_000_000) { res.writeHead(413); return res.end('Automation document too large'); }
  }
  let document;
  try { document=JSON.parse(data); } catch { res.writeHead(400); return res.end('Invalid automation JSON'); }
  if (!document || typeof document !== 'object' || document.reference_sha256 !== referenceHash) { res.writeHead(409); return res.end('Automation was created for a different reference score.'); }
  if ((document.bands_sha256 ?? null) !== bandHash) { res.writeHead(409); return res.end('Automation was created with different RMS bands.'); }
  const chorus1Gains=document.chorus1_gains;
  const chorus1Timeline=document.chorus1_timeline;
  const routingDocument=document.routing_document;
  if(routingDocument!==undefined&&(!pre2GuitarZoomBytes||!chorus2ZoomSourceBytes||!routingBandsAvailable)){res.writeHead(409);return res.end('Typed routing fixture requires the authenticated studio score and sources.');}
  if(routingDocument?.sources?.some(s=>s.id==='studio.high.brightness_response')&&!chorus2BrightnessHighBytes){res.writeHead(409);return res.end('Typed brightness fixture requires authenticated studio source.');}
  if(routingDocument?.sources?.some(s=>s.id==='studio.finale.low.brightness_response')&&!finaleBrightnessDrivesBytes){res.writeHead(409);return res.end('Typed finale fixture requires authenticated studio source.');}
  if(routingDocument?.sources?.some(s=>s.id==='studio.held.low.brightness_response')&&!heldBrightnessLowBytes){res.writeHead(409);return res.end('Typed held brightness fixture requires authenticated studio source.');}
  if(routingDocument?.sources?.some(s=>s.id==='studio.post2.raw_low.brightness_response')&&!post2BrightnessRawLowBytes){res.writeHead(409);return res.end('Typed Post2 brightness fixture requires authenticated studio source.');}
  const imported=document.routing_imported_fields;
  if(imported!==undefined){
    const targets={pre2_guitar_zoom:['camera.zoom.guitar','studio.guitar.zoom_response'],chorus2_kick_zoom:['camera.zoom.kick','studio.kick.zoom_response']};
    if(!Array.isArray(imported)||new Set(imported).size!==imported.length||!routingDocument||!Array.isArray(routingDocument.routes)){res.writeHead(400);return res.end('Invalid routing import manifest');}
    for(const field of imported){if(field==='chorus2_handoff_zoom'){const parameter=routingDocument.parameters?.find(p=>p.id==='camera.zoom');if(document[field]!==undefined||parameter?.authored?.kind!=='bound_analytic'){res.writeHead(400);return res.end('Routing import manifest does not match typed baseline ownership');}continue;}const target=targets[field],route=target&&routingDocument.routes.find(r=>r.id===target[0]&&r.source_id===target[1]);if(!target||document[field]!==undefined||route?.depth?.authored?.kind!=='envelope'||!Number.isFinite(route.depth.authored.fallback)){res.writeHead(400);return res.end('Routing import manifest does not match typed route ownership');}}
  }
  const saturationBase=document.saturation_base;
  const humanHue=document.human_hue;
  if(humanHue!==undefined&&(referenceHash!=='adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565'||humanHue?.reference_blue!==0.5||humanHue?.reference_orange!==0.4)){res.writeHead(409);return res.end('Human hue overlay belongs to a different score.');}
  if(saturationBase!==undefined&&(referenceHash!=='adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565'||saturationBase?.reference_value!==0.78)){res.writeHead(409);return res.end('Saturation baseline belongs to a different score.');}
  if((chorus1Gains!==undefined||chorus1Timeline!==undefined)&&!chorus1Available){res.writeHead(409);return res.end('Chorus 1 source evidence does not match the reference score and original RMS bands.');}
  const verse2Routing=document.verse2_routing;
  if(verse2Routing!==undefined&&!verse2Sources){res.writeHead(409);return res.end('Verse 2 historical source files are unavailable or do not match the approved score.');}
  const earlyStaticZoom=document.early_static_zoom_curves;
  if(earlyStaticZoom!==undefined&&!earlyStaticZoomSummary){res.writeHead(409);return res.end('Early static zoom sources unavailable or mismatched.');}
  const introZoomHold=document.intro_zoom_hold_curve;
  if(introZoomHold!==undefined&&!introZoomHoldSummary){res.writeHead(409);return res.end('Intro zoom hold source unavailable or mismatched.');}
  const chorus1Post1BrightnessBase=document.chorus1_post1_brightness_base;
 if(chorus1Post1BrightnessBase!==undefined&&!chorus1Post1BrightnessBaseSummary){res.writeHead(409);return res.end('Chorus1/Post1 brightness base source unavailable or mismatched.');}
 const bridgeBrightnessBase=document.bridge_brightness_base;
 if(bridgeBrightnessBase!==undefined&&!bridgeBrightnessBaseSummary){res.writeHead(409);return res.end('Bridge brightness base source unavailable or mismatched.');}
 const heldBrightnessFade=document.held_brightness_fade;
 if(heldBrightnessFade!==undefined&&(!heldBrightnessFadeSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Held brightness fade requires original studio bands and unchanged crossover.');}
 const instrumentalSwellMid=document.instrumental_swell_mid;
 if(instrumentalSwellMid!==undefined&&(!instrumentalSwellMidSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Instrumental swell requires original studio bands and unchanged crossover.');}
 const swingBrightnessLow=document.swing_brightness_low;
 if(swingBrightnessLow!==undefined&&(!swingBrightnessLowSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Swing brightness requires original studio bands and unchanged crossover.');}
 const heldBrightnessLow=document.held_brightness_low;
 if(heldBrightnessLow!==undefined&&(!heldBrightnessLowSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Held brightness requires original studio bands and unchanged crossover.');}
 const post2BrightnessRawLow=document.post2_brightness_raw_low;
 if(post2BrightnessRawLow!==undefined&&(!post2BrightnessRawLowSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Post2 raw brightness requires original studio bands and unchanged crossover.');}
 const instrumentalBrightnessHigh=document.instrumental_brightness_high;
 if(instrumentalBrightnessHigh!==undefined&&(!instrumentalBrightnessHighSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Instrumental brightness requires original studio bands and unchanged crossover.');}
 const chorus1Post1Brightness=document.chorus1_post1_brightness;
 if(chorus1Post1Brightness!==undefined&&(!chorus1Post1BrightnessSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Chorus1/Post1 brightness requires original studio bands and unchanged crossover.');}
 const chorus2BrightnessHigh=document.chorus2_brightness_high;
 if(chorus2BrightnessHigh!==undefined&&(!chorus2BrightnessHighSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Chorus2 brightness requires original studio bands and unchanged crossover.');}
 const post2BrightnessChaos=document.post2_brightness_chaos;
 if(post2BrightnessChaos!==undefined&&(!post2BrightnessChaosSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Post2 brightness requires original studio bands and unchanged crossover.');}
 const verseBrightnessEighth=document.verse_brightness_eighth;
 if(verseBrightnessEighth!==undefined&&!verseBrightnessEighthSummary){res.writeHead(409);return res.end('Verse eighth source unavailable or mismatched.');}
 const verseBrightnessLow=document.verse_brightness_low;
 if(verseBrightnessLow!==undefined&&(!verseBrightnessLowSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Verse brightness requires the original studio bands and unchanged crossover.');}
 const finaleBrightnessDrives=document.finale_brightness_drives;
 if(finaleBrightnessDrives!==undefined&&(!finaleBrightnessDrivesSummary||crossoverEdited(document.crossovers))){res.writeHead(409);return res.end('Finale brightness requires the original studio bands and unchanged crossover.');}
 const post1SaturationCurve=document.post1_saturation_curve;
 if(post1SaturationCurve!==undefined&&!post1SaturationCurveSummary){res.writeHead(409);return res.end('Post1 saturation source unavailable or mismatched.');}
 const post2SaturationCurve=document.post2_saturation_curve;
 if(post2SaturationCurve!==undefined&&!post2SaturationCurveSummary){res.writeHead(409);return res.end('Post2 saturation source unavailable or mismatched.');}
 const swingSaturationCurve=document.swing_saturation_curve;
 if(swingSaturationCurve!==undefined&&!swingSaturationCurveSummary){res.writeHead(409);return res.end('Swing saturation source unavailable or mismatched.');}
 const bridgeSaturationCurve=document.bridge_saturation_curve;
 if(bridgeSaturationCurve!==undefined&&!bridgeSaturationCurveSummary){res.writeHead(409);return res.end('Bridge saturation source unavailable or mismatched.');}
 const middleSaturationCurve=document.middle_saturation_curve;
 if(middleSaturationCurve!==undefined&&!middleSaturationCurveSummary){res.writeHead(409);return res.end('Middle saturation source unavailable or mismatched.');}
 const finaleSaturationCurve=document.finale_saturation_curve;
 if(finaleSaturationCurve!==undefined&&!finaleSaturationCurveSummary){res.writeHead(409);return res.end('Finale saturation source unavailable or mismatched.');}
 const openingSaturationCurve=document.opening_saturation_curve;
 if(openingSaturationCurve!==undefined&&!openingSaturationCurveSummary){res.writeHead(409);return res.end('Opening saturation source unavailable or mismatched.');}
 const humanHoldPhaseCurve=document.human_hold_phase_curve;
 if(humanHoldPhaseCurve!==undefined&&!humanHoldPhaseCurveSummary){res.writeHead(409);return res.end('Human held phase source unavailable or mismatched.');}
 const bridgePhaseCurve=document.bridge_phase_curve;
 if(bridgePhaseCurve!==undefined&&!bridgePhaseCurveCurveSummary){res.writeHead(409);return res.end('Bridge phase source unavailable or mismatched.');}
 const outroCenterCurve=document.outro_center_curve;
 if(outroCenterCurve!==undefined&&!outroCenterCurveSummary){res.writeHead(409);return res.end('Outro center source unavailable or mismatched.');}
 const finaleCenterCurve=document.finale_center_curve;
 if(finaleCenterCurve!==undefined&&!finaleCenterCurveSummary){res.writeHead(409);return res.end('Finale center source unavailable or mismatched.');}
 const bridgeCenterCurve=document.bridge_center_curve;
 if(bridgeCenterCurve!==undefined&&!bridgeCenterCurveSummary){res.writeHead(409);return res.end('Bridge center source unavailable or mismatched.');}
 const openingCenterCurve=document.opening_center_curve;
 if(openingCenterCurve!==undefined&&!openingCenterCurveSummary){res.writeHead(409);return res.end('Opening center source unavailable or mismatched.');}
 const pinchRotationCurve=document.pinch_rotation_curve;
 if(pinchRotationCurve!==undefined&&!pinchRotationCurveSummary){res.writeHead(409);return res.end('Pinch rotation source unavailable or mismatched.');}
 const solo1ZoomCurve=document.solo1_zoom_curve;
  if(solo1ZoomCurve!==undefined&&!solo1ZoomCurveSummary){res.writeHead(409);return res.end('Solo 1 zoom curve source unavailable or mismatched.');}
  const solo2ZoomCurve=document.solo2_zoom_curve;
  if(solo2ZoomCurve!==undefined&&!solo2ZoomCurveSummary){res.writeHead(409);return res.end('Solo 2 zoom curve source unavailable or mismatched.');}
  const solo2RotationCurve=document.solo2_rotation_curve;
  if(solo2RotationCurve!==undefined&&!solo2RotationCurveSummary){res.writeHead(409);return res.end('Solo 2 rotation curve source unavailable or mismatched.');}
  const finalePhaseCurve=document.finale_phase_curve;
  if(finalePhaseCurve!==undefined&&!finalePhaseCurveSummary){res.writeHead(409);return res.end('Finale phase curve source unavailable or mismatched.');}
  const solo2PhaseCurve=document.solo2_phase_curve;
  if(solo2PhaseCurve!==undefined&&!solo2PhaseCurveSummary){res.writeHead(409);return res.end('Solo 2 phase curve source unavailable or mismatched.');}
  const swingSeedCurve=document.swing_seed_curve;
  if(swingSeedCurve!==undefined&&!swingSeedCurveSummary){res.writeHead(409);return res.end('Swing seed curve source unavailable or mismatched.');}
  const swingTame=document.swing_tame;
  if(swingTame!==undefined&&(!swingTameSummary||swingTame?.reference_duration_seconds!==14||!Number.isFinite(swingTame?.duration_seconds)||swingTame.duration_seconds<8||swingTame.duration_seconds>18)){res.writeHead(409);return res.end('Swing tame source, reference duration or bounds mismatch.');}
  const solo2Rotation=document.solo2_rotation;
  if(solo2Rotation!==undefined&&(!swingRotationSummary||solo2Rotation?.reference_rate!==0.46||!Number.isFinite(solo2Rotation?.rate)||solo2Rotation.rate<0.44||solo2Rotation.rate>0.48)){res.writeHead(409);return res.end('Solo 2 rotation source, reference rate or tested bounds mismatch.');}
  const solo2Zoom=document.solo2_zoom;
  if(solo2Zoom!==undefined&&(!swingRotationSummary||solo2Zoom?.reference_target!==3.7||!Number.isFinite(solo2Zoom?.target)||solo2Zoom.target<3||solo2Zoom.target>5)){res.writeHead(409);return res.end('Solo 2 zoom source, reference target or tested bounds mismatch.');}
  const bridgeZoom=document.bridge_zoom;
  if(bridgeZoom!==undefined&&(!bridgeZoomSummary||!swingRotationSummary||bridgeZoom?.reference_target!==1.35||!Number.isFinite(bridgeZoom?.target)||bridgeZoom.target<1.2||bridgeZoom.target>1.5)){res.writeHead(409);return res.end('Bridge zoom source, reference target or tested bounds mismatch.');}
  const bridgePhaseAnchor=document.bridge_phase_anchor;
  if(bridgePhaseAnchor!==undefined && (!bridgePhaseAnchorSummary||bridgePhaseAnchor?.reference_gain!==0.05||!Number.isFinite(bridgePhaseAnchor?.gain)||bridgePhaseAnchor.gain<0||bridgePhaseAnchor.gain>1.5)){res.writeHead(409);return res.end('Bridge phase anchor source, gain or reference mismatch.');}
  const swingRotation=document.swing_rotation;
  if(swingRotation!==undefined && (!swingRotationSummary || swingRotation?.reference_target!==-1.1 || !Number.isFinite(swingRotation?.target) || swingRotation.target < -1.2 || swingRotation.target > -1.0)){
    res.writeHead(409);return res.end('Swing rotation source, reference target or tested range mismatch.');
  }
  const swingZoom=document.swing_zoom;
  if(swingZoom!==undefined){
    const e=swingZoomEvidence,a=e?.start_log_value_velocity_acceleration,b=e?.end_log_value_velocity_acceleration,r=swingZoom?.reference_keyframes;
    if(!e || !Array.isArray(r) || r.length!==2 || r[0]?.time!==e.start_seconds || r[0]?.value!==a[0] || r[1]?.time!==e.end_seconds || r[1]?.value!==b[0] ||
      swingZoom.start_velocity!==a[1] || swingZoom.start_acceleration!==a[2] || swingZoom.end_velocity!==b[1] || swingZoom.end_acceleration!==b[2] || swingZoom.handoff_seconds!==1){
      res.writeHead(409);return res.end('Swing zoom reference, endpoint derivatives, or visible handoff do not match recovered evidence.');
    }
  }
  const introZoom=document.intro_zoom;
  if(introZoom!==undefined){
    const e=introZoomEvidence,r=introZoom?.reference_keyframes;
    if(!e||!Array.isArray(r)||r.length!==2||r[0]?.time!==e.start_seconds||r[0]?.value!==e.start||r[1]?.time!==e.end_seconds||r[1]?.value!==e.end||introZoom.handoff_seconds!==1){
      res.writeHead(409);return res.end('Intro zoom reference or visible handoff does not match recovered evidence.');
    }
  }
  const swingCenter=document.swing_center;
  if(swingCenter!==undefined){
    const e=swingCenterEvidence,validEnvelope=(value,source)=>Array.isArray(value?.reference_keyframes)&&value.reference_keyframes.length===2&&value.reference_keyframes.every((n,i)=>n.time===source.nodes[i].time_seconds&&n.value===source.nodes[i].value);
    if(!e||!Array.isArray(swingCenter?.reference_target)||swingCenter.reference_target.length!==2||swingCenter.reference_target.some((v,i)=>v!==e.fixed_target[i])||
       !validEnvelope(swingCenter.entry,e.curves[0])||!validEnvelope(swingCenter.aim,e.curves[1])||swingCenter.incoming_seconds!==1||swingCenter.return_start!==398||swingCenter.return_end!==399){
      res.writeHead(409);return res.end('Swing center references or visible handoffs do not match recovered evidence.');
    }
  }
  const humanPhase=document.human_phase;
  if(humanPhase!==undefined){
    const e=humanPhaseEvidence,r=humanPhase?.reference_keyframes,c=humanPhase?.bernstein_coefficients;
    if(!e||!Array.isArray(r)||r.length!==2||r[0]?.time!==e.start_seconds||r[0]?.value!==e.nodes[0].value||r[1]?.time!==e.end_seconds||r[1]?.value!==e.nodes[1].value||
       !Array.isArray(c)||c.length!==e.bernstein_coefficients.length||c.some((v,i)=>v!==e.bernstein_coefficients[i])||humanPhase.handoff_seconds!==1){
      res.writeHead(409);return res.end('Human phase reference or visible handoff does not match recovered evidence.');
    }
  }
  const paletteMode=document.palette_mode;
  if(paletteMode!==undefined){
    if(!paletteModeEvidence){res.writeHead(409);return res.end('Stored palette mode evidence is unavailable.');}
    if(!paletteMode||typeof paletteMode!=='object'||Array.isArray(paletteMode)){res.writeHead(400);return res.end('Invalid stored palette mode.');}
    if(!Object.hasOwn(paletteMode,'constant')){
      const r=paletteMode?.reference_keyframes,e=paletteModeEvidence.nodes;
      if(!Array.isArray(r)||r.length!==e.length||r.some((node,i)=>node.id!==`palette-${e[i].frame}`||node.time!==e[i].time_seconds||node.value!==e[i].value)){
        res.writeHead(409);return res.end('Stored palette reference nodes do not match recovered evidence.');
      }
    }
  }
 const chorus1KickZoom=document.chorus1_kick_zoom;
 const chorus1LeadinKick=document.chorus1_leadin_kick;
 const verse1Cyan=document.verse1_cyan;
 const verse1Magenta=document.verse1_magenta;
 const verse1Wander=document.verse1_wander;
 const verse1Articulation=document.verse1_articulation;
 const verse1Rest=document.verse1_rest;
 if(verse1Rest!==undefined && (!verse1RestBytes||!chorus1Available||verse1Rest?.reference_gain!==0.06)){
  res.writeHead(409);return res.end('Verse rest evidence does not match the score and studio bands.');
 }
 if(verse1Articulation!==undefined && (!verse1ArticulationBytes||!chorus1Available||verse1Articulation?.reference_gain!==0.8)){
  res.writeHead(409);return res.end('Verse 1 articulation evidence does not match the score and studio bands.');
 }
 if(verse1Wander!==undefined && (!verse1WanderBytes||!chorus1Available||verse1Wander?.reference_gain!==0.38)){
  res.writeHead(409);return res.end('Verse 1 wander evidence does not match the score and studio bands.');
 }
 if(verse1Magenta!==undefined && (!verse1MagentaBytes||!chorus1Available||verse1Magenta?.reference_gain!==0.14)){
  res.writeHead(409);return res.end('Verse 1 magenta evidence does not match the score and studio bands.');
 }
 if(verse1Cyan?.keyframes?.length && !verse1CyanClockValid){res.writeHead(409);return res.end('Verse 1 cyan source-clock proof is unavailable.');}
 if(verse1Cyan!==undefined && (!verse1CyanBytes||!chorus1Available||verse1Cyan?.reference_gain!==0.48)){
  res.writeHead(409);return res.end('Verse 1 cyan evidence does not match the score and studio bands.');
 }
 if(chorus1LeadinKick!==undefined && (!chorus1LeadinKickBytes || chorus1LeadinKick?.reference_gain!==0.24)){
  res.writeHead(409);return res.end('Chorus 1 lead-in kick reference does not match the recovered score.');
 }
 if(chorus1KickZoom!==undefined && (!chorus1KickZoomBytes || chorus1KickZoom?.reference_gain!==0.045)){
  res.writeHead(409);return res.end('Chorus 1 kick zoom reference does not match the recovered score.');
 }
 const instrumentalZoom=document.instrumental_zoom;
 if(instrumentalZoom!==undefined && (!instrumentalZoomBytes || instrumentalZoom?.reference_peak!==1.72)){
  res.writeHead(409);return res.end('Instrumental chorus zoom reference does not match the recovered score.');
 }
 const chorus2KickZoom=document.chorus2_kick_zoom;
 if(chorus2KickZoom!==undefined && (!pre2GuitarZoomBytes || !chorus2ZoomSourceBytes || chorus2KickZoom?.reference_gain!==0.24)){
  res.writeHead(409);return res.end('Chorus 2 kick zoom reference does not match the recovered score.');
 }
 const pre2GuitarZoom=document.pre2_guitar_zoom;
 if(pre2GuitarZoom!==undefined && (!pre2GuitarZoomBytes || pre2GuitarZoom?.reference_gain!==0.21)){
  res.writeHead(409);return res.end('Pre-chorus 2 guitar zoom reference does not match the recovered score.');
 }
 const finaleKick=document.finale_kick;
 if(finaleKick!==undefined && (!finaleKickBytes || !finaleCameraWarpBytes || finaleKick?.reference_gain!==0.32)){
  res.writeHead(409);return res.end('Finale kick reference does not match the recovered score.');
 }
 const outroPullback=document.outro_pullback;
 if(outroPullback!==undefined && !outroZoomKickBytes){res.writeHead(409);return res.end('Outro pullback evidence does not match the recovered score.');}
 const outroRollTiming=document.outro_roll_timing;
 if(outroRollTiming!==undefined && (!outroRollTimingBytes || outroRollTiming?.reference_start_seconds!==527 || outroRollTiming?.reference_end_seconds!==531)){
  res.writeHead(409);return res.end('Outro roll timing references do not match the recovered score.');
 }
 const finaleCameraAdvance=document.finale_camera_advance;
 if(finaleCameraAdvance!==undefined && (!finaleCameraWarpBytes || finaleCameraAdvance?.reference_amount_seconds!==0.75)){
  res.writeHead(409);return res.end('Finale camera advance reference does not match the recovered score.');
 }
 const chorus2HandoffZoom=document.chorus2_handoff_zoom;
 if(chorus2HandoffZoom!==undefined && (!chorus2HandoffZoomBytes || chorus2HandoffZoom?.reference_start_seconds!==246.98 || chorus2HandoffZoom?.reference_end_seconds!==249.38 || (chorus2HandoffZoom?.reference_peak_zoom??20)!==20 || (chorus2HandoffZoom?.reference_solo_zoom??3.4)!==3.4 || (chorus2HandoffZoom?.reference_post2_start_seconds??271.71)!==271.71 || (chorus2HandoffZoom?.reference_post2_end_seconds??272.41)!==272.41 || ((chorus2HandoffZoom?.peak_zoom??20)!==20 || (chorus2HandoffZoom?.solo_zoom??3.4)!==3.4 || (chorus2HandoffZoom?.post2_start_seconds??271.71)!==271.71 || (chorus2HandoffZoom?.post2_end_seconds??272.41)!==272.41) && !chorus2ZoomSourceBytes)){
  res.writeHead(409);return res.end('Chorus 2 handoff zoom references do not match the recovered score.');
 }
 const humanRunaway=document.human_runaway;
 if(humanRunaway!==undefined && (!humanRunawayBytes || humanRunaway?.reference_gain!==0.012)){
  res.writeHead(409);return res.end('Human runaway reference does not match the recovered score.');
 }
 const chorusSweeps=document.chorus_sweeps;
 if(chorusSweeps!==undefined && (!chorusSweepBytes || !Array.isArray(chorusSweeps?.reference_cycles) || chorusSweeps.reference_cycles.length!==3 || chorusSweeps.reference_cycles.some(v=>v!==2.5))){
  res.writeHead(409);return res.end('Chorus phase references do not match the recovered score.');
 }
 const outroDestination=document.outro_destination;
 if(outroDestination!==undefined && (!outroSeedBytes || outroDestination?.reference_target!==-10)){
  res.writeHead(409);return res.end('Outro destination reference does not match the recovered score.');
 }
 const pinchHeldDrift=document.pinch_held_drift;
 if(pinchHeldDrift!==undefined && (!pinchHeldDriftBytes || !outroSeedBytes || pinchHeldDrift?.pinch_re?.reference_gain!==0.007 || pinchHeldDrift?.pinch_im?.reference_gain!==0.008 || pinchHeldDrift?.held_re?.reference_gain!==0.005 || pinchHeldDrift?.held_im?.reference_gain!==0.009)){
  res.writeHead(409);return res.end('Pinch/held drift references do not match the recovered score.');
 }
 const swingStart=document.swing_start;
 if(swingStart!==undefined && (!swingStartBytes || !Array.isArray(swingStart?.reference_offset) || swingStart.reference_offset.length!==2 || swingStart.reference_offset.some(v=>v!==0))){
  res.writeHead(409);return res.end('Swing start reference does not match the recovered score.');
 }
 const bridgeAnchor=document.bridge_anchor;
 if(bridgeAnchor!==undefined && (!bridgeSixBytes || bridgeAnchor?.route_start?.reference_value!==-1.95 || bridgeAnchor?.route_span?.reference_value!==1.07 || bridgeAnchor?.kick_target?.reference_value!==-1.425922026)){
  res.writeHead(409);return res.end('Bridge anchor references do not match the recovered score.');
 }
 const bridgeThumpSeed=document.bridge_thump_seed;
 if(bridgeThumpSeed!==undefined && (!bridgeThumpBytes || bridgeThumpSeed?.reference_gain!==0.365)){
  res.writeHead(409);return res.end('Bridge thump reference does not match the recovered score.');
 }
 const bridgeLowSeed=document.bridge_low_seed;
 if(bridgeLowSeed!==undefined && (!bridgeLowBytes || bridgeLowSeed?.quiet?.reference_gain!==0.005 || bridgeLowSeed?.kick?.reference_gain!==0.045)){
  res.writeHead(409);return res.end('Bridge low-band references do not match the recovered score.');
 }
 const bridgeSixSeed=document.bridge_six_seed;
 if(bridgeSixSeed!==undefined && (!bridgeSixBytes || bridgeSixSeed?.reference_gain!==0.004)){
  res.writeHead(409);return res.end('Bridge six pulse reference does not match the recovered score.');
 }
 const outroPhaseGains=document.outro_phase_gains;
 if(outroPhaseGains!==undefined && (!pinchPhaseMidBytes || outroPhaseGains?.reference_low!==0.18 || outroPhaseGains?.reference_mid!==0.36)){
  res.writeHead(409);return res.end('Outro phase gain references do not match the recovered score.');
 }
 const pinchSeedHigh=document.pinch_seed_high;
 if(pinchSeedHigh!==undefined && (!outroSeedBytes || pinchSeedHigh?.reference_gain!==0.003)){
  res.writeHead(409);return res.end('Pinch seed reference does not match the recovered score.');
 }
 const chorus2Radial=document.chorus2_radial;
 if(chorus2Radial!==undefined && (!chorus2RadialBytes || chorus2Radial?.reference_scale!==1)){
  res.writeHead(409);return res.end('Chorus 2 radial reference does not match the recovered score.');
 }
 const pinchPhaseMid=document.pinch_phase_mid;
 if(pinchPhaseMid!==undefined && (!pinchPhaseMidBytes || pinchPhaseMid?.reference_gain!==0.15)){
  res.writeHead(409);return res.end('Pinch phase reference does not match the recovered score.');
 }
 const pitstopGains=document.pitstop_gains;
 if(pitstopGains!==undefined && (!pitstopBytes || pitstopGains?.reference_cyan!==0.03 || pitstopGains?.reference_magenta!==0.022)){
  res.writeHead(409);return res.end('Pit-stop references do not match the recovered score.');
 }
 const introSeedRadial=document.intro_seed_radial;
 const introAngle=document.intro_angle;
 if(introAngle!==undefined && (!introOrbitBytes||!introSwellBytes||introAngle?.reference_start_angle!==1.06)){
  res.writeHead(409);return res.end('Intro angle reference does not match the recovered score.');
 }
 if(introSeedRadial!==undefined && (!introSeedRadialBytes || introSeedRadial?.reference_gain!==0.19)){
  res.writeHead(409);return res.end('Intro radial reference does not match the recovered score.');
 }
 const post1OrbitGain=document.post1_orbit_gain;
 if(post1OrbitGain!==undefined && (!post1GainBytes || !post1EntryBytes || post1OrbitGain?.reference_gain!==0.09)){
  res.writeHead(409);return res.end('Post 1 orbit reference does not match the recovered score.');
 }
 const outroSeedGains=document.outro_seed_gains;
 if(outroSeedGains!==undefined && (!outroSeedBytes || outroSeedGains?.reference_cyan!==0.013 || outroSeedGains?.reference_magenta!==0.008)){
  res.writeHead(409);return res.end('Held-chord seed references do not match the recovered score.');
 }
 const outroZoomKick=document.outro_zoom_kick;
 if(outroZoomKick!==undefined && (!outroZoomKickEvidence || outroZoomKick?.reference_gain!==0.32)){
  res.writeHead(409);return res.end('Outro kick reference does not match the recovered score.');
 }
 const solo2PhaseCycles=document.solo2_phase_cycles;
 if(solo2PhaseCycles!==undefined && (!solo2PhaseEvidence || solo2PhaseCycles?.reference_cycles!==10)){
  res.writeHead(409);return res.end('Solo 2 phase reference does not match the recovered score.');
 }
 const finalePhaseSweep=document.finale_phase_sweep;
 if(finalePhaseSweep!==undefined && (!finalePhaseSweepBytes || finalePhaseSweep?.reference_cycles!==1)){
  res.writeHead(409);return res.end('Finale phase sweep reference does not match the recovered score.');
 }
 const gradientWidth=document.gradient_width;
 const versePalette=document.verse_palette;
 const post2Arc=document.post2_arc;
 const post2Join=document.post2_join;
 const post2Radius=document.post2_radius;
 const post2Reactive=document.post2_reactive;
 const solo1Gains=document.solo1_gains;
 const solo2Gains=document.solo2_gains;
 if(solo2Gains!==undefined&&(!solo2JointBytes||!chorus1Available||solo2Gains?.cyan?.reference_gain!==.0014||solo2Gains?.magenta?.reference_gain!==.005||solo2Gains?.radial?.reference_gain!==.004)){res.writeHead(409);return res.end('Solo 2 joint evidence does not match the score and studio bands.');}
 if(solo1Gains!==undefined&&(!solo1GainsBytes||!chorus1Available||!trackingAvailable||solo1Gains?.cyan?.reference_gain!==.0014||solo1Gains?.magenta?.reference_gain!==.005||solo1Gains?.radial?.reference_gain!==.004)){res.writeHead(409);return res.end('Solo 1 gains evidence does not match the score, studio bands and tracking.');}
 if(post2Reactive!==undefined&&(!post2ReactiveBytes||!post2ArcBytes||!post2JoinBytes||!chorus1Available||post2Reactive?.low?.reference_gain!==1||post2Reactive?.high?.reference_gain!==1)){res.writeHead(409);return res.end('Post 2 reactive evidence does not match the score and studio bands.');}
 if(post2Radius!==undefined&&(!post2ArcBytes||!post2JoinBytes||!chorus1Available||post2Radius?.reference_base!==1.012||post2Radius?.reference_noise_gain!==0.004)){res.writeHead(409);return res.end('Post 2 radius evidence does not match the score and studio bands.');}
 if(post2Join!==undefined && (!post2JoinBytes||!chorus1Available||post2Join?.reference_start_seconds!==280)){
  res.writeHead(409);return res.end('Post 2 join evidence does not match the score and studio bands.');
 }
 if(post2Arc!==undefined && (!post2ArcBytes||!chorus1Available||post2Arc?.reference_power!==2.1||(post2Arc?.reference_end_angle??0.18)!==0.18)){
  res.writeHead(409);return res.end('Post 2 arc evidence does not match the score and studio bands.');
 }
 if(versePalette!==undefined&&!versePaletteBytes){res.writeHead(409);return res.end('Verse palette source does not match the score.');}
  if(gradientWidth!==undefined){
    const e=gradientWidthEvidence,r=gradientWidth?.reference_keyframes;
    if(!e||!Array.isArray(r)||r.length!==e.nodes.length||r.some((n,i)=>n.time!==e.nodes[i].time_seconds||n.value!==e.nodes[i].value)||gradientWidth.handoff_seconds!==1){
      res.writeHead(409);return res.end('Gradient width references or visible handoffs do not match recovered evidence.');
    }
  }
  const globalBrightness=document.global_brightness,globalSaturation=document.global_saturation,globalRotation=document.global_rotation,globalPhase=document.global_palette_phase;
  for(const [label,curves,evidence] of [['brightness',globalBrightness,globalBrightnessEvidence],['saturation',globalSaturation,globalSaturationEvidence],['rotation',globalRotation,globalRotationEvidence],['palette phase',globalPhase,globalPhaseEvidence]]){
    if(curves===undefined)continue;
    if(!evidence || !Array.isArray(curves)){res.writeHead(409);return res.end(`Global ${label} evidence is unavailable.`);}
    let previous=-1;
    for(const curve of curves){
      const match=evidence.segments.findIndex(segment=>segment.interpolation===curve?.interpolation &&
        Array.isArray(curve.reference_keyframes) && curve.reference_keyframes.length===segment.reference_keyframes.length &&
        curve.reference_keyframes.every((node,i)=>node.time===segment.reference_keyframes[i].time&&node.value===segment.reference_keyframes[i].value));
      if(match<=previous){res.writeHead(409);return res.end(`Global ${label} reference nodes do not match recovered evidence.`);} previous=match;
    }
  }
  const automation={...document};delete automation.chorus1_post1_brightness_base;delete automation.bridge_brightness_base;delete automation.held_brightness_fade;delete automation.instrumental_swell_mid;delete automation.swing_brightness_low;delete automation.held_brightness_low;delete automation.post2_brightness_raw_low;delete automation.instrumental_brightness_high;delete automation.chorus1_post1_brightness;delete automation.chorus2_brightness_high;delete automation.post2_brightness_chaos;delete automation.verse_brightness_eighth;delete automation.verse_brightness_low;delete automation.finale_brightness_drives;delete automation.post1_saturation_curve;delete automation.post2_saturation_curve;delete automation.swing_saturation_curve;delete automation.bridge_saturation_curve;delete automation.middle_saturation_curve;delete automation.finale_saturation_curve;delete automation.opening_saturation_curve;delete automation.human_hold_phase_curve;delete automation.bridge_phase_curve;delete automation.outro_center_curve;delete automation.finale_center_curve;delete automation.bridge_center_curve;delete automation.opening_center_curve;delete automation.pinch_rotation_curve;delete automation.solo1_zoom_curve;delete automation.early_static_zoom_curves;delete automation.intro_zoom_hold_curve;delete automation.solo2_zoom_curve;delete automation.solo2_rotation_curve;delete automation.finale_phase_curve;delete automation.solo2_phase_curve;delete automation.swing_seed_curve;delete automation.swing_tame;delete automation.solo2_rotation;delete automation.solo2_zoom;delete automation.bridge_zoom;delete automation.bridge_phase_anchor;delete automation.swing_rotation;delete automation.chorus1_gains;delete automation.verse2_routing;delete automation.global_brightness;delete automation.global_saturation;delete automation.global_rotation;delete automation.global_palette_phase;delete automation.brightness_offset;delete automation.swing_zoom;delete automation.swing_center;delete automation.intro_zoom;delete automation.human_phase;delete automation.palette_mode;delete automation.gradient_width;delete automation.finale_phase_sweep;delete automation.solo2_phase_cycles;delete automation.outro_zoom_kick;delete automation.outro_seed_gains;delete automation.post1_orbit_gain;delete automation.intro_seed_radial;delete automation.pitstop_gains;delete automation.pinch_phase_mid;delete automation.chorus2_radial;delete automation.pinch_seed_high;delete automation.outro_phase_gains;delete automation.bridge_six_seed;delete automation.bridge_low_seed;delete automation.bridge_thump_seed;delete automation.bridge_anchor;delete automation.swing_start;delete automation.pinch_held_drift;delete automation.outro_destination;delete automation.chorus_sweeps;delete automation.human_runaway;delete automation.chorus2_handoff_zoom;delete automation.finale_camera_advance;delete automation.outro_roll_timing;delete automation.outro_pullback;delete automation.finale_kick;delete automation.pre2_guitar_zoom;delete automation.chorus2_kick_zoom;delete automation.instrumental_zoom;delete automation.chorus1_kick_zoom;
  const changedBridge=Array.isArray(document.bridge_breathing)&&document.bridge_breathing.some(edit=>edit.gain!==edit.reference_gain);
    const changedSaw=Array.isArray(document.finale_sawtooth)&&document.finale_sawtooth.some(edit=>edit.gain!==edit.reference_gain);
    if(changedSaw&&!sawtoothAvailable){res.writeHead(409);return res.end('The recovered sawtooth belongs to a different reference score.');}
  if(changedBridge&&!bridgeAvailable){res.writeHead(409);return res.end('The recorded CycleBank trace belongs to a different reference score or studio audio.');}
  let retuned=null;
  if(crossoverEdited(document.crossovers)) {
    if(document.audio_sha256!==audioHash){res.writeHead(409);return res.end('Crossover automation was created for a different audio recording.');}
    try { retuned=await retune(document.crossovers); }
    catch(error){res.writeHead(400);return res.end(`Crossover analysis failed: ${error.message}`);}
  }
  let replays=null;
  if(verse2Routing!==undefined){
    try {replays=await verse2Replays(verse2Routing)}
    catch(error){res.writeHead(400);return res.end(`Verse 2 source replay failed: ${error.message}`);}
  }
  const args=['run','--quiet','-p','runtime_core','--example','choreography_preview','--'];
  const child=spawn('cargo',args,{cwd:resolve('.'),windowsHide:true});
  let output='', errors='';
  child.stdout.setEncoding('utf8'); child.stderr.setEncoding('utf8');
  child.stdout.on('data',chunk=>output+=chunk); child.stderr.on('data',chunk=>errors+=chunk);
  child.on('error',error=>{if(!res.headersSent){res.writeHead(500);res.end(error.message);}});
  child.on('close',code=>{if(res.headersSent)return;res.writeHead(code===0?200:400,{'Content-Type':code===0?'application/json':'text/plain'});res.end(code===0?output:errors);});
  // Compile against exactly the immutable bytes served to the browser, even if
  // the source file changes after this server starts.
  child.stdin.on('error',()=>{});
  child.stdin.write('{"automation":');
  delete automation.intro_angle;delete automation.chorus1_leadin_kick;delete automation.verse1_cyan;delete automation.verse1_magenta;delete automation.verse1_wander;delete automation.verse1_articulation;delete automation.verse1_rest;delete automation.verse_palette;delete automation.post2_arc;delete automation.post2_join;delete automation.post2_radius;delete automation.post2_reactive;delete automation.solo1_gains;delete automation.solo2_gains;delete automation.chorus1_timeline;delete automation.saturation_base;delete automation.human_hue;delete automation.routing_document;delete automation.routing_imported_fields;
  child.stdin.write(JSON.stringify(automation));
  if(document.brightness_offset!==undefined)child.stdin.write(',"brightness_offset":'+JSON.stringify(document.brightness_offset));
  if(globalBrightness!==undefined)child.stdin.write(',"global_brightness":'+JSON.stringify(globalBrightness));
  if(globalSaturation!==undefined)child.stdin.write(',"global_saturation":'+JSON.stringify(globalSaturation));
  if(globalRotation!==undefined)child.stdin.write(',"global_rotation":'+JSON.stringify(globalRotation));
  if(globalPhase!==undefined)child.stdin.write(',"global_palette_phase":'+JSON.stringify(globalPhase));
  if(bridgePhaseAnchor!==undefined){child.stdin.write(',"bridge_phase_anchor":'+JSON.stringify(bridgePhaseAnchor));child.stdin.write(',"bridge_phase_anchor_source":'+bridgePhaseAnchorBytes.toString('utf8'));}
  if(bridgeZoom!==undefined){child.stdin.write(',"bridge_zoom":'+JSON.stringify(bridgeZoom));child.stdin.write(',"bridge_zoom_source":'+bridgeZoomBytes.toString('utf8'));}
  if(bridgeZoom!==undefined||swingRotation!==undefined||solo2Zoom!==undefined||solo2Rotation!==undefined){child.stdin.write(',"swing_rotation_source":'+swingRotationBytes.toString('utf8'));child.stdin.write(',"swing_live_roll_source":'+swingLiveRollBytes.toString('utf8'));}
  if(earlyStaticZoom!==undefined){child.stdin.write(',"early_static_zoom_curves":'+JSON.stringify(earlyStaticZoom));child.stdin.write(',"early_static_zoom_sources":'+JSON.stringify(earlyStaticZoomCurves));}
  if(introZoomHold!==undefined){child.stdin.write(',"intro_zoom_hold_curve":'+JSON.stringify(introZoomHold));child.stdin.write(',"intro_zoom_hold_curve_source":'+introZoomHoldBytes.toString('utf8'));}
  if(chorus1Post1BrightnessBase!==undefined){child.stdin.write(',"chorus1_post1_brightness_base":'+JSON.stringify(chorus1Post1BrightnessBase));child.stdin.write(',"chorus1_post1_brightness_base_source":'+chorus1Post1BrightnessBaseBytes.toString('utf8'));}
 if(bridgeBrightnessBase!==undefined){child.stdin.write(',"bridge_brightness_base":'+JSON.stringify(bridgeBrightnessBase));child.stdin.write(',"bridge_brightness_base_source":'+bridgeBrightnessBaseBytes.toString('utf8'));}
 if(heldBrightnessFade!==undefined){child.stdin.write(',"held_brightness_fade":'+JSON.stringify(heldBrightnessFade));child.stdin.write(',"held_brightness_fade_source":'+heldBrightnessFadeBytes.toString('utf8'));}
 if(instrumentalSwellMid!==undefined){child.stdin.write(',"instrumental_swell_mid":'+JSON.stringify(instrumentalSwellMid));child.stdin.write(',"instrumental_swell_mid_source":'+instrumentalSwellMidBytes.toString('utf8'));}
 if(swingBrightnessLow!==undefined){child.stdin.write(',"swing_brightness_low":'+JSON.stringify(swingBrightnessLow));child.stdin.write(',"swing_brightness_low_source":'+swingBrightnessLowBytes.toString('utf8'));child.stdin.write(',"swing_bridge_brightness_target":'+swingBridgeBrightnessTargetBytes.toString('utf8'));}
 if(heldBrightnessLow!==undefined){child.stdin.write(',"held_brightness_low":'+JSON.stringify(heldBrightnessLow));child.stdin.write(',"held_brightness_low_source":'+heldBrightnessLowBytes.toString('utf8'));}
 if(post2BrightnessRawLow!==undefined){child.stdin.write(',"post2_brightness_raw_low":'+JSON.stringify(post2BrightnessRawLow));child.stdin.write(',"post2_brightness_raw_low_source":'+post2BrightnessRawLowBytes.toString('utf8'));}
 if(instrumentalBrightnessHigh!==undefined){child.stdin.write(',"instrumental_brightness_high":'+JSON.stringify(instrumentalBrightnessHigh));child.stdin.write(',"instrumental_brightness_high_source":'+instrumentalBrightnessHighBytes.toString('utf8'));}
 if(chorus1Post1Brightness!==undefined){child.stdin.write(',"chorus1_post1_brightness":'+JSON.stringify(chorus1Post1Brightness));child.stdin.write(',"chorus1_post1_brightness_source":'+chorus1Post1BrightnessBytes.toString('utf8'));}
 if(chorus2BrightnessHigh!==undefined){child.stdin.write(',"chorus2_brightness_high":'+JSON.stringify(chorus2BrightnessHigh));child.stdin.write(',"chorus2_brightness_high_source":'+chorus2BrightnessHighBytes.toString('utf8'));}
 if(post2BrightnessChaos!==undefined){child.stdin.write(',"post2_brightness_chaos":'+JSON.stringify(post2BrightnessChaos));child.stdin.write(',"post2_brightness_chaos_source":'+post2BrightnessChaosBytes.toString('utf8'));}
 if(verseBrightnessEighth!==undefined){child.stdin.write(',"verse_brightness_eighth":'+JSON.stringify(verseBrightnessEighth));child.stdin.write(',"verse_brightness_eighth_source":'+verseBrightnessEighthBytes.toString('utf8'));}
 if(verseBrightnessLow!==undefined){child.stdin.write(',"verse_brightness_low":'+JSON.stringify(verseBrightnessLow));child.stdin.write(',"verse_brightness_low_source":'+verseBrightnessLowBytes.toString('utf8'));}
 if(finaleBrightnessDrives!==undefined){child.stdin.write(',"finale_brightness_drives":'+JSON.stringify(finaleBrightnessDrives));child.stdin.write(',"finale_brightness_drives_source":'+finaleBrightnessDrivesBytes.toString('utf8'));}
 if(post1SaturationCurve!==undefined){child.stdin.write(',"post1_saturation_curve":'+JSON.stringify(post1SaturationCurve));child.stdin.write(',"post1_saturation_curve_source":'+post1SaturationCurveBytes.toString('utf8'));}
 if(post2SaturationCurve!==undefined){child.stdin.write(',"post2_saturation_curve":'+JSON.stringify(post2SaturationCurve));child.stdin.write(',"post2_saturation_curve_source":'+post2SaturationCurveBytes.toString('utf8'));}
 if(swingSaturationCurve!==undefined){child.stdin.write(',"swing_saturation_curve":'+JSON.stringify(swingSaturationCurve));child.stdin.write(',"swing_saturation_curve_source":'+swingSaturationCurveBytes.toString('utf8'));}
 if(bridgeSaturationCurve!==undefined){child.stdin.write(',"bridge_saturation_curve":'+JSON.stringify(bridgeSaturationCurve));child.stdin.write(',"bridge_saturation_curve_source":'+bridgeSaturationCurveBytes.toString('utf8'));}
 if(middleSaturationCurve!==undefined){child.stdin.write(',"middle_saturation_curve":'+JSON.stringify(middleSaturationCurve));child.stdin.write(',"middle_saturation_curve_source":'+middleSaturationCurveBytes.toString('utf8'));}
 if(finaleSaturationCurve!==undefined){child.stdin.write(',"finale_saturation_curve":'+JSON.stringify(finaleSaturationCurve));child.stdin.write(',"finale_saturation_curve_source":'+finaleSaturationCurveBytes.toString('utf8'));}
 if(openingSaturationCurve!==undefined){child.stdin.write(',"opening_saturation_curve":'+JSON.stringify(openingSaturationCurve));child.stdin.write(',"opening_saturation_curve_source":'+openingSaturationCurveBytes.toString('utf8'));}
 if(humanHoldPhaseCurve!==undefined){child.stdin.write(',"human_hold_phase_curve":'+JSON.stringify(humanHoldPhaseCurve));child.stdin.write(',"human_hold_phase_curve_source":'+humanHoldPhaseCurveBytes.toString('utf8'));}
 if(bridgePhaseCurve!==undefined){child.stdin.write(',"bridge_phase_curve":'+JSON.stringify(bridgePhaseCurve));child.stdin.write(',"bridge_phase_curve_source":'+bridgePhaseCurveCurveBytes.toString('utf8'));}
 if(outroCenterCurve!==undefined){child.stdin.write(',"outro_center_curve":'+JSON.stringify(outroCenterCurve));child.stdin.write(',"outro_center_curve_source":'+outroCenterCurveBytes.toString('utf8'));}
 if(finaleCenterCurve!==undefined){child.stdin.write(',"finale_center_curve":'+JSON.stringify(finaleCenterCurve));child.stdin.write(',"finale_center_curve_source":'+finaleCenterCurveBytes.toString('utf8'));}
 if(bridgeCenterCurve!==undefined){child.stdin.write(',"bridge_center_curve":'+JSON.stringify(bridgeCenterCurve));child.stdin.write(',"bridge_center_curve_source":'+bridgeCenterCurveBytes.toString('utf8'));}
 if(openingCenterCurve!==undefined){child.stdin.write(',"opening_center_curve":'+JSON.stringify(openingCenterCurve));child.stdin.write(',"opening_center_curve_source":'+openingCenterCurveBytes.toString('utf8'));}
 if(pinchRotationCurve!==undefined){child.stdin.write(',"pinch_rotation_curve":'+JSON.stringify(pinchRotationCurve));child.stdin.write(',"pinch_rotation_curve_source":'+pinchRotationCurveBytes.toString('utf8'));}
 if(solo1ZoomCurve!==undefined){child.stdin.write(',"solo1_zoom_curve":'+JSON.stringify(solo1ZoomCurve));child.stdin.write(',"solo1_zoom_curve_source":'+solo1ZoomCurveBytes.toString('utf8'));}
  if(solo2ZoomCurve!==undefined){child.stdin.write(',"solo2_zoom_curve":'+JSON.stringify(solo2ZoomCurve));child.stdin.write(',"solo2_zoom_curve_source":'+solo2ZoomCurveBytes.toString('utf8'));}
  if(solo2RotationCurve!==undefined){child.stdin.write(',"solo2_rotation_curve":'+JSON.stringify(solo2RotationCurve));child.stdin.write(',"solo2_rotation_curve_source":'+solo2RotationCurveBytes.toString('utf8'));}
  if(finalePhaseCurve!==undefined){child.stdin.write(',"finale_phase_curve":'+JSON.stringify(finalePhaseCurve));child.stdin.write(',"finale_phase_curve_source":'+finalePhaseCurveBytes.toString('utf8'));}
  if(solo2PhaseCurve!==undefined){child.stdin.write(',"solo2_phase_curve":'+JSON.stringify(solo2PhaseCurve));child.stdin.write(',"solo2_phase_curve_source":'+solo2PhaseCurveBytes.toString('utf8'));}
  if(swingSeedCurve!==undefined){child.stdin.write(',"swing_seed_curve":'+JSON.stringify(swingSeedCurve));child.stdin.write(',"swing_seed_curve_source":'+swingSeedCurveBytes.toString('utf8'));}
  if(swingTame!==undefined){child.stdin.write(',"swing_tame":'+JSON.stringify(swingTame));child.stdin.write(',"swing_tame_source":'+swingTameBytes.toString('utf8'));}
  if(solo2Rotation!==undefined)child.stdin.write(',"solo2_rotation":'+JSON.stringify(solo2Rotation));
  if(solo2Zoom!==undefined)child.stdin.write(',"solo2_zoom":'+JSON.stringify(solo2Zoom));
  if(swingRotation!==undefined)child.stdin.write(',"swing_rotation":'+JSON.stringify(swingRotation));
  if(swingZoom!==undefined)child.stdin.write(',"swing_zoom":'+JSON.stringify(swingZoom));
  if(swingCenter!==undefined)child.stdin.write(',"swing_center":'+JSON.stringify(swingCenter));
  if(introZoom!==undefined)child.stdin.write(',"intro_zoom":'+JSON.stringify(introZoom));
  if(humanPhase!==undefined)child.stdin.write(',"human_phase":'+JSON.stringify(humanPhase));
  if(paletteMode!==undefined)child.stdin.write(',"palette_mode":'+JSON.stringify(paletteMode));
  if(gradientWidth!==undefined)child.stdin.write(',"gradient_width":'+JSON.stringify(gradientWidth));
  if(versePalette!==undefined){child.stdin.write(',"verse_palette":'+JSON.stringify(versePalette));child.stdin.write(',"verse_palette_source":'+versePaletteBytes.toString('utf8'));}
  if(post2Arc!==undefined){child.stdin.write(',"post2_arc":'+JSON.stringify(post2Arc));child.stdin.write(',"post2_arc_source":'+post2ArcBytes.toString('utf8'));}
  if(post2Join!==undefined){child.stdin.write(',"post2_join":'+JSON.stringify(post2Join));child.stdin.write(',"post2_join_source":'+post2JoinBytes.toString('utf8'));}
  if(post2Radius!==undefined){child.stdin.write(',"post2_radius":'+JSON.stringify(post2Radius));if(post2Join===undefined)child.stdin.write(',"post2_join_source":'+post2JoinBytes.toString('utf8'));if(post2Arc===undefined)child.stdin.write(',"post2_arc_source":'+post2ArcBytes.toString('utf8'));}
  if(post2Reactive!==undefined){child.stdin.write(',"post2_reactive":'+JSON.stringify(post2Reactive));child.stdin.write(',"post2_reactive_source":'+post2ReactiveBytes.toString('utf8'));if(post2Join===undefined&&post2Radius===undefined)child.stdin.write(',"post2_join_source":'+post2JoinBytes.toString('utf8'));if(post2Arc===undefined&&post2Radius===undefined)child.stdin.write(',"post2_arc_source":'+post2ArcBytes.toString('utf8'));}
  if(solo1Gains!==undefined){child.stdin.write(',"solo1_gains":'+JSON.stringify(solo1Gains));child.stdin.write(',"solo1_gains_source":'+solo1GainsBytes.toString('utf8'));}
  if(solo2Gains!==undefined){child.stdin.write(',"solo2_gains":'+JSON.stringify(solo2Gains));child.stdin.write(',"solo2_joint_source":'+solo2JointBytes.toString('utf8'));}
  if(finalePhaseSweep!==undefined)child.stdin.write(',"finale_phase_sweep":'+JSON.stringify(finalePhaseSweep));
  if(solo2PhaseCycles!==undefined){child.stdin.write(',"solo2_phase_cycles":'+JSON.stringify(solo2PhaseCycles));child.stdin.write(',"solo2_phase_response":'+JSON.stringify(solo2PhaseEvidence.unit_response));}
  if(outroZoomKick!==undefined){child.stdin.write(',"outro_zoom_kick":'+JSON.stringify(outroZoomKick));child.stdin.write(',"outro_zoom_kick_trace":'+outroZoomKickBytes.toString('utf8'));}
  if(outroSeedGains!==undefined){child.stdin.write(',"outro_seed_gains":'+JSON.stringify(outroSeedGains));child.stdin.write(',"outro_seed_source":'+outroSeedBytes.toString('utf8'));}
  if(post1OrbitGain!==undefined){child.stdin.write(',"post1_orbit_gain":'+JSON.stringify(post1OrbitGain));child.stdin.write(',"post1_orbit_source":'+post1GainBytes.toString('utf8'));child.stdin.write(',"post1_entry_source":'+post1EntryBytes.toString('utf8'));}
  if(introAngle!==undefined){child.stdin.write(',"intro_angle":'+JSON.stringify(introAngle));child.stdin.write(',"intro_orbit_source":'+introOrbitBytes.toString('utf8'));child.stdin.write(',"intro_swell_source":'+introSwellBytes.toString('utf8'));}
  if(introSeedRadial!==undefined){child.stdin.write(',"intro_seed_radial":'+JSON.stringify(introSeedRadial));child.stdin.write(',"intro_seed_radial_source":'+introSeedRadialBytes.toString('utf8'));}
  if(pitstopGains!==undefined){child.stdin.write(',"pitstop_gains":'+JSON.stringify(pitstopGains));child.stdin.write(',"pitstop_source":'+pitstopBytes.toString('utf8'));}
  if(pinchPhaseMid!==undefined){child.stdin.write(',"pinch_phase_mid":'+JSON.stringify(pinchPhaseMid));child.stdin.write(',"pinch_phase_mid_source":'+pinchPhaseMidBytes.toString('utf8'));}
  if(chorus2Radial!==undefined){child.stdin.write(',"chorus2_radial":'+JSON.stringify(chorus2Radial));child.stdin.write(',"chorus2_radial_source":'+chorus2RadialBytes.toString('utf8'));}
  if(pinchSeedHigh!==undefined){child.stdin.write(',"pinch_seed_high":'+JSON.stringify(pinchSeedHigh));child.stdin.write(',"pinch_seed_high_source":'+outroSeedBytes.toString('utf8'));}
  if(outroPhaseGains!==undefined){child.stdin.write(',"outro_phase_gains":'+JSON.stringify(outroPhaseGains));child.stdin.write(',"outro_phase_source":'+pinchPhaseMidBytes.toString('utf8'));}
  if(bridgeSixSeed!==undefined)child.stdin.write(',"bridge_six_seed":'+JSON.stringify(bridgeSixSeed));
  if(bridgeLowSeed!==undefined){child.stdin.write(',"bridge_low_seed":'+JSON.stringify(bridgeLowSeed));child.stdin.write(',"bridge_low_source":'+bridgeLowBytes.toString('utf8'));}
  if(bridgeThumpSeed!==undefined){child.stdin.write(',"bridge_thump_seed":'+JSON.stringify(bridgeThumpSeed));child.stdin.write(',"bridge_thump_source":'+bridgeThumpBytes.toString('utf8'));}
  if(bridgeAnchor!==undefined)child.stdin.write(',"bridge_anchor":'+JSON.stringify(bridgeAnchor));
  if(swingStart!==undefined)child.stdin.write(',"swing_start":'+JSON.stringify(swingStart));
  if(pinchHeldDrift!==undefined){child.stdin.write(',"pinch_held_drift":'+JSON.stringify(pinchHeldDrift));child.stdin.write(',"pinch_held_drift_source":'+pinchHeldDriftBytes.toString('utf8'));}
  if(outroDestination!==undefined)child.stdin.write(',"outro_destination":'+JSON.stringify(outroDestination));
  if(chorusSweeps!==undefined)child.stdin.write(',"chorus_sweeps":'+JSON.stringify(chorusSweeps));
  if(humanRunaway!==undefined){child.stdin.write(',"human_runaway":'+JSON.stringify(humanRunaway));child.stdin.write(',"human_runaway_source":'+humanRunawayBytes.toString('utf8'));}
  if(chorus2HandoffZoom!==undefined){child.stdin.write(',"chorus2_handoff_zoom":'+JSON.stringify(chorus2HandoffZoom));if(chorus2ZoomSourceBytes)child.stdin.write(',"chorus2_zoom_source":'+chorus2ZoomSourceBytes.toString('utf8'));}
  if(finaleCameraAdvance!==undefined){child.stdin.write(',"finale_camera_advance":'+JSON.stringify(finaleCameraAdvance));child.stdin.write(',"finale_camera_warp_source":'+finaleCameraWarpBytes.toString('utf8'));}
  if(outroRollTiming!==undefined)child.stdin.write(',"outro_roll_timing":'+JSON.stringify(outroRollTiming));
  if(outroPullback!==undefined)child.stdin.write(',"outro_pullback":'+JSON.stringify(outroPullback));
  if(finaleKick!==undefined){child.stdin.write(',"finale_kick":'+JSON.stringify(finaleKick));child.stdin.write(',"finale_kick_source":'+finaleKickBytes.toString('utf8'));if(finaleCameraAdvance===undefined)child.stdin.write(',"finale_camera_warp_source":'+finaleCameraWarpBytes.toString('utf8'));}
  if(pre2GuitarZoom!==undefined){child.stdin.write(',"pre2_guitar_zoom":'+JSON.stringify(pre2GuitarZoom));child.stdin.write(',"pre2_guitar_zoom_source":'+pre2GuitarZoomBytes.toString('utf8'));}
  if(chorus2KickZoom!==undefined){child.stdin.write(',"chorus2_kick_zoom":'+JSON.stringify(chorus2KickZoom));child.stdin.write(',"chorus2_kick_pre_source":'+pre2GuitarZoomBytes.toString('utf8'));if(chorus2HandoffZoom===undefined)child.stdin.write(',"chorus2_zoom_source":'+chorus2ZoomSourceBytes.toString('utf8'));}
  if(instrumentalZoom!==undefined){child.stdin.write(',"instrumental_zoom":'+JSON.stringify(instrumentalZoom));child.stdin.write(',"instrumental_zoom_source":'+instrumentalZoomBytes.toString('utf8'));}
  if(chorus1KickZoom!==undefined){child.stdin.write(',"chorus1_kick_zoom":'+JSON.stringify(chorus1KickZoom));child.stdin.write(',"chorus1_kick_zoom_source":'+chorus1KickZoomBytes.toString('utf8'));}
  if(chorus1LeadinKick!==undefined){child.stdin.write(',"chorus1_leadin_kick":'+JSON.stringify(chorus1LeadinKick));child.stdin.write(',"chorus1_leadin_kick_source":'+chorus1LeadinKickBytes.toString('utf8'));}
  if(verse1Cyan!==undefined){child.stdin.write(',"verse1_cyan":'+JSON.stringify(verse1Cyan));child.stdin.write(',"verse1_cyan_source":'+verse1CyanBytes.toString('utf8'));}
  if(verse1Magenta!==undefined){child.stdin.write(',"verse1_magenta":'+JSON.stringify(verse1Magenta));child.stdin.write(',"verse1_magenta_source":'+verse1MagentaBytes.toString('utf8'));}
  if(verse1Wander!==undefined){child.stdin.write(',"verse1_wander":'+JSON.stringify(verse1Wander));child.stdin.write(',"verse1_wander_source":'+verse1WanderBytes.toString('utf8'));}
  if(verse1Articulation!==undefined){child.stdin.write(',"verse1_articulation":'+JSON.stringify(verse1Articulation));child.stdin.write(',"verse1_articulation_source":'+verse1ArticulationBytes.toString('utf8'));}
  if(verse1Rest!==undefined){child.stdin.write(',"verse1_rest":'+JSON.stringify(verse1Rest));child.stdin.write(',"verse1_rest_source":'+verse1RestBytes.toString('utf8'));}
  if(verse1Rest!==undefined&&verse2RestCompositionValid)child.stdin.write(',"verse2_rest_composition_verified":true');
  if(replays)child.stdin.write(',"verse2_replays":'+JSON.stringify(replays));
  if(chorus1Gains!==undefined)child.stdin.write(',"chorus1_gains":'+JSON.stringify(chorus1Gains));
  if(chorus1Timeline!==undefined)child.stdin.write(',"chorus1_timeline":'+JSON.stringify(chorus1Timeline));
  if(routingDocument!==undefined)child.stdin.write(',"routing_document":'+JSON.stringify(routingDocument));
  if(saturationBase!==undefined)child.stdin.write(',"saturation_base":'+JSON.stringify(saturationBase));
  if(humanHue!==undefined)child.stdin.write(',"human_hue":'+JSON.stringify(humanHue));
  if(chorus1Gains!==undefined||chorus1Timeline!==undefined)child.stdin.write(',"chorus1_source_trace":'+chorus1TraceBytes.toString('utf8'));
  child.stdin.write(',"score":');
  child.stdin.write(referenceBytes);
  child.stdin.write(',"bands":');
  child.stdin.write(JSON.stringify(bandText));
  if(changedBridge)child.stdin.write(',"bridge_trace":'+bridgeTraceBytes.toString('utf8'));
    if(changedSaw)child.stdin.write(',"sawtooth_trace":'+sawtoothTraceBytes.toString('utf8'));
    if(trackingAvailable)child.stdin.write(',"tracking_trace":'+trackingTraceBytes.toString('utf8'));
  if(retuned)child.stdin.write(',"retuned_bands":'+retuned.json+',"sample_rate":'+retuned.sampleRate);
  child.stdin.end('}');
  return;
}
if(url==='/rehearsal'||url==='/trajectory-rehearsal'){
  let page=rehearsalBytes.toString('utf8');
  if(versePaletteBytes){
    const importMarker="import initEchoWasm, {rehearsal_echo_key_rgba,rehearsal_echo_tap}";
    const paletteMarker="if(timing){setVersePalette(t,timing);canvas.style.filter='url(#verse-palette)';}";
    if(page.split(importMarker).length!==2||page.split(paletteMarker).length!==2)throw Error('Verse palette adapter marker mismatch');
    page=page.replace(importMarker,"import * as versePaletteWasm from '/src/wasm/orbit_synth_wasm.js';\n"+importMarker);
    page=page.replace(paletteMarker,"if(timing){const overrides=score.presentation?.verse_palette;const override=label==='Verse 1'?overrides?.verse1:overrides?.verse2;if(override){if(typeof versePaletteWasm.rehearsal_verse_palette!=='function')throw Error('Verse palette edits require rebuilding the rehearsal WASM package.');const values=versePaletteWasm.rehearsal_verse_palette(label==='Verse 1'?1:2,t,override);for(const [channel,node] of verseChannels.entries())node.setAttribute('tableValues',Array.from(values.slice(channel*4,channel*4+4),x=>x.toFixed(4)).join(' '));}else setVersePalette(t,timing);canvas.style.filter='url(#verse-palette)';}");
    const hueMarker="params.colorHue+=(.50*humanPhaseIn-.40*smoothHuman((t-398.9)/1.65))*humanPhaseOut;";
    if(page.split(hueMarker).length!==2)throw Error('Human hue adapter marker mismatch');
    page=page.replace(hueMarker,"const humanHue=score.presentation?.human_hue;if(humanHue){if(typeof versePaletteWasm.rehearsal_human_hue!=='function')throw Error('Human hue edits require rebuilding the rehearsal WASM package.');params.colorHue+=versePaletteWasm.rehearsal_human_hue(t,humanHue.blue,humanHue.orange);}else "+hueMarker);
  }
  if(gradientWidthEvidence){
    const marker='renderer.NCYCLE_DEFAULT=paletteCycleAt(t);';
    if(page.split(marker).length!==2)throw Error('Rehearsal gradient adapter marker mismatch');
    page=page.replace(marker,marker+`\nconst widthStream=score.presentation?.gradient_width;\nif(widthStream){const index=Math.round((t-widthStream.start_seconds)*widthStream.sample_rate_hz);if(index>=0&&index<widthStream.values.length)renderer.NCYCLE_DEFAULT=widthStream.values[index];}`);
  }
  if(url==='/trajectory-rehearsal')page=trajectoryRehearsalPage(page);
  res.setHeader('Content-Type','text/html; charset=utf-8');return res.end(page);
}
if(url==='/api/shader/julia.frag'){
const [shader,background]=await Promise.all([readFile(shaderPath,'utf8'),readFile(backgroundShader,'utf8')]);
const main='vec3 shadePixel(vec2 fragCoord) {';
const shading='return clamp(base, 0.0, 1.0);';
if(![main,shading].every(marker=>shader.includes(marker)))throw Error('Julia shader no longer matches the rehearsal extension');
const source=shader.replace(main,`${background}\n${main}`)
  .replace(shading,`if (u_rehearsalBackground > 0.0) {
    float exterior = smoothstep(0.0025, 0.035, dem / diag);
    if (exterior > 0.0) {
      vec3 texture = rehearsalBackground(z0, u_juliaSeed);
      base = mix(base, texture, exterior * u_rehearsalBackground * 0.76);
    }
  }
  ${shading}`);
res.setHeader('Content-Type','text/plain');
return res.end(source);
}
    if(Object.hasOwn(files,url)){
      const [type,path]=files[url];
      res.setHeader('Content-Type',type);
      return res.end(await readFile(path));
    }
    if(url!=='/__studio.mp3') return next();
    const range=req.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
    const start=range?Number(range[1]):0;
    const end=range?.[2]?Math.min(size-1,Number(range[2])):size-1;
    if(start>end||start>=size){res.writeHead(416,{'Content-Range':'bytes */'+size});return res.end();}
    res.setHeader('Content-Type','audio/mpeg');
    res.setHeader('Accept-Ranges','bytes');
    res.setHeader('Content-Length',end-start+1);
    if(range){res.statusCode=206;res.setHeader('Content-Range',`bytes ${start}-${end}/${size}`);}
    if(req.method==='HEAD')return res.end();
    return res.end(audioBytes.subarray(start,end+1));
  } catch(error){next(error);}
});
await server.listen();
console.log(`http://127.0.0.1:${port}/rehearsal`);
