import {readFile, writeFile, mkdir, rename, rm} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {dirname, resolve, join} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';
import {once} from 'node:events';

// Offline experiment packaging only. Geometry, timing, and parameter evaluation
// must already have been exported by the native Rust project process.
const root=resolve(dirname(fileURLToPath(import.meta.url)),'../..');
const sha256=text=>createHash('sha256').update(text).digest('hex');
const stable=value=>JSON.stringify(value,(_,item)=>item && typeof item==='object' && !Array.isArray(item)
  ? Object.fromEntries(Object.keys(item).sort().map(key=>[key,item[key]])) : item);
const escapeScript=value=>JSON.stringify(value).replaceAll('<','\\u003c').replaceAll('\u2028','\\u2028').replaceAll('\u2029','\\u2029');

function geometry(project) {
  const path=project?.instrument?.scale_twist_path ?? project?.instrument?.c_path;
  if (!path?.geometry) throw Error('A native authored Map path is required for each audition.');
  return path.geometry;
}

function choreography(project) {
  const copy=structuredClone(project);
  delete copy.id; delete copy.title; delete copy.workspace;
  delete geometry(copy).sensitivity_metric;
  return copy;
}

function presentation(frame) {
  const parameters={...frame.parameters};
  delete parameters['julia.seed_real']; delete parameters['julia.seed_imag'];
  return {parameters,camera_center:frame.camera_tracking?.center ?? null};
}

export function validatePair(shore,sensitivity) {
  for (const [name,data] of [['Shore',shore],['Sensitivity',sensitivity]]) {
    if (data.format!=='fractalsync-performance' || data.version!==1 || !Array.isArray(data.frames) || !data.frames.length)
      throw Error(`${name}: expected a nonempty native fractalsync-performance/1 export.`);
    if (!Number.isInteger(data.fps) || data.fps<1 || data.fps>120) throw Error(`${name}: invalid export fps.`);
    if (!Number.isFinite(data.project?.duration_seconds) || data.project.duration_seconds<=0) throw Error(`${name}: invalid project duration.`);
    if (data.frames.length!==Math.ceil(data.project.duration_seconds*data.fps)) throw Error(`${name}: the frame count does not cover the native project duration.`);
  }
  if (geometry(shore.project).sensitivity_metric) throw Error('The Shore input must use its original metric.');
  const selected=geometry(sensitivity.project).sensitivity_metric;
  if (selected?.provider_version!=='experimental-quartic-response-field/1;conformal' || selected.policy!=='operational_continuation')
    throw Error('The Sensitivity input must select the quartic operational-continuation metric.');
  if (!Number.isFinite(selected.epsilon) || selected.epsilon<=0) throw Error('The sensitivity metric must use a finite positive epsilon.');
  if (shore.fps!==sensitivity.fps || shore.frames.length!==sensitivity.frames.length)
    throw Error('Both exports must use the same frame rate and frame count.');
  if (stable(choreography(shore.project))!==stable(choreography(sensitivity.project)))
    throw Error('The authored projects differ beyond the selected metric and top-level metadata.');
  let maxSeparation=0,focusFrame=0;
  for (let index=0;index<shore.frames.length;index++) {
    const a=shore.frames[index],b=sensitivity.frames[index],expected=index/shore.fps;
    if (a.time_seconds!==b.time_seconds || Math.abs(a.time_seconds-expected)>1e-9)
      throw Error(`Frame ${index}: sample clocks do not match the native export timebase.`);
    if (stable(presentation(a))!==stable(presentation(b)))
      throw Error(`Frame ${index}: camera, palette, brightness, or other presentation values differ.`);
    const coordinates=[a.parameters?.['julia.seed_real'],a.parameters?.['julia.seed_imag'],b.parameters?.['julia.seed_real'],b.parameters?.['julia.seed_imag']];
    if (!coordinates.every(Number.isFinite)) throw Error(`Frame ${index}: invalid Julia coordinates.`);
    const distance=Math.hypot(coordinates[0]-coordinates[2],coordinates[1]-coordinates[3]);
    if (distance>maxSeparation) {maxSeparation=distance;focusFrame=index;}
  }
  return {frame_count:shore.frames.length,fps:shore.fps,duration_seconds:shore.project.duration_seconds,
    max_parameter_separation:maxSeparation,focus_frame:focusFrame,focus_time_seconds:shore.frames[focusFrame].time_seconds,
    sensitivity_metric:selected,shore_geometry:geometry(shore.project)};
}

export async function buildAudition({shorePath,sensitivityPath,output,title='One choreography, two metrics',note='',width=1280,height=720,sourceCommit=''}) {
  if (![width,height].every(Number.isInteger) || width<640 || height<480 || width>3840 || height>2160 || width%2 || height%2)
    throw Error('Use even composite dimensions between 640×480 and 3840×2160.');
  const [shoreText,sensitivityText,renderer,shader,template]=await Promise.all([
    readFile(shorePath,'utf8'),readFile(sensitivityPath,'utf8'),readFile(join(root,'scripts/project/render.mjs'),'utf8'),
    readFile(join(root,'shared/shaders/julia.frag'),'utf8'),readFile(join(root,'scripts/project/metric-audition.html'),'utf8')]);
  const shore=JSON.parse(shoreText),sensitivity=JSON.parse(sensitivityText),audit=validatePair(shore,sensitivity);
  if (renderer.split("fetch('/shader')").length!==2) throw Error('The canonical renderer shader-loading adapter changed; review the offline adapter.');
  const payload={shore,sensitivity,renderer,shader,title,note,width,height,audit:{...audit,source_commit:sourceCommit,
    shore_export_sha256:sha256(shoreText),sensitivity_export_sha256:sha256(sensitivityText),
    renderer_sha256:sha256(renderer),shader_sha256:sha256(shader)}};
  if (template.split('__AUDITION_PAYLOAD__').length!==2) throw Error('Invalid audition template.');
  const html=template.replace('__AUDITION_PAYLOAD__',escapeScript(payload));
  await mkdir(dirname(resolve(output)),{recursive:true});
  await writeFile(output,html);
  return audit;
}

async function loadPlaywright() {
  const locations=[join(root,'frontend/node_modules/playwright/index.mjs')];
  if (process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES) locations.push(join(process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES,'playwright/index.mjs'));
  for (const location of locations) {
    try {return await import(pathToFileURL(location).href);} catch(error) {if (error.code!=='ERR_MODULE_NOT_FOUND') throw error;}
  }
  throw Error('Video capture requires Playwright. Install the frontend dependencies first.');
}

export async function captureVideo({html,output,width,height,fps,frameCount}) {
  const {chromium}=await loadPlaywright();
  const browser=await chromium.launch({headless:true,executablePath:process.env.PLAYWRIGHT_EXECUTABLE_PATH,
    args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  const temporary=`${resolve(output)}.partial.mp4`;
  let encoder;
  try {
    const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
    const pageErrors=[];page.on('pageerror',error=>pageErrors.push(error.message));
    await page.goto(pathToFileURL(resolve(html)).href,{waitUntil:'load'});
    await page.waitForFunction(()=>window.metricAudition?.ready || window.metricAuditionError,{timeout:60000});
    const initializationError=await page.evaluate(()=>window.metricAuditionError);
    if (initializationError || pageErrors.length) throw Error(initializationError || pageErrors.join('\n'));
    await mkdir(dirname(resolve(output)),{recursive:true});
    encoder=spawn('ffmpeg',['-v','error','-nostdin','-y','-f','image2pipe','-vcodec','png','-framerate',String(fps),'-i','pipe:0',
      '-an','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',temporary],{stdio:['pipe','ignore','pipe']});
    let stderr='';encoder.stderr.on('data',chunk=>{stderr=(stderr+chunk).slice(-8192);});encoder.stdin.on('error',()=>{});
    const finished=new Promise((resolve,reject)=>{encoder.on('error',reject);encoder.on('exit',code=>code===0?resolve():reject(Error(`Video encoding failed: ${stderr || code}`)));});
    finished.catch(()=>{});
    for(let index=0;index<frameCount;index++) {
      const encoded=await page.evaluate(index=>window.metricAudition.capture(index),index);
      if (!encoder.stdin.write(Buffer.from(encoded,'base64')))
        await Promise.race([once(encoder.stdin,'drain'),finished.then(()=>{throw Error('Encoder exited before all frames were sent.');})]);
      if (index%Math.max(1,Math.round(fps))===0) console.log(`Rendered ${index}/${frameCount} frames`);
    }
    encoder.stdin.end();await finished;
    if (pageErrors.length) throw Error(pageErrors.join('\n'));
    await rename(temporary,resolve(output));
  } catch(error) {encoder?.kill();await rm(temporary,{force:true});throw error;}
  finally {await browser.close();}
}

async function main() {
  const args=process.argv.slice(2),options={};
  const known=new Set(['shore','sensitivity','output','video','width','height','title','note','source-commit']);
  for(let i=0;i<args.length;i+=2) {
    const key=args[i]?.replace(/^--/,'');
    if (!args[i]?.startsWith('--') || !known.has(key) || args[i+1]===undefined) throw Error(`Unknown or incomplete option ${args[i]}.`);
    options[key]=args[i+1];
  }
  if (!options.shore || !options.sensitivity || !options.output)
    throw Error('Usage: node scripts/project/metric-audition.mjs --shore FILE --sensitivity FILE --output HTML [--video MP4] [--width 1280 --height 720] [--title TEXT] [--note TEXT] [--source-commit SHA]');
  const width=Number(options.width ?? 1280),height=Number(options.height ?? 720);
  const inputPaths=[resolve(options.shore),resolve(options.sensitivity)];
  if (inputPaths.includes(resolve(options.output)) || (options.video && (inputPaths.includes(resolve(options.video)) || resolve(options.video)===resolve(options.output))))
    throw Error('Output files must be different from the source exports and each other.');
  const audit=await buildAudition({shorePath:options.shore,sensitivityPath:options.sensitivity,output:options.output,
    width,height,title:options.title,note:options.note,sourceCommit:options['source-commit']});
  console.log(JSON.stringify({html:resolve(options.output),...audit}));
  if(options.video) {
    await captureVideo({html:options.output,output:options.video,width,height,fps:audit.fps,frameCount:audit.frame_count});
    console.log(JSON.stringify({video:resolve(options.video)}));
  }
}

if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url))
  main().catch(error=>{console.error(error.message);process.exitCode=1;});
