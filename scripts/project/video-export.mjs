import {readFile, rm} from 'node:fs/promises';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {safeAssetPath} from './project-files.mjs';

// Offline presentation adapter: sample times and all evaluated values come from
// the Rust performance export. This invokes the same browser renderer as preview.
export async function exportVideo({performance,output,project,root,origin,fps,width,height}) {
  if (![width,height,fps].every(Number.isInteger) || width<64 || height<64 || width>1920 || height>1080 || width%2 || height%2 || fps<1 || fps>60) throw Error('Video supports even dimensions from 64×64 to 1920×1080 and 1–60 fps.');
  if (!origin) throw Error('Video export needs a running local project workspace.');
  const {chromium}=await import('../../frontend/node_modules/playwright/index.mjs');
  const data=JSON.parse(await readFile(performance,'utf8'));
  const audioIds=[...new Set(project.source_bindings.filter(b=>b.provider.kind==='audio_rms').map(b=>b.provider.asset_id))];
  if (audioIds.length>1) throw Error('Video export currently supports one audio recording. Export the performance data for projects using several recordings.');
  const audioAsset=project.assets.find(a=>a.id===(audioIds[0] || project.workspace?.audio_asset_id));
  const audioPath=audioAsset?await safeAssetPath(root,audioAsset):null;
  const browser=await chromium.launch({headless:true,executablePath:process.env.PLAYWRIGHT_EXECUTABLE_PATH,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  let encoder;
  try {
    const page=await browser.newPage({viewport:{width:Math.max(width,800),height:Math.max(height,600)},deviceScaleFactor:1});
    await page.goto(`${origin}/?export=1`,{waitUntil:'networkidle'});
    await page.waitForFunction(()=>typeof window.projectRenderFrame==='function' && window.projectCanvas);
    const args=['-v','error','-nostdin','-y','-f','image2pipe','-vcodec','png','-framerate',String(fps),'-i','pipe:0'];
    if (audioPath) args.push('-i',audioPath,'-map','0:v:0','-map','1:a:0','-c:a','aac','-af','apad');
    args.push('-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-t',String(project.duration_seconds),'-movflags','+faststart',output);
    encoder=spawn('ffmpeg',args,{stdio:['pipe','ignore','pipe']});
    let stderr=''; encoder.stderr.on('data',chunk=>{stderr=(stderr+chunk).slice(-8192);});
    const finished=new Promise((resolve,reject)=>{encoder.on('error',reject);encoder.on('exit',code=>code===0?resolve():reject(Error(`Video encoding failed: ${stderr || code}`)));});
    // Attach a rejection handler immediately; render failures still await/stop it.
    finished.catch(()=>{});
    encoder.stdin.on('error',()=>{});
    for (const frame of data.frames) {
      await page.evaluate(async ({frame,project,width,height})=>{await window.projectRenderFrame(frame,project,{width,height});},{frame,project,width,height});
      // Read the drawing buffer itself. A DOM screenshot uses CSS dimensions
      // and can include editor overlays instead of the requested video frame.
      const encoded=await page.evaluate(()=>window.projectCanvas.toDataURL('image/png').split(',')[1]);
      const pixels=Buffer.from(encoded,'base64');
      if (!encoder.stdin.write(pixels)) await Promise.race([once(encoder.stdin,'drain'),finished.then(()=>{throw Error('Encoder exited before all frames were sent.');})]);
    }
    encoder.stdin.end(); await finished;
  } catch (error) { encoder?.kill(); await rm(output,{force:true}); throw error; }
  finally { await browser.close(); }
}
