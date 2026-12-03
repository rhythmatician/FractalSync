// Actual Chromium + canonical JuliaRenderer + compiled WASM. Synthetic score;
// no audio recording required. Images are evidence, not a perceptual metric.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
const root=process.argv[2]??'http://127.0.0.1:3191/performance';
const out=process.argv[3]??'tmp/performance-render';
await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try{
  const page=await browser.newPage({viewport:{width:800,height:900}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(root);
  await page.waitForFunction(()=>document.querySelector('#status').value.startsWith('performance/1'),{},{timeout:60000});
  const frames=[];
  for(const t of [0,0.5,1,2,3,4,2]){
    await page.locator('#time').fill(String(t));
    await page.locator('#preview').click();
    await page.waitForFunction(t=>document.querySelector('#status').value.includes('t='+t.toFixed(3)),t);
    const png=await page.locator('canvas').screenshot();
    await writeFile(out+'/frame-'+frames.length+'.png',png);
    const pixels=await page.evaluate(async bytes=>{
      const image=await createImageBitmap(new Blob([new Uint8Array(bytes)],{type:'image/png'}));
      const canvas=document.createElement('canvas');canvas.width=canvas.height=64;
      const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0,64,64);image.close();
      return Array.from(ctx.getImageData(0,0,64,64).data);
    },Array.from(png));
    frames.push({time:t,pixels});
  }
  const difference=(a,b)=>a.reduce((sum,x,i)=>sum+(i%4===3?0:Math.abs(x-b[i])),0)/(64*64*3*255);
  const colors=new Set();
  for(let i=0;i<frames[0].pixels.length;i+=4)colors.add(frames[0].pixels.slice(i,i+3).join(','));
  assert(colors.size>1,'Initial renderer output is uniform');
  const changes=frames.slice(1).map((f,i)=>difference(f.pixels,frames[i].pixels));
  assert(changes.slice(0,5).some(d=>d>0.001),'Moving performance produced no measurable image change');
  const repeated=difference(frames[3].pixels,frames[6].pixels);
  assert(repeated<0.001,'Random-access replay changed the same-time rendered image');
  await page.locator('#score').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('{"version":"invalid"}')});
  await page.waitForFunction(()=>document.querySelector('#status').value.startsWith('Score not loaded:'));
  await page.locator('#preview').click();
  await page.waitForFunction(()=>document.querySelector('#status').value.startsWith('performance/1'));
  await page.goto(new URL('/performance-live',root).href);
  await page.waitForFunction(()=>document.querySelector('#status').value==='Ready',{},{timeout:60000});
  await page.locator('input[name=cRe]').fill('-10');
  await page.locator('input[name=duration]').fill('0.5');
  await page.locator('#retarget').click();
  await page.waitForFunction(()=>document.querySelector('#status').value==='Target accepted');
  await page.waitForFunction(()=>document.querySelector('#pose').value.includes('c = -10.00000'),{},{timeout:30000});
  await page.locator('canvas').screenshot({path:out+'/live-target.png'});
  assert.deepEqual(errors,[]);
  const report={times:frames.map(f=>f.time),successiveRgbMeanAbsoluteChanges:changes,repeatedTimeRgbMeanAbsoluteChange:repeated,renderer:'canonical JuliaRenderer / Chromium / compiled WASM',scope:'synthetic paused audition, not real audio timing or Lateralus quality'};
  await writeFile(out+'/report.json',JSON.stringify(report,null,2));
  console.log(JSON.stringify(report));
}finally{await browser.close();}
