import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3192';
const [spline,reference]=await Promise.all([fetch(base+'/__swing-zoom-spline.json').then(r=>{assert.ok(r.ok);return r.json()}),fetch(base+'/__rehearsal.json').then(r=>r.json())]);
let error=0;
for(let i=0;i<spline.frame_count;i++){
  const frame=spline.first_frame+i,time=frame/spline.fps,u=(time-spline.start_seconds)/(spline.end_seconds-spline.start_seconds),v=spline.bernstein_coefficients_log_zoom.slice();
  for(let n=v.length-1;n>0;n--)for(let j=0;j<n;j++)v[j]=v[j]*(1-u)+v[j+1]*u;
  error=Math.max(error,Math.abs(Math.exp(v[0])-reference.frames[frame][4]));
}
assert.ok(error<1e-12,`spline score error ${error}`);
const browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/choreography');await page.waitForSelector('td[data-row="0"][data-scene="18"]');
 for(const scene of [17,18])assert.match(await page.locator(`td[data-row="0"][data-scene="${scene}"]`).getAttribute('title'),/Read-only recovered Swing zoom/);
 assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log(`Swing spline: ${spline.frame_count} original frames, maximum zoom error ${error}; both timeline cells read-only.`);
