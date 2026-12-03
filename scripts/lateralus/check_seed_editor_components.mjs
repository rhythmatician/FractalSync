import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3192';
const [{artifacts},reference,html]=await Promise.all([
  fetch(base+'/__seed-components.json').then(r=>r.json()),
  fetch(base+'/__rehearsal.json').then(r=>r.json()),
  readFile(new URL('./editor.html',import.meta.url),'utf8')
]);
const start=html.indexOf('function seedOrdered('),end=html.indexOf('\nfunction seedColor',start);
assert.ok(start>=0&&end>start);
const ordered=Function(html.slice(start,end)+';return seedOrdered')();
for(const part of artifacts){
  for(const axis of ['re','im']){
    const terms=part.signals.filter(s=>s.id.endsWith('_'+axis));
    if(!terms.length)continue;
    const displayed=ordered(part,axis);
    assert.deepEqual(new Set(displayed.map(s=>s.id)),new Set(terms.map(s=>s.id)),`missing chart terms at ${part.start_seconds} ${axis}`);
    for(let i=0;i<terms[0].values.length;i++){
      const frame=Math.round(part.start_seconds*reference.fps)+i;
      const sum=displayed.reduce((x,s)=>x+s.values[i],0);
      assert.ok(Math.abs(sum-reference.frames[frame][axis==='re'?0:1])<1e-10,`sum at frame ${frame}`);
    }
  }
}
const browser=await chromium.launch({headless:true});
try{
  const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(base+'/choreography');await page.waitForSelector('td[data-scene="13"][data-row="4"]');
  const title=await page.locator('td[data-scene="13"][data-row="4"]').getAttribute('title');
  assert.ok(title.includes('Bridge')||title.includes('bridge'));
  assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('All displayed seed components sum to the approved score; browser loaded without errors.');
