import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3192';
const browser=await chromium.launch({headless:true});
try{
  const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));page.on('dialog',d=>d.accept());
  await page.goto(base+'/choreography');await page.waitForSelector('td[data-scene="2"][data-row="9"]',{state:'attached'});
  const [download]=await Promise.all([page.waitForEvent('download'),page.locator('#download').click()]);let text='';for await(const chunk of await download.createReadStream())text+=chunk;const plan=JSON.parse(text);
  const [old,current]=await Promise.all([fetch(base+'/__brightness-prior-sparse-migration.json').then(r=>{assert.ok(r.ok);return r.json()}),fetch(base+'/__brightness-base-fits.json').then(r=>r.json())]);
  for(const fit of old.scenes){const scene=plan.scenes.find(s=>s.start===fit.start);scene.lanes=scene.lanes.filter(l=>l.parameter!=='brightness');scene.lanes.push({parameter:'brightness',keyframes:structuredClone(fit.keyframes),reference_keyframes:structuredClone(fit.reference_keyframes),reference_interpolation:fit.reference_interpolation??fit.interpolation,interpolation:fit.interpolation,routes:[]})}
  const held=plan.scenes.find(s=>s.start===old.scenes.find(s=>s.name==='Held chords').start).lanes.find(l=>l.parameter==='brightness');held.keyframes[1].value+=.001;const heldBefore=structuredClone(held);
  const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)}).then(r=>{assert.ok(r.ok);return r.json()});const before=await send(plan);
  const key='fractal-choreography-v1:'+plan.reference_sha256+':'+(plan.bands_sha256??'none')+':'+(plan.audio_sha256??'none');await page.evaluate(([k,v])=>localStorage.setItem(k,v),[key,JSON.stringify(plan)]);await page.reload();await page.waitForFunction(()=>document.querySelector('#status')?.textContent.includes('simplified 1 untouched brightness curves'));
  const [out]=await Promise.all([page.waitForEvent('download'),page.locator('#download').click()]);let saved='';for await(const chunk of await out.createReadStream())saved+=chunk;const migrated=JSON.parse(saved);
  const verse=migrated.scenes.find(s=>s.start===old.scenes.find(s=>s.name==='Verse 1').start).lanes.find(l=>l.parameter==='brightness');assert.equal(verse.keyframes.length,current.scenes.find(s=>s.name==='Verse 1').keyframes.length);
  assert.deepEqual(migrated.scenes.find(s=>s.start===old.scenes.find(s=>s.name==='Held chords').start).lanes.find(l=>l.parameter==='brightness'),heldBefore);
  assert.deepEqual((await send(migrated)).frames,before.frames,'migration must preserve all output frames');assert.deepEqual(errors,[]);
  console.log('Migrated only untouched Verse 1 brightness; kept edited Held chords and exact playback.');
}finally{await browser.close()}
