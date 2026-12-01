// Smoke test a running local editor with its studio score and matching RMS bands.
import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3192';
const browser=await chromium.launch({headless:true});
try {
  const page=await browser.newPage({viewport:{width:1600,height:1000}});
  const errors=[]; page.on('pageerror',error=>errors.push(error.message));
  await page.goto(base+'/choreography');
  await page.waitForSelector('td[data-scene="5"][data-row="4"]');
  const frame=page.frameLocator('#preview');
  await frame.locator('audio').waitFor();
  await page.waitForTimeout(500);
  await page.locator('#timeline-ruler').click({position:{x:255,y:12}});
  await page.waitForTimeout(400);
  assert.ok(Math.abs(await frame.locator('audio').evaluate(a=>a.currentTime)-10)<.3,'ruler seeks by song time');
  await page.locator('td[data-scene="5"][data-row="4"]').click();
  await page.waitForTimeout(400);
  assert.ok(Math.abs(await frame.locator('audio').evaluate(a=>a.currentTime)-152.66)<.1,'scene selection seeks preview');
  const gain=page.locator('[data-source="low_rms"]');
  const original=await gain.inputValue();
  assert.equal(Number(original),0.0000672,'verified Chorus 1 gain is shown');
  const reference=await page.evaluate(()=>fetch('/__rehearsal.json').then(r=>r.json()));
  async function change(value){
    const pending=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST');
    await gain.fill(value);await gain.dispatchEvent('change');
    const response=await pending; if(!response.ok()) throw Error(await response.text()); return response.json();
  }
  const edited=await change('0');
  assert.notEqual(edited.frames[9600][0],reference.frames[9600][0],'changing a recovered gain moves the seed');
  assert.deepEqual(edited.frames[0],reference.frames[0],'unrelated frames remain unchanged');
  const restored=await change(original);
  assert.deepEqual(restored.frames,reference.frames,'restoring the gain preserves every reference frame exactly');
  await page.locator('td[data-scene="5"][data-row="8"]').click();
  assert.match(await page.locator('td[data-scene="5"][data-row="8"]').innerText(), /recovered/);
  let pending=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST');
  await page.locator('#interpolation').selectOption('linear');
  let response=await pending;
  if(!response.ok())throw Error(await response.text());
  const changedCurve=await response.json();
  assert.notEqual(changedCurve.frames[9240][5],reference.frames[9240][5],'changing the recovered curve changes the palette');
  pending=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST');
  await page.locator('#remove').click();
  response=await pending;
  if(!response.ok())throw Error(await response.text());
  const reset=await response.json();
  assert.deepEqual(reset.frames,reference.frames,'resetting the recovered curve restores the reference');
  const [download]=await Promise.all([page.waitForEvent('download'),page.locator('#download').click()]);
  let data='';for await(const chunk of await download.createReadStream())data+=chunk;
  const saved=JSON.parse(data);assert.equal(saved.reference_sha256.length,64);assert.equal(saved.special_cases[0].kind,'offline_render');
  assert.deepEqual(errors,[]);
  console.log('Editor smoke check passed: seek, recovered gain and curve, exact restoration and saved edit document.');
} finally { await browser.close(); }
