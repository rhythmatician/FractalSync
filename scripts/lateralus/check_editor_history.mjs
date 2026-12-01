import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3192';
const browser=await chromium.launch({headless:true});
try {
  const page=await browser.newPage({viewport:{width:1600,height:1000}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('dialog',d=>d.accept());
  await page.goto(base+'/choreography');
  await page.waitForSelector('td[data-scene="5"][data-row="14"]');
  const reference=await page.evaluate(()=>fetch('/__rehearsal.json').then(r=>r.json()));
  await page.locator('td[data-scene="5"][data-row="14"]').click({position:{x:5,y:5}});
  assert.equal(await page.locator('#frequency').evaluate(input=>input.dispatchEvent(new KeyboardEvent('keydown',{key:'z',ctrlKey:true,bubbles:true,cancelable:true}))),true,'text controls keep native undo');
  async function setGain(value){await page.locator('#frequency').fill(String(value));const response=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview'));await page.locator('#set-frequency').click();const r=await response;assert.ok(r.ok(),await r.text());return r.json()}
  const first=await setGain(2),second=await setGain(1.5);
  assert.notDeepEqual(first.frames,reference.frames);
  assert.notDeepEqual(second.frames,first.frames);
  async function shortcut(key){const response=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview'));await page.locator('#selection').click();await page.keyboard.press(key);const r=await response;assert.ok(r.ok(),await r.text());return r.json()}
  assert.deepEqual((await shortcut('Control+z')).frames,first.frames);
  assert.deepEqual((await shortcut('Control+z')).frames,reference.frames);
  assert.deepEqual((await shortcut('Control+y')).frames,first.frames);
  assert.deepEqual((await shortcut('Control+Shift+z')).frames,second.frames);
  const [download]=await Promise.all([page.waitForEvent('download'),page.locator('#download').click()]);
  let text='';for await(const chunk of await download.createReadStream())text+=chunk;
  assert.equal(JSON.parse(text).crossovers.low_gain.keyframes[0].value,1.5);
  await page.reload();
  await page.waitForFunction(()=>document.querySelector('#status')?.textContent.includes('Restored edits'));
  assert.deepEqual((await shortcut('Control+z')).frames,reference.frames);
  await page.locator('td[data-scene="5"][data-row="4"]').click({position:{x:5,y:5}});
  await page.locator('#input-gain').fill('.2');
  let pending=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview'));
  await page.locator('#input-gain').dispatchEvent('change');let response=await pending;if(!response.ok())throw Error(await response.text());
  const routed=await response.json();assert.notDeepEqual(routed.frames,reference.frames);
  assert.deepEqual((await shortcut('Control+z')).frames,reference.frames);
  assert.deepEqual((await shortcut('Control+Shift+z')).frames,routed.frames);
  await page.locator('#curve').click({position:{x:300,y:40}});
  await page.waitForTimeout(1000);
  assert.equal(await page.locator('#undo').isEnabled(),true);
  await page.locator('#undo').click();
  await page.waitForTimeout(1000);
  await page.locator('#file').setInputFiles({name:'saved.json',mimeType:'application/json',buffer:Buffer.from(text)});
  await page.waitForFunction(()=>document.querySelector('#status')?.textContent.includes('Edits loaded'));
  assert.equal(await page.locator('#error').textContent(),'');
  assert.deepEqual(errors,[]);
  console.log('History: multiple edits, route and graph edits, undo, redo, download/load, refresh restore, exact reference undo.');
} finally {await browser.close()}
