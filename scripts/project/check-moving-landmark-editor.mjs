// Real native editor/Chromium regression for bounded inverse-branch authoring.
import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
import {startServer} from './serve.mjs';

const directory = await mkdtemp(join(tmpdir(),'fractalsync-inverse-landmark-editor-'));
const {server,origin} = await startServer({directory,port:0});
let browser;
try {
  browser = await chromium.launch({headless:true,...(process.env.PLAYWRIGHT_EXECUTABLE_PATH?{executablePath:process.env.PLAYWRIGHT_EXECUTABLE_PATH}:{}),args:['--enable-unsafe-swiftshader']});
  const page = await browser.newPage({viewport:{width:1500,height:1100}});
  const errors = [];
  page.on('pageerror',error=>errors.push(error.message));
  page.on('dialog',dialog=>dialog.accept());
  const state = () => page.evaluate(()=>fetch('/api/session').then(r=>r.json()));
  const ready = () => page.waitForFunction(()=>document.querySelector('#workspace')?.getAttribute('aria-busy')==='false' && !document.querySelector('#landmark-select').disabled);
  const seek = async time => {
    const response = page.waitForResponse(r=>r.url().endsWith('/api/frame') && r.request().postDataJSON()?.time_seconds===time);
    await page.locator('#time').fill(String(time)); await page.locator('#time').press('Tab');
    assert.equal((await response).status(),200);
    await ready();
  };
  const update = async action => {
    const response = page.waitForResponse(r=>r.url().endsWith('/api/update') || (r.url().endsWith('/api/landmark-authoring') && r.status()>=400));
    await action();
    const result = await response;
    assert.equal(result.status(),200,await result.text());
    await ready();
    return state();
  };
  const choose = async () => {
    const response = page.waitForResponse(r=>r.url().endsWith('/api/landmark-authoring') && r.request().postDataJSON()?.action==='candidates');
    await page.locator('#landmark-select').click();
    const result = await response;
    assert.equal(result.status(),200,await result.text());
    await page.locator('#landmark-overlay .landmark-pick').first().waitFor();
    return result.json();
  };

  await page.goto(origin); await ready(); await seek(1);
  assert.equal(await page.locator('#landmark-include-inverse').isChecked(),false);
  await choose();
  assert.equal(await page.locator('.inverse-landmark-pick').count(),0);
  await page.locator('#landmark-include-inverse').check();
  assert.equal(await page.locator('#landmark-overlay').isVisible(),false);
  await page.locator('#landmark-moving-chart').check();
  const catalog = await choose();
  assert(catalog.inverse_catalog.candidates.length>0);
  const marker = page.locator('.inverse-landmark-pick').first();
  const id = await marker.getAttribute('data-landmark-id');
  const picked = catalog.inverse_catalog.candidates.find(candidate=>candidate.id===id);
  assert(picked);
  await marker.focus(); await marker.press('Enter');
  assert.equal(await page.evaluate(()=>document.activeElement.dataset.landmarkId),id);
  await page.locator('#landmark-release-time').fill('2.5');
  // A rejected preflight must leave the project untouched and retain the pick.
  const rejectLatch = async route => {
    if (route.request().postDataJSON()?.action==='latch') {
      await route.fulfill({status:400,contentType:'application/json',body:JSON.stringify({error:'Trajectory check rejected this passage.'})});
    } else await route.continue();
  };
  await page.route('**/api/landmark-authoring',rejectLatch);
  const rejected = page.waitForResponse(r=>r.url().endsWith('/api/landmark-authoring') && r.status()===400);
  await page.locator('#landmark-latch').click(); await rejected; await ready();
  assert.equal((await state()).project.landmark_camera,undefined);
  assert.equal(await page.locator('#landmark-overlay .landmark-pick[aria-pressed=true]').getAttribute('data-landmark-id'),id);
  assert.equal(await page.locator('#landmark-latch').isDisabled(),false);
  await page.unroute('**/api/landmark-authoring',rejectLatch);
  let s = await update(()=>page.locator('#landmark-latch').click());
  assert.equal(s.project.landmark_camera.events.length,2);
  const target=s.project.landmark_camera.events[0].target;
  assert.equal(target.kind,'moving_inverse');
  assert.equal(s.project.landmark_camera.version,'landmark-camera/3');
  assert.deepEqual(target.branch.initial_c,picked.branch.initial_c);
  assert.equal(target.branch.word.depth,picked.branch.depth);
  assert.equal(target.branch.word.bits.length,32);
  assert.equal(s.project.landmark_camera.events[1].time_seconds,2.5);
  assert.equal(s.project.landmark_camera.events[1].target.kind,'fixed');
  assert.equal(await page.locator('#landmark-overlay').isVisible(),false);

  await seek(2);
  assert.match(await page.locator('#landmark-status').textContent(),/Moving inverse branch/);
  assert.equal(await page.locator('#landmark-release').isDisabled(),false);
  const checkResponse = page.waitForResponse(r=>r.url().endsWith('/api/landmark-authoring') && r.request().postDataJSON()?.action==='validate_path');
  await page.locator('#landmark-validate').click();
  const check = await checkResponse;
  assert.equal(check.status(),200,await check.text());
  const {validation,atlas_reports} = await check.json();
  assert(atlas_reports.length>0 && atlas_reports[0].charts>0);
  assert.equal(validation.method,'sampled');
  assert(validation.sample_count>2);
  assert(validation.max_gap_seconds>0);
  await ready();
  assert.match(await page.locator('#landmark-status').textContent(),/Moving atlas:.*Sampled path check/);

  // A normal release still works for an inverse reference, alongside the plan.
  s = await update(()=>page.locator('#landmark-release').click());
  assert.equal(s.project.landmark_camera.events.length,3);
  assert.equal(s.project.landmark_camera.events[1].target.kind,'fixed');
  await update(()=>page.locator('#undo').click());
  assert.equal((await state()).project.landmark_camera.events.length,2);
  await update(()=>page.locator('#redo').click());
  assert.deepEqual((await state()).project.landmark_camera,s.project.landmark_camera);

  await page.locator('#save-project').click();
  await page.locator('#save-name').fill('inverse-landmarks.fractalsync');
  const savedResponse = page.waitForResponse(r=>r.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click();
  assert.equal((await savedResponse).status(),200); await ready();
  const savedCamera = (await state()).project.landmark_camera;
  await page.reload(); await ready();
  assert.deepEqual((await state()).project.landmark_camera,savedCamera);
  await seek(4);
  assert.equal(await page.locator('#landmark-release').isDisabled(),true);

  // A catalog belongs to its viewport. Discard a delayed response after resize.
  await page.locator('#landmark-include-inverse').check();
  let releaseCatalog, catalogArrived;
  const held = new Promise(resolve=>{releaseCatalog=resolve;});
  const arrived = new Promise(resolve=>{catalogArrived=resolve;});
  const holdCatalog = async route => {
    if (route.request().postDataJSON()?.action!=='candidates') { await route.continue(); return; }
    const response = await route.fetch();
    catalogArrived();
    await held;
    await route.fulfill({response});
  };
  await page.route('**/api/landmark-authoring',holdCatalog);
  await page.locator('#landmark-select').click(); await arrived;
  await page.setViewportSize({width:1380,height:1000});
  await page.waitForFunction(()=>document.querySelector('#landmark-select').textContent==='Choose landmark');
  const delayed = page.waitForResponse(r=>r.url().endsWith('/api/landmark-authoring') && r.request().postDataJSON()?.action==='candidates');
  releaseCatalog(); await delayed;
  await page.unroute('**/api/landmark-authoring',holdCatalog);
  assert.equal(await page.locator('#landmark-overlay').isVisible(),false);
  assert.equal(await page.locator('#landmark-latch').isDisabled(),true);

  assert.deepEqual(errors,[]);
  console.log('Native moving landmark editor: opt-in catalog, keyboard selection, rejected-preflight recovery, branch identity, planned release, sampled path check, normal release, undo/redo, save/reload and stale-viewport cancellation.');
} finally {
  if(browser) await browser.close();
  await new Promise(resolve=>server.close(resolve));
  await rm(directory,{recursive:true,force:true});
}
