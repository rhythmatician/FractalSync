// Real native editor/Chromium regression. Build fractalsync_project first.
import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
import {startServer} from './serve.mjs';

const directory = await mkdtemp(join(tmpdir(),'fractalsync-landmark-editor-'));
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
  await page.goto(origin); await ready();
  await seek(1);
  await page.locator('#landmark-select').click();
  await page.getByRole('button',{name:'Select Marked fixed point',exact:true}).click();
  let s = await update(()=>page.locator('#landmark-latch').click());
  assert.equal(s.project.landmark_camera.events[0].target.landmark,'marked_fixed_point');
  assert.equal(await page.locator('#landmark-overlay').isVisible(),false);
  await seek(2);
  assert.match(await page.locator('#landmark-status').textContent(),/Marked fixed point/);
  // Choose the same root's opposite preimage while it is still visible.
  await page.locator('#landmark-select').click();
  await page.getByRole('button',{name:'Select Marked opposite preimage',exact:true}).click();
  s = await update(()=>page.locator('#landmark-latch').click());
  assert.equal(s.project.landmark_camera.events[1].target.landmark,'marked_opposite_preimage');
  await seek(3);
  s = await update(()=>page.locator('#landmark-release').click());
  assert.equal(s.project.landmark_camera.events[2].target.kind,'fixed');
  await update(()=>page.locator('#undo').click());
  assert.equal((await state()).project.landmark_camera.events.length,2);
  await update(()=>page.locator('#redo').click());
  assert.deepEqual((await state()).project.landmark_camera,s.project.landmark_camera);
  await seek(4);
  await page.locator('#landmark-select').click();
  await page.locator('#landmark-overlay .landmark-pick').first().waitFor();
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#landmark-overlay').isVisible(),false);
  assert.deepEqual(errors,[]);
  console.log('Native landmark editor: selection, latch, retarget, release, undo/redo and cancellation.');
} finally {
  if(browser) await browser.close();
  await new Promise(resolve=>server.close(resolve));
  await rm(directory,{recursive:true,force:true});
}
