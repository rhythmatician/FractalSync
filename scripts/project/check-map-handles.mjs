// Native Rust + real Chromium checks for actual intrinsic Map Bézier control points.
// Build fractalsync_project first. PLAYWRIGHT_EXECUTABLE_PATH selects Chromium.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';
import { legacyMapFixture } from './legacy-map-fixture.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-map-handles-'));
const { server, origin } = await startServer({ directory, port: 0 });
let browser;
try {
  browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}), args: ['--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1100 } });
  page.setDefaultTimeout(60000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', async response => { if (response.status() >= 400 && response.url().includes('/api/')) console.error(response.url(), response.status(), response.request().postData(), await response.text()); });
  page.on('dialog', dialog => dialog.accept());
  const idle = () => page.waitForFunction(() => document.querySelector('#workspace')?.getAttribute('aria-busy') === 'false');
  const state = () => page.evaluate(() => fetch('/api/session').then(response => response.json()));
  const readyMap = async () => {
    await page.waitForFunction(() => !document.querySelector('#map-preview').hidden && ['ready', 'invalid'].includes(document.querySelector('#map-preview').dataset.state));
    assert.equal(await page.locator('#map-preview').getAttribute('data-state'), 'ready', await page.locator('[data-map-notice]').textContent());
  };
  const update = async action => {
    const response = page.waitForResponse(response => response.url().endsWith('/api/update') && response.request().method() === 'POST' || response.url().endsWith('/api/map-authoring') && response.status() >= 400);
    await action();
    const result = await response;
    assert.equal(result.status(), 200, await result.text());
    await idle();
    return state();
  };
  const editNumber = (name, value) => update(async () => {
    const input = page.getByRole('spinbutton', { name, exact: true });
    await input.fill(String(value)); await input.press('Tab');
  });
  const chooseMap = async axis => {
    const count = (await state()).project.instrument.c_path.nodes.length;
    await page.locator(`#lane-list [data-lane-id="julia.seed_${axis}"]`).click();
    await page.waitForFunction(count => document.querySelectorAll('#timeline .node').length === count, count);
  };
  const inspect = async () => {
    const { revision } = await state();
    return page.evaluate(async revision => {
      const response = await fetch('/api/map-authoring', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision, action: 'inspect', axis: 'real' }) });
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    }, revision);
  };
  const nodeAt = (session, id) => session.project.instrument.c_path.nodes.find(node => node.id === id);
  const center = async locator => {
    const bounds = await locator.boundingBox();
    assert(bounds, 'The control must be visible.');
    return { x: bounds.x + bounds.width / 2, y: bounds.y + bounds.height / 2 };
  };
  const begin = async (locator, { alt = false } = {}) => {
    const point = await center(locator);
    if (alt) await page.keyboard.down('Alt');
    await page.mouse.move(point.x, point.y); await page.mouse.down();
    await readyMap();
    return point;
  };
  const move = async (point, dx, dy, before) => {
    const path = JSON.stringify(before.project.instrument.c_path);
    const preview = page.waitForResponse(response => {
      if (response.url().endsWith('/api/map-authoring') && response.status() >= 400) return true;
      if (!response.url().endsWith('/api/map-preview')) return false;
      const candidate = response.request().postDataJSON()?.c_path;
      return candidate && JSON.stringify(candidate) !== path;
    });
    await page.mouse.move(point.x + dx, point.y + dy);
    const response = await preview;
    assert.equal(response.status(), 200, await response.text());
    await readyMap();
    assert.deepEqual((await state()).project.instrument.c_path, before.project.instrument.c_path, 'The preview must not install a candidate.');
    return response.json();
  };

  await page.goto(origin); await idle();
  await page.locator('#new-project').click();
  await page.locator('#new-title').fill('Intrinsic handles fixture');
  await page.locator('#new-duration').fill('3');
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Intrinsic handles fixture'); await idle();
  // Exercise retained Real/Imag controls with an explicit historical file.
  const fresh = await state();
  const legacyResponse = await page.request.post(`${origin}/api/update`, { data: { revision: fresh.revision, project: legacyMapFixture(fresh.project) } });
  assert.equal(legacyResponse.status(), 200, await legacyResponse.text());
  await page.reload(); await idle();
  await chooseMap('real');
  await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  await page.locator('#time').fill('1'); await page.locator('#time').press('Tab');
  let session = await update(() => page.getByRole('button', { name: 'Add at playhead', exact: true }).click());
  assert.equal(session.project.version, 7);
  assert.equal(session.project.instrument.c_path.version, 'map-path/3');
  const nodeId = session.project.instrument.c_path.nodes[1].id;
  await page.getByRole('button', { name: 'Select Map node 2', exact: true }).click(); await readyMap();
  assert.equal(await page.getByRole('combobox', { name: 'Map handle family', exact: true }).count(), 0);
  assert.equal(await page.getByRole('spinbutton', { name: /jerk|acceleration|velocity/i }).count(), 0);
  assert.equal(await page.locator('#timeline [data-map-handle]').count(), 2);
  assert.equal(await page.locator('#map-preview [data-map-handle]').count(), 2);
  const beforeZoom = await state(), originalViewport = JSON.parse(await page.locator('#map-preview').getAttribute('data-viewport'));
  await page.getByRole('button', { name: 'Zoom in on Map', exact: true }).click(); await readyMap();
  const zoomedViewport = JSON.parse(await page.locator('#map-preview').getAttribute('data-viewport'));
  assert(zoomedViewport.max_re - zoomedViewport.min_re < originalViewport.max_re - originalViewport.min_re);
  assert.equal((await state()).revision, beforeZoom.revision);
  assert.deepEqual((await state()).project, beforeZoom.project, 'Map zoom changes only the view.');

  // A zero vector has no invented geometric offset. Alt-drag pulls it from
  // the selected anchor, while an ordinary drag continues to move the anchor.
  let before = await state();
  const mapNode = () => page.locator(`#map-preview [data-map-node="${nodeId}"]`);
  let point = await begin(mapNode(), { alt: true });
  await move(point, 3, -2, before);
  session = await update(() => page.mouse.up()); await page.keyboard.up('Alt'); await readyMap();
  assert.notDeepEqual(nodeAt(session, nodeId).outgoing.c, nodeAt(before, nodeId).outgoing.c);
  assert.deepEqual(nodeAt(session, nodeId).c, nodeAt(before, nodeId).c);
  assert.equal(nodeAt(session, nodeId).time, nodeAt(before, nodeId).time);
  session = await update(() => page.locator('#undo').click()); await readyMap();
  assert.deepEqual(session.project.instrument.c_path, before.project.instrument.c_path);

  // All three views expose the same persisted control points. A control point
  // has its own time coordinate; neither component view invents a second path.
  const anchor = nodeAt(session, nodeId).c;
  session = await editNumber('Map node 2 outgoing real', anchor[0] + .0006);
  session = await editNumber('Map node 2 outgoing imaginary', anchor[1] + .0003);
  const baseline = session.project.instrument.c_path;
  const projection = await inspect();
  const handles = projection.handles.filter(handle => handle.node_id === nodeId);
  const incoming = handles.find(handle => handle.side === 'incoming');
  const outgoing = handles.find(handle => handle.side === 'outgoing');
  assert(incoming.time_seconds < projection.nodes[1].time_seconds);
  assert(outgoing.time_seconds > projection.nodes[1].time_seconds);
  assert.deepEqual(outgoing.c, nodeAt(session, nodeId).outgoing.c);
  assert(!('jets' in nodeAt(session, nodeId)));
  await chooseMap('imag'); await readyMap();
  assert.deepEqual(await page.locator('#timeline .node').evaluateAll(nodes => nodes.map(node => node.dataset.key)), baseline.nodes.map(node => node.id));
  assert.equal(Number(await page.getByRole('spinbutton', { name: 'Map node 2 outgoing real', exact: true }).inputValue()), anchor[0] + .0006);
  await chooseMap('real'); await readyMap();

  // Freely moving the timeline control changes its time and one component.
  const timelineGrip = () => page.locator(`#timeline [data-node-id="${nodeId}"][data-side="outgoing"] .map-handle-grip`);
  before = await state(); point = await begin(timelineGrip());
  await move(point, 24, -3, before);
  session = await update(() => page.mouse.up()); await readyMap();
  assert.notEqual(nodeAt(session, nodeId).outgoing.c[0], nodeAt(before, nodeId).outgoing.c[0]);
  assert.equal(nodeAt(session, nodeId).outgoing.c[1], nodeAt(before, nodeId).outgoing.c[1]);
  assert.notEqual(nodeAt(session, nodeId).outgoing.time, nodeAt(before, nodeId).outgoing.time);
  assert.equal(nodeAt(session, nodeId).incoming.time, nodeAt(before, nodeId).incoming.time);
  assert.deepEqual(session.project.instrument.c_path.nodes.map(node => [node.id, node.time, node.c]), before.project.instrument.c_path.nodes.map(node => [node.id, node.time, node.c]));
  session = await update(() => page.locator('#undo').click()); await readyMap();
  assert.deepEqual(session.project.instrument.c_path, before.project.instrument.c_path, 'One undo restores the complete vector gesture.');

  // The spatial control edits both components while keeping its time fixed.
  before = await state();
  point = await begin(page.locator(`#map-preview [data-node-id="${nodeId}"][data-side="outgoing"] .map-handle-grip`));
  await move(point, 2, -2, before);
  session = await update(() => page.mouse.up()); await readyMap();
  assert.notEqual(nodeAt(session, nodeId).outgoing.c[0], nodeAt(before, nodeId).outgoing.c[0]);
  assert.notEqual(nodeAt(session, nodeId).outgoing.c[1], nodeAt(before, nodeId).outgoing.c[1]);
  assert.equal(nodeAt(session, nodeId).outgoing.time, nodeAt(before, nodeId).outgoing.time);
  assert.deepEqual(nodeAt(session, nodeId).c, nodeAt(before, nodeId).c);
  assert.equal(nodeAt(session, nodeId).time, nodeAt(before, nodeId).time);
  session = await update(() => page.locator('#undo').click()); await readyMap();
  assert.deepEqual(session.project.instrument.c_path, before.project.instrument.c_path);

  // Direct Map position editing updates both components at a fixed node time.
  before = await state(); point = await begin(mapNode());
  await move(point, 3, -2, before);
  session = await update(() => page.mouse.up()); await readyMap();
  assert.notEqual(nodeAt(session, nodeId).c[0], nodeAt(before, nodeId).c[0]);
  assert.notEqual(nodeAt(session, nodeId).c[1], nodeAt(before, nodeId).c[1]);
  assert.equal(nodeAt(session, nodeId).time, nodeAt(before, nodeId).time);
  session = await update(() => page.locator('#undo').click()); await readyMap();
  assert.deepEqual(session.project.instrument.c_path, before.project.instrument.c_path);

  // Every cancellation path discards the draft and keeps the selection view.
  for (const cancel of ['Escape', 'pointercancel', 'lostpointercapture', 'blur']) {
    before = await state(); point = await begin(mapNode(), { alt: true });
    await move(point, 2, -2, before);
    if (cancel === 'Escape') await page.keyboard.press('Escape');
    else if (cancel === 'blur') await page.evaluate(() => window.dispatchEvent(new Event('blur')));
    else await page.locator('[data-map-overlay]').dispatchEvent(cancel, { pointerId: 1, pointerType: 'mouse' });
    await page.mouse.up(); await page.keyboard.up('Alt'); await readyMap();
    assert.equal((await state()).revision, before.revision, `${cancel} must not create an edit.`);
    assert.deepEqual((await state()).project.instrument.c_path, before.project.instrument.c_path);
  }

  // Delayed native results cannot reopen a deselected editor.
  let release;
  const blocked = new Promise(resolve => { release = resolve; });
  let entered;
  const started = new Promise(resolve => { entered = resolve; });
  await page.route('**/api/map-preview', async route => { entered(); await blocked; await route.continue(); });
  point = await center(timelineGrip());
  await page.mouse.move(point.x, point.y); await page.mouse.down(); await started;
  await page.keyboard.press('Escape'); await page.mouse.up();
  await page.keyboard.press('Escape');
  const late = page.waitForResponse(response => response.url().endsWith('/api/map-preview'));
  release(); await late; await page.unroute('**/api/map-preview');
  assert(await page.locator('#map-preview').isHidden());
  assert.equal(await page.locator('#timeline [data-map-handle]').count(), 0);
  await page.getByRole('button', { name: 'Select Map node 2', exact: true }).click(); await readyMap();

  // Persistence retains authored control positions and times.
  const savedPath = (await state()).project.instrument.c_path;
  await page.locator('#save-project').click(); await page.locator('#save-name').fill('map-handles.fractalsync');
  const save = page.waitForResponse(response => response.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click(); assert.equal((await save).status(), 200); await idle();
  const saved = JSON.parse(await readFile(join(directory, 'map-handles.fractalsync'), 'utf8'));
  assert.deepEqual(saved.instrument.c_path, savedPath);
  assert(!('handles' in saved.instrument.c_path));
  assert(saved.instrument.c_path.nodes.every(node => !('jets' in node)));
  await page.locator('#open-project').click();
  await page.locator('.saved-file').filter({ hasText: 'map-handles.fractalsync' }).click();
  await page.waitForFunction(() => !document.querySelector('#open-dialog').open); await idle();
  assert.deepEqual((await state()).project.instrument.c_path, savedPath);
  assert(await page.locator('#map-preview').isHidden());
  assert.deepEqual(errors, []);
  if (process.env.FRACTALSYNC_MAP_HANDLES_SCREENSHOT) {
    await chooseMap('real');
    await page.getByRole('button', { name: 'Select Map node 2', exact: true }).click(); await readyMap();
    await page.screenshot({ path: process.env.FRACTALSYNC_MAP_HANDLES_SCREENSHOT, fullPage: true });
  }
  console.log('Map Bézier handles passed: persistent editor, actual control points in three views, free timeline time and component, fixed Map control time, independent side reach, Map node dragging, one-gesture undo, cancellation, stale-response rejection, Save/Open persistence.');
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
