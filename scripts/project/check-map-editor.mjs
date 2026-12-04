// Real Chromium + native Rust checks for shared c nodes and stacked drive.
// Build fractalsync_project first. PLAYWRIGHT_EXECUTABLE_PATH selects Chromium.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';
import { legacyMapFixture } from './legacy-map-fixture.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-map-editor-'));
const { server, origin } = await startServer({ directory, port: 0 });
let browser;
try {
  browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}), args: ['--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('dialog', dialog => dialog.accept());
  const idle = () => page.waitForFunction(() => document.querySelector('#workspace')?.getAttribute('aria-busy') === 'false');
  const state = () => page.evaluate(() => fetch('/api/session').then(response => response.json()));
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
  const frame = async time => {
    const { revision } = await state();
    return page.evaluate(async ({ revision, time_seconds }) => {
      const response = await fetch('/api/frame', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision, time_seconds }) });
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    }, { revision, time_seconds: time });
  };
  const readyMapPreview = async () => {
    try {
      await page.waitForFunction(() => !document.querySelector('#map-preview').hidden && ['ready', 'invalid'].includes(document.querySelector('#map-preview').dataset.state));
      assert.equal(await page.locator('#map-preview').getAttribute('data-state'), 'ready', await page.locator('[data-map-notice]').textContent());
    }
    catch (error) {
      try {
        const diagnostics = await mkdtemp(join(process.env.RUNNER_TEMP ?? tmpdir(), 'fractalsync-map-editor-failure-'));
        const screenshot = join(diagnostics, 'map-editor.png');
        await page.screenshot({ path: screenshot, fullPage: true });
        console.error(`Map editor failure screenshot: ${screenshot}`);
      } catch (screenshotError) { console.error('Could not capture the Map editor failure:', screenshotError); }
      console.error(await page.evaluate(() => ({ state: document.querySelector('#map-preview').dataset.state, hidden: document.querySelector('#map-preview').hidden, notice: document.querySelector('[data-map-notice]').textContent, error: document.querySelector('#error-message').textContent })));
      throw error;
    }
  };
  const mapNode = () => page.locator('#timeline .node').last();
  const beginDrag = async () => {
    // Undo and cancellation refresh an already-open preview asynchronously.
    // Drain that redraw before reading its node; the first drag opens the preview.
    if (await page.locator('#map-preview').isVisible()) await readyMapPreview();
    await mapNode().waitFor({ state: 'visible' });
    const box = await mapNode().boundingBox();
    assert(box, 'The projected Map node must be visible before dragging.');
    const point = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    await page.mouse.move(point.x, point.y); await page.mouse.down();
    await readyMapPreview();
    return point;
  };

  await page.goto(origin); await idle();
  await page.locator('#new-project').click();
  await page.locator('#new-title').fill('Map stack fixture');
  await page.locator('#new-duration').fill('2');
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Map stack fixture'); await idle();
  // Exercise retained Real/Imag controls with an explicit historical file.
  const fresh = await state();
  const legacyResponse = await page.request.post(`${origin}/api/update`, { data: { revision: fresh.revision, project: legacyMapFixture(fresh.project) } });
  assert.equal(legacyResponse.status(), 200, await legacyResponse.text());
  await page.reload(); await idle();
  let session = await state();
  assert.equal(session.project.version, 7);
  assert.equal(session.project.instrument.c_path.nodes.length, 1);
  assert(!session.project.routing.parameters.some(parameter => parameter.id.startsWith('julia.seed_')));
  await chooseMap('real');
  assert.equal(await page.getByRole('button', { name: 'Derivatives…', exact: true }).count(), 0);
  await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  session = await editNumber('Map node 2 real', -.746);
  session = await editNumber('Map node 2 imaginary', .187);
  await page.getByRole('button', { name: 'Select Map node 2', exact: true }).click();
  await readyMapPreview();
  assert.equal(session.project.instrument.c_path.version, 'map-path/3');
  assert.equal(await page.getByRole('combobox', { name: 'Map handle family', exact: true }).count(), 0);
  assert.equal(await page.getByRole('spinbutton', { name: 'Map node 2 incoming real', exact: true }).count(), 1);
  const sharedIds = session.project.instrument.c_path.nodes.map(node => node.id);
  await chooseMap('imag');
  await page.waitForFunction(() => document.querySelectorAll('#timeline .node').length === 2);
  assert.deepEqual(await page.locator('#timeline .node').evaluateAll(nodes => nodes.map(node => node.dataset.key)), sharedIds);
  await chooseMap('real');

  // Use the actual upload/prepare path for the primary RMS→Scale workflow.
  assert(session.capabilities.audio_decode, 'This integration check requires the native audio decoder.');
  const sampleRate = 48000, frames = sampleRate * 2;
  const wav = Buffer.alloc(44 + frames * 2);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24); wav.writeUInt32LE(sampleRate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(frames * 2, 40);
  for (let index = 0; index < frames; index++) wav.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 120 * index / sampleRate) * 4000), 44 + index * 2);
  await page.locator('#audio-file').setInputFiles({ name: 'Map low RMS.wav', mimeType: 'audio/wav', buffer: wav });
  await page.locator('#source-dialog').waitFor({ state: 'visible' }); await idle();
  await page.locator('#source-name').fill('Low RMS');
  await update(() => page.locator('#source-form button[type=submit]').click());
  await page.locator('#add-route').click();
  const destinations = await page.locator('#route-destination option').evaluateAll(options => options.map(option => option.value));
  assert(destinations.includes('julia.scale') && destinations.includes('julia.turn'));
  assert(!destinations.includes('julia.seed_real') && !destinations.includes('julia.seed_imag'));
  await page.locator('#route-destination').selectOption('julia.scale');
  session = await update(() => page.locator('#route-form button[type=submit]').click());
  const scaleRouteId = session.project.routing.routes.at(-1).id;
  session = await editNumber('Depth', .004);

  // The authored base remains visible even before a required source is ready.
  await chooseMap('real');
  await page.waitForFunction(() => document.querySelector('#timeline .authored-trace')?.getAttribute('d')?.includes('L'));
  assert((await page.locator('#timeline .authored-area').getAttribute('d')).length > 20);
  const prepared = page.waitForResponse(response => response.url().endsWith('/api/prepare'));
  await page.locator('#prepare-audio').click();
  const result = await prepared; assert.equal(result.status(), 200, await result.text()); await idle();

  // A negative Turn depth exercises signed projected bands in the same lane.
  await page.locator('#add-source').click();
  await page.locator('#source-name').fill('Turn control');
  await update(() => page.locator('#source-form button[type=submit]').click());
  await page.locator('#add-route').click();
  await page.locator('#route-destination').selectOption('julia.turn');
  session = await update(() => page.locator('#route-form button[type=submit]').click());
  const turnRouteId = session.project.routing.routes.at(-1).id;
  session = await editNumber('Depth', -.003);
  await chooseMap('real');
  await page.waitForFunction(() => document.querySelectorAll('#timeline .drive-area[data-port]').length === 2);
  assert.equal(await page.locator('#lane-list [data-lane-id="julia.scale"]').count(), 0);
  assert.equal(await page.locator('#lane-list [data-lane-id="julia.turn"]').count(), 0);
  const beforeFrame = await frame(1), beforeDrag = await state();
  assert(beforeFrame.c_projection.contributions.some(route => route.route_id === scaleRouteId && route.amount > 0));
  assert(beforeFrame.c_projection.contributions.some(route => route.route_id === turnRouteId && route.amount < 0));
  const beforeArea = await page.locator(`#timeline [data-layer="${scaleRouteId}"]`).getAttribute('d');
  let point = await beginDrag();
  const viewport = await page.locator('#map-preview').getAttribute('data-viewport');
  const previewResponse = page.waitForResponse(response => response.url().endsWith('/api/map-preview'));
  await page.mouse.move(point.x, point.y + 4, { steps: 2 });
  assert.equal((await previewResponse).status(), 200);
  await readyMapPreview();
  await page.waitForFunction(before => document.querySelector('#timeline .drive-area[data-port=scale]')?.getAttribute('d') !== before, beforeArea);
  assert.equal(await page.locator('#map-preview').getAttribute('data-viewport'), viewport, 'viewport remains fixed during the drag');
  assert.deepEqual((await state()).project.instrument.c_path, beforeDrag.project.instrument.c_path, 'a preview never installs the draft');
  session = await update(() => page.mouse.up());
  assert(await page.locator('#map-preview').isVisible(), 'the selected-node Map editor stays open after release');
  assert.deepEqual(session.project.instrument.c_path.nodes.map(node => node.id), sharedIds);
  assert.notEqual(session.project.instrument.c_path.nodes[1].c[0], beforeDrag.project.instrument.c_path.nodes[1].c[0]);
  assert.equal(session.project.instrument.c_path.nodes[1].c[1], beforeDrag.project.instrument.c_path.nodes[1].c[1]);
  const afterFrame = await frame(1);
  assert.notDeepEqual(afterFrame.c_projection.scale_direction, beforeFrame.c_projection.scale_direction, 'baseline edits recompute the response frame');
  session = await update(() => page.locator('#undo').click());
  assert.deepEqual(session.project.instrument.c_path, beforeDrag.project.instrument.c_path, 'one undo restores the whole pointer gesture');
  assert.deepEqual(session.project.routing.routes, beforeDrag.project.routing.routes);

  // Escape cancels the candidate and a late async response cannot reopen it.
  const beforeCancel = await state();
  point = await beginDrag();
  const cancelPreview = page.waitForResponse(response => response.url().endsWith('/api/map-preview'));
  await page.mouse.move(point.x, point.y + 3);
  await cancelPreview; await readyMapPreview();
  await page.keyboard.press('Escape'); await page.mouse.up();
  assert(await page.locator('#map-preview').isVisible(), 'Escape cancels the gesture and retains the selected-node editor');
  assert.equal((await state()).revision, beforeCancel.revision);
  assert.deepEqual((await state()).project.instrument.c_path, beforeCancel.project.instrument.c_path);

  point = await beginDrag();
  const pointerCancelPreview = page.waitForResponse(response => response.url().endsWith('/api/map-preview'));
  await page.mouse.move(point.x, point.y + 3);
  await pointerCancelPreview; await readyMapPreview();
  await page.locator('#timeline').dispatchEvent('pointercancel', { pointerId: 1, pointerType: 'mouse' });
  await page.mouse.up();
  assert(await page.locator('#map-preview').isVisible());
  assert.equal((await state()).revision, beforeCancel.revision, 'pointer cancellation discards the complete candidate');

  // Cancellation refreshes the installed preview and replaces the timeline
  // nodes. Finish that redraw before intercepting the next gesture's request.
  await readyMapPreview();
  let releasePreview;
  const blocked = new Promise(resolve => { releasePreview = resolve; });
  let previewStarted;
  const entered = new Promise(resolve => { previewStarted = resolve; });
  await page.route('**/api/map-preview', async route => { previewStarted(); await blocked; await route.continue(); });
  await mapNode().hover(); await page.mouse.down();
  await entered;
  await page.keyboard.press('Escape'); await page.mouse.up();
  await page.keyboard.press('Escape');
  const lateResponse = page.waitForResponse(response => response.url().endsWith('/api/map-preview'));
  releasePreview(); await lateResponse;
  await page.unroute('**/api/map-preview');
  assert(await page.locator('#map-preview').isHidden());
  assert.equal((await state()).revision, beforeCancel.revision);

  // Invalid geometry is rejected before /api/update, preserving both axes.
  const invalid = page.waitForResponse(response => response.url().endsWith('/api/map-authoring') && response.status() === 400);
  const input = page.getByRole('spinbutton', { name: 'Map node 2 real', exact: true });
  await input.fill('4'); await input.press('Tab');
  await invalid; await idle();
  assert.deepEqual((await state()).project.instrument.c_path, beforeCancel.project.instrument.c_path);
  assert.match(await page.locator('#error-message').textContent(), /provider domain|outside/i);
  await page.locator('#dismiss-error').click();

  await page.locator('#save-project').click();
  await page.locator('#save-name').fill('map-stack.fractalsync');
  const saveResponse = page.waitForResponse(response => response.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click();
  assert.equal((await saveResponse).status(), 200); await idle();
  const saved = JSON.parse(await readFile(join(directory, 'map-stack.fractalsync'), 'utf8'));
  await page.locator('#open-project').click();
  await page.locator('.saved-file').filter({ hasText: 'map-stack.fractalsync' }).click();
  await page.waitForFunction(() => !document.querySelector('#open-dialog').open); await idle();
  assert.deepEqual((await state()).project, saved);
  assert.deepEqual((await frame(1)).c_projection, beforeFrame.c_projection);
  assert.deepEqual(errors, []);
  if (process.env.FRACTALSYNC_MAP_UI_SCREENSHOT) {
    await beginDrag();
    await page.screenshot({ path: process.env.FRACTALSYNC_MAP_UI_SCREENSHOT, fullPage: true });
    await page.keyboard.press('Escape'); await page.mouse.up();
  }
  console.log('Map editor passed: shared c nodes, missing-audio authored trace, RMS→Scale, signed Turn stack, persistent selected-node Map view, Bézier controls, preview recomputation, stable viewport, one-gesture undo, Escape/pointercancel/stale-response cancellation, invalid-edit rollback, Save/Open parity.');
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
