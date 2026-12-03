// Real browser + Rust integration check. Build fractalsync_project first.
// PLAYWRIGHT_EXECUTABLE_PATH may select an installed Chromium executable.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-editor-'));
const { server, origin } = await startServer({ directory, port: 0 });
let browser;
let audioRouteId;
try {
  browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}), args: ['--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1050 }, acceptDownloads: true });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('dialog', dialog => dialog.accept());
  await page.goto(origin);
  await page.waitForFunction(() => document.querySelector('#workspace').getAttribute('aria-busy') === 'false' && document.querySelector('#project-title').value);
  await page.waitForFunction(() => document.querySelector('#preview-state').textContent === 'READY');
  const state = () => page.evaluate(() => fetch('/api/session').then(response => response.json()));
  const update = async action => {
    const response = page.waitForResponse(response => response.url().endsWith('/api/update') && response.request().method() === 'POST');
    await action();
    const result = await response;
    assert.equal(result.status(), 200, await result.text());
    await page.waitForFunction(() => document.querySelector('#workspace').getAttribute('aria-busy') === 'false');
    return state();
  };

  await page.locator('#new-project').click();
  await page.locator('#new-title').fill('Native workflow fixture');
  await page.locator('#new-duration').fill('12');
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Native workflow fixture');
  let session = await state();
  assert.equal(session.project.routing.routes.length, 0);
  assert.equal(session.project.assets.length, 0);

  await page.locator('#lane-list button').filter({ hasText: 'Camera zoom' }).click();
  session = await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  const zoom = session.project.routing.parameters.find(parameter => parameter.id === 'camera.zoom');
  assert.equal(zoom.authored.kind, 'bezier');
  assert.equal(zoom.authored.bezier.coordinate, 'natural_log');
  const nodeIds = zoom.authored.bezier.nodes.map(key => key.id);
  await update(async () => { await page.getByRole('spinbutton', { name: 'Node 2 value' }).fill('2'); await page.getByRole('spinbutton', { name: 'Node 2 value' }).press('Tab'); });
  assert.deepEqual((await state()).project.routing.parameters[0].authored.bezier.nodes.map(key => key.id), nodeIds);
  const beforeDrag = (await state()).project.routing.parameters[0].authored.bezier.nodes;
  await page.locator('#timeline .node').nth(0).click();
  await page.locator('#timeline .node').nth(1).click({ modifiers: ['Shift'] });
  const point = await page.locator('#timeline .node').nth(0).boundingBox();
  await update(async () => {
    await page.mouse.move(point.x + point.width / 2, point.y + point.height / 2);
    await page.mouse.down();
    await page.mouse.move(point.x + point.width / 2, point.y + point.height / 2 + 18, { steps: 4 });
    await page.mouse.up();
  });
  const afterDrag = (await state()).project.routing.parameters[0].authored.bezier.nodes;
  assert.deepEqual(afterDrag.map(key => key.id), nodeIds);
  assert.ok(afterDrag.every((key, index) => key.value !== beforeDrag[index].value));
  await update(() => page.locator('#undo').click());
  assert.deepEqual((await state()).project.routing.parameters[0].authored.bezier.nodes, beforeDrag, 'one undo reverses the entire group gesture');

  await page.locator('#add-source').click();
  await page.locator('#source-name').fill('Musical gesture');
  await update(() => page.locator('#source-form button[type=submit]').click());
  await page.locator('#add-route').click();
  await page.locator('#route-destination').selectOption('camera.zoom');
  session = await update(() => page.locator('#route-form button[type=submit]').click());
  const routeId = session.project.routing.routes[0].id;
  assert.equal(session.project.routing.routes[0].depth.authored.value, 0, 'new connections preserve the current output until their depth is set');
  await update(async () => { const input = page.getByLabel('Depth', { exact: true }); await input.fill('0.25'); await input.press('Tab'); });
  await page.waitForFunction(() => document.querySelector('#route-source-state')?.textContent === 'Valid' && document.querySelector('#route-after')?.textContent !== '—');
  assert.equal(await page.locator('#route-source-value').textContent(), '0.5');
  assert.notEqual(await page.locator('#route-before').textContent(), await page.locator('#route-after').textContent(), 'inspector shows the Rust-evaluated connection effect');
  await update(async () => { const input = page.getByLabel('Depth', { exact: true }); await input.fill('0'); await input.press('Tab'); });
  assert.equal((await state()).project.routing.routes[0].id, routeId);
  assert.match(await page.locator('#route-list').innerText(), /Zero depth/);
  await update(() => page.locator('#route-list button').click());
  assert.equal((await state()).project.routing.routes[0].bypassed, true);
  await update(() => page.locator('#undo').click());
  assert.equal((await state()).project.routing.routes[0].bypassed, false);
  await update(() => page.locator('#redo').click());
  assert.equal((await state()).project.routing.routes[0].bypassed, true);

  const audioAvailable = (await state()).capabilities.audio_decode;
  if (process.env.FRACTALSYNC_REQUIRE_AUDIO) assert.equal(audioAvailable, true, 'audio tools are required for this run');
  if (audioAvailable) {
    // A generated PCM fixture exercises the real upload, Rust RMS processor,
    // media identity and preparation path without depending on studio audio.
    const sampleRate = 48000, frames = sampleRate * 12;
    const wav = Buffer.alloc(44 + frames * 2);
    wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
    wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
    wav.writeUInt32LE(sampleRate, 24); wav.writeUInt32LE(sampleRate * 2, 28);
    wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(frames * 2, 40);
    for (let index = 0; index < frames; index++) wav.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 120 * index / sampleRate) * 3000), 44 + index * 2);
    await page.locator('#audio-file').setInputFiles({ name: 'Low test.wav', mimeType: 'audio/wav', buffer: wav });
    await page.locator('#source-dialog').waitFor({ state: 'visible' });
    await page.locator('#source-name').fill('Low RMS');
    await update(() => page.locator('#source-form button[type=submit]').click());
    const prepared = page.waitForResponse(response => response.url().endsWith('/api/prepare'));
    await page.locator('#prepare-audio').click();
    assert.equal((await prepared).status(), 200);
    await page.waitForFunction(() => document.querySelector('#workspace').getAttribute('aria-busy') === 'false');
    assert.equal((await state()).project.assets[0].name, 'Low test.wav');
    assert.equal(await page.locator('#audio-status').textContent(), 'Audio analysis is ready.');
    await page.locator('#add-route').click();
    await page.locator('#route-destination').selectOption('camera.zoom');
    session = await update(() => page.locator('#route-form button[type=submit]').click());
    audioRouteId = session.project.routing.routes.at(-1).id;
    await update(async () => { const input = page.getByLabel('Depth', { exact: true }); await input.fill('0.25'); await input.press('Tab'); });
    assert.equal((await state()).prepared, true, 'routing edits retain prepared audio');
    assert.equal(await page.locator('#audio-status').textContent(), 'Audio analysis is ready.');
  }

  await page.locator('#save-project').click();
  await page.locator('#save-name').fill('native-workflow.fractalsync');
  const savedResponse = page.waitForResponse(response => response.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click();
  assert.equal((await savedResponse).status(), 200);
  await page.waitForFunction(() => document.querySelector('#save-state').textContent.startsWith('Saved'));
  const saved = JSON.parse(await readFile(join(directory, 'native-workflow.fractalsync'), 'utf8'));
  assert.equal(saved.routing.routes[0].id, routeId);
  assert.deepEqual(saved.routing.parameters[0].authored.bezier.nodes.map(key => key.id), nodeIds);

  await page.locator('#open-project').click();
  await page.locator('.saved-file').filter({ hasText: 'native-workflow.fractalsync' }).click();
  await page.waitForFunction(() => !document.querySelector('#open-dialog').open);
  assert.deepEqual((await state()).project, saved);
  if (audioRouteId) {
    assert.equal((await state()).prepared, false, 'reopened audio requires preparation');
    assert.match(await page.locator('#audio-status').textContent(), /Prepare/);
    const withMissing = await state();
    withMissing.project.assets.push({ ...withMissing.project.assets[0], id: 'unrelated-missing-audio', name: 'Missing unused audio', location: 'missing-unused.wav' });
    const updated = await page.evaluate(async ({ project, revision }) => fetch('/api/update', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ project, revision }) }).then(response => response.status), withMissing);
    assert.equal(updated, 200);
    await page.reload();
    await page.waitForFunction(() => document.querySelector('#workspace').getAttribute('aria-busy') === 'false' && document.querySelector('#project-title').value);
    assert.match(await page.locator('#audio-assets').innerText(), /Missing unused audio/);
    assert.equal(await page.locator('#prepare-audio').isEnabled(), true, 'unused missing audio does not block analysis');
    const prepared = page.waitForResponse(response => response.url().endsWith('/api/prepare'));
    await page.locator('#prepare-audio').click();
    assert.equal((await prepared).status(), 200);
    await page.waitForFunction(() => document.querySelector('#workspace').getAttribute('aria-busy') === 'false');
  }

  const beforeInvalid = await state();
  await page.locator('#open-project').click();
  await page.locator('#project-file').setInputFiles({ name: 'invalid.fractalsync', mimeType: 'application/json', buffer: Buffer.from('{"format":"fractalsync","version":900}') });
  await page.locator('#error').waitFor({ state: 'visible' });
  assert.deepEqual((await state()).project, beforeInvalid.project);
  await page.locator('#open-dialog [data-close]').click();

  const downloaded = page.waitForEvent('download');
  await page.locator('#export').selectOption('performance');
  const download = await downloaded;
  assert.equal(await download.failure(), null);
  let body = '';
  for await (const chunk of await download.createReadStream()) body += chunk;
  const performance = JSON.parse(body);
  assert.ok(performance.frames.length > 1);
  if (audioRouteId) {
    const current = await state();
    const exportedFrame = performance.frames.find(frame => frame.time_seconds === 1);
    const preview = await page.evaluate(async revision => {
      const response = await fetch('/api/frame', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision, time_seconds: 1 }) });
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    }, current.revision);
    assert.deepEqual(exportedFrame, preview, 'reopened audio preview matches the exported Rust frame');
    assert.ok(preview.parameter_stacks['camera.zoom'].layers.some(layer => layer.route_id === audioRouteId && layer.after !== layer.before));
  }
  await page.locator('#dismiss-error').click();
  await page.locator('#lane-list button').filter({ hasText: 'Camera zoom' }).click();
  assert.deepEqual(errors, []);
  if (process.env.FRACTALSYNC_UI_SCREENSHOT) await page.screenshot({ path: process.env.FRACTALSYNC_UI_SCREENSHOT, fullPage: true });
  console.log('Native editor passed: empty New, stable Bézier and route IDs, zero depth/bypass, undo/redo, Save/Open, failed-open preservation, and Rust performance export.');
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
