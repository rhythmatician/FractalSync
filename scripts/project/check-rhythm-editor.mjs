// Actual Chromium + native Rust integration for semantic rhythmic sources.
// Build fractalsync_project first. No DSP or phase projection runs in this host.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-rhythm-editor-'));
const { server, origin } = await startServer({ directory, port: 0 });
let browser;
try {
  browser = await chromium.launch({
    headless: true,
    ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}),
    args: ['--enable-unsafe-swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1050 }, acceptDownloads: true });
  const errors = [];
  let updateRequests = 0;
  page.on('pageerror', error => errors.push(error.message));
  page.on('dialog', dialog => dialog.accept());
  page.on('request', request => { if (request.url().endsWith('/api/update')) updateRequests++; });
  const idle = () => page.waitForFunction(() => document.querySelector('#workspace')?.getAttribute('aria-busy') === 'false');
  const state = () => page.evaluate(() => fetch('/api/session').then(response => response.json()));
  const native = (path, data) => page.evaluate(async ({ path, data }) => {
    const response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
    if (!response.ok) throw Error(await response.text());
    return response.json();
  }, { path, data });
  const update = async action => {
    const response = page.waitForResponse(response => response.url().endsWith('/api/update') && response.request().method() === 'POST');
    await action();
    const result = await response;
    assert.equal(result.status(), 200, await result.text());
    await idle();
    return state();
  };
  const editNumber = (label, value) => update(async () => {
    const input = page.getByRole('spinbutton', { name: label, exact: true });
    await input.fill(String(value));
    await input.press('Tab');
  });
  const prepare = async () => {
    const response = page.waitForResponse(response => response.url().endsWith('/api/prepare'));
    await page.locator('#prepare-audio').click();
    const result = await response;
    assert.equal(result.status(), 200, await result.text());
    await idle();
    assert.equal((await state()).prepared, true);
    return result.json();
  };
  const seek = async time => {
    await page.locator('#time').fill(String(time));
    await page.locator('#time').press('Tab');
    await page.waitForFunction(time => Math.abs(Number(document.querySelector('#preview').dataset.sampleTime) - time) < 1e-8, time);
  };

  await page.goto(origin);
  await idle();
  await page.waitForFunction(() => document.querySelector('#preview-state').textContent === 'READY');
  assert.equal((await state()).capabilities.audio_decode, true, 'rhythm workflow requires ffmpeg and ffprobe');
  await page.locator('#new-project').click();
  await page.locator('#new-title').fill('Observed rhythm fixture');
  await page.locator('#new-duration').fill('12');
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Observed rhythm fixture');
  await idle();

  // Synthetic fixture generation belongs to this test only. Media decoding
  // and all inference, selection and reconstruction use the actual engine.
  const rate = 48000, frames = rate * 12;
  const wav = Buffer.alloc(44 + frames * 2);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(frames * 2, 40);
  for (let n = 0; n < frames; n++) {
    const t = n / rate;
    const sample = (0.3 + 0.15 * Math.cos(2 * Math.PI * 3 * t)) * Math.cos(2 * Math.PI * 1500 * t);
    wav.writeInt16LE(Math.round(sample * 32767), 44 + n * 2);
  }
  await page.locator('#audio-file').setInputFiles({ name: '3 Hz AM fixture.wav', mimeType: 'audio/wav', buffer: wav });
  await page.locator('#source-dialog').waitFor({ state: 'visible' });
  await page.locator('#source-type').selectOption('audio_rhythm');
  await page.locator('#source-name').fill('3 Hz observed rhythm');
  assert.equal(await page.locator('#source-rms-fields').isVisible(), false);
  assert.equal(await page.locator('#source-rhythm-fields').isVisible(), true);
  await page.locator('#source-rhythm-min-hz').fill('2.7');
  await page.locator('#source-rhythm-max-hz').fill('3.3');
  let session = await update(() => page.locator('#source-form button[type=submit]').click());
  const sourceId = session.project.source_bindings.find(binding => binding.provider.kind === 'audio_rhythm').source_id;
  const provider = () => state().then(session => session.project.source_bindings.find(binding => binding.source_id === sourceId).provider);
  const initial = await provider();
  assert.deepEqual(initial.config.selector, { source_id: 'canonical.temporal-modes', min_hz: 2.7, max_hz: 3.3, min_confidence: 0.2 });
  assert.equal(await page.getByRole('combobox', { name: 'Evidence profile', exact: true }).inputValue(), 'canonical.temporal-modes');
  assert.equal(initial.config.projection, 'normalized_cosine');
  assert(initial.config.smoothing_time_constant_seconds > 0);
  assert.equal(session.prepared, false);
  assert.equal(await page.locator('#prepare-audio').isEnabled(), true);
  await update(() => page.getByRole('combobox', { name: 'Evidence profile', exact: true }).selectOption('canonical.recent-temporal-modes'));
  assert.equal((await provider()).config.selector.source_id, 'canonical.recent-temporal-modes', 'recent evidence is an explicit authoring choice');
  await prepare();
  session = await state();
  const trace = await native('/api/trace', { revision: session.revision, start_seconds: 3, end_seconds: 11, points: 49 });
  const observed = trace.frames.find(frame => {
    const diagnostic = frame.source_diagnostics?.[sourceId];
    return ['acquired', 'tracking', 'reacquired'].includes(diagnostic?.selection?.status)
      && diagnostic.value > 0.05 && !diagnostic.ended;
  });
  assert(observed, 'the real canonical provider must publish usable observed rhythm for this fixture');
  await seek(observed.time_seconds);
  await page.waitForFunction(() => ['Acquired', 'Tracking', 'Reacquired'].includes(document.querySelector('#rhythm-selection-state')?.textContent));
  assert.notEqual(await page.locator('#rhythm-frequency').textContent(), '—');
  assert.notEqual(await page.locator('#rhythm-phase').textContent(), '—');
  assert.notEqual(await page.locator('#rhythm-observation').textContent(), '—');
  assert.notEqual(await page.locator('#rhythm-available').textContent(), '—');
  assert.notEqual(await page.locator('#rhythm-value').textContent(), '—');

  // A media source has no authored curve. Double-clicking its timeline must
  // not dispatch an invalid automation edit or mutate the document.
  const beforeDoubleClick = updateRequests;
  const timeline = await page.locator('#timeline').boundingBox();
  await page.mouse.dblclick(timeline.x + timeline.width * 0.6, timeline.y + timeline.height * 0.5);
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(resolve)));
  assert.equal(updateRequests, beforeDoubleClick);
  assert.deepEqual(errors, []);

  await page.locator('#add-route').click();
  await page.locator('#route-destination').selectOption('camera.zoom');
  session = await update(() => page.locator('#route-form button[type=submit]').click());
  const routeId = session.project.routing.routes[0].id;
  assert.equal(session.project.routing.routes[0].depth.authored.value, 0);
  assert.equal(session.prepared, true, 'adding a route retains analysis');
  await page.waitForFunction(() => ['Acquired', 'Tracking', 'Reacquired'].includes(document.querySelector('#route-rhythm-evidence')?.textContent));
  await seek(0);
  assert.equal(await page.locator('#route-source-state').textContent(), 'Silent');
  assert.equal(await page.locator('#route-rhythm-evidence').textContent(), 'Pending', 'an output of zero must not imply observed acoustic silence');
  await seek(observed.time_seconds);
  await editNumber('Depth', 0.25);
  await page.waitForFunction(() => document.querySelector('#route-after')?.textContent !== '—');
  assert.notEqual(await page.locator('#route-before').textContent(), await page.locator('#route-after').textContent());
  assert.equal((await state()).prepared, true, 'depth edits retain analysis');
  await update(() => page.locator('#route-list button').click());
  assert.equal((await state()).project.routing.routes[0].bypassed, true);
  assert.equal((await state()).prepared, true, 'bypass retains analysis');
  await update(() => page.locator('#route-list button').click());

  await page.locator('#source-list button').filter({ hasText: '3 Hz observed rhythm' }).click();
  session = await editNumber('Maximum rhythm frequency (Hz)', 3.4);
  assert.equal(session.prepared, false, 'semantic selector changes invalidate prepared audio');
  assert.equal(await page.locator('#rhythm-selection-state').textContent(), 'Not prepared');
  assert.equal(await page.locator('#rhythm-phase').textContent(), '—', 'selector changes must clear the previous phase even when the active route refuses preview');
  assert.equal(await page.locator('#rhythm-observation').textContent(), '—');
  await editNumber('Smoothing time constant (ms)', 8);
  assert.equal((await provider()).config.smoothing_time_constant_seconds, 0.008);
  await prepare();
  const savedProvider = await provider();
  assert.equal(JSON.stringify(savedProvider).includes('mode_id'), false, 'persist semantic criteria, not a tracked mode ID');

  await page.locator('#save-project').click();
  await page.locator('#save-name').fill('rhythm-workflow.fractalsync');
  const savedResponse = page.waitForResponse(response => response.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click();
  assert.equal((await savedResponse).status(), 200);
  await page.waitForFunction(() => document.querySelector('#save-state').textContent.startsWith('Saved'));
  const saved = JSON.parse(await readFile(join(directory, 'rhythm-workflow.fractalsync'), 'utf8'));
  assert.deepEqual(saved.source_bindings.find(binding => binding.source_id === sourceId).provider, savedProvider);
  assert.equal(saved.routing.routes[0].id, routeId);
  assert.equal(saved.routing.routes[0].bypassed, false);
  assert.equal(saved.routing.routes[0].depth.authored.value, 0.25);
  await page.locator('#open-project').click();
  await page.locator('.saved-file').filter({ hasText: 'rhythm-workflow.fractalsync' }).click();
  await page.waitForFunction(() => !document.querySelector('#open-dialog').open);
  await idle();
  assert.equal((await state()).prepared, false);
  assert.deepEqual(await provider(), savedProvider);
  const replayed = await prepare();
  assert(replayed.sources.some(source => source.source_id === sourceId && source.cache_hit), 'saved settings reopen through the native cache validation path');
  await seek(observed.time_seconds);
  assert.notEqual(await page.locator('#rhythm-value').textContent(), '—');

  const downloaded = page.waitForEvent('download');
  await page.locator('#export').selectOption('performance');
  const download = await downloaded;
  assert.equal(await download.failure(), null);
  let body = '';
  for await (const chunk of await download.createReadStream()) body += chunk;
  const performance = JSON.parse(body);
  const exported = performance.frames.find(frame => frame.time_seconds === 4);
  assert(exported, 'export contains the comparison time');
  const preview = await native('/api/frame', { revision: (await state()).revision, time_seconds: 4 });
  assert.deepEqual(exported, preview, 'reopened preview and export share the exact Rust frame and diagnostics');
  if (process.env.FRACTALSYNC_UI_SCREENSHOT) await page.screenshot({ path: process.env.FRACTALSYNC_UI_SCREENSHOT, fullPage: true });

  // Existing routes retain their explicitly saved legacy profile through
  // ordinary setting edits and Save/Open; changing profile is deliberate.
  await update(() => page.getByRole('combobox', { name: 'Evidence profile', exact: true }).selectOption('canonical.temporal-modes'));
  assert.equal((await state()).prepared, false, 'changing evidence profile invalidates preparation');
  await editNumber('Minimum confidence', 0.25);
  assert.equal((await provider()).config.selector.source_id, 'canonical.temporal-modes');
  await page.locator('#save-as').click();
  await page.locator('#save-name').fill('legacy-rhythm.fractalsync');
  const legacySaved = page.waitForResponse(response => response.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click();
  assert.equal((await legacySaved).status(), 200);
  await page.waitForFunction(() => !document.querySelector('#save-dialog').open);
  await idle();
  await page.locator('#open-project').click();
  await page.locator('.saved-file').filter({ hasText: 'legacy-rhythm.fractalsync' }).click();
  await page.waitForFunction(() => !document.querySelector('#open-dialog').open);
  await idle();
  assert.equal((await provider()).config.selector.source_id, 'canonical.temporal-modes');
  assert.equal(await page.getByRole('combobox', { name: 'Evidence profile', exact: true }).inputValue(), 'canonical.temporal-modes');
  assert.deepEqual(errors, []);
  console.log('Rhythm editor passed: PCM preparation, semantic selection and diagnostics, native phase projection, depth/bypass, preparation invalidation, Save/Open/cache replay, and preview/export parity.');
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
