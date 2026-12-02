// Real Chromium + Rust regression for native jets, musical clocks and DSP lanes.
// Build fractalsync_project first. PLAYWRIGHT_EXECUTABLE_PATH can select Chromium.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';
import { legacyMapFixture } from './legacy-map-fixture.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-advanced-editor-'));
const { server, origin } = await startServer({ directory, port: 0 });
let browser;
try {
  browser = await chromium.launch({
    headless: true,
    ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}),
    args: ['--enable-unsafe-swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('dialog', dialog => dialog.accept());
  const idle = () => page.waitForFunction(() => document.querySelector('#workspace')?.getAttribute('aria-busy') === 'false');
  const state = () => page.evaluate(() => fetch('/api/session').then(response => response.json()));
  const update = async (action, expectedStatus = 200) => {
    const response = page.waitForResponse(response => response.url().endsWith('/api/update') && response.request().method() === 'POST');
    await action();
    const result = await response;
    assert.equal(result.status(), expectedStatus, await result.text());
    await idle();
    return state();
  };
  const editNumber = (name, value, expectedStatus) => update(async () => {
    const input = page.getByRole('spinbutton', { name, exact: true });
    await input.fill(String(value));
    await input.press('Tab');
  }, expectedStatus);
  const parameter = (session, id) => session.project.routing.parameters.find(item => item.id === id);
  const chooseParameter = async id => {
    const session = await state();
    const label = session.registry.find(item => item.id === id).label;
    await page.locator('#lane-list button').filter({ hasText: label }).click();
  };
  const frame = async time => {
    const session = await state();
    return page.evaluate(async ({ revision, time_seconds }) => {
      const response = await fetch('/api/frame', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision, time_seconds }) });
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    }, { revision: session.revision, time_seconds: time });
  };
  const near = (actual, expected) => assert(Math.abs(actual - expected) < 2e-10 * Math.max(1, Math.abs(expected)), `${actual} != ${expected}`);
  // Legacy Hermite authoring stays available on explicitly loaded legacy data.
  // Ordinary Automate now creates Bézier controls in the natural coordinate.
  const loadLegacySpline = async (id, kind = 'parameter') => {
    await page.evaluate(async ({ id, kind }) => {
      const current = await fetch('/api/session').then(response => response.json());
      const response = await fetch('/api/authoring', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision: current.revision, authored_id: id, action: 'convert', clock: 'song_seconds', coordinate: 'linear', continuation: 'hold', id_prefix: `${id}.legacy-fixture` }) });
      if (!response.ok) throw new Error(await response.text());
      const authored = await response.json(), project = current.project;
      if (kind === 'parameter') project.routing.parameters.find(value => value.id === id).authored = authored;
      else {
        const entry = current.registry.find(value => value.id === id), provider = project.source_bindings.find(value => value.source_id === entry.owner).provider;
        provider.automation ??= {};
        provider.automation[entry.target.setting] = { bounds: entry.preferred_bounds, authored };
      }
      project.workspace.selected = { kind, id };
      const installed = await fetch('/api/update', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision: current.revision, project }) });
      if (!installed.ok) throw new Error(await installed.text());
    }, { id, kind });
    await page.reload(); await idle();
    await page.locator('.legacy-spline-controls summary').click();
    return state();
  };

  await page.goto(origin);
  await idle();
  await page.waitForFunction(() => document.querySelector('#preview-state').textContent === 'READY');
  await page.locator('#new-project').click();
  await page.locator('#new-title').fill('Advanced authoring fixture');
  await page.locator('#new-duration').fill('8');
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Advanced authoring fixture');
  await idle();

  // This check retains the historical Cartesian projection and Hermite UX.
  // New-project Scale/Twist behavior has its own actual-browser regression.
  const legacyState = await state();
  await page.evaluate(async ({ revision, project }) => {
    const response = await fetch('/api/update', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ revision, project }) });
    if (!response.ok) throw Error(await response.text());
  }, { revision:legacyState.revision, project:legacyMapFixture(legacyState.project) });
  await page.reload(); await idle();

  // A newly registered renderer control must reach the actual shader, not just
  // appear in metadata and exported frames. Capture only the WebGL canvas.
  await chooseParameter('julia.seed_real');
  const initialPixels = await page.locator('#preview').evaluate(canvas => canvas.toDataURL());
  await editNumber('Real value', -0.4);
  near((await frame(0)).parameters['julia.seed_real'], -0.4);
  await page.waitForFunction(before => document.querySelector('#preview').toDataURL() !== before, initialPixels);

  await chooseParameter('camera.zoom');
  let session = await loadLegacySpline('camera.zoom');
  let spline = parameter(session, 'camera.zoom').authored.spline;
  const originalIds = spline.nodes.map(node => node.id);
  assert.equal(spline.continuation, 'hold');
  assert.equal(spline.time_coordinate, 'song_seconds');
  session = await editNumber('Node 2 value', 4);
  await page.getByRole('button', { name: 'Select node 1', exact: true }).click();

  // Rejection must preserve both the saved project and the inspector value.
  const beforeRejected = structuredClone((await state()).project);
  session = await editNumber('Node 1 velocity', 0.05, 400);
  assert.deepEqual(session.project, beforeRejected);
  assert.equal(await page.getByRole('spinbutton', { name: 'Node 1 velocity', exact: true }).inputValue(), '0');
  assert.match(await page.locator('#error-message').textContent(), /hold continuation/i);
  await page.locator('#dismiss-error').click();

  await update(() => page.getByLabel('Spline continuation', { exact: true }).selectOption('taylor'));
  await editNumber('Node 1 velocity', 0.05);
  await editNumber('Node 1 acceleration', 0.005);
  session = await editNumber('Node 1 jerk', 0.0005);
  assert.deepEqual(parameter(session, 'camera.zoom').authored.spline.nodes.map(node => node.id), originalIds);
  const beforeCoordinateChange = parameter(session, 'camera.zoom').authored.spline.nodes[0];
  session = await update(() => page.getByLabel('Spline coordinate', { exact: true }).selectOption('natural_log'));
  spline = parameter(session, 'camera.zoom').authored.spline;
  near(spline.nodes[0].value, Math.log(beforeCoordinateChange.value));
  near(spline.nodes[1].value, Math.log(4));
  const beforeClockChange = structuredClone(spline.nodes[0]);
  session = await update(() => page.getByLabel('Spline clock', { exact: true }).selectOption('score_quarter_notes'));
  spline = parameter(session, 'camera.zoom').authored.spline;
  assert.equal(spline.nodes[1].time, 16);
  near(spline.nodes[0].velocity, beforeClockChange.velocity / 2);
  near(spline.nodes[0].acceleration, beforeClockChange.acceleration / 4);
  near(spline.nodes[0].jerk, beforeClockChange.jerk / 8);
  assert.deepEqual(spline.nodes.map(node => node.id), originalIds);

  // Add at playhead obtains the complete analytic jet from Rust. It must split
  // the curve without changing the physical samples on either side.
  const sampleTimes = [0, 1.1, 3, 5.7, 8];
  const beforeInsertion = await Promise.all(sampleTimes.map(frame));
  await page.locator('#time').fill('3');
  await page.locator('#time').press('Tab');
  session = await update(() => page.getByRole('button', { name: 'Add at playhead', exact: true }).click());
  spline = parameter(session, 'camera.zoom').authored.spline;
  assert.equal(spline.nodes.length, 3);
  assert.equal(spline.nodes[1].time, 6);
  assert.notEqual(spline.nodes[1].velocity, 0);
  assert.equal(spline.nodes[0].id, originalIds[0]);
  assert.equal(spline.nodes[2].id, originalIds[1]);
  const afterInsertion = await Promise.all(sampleTimes.map(frame));
  for (let index = 0; index < sampleTimes.length; index++) near(afterInsertion[index].parameters['camera.zoom'], beforeInsertion[index].parameters['camera.zoom']);

  const beforeZero = structuredClone(spline.nodes[1]);
  session = await update(() => page.getByRole('button', { name: 'Zero derivatives for node 2', exact: true }).click());
  const zeroed = parameter(session, 'camera.zoom').authored.spline.nodes[1];
  assert.deepEqual([zeroed.velocity, zeroed.acceleration, zeroed.jerk], [0, 0, 0]);
  session = await update(() => page.locator('#undo').click());
  assert.deepEqual(parameter(session, 'camera.zoom').authored.spline.nodes[1], beforeZero, 'one undo restores the whole jet');
  await page.getByRole('spinbutton', { name: 'Seek to quarter-note position', exact: true }).fill('8');
  await page.getByRole('spinbutton', { name: 'Seek to quarter-note position', exact: true }).press('Tab');
  await page.waitForFunction(() => Number(document.querySelector('#time').value) === 4);

  let checkedDsp = false;
  if ((await state()).capabilities.audio_decode) {
    const sampleRate = 48000, frames = sampleRate * 8;
    const wav = Buffer.alloc(44 + frames * 2);
    wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
    wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
    wav.writeUInt32LE(sampleRate, 24); wav.writeUInt32LE(sampleRate * 2, 28);
    wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(frames * 2, 40);
    for (let index = 0; index < frames; index++) wav.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 120 * index / sampleRate) * 3000), 44 + index * 2);
    await page.locator('#audio-file').setInputFiles({ name: 'Advanced fixture.wav', mimeType: 'audio/wav', buffer: wav });
    await page.locator('#source-dialog').waitFor({ state: 'visible' });
    await idle();
    await page.locator('#source-name').fill('Spline DSP fixture');
    session = await update(() => page.locator('#source-form button[type=submit]').click());
    const sourceId = session.project.source_bindings.find(item => item.provider.kind === 'audio_rms').source_id;
    const gainDescriptor = session.registry.find(item => item.owner === sourceId && item.target.setting === 'normalization_gain');
    await page.getByRole('button', { name: `Edit ${gainDescriptor.label}`, exact: true }).click();
    await loadLegacySpline(gainDescriptor.id, 'dsp');
    session = await editNumber('Node 2 value', 8);
    const automation = session.project.source_bindings.find(item => item.source_id === sourceId).provider.automation.normalization_gain;
    assert.equal(automation.authored.kind, 'spline');
    assert.equal(automation.authored.spline.nodes[1].value, 8);
    const prepared = page.waitForResponse(response => response.url().endsWith('/api/prepare'));
    await page.locator('#prepare-audio').click();
    const result = await prepared;
    assert.equal(result.status(), 200, await result.text());
    await idle();
    near((await frame(4)).authored[gainDescriptor.id], 6);
    await page.getByRole('button', { name: 'Back to RMS source', exact: true }).click();
    const windowDescriptor = session.registry.find(item => item.owner === sourceId && item.target.setting === 'rms_window_seconds');
    await page.getByRole('button', { name: `Edit ${windowDescriptor.label}`, exact: true }).click();
    assert.equal(await page.getByRole('button', { name: 'Derivatives…', exact: true }).count(), 0);
    assert(await page.getByRole('button', { name: 'Automate', exact: true }).isDisabled());
    checkedDsp = true;
  }

  await chooseParameter('camera.zoom');
  await page.locator('#save-project').click();
  await page.locator('#save-name').fill('advanced-authoring.fractalsync');
  const savedResponse = page.waitForResponse(response => response.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click();
  const savedResult = await savedResponse;
  assert.equal(savedResult.status(), 200, await savedResult.text());
  await idle();
  const saved = JSON.parse(await readFile(join(directory, 'advanced-authoring.fractalsync'), 'utf8'));
  assert.equal(parameter({ project: saved }, 'camera.zoom').authored.spline.time_coordinate, 'score_quarter_notes');
  const stableNodes = structuredClone(parameter({ project: saved }, 'camera.zoom').authored.spline.nodes);
  await page.locator('#open-project').click();
  await page.locator('.saved-file').filter({ hasText: 'advanced-authoring.fractalsync' }).click();
  await page.waitForFunction(() => !document.querySelector('#open-dialog').open);
  await idle();
  assert.deepEqual((await state()).project, saved);
  assert.deepEqual(parameter(await state(), 'camera.zoom').authored.spline.nodes, stableNodes);
  assert.deepEqual(errors, []);
  if (process.env.FRACTALSYNC_ADVANCED_UI_SCREENSHOT) await page.screenshot({ path: process.env.FRACTALSYNC_ADVANCED_UI_SCREENSHOT, fullPage: true });
  console.log(`Advanced native editor passed: shader pixels, Hermite derivatives, invalid-edit rollback, Taylor/log/score conversions, analytic insertion, atomic zero/undo, score seeking, Save/Open${checkedDsp ? ', DSP spline preparation and static-window eligibility' : ' (DSP skipped: audio decode unavailable)'}.`);
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
