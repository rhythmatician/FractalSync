// Real native editor, Rust planner and Chromium. No browser-side geometry.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';
import { legacyMapFixture } from './legacy-map-fixture.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-sensitivity-editor-'));
const { server, origin, workspace } = await startServer({ directory, port: 0 });
const permeabilityId = 'map.shore_permeability';
const delta = (a, b) => Math.hypot(...a.map((value, axis) => value - b[axis]));
let browser;
try {
  browser = await chromium.launch({ headless: true,
    ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}),
    args: ['--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1150 } });
  page.setDefaultTimeout(120000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('dialog', dialog => dialog.accept());
  const idle = () => page.waitForFunction(() => document.querySelector('#workspace')?.getAttribute('aria-busy') === 'false');
  const state = () => page.evaluate(() => fetch('/api/session').then(response => response.json()));
  const update = async action => {
    const response = page.waitForResponse(value => value.url().endsWith('/api/update') ||
      (value.status() >= 400 && /\/api\/(map-authoring|bezier-authoring|landmark-authoring)$/.test(value.url())));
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
  const frame = time_seconds => workspace.transaction(() => workspace.frame({ revision: workspace.revision, time_seconds }));
  const seek = async time => {
    const revision = (await state()).revision;
    await page.locator('#time').fill(String(time)); await page.locator('#time').press('Tab');
    await page.waitForFunction(({ time, revision }) => {
      const canvas = document.querySelector('#preview');
      return Number(canvas.dataset.sampleTime) === time && Number(canvas.dataset.revision) === revision;
    }, { time, revision });
  };

  await page.goto(origin); await idle();
  await page.locator('#new-project').click();
  await page.locator('#new-title').fill('Integrated choreography');
  await page.locator('#new-duration').fill('4');
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Integrated choreography');
  await idle();
  let session = await state();
  assert.equal(session.project.version, 7);
  assert(session.project.instrument.scale_twist_path.geometry.sensitivity_metric);
  assert.equal(await page.locator('#selected-id').textContent(), 'julia.scale');
  assert.deepEqual(await page.locator('#lane-list .lane-button').evaluateAll(nodes => nodes.slice(0, 3).map(node => node.dataset.laneId)),
    ['julia.scale', 'julia.twist', permeabilityId]);
  assert.equal(await page.locator('#path-geometry').textContent(), 'Sensitivity geometry');
  assert.equal(await page.locator('#shore-permeability').isVisible(), true);
  assert.equal(await page.getByRole('combobox', { name: /metric|geometry/i }).count(), 0);

  await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  session = await state();
  const end = session.project.instrument.scale_twist_path.nodes[1].scale_twist;
  await editNumber('Map node 2 scale', end[0] - .15);
  session = await editNumber('Map node 2 twist', end[1] - .08);
  const path = structuredClone(session.project.instrument.scale_twist_path);
  await page.locator('#seed-imag').click();
  await page.waitForFunction(() => document.querySelectorAll('#timeline .node').length === 2);
  assert.deepEqual(await page.locator('#timeline .node').evaluateAll(nodes => nodes.map(node => node.dataset.key)), path.nodes.map(node => node.id));

  await page.locator('#shore-permeability').click();
  assert.match(await page.locator('#inspector-content').textContent(), /Higher permeability/);
  await editNumber('Value', .2);
  const before = await frame(1.75);
  await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  session = await editNumber('Node 2 value', 2);
  const authored = session.project.routing.parameters.find(value => value.id === permeabilityId).authored;
  assert.equal(authored.kind, 'bezier');
  assert.equal(authored.bezier.coordinate, 'natural_log');
  const automated = await frame(1.75);
  assert(delta(before.c_projection.authored, automated.c_projection.authored) > 1e-9);
  assert.deepEqual(session.project.instrument.scale_twist_path, path);
  await update(() => page.locator('#undo').click());
  assert.deepEqual((await frame(1.75)).c_projection, before.c_projection);
  await update(() => page.locator('#redo').click());
  assert.deepEqual((await frame(1.75)).c_projection, automated.c_projection);

  await page.locator('#add-source').click();
  await page.locator('#source-name').fill('Permeability gesture');
  await update(() => page.locator('#source-form button[type=submit]').click());
  await page.locator('#add-route').click();
  await page.locator('#route-destination').selectOption(permeabilityId);
  await update(() => page.locator('#route-form button[type=submit]').click());
  session = await editNumber('Depth', .5);
  const route = session.project.routing.routes.at(-1);
  assert.equal(route.parameter_id, permeabilityId);
  const routed = await frame(1.75);
  assert(routed.parameters[permeabilityId] > routed.authored[permeabilityId]);
  assert(delta(routed.c_projection.authored, automated.c_projection.authored) > 1e-9);
  await seek(1.75);
  assert(Math.abs(Number(await page.locator('#shore-permeability-value').textContent()) - routed.parameters[permeabilityId]) < 1e-5);

  await seek(.25);
  await page.locator('#landmark-duration').fill('0.25');
  await page.locator('#landmark-select').click();
  await page.getByRole('button', { name: 'Select Marked fixed point', exact: true }).click();
  session = await update(() => page.locator('#landmark-latch').click());
  assert.equal(session.project.landmark_camera.events[0].target.landmark, 'marked_fixed_point');
  await seek(1.75);
  const expected = await frame(1.75);
  assert.equal(expected.camera_tracking.reference.landmark, 'marked_fixed_point');
  await seek(3.1); await seek(.1); await seek(1.75);
  assert.deepEqual(await frame(1.75), expected);
  if (process.env.FRACTALSYNC_EDITOR_SCREENSHOT) await page.screenshot({ path: process.env.FRACTALSYNC_EDITOR_SCREENSHOT, fullPage: true });
  await page.locator('#save-project').click();
  await page.locator('#save-name').fill('Integrated choreography');
  await page.locator('#save-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#save-state').textContent.startsWith('Saved'));
  const saved = JSON.parse(await readFile(join(directory, 'Integrated choreography.fractalsync'), 'utf8'));
  assert.deepEqual(saved.instrument.scale_twist_path, path);
  assert.equal(saved.routing.parameters.find(value => value.id === permeabilityId).authored.kind, 'bezier');
  const output = await workspace.transaction(() => workspace.export('performance', { fps: 4 }));
  assert.deepEqual(JSON.parse(await readFile(output, 'utf8')).frames[7], expected);

  // Old documents keep their interpretation until the author chooses the
  // one-way adoption action. It is a normal undoable authored transaction.
  const legacy = legacyMapFixture(saved);
  legacy.title = 'Legacy choreography';
  delete legacy.landmark_camera;
  await page.locator('#project-file').setInputFiles({ name: 'legacy.fractalsync', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(legacy)) });
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Legacy choreography');
  await idle();
  const historical = structuredClone((await state()).project.instrument);
  assert.equal(await page.locator('#shore-permeability').isHidden(), true);
  assert.equal(await page.locator('#adopt-sensitivity').isVisible(), true);
  session = await update(() => page.locator('#adopt-sensitivity').click());
  assert(session.project.instrument.scale_twist_path.geometry.sensitivity_metric);
  assert.equal(await page.locator('#selected-id').textContent(), 'julia.scale');
  assert.equal(await page.locator('#adopt-sensitivity').isHidden(), true);
  assert.equal(await page.locator('#shore-permeability').isVisible(), true);
  await update(() => page.locator('#undo').click());
  assert.deepEqual((await state()).project.instrument, historical);
  assert.equal(await page.locator('#adopt-sensitivity').isVisible(), true);
  await update(() => page.locator('#redo').click());
  assert.equal(await page.locator('#adopt-sensitivity').isHidden(), true);
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ result: 'passed', defaultSensitivity: true, sharedScaleTwist: true,
    permeabilityAutomationAndRouting: true, undoRedo: true, landmarkTracking: true, exactSeekAndExport: true, legacyAdoption: true }));
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
