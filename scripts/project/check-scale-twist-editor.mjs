// Native Rust + real Chromium checks for Scale/Twist authoring on the intrinsic Map Surface.
// Build fractalsync_project first. PLAYWRIGHT_EXECUTABLE_PATH selects Chromium.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-scale-twist-'));
const { server, origin } = await startServer({ directory, port: 0 });
let browser;
try {
  browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}), args: ['--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1100 } });
  page.setDefaultTimeout(60000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', async response => { if (response.status() >= 400 && response.url().includes('/api/')) console.error(response.url(), response.status(), await response.text().catch(() => 'Response closed during teardown')); });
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
    const count = (await state()).project.instrument.scale_twist_path.nodes.length;
    await page.locator(`#lane-list [data-lane-id="julia.${axis}"]`).click();
    await page.waitForFunction(count => document.querySelectorAll('#timeline .node').length === count, count);
  };
  const inspect = async () => {
    const { revision } = await state();
    return page.evaluate(async revision => {
      const response = await fetch('/api/map-authoring', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision, action: 'inspect', axis: 'scale' }) });
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    }, revision);
  };
  const nodeAt = (session, id) => session.project.instrument.scale_twist_path.nodes.find(node => node.id === id);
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
    const path = JSON.stringify(before.project.instrument.scale_twist_path);
    const preview = page.waitForResponse(response => {
      if (response.url().endsWith('/api/map-authoring') && response.status() >= 400) return true;
      if (!response.url().endsWith('/api/map-preview')) return false;
      const candidate = response.request().postDataJSON()?.scale_twist_path;
      return candidate && JSON.stringify(candidate) !== path;
    });
    await page.mouse.move(point.x + dx, point.y + dy);
    const response = await preview;
    assert.equal(response.status(), 200, await response.text());
    await readyMap();
    assert.deepEqual((await state()).project.instrument.scale_twist_path, before.project.instrument.scale_twist_path, 'The preview must not install a candidate.');
    return response.json();
  };

  await page.goto(origin); await idle();
  await page.locator('#new-project').click();
  await page.locator('#new-title').fill('Scale Twist fixture');
  await page.locator('#new-duration').fill('3');
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Scale Twist fixture'); await idle();
  await chooseMap('scale');
  await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  await page.locator('#time').fill('1'); await page.locator('#time').press('Tab');
  let session = await update(() => page.getByRole('button', { name: 'Add at playhead', exact: true }).click());
  assert.equal(session.project.version, 6);
  assert.equal(session.project.instrument.scale_twist_path.version, 'scale-twist-map-path/1');
  const nodeId = session.project.instrument.scale_twist_path.nodes[1].id;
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
  assert.notDeepEqual(nodeAt(session, nodeId).outgoing.scale_twist, nodeAt(before, nodeId).outgoing.scale_twist);
  assert.deepEqual(nodeAt(session, nodeId).scale_twist, nodeAt(before, nodeId).scale_twist);
  assert.equal(nodeAt(session, nodeId).time, nodeAt(before, nodeId).time);
  session = await update(() => page.locator('#undo').click()); await readyMap();
  assert.deepEqual(session.project.instrument.scale_twist_path, before.project.instrument.scale_twist_path);

  // All three views expose the same persisted control points. A control point
  // has its own time coordinate; neither component view invents a second path.
  const anchor = nodeAt(session, nodeId).scale_twist;
  session = await editNumber('Map node 2 outgoing scale', anchor[0] + .0003);
  session = await editNumber('Map node 2 outgoing twist', anchor[1] + .0002);
  const baseline = session.project.instrument.scale_twist_path;
  const projection = await inspect();
  const handles = projection.handles.filter(handle => handle.node_id === nodeId);
  const incoming = handles.find(handle => handle.side === 'incoming');
  const outgoing = handles.find(handle => handle.side === 'outgoing');
  assert(incoming.time_seconds < projection.nodes[1].time_seconds);
  assert(outgoing.time_seconds > projection.nodes[1].time_seconds);
  assert.deepEqual(outgoing.scale_twist, nodeAt(session, nodeId).outgoing.scale_twist);
  assert(!('jets' in nodeAt(session, nodeId)));
  await chooseMap('twist'); await readyMap();
  assert.deepEqual(await page.locator('#timeline .node').evaluateAll(nodes => nodes.map(node => node.dataset.key)), baseline.nodes.map(node => node.id));
  assert.equal(Number(await page.getByRole('spinbutton', { name: 'Map node 2 outgoing scale', exact: true }).inputValue()), anchor[0] + .0003);
  await chooseMap('scale'); await readyMap();

  // Freely moving the timeline control changes its time and one component.
  const timelineGrip = () => page.locator(`#timeline [data-node-id="${nodeId}"][data-side="outgoing"] .map-handle-grip`);
  before = await state(); point = await begin(timelineGrip());
  await move(point, 24, -3, before);
  session = await update(() => page.mouse.up()); await readyMap();
  assert.notEqual(nodeAt(session, nodeId).outgoing.scale_twist[0], nodeAt(before, nodeId).outgoing.scale_twist[0]);
  assert.equal(nodeAt(session, nodeId).outgoing.scale_twist[1], nodeAt(before, nodeId).outgoing.scale_twist[1]);
  assert.notEqual(nodeAt(session, nodeId).outgoing.time, nodeAt(before, nodeId).outgoing.time);
  assert.equal(nodeAt(session, nodeId).incoming.time, nodeAt(before, nodeId).incoming.time);
  assert.deepEqual(session.project.instrument.scale_twist_path.nodes.map(node => [node.id, node.time, node.scale_twist]), before.project.instrument.scale_twist_path.nodes.map(node => [node.id, node.time, node.scale_twist]));
  session = await update(() => page.locator('#undo').click()); await readyMap();
  assert.deepEqual(session.project.instrument.scale_twist_path, before.project.instrument.scale_twist_path, 'One undo restores the complete vector gesture.');

  // The spatial control edits both components while keeping its time fixed.
  before = await state();
  point = await begin(page.locator(`#map-preview [data-node-id="${nodeId}"][data-side="outgoing"] .map-handle-grip`));
  await move(point, 2, -2, before);
  session = await update(() => page.mouse.up()); await readyMap();
  assert.notEqual(nodeAt(session, nodeId).outgoing.scale_twist[0], nodeAt(before, nodeId).outgoing.scale_twist[0]);
  assert.notEqual(nodeAt(session, nodeId).outgoing.scale_twist[1], nodeAt(before, nodeId).outgoing.scale_twist[1]);
  assert.equal(nodeAt(session, nodeId).outgoing.time, nodeAt(before, nodeId).outgoing.time);
  assert.deepEqual(nodeAt(session, nodeId).scale_twist, nodeAt(before, nodeId).scale_twist);
  assert.equal(nodeAt(session, nodeId).time, nodeAt(before, nodeId).time);
  session = await update(() => page.locator('#undo').click()); await readyMap();
  assert.deepEqual(session.project.instrument.scale_twist_path, before.project.instrument.scale_twist_path);

  // Direct Map position editing updates both components at a fixed node time.
  before = await state(); point = await begin(mapNode());
  await move(point, 3, -2, before);
  session = await update(() => page.mouse.up()); await readyMap();
  assert.notEqual(nodeAt(session, nodeId).scale_twist[0], nodeAt(before, nodeId).scale_twist[0]);
  assert.notEqual(nodeAt(session, nodeId).scale_twist[1], nodeAt(before, nodeId).scale_twist[1]);
  assert.equal(nodeAt(session, nodeId).time, nodeAt(before, nodeId).time);
  session = await update(() => page.locator('#undo').click()); await readyMap();
  assert.deepEqual(session.project.instrument.scale_twist_path, before.project.instrument.scale_twist_path);

  // Every cancellation path discards the draft and keeps the selection view.
  for (const cancel of ['Escape', 'pointercancel', 'lostpointercapture', 'blur']) {
    before = await state(); point = await begin(mapNode(), { alt: true });
    await move(point, 2, -2, before);
    if (cancel === 'Escape') await page.keyboard.press('Escape');
    else if (cancel === 'blur') await page.evaluate(() => window.dispatchEvent(new Event('blur')));
    else await page.locator('[data-map-overlay]').dispatchEvent(cancel, { pointerId: 1, pointerType: 'mouse' });
    await page.mouse.up(); await page.keyboard.up('Alt'); await readyMap();
    assert.equal((await state()).revision, before.revision, `${cancel} must not create an edit.`);
    assert.deepEqual((await state()).project.instrument.scale_twist_path, before.project.instrument.scale_twist_path);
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

  // New-mode signals use the same authored coordinates and retain the area
  // stacks. The RMS source is decoded and prepared through the actual host.
  assert.equal(await page.locator('#lane-list [data-lane-id="julia.seed_real"]').count(), 0);
  assert.equal(await page.locator('#lane-list [data-lane-id="julia.seed_imag"]').count(), 0);
  assert(session.capabilities.audio_decode, 'This check requires the native decoder.');
  const sampleRate = 48000, sampleCount = sampleRate * 3;
  const wav = Buffer.alloc(44 + sampleCount * 2);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24); wav.writeUInt32LE(sampleRate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(sampleCount * 2, 40);
  for (let index = 0; index < sampleCount; index++) wav.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 120 * index / sampleRate) * 4000), 44 + index * 2);
  await page.locator('#audio-file').setInputFiles({ name: 'Scale Twist low RMS.wav', mimeType: 'audio/wav', buffer: wav });
  await page.locator('#source-dialog').waitFor({ state: 'visible' }); await idle();
  await page.locator('#source-name').fill('Low RMS');
  await update(() => page.locator('#source-form button[type=submit]').click());
  await page.locator('#add-route').click();
  const destinations = await page.locator('#route-destination option').evaluateAll(options => options.map(option => option.value));
  assert(destinations.includes('julia.scale') && destinations.includes('julia.twist'));
  assert(!destinations.includes('julia.seed_real') && !destinations.includes('julia.seed_imag') && !destinations.includes('julia.turn'));
  await page.locator('#route-destination').selectOption('julia.scale');
  session = await update(() => page.locator('#route-form button[type=submit]').click());
  const scaleRouteId = session.project.routing.routes.at(-1).id;
  assert.equal(session.project.routing.routes.at(-1).depth.unit, 'unitless');
  session = await editNumber('Depth', .004);
  await chooseMap('scale');
  await page.waitForFunction(() => document.querySelector('#timeline .authored-trace')?.getAttribute('d')?.includes('L'));
  assert((await page.locator('#timeline .authored-area').getAttribute('d')).length > 20);
  const prepared = page.waitForResponse(response => response.url().endsWith('/api/prepare'));
  await page.locator('#prepare-audio').click();
  const result = await prepared; assert.equal(result.status(), 200, await result.text()); await idle();

  await page.locator('#add-source').click();
  await page.locator('#source-name').fill('Signed Twist');
  await update(() => page.locator('#source-form button[type=submit]').click());
  await page.locator('#add-route').click();
  await page.locator('#route-destination').selectOption('julia.twist');
  session = await update(() => page.locator('#route-form button[type=submit]').click());
  const twistRouteId = session.project.routing.routes.at(-1).id;
  assert.equal(session.project.routing.routes.at(-1).depth.unit, 'radians');
  session = await editNumber('Depth', -.003);
  const frame = async time => {
    const { revision } = await state();
    return page.evaluate(async ({ revision, time_seconds }) => {
      const response = await fetch('/api/frame', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision, time_seconds }) });
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    }, { revision, time_seconds: time });
  };
  const driven = await frame(1);
  const scaleContribution = driven.scale_twist_projection.contributions.find(layer => layer.route_id === scaleRouteId);
  const twistContribution = driven.scale_twist_projection.contributions.find(layer => layer.route_id === twistRouteId);
  assert(scaleContribution.amount > 0 && twistContribution.amount < 0);
  assert(Math.abs(driven.parameters['julia.scale'] - driven.authored['julia.scale'] - scaleContribution.amount) < 1e-12);
  assert(Math.abs(driven.parameters['julia.twist'] - driven.authored['julia.twist'] - twistContribution.amount) < 1e-12);
  await chooseMap('scale');
  await page.waitForFunction(() => document.querySelectorAll('#timeline .drive-area[data-port=scale]').length === 1);
  assert.equal(await page.locator('#timeline .drive-area[data-port=twist]').count(), 0);
  await chooseMap('twist');
  await page.waitForFunction(() => document.querySelectorAll('#timeline .drive-area[data-port=twist]').length === 1);
  assert.equal(await page.locator('#timeline .drive-area[data-port=scale]').count(), 0);
  assert.equal(await page.locator(`#lane-list [data-lane-id="${scaleRouteId}"]`).count(), 1);
  assert.equal(await page.locator(`#lane-list [data-lane-id="${twistRouteId}"]`).count(), 1);

  // The selected lift and branch domain are explicit. Invalid edits are
  // transactional and never get clipped to an unrelated Map point.
  before = await state();
  const rejected = page.waitForResponse(response => response.url().endsWith('/api/map-authoring') && response.status() === 400);
  const invalidInput = page.getByRole('spinbutton', { name: 'Map node 2 scale', exact: true });
  await invalidInput.fill('0.1'); await invalidInput.press('Tab'); await rejected; await idle();
  assert.equal((await state()).revision, before.revision);
  assert.deepEqual((await state()).project, before.project);
  assert.match(await page.locator('#error-message').textContent(), /repelling|scale|domain/i);
  await page.locator('#dismiss-error').click();

  // Persistence retains authored control positions and times.
  const savedPath = (await state()).project.instrument.scale_twist_path;
  await page.locator('#save-project').click(); await page.locator('#save-name').fill('scale-twist.fractalsync');
  const save = page.waitForResponse(response => response.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click(); assert.equal((await save).status(), 200); await idle();
  const saved = JSON.parse(await readFile(join(directory, 'scale-twist.fractalsync'), 'utf8'));
  assert.deepEqual(saved.instrument.scale_twist_path, savedPath);
  assert(!('handles' in saved.instrument.scale_twist_path));
  assert(saved.instrument.scale_twist_path.nodes.every(node => !('jets' in node)));
  await page.locator('#open-project').click();
  await page.locator('.saved-file').filter({ hasText: 'scale-twist.fractalsync' }).click();
  await page.waitForFunction(() => !document.querySelector('#open-dialog').open); await idle();
  assert.deepEqual((await state()).project.instrument.scale_twist_path, savedPath);
  assert(await page.locator('#map-preview').isHidden());
  assert.deepEqual(errors, []);
  if (process.env.FRACTALSYNC_SCALE_TWIST_SCREENSHOT) {
    await chooseMap('scale');
    await page.getByRole('button', { name: 'Select Map node 2', exact: true }).click(); await readyMap();
    await page.screenshot({ path: process.env.FRACTALSYNC_SCALE_TWIST_SCREENSHOT, fullPage: true });
  }
  // Legacy coordinates remain explicit on load. Their route depths cannot
  // be reinterpreted as logarithmic scale or radians by changing a dropdown.
  const native = await inspect();
  const legacy = structuredClone((await state()).project);
  // A fixed sensitivity metric first existed in v5. Retain that historical
  // geometry while exercising the old Real/Imaginary coordinate workflow.
  legacy.version = 5; legacy.engine_version = 'fractalsync-project/5';
  legacy.instrument = { kind: 'julia', c_path: native.c_path };
  legacy.routing.routes = [];
  legacy.routing.parameters = legacy.routing.parameters.filter(parameter => parameter.id !== 'map.shore_permeability');
  const installLegacy = async value => {
    const current = await state();
    await page.evaluate(async ({ project, revision }) => {
      const response = await fetch('/api/update', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ project, revision }) });
      if (!response.ok) throw new Error(await response.text());
    }, { project: value, revision: current.revision });
    await page.reload(); await idle();
    await page.locator('#lane-list [data-lane-id="julia.seed_real"]').click();
    await page.getByRole('button', { name: 'Use Scale / Twist coordinates', exact: true }).waitFor({ state: 'visible' });
  };
  await installLegacy(legacy);
  const originalLegacy = structuredClone((await state()).project.instrument.c_path);
  assert(!('scale_twist_path' in (await state()).project.instrument));
  assert(await page.getByRole('button', { name: 'Use Scale / Twist coordinates', exact: true }).isEnabled());
  session = await update(() => page.getByRole('button', { name: 'Use Scale / Twist coordinates', exact: true }).click());
  await page.waitForFunction(() => document.querySelector('#selected-id').textContent === 'julia.scale');
  assert(session.project.instrument.scale_twist_path);
  assert(!session.project.instrument.c_path);
  assert.deepEqual(session.project.instrument.scale_twist_path.nodes.map(node => node.id), originalLegacy.nodes.map(node => node.id));
  session = await update(() => page.locator('#undo').click());
  assert.deepEqual(session.project.instrument.c_path, originalLegacy);
  session = await update(() => page.locator('#redo').click());
  assert(session.project.instrument.scale_twist_path);

  legacy.routing.routes = [{ id: 'legacy-scale', label: 'Original Scale depth', source_id: legacy.routing.sources[0].id, parameter_id: 'julia.scale', depth: { parameter_id: 'legacy-scale.depth', label: 'Depth', unit: 'complex_coordinate', bounds: { min: -.1, max: .1 }, authored: { kind: 'constant', value: 0 } }, bypassed: true }];
  await installLegacy(legacy);
  assert(await page.getByRole('button', { name: 'Use Scale / Twist coordinates', exact: true }).isDisabled(), 'Even bypassed historical routes retain their original depth meaning.');
  assert.match(await page.locator('#inspector-content').textContent(), /complex-coordinate depths/);
  assert.deepEqual((await state()).project.instrument.c_path, originalLegacy);
  assert.deepEqual(errors, []);
  console.log('Scale/Twist editor passed: shared intrinsic path, actual control points in both timeline coordinates and Mandelbrot, free handle time, fixed-time Map edits, persistent selection, atomic drafts, undo, four cancellations, stale response rejection, real RMS→Scale, signed Twist stacks, branch rejection, Save/Open, and explicit legacy conversion with route-unit protection.');
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
