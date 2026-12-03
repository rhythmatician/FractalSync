// Native Rust + real Chromium contract for natural-coordinate Bézier editing.
// Build fractalsync_project first. PLAYWRIGHT_EXECUTABLE_PATH selects Chromium.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-bezier-editor-'));
const { server, origin } = await startServer({ directory, port: 0 });
let browser;
try {
  browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}), args: ['--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1100 } });
  page.setDefaultTimeout(60000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('dialog', dialog => dialog.accept());
  const idle = () => page.waitForFunction(() => document.querySelector('#workspace')?.getAttribute('aria-busy') === 'false');
  const state = () => page.evaluate(() => fetch('/api/session').then(response => response.json()));
  const authored = (session, id = 'color.brightness') => session.project.routing.parameters.find(value => value.id === id).authored;
  const near = (actual, expected, tolerance = 1e-9) => assert(Math.abs(actual - expected) < tolerance, `${actual} != ${expected}`);
  const api = (path, values) => page.evaluate(async ({ path, values }) => {
    const response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values) });
    if (!response.ok) throw new Error(await response.text());
    return response.json();
  }, { path, values });
  const update = async action => {
    const response = page.waitForResponse(response => response.url().endsWith('/api/update') && response.request().method() === 'POST');
    await action(); const result = await response;
    assert.equal(result.status(), 200, await result.text()); await idle(); return state();
  };
  const editNumber = (name, value) => update(async () => {
    const input = page.getByRole('spinbutton', { name, exact: true });
    await input.fill(String(value)); await input.press('Tab');
  });
  const choose = async id => {
    await page.locator(`#lane-list [data-lane-id="${id}"]`).click();
    await page.waitForFunction(id => document.querySelector('#selected-id').textContent === id, id);
    if (authored(await state(), id).kind === 'bezier') await page.waitForFunction(() => document.querySelectorAll('#timeline .node').length > 0);
  };
  const center = async locator => {
    const bounds = await locator.boundingBox(); assert(bounds);
    return { x: bounds.x + bounds.width / 2, y: bounds.y + bounds.height / 2 };
  };
  const grip = () => page.locator('#timeline [data-bezier-handle][data-side="outgoing"] .map-handle-grip').first();
  const begin = async () => {
    const point = await center(grip()); await page.mouse.move(point.x, point.y); await page.mouse.down(); return point;
  };
  const previewMove = async (point, dx, dy) => {
    const response = page.waitForResponse(response => response.url().endsWith('/api/bezier-authoring') && response.request().postDataJSON()?.action === 'handle');
    await page.mouse.move(point.x + dx, point.y + dy);
    const result = await response; assert.equal(result.status(), 200, await result.text());
    const draft = await result.json();
    await page.waitForFunction(() => document.querySelector('#timeline .authored-trace')?.getAttribute('d')?.includes('L'));
    return draft;
  };

  await page.goto(origin); await idle();
  await page.locator('#new-project').click();
  await page.locator('#new-title').fill('Bézier authoring fixture');
  await page.locator('#new-duration').fill('8');
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => document.querySelector('#project-title').value === 'Bézier authoring fixture'); await idle();
  await choose('color.brightness');
  let session = await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  assert.equal(authored(session).kind, 'bezier');
  assert.equal(authored(session).bezier.coordinate, 'linear');
  assert.equal(await page.getByRole('button', { name: 'Derivatives…', exact: true }).count(), 0);
  await editNumber('Node 2 value', .7);
  await page.getByRole('button', { name: 'Select node 1', exact: true }).click();
  await editNumber('Node 1 outgoing value', .47);

  // Drive bands remain above the authored base during a native curve preview.
  await page.locator('#add-source').click();
  await page.locator('#source-name').fill('Bézier drive fixture');
  await update(() => page.locator('#source-form button[type=submit]').click());
  await page.locator('#add-route').click();
  await page.locator('#route-destination').selectOption('color.brightness');
  await update(() => page.locator('#route-form button[type=submit]').click());
  await editNumber('Depth', .1);
  await choose('color.brightness');
  await page.getByRole('button', { name: 'Select node 1', exact: true }).click();
  await page.waitForFunction(() => document.querySelectorAll('#timeline [data-bezier-handle]').length > 0);
  let before = await state();
  const trace = await api('/api/trace', { revision: before.revision, start_seconds: 0, end_seconds: 8, points: 420 });
  const originalFrames = Array.isArray(trace) ? trace : trace.frames;
  const original = authored(before).bezier.nodes[0];
  const anchor = await center(page.locator('#timeline .node').first());
  let point = await begin();
  const draft = await previewMove(point, (point.x - anchor.x) * .2, (point.y - anchor.y) * .2);
  assert.equal((await state()).revision, before.revision, 'A preview must not install the draft.');
  assert.deepEqual((await state()).project, before.project);
  const moved = draft.authored.bezier.nodes[0];
  assert.notEqual(moved.outgoing.time, original.outgoing.time, 'Horizontal reach is editable.');
  near((moved.outgoing.value - moved.value) / (moved.outgoing.time - moved.time), (original.outgoing.value - original.value) / (original.outgoing.time - original.time), 2e-4);
  assert(draft.frames.some((frame, i) => Math.abs(frame.authored['color.brightness'] - originalFrames[i].authored['color.brightness']) > 1e-5), 'Changing reach at the same slope must change the actual compiled curve.');
  assert(draft.frames.some(frame => frame.parameter_stacks?.['color.brightness']?.layers.length));
  session = await update(() => page.mouse.up());
  assert.deepEqual(authored(session), draft.authored);
  session = await update(() => page.locator('#undo').click());
  assert.deepEqual(authored(session), authored(before), 'One undo restores the whole gesture.');
  session = await update(() => page.locator('#redo').click());
  assert.deepEqual(authored(session), draft.authored);
  await update(() => page.locator('#undo').click());

  for (const cancel of ['Escape', 'pointercancel', 'lostpointercapture', 'blur']) {
    before = await state(); point = await begin();
    await previewMove(point, 5, -1);
    if (cancel === 'Escape') await page.keyboard.press('Escape');
    else if (cancel === 'blur') await page.evaluate(() => window.dispatchEvent(new Event('blur')));
    else await page.locator('#timeline').dispatchEvent(cancel, { pointerId: 1, pointerType: 'mouse' });
    await page.mouse.up();
    assert.equal((await state()).revision, before.revision, `${cancel} must discard the draft.`);
    assert.deepEqual((await state()).project, before.project);
  }

  // A delayed draft cannot paint the old curve after cancellation and a lane
  // change. This exercises the asynchronous guard, not just pointer cleanup.
  before = await state();
  let release;
  const blocked = new Promise(resolve => { release = resolve; });
  await page.route('**/api/bezier-authoring', async route => {
    if (route.request().postDataJSON()?.action === 'handle') await blocked;
    await route.continue();
  });
  point = await begin();
  const started = page.waitForRequest(request => request.url().endsWith('/api/bezier-authoring') && request.postDataJSON()?.action === 'handle');
  await page.mouse.move(point.x + 5, point.y - 1); await started;
  await page.keyboard.press('Escape'); await page.mouse.up();
  await choose('camera.zoom');
  const late = page.waitForResponse(response => response.url().endsWith('/api/bezier-authoring') && response.request().postDataJSON()?.action === 'handle');
  release(); await late; await page.unroute('**/api/bezier-authoring');
  assert.equal((await state()).revision, before.revision);
  assert.equal(await page.locator('#selected-id').textContent(), 'camera.zoom');
  assert.equal(await page.locator('#timeline [data-bezier-handle]').count(), 0);
  await choose('color.brightness');
  await page.getByRole('button', { name: 'Select node 1', exact: true }).click();
  await page.waitForFunction(() => document.querySelector('#timeline [data-bezier-handle]'));

  // An invalid control cannot alter project data or create undo history.
  before = await state();
  const rejected = page.waitForResponse(response => response.url().endsWith('/api/bezier-authoring') && response.status() === 400);
  const timeInput = page.getByRole('spinbutton', { name: 'Node 1 outgoing time', exact: true });
  await timeInput.fill('0'); await timeInput.press('Tab'); await rejected; await idle();
  assert.deepEqual((await state()).project, before.project);
  assert.equal(Number(await timeInput.inputValue()), authored(before).bezier.nodes[0].outgoing.time);
  await page.locator('#dismiss-error').click();

  await choose('camera.zoom');
  session = await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  assert.equal(authored(session, 'camera.zoom').bezier.coordinate, 'natural_log');
  session = await editNumber('Node 2 value', 8);
  near(authored(session, 'camera.zoom').bezier.nodes[1].value, Math.log(8));
  await page.getByRole('button', { name: 'Select node 1', exact: true }).click();
  session = await editNumber('Node 1 outgoing value', 2);
  near(authored(session, 'camera.zoom').bezier.nodes[0].outgoing.value, Math.log(2));
  const ids = authored(session, 'camera.zoom').bezier.nodes.map(node => node.id);
  const controls = structuredClone(authored(session, 'camera.zoom').bezier.nodes);
  session = await update(() => page.getByRole('combobox', { name: 'Bézier clock', exact: true }).selectOption('score_quarter_notes'));
  assert.deepEqual(authored(session, 'camera.zoom').bezier.nodes.map(node => node.id), ids);
  near(authored(session, 'camera.zoom').bezier.nodes[0].outgoing.time, controls[0].outgoing.time * 2);
  near(Number(await page.getByRole('spinbutton', { name: 'Node 1 outgoing time', exact: true }).inputValue()), controls[0].outgoing.time);
  assert.equal(await page.getByRole('spinbutton', { name: /jerk|acceleration|velocity/i }).count(), 0);

  await choose('camera.rotation');
  session = await update(() => page.getByRole('button', { name: 'Automate', exact: true }).click());
  assert.equal(authored(session, 'camera.rotation').bezier.coordinate, 'unwrapped_radians');
  session = await editNumber('Node 2 value', Math.PI * 6);
  near(authored(session, 'camera.rotation').bezier.nodes[1].value, Math.PI * 6);

  await choose('camera.zoom');
  const savedAuthored = authored(await state(), 'camera.zoom');
  await page.locator('#save-project').click(); await page.locator('#save-name').fill('bezier-controls.fractalsync');
  const savedResponse = page.waitForResponse(response => response.url().endsWith('/api/save'));
  await page.locator('#save-form button[type=submit]').click();
  assert.equal((await savedResponse).status(), 200); await idle();
  const saved = JSON.parse(await readFile(join(directory, 'bezier-controls.fractalsync'), 'utf8'));
  assert.deepEqual(authored({ project: saved }, 'camera.zoom'), savedAuthored);
  assert(savedAuthored.bezier.nodes.every(node => !('velocity' in node) && !('acceleration' in node) && !('jerk' in node)));
  await page.locator('#open-project').click();
  await page.locator('.saved-file').filter({ hasText: 'bezier-controls.fractalsync' }).click();
  await page.waitForFunction(() => !document.querySelector('#open-dialog').open); await idle();
  assert.deepEqual(authored(await state(), 'camera.zoom'), savedAuthored);
  if (process.env.FRACTALSYNC_BEZIER_UI_SCREENSHOT) {
    await page.getByRole('button', { name: 'Select node 1', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('#timeline [data-bezier-handle]') && document.querySelector('#timeline .authored-trace')?.getAttribute('d')?.includes('L'));
    await page.screenshot({ path: process.env.FRACTALSYNC_BEZIER_UI_SCREENSHOT, fullPage: true });
  }
  assert.deepEqual(errors, []);
  console.log('Bézier editor passed: scalar natural coordinates, freely movable time/value controls, reach changes actual curve at unchanged slope, driven bands during draft, one-gesture undo/redo, cancellation, invalid-edit rollback, physical log inputs, score projection, unwrapped rotation, Save/Open.');
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
