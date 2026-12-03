// Browser seam check against the compiled Rust/WASM evaluator and real renderer.
// Start scripts/lateralus/serve.mjs first. The media transport is controlled by
// this harness, so the check needs no copyrighted audio or timed playback.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';

const [url = 'http://127.0.0.1:3191/trajectory-rehearsal', path] = process.argv.slice(2);
if (!path) throw new Error('Expected a rehearsal URL and a trajectory JSON path');
const trajectoryPath = resolve(path);
const document = JSON.parse(await readFile(trajectoryPath, 'utf8'));
const movingPair = document.knots.slice(1).map((end, i) => [document.knots[i], end])
  .find(([a, b]) => a.jet.position.some((value, i) => value !== b.jet.position[i]));
assert(movingPair, 'The browser fixture needs a moving trajectory segment');
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.CHROMIUM_PATH,
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1100, height: 900 } });
const errors = [];
page.on('pageerror', error => errors.push(error.message));

try {
  await page.goto(url);
  await page.waitForFunction(() => window.rehearsalReady === true);
  const clock = await page.evaluate(async () => {
    const audio = document.querySelector('audio');
    const reference = await fetch('/__rehearsal.json').then(response => response.json());
    const transport = { paused: true, time: audio.currentTime };
    Object.defineProperty(audio, 'paused', { configurable: true, get: () => transport.paused });
    Object.defineProperty(audio, 'currentTime', { configurable: true, get: () => transport.time });
    audio.pause = () => { transport.paused = true; audio.dispatchEvent(new Event('pause')); };
    window.trajectoryTest = { transport, reference, renders: [], samples: [] };
    const { JuliaRenderer } = await import('/src/lib/juliaRenderer.ts');
    const render = JuliaRenderer.prototype.renderFrozen;
    JuliaRenderer.prototype.renderFrozen = function(params) {
      window.trajectoryTest.renders.push({ time: transport.time, seed: { ...params.juliaSeed }, parameters: structuredClone(params) });
      return render.call(this, params);
    };
    const { initOrbitSynth, getWasmModule } = await import('/src/lib/orbitSynthesizer.ts');
    await initOrbitSynth();
    const sample = getWasmModule().C3TrajectoryScore.prototype.sample;
    getWasmModule().C3TrajectoryScore.prototype.sample = function(time) {
      const jet = sample.call(this, time);
      window.trajectoryTest.samples.push({ time, jet: Array.from(jet) });
      return jet;
    };
    return { fps: reference.fps };
  });
  const [start, end] = movingPair;
  const midpoint = start.time + (end.time - start.time) * 0.43;
  const frame = Math.floor(midpoint * clock.fps);
  const firstTime = (frame + 0.2) / clock.fps;
  const secondTime = (frame + 0.7) / clock.fps;
  assert(firstTime > start.time && secondTime < end.time, 'The fixture needs a segment wider than a rehearsal tick');
  await page.evaluate(time => {
    window.trajectoryTest.transport.time = time;
    document.querySelector('audio').dispatchEvent(new Event('seeked'));
  }, firstTime);
  const before = await page.evaluate(() => window.trajectoryTest.renders.at(-1));
  await page.locator('#continuous-seed-file').setInputFiles(trajectoryPath);
  await page.waitForFunction(() => document.querySelector('#trajectory-status').value.includes('trajectory/'));
  const first = await page.evaluate(() => window.trajectoryTest.renders.at(-1));
  assert.notDeepEqual(first.seed, before.seed, 'Loading the independent path must change the preview seed');

  // Keep both times in the same recorded frame. A frame-index gate would
  // suppress this second evaluation even though the continuous path moved.
  await page.evaluate(time => {
    const state = window.trajectoryTest;
    state.transport.paused = false;
    state.transport.time = time;
    document.querySelector('audio').dispatchEvent(new Event('play'));
  }, secondTime);
  await page.waitForFunction(time => window.trajectoryTest.renders.at(-1)?.time === time, secondTime);
  const second = await page.evaluate(() => ({
    render: window.trajectoryTest.renders.at(-1),
    sample: window.trajectoryTest.samples.at(-1),
    inputDisabled: document.querySelector('#continuous-seed-file').disabled,
    restoreDisabled: document.querySelector('#restore-recorded-seed').disabled,
  }));
  assert.equal(second.sample.time, secondTime);
  assert.deepEqual(second.render.seed, { real: second.sample.jet[0], imag: second.sample.jet[1] });
  assert.notDeepEqual(second.render.seed, first.seed);
  assert(second.inputDisabled && second.restoreDisabled, 'Path replacement must be unavailable during performance');
  await page.evaluate(() => document.querySelector('audio').pause());

  await page.locator('#continuous-seed-file').setInputFiles({
    name: 'invalid-trajectory.json', mimeType: 'application/json', buffer: Buffer.from('{"version":"invalid"}'),
  });
  await page.waitForFunction(() => document.querySelector('#trajectory-status').value.startsWith('Path not loaded:'));
  await page.evaluate(() => document.querySelector('audio').dispatchEvent(new Event('seeked')));
  const afterRejected = await page.evaluate(() => window.trajectoryTest.renders.at(-1));
  assert.deepEqual(afterRejected.seed, second.render.seed, 'A rejected import must retain the active path');

  await page.locator('#restore-recorded-seed').click();
  const restored = await page.evaluate(() => {
    const state = window.trajectoryTest;
    const index = Math.min(state.reference.frames.length - 1, Math.floor(state.transport.time * state.reference.fps));
    return { render: state.renders.at(-1), frame: state.reference.frames[index], status: document.querySelector('#trajectory-status').value };
  });
  assert.deepEqual(restored.render.seed, { real: restored.frame[0], imag: restored.frame[1] });
  assert.deepEqual(restored.render.parameters, before.parameters);
  assert.equal(restored.status, 'Recorded replay');
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({
    result: 'passed', fractionalTimes: [firstTime, secondTime],
    sameRecordedFrame: frame, compiledWasmSamples: true,
    invalidImportPreservedPath: true, playbackReplacementDisabled: true,
    restoredRecordedParametersExactly: true,
  }, null, 2));
} finally {
  await browser.close();
}
