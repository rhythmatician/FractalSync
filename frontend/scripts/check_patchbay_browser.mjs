import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const [inputPath, resultPath, modelPath, wasmDirectory] = process.argv.slice(2);
if (!wasmDirectory) throw new Error('Usage: check_patchbay_browser INPUT RESULT MODEL WASM_DIR');
const { replay, reference } = JSON.parse(await readFile(inputPath, 'utf8'));
const expected = JSON.parse(await readFile(resultPath, 'utf8'));
assert.equal(replay.length, 1);
const passage = replay[0];
const wasm = resolve(wasmDirectory);
const files = new Map([
  ['/tutorial_runtime.js', [resolve(wasm, 'tutorial_runtime.js'), 'text/javascript']],
  ['/tutorial_runtime_bg.wasm', [resolve(wasm, 'tutorial_runtime_bg.wasm'), 'application/wasm']],
  ['/gain-model.onnx', [modelPath, 'application/octet-stream']],
  ['/ort-wasm-simd.wasm', [resolve('frontend/node_modules/onnxruntime-web/dist/ort-wasm-simd.wasm'), 'application/wasm']],
  ['/ort-wasm.wasm', [resolve('frontend/node_modules/onnxruntime-web/dist/ort-wasm.wasm'), 'application/wasm']],
]);
const server = await createServer({
  root: 'frontend', configFile: false, appType: 'custom',
  server: { host: '127.0.0.1', port: 0 },
});
server.middlewares.use(async (req, res, next) => {
  if (req.url === '/patchbay-test.html') {
    res.setHeader('Content-Type', 'text/html');
    res.end('<!doctype html><title>Patch-bay inference test</title>');
    return;
  }
  if (req.url === '/patchbay-test-ort.js') {
    res.setHeader('Content-Type', 'text/javascript');
    res.end('export * from "/node_modules/.vite/deps/onnxruntime-web.js";');
    return;
  }
  const file = files.get(req.url);
  if (!file) return next();
  try {
    res.setHeader('Content-Type', file[1]);
    res.end(await readFile(file[0]));
  } catch (error) {
    next(error);
  }
});
let browser;
try {
  await server.listen();
  await server.transformRequest('/src/lib/patchbayGainModel.ts');
  browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(new URL('/patchbay-test.html', server.resolvedUrls.local[0]).href);
  const rows = await page.evaluate(async ({ samples, reference, excursion }) => {
    const ort = await import('/patchbay-test-ort.js');
    ort.env.wasm.wasmPaths = '/';
    ort.env.wasm.numThreads = 1;
    const { PatchbayGainModel } = await import('/src/lib/patchbayGainModel.ts');
    const session = await PatchbayGainModel.load('/gain-model.onnx');
    const runtime = await import('/tutorial_runtime.js');
    await runtime.default();
    let position = Float64Array.from(samples[0].position);
    let velocity = new Float64Array(2);
    let gains = [0, 0];
    const window = [];
    const output = [];
    for (const sample of samples) {
      window.push(sample.phases);
      if (window.length === 32) {
        const features = runtime.patchbayTutorialGainWindow(Float64Array.from(window.flat()));
        gains = await session.infer(features);
        window.length = 0;
      }
      const step = JSON.parse(runtime.patchbayTutorialPhysicsStepJson(
        position, velocity, Float64Array.from(sample.phases, phase => phase * excursion),
        Float64Array.from(gains), reference.max_speed, reference.dt,
      ));
      if (!step) throw new Error('Physics target unavailable');
      position = Float64Array.from(step.end);
      velocity = Float64Array.from(step.velocity);
      output.push({ gains: Array.from(gains), step });
    }
    await session.release();
    return output;
  }, { samples: passage.samples, reference, excursion: expected.excursion });
  assert.equal(rows.length, expected.replay[0].samples.length);
  for (const [tick, { gains, step }] of rows.entries()) {
    const native = expected.replay[0].samples[tick];
    for (const axis of [0, 1]) {
      assert.ok(Math.abs(gains[axis] - passage.samples[tick].gains[axis]) < 1e-6, `gain at ${tick}`);
      assert.ok(Math.abs(step.end[axis] - native.end[axis]) < 1e-9, `position at ${tick}`);
    }
  }
  console.log(`Browser ONNX and Wasm Physics matched ${rows.length} native replay ticks.`);
} finally {
  await browser?.close();
  await server.close();
}
