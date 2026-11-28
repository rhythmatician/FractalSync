import { readFile, writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import * as runtime from '../public/wasm/orbit_synth_wasm.js';

const [origin, capturePath, outputPath, zoomArg, kind = 'future', strideArg = '1'] = process.argv.slice(2);
const zoom = Number(zoomArg);
const stride = Number(strideArg);
if (!origin || !capturePath || !outputPath || !(zoom > 0) || !Number.isFinite(zoom) ||
    !['past', 'future', 'gain'].includes(kind) || !Number.isInteger(stride) || stride < 1) {
  throw new Error('Usage: render_patchbay_shape_labels ORIGIN CAPTURE OUTPUT ZOOM [past|future|gain] [STRIDE]');
}
await runtime.initSync({
  module: await readFile(new URL('../public/wasm/orbit_synth_wasm_bg.wasm', import.meta.url)),
});
const rows = JSON.parse(await readFile(capturePath, 'utf8'));
const cases = [];
let eligible = 0;
const method = 'patchbayTutorialRotatingPhysicsStepJson';
for (const [index, decision] of rows.entries()) {
  if (kind === 'gain') {
    if (!decision.shapeRankerDecision) continue;
    const samples = rows.slice(index + 1, index + 31);
    const dt = decision.gesture.inputs.at(-1);
    if (samples.length !== 30 || !samples.every((row, tick) =>
      row.gesture?.method === method && row.activeShapeSoloCommands?.every(Boolean) &&
      Math.abs(row.time - decision.time - (tick + 1) * dt) < 1e-8)) continue;
    if (eligible++ % stride !== 0) continue;
    for (const [action, gains] of [[1, 1], [0.875, 1], [1, 0.875]].entries()) {
      const sequences = [-1, 0, 1, 2].map(source => {
        let [position, velocity] = samples[0].gesture.inputs;
        const seeds = [];
        let limits = 0;
        for (const [tick, row] of samples.entries()) {
          const [first, second] = row.activeShapeSoloCommands;
          const rates = first.map((value, axis) =>
            (source === 0 || source === 2 ? value * gains[0] : 0) +
            (source === 1 || source === 2 ? second[axis] * gains[1] : 0));
          const step = JSON.parse(runtime.patchbayTutorialRotatingPhysicsStepJson(
            Float64Array.from(position), Float64Array.from(velocity),
            Float64Array.of(rates[0] * row.excursion, rates[1] * row.excursion, 0, 0),
            Float64Array.of(1, 0), 0.15, dt,
          ));
          if (!step) return null;
          position = step.end;
          velocity = step.velocity;
          limits += Number(step.geometry_limited || step.throttle >= 1);
          if (tick >= 12 && tick % 3 === 0) seeds.push(position);
        }
        return { seeds, limits };
      });
      if (sequences.every(Boolean)) cases.push({ start: decision.time, shape: String(action), sequences });
    }
    continue;
  }
  if (!decision.shapeForecasts || decision.gesture?.method !== method) continue;
  const names = Object.keys(decision.shapeForecasts);
  const future = rows.slice(index, index + 30);
  const history = rows.slice(Math.max(0, index - 29), index + 1);
  const valid = (window, start) => window.length === 30 && window.every((row, tick) =>
    row.gesture?.method === method &&
    Math.abs(row.time - start - tick * decision.gesture.inputs.at(-1)) < 1e-8 &&
    names.every(name => row.shapeCommands?.[name] && row.shapeSoloCommands?.[name]?.every(Boolean)));
  if (!valid(future, decision.time) || !valid(history, history[0].time)) continue;
  if ([0, 1].some(source => future.filter(row => row.shapeSoloCommands.circular[source].some(Boolean)).length < 20)) continue;
  if (eligible++ % stride !== 0) continue;
  const samples = kind === 'past' ? history : future;
  for (const shape of names) {
    const sequences = [-1, 0, 1, 2].map(source => {
      let [position, velocity] = decision.gesture.inputs;
      const seeds = [];
      let limits = 0;
      for (const [tick, row] of samples.entries()) {
        const rates = source < 0 ? [0, 0] : source === 2
          ? row.shapeCommands[shape] : row.shapeSoloCommands[shape][source];
        const step = JSON.parse(runtime.patchbayTutorialRotatingPhysicsStepJson(
          Float64Array.from(position), Float64Array.from(velocity),
          Float64Array.of(0.25 * rates[0], 0.25 * rates[1], 0, 0),
          Float64Array.of(1, 0), 0.15, row.gesture.inputs.at(-1),
        ));
        if (!step) return null;
        position = step.end;
        velocity = step.velocity;
        limits += Number(step.geometry_limited || step.throttle >= 1);
        if (tick % 3 === 2) seeds.push(position);
      }
      return { seeds, limits };
    });
    if (sequences.every(Boolean)) cases.push({ start: decision.time, shape, sequences });
  }
}
if (!cases.length) throw new Error('No contiguous shape windows with two active sources');

const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'] });
try {
  const page = await browser.newPage({ deviceScaleFactor: 1 });
  await page.goto(origin);
  const labels = await page.evaluate(async ({ cases, zoom }) => {
    const { JuliaRenderer } = await import('/src/lib/juliaRenderer.ts');
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:128px;height:128px';
    document.body.append(canvas);
    const renderer = new JuliaRenderer(canvas);
    await renderer.init();
    const gl = canvas.getContext('webgl');
    if (!gl) throw new Error('WebGL unavailable');
    gl.disable(gl.DITHER);
    renderer.setRimIntensity(0.08);
    function render([real, imag]) {
      renderer.renderFrozen({
        zoom, colorHue: 0.5, colorSat: 0.75, colorBright: 0.6, speed: 0, juliaSeed: { real, imag },
      });
      const pixels = new Uint8Array(4 * canvas.width * canvas.height);
      gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      if (gl.getError() !== gl.NO_ERROR) throw new Error('WebGL readback failed');
      return pixels;
    }
    return cases.map(({ start, shape, sequences }) => {
      const [silence, first, second, combined] = sequences.map(sequence => sequence.seeds.map(render));
      let aa = 0, bb = 0, ab = 0, zz = 0, az = 0, bz = 0;
      for (const [frame, base] of silence.entries()) {
        for (let pixel = 0; pixel < base.length; pixel++) {
          if (pixel % 4 === 3) continue;
          const a = first[frame][pixel] - base[pixel];
          const b = second[frame][pixel] - base[pixel];
          const z = combined[frame][pixel] - base[pixel];
          aa += a * a;
          bb += b * b;
          ab += a * b;
          zz += z * z;
          az += a * z;
          bz += b * z;
        }
      }
      const determinant = aa * bb - ab * ab;
      const resolved = determinant > 0 && zz > 0;
      return {
        start, shape, limits: sequences.map(sequence => sequence.limits),
        partialA: resolved ? (az - ab * bz / bb) / Math.sqrt(determinant / bb * zz) : null,
        partialB: resolved ? (bz - ab * az / aa) / Math.sqrt(determinant / aa * zz) : null,
      };
    });
  }, { cases, zoom });
  await writeFile(outputPath, JSON.stringify(labels));
  console.log(kind, zoom, labels.length);
} finally {
  await browser.close();
}
