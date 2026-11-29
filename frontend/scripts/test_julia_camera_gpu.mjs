// Run with: node frontend/scripts/test_julia_camera_gpu.mjs
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const shader = await readFile(resolve(root, '../shared/shaders/julia.frag'), 'utf8');
const server = await createServer({ root, server: { host: '127.0.0.1', port: 0 } });
await server.listen();
const browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage();
  await page.goto(server.resolvedUrls.local[0]);
  const result = await page.evaluate(async source => {
    const { JuliaRenderer } = await import('/src/lib/juliaRenderer.ts');
    const wasm = await import('/src/wasm/orbit_synth_wasm.js');
    await wasm.default();
    const ticks = [
      { parameter: [-0.745, 0.113], commands: [{ type: 'lock' }, { type: 'retarget', center: [-0.73, 0.24], ticks: 4 }] },
      { parameter: [-0.7449, 0.113], commands: [] },
    ];
    const replay = Array.from(wasm.juliaCameraReplay(JSON.stringify(ticks), 1080, 1080));
    const repeated = Array.from(wasm.juliaCameraReplay(JSON.stringify(ticks), 1080, 1080));
    if (JSON.stringify(replay) !== JSON.stringify(repeated)) throw new Error('Camera replay is not deterministic');
    const canvas = document.createElement('canvas');
    canvas.style.width = '1080px';
    canvas.style.height = '1080px';
    document.body.append(canvas);
    const renderer = new JuliaRenderer(canvas);
    await renderer.init(source);
    const anchor = [-0.7324979197513622, 0.2430129269991843];
    const params = { ...renderer.getCurrentParameters(), viewCenter: { real: anchor[0], imag: anchor[1] }, zoom: 13500, viewRotation: 0, rotation: 0 };
    const measured = renderer.measureCameraError(params, anchor, [540, 540]);
    const scale = 1080 * 13500 / 2.7;
    const expected = Math.hypot(Math.fround(anchor[0]) - anchor[0], Math.fround(anchor[1]) - anchor[1]) * scale;
    const shifted = renderer.measureCameraError(params, anchor, [541, 540]);
    renderer.dispose();
    return { measured, expected, shifted, replay };
  }, shader);
  assert.notEqual(result.measured, null);
  assert.ok(Math.abs(result.measured - result.expected) < 0.01, JSON.stringify(result));
  assert.ok(result.shifted > result.measured + 0.5, JSON.stringify(result));
  await page.goto(`${server.resolvedUrls.local[0]}debugCockpit.html`);
  await page.getByRole('button', { name: 'Landmark start' }).click({ timeout: 30000 });
  await page.getByRole('button', { name: 'Track landmark' }).click();
  await page.getByText(/Shader coordinate error:/).waitFor({ timeout: 30000 });
  const status = await page.getByText(/Shader coordinate error:/).textContent();
  assert.ok(status.includes('Tracker confidence: numerical estimate'));
  await page.getByRole('button', { name: 'Unlock', exact: true }).click();
  await page.getByText('fixed camera', { exact: true }).waitFor();
  console.log(JSON.stringify(result));
} finally {
  await browser.close();
  await server.close();
}
