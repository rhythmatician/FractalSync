import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const [origin, referencePath, variantPath, ...options] = process.argv.slice(2);
if (!origin || !referencePath || !variantPath) {
  throw new Error('Usage: compare_patchbay_articulation ORIGIN REFERENCE VARIANT [ZOOM ...] [--variant PATH ...]');
}
const zoomArgs = [];
const variantPaths = [variantPath];
for (let index = 0; index < options.length; index++) {
  if (options[index] === '--variant') {
    const path = options[++index];
    if (!path || path === '--variant') throw new Error('Expected a path after --variant');
    variantPaths.push(path);
  } else {
    zoomArgs.push(options[index]);
  }
}
const zooms = zoomArgs.length ? zoomArgs.map(Number) : [1.6, 3.2];
if (!zooms.every(zoom => Number.isFinite(zoom) && zoom > 0)) {
  throw new Error('Expected positive finite zoom levels');
}
const [reference, ...variants] = await Promise.all(
  [referencePath, ...variantPaths].map(async path => JSON.parse(await readFile(path, 'utf8'))),
);
const variantsByTime = variants.map(variant => new Map(variant.map(row => [row.time, row])));
const names = ['reference', ...variants.map((_, index) => index === 0 ? 'variant' : `variant${index + 1}`)];
const windowSpec = process.env.PATCHBAY_RECOVERY_WINDOW;
const recoveryWindow = windowSpec?.split(':').map(Number);
if (recoveryWindow && (!/^\d+:\d+$/.test(windowSpec) ||
    recoveryWindow[0] >= recoveryWindow[1] || recoveryWindow[1] >= reference.length)) {
  throw new Error('PATCHBAY_RECOVERY_WINDOW must be START:END tick indices within the reference capture');
}
const isRotating = row => row?.gesture?.method === 'patchbayTutorialRotatingPhysicsStepJson';
const intervals = [];
for (let i = 3; i < reference.length; i += 3) {
  const rows = reference.slice(i - 3, i + 1);
  const paired = variantsByTime.map(byTime => rows.map(row => byTime.get(row.time)));
  if (!rows.every(row => isRotating(row) && row.audioFeatures) ||
      !paired.every(path => path.every(isRotating))) continue;
  const onset = Math.max(0, ...rows.slice(1).map((row, index) =>
    row.audioFeatures.at(-2) - rows[index].audioFeatures.at(-2)));
  intervals.push({
    onset,
    segment: recoveryWindow && (
      i - 3 >= recoveryWindow[1] ? 'later' :
        i - 3 >= recoveryWindow[0] && i <= recoveryWindow[1] ? 'transition' : null
    ),
    paths: [rows, ...paired].map(path => [path[0].seed, path[3].seed]),
  });
}
if (!intervals.length) throw new Error('No matched rotating intervals in the captures');

const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'] });
try {
  const page = await browser.newPage({ deviceScaleFactor: 1 });
  await page.goto(origin);
  const report = await page.evaluate(async ({ intervals, zooms, names, segmented }) => {
    const { JuliaRenderer } = await import('/src/lib/juliaRenderer.ts');
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:96px;height:96px';
    document.body.append(canvas);
    const renderer = new JuliaRenderer(canvas);
    await renderer.init();
    const gl = canvas.getContext('webgl');
    if (!gl) throw new Error('WebGL unavailable');
    gl.disable(gl.DITHER);
    renderer.setRimIntensity(0.08);

    function render([real, imag], zoom) {
      renderer.renderFrozen({
        zoom, colorHue: 0.5, colorSat: 0.75, colorBright: 0.6, speed: 0,
        juliaSeed: { real, imag },
      });
      const pixels = new Uint8Array(4 * canvas.width * canvas.height);
      gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      if (gl.getError() !== gl.NO_ERROR) throw new Error('WebGL readback failed');
      return pixels;
    }

    return zooms.flatMap(zoom => names.map((name, path) => {
      const stats = { all: tally(), transition: tally(), later: tally() };
      for (const { onset, paths, segment } of intervals) {
        const [a, b] = paths[path].map(seed => render(seed, zoom));
        let difference = 0;
        for (let index = 0; index < a.length; index += 4) {
          for (let channel = 0; channel < 3; channel++) {
            difference += Math.abs(a[index + channel] - b[index + channel]);
          }
        }
        const change = difference / (a.length * 0.75);
        for (const bucket of segment ? [stats.all, stats[segment]] : [stats.all]) {
          bucket.count++;
          bucket.total += change;
          bucket.weighted += onset * change;
          bucket.onsetTotal += onset;
        }
      }
      const summarize = ({ count, total, weighted, onsetTotal }) => ({
        intervals: count,
        meanChange: count > 0 ? total / count : null,
        weightedOnsetRise: total > 0 ? weighted / total : null,
        onsetWeightedChange: onsetTotal > 0 ? weighted / onsetTotal : null,
      });
      return {
        name, zoom, ...summarize(stats.all),
        ...(segmented && { transition: summarize(stats.transition), later: summarize(stats.later) }),
      };
    }));

    function tally() {
      return { count: 0, total: 0, weighted: 0, onsetTotal: 0 };
    }
  }, { intervals, zooms, names, segmented: Boolean(recoveryWindow) });
  console.log(JSON.stringify(report, null, 2));
} finally {
  await browser.close();
}
