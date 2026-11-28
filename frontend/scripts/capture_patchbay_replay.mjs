import { chromium } from 'playwright';
import { createServer } from 'vite';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const [input, output, strideArgument = "1", zoomArgument = "1"] = process.argv.slice(2);
const stride = Number(strideArgument);
const zoom = Number(zoomArgument);
if (!input || !output || !Number.isSafeInteger(stride) || stride < 1 ||
    !Number.isFinite(zoom) || zoom <= 0) {
  throw new Error("Usage: capture_patchbay_replay INPUT OUTPUT [FRAME_STRIDE] [ZOOM]");
}
const { replay, seedTrace, views } = JSON.parse(await readFile(input, 'utf8'));
const tracks = views ? views.map(({ label, seed, view }) => ({
  label,
  positions: [[...seed, ...view]],
})) : seedTrace ? [{
  label: "live",
  positions: seedTrace.map(([, re, im]) => [re, im]),
}] : replay.map(({ active, samples }) => {
  const routing = samples[0].rotating;
  return {
    label: (routing === undefined ? "" : routing ? "rotating-" : "distinct-") + active.join(""),
    positions: [samples[0].position, ...samples.map(({ end }) => end)],
  };
});
const shader = await readFile('shared/shaders/julia.frag');
const server = await createServer({
  root: 'frontend', configFile: false, appType: 'custom',
  server: { host: '127.0.0.1', port: 0 },
});
server.middlewares.use((req, res, next) => {
  if (req.url === '/replay.html') {
    res.setHeader('Content-Type', 'text/html');
    res.end('<!doctype html><canvas style="width:400px;height:400px"></canvas>');
  } else if (req.url === '/api/shader/julia.frag') {
    res.setHeader('Content-Type', 'text/plain');
    res.end(shader);
  } else {
    next();
  }
});
let browser;
try {
  await mkdir(output, { recursive: true });
  await server.listen();
  browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'] });
  const page = await browser.newPage({ deviceScaleFactor: 1 });
  await page.goto(new URL('replay.html', server.resolvedUrls.local[0]).href);
  await page.evaluate(async zoom => {
    const { JuliaRenderer } = await import('/src/lib/juliaRenderer.ts');
    const canvas = document.querySelector('canvas');
    const renderer = new JuliaRenderer(canvas);
    await renderer.init();
    window.renderReplayFrame = ([real, imag, frameZoom = zoom, viewRotation = 0, colorHue = 0.5]) => {
      renderer.renderFrozen({
        juliaSeed: { real, imag }, zoom: frameZoom, viewRotation, colorHue,
        colorSat: 0.8, colorBright: 0.9, speed: 0,
      });
      return canvas.toDataURL().split(',')[1];
    };
  }, zoom);
  const anchor = tracks[0].positions[0];
  for (let index = 0; index < 2; index++) {
    const png = await page.evaluate((seed) => window.renderReplayFrame(seed), anchor);
    await writeFile(resolve(output, 'anchor-' + index + '.png'), Buffer.from(png, 'base64'));
  }
  for (const { label, positions } of tracks) {
    for (const [index, position] of positions.entries()) {
      if (index % stride !== 0 && index !== positions.length - 1) continue;
      const png = await page.evaluate((seed) => window.renderReplayFrame(seed), position);
      await writeFile(resolve(output, label + '-' + String(index).padStart(3, '0') + '.png'),
        Buffer.from(png, 'base64'));
    }
  }
} finally {
  await browser?.close();
  await server.close();
}
