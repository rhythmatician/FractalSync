import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { open } from 'node:fs/promises';
import assert from 'node:assert/strict';

const [rawPath, server = 'http://127.0.0.1:3191/rehearsal'] = process.argv.slice(2);
if (!rawPath) throw Error('Expected an output H.264 path');
const url = new URL(server);
url.searchParams.set('export', '');
const width = 1920;
const height = 1080;
const fps = 30;
const browser = await chromium.launch({
  channel: 'chrome',
  args: ['--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', '--disable-background-timer-throttling'],
});
try {
  const page = await browser.newPage({viewport: {width, height}, deviceScaleFactor: 1});
  page.on('pageerror', error => console.error(error));
  await page.route('**/__studio.mp3', route => route.abort());
  await page.goto(url.href);
  await page.waitForFunction(() => window.rehearsalReady);
  const total = await page.evaluate(async ({width, height, fps}) => {
    const canvas = document.querySelector('canvas');
    Object.assign(canvas.style, {
      position: 'fixed', top: '0', left: '0',
      width: width + 'px', height: height + 'px', borderRadius: '0',
    });
    const composite = document.createElement('canvas');
    composite.width = width;
    composite.height = height;
    const ctx = composite.getContext('2d', {alpha: false});
    const config = {
      codec: 'avc1.640028',
      width, height, framerate: fps, bitrate: 16000000,
      hardwareAcceleration: 'prefer-hardware', latencyMode: 'quality',
      avc: {format: 'annexb'},
    };
    const support = await VideoEncoder.isConfigSupported(config);
    if (!support.supported) throw Error('H.264 encoder config is unsupported');
    const encoded = [];
    let encodeError;
    const encoder = new VideoEncoder({
      output(chunk) {
        const bytes = new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        encoded.push({bytes: bytes.toBase64(), pts: chunk.timestamp});
      },
      error(error) { encodeError = error; },
    });
    encoder.configure(config);
    const expectedFrames = Math.ceil(window.exportScore.count * fps / window.exportScore.fps);
    window.encodeExportBatch = async (start, end) => {
      for (let i = start; i < end; i++) {
        if (encodeError) throw encodeError;
        const source = i === expectedFrames - 1 ? window.exportScore.count - 1 : i * window.exportScore.fps / fps;
        window.drawExportFrame(Math.floor(source));
        const timestamp = Math.round(i * 1000000 / fps);
        const duration = Math.round((i + 1) * 1000000 / fps) - timestamp;
        const filter = canvas.style.filter;
        if (filter !== 'none') {
          ctx.filter = filter;
          ctx.drawImage(canvas, 0, 0);
        }
        const frame = new VideoFrame(filter === 'none' ? canvas : composite, {timestamp, duration});
        encoder.encode(frame, {keyFrame: i === start || i % (fps * 2) === 0});
        frame.close();

        if (encoder.encodeQueueSize > 7) {
          await new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(encodeError ?? Error('Encoder stalled')), 10000);
            encoder.addEventListener('dequeue', () => { clearTimeout(timer); resolve(); }, {once: true});
          });
        }
      }

      await encoder.flush();
      if (encodeError) throw encodeError;
      return encoded.splice(0);
    };
    return expectedFrames;
  }, {width, height, fps});
  const file = await open(rawPath, 'wx');
  try {
    const start = performance.now();
    for (let i = 0; i < total; i += 120) {
      const end = Math.min(total, i + 120);
      const frames = await page.evaluate(([i, end]) => window.encodeExportBatch(i, end), [i, end]);
      assert.equal(frames.length, end - i, 'Missing encoded frames');
      for (const [j, frame] of frames.entries()) assert.equal(frame.pts, Math.round((i + j) * 1000000 / fps), 'Unexpected H.264 frame order');
      await file.writeFile(Buffer.concat(frames.map(frame => Buffer.from(frame.bytes, 'base64'))));
      if (i % 600 === 0 || end === total) {
        console.log(`${end}/${total} frames, ${(end / (performance.now() - start) * 1000).toFixed(1)} fps`);
      }
    }
  } finally {
    await file.close();
  }
} finally {
  await browser.close();
}
