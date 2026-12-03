// Exercise the actual WASM-backed echo in the live rehearsal page.
import assert from 'node:assert/strict';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';

const base = process.argv[2] ?? 'http://127.0.0.1:3192';
const browser = await chromium.launch({ headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 1000, height: 800 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base + '/rehearsal');
  await page.waitForFunction(() => document.querySelector('audio').readyState >= 1);
  await page.evaluate(async () => {
    const audio = document.querySelector('audio');
    audio.currentTime = 171;
    await new Promise(resolve => audio.addEventListener('seeked', resolve, { once: true }));
    await audio.play();
  });
  await page.waitForFunction(() => document.querySelector('audio').currentTime >= 172.5);
  const evidence = await page.evaluate(() => {
    const canvas = document.querySelector('#echo');
    const rgba = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    let visible = 0;
    for (let i = 3; i < rgba.length; i += 4) visible += rgba[i] > 0 ? 1 : 0;
    return { visible, width: canvas.width, time: document.querySelector('audio').currentTime };
  });
  assert.ok(evidence.visible > 0, JSON.stringify(evidence));
  assert.deepEqual(errors, []);
  console.log('WASM-backed rehearsal echo rendered:', evidence);
} finally {
  await browser.close();
}
