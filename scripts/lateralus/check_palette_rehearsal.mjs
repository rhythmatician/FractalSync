// Verify the current browser rehearsal's verse color-transfer endpoints.
import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base = process.argv[2] ?? 'http://127.0.0.1:3192';
const browser = await chromium.launch({headless: true});
try {
  const page = await browser.newPage({viewport: {width: 1000, height: 800}});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base + '/rehearsal');
  await page.waitForSelector('audio');
  await page.waitForFunction(() => document.querySelector('audio').readyState >= 1);
  const checks = [
    [99.40, '0.0000 0.2150 0.4300 0.6500', '0.0000 0.2150 0.4300 0.6500'],
    [100.75, '0.0000 0.6000 1.0000 1.0000', '0.0000 0.6000 1.0000 1.0000'],
    [104.49, '0.0000 0.6000 1.0000 1.0000', '0.0000 0.6000 1.0000 1.0000'],
    [105.25, '0.0000 0.6400 1.0000 1.0000', '0.0000 0.0350 0.1800 0.9000'],
    [106.36, '0.0000 0.8200 1.0000 1.0000', '0.0000 0.0900 0.9000 1.0000'],
    [179.22, '0.0000 0.2150 0.4300 0.6500', '0.0000 0.2150 0.4300 0.6500'],
    [180.37, '0.0000 0.6000 1.0000 1.0000', '0.0000 0.6000 1.0000 1.0000'],
    [184.08, '0.0000 0.6000 1.0000 1.0000', '0.0000 0.6000 1.0000 1.0000'],
    [184.84, '0.0000 0.6400 1.0000 1.0000', '0.0000 0.0350 0.1800 0.9000'],
    [185.95, '0.0000 0.8200 1.0000 1.0000', '0.0000 0.0900 0.9000 1.0000'],
  ];
  for (const [time, red, green] of checks) {
    await page.locator('audio').evaluate((audio, t) => { audio.currentTime = t; }, time);
    await page.waitForFunction(expected =>
      document.querySelector('#verse-palette feFuncR').getAttribute('tableValues') === expected,
    red);
    assert.equal(await page.locator('#verse-palette feFuncG').getAttribute('tableValues'), green);
    assert.match(await page.locator('canvas').first().evaluate(canvas => canvas.style.filter), /verse-palette/);
  }
  assert.deepEqual(errors, []);
  console.log(`Verified ${checks.length} verse palette endpoints in the browser.`);
} finally {
  await browser.close();
}
