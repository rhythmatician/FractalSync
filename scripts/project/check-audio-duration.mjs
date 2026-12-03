// Real browser and Rust integration check. Build fractalsync_project first.
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';

const directory = await mkdtemp(join(tmpdir(), 'fractalsync-duration-'));
const { server, origin } = await startServer({ directory, port: 0 });
let browser;
try {
  browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } : {}), args: ['--enable-unsafe-swiftshader'] });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(origin);
  await page.waitForFunction(() => document.querySelector('#workspace').getAttribute('aria-busy') === 'false' && document.querySelector('#project-title').value);
  assert.equal(await page.locator('#import-audio').isEnabled(), true, 'FFmpeg and FFprobe are required');
  await page.locator('#new-project').click();
  await page.locator('#new-form button[type=submit]').click();
  await page.waitForFunction(() => !document.querySelector('#new-dialog').open);
  const rate = 8000, frames = rate * 65, wav = Buffer.alloc(44 + frames * 2);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8); wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22); wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28); wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(frames * 2, 40);
  await page.locator('#audio-file').setInputFiles({ name: '65 seconds.wav', mimeType: 'audio/wav', buffer: wav });
  await page.locator('#source-dialog').waitFor({ state: 'visible' });
  await page.locator('#source-dialog [aria-label="Close"]').click();
  await page.waitForFunction(() => !document.querySelector('#extend-to-audio').disabled);
  assert.equal(await page.locator('#duration').inputValue(), '60');
  const update = async action => {
    const response = page.waitForResponse(response => response.url().endsWith('/api/update'));
    await action();
    assert.equal((await response).status(), 200);
    await page.waitForFunction(() => document.querySelector('#workspace').getAttribute('aria-busy') === 'false');
  };
  await update(() => page.locator('#extend-to-audio').click());
  assert.equal(await page.locator('#duration').inputValue(), '65');
  assert.equal(await page.locator('#scrub').getAttribute('max'), '65');
  await update(() => page.locator('#undo').click());
  assert.equal(await page.locator('#duration').inputValue(), '60');
  await update(() => page.locator('#redo').click());
  assert.equal(await page.locator('#duration').inputValue(), '65');
  await update(async () => { await page.locator('#duration').fill('70'); await page.locator('#duration').press('Tab'); });
  assert.equal(await page.locator('#extend-to-audio').isDisabled(), true, 'shorter audio never trims the song');
  assert.equal(await page.locator('#duration').inputValue(), '70');
  assert.deepEqual(errors, []);
  console.log('Audio duration workflow passed: explicit extension, undo/redo, and no shortening.');
} finally {
  if (browser) await browser.close();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, { recursive: true, force: true });
}
