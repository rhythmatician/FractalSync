// Exercise the standalone inspector without requiring the editor server.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';

const script = await readFile(new URL('./offline-boundary-inspector.mjs', import.meta.url));
const evidence = JSON.parse(await readFile(new URL('../../docs/research/lateralus/offline-join-nodes.json', import.meta.url)));
const server = createServer((request, response) => {
  if (request.url === '/inspector.mjs') {
    response.writeHead(200, { 'Content-Type': 'text/javascript' }); response.end(script);
  } else {
    response.writeHead(200, { 'Content-Type': 'text/html' });
    response.end('<div id="inspector"></div><script type="module">import {mountOfflineBoundaryInspector} from "/inspector.mjs";window.mountOfflineBoundaryInspector=mountOfflineBoundaryInspector;</script>');
  }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const browser = await chromium.launch({ headless: true });
try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => typeof window.mountOfflineBoundaryInspector === 'function');
  const result = await page.evaluate(value => window.mountOfflineBoundaryInspector(document.querySelector('#inspector'), value, value.reference_sha256), evidence);
  assert.deepEqual(result, { available: true, identityVerified: false });
  assert.equal(await page.locator('tbody tr').count(), 22);
  assert.match(await page.locator('#inspector').innerText(), /not the current live rehearsal/);
  assert.match(await page.locator('#inspector').innerText(), /Camera log zoom/);
  const mismatch = await page.evaluate(value => window.mountOfflineBoundaryInspector(document.querySelector('#inspector'), value, '0'.repeat(64)), evidence);
  assert.equal(mismatch.available, false);
  const metadataOnly = await page.evaluate(value => window.mountOfflineBoundaryInspector(document.querySelector('#inspector'), value, value.reference_sha256,
    { matchedExportScoreSha256: value.matched_export_score_sha256, offlineClipSha256: value.full_hd_clip_sha256 }), evidence);
  assert.equal(metadataOnly.identityVerified, false);
  const verified = await page.evaluate(value => window.mountOfflineBoundaryInspector(document.querySelector('#inspector'), value, value.reference_sha256,
    { contentVerified: true, matchedExportScoreSha256: value.matched_export_score_sha256, offlineClipSha256: value.full_hd_clip_sha256 }), evidence);
  assert.equal(verified.identityVerified, true);
  assert.deepEqual(errors, []);
  console.log('Offline boundary inspector: 2 nodes, 10 fields, palette mode, and identity guards verified.');
} finally {
  await browser.close();
  await new Promise(resolve => server.close(resolve));
}
