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
  assert.equal(await page.locator('.offline-table:not(.offline-draft-table) tbody tr').count(), 22);
  const rows=page.locator('.offline-draft-table tbody tr');
  assert.equal(await rows.count(),5);
  assert.equal(await rows.first().locator('input[readonly]').count(),3);
  assert.equal(await rows.last().locator('input[readonly]').count(),3);
  const editable=rows.nth(1).locator('input').first();
  const initial=Number(await editable.inputValue());
  await editable.fill(String(initial+.01));
  await editable.dispatchEvent('change');
  await page.getByLabel('Handoff parameter').selectOption('1');
  await page.getByLabel('Handoff parameter').selectOption('0');
  assert.equal(Number(await rows.nth(1).locator('input').first().inputValue()),initial+.01);
  const downloadPromise=page.waitForEvent('download');
  await page.getByRole('button',{name:'Download draft candidate'}).click();
  const download=await downloadPromise;
  const candidate=JSON.parse(await readFile(await download.path()));
  assert.equal(candidate.matched_export_score_sha256,evidence.matched_export_score_sha256);
  assert.equal(candidate.full_hd_clip_sha256,evidence.full_hd_clip_sha256);
  assert.equal(candidate.adjacent_paths[0].knot_jets[1][0][0],initial+.01);
  assert.deepEqual(candidate.adjacent_paths[0].knot_jets.at(-1),evidence.adjacent_paths[0].knot_jets.at(-1));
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
