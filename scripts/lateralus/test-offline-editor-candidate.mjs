// Edit one intermediate knot in the historical export inspector, then run the
// same content-hash and C2 checks as the explicit preparation workflow.
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';

const [snapshot,clip,base='http://127.0.0.1:3192']=process.argv.slice(2);
if(!snapshot||!clip)throw Error('usage: node test-offline-editor-candidate.mjs FULL_HD_SNAPSHOT CLIP [SERVER]');
const root=resolve(dirname(fileURLToPath(import.meta.url)),'../..'),run=promisify(execFile);
const temp=await mkdtemp(join(tmpdir(),'fractalsync-offline-draft-test-'));
assert.ok(resolve(temp).startsWith(resolve(tmpdir())+sep));
const browser=await chromium.launch({headless:true});
try{
  const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(`${base}/choreography`);
  await page.waitForSelector('#grid td');
  await page.locator('#offline-boundary-panel > summary').click();
  await page.locator('#offline-evidence-version').selectOption('fullhd');
  const panel=page.locator('#offline-boundaries');
  await panel.getByText('Draft historical export handoffs').waitFor();
  const rows=panel.locator('.offline-draft-table tbody tr');
  assert.equal(await rows.first().locator('input[readonly]').count(),3);
  assert.equal(await rows.last().locator('input[readonly]').count(),3);
  const input=rows.nth(1).locator('input').first(),original=Number(await input.inputValue());
  await input.fill(String(original+.01));await input.dispatchEvent('change');
  assert.match(await panel.innerText(),/live choreography is unchanged/i);
  const event=page.waitForEvent('download');await panel.getByRole('button',{name:'Download draft candidate'}).click();
  const download=await event,candidate=join(temp,'candidate.json');await download.saveAs(candidate);
  const body=JSON.parse(await readFile(candidate));
  assert.equal(body.matched_export_score_sha256,'2fc4b256aafbb140c7ce1b149ee4e433c7f5d127195a8b57d889970c63aa760e');
  assert.equal(body.full_hd_clip_sha256,'b38e742b50f0d197eb9b4b8ed0a897b4c6d7fb9bfede7378f7adc95f57277764');
  assert.equal(body.adjacent_paths[0].knot_jets[1][0][0],original+.01);
  const output=join(temp,'prepared.json');
  const {stdout}=await run(process.execPath,[join(root,'scripts/lateralus/prepare-matched-export.mjs'),snapshot,clip,output,candidate,'--full-hd'],{cwd:root,maxBuffer:1024*1024});
  assert.equal(JSON.parse(stdout).frames,371);
  assert.deepEqual(errors,[]);
  console.log('Full-HD inspector draft downloaded and passed actual media identity and C2 validation; live preview untouched.');
}finally{await browser.close();await rm(temp,{recursive:true,force:true});}
