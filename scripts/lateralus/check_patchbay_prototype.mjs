import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3224',browser=await chromium.launch({headless:true,...(process.env.PLAYWRIGHT_EXECUTABLE_PATH?{executablePath:process.env.PLAYWRIGHT_EXECUTABLE_PATH}:{})});
try{
 const page=await browser.newPage({viewport:{width:1600,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/choreography');await page.waitForSelector('[data-cable="0"]',{state:'attached'});
 assert.match(await page.locator('#patchbay').innerText(),/Prototype data/);
 assert.match(await page.locator('#patchbay').innerText(),/session/);
 await page.locator('#grid td[data-row="4"]').first().waitFor();
 const reference=await page.evaluate(()=>fetch('/__rehearsal.json').then(r=>r.json()));
 const frame=page.frameLocator('#preview');await frame.locator('audio').evaluate(a=>{a.currentTime=10});
 await page.waitForFunction(()=>document.querySelector('[data-cable="0"]')?.classList.contains('is-active'));
 assert.match(await page.locator('[data-cable="0"]').getAttribute('class'),/is-active/);

 const controls=page.locator('.patch-controls-menu');
 const destination=id=>page.locator(`[data-control="${id}"]`);
 const toggle=id=>controls.locator(`input[value="${id}"]`);
 const cutoffLabels=page.locator('[data-cutoff]');
 const cutoffValues=await cutoffLabels.allTextContents();
 assert.equal(cutoffValues.length,2);
 for(const value of cutoffValues)assert.match(value,/Hz$/);
 for(const id of ['crossover_low_hz','crossover_high_hz']){
  assert(await destination(id).isHidden(),'Cutoff destinations start hidden.');
  assert.equal(await toggle(id).isChecked(),false);
 }
 await controls.locator('summary').click();
 for(const id of ['crossover_low_hz','crossover_high_hz']){
  await toggle(id).check();assert(await destination(id).isVisible());
  await toggle(id).uncheck();assert(await destination(id).isHidden());
 }
 async function assertCableAligned(selector,id){
  const distance=await page.locator(selector).evaluate((path,id)=>{
   const port=document.querySelector(`[data-control="${id}"] .patch-input-port`);
   const end=path.getPointAtLength(path.getTotalLength());
   const cablePoint=new DOMPoint(end.x,end.y).matrixTransform(path.getScreenCTM());
   const portPoint=new DOMPoint(port.cx.baseVal.value,port.cy.baseVal.value).matrixTransform(port.getScreenCTM());
   return Math.hypot(cablePoint.x-portPoint.x,cablePoint.y-portPoint.y);
  },id);
  assert(distance<.1,`${selector} remains connected to ${id} after relayout.`);
 }
 const originalPath=await page.locator('[data-cable="0"] .patch-wire').getAttribute('d');
 await toggle('zoom').uncheck();
 assert(await destination('zoom').isHidden());
 assert.equal(await page.locator('.patch-phase-route').getAttribute('hidden'),'');
 assert.notEqual(await page.locator('[data-cable="0"] .patch-wire').getAttribute('d'),originalPath);
 await assertCableAligned('[data-cable="0"] .patch-wire','seed_real');
 await assertCableAligned('[data-cable="0"] .patch-hit','seed_real');
 await assertCableAligned('[data-cable="2"] .patch-wire','brightness');
 await toggle('seed_real').uncheck();
 assert(await destination('seed_real').isHidden());
 for(const index of [0,1])assert(await page.locator(`[data-cable="${index}"]`).isHidden());
 await toggle('seed_real').check();
 assert(await page.locator('[data-cable="0"]').isVisible());
 await toggle('zoom').focus();await page.keyboard.press('Space');
 assert(await toggle('zoom').isChecked(),'The visibility menu supports keyboard toggles.');
 assert(await destination('zoom').isVisible());
 assert.equal(await page.locator('.patch-phase-route').getAttribute('hidden'),null);
 await assertCableAligned('.patch-phase-route','zoom');
 assert.equal(await page.locator('[data-cable="0"] .patch-wire').getAttribute('d'),originalPath);
 assert.deepEqual(await cutoffLabels.allTextContents(),cutoffValues,'Hiding destinations retains Crossover readouts.');
 for(const label of await cutoffLabels.all())assert(await label.isVisible());
 await controls.locator('summary').click();

 // Jumps reveal hidden lane groups and focus the existing label, including
 // the seed label that contains the current side-inspector button.
 await page.locator('#lane-filters button[data-group="seed"]').click();
 await destination('seed_real').focus();await page.keyboard.press('Enter');
 assert.equal(await page.locator('#lane-filters button[data-group="seed"]').getAttribute('aria-pressed'),'true');
 assert(await page.locator('#grid td[data-row="4"]').first().evaluate(cell=>document.activeElement===cell.parentElement.firstElementChild));
 assert(await page.locator('#grid td[data-row="4"]').first().evaluate(cell=>!!cell.parentElement.firstElementChild.querySelector('.lane-label-content [data-inspect-lane]')));
 await page.keyboard.press('Tab');
 const inspectSeed=page.getByRole('button',{name:'Inspect Re(c)',exact:true});
 assert(await inspectSeed.evaluate(button=>document.activeElement===button));
 await page.keyboard.press('Enter');
 assert.equal(await inspectSeed.getAttribute('aria-pressed'),'true');
 assert.equal(await page.locator('#lane-side-inspector [data-inspector-title]').textContent(),'Re(c)');
 await page.locator('#lane-filters button[data-group="crossover"]').click();
 await page.locator('[data-jump="crossover_low_hz crossover_high_hz"]').focus();await page.keyboard.press('Space');
 assert.equal(await page.locator('#lane-filters button[data-group="crossover"]').getAttribute('aria-pressed'),'true');
 assert(await page.locator('#grid td[data-row="15"]').first().evaluate(cell=>document.activeElement===cell.parentElement.firstElementChild));
 for(const id of ['crossover_low_hz','crossover_high_hz'])assert(await destination(id).isHidden());

 await page.locator('[data-cable="0"]').click();
 await page.locator('[data-strip="0"] [data-edit-gain]').click();
 await page.locator('.patch-gain-editor input').fill('0');await page.locator('.patch-gain-editor button').click();
 await page.waitForFunction(()=>!document.querySelector('[data-cable="0"]')?.classList.contains('is-active'));
 assert.doesNotMatch(await page.locator('[data-cable="0"]').getAttribute('class'),/is-active/);
 const [download]=await Promise.all([page.waitForEvent('download'),page.locator('#download').click()]);let saved='';for await(const chunk of await download.createReadStream())saved+=chunk;
 const plan=JSON.parse(saved),response=await page.request.post(base+'/__choreography-preview',{data:plan});
 if(!response.ok())assert.fail(`Choreography preview returned HTTP ${response.status()}: ${(await response.text()).slice(-16000)}`);
 const result=await response.json();assert.deepEqual(result.frames,reference.frames);
 assert.deepEqual(errors,[]);console.log('Session-only patch bay: Controls visibility, Crossover readouts, cable relayout, keyboard lane focus, active and zero-gain states; approved reference unchanged.');
}finally{await browser.close()}
