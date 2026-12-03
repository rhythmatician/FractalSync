import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3970',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.setDefaultTimeout(120000);page.on('pageerror',error=>errors.push(error.message));await page.goto(base+'/choreography');
 const saved=predicate=>page.waitForFunction(source=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return (new Function('plan',source))(JSON.parse(value))}catch{return false}}),predicate,{timeout:90000});
 const position=await page.locator('#position').innerText(),handoff=page.locator('.chorus2-handoff-timing-row'),fade=page.locator('.post2-fade-timing-row');await handoff.waitFor();
 await handoff.getByRole('spinbutton',{name:'Chorus 2 peak zoom'}).fill('18');await handoff.getByRole('button',{name:'Set zoom'}).click();await saved('return plan.chorus2_handoff_zoom?.peak_zoom===18');
 await fade.getByRole('spinbutton',{name:'Post-chorus 2 zoom fade start'}).fill('271.8');await fade.getByRole('spinbutton',{name:'Post-chorus 2 zoom fade end'}).fill('272.5');await fade.getByRole('button',{name:'Set fade'}).click();await saved('return plan.chorus2_handoff_zoom?.post2_end_seconds===272.5');
 const zoom=page.locator('td[data-row="0"]').first().locator('xpath=..');await zoom.getByText('Typed routing',{exact:true}).click();await zoom.getByRole('button',{name:'Enable typed routes'}).click();await saved('return !!plan.routing_document');
 await zoom.getByRole('button',{name:'Extend verified camera zoom coverage'}).click();await saved('return plan.routing_document?.evidence_scope.parameters.find(item=>item.id==="camera.zoom")?.end_frame_exclusive===17340');
 await zoom.getByRole('button',{name:'Import existing zoom handoff controls'}).click();
 await saved('const p=plan.routing_document?.parameters.find(item=>item.id==="camera.zoom");return plan.routing_imported_fields?.includes("chorus2_handoff_zoom")&&p?.authored.bindings?.some(binding=>binding.label==="Chorus peak zoom"&&binding.value===18)&&p.authored.bindings.some(binding=>binding.label==="Post 2 fade end"&&binding.value===272.5)');
 assert.equal(await handoff.count(),0);assert.equal(await fade.count(),0);assert.equal(await page.locator('#position').innerText(),position);
 await page.reload();const restored=page.locator('td[data-row="0"]').first().locator('xpath=..');await restored.getByText('Typed routing',{exact:true}).waitFor();await restored.getByText('Typed routing',{exact:true}).click();
 await page.getByRole('spinbutton',{name:'Chorus peak zoom'}).waitFor();assert.equal(await page.getByRole('spinbutton',{name:'Chorus peak zoom'}).inputValue(),'18');assert.equal(await page.getByRole('spinbutton',{name:'Post 2 fade end'}).inputValue(),'272.5');assert.equal(await handoff.count(),0);assert.equal(await fade.count(),0);assert.deepEqual(errors,[]);
 console.log('Canonical zoom: handoff and fade import, row removal and reload passed without seeking.');
}finally{await browser.close()}
