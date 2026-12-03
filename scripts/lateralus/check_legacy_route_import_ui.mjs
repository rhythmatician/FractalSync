import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3920',browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.setDefaultTimeout(120000);page.on('pageerror',error=>errors.push(error.message));
 await page.goto(base+'/choreography');
 const saved=predicate=>page.waitForFunction(source=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return (new Function('plan',source))(JSON.parse(value))}catch{return false}}),predicate,{timeout:90000});
 const kick=page.getByRole('spinbutton',{name:'Pre-chorus/Chorus 2 kick zoom gain'}),row=kick.locator('xpath=../..');await kick.waitFor();
 const position=await page.locator('#position').innerText();await kick.fill('.4');await row.getByRole('button',{name:'Set gain'}).click();await saved('return plan.chorus2_kick_zoom?.gain===.4');
 const kickAgain=page.getByRole('spinbutton',{name:'Pre-chorus/Chorus 2 kick zoom gain'}),rowAgain=kickAgain.locator('xpath=../..');await kickAgain.fill('.6');await rowAgain.getByRole('button',{name:'Key at playhead'}).click();await saved('return plan.chorus2_kick_zoom?.keyframes?.[0]?.value===.6');
 await page.getByText('Typed routing',{exact:true}).click();await page.getByRole('button',{name:'Enable typed routes'}).click();
 await saved('return !!plan.routing_document');
 await page.getByRole('button',{name:'Extend verified camera zoom coverage'}).click();await saved('return plan.routing_document?.evidence_scope.parameters[0].end_frame_exclusive===17340');
 const importButton=page.getByRole('button',{name:'Import existing guitar and kick controls'});await importButton.waitFor();await importButton.click();
 await saved('const route=plan.routing_document?.routes.find(route=>route.id==="camera.zoom.kick");return plan.routing_imported_fields?.includes("chorus2_kick_zoom")&&route?.depth.authored.fallback===.4&&route.depth.authored.keys[0]?.value===.6');
 assert.equal(await page.locator('.chorus2-kick-zoom-row').count(),0);assert.equal(await page.locator('.pre2-guitar-zoom-row').count(),0);assert.equal(await page.locator('#position').innerText(),position);
 await page.reload();await page.getByText('Typed routing',{exact:true}).waitFor();await page.getByText('Typed routing',{exact:true}).click();
 await page.getByRole('spinbutton',{name:'Kick route fallback'}).waitFor();
 assert.equal(await page.locator('.chorus2-kick-zoom-row').count(),0);assert.equal(await page.locator('.pre2-guitar-zoom-row').count(),0);
 assert.equal(await page.getByRole('spinbutton',{name:'Kick route fallback'}).inputValue(),'0.4');
 await page.getByRole('checkbox',{name:'Show Kick depth automation'}).check();const lane=page.locator('tr[class^="typed-route-envelope-"]').filter({has:page.locator('svg[aria-label="Song-wide Kick route depth automation"]')});await lane.waitFor();
 const node=lane.locator('circle').first();await node.focus();await page.keyboard.press('Delete');
 await saved('const authored=plan.routing_document?.routes.find(route=>route.id==="camera.zoom.kick")?.depth.authored;return authored?.kind==="envelope"&&authored.keys.length===0&&authored.fallback===.4');
 assert.deepEqual(errors,[]);console.log('Legacy routes: keyed import, fallback, atomic removal and reload passed.');
}finally{await browser.close()}
