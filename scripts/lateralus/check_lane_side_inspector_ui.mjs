import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3940',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.setDefaultTimeout(120000);page.on('pageerror',error=>{errors.push(error.message);console.error(error.message)});
 await page.goto(base+'/choreography');const button=page.getByRole('button',{name:'Inspect Verse cyan gain'});await button.waitFor();
 const position=await page.locator('#position').innerText(),row=page.locator('.verse1-cyan-row');
 assert.equal(await row.locator('th input,th select').count(),0);await button.click();
 const panel=page.getByRole('complementary',{name:'Selected lane inspector'}),input=panel.getByRole('spinbutton',{name:'Verse cyan gain'});
 assert.equal(await input.inputValue(),'0.48');assert.equal(await page.locator('#position').innerText(),position);
 await input.fill('.5');await panel.getByRole('button',{name:'Set gain'}).click();
 await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return JSON.parse(value).verse1_cyan?.gain===.5}catch{return false}}),null,{timeout:90000});
 assert.equal(await panel.getByRole('spinbutton',{name:'Verse cyan gain'}).inputValue(),'0.5');
 await page.getByRole('button',{name:'Undo',exact:true}).click();await page.waitForFunction(()=>document.querySelector('#lane-side-inspector input[aria-label="Verse cyan gain"]')?.value==='0.48',null,{timeout:90000});
 await page.getByRole('button',{name:'Hide lane inspector'}).click();assert.equal(await panel.isVisible(),false);await page.getByRole('button',{name:'Show lane inspector'}).click();assert.equal(await panel.isVisible(),true);
 assert.equal(await panel.getByRole('spinbutton',{name:'Verse cyan gain'}).inputValue(),'0.48');await page.getByRole('button',{name:'Inspect Verse magenta gain'}).click();assert.equal(await panel.getByRole('spinbutton',{name:'Verse magenta gain'}).inputValue(),'0.14');
 assert.equal(await page.locator('#position').innerText(),position);assert.deepEqual(errors,[]);console.log('Seed inspector: compact labels, live controls, undo, hide/show and lane selection passed without seeking.');
}finally{await browser.close()}
