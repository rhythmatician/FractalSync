import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3930',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.setDefaultTimeout(120000);page.on('pageerror',error=>errors.push(error.message));
 await page.goto(base+'/choreography');const zoom=page.locator('td[data-row="0"]').first().locator('xpath=..');await zoom.getByText('Typed routing',{exact:true}).waitFor();
 const position=await page.locator('#position').innerText();await zoom.getByText('Typed routing',{exact:true}).click();await zoom.getByRole('button',{name:'Enable typed routes'}).click();
 await zoom.getByRole('button',{name:'Add verified brightness source'}).click();
 await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return JSON.parse(value).routing_document?.parameters.some(parameter=>parameter.id==='color.brightness')}catch{return false}}),null,{timeout:90000});
 const brightness=page.locator('td[data-row="9"]').first().locator('xpath=..');await brightness.getByText('Typed routing',{exact:true}).click();
 assert.equal(await brightness.getByRole('spinbutton',{name:'Held low route depth'}).isDisabled(),true);assert.equal(await brightness.getByRole('checkbox',{name:'Bypass Held low route'}).isDisabled(),true);
 const high=brightness.getByRole('spinbutton',{name:'High band route depth'});assert.equal(await high.inputValue(),'0.18');await high.fill('.2');await high.dispatchEvent('change');
 await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return JSON.parse(value).routing_document?.routes.find(route=>route.id==='color.brightness.high')?.depth.authored.value===.2}catch{return false}}),null,{timeout:90000});
 await brightness.getByRole('checkbox',{name:'Show evaluated contributions for Brightness'}).check();await page.waitForSelector('td[data-row="9"] canvas[data-typed-routes*="color.brightness.high"]');
 assert.equal(await page.locator('#position').innerText(),position);assert.equal(await page.locator('#error').innerText(),'');
 await page.reload();const restored=page.locator('td[data-row="9"]').first().locator('xpath=..');await restored.getByText('Typed routing',{exact:true}).waitFor();await restored.getByText('Typed routing',{exact:true}).click();
 await page.waitForFunction(()=>document.querySelector('input[aria-label="High band route depth"]')?.value==='0.2',null,{timeout:90000});assert.deepEqual(errors,[]);
 console.log('Typed brightness: shared graph, read-only source policy, additive trace and reload passed.');
}finally{await browser.close()}
