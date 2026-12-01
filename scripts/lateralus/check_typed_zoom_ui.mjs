import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3860',browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];
 page.setDefaultTimeout(120000);
 page.on('pageerror',error=>errors.push(error.message));
 await page.goto(base+'/choreography');
 const summary=page.getByText('Typed routing',{exact:true});await summary.waitFor();
 const position=await page.locator('#position').innerText();
 await summary.click();await page.getByRole('button',{name:'Enable typed routes'}).click();
 const kick=page.getByRole('spinbutton',{name:'Kick route depth'});await kick.waitFor();
 assert.equal(await kick.inputValue(),'0.24');
 await kick.fill('0.3');const response=page.waitForResponse(response=>{if(!response.url().includes('/__choreography-preview'))return false;try{return JSON.parse(response.request().postData()).routing_document?.routes.find(route=>route.id==='camera.zoom.kick')?.depth.authored.value===.3}catch{return false}},{timeout:90000});await kick.dispatchEvent('change');
 const editedResponse=await response;assert.equal(editedResponse.ok(),true);await editedResponse.finished();
 await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return JSON.parse(value).routing_document?.routes.find(route=>route.id==='camera.zoom.kick')?.depth.authored.value===.3}catch{return false}}),null,{timeout:60000});
 await page.waitForSelector('td[data-row="0"] canvas[data-typed-routes]');
 const scopes=await page.evaluate(async()=>{const source=await fetch('/__routing-document.json').then(response=>response.json());const saved=Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).map(value=>{try{return JSON.parse(value)}catch{return null}}).find(value=>value?.routing_document);return [source.document.evidence_scope,saved.routing_document.evidence_scope]});
 assert.deepEqual(scopes[1],scopes[0]);
 assert.equal(await page.locator('#error').innerText(),'');
 assert.equal(await page.locator('#position').innerText(),position);
 await page.reload();await page.getByText('Typed routing',{exact:true}).waitFor();
 await page.getByText('Typed routing',{exact:true}).click();
 await page.waitForFunction(()=>document.querySelector('input[aria-label="Kick route depth"]')?.value==='0.3',null,{timeout:30000});
 assert.deepEqual(errors,[]);console.log('Typed zoom: explicit enable, route edit, preview and reload passed without seeking.');
}finally{await browser.close()}
