import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3860',browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];let previewRequests=0;
 page.setDefaultTimeout(120000);
 page.on('pageerror',error=>errors.push(error.message));
 page.on('request',request=>{if(request.url().includes('/__choreography-preview'))previewRequests++});
 await page.goto(base+'/choreography');
 const summary=page.getByText('Typed routing',{exact:true});await summary.waitFor();
 const position=await page.locator('#position').innerText();
 await summary.click();await page.getByRole('button',{name:'Enable typed routes'}).click();
 const kick=page.getByRole('spinbutton',{name:'Kick route depth'});await kick.waitFor();
 assert.equal(await kick.inputValue(),'0.24');
 await kick.fill('0.3');const response=page.waitForResponse(response=>{if(!response.url().includes('/__choreography-preview'))return false;try{return JSON.parse(response.request().postData()).routing_document?.routes.find(route=>route.id==='camera.zoom.kick')?.depth.authored.value===.3}catch{return false}},{timeout:90000});await kick.dispatchEvent('change');
 const editedResponse=await response;assert.equal(editedResponse.ok(),true);await editedResponse.finished();
 await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return JSON.parse(value).routing_document?.routes.find(route=>route.id==='camera.zoom.kick')?.depth.authored.value===.3}catch{return false}}),null,{timeout:60000});
 assert.equal(await page.locator('td[data-row="0"] canvas[data-typed-routes]').count(),0);
 const requestsBeforeView=previewRequests;
 const savedBeforeView=await page.evaluate(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).find(value=>{try{return !!JSON.parse(value).routing_document}catch{return false}}));
 await page.getByRole('checkbox',{name:'Show evaluated contributions for Camera zoom'}).check();
 await page.waitForSelector('td[data-row="0"] canvas[data-typed-routes]');
 await page.getByRole('checkbox',{name:'Show Guitar contribution'}).uncheck();
 assert.equal(await page.locator('td[data-row="0"] canvas[data-typed-routes]').first().getAttribute('data-typed-routes'),'camera.zoom.kick');
 const savedAfterView=await page.evaluate(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).find(value=>{try{return !!JSON.parse(value).routing_document}catch{return false}}));
 assert.equal(savedAfterView,savedBeforeView);
 assert.equal(previewRequests,requestsBeforeView);
 const scopes=await page.evaluate(async()=>{const source=await fetch('/__routing-document.json').then(response=>response.json());const saved=Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).map(value=>{try{return JSON.parse(value)}catch{return null}}).find(value=>value?.routing_document);return [source.document.evidence_scope,saved.routing_document.evidence_scope]});
 assert.deepEqual(scopes[1],scopes[0]);
 assert.equal(await page.locator('#error').innerText(),'');
 assert.equal(await page.locator('#position').innerText(),position);
 assert.match(await page.getByLabel('Kick route status').innerText(),/not evaluated in this coverage/);
 await page.reload();await page.getByText('Typed routing',{exact:true}).waitFor();
 await page.getByText('Typed routing',{exact:true}).click();
 await page.waitForFunction(()=>document.querySelector('input[aria-label="Kick route depth"]')?.value==='0.3',null,{timeout:30000});
 assert.equal(await page.getByRole('checkbox',{name:'Show evaluated contributions for Camera zoom'}).isChecked(),true);
 assert.equal(await page.getByRole('checkbox',{name:'Show Guitar contribution'}).isChecked(),false);
 const frame=await (await page.locator('#preview').elementHandle()).contentFrame();
 await frame.evaluate(()=>window.parent.postMessage({type:'rehearsal-time',time:220},location.origin));
 await page.waitForFunction(()=>document.querySelector('output[aria-label="Kick route status"]')?.textContent?.includes('source valid'),null,{timeout:30000});
 const migration=page.getByRole('button',{name:'Extend verified camera zoom coverage'});
 assert.equal(await migration.count(),1);
 {
  assert.match(await migration.locator('xpath=..').innerText(),/clips activation to verified source coverage/i);
  const migratedResponse=page.waitForResponse(response=>response.url().includes('/__routing-migrate-chorus2')&&response.request().method()==='POST',{timeout:90000});
  await migration.click();assert.equal((await migratedResponse).ok(),true);
  await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{const doc=JSON.parse(value).routing_document;return doc?.evidence_scope.parameters.find(item=>item.id==='camera.zoom')?.end_frame_exclusive===17340&&doc.routes.find(route=>route.id==='camera.zoom.kick')?.depth.authored.value===.3}catch{return false}}),null,{timeout:90000});
 }
 assert.deepEqual(errors,[]);console.log('Typed zoom: explicit enable, route edit, preview and reload passed without seeking.');
}finally{await browser.close()}
