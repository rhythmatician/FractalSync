import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3940',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.setDefaultTimeout(120000);page.on('pageerror',error=>errors.push(error.message));
 await page.goto(base+'/choreography');const zoom=page.locator('td[data-row="0"]').first().locator('xpath=..');await zoom.getByText('Typed routing',{exact:true}).waitFor();await zoom.getByText('Typed routing',{exact:true}).click();await zoom.getByRole('button',{name:'Enable typed routes'}).click();
 await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return !!JSON.parse(value).routing_document}catch{return false}}),null,{timeout:90000});
 const metadata=await page.request.get(base+'/__routing-document.json').then(response=>response.json()),providers=metadata.provider_batches[0].providers;
 const batch=page.getByRole('button',{name:'Add verified brightness sources'});await batch.waitFor();
 assert.equal(await zoom.locator('input[type="checkbox"][aria-label^="Select "]:checked').count(),providers.length);await batch.click();
 await page.waitForFunction(count=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return JSON.parse(value).routing_document?.evidence_scope.parameters.filter(item=>item.id==='color.brightness').length===count}catch{return false}}),providers.length,{timeout:90000});
 assert.equal(await page.getByRole('button',{name:'Add verified brightness sources'}).count(),0);
 const result=await page.evaluate(async()=>{
  const key=Object.keys(localStorage).find(key=>{try{return !!JSON.parse(localStorage.getItem(key)).routing_document}catch{return false}}),plan=JSON.parse(localStorage.getItem(key));
  const preview=await fetch('/__choreography-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(plan)});if(!preview.ok)throw Error(await preview.text());const score=await preview.json();return {clocks:score.routing_projection.filter(trace=>trace.parameter_id==='color.brightness').map(trace=>trace.clock),scenes:plan.scenes};
 });
 assert.equal(result.clocks.length,providers.length);assert.deepEqual(result.clocks.map(clock=>[clock.first_frame,clock.end_frame_exclusive]),providers.map(provider=>[provider.first_frame,provider.end_frame_exclusive]));
 await page.reload();const brightness=page.locator('td[data-row="9"]').first().locator('xpath=..');await brightness.getByText('Typed routing',{exact:true}).waitFor();await brightness.getByText('Typed routing',{exact:true}).click();
 await page.getByRole('checkbox',{name:'Show evaluated contributions for Brightness'}).check();
 for(const clock of result.clocks){const time=(clock.first_frame+10)/clock.fps,index=result.scenes.findIndex(scene=>scene.start<=time&&time<scene.end);await page.waitForSelector(`td[data-row="9"][data-scene="${index}"] canvas[data-typed-routes]`,{timeout:90000})}
 const frame=await (await page.locator('#preview').elementHandle()).contentFrame(),ordered=[...result.clocks].sort((a,b)=>a.first_frame-b.first_frame);
 for(let i=0;i+1<ordered.length;i++){const first=ordered[i],next=ordered[i+1];assert.ok(first.end_frame_exclusive<=next.first_frame);if(first.end_frame_exclusive===next.first_frame)continue;const gap=(first.end_frame_exclusive/first.fps+next.first_frame/next.fps)/2;await frame.evaluate(time=>window.parent.postMessage({type:'rehearsal-time',time},location.origin),gap);await page.waitForFunction(()=>{const row=document.querySelector('td[data-row="9"]')?.closest('tr'),outputs=[...(row?.querySelectorAll('output[aria-label$="route status"]')??[])];return outputs.length>0&&outputs.every(output=>output.textContent.includes('not evaluated in this coverage'))},null,{timeout:30000})}
 assert.deepEqual(errors,[]);console.log('Real disjoint brightness: every stack rendered and gaps remained unavailable.');
}finally{await browser.close()}
