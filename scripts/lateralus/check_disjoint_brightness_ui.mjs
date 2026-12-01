import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3940',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.setDefaultTimeout(120000);page.on('pageerror',error=>errors.push(error.message));
 await page.goto(base+'/choreography');const zoom=page.locator('td[data-row="0"]').first().locator('xpath=..');await zoom.getByText('Typed routing',{exact:true}).waitFor();await zoom.getByText('Typed routing',{exact:true}).click();await zoom.getByRole('button',{name:'Enable typed routes'}).click();
 await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return !!JSON.parse(value).routing_document}catch{return false}}),null,{timeout:90000});
 const batch=page.getByRole('button',{name:'Add verified brightness sources'});await batch.waitFor();
 assert.equal(await zoom.locator('input[type="checkbox"][aria-label^="Select "]:checked').count(),2);await batch.click();
 await page.waitForFunction(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return JSON.parse(value).routing_document?.evidence_scope.parameters.filter(item=>item.id==='color.brightness').length===2}catch{return false}}),null,{timeout:90000});
 assert.equal(await page.getByRole('button',{name:'Add verified brightness sources'}).count(),0);
 const result=await page.evaluate(async()=>{
  const key=Object.keys(localStorage).find(key=>{try{return !!JSON.parse(localStorage.getItem(key)).routing_document}catch{return false}}),plan=JSON.parse(localStorage.getItem(key));
  const preview=await fetch('/__choreography-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(plan)});if(!preview.ok)throw Error(await preview.text());const score=await preview.json();return {clocks:score.routing_projection.filter(trace=>trace.parameter_id==='color.brightness').map(trace=>trace.clock),scenes:plan.scenes};
 });
 assert.equal(result.clocks.length,2);assert.ok(result.clocks[0].end_frame_exclusive<result.clocks[1].first_frame);
 await page.reload();const brightness=page.locator('td[data-row="9"]').first().locator('xpath=..');await brightness.getByText('Typed routing',{exact:true}).waitFor();await brightness.getByText('Typed routing',{exact:true}).click();
 await page.getByRole('checkbox',{name:'Show evaluated contributions for Brightness'}).check();
 for(const clock of result.clocks){const time=(clock.first_frame+10)/clock.fps,index=result.scenes.findIndex(scene=>scene.start<=time&&time<scene.end);await page.waitForSelector(`td[data-row="9"][data-scene="${index}"] canvas[data-typed-routes]`,{timeout:90000})}
 const gap=(result.clocks[0].end_frame_exclusive/result.clocks[0].fps+result.clocks[1].first_frame/result.clocks[1].fps)/2,frame=await (await page.locator('#preview').elementHandle()).contentFrame();await frame.evaluate(time=>window.parent.postMessage({type:'rehearsal-time',time},location.origin),gap);
 await page.waitForFunction(()=>[...document.querySelectorAll('output[aria-label$="route status"]')].some(output=>output.textContent.includes('not evaluated in this coverage')),null,{timeout:30000});
 assert.deepEqual(errors,[]);console.log('Real disjoint brightness: both stacks rendered and the gap remained unavailable.');
}finally{await browser.close()}
