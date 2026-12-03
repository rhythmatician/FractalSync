import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3282';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__human-gradient-width-nodes.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const nodes=e.nodes.map(n=>({time:n.time_seconds,value:n.value})),edited=structuredClone(nodes);edited[1].value=200;
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:[],gradient_width:{keyframes:edited,reference_keyframes:nodes,handoff_seconds:1}};
const response=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(plan)});assert.ok(response.ok,await response.clone().text());const preview=await response.json();
const browser=await chromium.launch({headless:true});
try {
 const context=await browser.newContext();
 await context.addInitScript(()=>{for(const type of [WebGLRenderingContext,WebGL2RenderingContext]){const p=type.prototype,oldGet=p.getUniformLocation,oldSet=p.uniform1f;p.getUniformLocation=function(program,name){const result=oldGet.call(this,program,name);if(name==='u_ncycle')this.__gradientLocation=result;return result};p.uniform1f=function(location,value){if(location===this.__gradientLocation)window.__lastGradientWidth=value;return oldSet.call(this,location,value)}}});
 const page=await context.newPage();await page.goto(base+'/choreography');const frame=page.frameLocator('#preview');const audio=frame.locator('audio');await audio.waitFor();await audio.evaluate(a=>{a.currentTime=399});
 const child=page.frames().find(f=>f.url().includes('/rehearsal'));assert.ok(child);
 await child.waitForFunction(()=>Math.abs(window.__lastGradientWidth-288)<.01,{timeout:30000});
 await page.evaluate(data=>document.querySelector('#preview').contentWindow.postMessage({type:'choreography-preview',score:data},location.origin),preview);
 await child.waitForFunction(()=>Math.abs(window.__lastGradientWidth-200)<.01,{timeout:30000});
 await page.evaluate(data=>document.querySelector('#preview').contentWindow.postMessage({type:'choreography-preview',score:data},location.origin),score);
 await child.waitForFunction(()=>Math.abs(window.__lastGradientWidth-288)<.01,{timeout:30000});
 console.log('Gradient width renderer: default 288, edited 200, and restored 288 reached the WebGL uniform.');
}finally{await browser.close()}
