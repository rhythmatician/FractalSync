import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3980',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1500,height:1000}}),errors=[];page.setDefaultTimeout(120000);page.on('pageerror',error=>errors.push(error.message));await page.goto(base+'/choreography');
 const row=page.locator('.solo1-zoom-curve-row');await row.waitFor();const audio=page.frameLocator('#preview').locator('audio');await audio.waitFor();await audio.evaluate(element=>{element.currentTime=260});await page.waitForFunction(()=>document.querySelector('#position').textContent.includes('4:20'),null,{timeout:30000});
 await row.getByRole('spinbutton',{name:'Solo 1 new zoom'}).fill('3.8');await row.getByRole('button',{name:'Add at playhead'}).click();
 const saved=predicate=>page.waitForFunction(source=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).some(value=>{try{return (new Function('plan',source))(JSON.parse(value))}catch{return false}}),predicate,{timeout:90000});
 await saved('return plan.solo1_zoom_curve?.nodes.some(node=>node.time===260&&node.value===3.8)');
 async function dragAt(scale){const slider=page.locator('#timeline-vzoom');await slider.fill(String(scale));await slider.dispatchEvent('input');const svg=row.locator('svg'),node=svg.locator('circle[tabindex="0"]');await node.scrollIntoViewIfNeeded();const box=await node.boundingBox(),plot=await svg.boundingBox();await page.mouse.move(box.x+box.width/2,box.y+box.height/2);await page.mouse.down();await page.mouse.move(box.x+box.width/2,box.y+box.height/2-(plot.height-2)*.1,{steps:4});await page.mouse.up();await saved('return plan.solo1_zoom_curve?.nodes.some(node=>node.time===260&&node.value>3.81)');return page.evaluate(()=>Array.from({length:localStorage.length},(_,i)=>localStorage.getItem(localStorage.key(i))).map(value=>{try{return JSON.parse(value)}catch{return null}}).find(value=>value?.solo1_zoom_curve)?.solo1_zoom_curve.nodes.find(node=>node.time===260).value)}
 const small=await dragAt(.75);await page.getByRole('button',{name:'Undo',exact:true}).click();await saved('return plan.solo1_zoom_curve?.nodes.some(node=>node.time===260&&node.value===3.8)');const large=await dragAt(3);assert.ok(Math.abs(small-large)<.01,`Scaled drag changed value: ${small} vs ${large}`);assert.deepEqual(errors,[]);
 console.log('Vertical zoom preserves direct-curve drag mapping at both extremes.');
}finally{await browser.close()}
