import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3970',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1500,height:1000}}),errors=[];page.setDefaultTimeout(120000);page.on('pageerror',error=>errors.push(error.message));await page.goto(base+'/choreography');await page.getByRole('button',{name:'Inspect Verse cyan gain'}).waitFor();
 const slider=page.locator('#timeline-vzoom');
 async function capture(value){await slider.fill(String(value));await slider.dispatchEvent('input');return page.evaluate(()=>[...document.querySelectorAll('#grid tr[data-group]')].filter(row=>!row.hidden&&row.getBoundingClientRect().height>0).map((row,index)=>({key:(row.className||'canonical')+'|'+(row.querySelector('th')?.textContent?.trim()??'')+'|'+index,height:row.getBoundingClientRect().height})));}
 const minimum=await capture(.75),maximum=await capture(3);assert.equal(maximum.length,minimum.length);
 const failures=minimum.flatMap((row,index)=>maximum[index].height/row.height<2.5?[`${row.key}: ${row.height.toFixed(1)}→${maximum[index].height.toFixed(1)}`]:[]);
 assert.deepEqual(failures,[],`Rows failed to scale:\n${failures.join('\n')}`);
 await page.getByRole('button',{name:'Inspect Verse cyan gain'}).click();const cyan=page.getByRole('spinbutton',{name:'Verse cyan gain'});assert.equal(await cyan.inputValue(),'0.48');await cyan.fill('.5');assert.equal(Number(await cyan.inputValue()),.5);await cyan.fill('.48');
 await slider.fill('0.75');await slider.dispatchEvent('input');assert.equal(await page.getByRole('spinbutton',{name:'Verse cyan gain'}).isVisible(),true);assert.deepEqual(errors,[]);
 console.log('Vertical zoom scales all visible rows; selected lane controls remain usable.');
}finally{await browser.close()}
