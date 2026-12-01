import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3920',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage();await page.goto(base+'/rehearsal');
 await page.evaluate(async()=>{
  const {createRoutingParameterInspector}=await import('/__routing-parameter-inspector.mjs');
  const parameter={id:'test.brightness',label:'Brightness',unit:'brightness',edit_coordinate:'linear',authored:{kind:'constant',value:.5},authored_editable:false};
  const route=(id,policy)=>({id,label:id,parameter_id:parameter.id,bypassed:false,depth:{bounds:{min:0,max:1},authored:{kind:'constant',value:.2}},edit_policy:policy});
  const model={parameters:[parameter],routes:[route('Pinned',{depth_editable:false,depth_automatable:false,bypass_editable:false,removable:false}),route('Editable',{depth_editable:true,depth_automatable:true,bypass_editable:true})]};
  const table=document.createElement('table');table.id='policy-test';table.innerHTML='<tbody><tr><th>Brightness</th><td data-row="0"></td></tr></tbody>';document.body.append(table);
  createRoutingParameterInspector({getPlan:()=>({routing_document:model}),getEvidence:()=>({document:model}),getPreview:()=>null,getTime:()=>0,commit:()=>{},onViewChange:()=>{},getAutomationVisible:()=>false,onAutomationVisibility:()=>{},getGraphMin:()=>0,onGraphMin:()=>{},getGraphMax:()=>1,onGraphMax:()=>{}}).mount(table,parameter.id,0);
  table.querySelector('details').open=true;
 });
 assert.equal(await page.getByRole('spinbutton',{name:'Pinned route depth'}).isDisabled(),true);
 assert.equal(await page.getByRole('checkbox',{name:'Bypass Pinned route'}).isDisabled(),true);
 assert.equal(await page.getByRole('button',{name:'Enable Pinned automation'}).count(),0);
 assert.equal(await page.getByRole('spinbutton',{name:'Editable route depth'}).isEnabled(),true);
 assert.equal(await page.getByRole('button',{name:'Enable Editable automation'}).isEnabled(),true);
 await page.evaluate(async()=>{
  const {createRoutingParameterInspector}=await import('/__routing-parameter-inspector.mjs');
  const model={evidence_scope:{fps:60,parameters:[{id:'test.batch',end_frame_exclusive:10}]},parameters:[{id:'test.batch',label:'Batch',unit:'brightness',edit_coordinate:'linear',authored:{kind:'constant',value:.5}}],routes:[]};
  window.batchPlan={routing_document:model,first:{value:1},second:{value:2}};window.batchCommits=0;
  const table=document.createElement('table');table.id='batch-test';table.innerHTML='<tbody><tr><th>Batch</th><td data-row="0"></td></tr></tbody>';document.body.append(table);
  const originalFetch=window.fetch;window.fetch=async(url,options)=>url==='/partial-import'?new Response(JSON.stringify({document:model,consumed_fields:['first']}),{status:200,headers:{'Content-Type':'application/json'}}):originalFetch(url,options);
  createRoutingParameterInspector({getPlan:()=>window.batchPlan,getEvidence:()=>({document:model,imports:[{id:'batch',label:'Import batch',endpoint:'/partial-import',fields:['first','second'],parameter_id:'test.batch',fps:60,required_end_frame_exclusive:10,atomic:true,description:'Atomic test'}]}),getPreview:()=>null,getTime:()=>0,commit:()=>{window.batchCommits++},onViewChange:()=>{},getAutomationVisible:()=>false,onAutomationVisibility:()=>{},getGraphMin:()=>0,onGraphMin:()=>{},getGraphMax:()=>1,onGraphMax:()=>{}}).mount(table,'test.batch',0);
  table.querySelector('details').open=true;
 });
 await page.getByRole('button',{name:'Import batch'}).click();
 await page.getByRole('status').filter({hasText:'invalid consumed-field list'}).waitFor();
 assert.deepEqual(await page.evaluate(()=>[window.batchCommits,window.batchPlan.first.value,window.batchPlan.second.value]),[0,1,2]);
 console.log('Descriptor policy: pinned route is read-only and editable route remains available.');
}finally{await browser.close()}
