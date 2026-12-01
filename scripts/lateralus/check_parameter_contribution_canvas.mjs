import assert from 'node:assert/strict';
import {drawEvaluatedContributions,tracesForParameter,traceAtTime} from './parameter-contribution-canvas.mjs';

const paths=[],ctx={beginPath(){this.path=[]},moveTo(...p){this.path.push(p)},lineTo(...p){this.path.push(p)},closePath(){},fill(){paths.push(this.path)}};
const value=(frame,valid=true)=>({frame,value:{valid,authored_log:1,routes:[{route_id:'low',stack_before_log:1,stack_after_log:1.2},{route_id:'high',stack_before_log:1.2,stack_after_log:1.1}]}});
const trace={clock:{fps:1,first_frame:0,end_frame_exclusive:4},frames:[value(0),value(1),value(2,false),value(3)]};
assert.deepEqual(drawEvaluatedContributions(ctx,{trace,start:0,end:3,width:4,height:108,min:0,max:2}),['low','high']);
assert.equal(paths.length,2); // Invalid frame splits the path; no fabricated bridge across it.
assert.deepEqual(paths[0][0],[0,54]);
assert.deepEqual(paths[1][0],[0,44]); // Second route starts at baseline + first contribution.
paths.length=0;
assert.deepEqual(drawEvaluatedContributions(ctx,{trace,start:0,end:3,width:4,height:108,min:0,max:2,showRoute:id=>id==='high'}),['high']);
assert.deepEqual(paths[0][0],[0,44]); // Hiding a layer does not change the evaluator's bounds.
assert.deepEqual(drawEvaluatedContributions(ctx,{trace:null,start:0,end:1,width:2,height:10,min:0,max:1}),[]);
const additive={...trace,frames:trace.frames.map(item=>({...item,value:{...item.value,routes:item.value.routes.map(route=>({route_id:route.route_id,stack_before:route.stack_before_log,stack_after:route.stack_after_log}))}}))};
paths.length=0;assert.deepEqual(drawEvaluatedContributions(ctx,{trace:additive,start:0,end:3,width:4,height:108,min:0,max:2}),['low','high']);assert.deepEqual(paths[1][0],[0,44]);
const signed={...additive,frames:additive.frames.map(item=>({...item,value:{...item.value,routes:[{route_id:'signed',stack_before:-.2,stack_after:.2}]}}))};
paths.length=0;assert.deepEqual(drawEvaluatedContributions(ctx,{trace:signed,start:0,end:3,width:4,height:108,min:-1,max:1}),['signed']);assert.deepEqual(paths[0][0],[0,64]);
const invalid={...signed,frames:signed.frames.map(item=>({...item,value:{...item.value,valid:false}}))};assert.deepEqual(drawEvaluatedContributions(ctx,{trace:invalid,start:0,end:3,width:4,height:108,min:-1,max:1}),[]);
const later={...trace,parameter_id:'p',clock:{fps:1,first_frame:10,end_frame_exclusive:12}},first={...trace,parameter_id:'p'},projection=[first,later];
assert.equal(tracesForParameter(projection,'p').length,2);assert.equal(traceAtTime(projection,'p',2),first);assert.equal(traceAtTime(projection,'p',5),undefined);assert.equal(traceAtTime(projection,'p',10),later);assert.equal(traceAtTime(projection,'p',12),undefined);
console.log('Evaluated contribution stacking, disjoint coverage and gaps passed.');
