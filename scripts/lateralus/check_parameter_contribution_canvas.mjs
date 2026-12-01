import assert from 'node:assert/strict';
import {drawLogContributions} from './parameter-contribution-canvas.mjs';

const paths=[],ctx={beginPath(){this.path=[]},moveTo(...p){this.path.push(p)},lineTo(...p){this.path.push(p)},closePath(){},fill(){paths.push(this.path)}};
const value=(frame,valid=true)=>({frame,value:{valid,authored_log:1,routes:[{route_id:'low',stack_before_log:1,stack_after_log:1.2},{route_id:'high',stack_before_log:1.2,stack_after_log:1.1}]}});
const trace={clock:{fps:1,first_frame:0,end_frame_exclusive:4},frames:[value(0),value(1),value(2,false),value(3)]};
assert.deepEqual(drawLogContributions(ctx,{trace,start:0,end:3,width:4,height:108,min:0,max:2}),['low','high']);
assert.equal(paths.length,2); // Invalid frame splits the path; no fabricated bridge across it.
assert.deepEqual(paths[0][0],[0,54]);
assert.deepEqual(paths[1][0],[0,44]); // Second route starts at baseline + first contribution.
paths.length=0;
assert.deepEqual(drawLogContributions(ctx,{trace,start:0,end:3,width:4,height:108,min:0,max:2,showRoute:id=>id==='high'}),['high']);
assert.deepEqual(paths[0][0],[0,44]); // Hiding a layer does not change the evaluator's bounds.
assert.deepEqual(drawLogContributions(ctx,{trace:null,start:0,end:1,width:2,height:10,min:0,max:1}),[]);
console.log('Evaluated log contribution stacking and invalid-coverage gaps passed.');
