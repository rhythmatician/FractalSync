import test from 'node:test';
import assert from 'node:assert/strict';
import { createPreviewSampler, readPreviewClock } from './editor-playback.mjs';

function fixture() {
  const requests=[], displayed=[], failures=[];
  const sampler=createPreviewSampler({
    fetchFrame: request => new Promise((resolve,reject)=>requests.push({request,resolve,reject})),
    present: (frame,request)=>displayed.push([request.revision,frame.time_seconds]),
    refuse: (error,request)=>failures.push([request.revision,request.time_seconds,error.message]),
  });
  const complete=(index,time=requests[index].request.time_seconds)=>requests[index].resolve({time_seconds:time});
  return {sampler,requests,displayed,failures,complete};
}

test('requests coalesce without moving or interpolating valid sample times',async()=>{
  const f=fixture();
  const first=f.sampler.sample(1,0.123456789);
  const dropped=f.sampler.sample(1,0.124567891);
  const latest=f.sampler.sample(1,0.125678912);
  assert.equal(await dropped,false);
  assert.equal(f.requests.length,1);
  f.complete(0);
  assert.equal(await first,true);
  assert.deepEqual(f.requests[1].request,{revision:1,time_seconds:0.125678912});
  f.complete(1);
  assert.equal(await latest,true);
  assert.deepEqual(f.displayed,[[1,0.123456789],[1,0.125678912]]);
});

test('invalidation prevents a stale seek or old revision from presenting',async()=>{
  const f=fixture();
  const old=f.sampler.sample(1,4);
  const dropped=f.sampler.sample(1,5);
  f.sampler.invalidate();
  assert.equal(await dropped,false);
  const next=f.sampler.sample(2,0.125);
  f.complete(0);
  assert.equal(await old,false);
  f.complete(1);
  assert.equal(await next,true);
  assert.deepEqual(f.displayed,[[2,0.125]]);
});

test('obsolete errors do not stop the new interval; wrong timestamps refuse',async()=>{
  const f=fixture();
  const old=f.sampler.sample(1,1);
  f.sampler.invalidate();
  const next=f.sampler.sample(1,2);
  f.requests[0].reject(Error('obsolete'));
  assert.equal(await old,false);
  f.complete(1,1.99);
  assert.equal(await next,false);
  assert.deepEqual(f.displayed,[]);
  assert.equal(f.failures.length,1);
  assert.match(f.failures[0][2],/requested song time/);
});

test('same-time requests share work and cancel obsolete queued targets',async()=>{
  const f=fixture();
  const a=f.sampler.sample(1,1);
  const b=f.sampler.sample(1,2);
  const again=f.sampler.sample(1,1);
  assert.equal(a,again);
  assert.equal(await b,false);
  f.complete(0);
  assert.equal(await a,true);
  assert.equal(f.requests.length,1);
});

test('media clock never falls through to elapsed wall time at pause, stall or EOF',()=>{
  const clock={source:'media',now:1000,time:0.3};
  assert.deepEqual(readPreviewClock(clock,10000,{currentTime:0.45,paused:false},3),
    {time:0.45,stopped:false,mediaEnded:false});
  assert.deepEqual(readPreviewClock(clock,10001,{currentTime:0.45,paused:false},3),
    {time:0.45,stopped:false,mediaEnded:false});
  assert.deepEqual(readPreviewClock(clock,10002,{currentTime:0.47,paused:true},3),
    {time:0.47,stopped:true,mediaEnded:false});
  assert.deepEqual(readPreviewClock(clock,10003,{currentTime:0.6,paused:true,ended:true},3),
    {time:0.6,stopped:true,mediaEnded:true});
});

test('unmonitored playback has one monotonic anchor and exact project endpoint',()=>{
  const clock={source:'monotonic',now:1000,time:0.3};
  assert.equal(readPreviewClock(clock,999,{},3).time,0.3);
  assert.equal(readPreviewClock(clock,1250,{},3).time,0.55);
  assert.deepEqual(readPreviewClock(clock,5000,{},3),{time:3,stopped:true,mediaEnded:false});
});
