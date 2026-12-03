import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3910';
const get=async p=>{const r=await fetch(base+p);assert.ok(r.ok,await r.clone().text());return r.json()};
const [score,meta,fixture]=await Promise.all([get('/__rehearsal.json'),get('/__choreography-metadata'),get('/__routing-document.json')]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const post=(path,value)=>fetch(base+path,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(value)});
let r=await post('/__routing-migrate-chorus2',fixture.document);assert.ok(r.ok,await r.clone().text());const expanded=await r.json();
r=await post('/__routing-upgrade-chorus2-depths',expanded);assert.ok(r.ok,await r.clone().text());const upgraded=await r.json();assert.ok(upgraded.routes.every(x=>x.depth.bounds.max===Number.MAX_VALUE));
r=await post('/__routing-upgrade-chorus2-depths',upgraded);assert.ok(!r.ok);
r=await post('/__choreography-preview',{...plan,routing_document:upgraded});assert.ok(r.ok,await r.clone().text());assert.deepEqual((await r.json()).frames,score.frames);
const keys=[{id:'a',time:228,value:.5},{id:'b',time:232,value:1.6},{id:'c',time:235,value:.6}];
for(const [mode,legacyMode] of [['linear','linear'],['quintic','quintic'],['septic','smooth']]){
 const doc=structuredClone(upgraded);doc.routes.find(x=>x.id==='camera.zoom.kick').depth.authored={kind:'envelope',interpolation:mode,keys};
 r=await post('/__choreography-preview',{...plan,routing_document:doc});assert.ok(r.ok,await r.clone().text());const actual=await r.json();
 r=await post('/__choreography-preview',{...plan,chorus2_kick_zoom:{gain:.24,reference_gain:.24,interpolation:legacyMode,keyframes:keys.map(({time,value})=>({time,value}))}});assert.ok(r.ok,await r.clone().text());const legacy=await r.json();
 for(let i=0;i<score.frames.length;i++)assert.ok(Math.abs(actual.frames[i][4]-legacy.frames[i][4])<2e-12,`${mode} frame ${i}`);
}
const bad=structuredClone(upgraded);bad.routes[0].depth.authored={kind:'constant',value:-1};r=await post('/__choreography-preview',{...plan,routing_document:bad});assert.ok(!r.ok);
r=await post('/__choreography-preview',{...plan,routing_document:upgraded,chorus2_kick_zoom:{gain:.48,reference_gain:.24}});assert.ok(r.ok,await r.clone().text());assert.equal((await r.json()).routing_projection,undefined);
console.log('Typed route depth HTTP: range upgrade, original exactness, all legacy envelope modes and kick tail, negative rejection, neutral pass-through.');
