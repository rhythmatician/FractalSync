import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3333';
const [score,meta,source]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json()),fetch(base+'/__verse-palette.json').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const send=async palette=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,verse_palette:palette})});
const defaults={verse1:source.timing['Verse 1'],verse2:source.timing['Verse 2']};let r=await send(defaults);assert.ok(r.ok,await r.clone().text());let out=await r.json();assert.deepEqual(out.frames,score.frames);assert.equal(out.presentation?.verse_palette,undefined);
const changed=structuredClone(defaults);changed.verse1[0]+=.1;r=await send(changed);assert.ok(r.ok,await r.clone().text());out=await r.json();assert.deepEqual(out.frames,score.frames);assert.deepEqual(out.presentation.verse_palette,changed);
const invalid=structuredClone(defaults);invalid.verse1[0]=invalid.verse1[1];r=await send(invalid);assert.equal(r.ok,false);
console.log('Verse palette HTTP: default bypass, edited continuous-time overrides, invalid timing rejected, score unchanged.');
