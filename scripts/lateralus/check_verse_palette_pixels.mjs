// Compare actual browser SVG-filter pixels produced by the page and Rust tables.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const rust=JSON.parse(await readFile('tmp/verse-palette-rust-tables.json','utf8'));
const source=JSON.parse(await readFile('docs/research/lateralus/verse-palette-source.json','utf8'));
const score=JSON.parse(await readFile('docs/research/lateralus/choreography-snapshot.json','utf8'));
const html=await readFile('scripts/lateralus/rehearsal.html','utf8');
const pick=pattern=>{const match=html.match(pattern);if(!match)throw Error('Missing page palette code');return match[0]};
const paletteCode=[pick(/const versePalettes=\{[\s\S]*?\n\};/),pick(/const verseTiming=\{[\s\S]*?\n\};/),pick(/const ease=value=>\{[^\n]*\};/),"const verseChannels=[...document.querySelector('#verse-palette feComponentTransfer').children];",pick(/function setVersePalette\([\s\S]*?\n\}/),'window.testVersePalette=(time,label)=>setVersePalette(time,verseTiming[label]);'].join('\n');
const base=process.argv[2]??'http://127.0.0.1:3192',browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:500,height:220},deviceScaleFactor:1});await page.goto(base+'/rehearsal');
 await page.addScriptTag({content:paletteCode});await page.evaluate(()=>{const c=document.createElement('canvas');c.id='palette-test-strip';c.width=256;c.height=100;c.style='position:fixed;left:0;top:0;z-index:99999;filter:url(#verse-palette)';const x=c.getContext('2d');for(let i=0;i<256;i++){x.fillStyle=`rgb(${i},${255-i},${(i*37)%256})`;x.fillRect(i,0,1,100)}document.body.append(c)});
 await page.evaluate(async()=>{const wasm=await import('/src/wasm/orbit_synth_wasm.js');await wasm.default();window.testVerseWasm=wasm.rehearsal_verse_palette});
 const strip=page.locator('#palette-test-strip');
 for(const [label,first,end,offset] of [['Verse 1',5931,7443,0],['Verse 2',10721,12213,1512]]){
  for(const frame of [first,first+1,Math.floor((first+end)/2),end-2,end-1]){
   await page.evaluate(([label,time])=>window.testVersePalette(time,label),[label,frame/60]);const actual=await strip.screenshot();
   await page.evaluate(rows=>{const channels=[...document.querySelector('#verse-palette feComponentTransfer').children];for(let i=0;i<3;i++)channels[i].setAttribute('tableValues',rows[i].map(v=>v.toFixed(4)).join(' '))},rust[offset+frame-first]);const expected=await strip.screenshot();
   assert(actual.equals(expected),`${label} frame ${frame} differs`);
   const time=frame/60+.004;
   await page.evaluate(([label,time])=>window.testVersePalette(time,label),[label,time]);const actualContinuous=await strip.screenshot();
   await page.evaluate(([verse,time,timing])=>{const values=window.testVerseWasm(verse,time,new Float64Array(timing));const channels=[...document.querySelector('#verse-palette feComponentTransfer').children];for(let i=0;i<3;i++)channels[i].setAttribute('tableValues',Array.from(values.slice(i*4,i*4+4),v=>v.toFixed(4)).join(' '))},[label==='Verse 1'?1:2,time,source.timing[label]]);const wasmContinuous=await strip.screenshot();
   assert(actualContinuous.equals(wasmContinuous),`${label} continuous time ${time} differs`);
  }
 }
 for(const [start,end,label] of [[98.85,124.04,'Verse 1'],[178.68,203.55,'Verse 2']])for(const [time,expected] of [[start-1e-5,false],[start,true],[end-1e-5,true],[end,false]]){const index=score.cues.findLastIndex(([cue])=>cue<=time);assert.equal(score.cues[index][1]===label,expected,`${label} cue at ${time}`)}
 console.log('Actual SVG pixels match Rust and WASM tables at frame and continuous times; score cue boundaries pass.');
}finally{await browser.close()}
