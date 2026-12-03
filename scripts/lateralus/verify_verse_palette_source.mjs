// Compare an independent reconstruction with both original page functions.
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

const [archivePath] = process.argv.slice(2);
if (!archivePath) throw Error('Usage: node verify_verse_palette_source.mjs ARCHIVED_REHEARSAL_HTML');
const data = JSON.parse(await readFile('docs/research/lateralus/verse-palette-source.json', 'utf8'));
const archive = await readFile(archivePath, 'utf8');
const active = await readFile('scripts/lateralus/rehearsal.html', 'utf8');
const hash = value => createHash('sha256').update(value).digest('hex');
if (hash(archive) !== data.archived_rehearsal_sha256) throw Error('Archive identity mismatch');
if (hash(await readFile('docs/research/lateralus/choreography-snapshot.json')) !== data.reference_sha256) throw Error('Score identity mismatch');

function pageEvaluator(source) {
  const match = (pattern, label) => { const result=source.match(pattern); if (!result) throw Error(`Missing ${label}`); return result[0]; };
  const palettes=match(/const versePalettes=\{[\s\S]*?\n\};/, 'palette tables');
  const timing=match(/const verseTiming=\{[\s\S]*?\n\};/, 'timing');
  const ease=match(/const ease=value=>\{[^\n]*\};/, 'ease');
  const operation=match(/function setVersePalette\([\s\S]*?\n\}/, 'operation');
  const context=vm.createContext({});
  return vm.runInContext(`${palettes}\n${timing}\n${ease}\nconst verseChannels=[0,1,2].map(()=>({setAttribute(_key,value){this.value=value}}));\n${operation}\n(t,label)=>{setVersePalette(t,verseTiming[label]);return verseChannels.map(node=>node.value)}`, context);
}
const historic = pageEvaluator(archive);
const current = pageEvaluator(active);
const smooth = value => { const x=Math.max(0,Math.min(1,value)); return x*x*(3-2*x); };
function reconstructed(time,label) {
  const [whiteStart,whiteEnd,redStart,yellowStart,yellowEnd] = data.timing[label];
  const white=smooth((time-whiteStart)/(whiteEnd-whiteStart));
  const red=smooth((time-redStart)/(yellowStart-redStart));
  const yellow=smooth((time-yellowStart)/(yellowEnd-yellowStart));
  const mix=(a,b,w)=>a+(b-a)*w;
  return data.palettes.black.map((channel,c)=>channel.map((level,i)=>mix(mix(mix(level,data.palettes.white[c][i],white),data.palettes.red[c][i],red),data.palettes.yellow[c][i],yellow)).map(x=>x.toFixed(4)).join(' '));
}
let count=0;
for (const [label,first,end] of [['Verse 1',5931,7443],['Verse 2',10721,12213]]) {
  for (let frame=first; frame<end; frame++) {
    const time=frame/60;
    const expected=reconstructed(time,label);
    if (JSON.stringify(expected)!==JSON.stringify(historic(time,label)) || JSON.stringify(expected)!==JSON.stringify(current(time,label))) throw Error(`Palette mismatch ${label} frame ${frame}`);
    count++;
  }
}
console.log(`Verse palette: ${count} frames, 3 × 4 transfer values, archived and active page exact at 4 decimals`);
