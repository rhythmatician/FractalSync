// Capture the active rehearsal page's rounded SVG transfer tables at 60 Hz.
import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import vm from 'node:vm';
const sourcePath='docs/research/lateralus/verse-palette-source.json';
const sourceBytes=await readFile(sourcePath), data=JSON.parse(sourceBytes);
const score=await readFile('docs/research/lateralus/choreography-snapshot.json');
const page=await readFile('scripts/lateralus/rehearsal.html','utf8');
const hash=x=>createHash('sha256').update(x).digest('hex');
if(hash(score)!==data.reference_sha256)throw Error('Score identity mismatch');
const pick=(pattern,label)=>{const x=page.match(pattern);if(!x)throw Error(`Missing ${label}`);return x[0];};
const code=[pick(/const versePalettes=\{[\s\S]*?\n\};/,'tables'),pick(/const verseTiming=\{[\s\S]*?\n\};/,'timing'),pick(/const ease=value=>\{[^\n]*\};/,'ease'),
 'const verseChannels=[0,1,2].map(()=>({setAttribute(_key,value){this.value=value}}));',pick(/function setVersePalette\([\s\S]*?\n\}/,'operation'),
 '(t,label)=>{setVersePalette(t,verseTiming[label]);return verseChannels.map(n=>n.value)}'].join('\n');
const pageSample=vm.runInContext(code,vm.createContext({}));
let state=14695981039346656037n;const mask=(1n<<64n)-1n;let count=0;
for(const [label,first,end] of [['Verse 1',5931,7443],['Verse 2',10721,12213]])for(let i=first;i<end;i++){
 for(const row of pageSample(i/60,label))for(const text of row.split(' ')){
  const value=Math.round(Number(text)*10000);
  for(const byte of [value&255,value>>8])state=((state^BigInt(byte))*1099511628211n)&mask;
 }
 count++;
}
const result={version:1,source_sha256:hash(sourceBytes),score_sha256:hash(score),active_page_sha256:hash(page),fps:60,frames:count,format:'FNV-1a-64 over 12 rounded u16 little-endian values per frame',fnv64:state.toString(16).padStart(16,'0')};
await writeFile(process.argv[2],JSON.stringify(result)+'\n');console.log(JSON.stringify(result));
