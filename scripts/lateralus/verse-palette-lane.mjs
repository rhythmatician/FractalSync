// Edits are evaluated by Rust at the actual rehearsal playback time.
export function createVersePaletteLane({getPlan,getEvidence,commit,duration,scale}) {
 function mount(grid){
  const prior=grid.querySelector('td[data-row="10"]')?.parentElement,source=getEvidence(),edit=getPlan().verse_palette;if(!prior||!source||!edit)return;
  grid.querySelectorAll('.verse-palette-timing-row').forEach(row=>row.remove());
  for(const [field,label] of [['verse1','Verse 1'],['verse2','Verse 2']]){
   const row=document.createElement('tr');row.className='verse-palette-timing-row';row.dataset.group=prior.dataset.group;row.hidden=prior.hidden;
   const th=document.createElement('th');th.scope='row';th.className='control-label control-'+prior.dataset.group;th.textContent=label+' palette timing';th.title='Original browser color-transfer timing in song seconds. Rehearsal preview evaluates the Rust transfer at actual playback time; the frozen offline clip is separate.';
   const names=['White start','White end','Red start','Yellow start','Yellow end'],inputs=[];
   for(let i=0;i<5;i++){const input=document.createElement('input');input.type='number';input.step='any';input.value=edit[field][i];input.style.width='70px';input.setAttribute('aria-label',label+' '+names[i]);inputs.push(input);const caption=document.createElement('span');caption.textContent=names[i]+' ';th.append(document.createElement('br'),caption,input)}
   const button=document.createElement('button');button.type='button';button.textContent='Set times';button.onclick=()=>{const v=inputs.map(i=>i.valueAsNumber);if(v.some(x=>!Number.isFinite(x))||v[0]>=v[1]||v[2]>=v[3]||v[3]>=v[4])return;edit[field]=v;commit()};th.append(document.createElement('br'),button);
   const cell=document.createElement('td');cell.colSpan=getPlan().scenes.length;cell.style.cssText='padding:0;position:relative;height:65px;background:#131b24';const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('width',duration()*scale());svg.setAttribute('height','65');
   for(const [i,time] of edit[field].entries()){const line=document.createElementNS(svg.namespaceURI,'line');line.setAttribute('x1',time*scale());line.setAttribute('x2',time*scale());line.setAttribute('y1','8');line.setAttribute('y2','56');line.setAttribute('stroke',['#eee','#eee','#df6666','#e7bb58','#e7bb58'][i]);line.setAttribute('stroke-width','2');line.setAttribute('aria-label',label+' '+names[i]);svg.append(line)}
   cell.append(svg);row.append(th,cell);prior.after(row);
  }
 }
 return {mount};
}
