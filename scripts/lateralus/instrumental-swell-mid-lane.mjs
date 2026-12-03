export function createInstrumentalSwellMidLane({getPlan,getEvidence,getPreview,commit,duration,scale,getTime}) {
 function mount(grid){
  const prior=grid.querySelector('td[data-row="4"]')?.parentElement,source=getEvidence(),lane=getPlan().instrumental_swell_mid;
  if(!prior||!source||!lane)return;
  grid.querySelectorAll('.instrumental-swell-mid-row').forEach(n=>n.remove());
  const row=document.createElement('tr');row.className='instrumental-swell-mid-row';row.dataset.group=prior.dataset.group;row.hidden=prior.hidden;
  const label=document.createElement('th');label.scope='row';label.className='control-label control-'+prior.dataset.group;label.textContent='Intro swell mid scale';
  label.title='Scales recorded studio mid RMS in the intro swell. The original normalization uses the future crash at 73.77 seconds, so this Drive is noncausal. It recomputes the baseline and high brightness contributions together; the original crossover is required and offline footage is separate.';
  const input=document.createElement('input');input.type='number';input.min='0';input.max='2';input.step='any';input.value=lane.gain;input.style.width='70px';input.setAttribute('aria-label','Intro swell mid scale');
  const set=document.createElement('button');set.type='button';set.textContent='Set scale';set.onclick=()=>{const v=input.valueAsNumber;if(Number.isFinite(v)&&v>=0&&v<=2){lane.gain=v;commit()}};
  const interpolation=document.createElement('select');interpolation.setAttribute('aria-label','Intro swell mid interpolation');for(const value of ['linear','quintic','smooth']){const option=document.createElement('option');option.value=value;option.textContent=value;interpolation.append(option)}interpolation.value=lane.interpolation??'linear';interpolation.onchange=()=>{lane.interpolation=interpolation.value;commit()};
  const add=document.createElement('button');add.type='button';add.textContent='Key at playhead';add.onclick=()=>{const value=input.valueAsNumber,time=getTime();if(!Number.isFinite(value)||value<0||value>2||!Number.isFinite(time)||time<0||time>duration())return;lane.keyframes??=[];lane.interpolation??='linear';lane.keyframes=lane.keyframes.filter(k=>Math.abs(k.time-time)>.001);lane.keyframes.push({time,value});lane.keyframes.sort((a,b)=>a.time-b.time);commit()};
  label.append(document.createElement('br'),input,set,document.createElement('br'),interpolation,document.createElement('br'),add);
  const cell=document.createElement('td');cell.colSpan=getPlan().scenes.length;cell.style.cssText='padding:0;position:relative;height:65px;background:#131b24';
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('width',duration()*scale());svg.setAttribute('height','65');
  const rect=document.createElementNS(svg.namespaceURI,'rect');rect.setAttribute('x',73.15*scale());rect.setAttribute('width',(73.75-73.15)*scale());rect.setAttribute('y','25');rect.setAttribute('height','15');rect.setAttribute('fill','#785a2e');rect.setAttribute('aria-label','Recorded intro swell mid Drive interval');svg.append(rect);
  const trace=getPreview()?.studio_drive_traces?.instrumental_swell_mid;
  if(trace?.values?.length){const fps=getPreview().fps,points=trace.values.map((value,i)=>`${(trace.first_frame+i)/fps*scale()},${32-value*150}`),path=document.createElementNS(svg.namespaceURI,'polyline');path.setAttribute('points',points.join(' '));path.setAttribute('fill','none');path.setAttribute('stroke','#e8b96c');path.setAttribute('stroke-width','2');path.setAttribute('pointer-events','none');path.setAttribute('aria-label','Intro swell mid Drive change from reference');svg.append(path)}
  for(const [i,key] of (lane.keyframes??[]).entries()){const node=document.createElementNS(svg.namespaceURI,'circle');node.setAttribute('cx',key.time*scale());node.setAttribute('cy',60-key.value*27.5);node.setAttribute('r','5');node.setAttribute('fill','#77b8ed');node.setAttribute('tabindex','0');node.setAttribute('aria-label',`Intro swell mid key ${i+1}`);node.addEventListener('keydown',event=>{if(event.key!=='Delete'&&event.key!=='Backspace')return;lane.keyframes.splice(i,1);commit();event.preventDefault()});svg.append(node)}
  cell.append(svg);row.append(label,cell);prior.after(row);
 }
 return {mount};
}
