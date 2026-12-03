export function createChorus1Post1BrightnessBaseLane({getPlan,getEvidence,getPreview,commit,duration,scale,getTime}) {
 function mount(grid){
  const prior=grid.querySelector('td[data-row="4"]')?.parentElement,source=getEvidence(),lane=getPlan().chorus1_post1_brightness_base;
  if(!prior||!source||!lane)return;
  grid.querySelectorAll('.chorus1-post1-brightness-base-row').forEach(n=>n.remove());
  const row=document.createElement('tr');row.className='chorus1-post1-brightness-base-row';row.dataset.group=prior.dataset.group;row.hidden=prior.hidden;
  const label=document.createElement('th');label.scope='row';label.className='control-label control-'+prior.dataset.group;label.textContent='Chorus 1 / Post 1 brightness base scale';
  label.title='Controls the original Chorus 1 and Post 1 brightness target. Keyframes extend the original fixed target and follow both source clocks through the future-dependent retime. The original entrance and Verse 2 release are retained; generic brightness edits remain additive and offline footage is separate.';
  const input=document.createElement('input');input.type='number';input.min='0';input.max='1';input.step='any';input.value=lane.gain;input.style.width='70px';input.setAttribute('aria-label','Chorus 1 / Post 1 brightness base scale');
  const set=document.createElement('button');set.type='button';set.textContent='Set scale';set.onclick=()=>{const v=input.valueAsNumber;if(Number.isFinite(v)&&v>=0&&v<=1){lane.gain=v;commit()}};
  const interpolation=document.createElement('select');interpolation.setAttribute('aria-label','Chorus 1 / Post 1 brightness base interpolation');for(const value of ['linear','quintic','smooth']){const option=document.createElement('option');option.value=value;option.textContent=value;interpolation.append(option)}interpolation.value=lane.interpolation??'linear';interpolation.onchange=()=>{lane.interpolation=interpolation.value;commit()};
  const add=document.createElement('button');add.type='button';add.textContent='Key at playhead';add.onclick=()=>{const value=input.valueAsNumber,time=getTime();if(!Number.isFinite(value)||value<0||value>1||!Number.isFinite(time)||time<0||time>duration())return;lane.keyframes??=[];lane.interpolation??='linear';lane.keyframes=lane.keyframes.filter(k=>Math.abs(k.time-time)>.001);lane.keyframes.push({time,value});lane.keyframes.sort((a,b)=>a.time-b.time);commit()};
  label.append(document.createElement('br'),input,set,document.createElement('br'),interpolation,document.createElement('br'),add);
  const cell=document.createElement('td');cell.colSpan=getPlan().scenes.length;cell.style.cssText='padding:0;position:relative;height:65px;background:#131b24';
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('width',duration()*scale());svg.setAttribute('height','65');
  const rect=document.createElementNS(svg.namespaceURI,'rect');rect.setAttribute('x',(9160/60)*scale());rect.setAttribute('width',((10762-9160)/60)*scale());rect.setAttribute('y','25');rect.setAttribute('height','15');rect.setAttribute('fill','#785a2e');rect.setAttribute('aria-label','Chorus 1 / Post 1 brightness base Automation interval');svg.append(rect);
  for(const [kind,trace,color] of [['Automation',getPreview()?.studio_automation_traces?.chorus1_post1_brightness_base,'#f1cf55']]){
   if(!trace?.values?.length)continue;
   const fps=getPreview().fps,points=trace.values.map((value,i)=>`${(trace.first_frame+i)/fps*scale()},${32-value*150}`),path=document.createElementNS(svg.namespaceURI,'polyline');path.setAttribute('points',points.join(' '));path.setAttribute('fill','none');path.setAttribute('stroke',color);path.setAttribute('stroke-width','2');path.setAttribute('pointer-events','none');path.setAttribute('aria-label',`Chorus 1 / Post 1 brightness base ${kind} change from reference`);svg.append(path);
  }
  for(const [i,key] of (lane.keyframes??[]).entries()){const node=document.createElementNS(svg.namespaceURI,'circle');node.setAttribute('cx',key.time*scale());node.setAttribute('cy',60-key.value*55);node.setAttribute('r','5');node.setAttribute('fill','#77b8ed');node.setAttribute('tabindex','0');node.setAttribute('aria-label',`Chorus 1 / Post 1 brightness base key ${i+1}`);node.addEventListener('keydown',event=>{if(event.key!=='Delete'&&event.key!=='Backspace')return;lane.keyframes.splice(i,1);commit();event.preventDefault()});svg.append(node)}
  cell.append(svg);row.append(label,cell);prior.after(row);
 }
 return {mount};
}
