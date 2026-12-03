// The displayed response was recovered from the recorded studio performance.
export function createVerse1WanderLane({getPlan,getEvidence,commit,duration,scale,getTime}) {
  function mount(grid) {
    const prior=grid.querySelector('td[data-row="4"]')?.parentElement,source=getEvidence(),edit=getPlan().verse1_wander;
    if(!prior||!source||!edit)return;
    grid.querySelector('.verse1-wander-row')?.remove();
    const row=document.createElement('tr');row.className='verse1-wander-row';row.dataset.group=prior.dataset.group;row.hidden=prior.hidden;
    const label=document.createElement('th');label.scope='row';label.className='control-label control-'+prior.dataset.group;label.textContent='Verse wander gain';label.title='Timed authored wander shared by Verse 1, Pre-chorus 1 and part of Pre-chorus 2. Gold shows the authored response per unit amplitude; this is timed motion, not an audio drive. Keys use original source clocks and handoffs; this branch has no Verse 2 limiter or guaranteed lobe containment.';
    const input=document.createElement('input');input.type='number';input.min='0';input.max='.76';input.step='any';input.value=edit.gain;input.style.width='70px';input.setAttribute('aria-label','Verse wander gain');
    const button=document.createElement('button');button.type='button';button.textContent='Set gain';button.onclick=()=>{const value=input.valueAsNumber;if(Number.isFinite(value)&&value>=0&&value<=.76){edit.gain=value;commit()}};
    const interpolation=document.createElement('select');interpolation.setAttribute('aria-label','Verse wander interpolation');for(const value of ['linear','quintic','smooth']){const option=document.createElement('option');option.value=value;option.textContent=value;interpolation.append(option)}interpolation.value=edit.interpolation??'linear';interpolation.onchange=()=>{edit.interpolation=interpolation.value;commit()};
    const add=document.createElement('button');add.type='button';add.textContent='Key at playhead';add.onclick=()=>{const value=input.valueAsNumber,time=getTime();if(!Number.isFinite(value)||value<0||value>.76||!Number.isFinite(time)||time<0||time>duration())return;edit.keyframes??=[];edit.interpolation??='linear';edit.keyframes=edit.keyframes.filter(k=>Math.abs(k.time-time)>.001);edit.keyframes.push({time,value});edit.keyframes.sort((a,b)=>a.time-b.time);commit()};label.append(document.createElement('br'),input,button,document.createElement('br'),interpolation,document.createElement('br'),add);
    const cell=document.createElement('td');cell.colSpan=getPlan().scenes.length;cell.style.cssText='padding:0;position:relative;height:90px;background:#131b24';
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'),height=90;svg.setAttribute('width',duration()*scale());svg.setAttribute('height',height);svg.setAttribute('aria-label','Recorded wander response per unit gain');
    const max=Math.max(1e-12,...source.spans.flatMap(span=>span.derivative.map(v=>Math.hypot(v[0],v[1]))));
    for(const span of source.spans){let d='';for(let i=0;i<span.derivative.length;i++){const v=span.derivative[i],x=(span.first_frame+i)/source.fps*scale(),y=height-4-(height-8)*Math.hypot(v[0],v[1])/max;d+=(i?'L':'M')+x+','+y}const path=document.createElementNS(svg.namespaceURI,'path');path.setAttribute('d',d);path.setAttribute('fill','none');path.setAttribute('stroke','#e8b96c');svg.append(path)}
    for(const [i,key] of (edit.keyframes??[]).entries()){const node=document.createElementNS(svg.namespaceURI,'circle');node.setAttribute('cx',key.time*scale());node.setAttribute('cy',height-5-key.value*(height-10)/.76);node.setAttribute('r','5');node.setAttribute('fill','#77b8ed');node.setAttribute('tabindex','0');node.setAttribute('aria-label',`Verse wander gain key ${i+1}`);node.addEventListener('keydown',e=>{if(e.key!=='Delete'&&e.key!=='Backspace')return;edit.keyframes.splice(i,1);commit();e.preventDefault()});svg.append(node)}
    cell.append(svg);row.append(label,cell);prior.after(row);
  }
  return {mount};
}
