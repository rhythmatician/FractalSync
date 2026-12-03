// The displayed response was recovered from the recorded studio performance.
export function createPost2ArcLane({getPlan,getEvidence,commit,duration,scale,getTime}) {
  function mount(grid) {
    const prior=grid.querySelector('td[data-row="4"]')?.parentElement,source=getEvidence(),edit=getPlan().post2_arc;
    if(!prior||!source||!edit)return;
    grid.querySelector('.post2-arc-row')?.remove();
    const row=document.createElement('tr');row.className='post2-arc-row';row.dataset.group=prior.dataset.group;row.hidden=prior.hidden;
    const label=document.createElement('th');label.scope='row';label.className='control-label control-'+prior.dataset.group;label.textContent='Post 2 arc power';label.title='Cardioid arc progression and endpoint angle. Recorded noncausal wobble and the two-frame bridge snap are retained. Edits can be rejected if progression reverses or the seed enters the cardioid.';
    const input=document.createElement('input');input.type='number';input.min='1';input.max='8';input.step='any';input.value=edit.power;input.style.width='70px';input.setAttribute('aria-label','Post 2 arc power');
    const button=document.createElement('button');button.type='button';button.textContent='Set power';button.onclick=()=>{const value=input.valueAsNumber;if(Number.isFinite(value)&&value>=1&&value<=8){edit.power=value;commit()}};
    const interpolation=document.createElement('select');interpolation.setAttribute('aria-label','Post 2 arc interpolation');for(const value of ['linear','quintic','smooth']){const option=document.createElement('option');option.value=value;option.textContent=value;interpolation.append(option)}interpolation.value=edit.interpolation??'linear';interpolation.onchange=()=>{edit.interpolation=interpolation.value;commit()};
    const add=document.createElement('button');add.type='button';add.textContent='Key at playhead';add.onclick=()=>{const value=input.valueAsNumber,time=getTime();if(!Number.isFinite(value)||value<1||value>8||!Number.isFinite(time)||time<0||time>duration())return;edit.keyframes??=[];edit.interpolation??='linear';edit.keyframes=edit.keyframes.filter(k=>Math.abs(k.time-time)>.001);edit.keyframes.push({time,value});edit.keyframes.sort((a,b)=>a.time-b.time);commit()};
    const angle=document.createElement('input');angle.type='number';angle.min='.05';angle.max='1';angle.step='any';angle.value=edit.end_angle;angle.style.width='70px';angle.setAttribute('aria-label','Post 2 end angle radians');const setAngle=document.createElement('button');setAngle.type='button';setAngle.textContent='Set angle';setAngle.onclick=()=>{const v=angle.valueAsNumber;if(Number.isFinite(v)&&v>=.05&&v<=1){edit.end_angle=v;commit()}};
    label.append(document.createElement('br'),input,button,document.createElement('br'),interpolation,document.createElement('br'),add,document.createElement('br'),angle,setAngle);
    const cell=document.createElement('td');cell.colSpan=getPlan().scenes.length;cell.style.cssText='padding:0;position:relative;height:90px;background:#131b24';
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'),height=90;svg.setAttribute('width',duration()*scale());svg.setAttribute('height',height);svg.setAttribute('aria-label','Recorded source intervals');
    const rect=document.createElementNS(svg.namespaceURI,'rect');rect.setAttribute('x',source.first_frame/source.fps*scale());rect.setAttribute('width',(source.cue_frame-source.first_frame)/source.fps*scale());rect.setAttribute('y','35');rect.setAttribute('height','20');rect.setAttribute('fill','#785a2e');rect.setAttribute('opacity','.55');rect.setAttribute('aria-label','Recorded noncausal source interval');svg.append(rect);
    for(const [i,key] of (edit.keyframes??[]).entries()){const node=document.createElementNS(svg.namespaceURI,'circle');node.setAttribute('cx',key.time*scale());node.setAttribute('cy',height-5-(key.value-1)*(height-10)/7);node.setAttribute('r','5');node.setAttribute('fill','#77b8ed');node.setAttribute('tabindex','0');node.setAttribute('aria-label',`Post 2 arc gain key ${i+1}`);node.addEventListener('keydown',e=>{if(e.key!=='Delete'&&e.key!=='Backspace')return;edit.keyframes.splice(i,1);commit();e.preventDefault()});svg.append(node)}
    cell.append(svg);row.append(label,cell);prior.after(row);
  }
  return {mount};
}
