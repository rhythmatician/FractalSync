// This is the original polar approach angle; the low input is recorded studio audio.
export function createIntroAngleLane({getPlan,getEvidence,commit,duration,scale,getTime}) {
  function mount(grid) {
    const prior=grid.querySelector('td[data-row="4"]')?.parentElement;
    const source=getEvidence(), edit=getPlan().intro_angle;
    if(!prior || !source || !edit) return;
    grid.querySelector('.intro-angle-row')?.remove();
    const row=document.createElement('tr'); row.className='intro-angle-row'; row.dataset.group=prior.dataset.group; row.hidden=prior.hidden;
    const label=document.createElement('th'); label.scope='row'; label.className='control-label control-'+prior.dataset.group;
    label.textContent='Intro approach angle'; label.title='Original upper-half-plane angle in radians. Replays jointly with the radial gain and recorded studio low input through the swell landing.';
    const input=document.createElement('input'); input.type='number'; input.step='any'; input.min='0'; input.max=String(Math.PI); input.value=edit.start_angle; input.style.width='70px'; input.setAttribute('aria-label','Intro approach angle');
    const valid=v=>Number.isFinite(v)&&v>0&&v<Math.PI;
    const set=document.createElement('button'); set.type='button'; set.textContent='Set angle'; set.onclick=()=>{if(valid(input.valueAsNumber)){edit.start_angle=input.valueAsNumber;commit()}};
    const interpolation=document.createElement('select'); interpolation.setAttribute('aria-label','Intro angle interpolation');
    for(const value of ['linear','quintic','smooth']) {const option=document.createElement('option');option.value=value;option.textContent=value;interpolation.append(option)}
    interpolation.value=edit.interpolation??'linear'; interpolation.onchange=()=>{edit.interpolation=interpolation.value;commit()};
    const add=document.createElement('button');add.type='button';add.textContent='Key at playhead';add.onclick=()=>{const value=input.valueAsNumber,time=getTime();if(!valid(value)||!Number.isFinite(time)||time<0||time>duration())return;edit.keyframes??=[];edit.interpolation??='linear';edit.keyframes=edit.keyframes.filter(k=>Math.abs(k.time-time)>.001);edit.keyframes.push({time,value});edit.keyframes.sort((a,b)=>a.time-b.time);commit()};
    label.append(document.createElement('br'),input,set,document.createElement('br'),interpolation,document.createElement('br'),add);
    const cell=document.createElement('td');cell.colSpan=getPlan().scenes.length;cell.style.cssText='padding:0;position:relative;height:90px;background:#131b24';
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');const width=duration()*scale(),height=90;svg.setAttribute('width',width);svg.setAttribute('height',height);
    const keys=edit.keyframes??[],sample=t=>{if(!keys.length)return edit.start_angle;const i=keys.findIndex(k=>k.time>t);if(i<=0)return i===0?keys[0].value:keys.at(-1).value;const a=keys[i-1],b=keys[i],u=(t-a.time)/(b.time-a.time),w=edit.interpolation==='quintic'?u**3*(10-15*u+6*u*u):edit.interpolation==='smooth'?u**4*(35-84*u+70*u*u-20*u**3):u;return a.value+(b.value-a.value)*w};
    const y=v=>height-5-v*(height-10)/Math.PI;let d='';for(let i=0;i<=400;i++){const t=duration()*i/400;d+=(i?'L':'M')+(t*scale())+','+y(sample(t))}const path=document.createElementNS(svg.namespaceURI,'path');path.setAttribute('d',d);path.setAttribute('fill','none');path.setAttribute('stroke','#77b8ed');path.setAttribute('stroke-width','2');svg.append(path);
    for(const [i,key] of keys.entries()){const node=document.createElementNS(svg.namespaceURI,'circle');node.setAttribute('cx',key.time*scale());node.setAttribute('cy',y(key.value));node.setAttribute('r','5');node.setAttribute('fill','#77b8ed');node.setAttribute('aria-label',`Intro angle key ${i+1}`);node.addEventListener('contextmenu',event=>{event.preventDefault();edit.keyframes.splice(i,1);commit()});svg.append(node)}
    cell.append(svg);row.append(label,cell);prior.after(row);
  }
  return {mount};
}
