// The displayed response was recovered from the recorded studio performance.
export function createVerse1CyanLane({getPlan,getEvidence,commit,duration,scale}) {
  function mount(grid) {
    const prior=grid.querySelector('td[data-row="4"]')?.parentElement,source=getEvidence(),edit=getPlan().verse1_cyan;
    if(!prior||!source||!edit)return;
    grid.querySelector('.verse1-cyan-row')?.remove();
    const row=document.createElement('tr');row.className='verse1-cyan-row';row.dataset.group=prior.dataset.group;row.hidden=prior.hidden;
    const label=document.createElement('th');label.scope='row';label.className='control-label control-'+prior.dataset.group;label.textContent='Verse cyan gain';label.title='Fixed cyan gain shared by Verse 1, Pre-chorus 1 and part of Pre-chorus 2. Gold shows the recorded studio response per unit gain. Original source handoffs are retained; this branch has no Verse 2 limiter.';
    const input=document.createElement('input');input.type='number';input.min='0';input.max='.96';input.step='any';input.value=edit.gain;input.style.width='70px';input.setAttribute('aria-label','Verse cyan gain');
    const button=document.createElement('button');button.type='button';button.textContent='Set gain';button.onclick=()=>{const value=input.valueAsNumber;if(Number.isFinite(value)&&value>=0&&value<=.96){edit.gain=value;commit()}};label.append(document.createElement('br'),input,button);
    const cell=document.createElement('td');cell.colSpan=getPlan().scenes.length;cell.style.cssText='padding:0;position:relative;height:90px;background:#131b24';
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'),height=90;svg.setAttribute('width',duration()*scale());svg.setAttribute('height',height);svg.setAttribute('aria-label','Recorded cyan response per unit gain');
    const max=Math.max(1e-12,...source.spans.flatMap(span=>span.derivative.map(v=>Math.hypot(v[0],v[1]))));
    for(const span of source.spans){let d='';for(let i=0;i<span.derivative.length;i++){const v=span.derivative[i],x=(span.first_frame+i)/source.fps*scale(),y=height-4-(height-8)*Math.hypot(v[0],v[1])/max;d+=(i?'L':'M')+x+','+y}const path=document.createElementNS(svg.namespaceURI,'path');path.setAttribute('d',d);path.setAttribute('fill','none');path.setAttribute('stroke','#e8b96c');svg.append(path)}
    cell.append(svg);row.append(label,cell);prior.after(row);
  }
  return {mount};
}
