// The view stores no route state; every edit goes through the persistent document.
export function createRoutingParameterInspector({getPlan,getEvidence,commit}) {
 let open=false;
 return {mount(grid,parameterId,rowIndex) {
  const row=grid.querySelector(`td[data-row="${rowIndex}"]`)?.parentElement;
  const evidence=getEvidence();
  if(!row || !evidence?.document)return;
  const documentModel=getPlan().routing_document;
  const descriptor=(documentModel??evidence.document).parameters.find(p=>p.id===parameterId);
  if(!descriptor)return;
  const details=document.createElement('details');details.open=open;
  details.addEventListener('toggle',()=>{open=details.open});
  const summary=document.createElement('summary');summary.textContent='Typed routing';details.append(summary);
  if(!documentModel){
   const explanation=document.createElement('p');explanation.textContent='Enable the verified studio routes to inspect and edit this parameter. Existing altered source controls may conflict.';
   const button=document.createElement('button');button.type='button';button.textContent='Enable typed routes';
   button.addEventListener('click',event=>{event.stopPropagation();getPlan().routing_document=structuredClone(evidence.document);commit()});
   details.append(explanation,button);
  }else{
   const note=document.createElement('p');note.textContent=`${descriptor.label} · ${descriptor.unit} · verified studio coverage only`;details.append(note);
   for(const route of documentModel.routes.filter(r=>r.parameter_id===parameterId)){
    const section=document.createElement('div'),label=document.createElement('label');
    label.textContent=route.label+' depth ';
    const input=document.createElement('input');input.type='number';input.step='any';input.min=route.depth.bounds.min;input.max=route.depth.bounds.max;input.setAttribute('aria-label',route.label+' route depth');
    if(route.depth.authored.kind==='constant'){
     input.value=route.depth.authored.value;
     input.addEventListener('change',()=>{const value=input.valueAsNumber;if(Number.isFinite(value)&&value>=route.depth.bounds.min&&value<=route.depth.bounds.max&&value!==route.depth.authored.value){route.depth.authored.value=value;commit()}});
    }else{input.disabled=true;input.title='This depth is automated; edit its envelope in the timeline.'}
    label.append(input);
    const bypassLabel=document.createElement('label'),bypass=document.createElement('input');bypass.type='checkbox';bypass.checked=route.bypassed;bypass.setAttribute('aria-label','Bypass '+route.label+' route');bypass.addEventListener('change',()=>{route.bypassed=bypass.checked;commit()});
    bypassLabel.append(bypass,document.createTextNode(' Bypass'));section.append(label,bypassLabel);details.append(section);
   }
  }
  row.querySelector('th')?.append(details);
 }};
}
