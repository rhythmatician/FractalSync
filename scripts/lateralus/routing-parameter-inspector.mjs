// The view stores no route state; every edit goes through the persistent document.
export function createRoutingParameterInspector({getPlan,getEvidence,getPreview,getTime,commit,onViewChange}) {
 let open=false;
 const preferenceKey='fractal-routing-view-v1';
 let shown=new Set();
 try{const value=JSON.parse(localStorage.getItem(preferenceKey)??'[]');if(Array.isArray(value))shown=new Set(value.filter(item=>typeof item==='string'))}catch{}
 const hiddenKey='fractal-routing-hidden-contributions-v1';
 let hiddenRoutes=new Set();
 try{const value=JSON.parse(localStorage.getItem(hiddenKey)??'[]');if(Array.isArray(value))hiddenRoutes=new Set(value.filter(item=>typeof item==='string'))}catch{}
 const projections=new Map();
 function updateTime(time){
  for(const [parameterId,entries] of projections){
   const trace=getPreview()?.routing_projection?.find(item=>item.parameter_id===parameterId);
   const frame=trace?Math.floor(time*trace.clock.fps):NaN;
   const item=trace&&frame>=trace.clock.first_frame&&frame<trace.clock.end_frame_exclusive?trace.frames[frame-trace.clock.first_frame]:undefined;
   for(const {routeId,output} of entries){
    const route=item?.frame===frame?item.value?.routes?.find(value=>value.route_id===routeId):undefined;
    output.textContent=route?`At playhead: ${route.route_status}, source ${route.source_status}, depth ${route.depth}, log contribution ${route.log_contribution??'unavailable'}`:'At playhead: not evaluated in this coverage';
   }
  }
 }
 return {showContributions(parameterId){return shown.has(parameterId)},showRoute(routeId){return !hiddenRoutes.has(routeId)},updateTime,mount(grid,parameterId,rowIndex) {
  const entries=[];projections.set(parameterId,entries);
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
   const viewLabel=document.createElement('label'),view=document.createElement('input');view.type='checkbox';view.checked=shown.has(parameterId);view.setAttribute('aria-label','Show evaluated contributions for '+descriptor.label);
   view.addEventListener('change',()=>{if(view.checked)shown.add(parameterId);else shown.delete(parameterId);try{localStorage.setItem(preferenceKey,JSON.stringify([...shown]))}catch{}onViewChange()});
   viewLabel.append(view,document.createTextNode(' Show evaluated contributions'));details.append(viewLabel);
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
    bypassLabel.append(bypass,document.createTextNode(' Bypass'));
    const contributionLabel=document.createElement('label'),contribution=document.createElement('input');contribution.type='checkbox';contribution.checked=!hiddenRoutes.has(route.id);contribution.setAttribute('aria-label','Show '+route.label+' contribution');
    contribution.addEventListener('change',()=>{if(contribution.checked)hiddenRoutes.delete(route.id);else hiddenRoutes.add(route.id);try{localStorage.setItem(hiddenKey,JSON.stringify([...hiddenRoutes]))}catch{}onViewChange()});
    contributionLabel.append(contribution,document.createTextNode(' Show contribution'));
    const output=document.createElement('output');output.setAttribute('aria-label',route.label+' route status');entries.push({routeId:route.id,output});
    section.append(label,bypassLabel,contributionLabel,output);details.append(section);
   }
  }
  row.querySelector('th')?.append(details);
  updateTime(getTime());
 }};
}
