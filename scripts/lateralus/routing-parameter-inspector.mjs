import {traceAtTime} from '/__parameter-contribution-canvas.mjs';
// The view stores no route state; every edit goes through the persistent document.
export function createRoutingParameterInspector({getPlan,getEvidence,getPreview,getTime,commit,onViewChange,getAutomationVisible,onAutomationVisibility,getGraphMin,onGraphMin,getGraphMax,onGraphMax}) {
 const open=new Map();
 const preferenceKey='fractal-routing-view-v1';
 let shown=new Set();
 try{const value=JSON.parse(localStorage.getItem(preferenceKey)??'[]');if(Array.isArray(value))shown=new Set(value.filter(item=>typeof item==='string'))}catch{}
 const hiddenKey='fractal-routing-hidden-contributions-v1';
 let hiddenRoutes=new Set();
 try{const value=JSON.parse(localStorage.getItem(hiddenKey)??'[]');if(Array.isArray(value))hiddenRoutes=new Set(value.filter(item=>typeof item==='string'))}catch{}
 const projections=new Map();
 function updateTime(time){
  for(const [parameterId,entries] of projections){
   const trace=traceAtTime(getPreview()?.routing_projection,parameterId,time);
   const frame=trace?Math.floor(time*trace.clock.fps):NaN;
   const item=trace&&frame>=trace.clock.first_frame&&frame<trace.clock.end_frame_exclusive?trace.frames[frame-trace.clock.first_frame]:undefined;
   for(const {routeId,coordinate,output} of entries){
    const route=item?.frame===frame?item.value?.routes?.find(value=>value.route_id===routeId):undefined;
    const contribution=route?.contribution??route?.log_contribution;
    output.textContent=route?`At playhead: ${route.route_status}, source ${route.source_status}, depth ${route.depth}, ${coordinate==='natural_log'?'log contribution':'contribution'} ${contribution??'unavailable'}`:'At playhead: not evaluated in this coverage';
   }
  }
 }
 return {showContributions(parameterId){return shown.has(parameterId)},showRoute(routeId){return !hiddenRoutes.has(routeId)},updateTime,reset(){projections.clear()},mount(grid,parameterId,rowIndex) {
  const entries=[];projections.set(parameterId,entries);
  const row=grid.querySelector(`td[data-row="${rowIndex}"]`)?.parentElement;
  const evidence=getEvidence();
  if(!row || !evidence?.document)return;
  const documentModel=getPlan().routing_document;
  const descriptor=(documentModel??evidence.document).parameters.find(p=>p.id===parameterId);
  if(!descriptor)return;
  const details=document.createElement('details');details.open=open.get(parameterId)??false;
  details.addEventListener('toggle',()=>{open.set(parameterId,details.open)});
  const summary=document.createElement('summary');summary.textContent='Typed routing';details.append(summary);
  if(!documentModel){
   const explanation=document.createElement('p');explanation.textContent='Enable the verified studio routes to inspect and edit this parameter. Existing altered source controls may conflict.';
   const button=document.createElement('button');button.type='button';button.textContent='Enable typed routes';
   button.addEventListener('click',event=>{event.stopPropagation();getPlan().routing_document=structuredClone(evidence.document);commit()});
   details.append(explanation,button);
  }else{
   const note=document.createElement('p');note.textContent=`${descriptor.label} · ${descriptor.unit} · verified studio coverage only`;details.append(note);
   for(const batch of evidence.provider_batches??[]){
    if(batch.anchor_parameter_id!==parameterId||!batch.atomic||!Array.isArray(batch.providers)||!(batch.fps>0))continue;
    const section=document.createElement('section'),description=document.createElement('p'),button=document.createElement('button'),result=document.createElement('output'),choices=[];
    description.textContent=batch.description;button.type='button';button.textContent=batch.label;result.setAttribute('role','status');section.append(description);
    for(const provider of batch.providers){
     if(!Array.isArray(provider.source_ids)||!provider.source_ids.length)continue;
     const found=provider.source_ids.filter(id=>documentModel.sources.some(source=>source.id===id)).length,check=document.createElement('input'),label=document.createElement('label');
     check.type='checkbox';check.checked=found===0;check.disabled=found!==0;check.setAttribute('aria-label','Select '+(provider.label??provider.id));
     const status=found===provider.source_ids.length?'already present':found?'partially present; cannot add':'available';
     label.append(check,document.createTextNode(` ${provider.label??provider.id} · ${(provider.first_frame/batch.fps).toFixed(2)}–${(provider.end_frame_exclusive/batch.fps).toFixed(2)} s · ${status}`));section.append(label,document.createElement('br'));choices.push({id:provider.id,check});
    }
    if(!choices.some(choice=>!choice.check.disabled))continue;
    button.addEventListener('click',async event=>{event.stopPropagation();const providers=choices.filter(choice=>choice.check.checked&&!choice.check.disabled).map(choice=>choice.id);if(!providers.length){result.textContent='Select at least one source.';return}button.disabled=true;const originalPlan=JSON.stringify(getPlan()),candidate=JSON.parse(originalPlan);try{
     const response=await fetch(batch.endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({document:candidate.routing_document,providers})});if(!response.ok)throw Error(await response.text());const merged=await response.json();
     if(!merged.committed||!Array.isArray(merged.items)||merged.items.length!==providers.length||merged.items.some(item=>item.status!=='migrated')||new Set(merged.items.map(item=>item.id)).size!==providers.length||merged.items.some(item=>!providers.includes(item.id)))throw Error((merged.items??[]).map(item=>`${item.id}: ${item.status}${item.reason?' · '+item.reason:''}`).join('; ')||'Batch was not committed.');
     candidate.routing_document=merged.document;const validation=await fetch('/__choreography-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(candidate)});if(!validation.ok)throw Error(await validation.text());await validation.json();if(JSON.stringify(getPlan())!==originalPlan)throw Error('The plan changed while the batch was running; no changes were applied.');getPlan().routing_document=candidate.routing_document;commit();
    }catch(error){result.textContent=error.message;button.disabled=false}});
    section.append(button,result);details.append(section);
   }
   const scope=documentModel.evidence_scope?.parameters?.find(item=>item.id===parameterId);
   for(const migration of evidence.migrations??[]){
    if(!scope||documentModel.evidence_scope.fps!==migration.fps||scope.end_frame_exclusive!==migration.from_end_frame_exclusive||(migration.from_authored_kind&&descriptor.authored.kind!==migration.from_authored_kind))continue;
    if(migration.requires_absent_parameter&&documentModel.parameters.some(parameter=>parameter.id===migration.requires_absent_parameter))continue;
    if(migration.requires_depth_range_upgrade&&!documentModel.routes.some(route=>(migration.source_ids??[]).includes(route.source_id)&&route.depth.bounds.max<migration.depth_max_after))continue;
    const section=document.createElement('section'),description=document.createElement('p');
    const spans=(migration.source_coverage??[]).map(item=>{const source=documentModel.sources.find(value=>value.id===item.source_id);return `${source?.label??item.source_id}: ${(item.first_frame/migration.fps).toFixed(2)}–${(item.end_frame_exclusive/migration.fps).toFixed(2)} s`});
    description.textContent=migration.description+(spans.length?` Verified sources: ${spans.join('; ')}. Existing narrower activations stay narrower.`:'');
    const button=document.createElement('button'),result=document.createElement('output');button.type='button';button.textContent=migration.label;result.setAttribute('role','status');
    button.addEventListener('click',async event=>{event.stopPropagation();button.disabled=true;const originalPlan=JSON.stringify(getPlan()),candidate=JSON.parse(originalPlan);try{const response=await fetch(migration.endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(candidate.routing_document)});if(!response.ok)throw Error(await response.text());candidate.routing_document=await response.json();const validation=await fetch('/__choreography-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(candidate)});if(!validation.ok)throw Error(await validation.text());await validation.json();if(JSON.stringify(getPlan())!==originalPlan)throw Error('The plan changed while migration was running; no migration was applied.');getPlan().routing_document=candidate.routing_document;commit()}catch(error){result.textContent=error.message;button.disabled=false}});
    section.append(description,button,result);details.append(section);
   }
   for(const importer of evidence.imports??[]){
    const fields=(importer.fields??[]).filter(field=>Object.hasOwn(getPlan(),field));
    if(!fields.length||!scope||(importer.parameter_id&&importer.parameter_id!==parameterId)||(importer.requires_authored_kind&&descriptor.authored.kind!==importer.requires_authored_kind)||documentModel.evidence_scope.fps!==importer.fps||scope.end_frame_exclusive!==importer.required_end_frame_exclusive)continue;
    const section=document.createElement('section'),description=document.createElement('p'),button=document.createElement('button'),result=document.createElement('output');
    description.textContent=importer.description;button.type='button';button.textContent=importer.label;result.setAttribute('role','status');
    button.addEventListener('click',async event=>{event.stopPropagation();button.disabled=true;const originalPlan=JSON.stringify(getPlan()),candidate=JSON.parse(originalPlan),controls=Object.fromEntries(fields.map(field=>[field,candidate[field]]));try{
     const response=await fetch(importer.endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({document:candidate.routing_document,controls})});if(!response.ok)throw Error(await response.text());const imported=await response.json(),consumed=imported.consumed_fields;
     if(!Array.isArray(consumed)||!consumed.length||new Set(consumed).size!==consumed.length||consumed.some(field=>!fields.includes(field))||(importer.atomic&&consumed.length!==fields.length))throw Error('Import returned an invalid consumed-field list.');
     candidate.routing_document=imported.document;for(const field of consumed)delete candidate[field];candidate.routing_imported_fields=[...new Set([...(candidate.routing_imported_fields??[]),...consumed])];
     const validation=await fetch('/__choreography-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(candidate)});if(!validation.ok)throw Error(await validation.text());await validation.json();if(JSON.stringify(getPlan())!==originalPlan)throw Error('The plan changed while import was running; no import was applied.');
     getPlan().routing_document=candidate.routing_document;for(const field of consumed)delete getPlan()[field];getPlan().routing_imported_fields=candidate.routing_imported_fields;commit();
    }catch(error){result.textContent=error.message;button.disabled=false}});
    section.append(description,button,result);details.append(section);
   }
   if(descriptor.authored.kind==='bound_analytic'&&descriptor.authored_editable!==false){
    const section=document.createElement('section'),inputs=[];
    for(const binding of descriptor.authored.bindings){const label=document.createElement('label'),input=document.createElement('input');label.textContent=binding.label+' ';input.type='number';input.step='any';input.min=binding.bounds.min;input.max=binding.bounds.max;input.value=binding.value;input.setAttribute('aria-label',binding.label);label.append(input);section.append(label);inputs.push({id:binding.id,input})}
    const button=document.createElement('button'),result=document.createElement('output');button.type='button';button.textContent='Apply baseline parameters';result.setAttribute('role','status');
    button.addEventListener('click',async event=>{event.stopPropagation();const original=JSON.stringify(getPlan()),candidate=JSON.parse(original),parameter=candidate.routing_document.parameters.find(item=>item.id===parameterId);try{for(const {id,input} of inputs){const binding=parameter.authored.bindings.find(item=>item.id===id),value=input.valueAsNumber;if(!Number.isFinite(value)||value<binding.bounds.min||value>binding.bounds.max)throw Error(`Invalid value for ${binding.label}.`);binding.value=value}button.disabled=true;const response=await fetch('/__choreography-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(candidate)});if(!response.ok)throw Error(await response.text());await response.json();if(JSON.stringify(getPlan())!==original)throw Error('The plan changed while validation was running; no changes were applied.');getPlan().routing_document=candidate.routing_document;commit()}catch(error){result.textContent=error.message;button.disabled=false}});
    section.append(button,result);details.append(section);
   }
   const viewLabel=document.createElement('label'),view=document.createElement('input');view.type='checkbox';view.checked=shown.has(parameterId);view.setAttribute('aria-label','Show evaluated contributions for '+descriptor.label);
   view.addEventListener('change',()=>{if(view.checked)shown.add(parameterId);else shown.delete(parameterId);try{localStorage.setItem(preferenceKey,JSON.stringify([...shown]))}catch{}onViewChange()});
   viewLabel.append(view,document.createTextNode(' Show evaluated contributions'));details.append(viewLabel);
   for(const route of documentModel.routes.filter(r=>r.parameter_id===parameterId)){
    const policy=route.edit_policy??{},depthEditable=policy.depth_editable!==false,automationEditable=policy.depth_automatable!==false,bypassEditable=policy.bypass_editable!==false;
    const section=document.createElement('div'),label=document.createElement('label');
    label.textContent=route.label+' depth ';
    const input=document.createElement('input');input.type='number';input.step='any';input.min=route.depth.bounds.min;input.max=route.depth.bounds.max;input.setAttribute('aria-label',route.label+' route depth');
    if(route.depth.authored.kind==='constant'){
     input.value=route.depth.authored.value;
     input.addEventListener('change',()=>{const value=input.valueAsNumber;if(Number.isFinite(value)&&value>=route.depth.bounds.min&&value<=route.depth.bounds.max&&value!==route.depth.authored.value){route.depth.authored.value=value;commit()}});
    }else if(route.depth.authored.kind==='envelope'&&Number.isFinite(route.depth.authored.fallback)){
     label.textContent=route.label+' fallback ';input.value=route.depth.authored.fallback;input.setAttribute('aria-label',route.label+' route fallback');input.title='Used when the envelope has no keys.';
     input.addEventListener('change',()=>{const value=input.valueAsNumber;if(Number.isFinite(value)&&value>=route.depth.bounds.min&&value<=route.depth.bounds.max&&value!==route.depth.authored.fallback){route.depth.authored.fallback=value;commit()}});
    }else{input.disabled=true;input.title='This depth is automated; edit its envelope in the timeline.'}
    if(!depthEditable){input.disabled=true;input.title='This source-bound depth is read-only.'}
    label.append(input);
    const automationLabel=document.createElement('label'),automation=document.createElement('input');automation.type='checkbox';automation.checked=getAutomationVisible(route.id);automation.setAttribute('aria-label','Show '+route.label+' depth automation');automation.addEventListener('change',()=>{onAutomationVisibility(route.id,automation.checked);onViewChange()});automationLabel.append(automation,document.createTextNode(' Show automation'));
    if(automation.checked){for(const [name,current,apply] of [['minimum',getGraphMin,onGraphMin],['maximum',getGraphMax,onGraphMax]]){const rangeLabel=document.createElement('label'),range=document.createElement('input');rangeLabel.textContent='Graph '+name+' ';range.type='number';range.step='any';range.min=route.depth.bounds.min;range.max=route.depth.bounds.max;range.value=current(route.id);range.setAttribute('aria-label',route.label+' depth graph '+name);range.addEventListener('change',()=>{if(Number.isFinite(range.valueAsNumber)){apply(route.id,range.valueAsNumber);onViewChange()}});rangeLabel.append(range);section.append(rangeLabel)}}
    if(route.depth.authored.kind==='constant'&&automationEditable){
     const enable=document.createElement('button');enable.type='button';enable.textContent='Enable '+route.label+' automation';enable.addEventListener('click',event=>{event.stopPropagation();const current=route.depth.authored;if(current.kind!=='constant')return;route.depth.authored={kind:'envelope',interpolation:'linear',fallback:current.value,keys:[{id:globalThis.crypto.randomUUID(),time:0,value:current.value}]};commit()});section.append(enable);
    }else if(route.depth.authored.kind==='envelope'&&automationEditable){
     const interpolation=document.createElement('select');interpolation.setAttribute('aria-label',route.label+' depth interpolation');for(const [value,text] of [['linear','Linear'],['quintic','Quintic'],['septic','Smooth']]){const option=document.createElement('option');option.value=value;option.textContent=text;interpolation.append(option)}interpolation.value=route.depth.authored.interpolation;interpolation.addEventListener('change',()=>{if(interpolation.value!==route.depth.authored.interpolation){route.depth.authored.interpolation=interpolation.value;commit()}});section.append(interpolation);
    }
    const bypassLabel=document.createElement('label'),bypass=document.createElement('input');bypass.type='checkbox';bypass.checked=route.bypassed;bypass.disabled=!bypassEditable;bypass.setAttribute('aria-label','Bypass '+route.label+' route');bypass.addEventListener('change',()=>{route.bypassed=bypass.checked;commit()});
    bypassLabel.append(bypass,document.createTextNode(' Bypass'));
    const contributionLabel=document.createElement('label'),contribution=document.createElement('input');contribution.type='checkbox';contribution.checked=!hiddenRoutes.has(route.id);contribution.setAttribute('aria-label','Show '+route.label+' contribution');
    contribution.addEventListener('change',()=>{if(contribution.checked)hiddenRoutes.delete(route.id);else hiddenRoutes.add(route.id);try{localStorage.setItem(hiddenKey,JSON.stringify([...hiddenRoutes]))}catch{}onViewChange()});
    contributionLabel.append(contribution,document.createTextNode(' Show contribution'));
    const output=document.createElement('output');output.setAttribute('aria-label',route.label+' route status');entries.push({routeId:route.id,coordinate:descriptor.edit_coordinate,output});
    section.append(label,bypassLabel,contributionLabel,automationLabel,output);details.append(section);
   }
  }
  row.querySelector('th')?.append(details);
  updateTime(getTime());
 }};
}
