// Moves existing lane controls without cloning them or changing their handlers.
export function createLaneSideInspector({grid,panel,toggle,groups=['seed']}) {
 const title=panel.querySelector('[data-inspector-title]'),description=panel.querySelector('[data-inspector-description]'),content=panel.querySelector('[data-inspector-content]');
 const key='fractal-lane-inspector-visible-v1';let visible=true,selectedKey=null,entries=new Map();
 try{const saved=localStorage.getItem(key);if(saved!==null)visible=saved==='true'}catch{}
 function show(value){visible=value;panel.hidden=!visible;toggle.setAttribute('aria-expanded',String(visible));toggle.textContent=visible?'Hide lane inspector':'Show lane inspector';try{localStorage.setItem(key,String(visible))}catch{}}
 function render(){
  for(const entry of entries.values()){entry.button.setAttribute('aria-pressed',String(entry.key===selectedKey));entry.row.classList.toggle('lane-inspector-selected',entry.key===selectedKey)}
  const entry=entries.get(selectedKey);content.replaceChildren();
  title.textContent=entry?.label??'Select a seed lane';description.textContent=entry?.description??'Select a seed lane to inspect its controls.';
  if(entry){content.append(entry.controls);if(!entry.controls.querySelector('input,button,select,textarea,details'))content.textContent='No additional controls for this lane.'}
 }
 toggle.addEventListener('click',()=>show(!visible));
 grid.addEventListener('click',event=>{
  const button=event.target.closest('[data-inspect-lane]');
  if(button){selectedKey=button.dataset.inspectLane;show(true);render();return}
  const row=event.target.closest('tr[data-inspector-key]');if(row){selectedKey=row.dataset.inspectorKey;render()}
 },true);
 show(visible);
 return {refresh(){
  entries=new Map();const counts=new Map();
  for(const group of groups)for(const row of grid.querySelectorAll(`tr[data-group="${group}"]`)){
   const th=row.querySelector(':scope > th.control-label');if(!th)continue;
   const nodes=[...th.childNodes],labelNode=nodes.find(node=>node.nodeType===Node.TEXT_NODE&&node.textContent.trim()),label=(labelNode?.textContent??th.textContent).trim();if(!label)continue;
   const stem=(row.className||'canonical')+'|'+label,index=counts.get(stem)??0;counts.set(stem,index+1);const entryKey=stem+'|'+index;
   const controls=document.createElement('div');controls.className='lane-inspector-controls';for(const node of nodes)if(node!==labelNode)controls.append(node);
   const button=document.createElement('button');button.type='button';button.className='lane-inspector-select';button.dataset.inspectLane=entryKey;button.textContent=label;button.title='Inspect '+label;button.setAttribute('aria-label','Inspect '+label);
   th.replaceChildren(button);row.dataset.inspectorKey=entryKey;entries.set(entryKey,{key:entryKey,row,button,label,description:th.title,controls});
  }
  render();
 }};
}
