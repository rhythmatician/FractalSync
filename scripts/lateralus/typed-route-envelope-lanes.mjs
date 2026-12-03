import {createRegionlessEnvelopeLane} from '/__regionless-envelope-lane.mjs';
import {tracesForParameter} from '/__parameter-contribution-canvas.mjs';

export function createTypedRouteEnvelopeLanes({getPlan,getPreview,commit,duration,scale,rowIndexFor}) {
 const key='fractal-routing-automation-view-v1',rangeKey='fractal-routing-automation-range-v1',minKey='fractal-routing-automation-min-v1',lanes=new Map();let visible=new Set(),ranges={},minimums={};
 try{const value=JSON.parse(localStorage.getItem(key)??'[]');if(Array.isArray(value))visible=new Set(value.filter(item=>typeof item==='string'))}catch{}
 try{const value=JSON.parse(localStorage.getItem(rangeKey)??'{}');if(value&&typeof value==='object'&&!Array.isArray(value))ranges=value}catch{}
 try{const value=JSON.parse(localStorage.getItem(minKey)??'{}');if(value&&typeof value==='object'&&!Array.isArray(value))minimums=value}catch{}
 const route=id=>getPlan().routing_document?.routes.find(item=>item.id===id);
 const graphMax=id=>{const current=route(id),saved=ranges[id],bounds=current?.depth.bounds??{min:0,max:2};if(Number.isFinite(saved)&&saved>bounds.min&&saved<=bounds.max)return saved;if(bounds.max<=0)return bounds.max;const values=current?.depth.authored.kind==='constant'?[current.depth.authored.value]:[current?.depth.authored.fallback??0,...(current?.depth.authored.keys??[]).map(key=>key.value)];return Math.min(bounds.max,Math.max(2,bounds.min+1,...values.map(value=>value>0?value*1.25:value)))};
 const graphMin=id=>{const current=route(id),saved=minimums[id],floor=current?.depth.bounds.min??0;if(Number.isFinite(saved)&&saved<graphMax(id))return saved;if(floor>=0)return floor;const values=current?.depth.authored.kind==='constant'?[current.depth.authored.value]:[current?.depth.authored.fallback??0,...(current?.depth.authored.keys??[]).map(key=>key.value)];return Math.min(Math.max(floor,-2),...values,0)};
 function laneFor(id){
  const current=route(id);if(!current)return null;
  return {get keyframes(){return route(id)?.depth.authored.kind==='envelope'?route(id).depth.authored.keys:[]},set keyframes(keys){const target=route(id);if(!target)return;if(keys.length||Number.isFinite(target.depth.authored.fallback))target.depth.authored.keys=keys;else target.depth.authored={kind:'constant',value:target.depth.authored.keys[0]?.value??0}},get interpolation(){return route(id)?.depth.authored.interpolation}};
 }
 return {
  isVisible(id){return visible.has(id)},
  setVisible(id,value){if(value)visible.add(id);else visible.delete(id);try{localStorage.setItem(key,JSON.stringify([...visible]))}catch{}},
  graphMax,
  graphMin,
  setGraphMax(id,value){if(Number.isFinite(value)&&value>graphMin(id)&&value<=route(id).depth.bounds.max){ranges[id]=value;try{localStorage.setItem(rangeKey,JSON.stringify(ranges))}catch{}}},
  setGraphMin(id,value){if(Number.isFinite(value)&&value<graphMax(id)&&value>=route(id).depth.bounds.min){minimums[id]=value;try{localStorage.setItem(minKey,JSON.stringify(minimums))}catch{}}},
  mount(grid){
   for(const item of getPlan().routing_document?.routes??[]){
    if(!visible.has(item.id))continue;
    const rowIndex=rowIndexFor(item.parameter_id);if(rowIndex<0)continue;
    if(!lanes.has(item.id)){
     const id=item.id,rowClass='typed-route-envelope-'+lanes.size;
     const component=createRegionlessEnvelopeLane({getPlan,lane:()=>laneFor(id),commit,duration,scale,rowIndex,rowClass,label:item.label+' route depth',description:'Authored route depth; contribution output remains separate. The line uses evaluated samples only within verified coverage.',minValue:()=>graphMin(id),maxValue:()=>graphMax(id),canEdit:()=>route(id)?.edit_policy?.depth_automatable!==false&&route(id)?.depth.authored.kind==='envelope',emptyValue:()=>route(id)?.depth.authored.value??route(id)?.depth.authored.fallback??0,getCurve:()=>{const current=route(id),authored=current?.depth.authored;if(authored?.kind==='constant'||(authored?.kind==='envelope'&&!authored.keys.length&&Number.isFinite(authored.fallback))){const value=authored.kind==='constant'?authored.value:authored.fallback;return [{time:0,value},{time:duration(),value}]}const samples=[];for(const trace of tracesForParameter(getPreview()?.routing_projection,current?.parameter_id)){let previous;for(const frame of trace.frames??[]){if(previous!==undefined&&frame.frame!==previous+1)samples.push({time:NaN,value:NaN});samples.push({time:frame.value.time_seconds,value:frame.value.routes.find(value=>value.route_id===id)?.depth});previous=frame.frame}samples.push({time:NaN,value:NaN})}return samples}});
     lanes.set(id,component);
    }
    lanes.get(item.id).mount(grid);
   }
  },
 };
}
