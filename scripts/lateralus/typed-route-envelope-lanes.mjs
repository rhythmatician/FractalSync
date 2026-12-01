import {createRegionlessEnvelopeLane} from '/__regionless-envelope-lane.mjs';

export function createTypedRouteEnvelopeLanes({getPlan,getPreview,commit,duration,scale}) {
 const key='fractal-routing-automation-view-v1',rangeKey='fractal-routing-automation-range-v1',lanes=new Map();let visible=new Set(),ranges={};
 try{const value=JSON.parse(localStorage.getItem(key)??'[]');if(Array.isArray(value))visible=new Set(value.filter(item=>typeof item==='string'))}catch{}
 try{const value=JSON.parse(localStorage.getItem(rangeKey)??'{}');if(value&&typeof value==='object'&&!Array.isArray(value))ranges=value}catch{}
 const route=id=>getPlan().routing_document?.routes.find(item=>item.id===id);
 const graphMax=id=>{const current=route(id),saved=ranges[id];if(Number.isFinite(saved)&&saved>0)return saved;return Math.max(2,current?.depth.authored.kind==='constant'?current.depth.authored.value*1.25:Math.max(current?.depth.authored.fallback??0,...(current?.depth.authored.keys??[]).map(key=>key.value))*1.25)};
 function laneFor(id){
  const current=route(id);if(!current)return null;
  return {get keyframes(){return route(id)?.depth.authored.kind==='envelope'?route(id).depth.authored.keys:[]},set keyframes(keys){const target=route(id);if(!target)return;if(keys.length||Number.isFinite(target.depth.authored.fallback))target.depth.authored.keys=keys;else target.depth.authored={kind:'constant',value:target.depth.authored.keys[0]?.value??0}},get interpolation(){return route(id)?.depth.authored.interpolation}};
 }
 return {
  isVisible(id){return visible.has(id)},
  setVisible(id,value){if(value)visible.add(id);else visible.delete(id);try{localStorage.setItem(key,JSON.stringify([...visible]))}catch{}},
  graphMax,
  setGraphMax(id,value){if(Number.isFinite(value)&&value>0){ranges[id]=value;try{localStorage.setItem(rangeKey,JSON.stringify(ranges))}catch{}}},
  mount(grid){
   for(const item of getPlan().routing_document?.routes??[]){
    if(!visible.has(item.id))continue;
    if(!lanes.has(item.id)){
     const id=item.id,rowClass='typed-route-envelope-'+lanes.size;
     const component=createRegionlessEnvelopeLane({getPlan,lane:()=>laneFor(id),commit,duration,scale,rowIndex:0,rowClass,label:item.label+' route depth',description:'Authored route depth; gold/blue contribution output remains separate. The line uses evaluated samples only within verified coverage.',minValue:Math.max(0,item.depth.bounds.min),maxValue:()=>graphMax(id),canEdit:()=>route(id)?.depth.authored.kind==='envelope',emptyValue:()=>route(id)?.depth.authored.value??route(id)?.depth.authored.fallback??0,getCurve:()=>{const current=route(id),authored=current?.depth.authored;if(authored?.kind==='constant'||(authored?.kind==='envelope'&&!authored.keys.length&&Number.isFinite(authored.fallback))){const value=authored.kind==='constant'?authored.value:authored.fallback;return [{time:0,value},{time:duration(),value}]}const trace=getPreview()?.routing_projection?.find(value=>value.parameter_id===current?.parameter_id);return (trace?.frames??[]).map(frame=>({time:frame.value.time_seconds,value:frame.value.routes.find(value=>value.route_id===id)?.depth}))}});
     lanes.set(id,component);
    }
    lanes.get(item.id).mount(grid);
   }
  },
 };
}
