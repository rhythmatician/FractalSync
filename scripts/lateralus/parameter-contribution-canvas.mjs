// Render evaluated stack bounds in the destination's declared display coordinate.
export function tracesForParameter(projection,parameterId){return (projection??[]).filter(trace=>trace.parameter_id===parameterId)}
export function traceAtTime(projection,parameterId,time){return tracesForParameter(projection,parameterId).find(trace=>trace.clock?.fps>0&&time>=trace.clock.first_frame/trace.clock.fps&&time<trace.clock.end_frame_exclusive/trace.clock.fps)}
export function drawEvaluatedContributions(ctx, {trace, start, end, width, height, min, max, showRoute=()=>true}) {
 if(!trace?.clock || !Array.isArray(trace.frames) || !(end>start) || !(max>min))return [];
 const {fps,first_frame,end_frame_exclusive}=trace.clock;
 if(!(fps>0) || !Number.isInteger(first_frame) || !Number.isInteger(end_frame_exclusive))return [];
 if(end<=first_frame/fps || start>=end_frame_exclusive/fps)return [];
 const frames=new Map(trace.frames.map(item=>[item.frame,item.value]));
 const routeIds=[];
 for(const item of trace.frames)for(const route of item.value?.routes??[])if(!routeIds.includes(route.route_id))routeIds.push(route.route_id);
 const colors=['#e8b96c','#71c5ce','#c998e6','#a6cf7a','#e78e89'];
 const y=value=>height-4-(height-8)*(value-min)/(max-min);
 const drawn=[];
 for(const [routeIndex,routeId] of routeIds.entries()){
  if(!showRoute(routeId))continue;
  let lower=[],upper=[],hasDrawing=false;
  const flush=()=>{if(lower.length>1){ctx.fillStyle=colors[routeIndex%colors.length];ctx.globalAlpha=.65;ctx.beginPath();ctx.moveTo(...lower[0]);for(const p of lower)ctx.lineTo(...p);for(const p of upper.reverse())ctx.lineTo(...p);ctx.closePath();ctx.fill();ctx.globalAlpha=1;hasDrawing=true}lower=[];upper=[]};
  for(let x=0;x<width;x++){
   const time=start+(end-start)*x/Math.max(1,width-1),frame=Math.floor(time*fps),value=frame>=first_frame&&frame<end_frame_exclusive?frames.get(frame):undefined;
   if(!value?.valid){flush();continue}
   const route=(value.routes??[]).find(item=>item.route_id===routeId);
   const before=route?.stack_before??route?.stack_before_log,after=route?.stack_after??route?.stack_after_log;
   if(!Number.isFinite(before)||!Number.isFinite(after)){flush();continue}
   lower.push([x,y(before)]);upper.push([x,y(after)]);
  }
  flush();
  if(hasDrawing)drawn.push(routeId);
 }
 return drawn;
}
