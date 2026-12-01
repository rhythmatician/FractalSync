import {createRegionlessEnvelopeLane} from '/__regionless-envelope-lane.mjs';

export function createBrightnessOffsetLane({getPlan,commit,duration,scale}) {
 const lane=create=>{const plan=getPlan();if(!plan.brightness_offset&&create)plan.brightness_offset={interpolation:'linear',keyframes:[]};return plan.brightness_offset};
 return createRegionlessEnvelopeLane({getPlan,lane,commit,duration,scale,rowIndex:9,rowClass:'brightness-offset-row',label:'Brightness offset',description:'Added signed automation; recorded baseline and Drive remain separate.',minValue:-1,maxValue:1,pointPrefix:'Offset'});
}
