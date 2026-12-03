//! Editable start of the recovered Swing seed journey, with the end retained.
use serde::Deserialize;

#[cfg(test)]
const START: [f64;2] = [-0.8638978302549478, 0.0];

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwingStart {
    pub offset: [f64;2],
    pub reference_offset: [f64;2],
}

fn smooth(x:f64)->f64 {let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn weight(time:f64)->f64 {
    if time<370.5 || time>=377.0 {0.0}
    else if time<371.0 {smooth((time-370.5)/0.5)}
    else {1.0-smooth((time-371.0)/6.0)}
}

/// Applies a source-endpoint change while preserving the original end.
/// Caller must bind the score identity and reject other seed replacements;
/// captured camera remains fixed and edited framing requires visual review.
pub fn apply_swing_start(frames:&mut [[f64;10]],fps:f64,control:&SwingStart)->Result<(), &'static str>{
    if fps!=60.0 || frames.len()<377*60 || control.reference_offset!=[0.0,0.0] || control.offset.iter().any(|v|!v.is_finite()) {return Err("Invalid Swing start source or clock")}
    let delta=control.offset;
    let updates:Vec<_>=(22230..22620).map(|i|{let w=weight(i as f64/fps);[if delta[0]==0.0 {frames[i][0]} else {frames[i][0]+delta[0]*w},if delta[1]==0.0 {frames[i][1]} else {frames[i][1]+delta[1]*w}]}).collect();
    if updates.iter().flatten().any(|v|!v.is_finite()){return Err("Swing start edit exceeds numeric range")}
    for (frame,value) in frames[22230..22620].iter_mut().zip(updates){frame[0]=value[0];frame[1]=value[1]} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn source_journey_and_endpoint_edit_preserve_handoffs() {
        let trace:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-seed-spline.json")).unwrap();
        let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
        let end=trace["end"].as_array().unwrap();let frames=score["frames"].as_array().unwrap();
        for i in 371*60..377*60 {let s=smooth((i as f64/60.0-371.0)/6.0);for axis in 0..2 {let expected=START[axis]+(end[axis].as_f64().unwrap()-START[axis])*s;assert!((expected-frames[i][axis].as_f64().unwrap()).abs()<1e-12,"frame {i}")}}
        let original=vec![[1.0;10];377*60+1];let mut result=original.clone();let mut control=SwingStart{offset:[0.0,0.0],reference_offset:[0.0,0.0]};
        apply_swing_start(&mut result,60.0,&control).unwrap();assert_eq!(result,original);
        control.offset=[0.1,-0.2];apply_swing_start(&mut result,60.0,&control).unwrap();
        assert_eq!(result[22230],original[22230]);assert!((result[371*60][0]-1.1).abs()<1e-12);assert!((result[371*60][1]-0.8).abs()<1e-12);assert_eq!(result[377*60],original[377*60]);assert_eq!(result[375*60][2..],original[375*60][2..]);
        let saved=result.clone();control.reference_offset=[1.0,0.0];assert!(apply_swing_start(&mut result,60.0,&control).is_err());assert_eq!(result,saved);
    }
    #[test] fn start_offset_composes_with_bridge_anchor() {
        use crate::choreography::Interpolation;
        use crate::choreography_bridge_anchor::{apply_bridge_anchor,BridgeAnchor,Lane};
        let lane=|value,reference_value|Lane{value,reference_value,interpolation:Interpolation::Linear,keyframes:vec![]};
        let bridge=BridgeAnchor{route_start:lane(-1.9,-1.95),route_span:lane(1.07,1.07),kick_target:lane(-1.425922026,-1.425922026)};
        let swing=SwingStart{offset:[0.1,-0.2],reference_offset:[0.0,0.0]};
        let original=vec![[1.0;10];377*60+1];let mut combined=original.clone();let mut a=original.clone();let mut b=original.clone();
        apply_bridge_anchor(&mut combined,60.0,&bridge).unwrap();apply_swing_start(&mut combined,60.0,&swing).unwrap();
        apply_bridge_anchor(&mut a,60.0,&bridge).unwrap();apply_swing_start(&mut b,60.0,&swing).unwrap();
        for i in 22230..22620 {for axis in 0..2 {assert!((combined[i][axis]-(a[i][axis]+b[i][axis]-1.0)).abs()<1e-12,"frame {i}")}}
    }
}
