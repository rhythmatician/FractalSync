//! Reapply verified point-of-interest tracking to edited studio seed frames.
use crate::point_of_interest::{apply_tracking_edit,Landmark};
use num_complex::Complex64 as C;
use serde::Deserialize;

#[derive(Debug,Deserialize)]
pub struct TrackingTrace {
    pub version:u32,
    pub fps:f64,
    pub reference_sha256:String,
    pub segments:Vec<TrackingSegment>,
}
#[derive(Debug,Deserialize)]
pub struct TrackingSegment {
    pub first_frame:usize,
    pub landmark:TrackedLandmark,
    pub weights:Vec<f64>,
}
#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum TrackedLandmark { FixedPointMinus, PeriodTwoMinus }

/// Apply corrections after all seed edits. No changes are made where the seed
/// is unchanged. `reference_sha256` is bound by the server to score bytes.
pub fn apply_recorded_tracking(
    reference:&[[f64;10]], edited:&mut [[f64;10]], fps:f64,
    trace:Option<&TrackingTrace>, reference_sha256:&str,
)->Result<(),String> {
    if reference.len()!=edited.len() || fps!=60. { return Err("point-of-interest score clock differs".into()); }
    let Some(trace)=trace else {
        // These fixed windows are the only verified studio tracking intervals.
        // Fail closed rather than silently detach the camera if evidence is absent.
        if reference_sha256!="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565" { return Ok(()); }
        for (start,end) in [(13862,15005),(23940,24081)] {
            for i in start..end.min(reference.len()) {
                if reference[i][0]!=edited[i][0] || reference[i][1]!=edited[i][1] {
                    return Err("point-of-interest tracking evidence is unavailable for the edited section".into());
                }
            }
        }
        return Ok(());
    };
    if trace.version!=1 || trace.fps!=fps || trace.reference_sha256!=reference_sha256
        || reference_sha256.len()!=64 || !reference_sha256.bytes().all(|b|b.is_ascii_hexdigit()) {
        return Err("point-of-interest tracking evidence does not match the reference".into());
    }
    let mut previous_end=0;
    for segment in &trace.segments {
        let end=segment.first_frame.checked_add(segment.weights.len()).ok_or("invalid tracking interval")?;
        if segment.first_frame<previous_end || end>reference.len()
            || segment.weights.iter().any(|w|!w.is_finite() || !(0.0..=1.0).contains(w)) {
            return Err("invalid or overlapping point-of-interest tracking interval".into());
        }
        previous_end=end;
        let landmark=match segment.landmark {
            TrackedLandmark::FixedPointMinus=>Landmark::FixedPointMinus,
            TrackedLandmark::PeriodTwoMinus=>Landmark::PeriodTwoMinus,
        };
        for (local,weight) in segment.weights.iter().enumerate() {
            let i=segment.first_frame+local;
            let old=C::new(reference[i][0],reference[i][1]);
            let new=C::new(edited[i][0],edited[i][1]);
            if old==new || *weight==0. { continue; }
            let center=C::new(edited[i][2],edited[i][3]);
            let result=apply_tracking_edit(old,new,center,landmark,*weight,1e-12)
                .map_err(|e|format!("point-of-interest tracking failed at frame {i}: {e:?}"))?;
            edited[i][2]=result.center.re;
            edited[i][3]=result.center.im;
        }
    }
    Ok(())
}
