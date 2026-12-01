//! Source-clock gain edits for the historical Chorus 1 mini-Julia shot.
//!
//! This is an isolated, opt-in seam. The caller must verify the recording and
//! band hashes and reject competing seed routes or retuned crossover inputs.
//! Other historical corrections remain recorded in the reference frames.
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chorus1Gains {
    pub approach_orbit: f64,
    pub approach_low: f64,
    pub approach_high: f64,
    pub mini_orbit: f64,
    pub mini_low: f64,
    pub mini_high: f64,
}
impl Default for Chorus1Gains {
    fn default() -> Self {
        Self { approach_orbit: 0.00008 * 0.44, approach_low: 0.00008 * 0.42,
            approach_high: 0.00008 * 0.32, mini_orbit: 0.00016 * 0.44,
            mini_low: 0.00016 * 0.42, mini_high: 0.00016 * 0.32 }
    }
}
#[derive(Clone, Debug, Deserialize)]
pub struct Chorus1SourceFrame { pub seed: [f64; 2], pub zoom: f64, pub attack: f64 }
#[derive(Clone, Debug, Deserialize)]
pub struct Chorus1SourceTrace {
    pub reference_sha256: String,
    pub bands_sha256: String,
    pub sample_rate_hz: u32,
    pub first_frame: usize,
    pub frames: Vec<Chorus1SourceFrame>,
}
fn ease(x: f64) -> f64 { let u=x.clamp(0.0,1.0); u.powi(4)*(35.0+u*(-84.0+u*(70.0-20.0*u))) }
fn product(c:C) -> C { let mut z=c; let mut p=C::new(1.0,0.0); for _ in 0..10 { p*=2.0*z; z=z*z+c; } p }
fn finite(c:C) -> bool { c.re.is_finite() && c.im.is_finite() }

/// Apply only changes relative to the recorded gains, preserving untouched frames.
/// Bands are the original 60 Hz studio low/mid/high inputs, not retuned bands.
pub fn apply_chorus1_gains(output: &mut [[f64;10]], bands: &[[f64;3]], trace: &Chorus1SourceTrace,
    reference_hash: &str, bands_hash: &str, gains: Chorus1Gains) -> Result<(), String> {
    let values=[gains.approach_orbit,gains.approach_low,gains.approach_high,gains.mini_orbit,gains.mini_low,gains.mini_high];
    if !values.iter().all(|x| x.is_finite()) { return Err("Chorus 1 gains must be finite".into()); }
    if gains == Chorus1Gains::default() { return Ok(()); }
    if trace.reference_sha256 != reference_hash || trace.bands_sha256 != bands_hash || trace.sample_rate_hz != 60
        || bands.len()!=output.len() || trace.first_frame!=9351 || trace.frames.len()!=669 || output.len()<10248 {
        return Err("Chorus 1 source recording, clock, or band provenance mismatch".into());
    }
    if bands.iter().any(|b| !b.iter().all(|v|v.is_finite())) { return Err("Invalid Chorus 1 bands".into()); }
    let n=output.len(); let mut low=vec![0.0;n]; let mut high=vec![0.0;n];
    for i in 1..n { low[i]=low[i-1]+0.1*(bands[i][0]-low[i-1]); high[i]=high[i-1]+0.1*(bands[i][2]-high[i-1]); }
    let d=Chorus1Gains::default(); let mut changes=vec![[0.0;4];n];
    for i in 9201..9351 { let t=i as f64/60.0; if t>=155.84 { break; }
        let w=ease((t-153.35)/0.65); let orbit=C::from_polar(1.0,0.58*(t-155.84));
        let dc=w*((gains.approach_orbit-d.approach_orbit)*orbit+C::new((gains.approach_low-d.approach_low)*(low[i]-0.48),(gains.approach_high-d.approach_high)*(high[i]-0.34)));
        if !finite(dc) { return Err("Non-finite Chorus 1 approach edit".into()); }
        changes[i][0]=dc.re; changes[i][1]=dc.im;
    }
    let p0=product(C::new(-0.6942364732799464,0.3690863564258329));
    for (j,source) in trace.frames.iter().enumerate() { let i=trace.first_frame+j; let t=i as f64/60.0;
        let w=ease((t-155.84)/0.8)*(1.0-ease((t-166.2)/0.8));
        let orbit=C::from_polar(1.0,0.58*(t-155.84)); let base=C::new(source.seed[0],source.seed[1]);
        let delta=|o:f64,l:f64,h:f64| w*(o*orbit+C::new(l*(low[i]-0.48),h*(high[i]-0.34)));
        let old=base+delta(d.mini_orbit,d.mini_low,d.mini_high); let new=base+delta(gains.mini_orbit,gains.mini_low,gains.mini_high);
        let po=product(old)/p0; let pn=product(new)/p0;
        if !finite(po)||!finite(pn)||po.norm()==0.0||pn.norm()==0.0||!source.zoom.is_finite()||!source.attack.is_finite() { return Err("Invalid Chorus 1 camera compensation".into()); }
        let zoom=|p:C| source.zoom*(w*p.norm().clamp(0.9,1.1).ln()).exp()*(1.0+0.045*source.attack*w);
        changes[i]=[(new-old).re,(new-old).im,zoom(pn)-zoom(po),w*(pn.arg().clamp(-0.12,0.12)-po.arg().clamp(-0.12,0.12))];
        if !changes[i].iter().all(|x|x.is_finite()) { return Err("Non-finite Chorus 1 edit".into()); }
    }
    // Compute before mutating output, so errors leave the input untouched.
    let mut pending=Vec::with_capacity(10248-9201);
    for i in 9201..10248 { let t=i as f64/60.0;
        let s=if t>=166.2 { t-ease((t-166.2)/4.6) } else { t };
        let x=s*60.0; let a=x.floor() as usize; let f=x-a as f64;
        let mut v=[0.0;4]; for k in 0..4 { v[k]=changes[a][k]*(1.0-f)+changes[a+1][k]*f; }
        let mut row=output[i]; row[0]+=v[0]; row[1]+=v[1]; row[4]+=v[2]; row[9]+=v[3];
        if ![row[0],row[1],row[4],row[9]].iter().all(|x|x.is_finite()) || row[4]<=0.0 {
            return Err("Chorus 1 edit produced invalid seed or zoom".into());
        }
        pending.push(row);
    }
    output[9201..10248].copy_from_slice(&pending);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Vec<[f64;10]>, Vec<[f64;3]>, Chorus1SourceTrace) {
        let mut frames=vec![[0.0;10]; 11000]; for frame in &mut frames { frame[4]=1.0; }
        let bands=(0..11000).map(|i| [0.5+0.1*(i as f64*0.03).sin(),0.2,0.4]).collect();
        let trace=Chorus1SourceTrace { reference_sha256:"score".into(),bands_sha256:"bands".into(),sample_rate_hz:60,first_frame:9351,
            frames:vec![Chorus1SourceFrame {seed:[-0.6942364732799464,0.3690863564258329],zoom:390.0,attack:0.3};669] };
        (frames,bands,trace)
    }
    #[test]
    fn default_is_bit_exact_and_gain_edits_preserve_other_channels() {
        let (mut frames,bands,trace)=fixture(); let initial=frames.clone();
        apply_chorus1_gains(&mut frames,&bands,&trace,"score","bands",Chorus1Gains::default()).unwrap(); assert_eq!(frames,initial);
        let mut gains=Chorus1Gains::default(); gains.mini_low*=2.0; gains.approach_low*=2.0;
        apply_chorus1_gains(&mut frames,&bands,&trace,"score","bands",gains).unwrap();
        assert_ne!(frames[9300][0],0.0); assert_ne!(frames[9600][0],0.0); assert_ne!(frames[9600][4],0.0);
        assert_eq!(frames[9199],initial[9199]); assert_eq!(frames[10247],initial[10247]);
        for frame in &frames { for k in [2,3,5,6,7,8] { assert_eq!(frame[k],0.0); } }
    }
    #[test]
    fn mismatched_provenance_rejects_without_mutation() {
        let (mut frames,bands,trace)=fixture(); let initial=frames.clone(); let mut gains=Chorus1Gains::default(); gains.mini_high*=2.0;
        assert!(apply_chorus1_gains(&mut frames,&bands,&trace,"wrong","bands",gains).is_err()); assert_eq!(frames,initial);
    }
}
