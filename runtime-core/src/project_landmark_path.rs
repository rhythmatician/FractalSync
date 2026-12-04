//! Native song-clock path provider and derived moving landmark cache.
//!
//! Enclosures use whole-polynomial derivative estimates, prepared RMS
//! reconstruction, the score clock, and the exact finite Scale/Twist
//! composition. They do not assume the curve is a polyline between frames.
//! Numerical bounds inherit the existing rounded derivative controls and
//! padded f64 guards, not a proof of outward machine arithmetic.
use std::collections::BTreeMap;
use num_complex::Complex64 as C;

use crate::project::{CompiledProject,Project,ProjectFrame,SourceProvider};
use crate::project_audio::PreparedAudio;
use crate::project_inverse_landmark::{principal_root,root_motion};
use crate::project_landmark_atlas::{AtlasReport,LandmarkAtlas,MAX_CHARTS};
use crate::project_landmark_camera::Reference;

fn z(p:[f64;2])->C { C::new(p[0],p[1]) }
fn pad(v:f64)->f64 { 1e-10*(1.0+v.abs()) }
fn c_of(frame:&ProjectFrame)->[f64;2] {
    [frame.parameters["julia.seed_real"],frame.parameters["julia.seed_imag"]]
}
fn bare(compiled:&CompiledProject,t:f64,audio:&[(&str,&PreparedAudio)])->Result<ProjectFrame,String> {
    let samples=audio.iter().map(|(id,a)|((*id).to_owned(),a.evaluate(t))).collect();
    compiled.evaluate_without_camera(t,&samples)
}

/// Conservative global derivative estimates. A time-local disk then
/// shrinks with interval length; the atlas bisects the actual evaluator
/// when the local analytic or chart-domain test is inconclusive.
pub struct PathBounds {
    base_speed:f64,
    cartesian_rate:[f64;2],
    spectral_rates:[f64;2],
    spectral:bool,
}
impl PathBounds {
    pub fn new(compiled:&CompiledProject,audio:&[(&str,&PreparedAudio)])->Result<Self,String> {
        let project=compiled.project();
        let mut result=Self{base_speed:compiled.maximum_authored_c_speed()?,cartesian_rate:[0.0;2],spectral_rates:[0.0;2],spectral:false};
        for route in &project.routing.routes {
            let destination=route.parameter_id.as_str();
            if !matches!(destination,"julia.scale"|"julia.twist"|"julia.turn"|"julia.seed_real"|"julia.seed_imag") || route.bypassed {continue;}
            let depth=compiled.compiled_control(&route.depth.parameter_id)?;
            let depth_rate=depth.maximum_physical_speed()?;
            let bound=if depth_rate==0.0 {depth.evaluate(0.0)?.abs()} else {depth.absolute_bound()};
            if bound==0.0 && depth_rate==0.0 {continue;}
            let binding=project.source_bindings.iter().find(|b|b.source_id==route.source_id).ok_or("missing route source")?;
            let source_rate=match &binding.provider {
                SourceProvider::Authored{..}=>compiled.compiled_control(&binding.source_id)?.maximum_physical_speed()?,
                SourceProvider::AudioRms{..}|SourceProvider::AudioRhythm{..}=>audio.iter().find(|(id,_)|*id==binding.source_id.as_str())
                    .ok_or_else(||format!("moving landmark requires prepared audio source {}",binding.source_id))?.1.maximum_physical_speed()?,
            };
            let rate=depth_rate+bound*source_rate; // |normalized source| <= 1
            if !rate.is_finite(){return Err("nonfinite moving landmark route derivative".into());}
            match destination {
                "julia.seed_real"=>result.cartesian_rate[0]+=rate,
                "julia.seed_imag"=>result.cartesian_rate[1]+=rate,
                "julia.scale"|"julia.twist" if project.instrument.is_scale_twist()=>{
                    result.spectral=true;
                    result.spectral_rates[usize::from(destination=="julia.twist")]+=rate;
                }
                _=>return Err("moving atlas does not yet support legacy local Scale/Turn Drive; use Scale/Twist or fixed-chart tracking".into()),
            }
        }
        if result.cartesian_rate.iter().chain(result.spectral_rates.iter()).any(|r|!r.is_finite()) {
            return Err("nonfinite moving landmark path derivative".into());
        }
        Ok(result)
    }

    pub fn radius(&self,a:f64,b:f64,frame:&ProjectFrame)->Result<f64,String> {
        let dt=b-a;
        if !dt.is_finite() || dt<0.0 || frame.time_seconds!=a {return Err("invalid native path enclosure interval".into());}
        let base_r=self.base_speed*dt;
        let rate=self.cartesian_rate[0].hypot(self.cartesian_rate[1]);
        if !self.spectral {
            let r=(base_r+rate*dt)*(1.0+1e-9)+pad(z(c_of(frame)).norm());
            return if r.is_finite(){Ok(r)}else{Err("nonfinite Cartesian path enclosure".into())};
        }
        let spectral=frame.scale_twist_projection.as_ref().ok_or("missing Scale/Twist projection")?;
        let authored=z(spectral.authored_c);
        let r=base_r*(1.0+1e-9)+pad(authored.norm());
        let clearance=if authored.re>=0.25 {authored.im.abs()} else {(authored-C::new(0.25,0.0)).norm()};
        if r>=clearance {return Err("native enclosure reaches marked fixed-point cut".into());}
        let q=principal_root(C::new(1.0,0.0)-4.0*authored);
        let m0=C::new(1.0,0.0)-q;
        let rm0=root_motion(q,4.0*r)?;
        let rd=self.spectral_rates[0].hypot(self.spectral_rates[1])*dt*(1.0+1e-9)+pad(m0.norm());
        // Every partial sum has a drive variation no greater than the sum of
        // the absolute per-axis route-rate bounds. The start point is the
        // actual stable-order layer endpoint, not an independent approximation.
        let mut resolved_radius=0.0;
        for w in std::iter::once(spectral.authored).chain(spectral.contributions.iter().map(|c|c.upper)) {
            let drive_s=w[0]-spectral.authored[0];
            let (sin,cos)=(w[1]+std::f64::consts::PI).sin_cos();
            let m=C::new(-(-w[0]).exp()*cos,(-w[0]).exp()*sin);
            // m = m0 exp(-D). On the line between the two drive values,
            // |exp(-D)| <= exp(-D_s(a)+|D-D(a)|).
            let rm=(-drive_s+rd).exp()*(rm0+m0.norm()*rd)+pad(m.norm());
            if !rm.is_finite() || m.norm()-rm<=1.0 || m.re+rm>=1.0 {
                return Err("native enclosure cannot retain a cumulative Scale/Twist chart".into());
            }
            // c(m+delta)-c(m)=(1-m)delta/2-delta²/4.
            resolved_radius=(0.5*(C::new(1.0,0.0)-m).norm()+0.25*rm)*rm+pad(m.norm_sqr());
            let center=m*(C::new(2.0,0.0)-m)*0.25;
            if !resolved_radius.is_finite() || center.re.abs()+resolved_radius>1e6 || center.im.abs()+resolved_radius>1e6 {
                return Err("native enclosure exceeds complex-coordinate support".into());
            }
        }
        Ok(resolved_radius)
    }
}

/// The host owns prepared audio and clears this disposable cache on every
/// install or replacement of prepared data. Document equality also covers
/// draft previews. No independently serialized cache is accepted.
#[derive(Default)]
pub struct NativeAtlasCache {
    project:Option<Project>,
    atlases:BTreeMap<usize,LandmarkAtlas>,
    bounds:Option<PathBounds>,
}
impl NativeAtlasCache {
    pub fn clear(&mut self){*self=Self::default();}
    pub fn retain_for(&mut self,project:&Project){if self.project.as_ref()!=Some(project){self.clear();}}
    pub fn reports(&self)->Vec<AtlasReport>{self.atlases.values().map(LandmarkAtlas::report).collect()}
    pub fn evaluate(&mut self,compiled:&CompiledProject,time:f64,audio:&[(&str,&PreparedAudio)])->Result<ProjectFrame,String> {
        let mut frame=bare(compiled,time,audio)?;
        let project=compiled.project();
        let Some(camera)=&project.landmark_camera else {self.clear();return Ok(frame)};
        if camera.events.iter().any(|event|event.target.is_moving()) {
            if self.project.as_ref()!=Some(project) {
                self.clear();
                self.project=Some(project.clone());
            }
        } else {self.clear();}
        let c=c_of(&frame);
        let framing=[frame.parameters["camera.center_real"],frame.parameters["camera.center_imag"]];
        frame.camera_tracking=Some(camera.evaluate_with_atlas(time,c,framing,|index,time,c|{
            if !self.atlases.contains_key(&index) {
                let event=&camera.events[index];
                let Reference::MovingInverse{branch}=event.target else{return Err("not a moving landmark event".into())};
                let end=camera.events.get(index+1).map_or(project.duration_seconds,|next|next.time_seconds+next.transition_seconds);
                if self.bounds.is_none(){self.bounds=Some(PathBounds::new(compiled,audio)?);}
                let bounds=self.bounds.as_ref().unwrap();
                let atlas=LandmarkAtlas::compile(branch,event.time_seconds,end,
                    |t|bare(compiled,t,audio).map(|f|c_of(&f)),
                    |a,b,_|bounds.radius(a,b,&bare(compiled,a,audio)?))
                    .map_err(|e|format!("moving landmark {}: {e}",event.id))?;
                let used=self.atlases.values().map(|a|a.report().charts).sum::<usize>();
                if used+atlas.report().charts>MAX_CHARTS {
                    return Err("native moving landmark cache chart budget exceeded".into());
                }
                self.atlases.insert(index,atlas);
            }
            self.atlases[&index].position(time,c)
        })?);
        Ok(frame)
    }
}
