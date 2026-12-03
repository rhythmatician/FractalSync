//! Experimental forward continuation from an explicitly bound branch cache.
//!
//! A cache built from the recorded shot required offline future information.
//! Guards detect some unsafe numerical cases; they do not prove branch or
//! perceptual correctness. This module is not connected to live preview.
use num_complex::Complex64 as C;

#[derive(Clone,Copy,Debug)]
pub struct ContinuationLimits {
    pub minimum_radicand:f64,
    pub minimum_choice_margin:f64,
    pub maximum_seed_step:f64,
    pub maximum_initial_residual:f64,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum ContinuationError {
    NonFinite, InvalidLimits, SeedMismatch, InvalidInitialState,
    StepTooLarge, BranchPoint, AmbiguousChoice,
}
#[derive(Clone,Copy,Debug)]
pub struct ContinuationSample {
    pub position:C,
    pub minimum_radicand:f64,
    /// Smallest difference in distances to the two possible roots. This is
    /// only a numerical choice margin, not visual confidence.
    pub minimum_choice_margin:f64,
}
#[derive(Clone,Debug)]
pub struct SeededInverseBranch {
    cache_seed:C,
    cache_levels:Vec<C>,
    previous_seed:C,
    levels:Vec<C>,
    limits:ContinuationLimits,
}
fn finite(z:C)->bool { z.re.is_finite() && z.im.is_finite() }
impl SeededInverseBranch {
    /// Exact seed equality is deliberate: a nearby seed is not proof that a
    /// cached 250-level branch state is the intended one.
    pub fn new(cache_seed:C,actual_seed:C,levels:Vec<C>,limits:ContinuationLimits)->Result<Self,ContinuationError> {
        if !finite(cache_seed)||!finite(actual_seed)||levels.iter().any(|&v|!finite(v)) { return Err(ContinuationError::NonFinite); }
        if !limits.minimum_radicand.is_finite()||limits.minimum_radicand<0.
            ||!limits.minimum_choice_margin.is_finite()||limits.minimum_choice_margin<0.
            ||!limits.maximum_seed_step.is_finite()||limits.maximum_seed_step<=0.
            ||!limits.maximum_initial_residual.is_finite()||limits.maximum_initial_residual<0. { return Err(ContinuationError::InvalidLimits); }
        if actual_seed!=cache_seed { return Err(ContinuationError::SeedMismatch); }
        if levels.is_empty() || (levels[0]*levels[0]+cache_seed-levels[0]).norm()>limits.maximum_initial_residual {
            return Err(ContinuationError::InvalidInitialState);
        }
        if levels.windows(2).any(|w|(w[1]*w[1]+cache_seed-w[0]).norm()>limits.maximum_initial_residual) {
            return Err(ContinuationError::InvalidInitialState);
        }
        Ok(Self { cache_seed,cache_levels:levels.clone(),previous_seed:cache_seed,levels,limits })
    }
    /// Restore the exact cache after a seek or rebinding; another seed needs
    /// another validated cache or a replay from this one.
    pub fn reset(&mut self,seed:C)->Result<(),ContinuationError> {
        if !finite(seed) { return Err(ContinuationError::NonFinite); }
        if seed!=self.cache_seed { return Err(ContinuationError::SeedMismatch); }
        self.levels.clone_from(&self.cache_levels);
        self.previous_seed=self.cache_seed;
        Ok(())
    }
    /// Atomic update: on any error, previous branch state is retained.
    pub fn advance(&mut self,seed:C)->Result<ContinuationSample,ContinuationError> {
        if !finite(seed) { return Err(ContinuationError::NonFinite); }
        if (seed-self.previous_seed).norm()>self.limits.maximum_seed_step { return Err(ContinuationError::StepTooLarge); }
        let d=C::new(1.,0.)-4.*seed;
        let mut minimum=d.norm();
        if !minimum.is_finite() { return Err(ContinuationError::NonFinite); }
        if minimum<=self.limits.minimum_radicand { return Err(ContinuationError::BranchPoint); }
        let r=d.sqrt();
        let alternatives=[(C::new(1.,0.)+r)*0.5,(C::new(1.,0.)-r)*0.5];
        let mut next=Vec::with_capacity(self.levels.len());
        let mut margin=f64::INFINITY;
        let choose=|a:C,b:C,previous:C,margin:&mut f64|->Result<C,ContinuationError> {
            let da=(a-previous).norm(); let db=(b-previous).norm();
            if !da.is_finite()||!db.is_finite() { return Err(ContinuationError::NonFinite); }
            let gap=(da-db).abs(); *margin=margin.min(gap);
            if gap<=self.limits.minimum_choice_margin { return Err(ContinuationError::AmbiguousChoice); }
            Ok(if da<db {a} else {b})
        };
        let mut point=choose(alternatives[0],alternatives[1],self.levels[0],&mut margin)?;
        next.push(point);
        for previous in self.levels.iter().skip(1) {
            let d=point-seed;
            let magnitude=d.norm();
            if !magnitude.is_finite() { return Err(ContinuationError::NonFinite); }
            minimum=minimum.min(magnitude);
            if magnitude<=self.limits.minimum_radicand { return Err(ContinuationError::BranchPoint); }
            let root=d.sqrt();
            point=choose(root,-root,*previous,&mut margin)?;
            next.push(point);
        }
        self.levels=next;
        self.previous_seed=seed;
        Ok(ContinuationSample {position:point,minimum_radicand:minimum,minimum_choice_margin:margin})
    }
}
