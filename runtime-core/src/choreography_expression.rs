//! Bounded, serializable analytic expressions on the song-seconds clock.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Expression {
    Constant { value: f64 },
    Time,
    Add { left: Box<Expression>, right: Box<Expression> },
    Subtract { left: Box<Expression>, right: Box<Expression> },
    Multiply { left: Box<Expression>, right: Box<Expression> },
    Divide { left: Box<Expression>, right: Box<Expression> },
    Power { left: Box<Expression>, right: Box<Expression> },
    Clamp { input: Box<Expression>, min: f64, max: f64 },
    Quintic { input: Box<Expression> },
    Septic { input: Box<Expression> },
    Piecewise { cases: Vec<Case>, otherwise: Box<Expression> },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Case { pub start_seconds: f64, pub end_seconds: f64, pub value: Expression }

impl Expression {
    pub fn validate(&self) -> Result<(), String> {
        fn visit(e: &Expression, depth: usize, nodes: &mut usize) -> Result<(), String> {
            *nodes += 1;
            if depth > 32 || *nodes > 1024 { return Err("expression complexity limit exceeded".into()); }
            match e {
                Expression::Constant { value } if !value.is_finite() => return Err("nonfinite expression constant".into()),
                Expression::Add { left, right } | Expression::Subtract { left, right } | Expression::Multiply { left, right } | Expression::Divide { left, right } | Expression::Power { left, right } => { visit(left, depth + 1, nodes)?; visit(right, depth + 1, nodes)?; },
                Expression::Clamp { input, min, max } => { if !min.is_finite() || !max.is_finite() || min > max { return Err("invalid clamp bounds".into()); } visit(input, depth + 1, nodes)?; },
                Expression::Quintic { input } | Expression::Septic { input } => visit(input, depth + 1, nodes)?,
                Expression::Piecewise { cases, otherwise } => {
                    let mut last = 0.0;
                    for c in cases { if !c.start_seconds.is_finite() || !c.end_seconds.is_finite() || c.start_seconds < last || c.start_seconds >= c.end_seconds { return Err("invalid piecewise interval".into()); } last = c.end_seconds; visit(&c.value, depth + 1, nodes)?; }
                    visit(otherwise, depth + 1, nodes)?;
                },
                _ => (),
            }
            Ok(())
        }
        visit(self, 0, &mut 0)
    }
    pub fn evaluate(&self, time: f64) -> Result<f64, String> {
        if !time.is_finite() || time < 0.0 { return Err("invalid song clock".into()); }
        fn eval(e: &Expression, t: f64) -> Result<f64, String> {
            let v = match e {
                Expression::Constant { value } => *value, Expression::Time => t,
                Expression::Add { left, right } => eval(left,t)? + eval(right,t)?,
                Expression::Subtract { left, right } => eval(left,t)? - eval(right,t)?,
                Expression::Multiply { left, right } => eval(left,t)? * eval(right,t)?,
                Expression::Divide { left, right } => { let d=eval(right,t)?; if d == 0.0 { return Err("division by zero".into()); } eval(left,t)? / d },
                Expression::Power { left, right } => eval(left,t)?.powf(eval(right,t)?),
                Expression::Clamp { input, min, max } => eval(input,t)?.clamp(*min,*max),
                Expression::Quintic { input } => { let u=eval(input,t)?.clamp(0.0,1.0); u*u*u*(10.0+u*(-15.0+6.0*u)) },
                Expression::Septic { input } => { let u=eval(input,t)?.clamp(0.0,1.0); u.powi(4)*(35.0+u*(-84.0+u*(70.0-20.0*u))) },
                Expression::Piecewise { cases, otherwise } => eval(cases.iter().find(|c| t >= c.start_seconds && t < c.end_seconds).map(|c| &c.value).unwrap_or(otherwise),t)?,
            };
            if v.is_finite() { Ok(v) } else { Err("nonfinite expression result".into()) }
        }
        self.validate()?; eval(self,time)
    }
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn validates_and_evaluates_piecewise_without_masking_errors() {
        let e=Expression::Piecewise { cases:vec![Case{start_seconds:1.0,end_seconds:2.0,value:Expression::Quintic{input:Box::new(Expression::Time)}}],otherwise:Box::new(Expression::Constant{value:3.0}) };
        let restored:Expression=serde_json::from_str(&serde_json::to_string(&e).unwrap()).unwrap();
        assert_eq!(restored,e); assert_eq!(e.evaluate(1.0).unwrap(),1.0); assert_eq!(e.evaluate(2.0).unwrap(),3.0);
        let bad=Expression::Divide{left:Box::new(Expression::Time),right:Box::new(Expression::Constant{value:0.0})}; assert!(bad.evaluate(1.0).is_err());
        let bad=Expression::Constant{value:f64::NAN}; assert!(bad.validate().is_err());
        let overflow=Expression::Power{left:Box::new(Expression::Constant{value:1e300}),right:Box::new(Expression::Constant{value:2.0})}; assert!(overflow.evaluate(0.0).is_err());
        let mut deep=Expression::Time; for _ in 0..33 { deep=Expression::Quintic{input:Box::new(deep)}; } assert!(deep.validate().is_err());
        let overlaps=Expression::Piecewise{cases:vec![Case{start_seconds:1.0,end_seconds:3.0,value:Expression::Time},Case{start_seconds:2.0,end_seconds:4.0,value:Expression::Time}],otherwise:Box::new(Expression::Time)}; assert!(overlaps.validate().is_err());
    }
}
