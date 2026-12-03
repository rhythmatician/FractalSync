//! Thin browser projection of the Rust continuous-time execution contract.

use runtime_core::trajectory::{Jet, TrajectoryExecutor, TrajectoryScore, TRAJECTORY_VERSION};
use runtime_core::trajectory_io::{decode_score, jet_values, position_pair};
use wasm_bindgen::prelude::*;

fn error(message: &str) -> JsValue {
    JsValue::from_str(message)
}

#[wasm_bindgen]
pub struct C3TrajectoryScore(TrajectoryScore);

#[wasm_bindgen]
impl C3TrajectoryScore {
    #[wasm_bindgen(constructor)]
    pub fn new(json: &str) -> Result<C3TrajectoryScore, JsValue> {
        decode_score(json).map(Self).map_err(|e| error(&e))
    }

    pub fn sample(&self, time: f64) -> Result<Vec<f64>, JsValue> {
        self.0
            .sample(time)
            .map(|j| jet_values(j).to_vec())
            .map_err(error)
    }

    pub fn version(&self) -> String {
        TRAJECTORY_VERSION.to_owned()
    }
}

#[wasm_bindgen]
pub struct C3TrajectoryExecutor(TrajectoryExecutor);

#[wasm_bindgen]
impl C3TrajectoryExecutor {
    #[wasm_bindgen(constructor)]
    pub fn new(time: f64, position: &[f64]) -> Result<C3TrajectoryExecutor, JsValue> {
        let position = position_pair(position).map_err(error)?;
        TrajectoryExecutor::new(time, Jet::at_rest(position))
            .map(Self)
            .map_err(error)
    }

    pub fn advance(&mut self, time: f64) -> Result<Vec<f64>, JsValue> {
        self.0
            .advance(time)
            .map(|j| jet_values(j).to_vec())
            .map_err(error)
    }

    pub fn retarget(
        &mut self,
        time: f64,
        target: &[f64],
        duration: f64,
    ) -> Result<Vec<f64>, JsValue> {
        let target = position_pair(target).map_err(error)?;
        self.0
            .retarget(time, target, duration)
            .map(|j| jet_values(j).to_vec())
            .map_err(error)
    }

    pub fn state(&self) -> Vec<f64> {
        jet_values(self.0.state()).to_vec()
    }

    pub fn time(&self) -> f64 {
        self.0.time()
    }

    #[wasm_bindgen(js_name = endTime)]
    pub fn end_time(&self) -> Option<f64> {
        self.0.end_time()
    }

    pub fn version(&self) -> String {
        TRAJECTORY_VERSION.to_owned()
    }
}


// Full-presentation audition uses a separate version and output layout.
#[wasm_bindgen]
pub struct C3PerformanceScore(runtime_core::performance::PerformanceScore);

#[wasm_bindgen]
impl C3PerformanceScore {
    #[wasm_bindgen(constructor)]
    pub fn new(json: &str) -> Result<C3PerformanceScore, JsValue> {
        runtime_core::performance::decode_performance(json).map(Self).map_err(|e| error(&e))
    }
    pub fn sample(&self,time:f64) -> Result<Vec<f64>,JsValue> {
        self.0.sample(time).map(|j| j.to_vec()).map_err(error)
    }
    #[wasm_bindgen(js_name = renderValues)]
    pub fn render_values(&self,time:f64) -> Result<Vec<f64>,JsValue> {
        self.0.render_values(time).map(|j| j.to_vec()).map_err(error)
    }
    pub fn version(&self) -> String {
        runtime_core::performance::PERFORMANCE_VERSION.to_owned()
    }
}


#[wasm_bindgen]
pub struct C3PerformanceExecutor(runtime_core::performance::PerformanceExecutor);
#[wasm_bindgen]
impl C3PerformanceExecutor {
    #[wasm_bindgen(constructor)]
    pub fn new(time:f64,position:&[f64])->Result<C3PerformanceExecutor,JsValue>{
        let position=runtime_core::performance::position_values(position).map_err(error)?;
        runtime_core::performance::PerformanceExecutor::new(time,position).map(Self).map_err(error)
    }
    pub fn advance(&mut self,time:f64)->Result<Vec<f64>,JsValue>{
        self.0.advance(time).map(|j|j.to_vec()).map_err(error)
    }
    pub fn retarget(&mut self,time:f64,target:&[f64],duration:f64)->Result<Vec<f64>,JsValue>{
        let target=runtime_core::performance::position_values(target).map_err(error)?;
        self.0.retarget(time,target,duration).map(|j|j.to_vec()).map_err(error)
    }
    pub fn state(&self)->Vec<f64>{self.0.state().to_vec()}
    pub fn time(&self)->f64{self.0.time()}
    #[wasm_bindgen(js_name=renderValues)]
    pub fn render_values(&self)->Result<Vec<f64>,JsValue>{
        self.0.render_values().map(|j|j.to_vec()).map_err(error)
    }
    pub fn version(&self)->String{runtime_core::performance::PERFORMANCE_VERSION.to_owned()}
}
