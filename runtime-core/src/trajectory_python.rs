//! Thin training projection of the same continuous-time trajectory executor.

use crate::trajectory::{Jet, TrajectoryExecutor, TrajectoryScore, TRAJECTORY_VERSION};
use crate::trajectory_io::{decode_score, jet_values, position_pair};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass]
pub struct C3TrajectoryScore(TrajectoryScore);

#[pymethods]
impl C3TrajectoryScore {
    #[new]
    fn new(json: &str) -> PyResult<Self> {
        decode_score(json).map(Self).map_err(PyValueError::new_err)
    }

    fn sample(&self, time: f64) -> PyResult<Vec<f64>> {
        self.0
            .sample(time)
            .map(|j| jet_values(j).to_vec())
            .map_err(PyValueError::new_err)
    }

    fn version(&self) -> &'static str {
        TRAJECTORY_VERSION
    }
}

#[pyclass]
pub struct C3TrajectoryExecutor(TrajectoryExecutor);

#[pymethods]
impl C3TrajectoryExecutor {
    #[new]
    fn new(time: f64, position: Vec<f64>) -> PyResult<Self> {
        let position = position_pair(&position).map_err(PyValueError::new_err)?;
        TrajectoryExecutor::new(time, Jet::at_rest(position))
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn advance(&mut self, time: f64) -> PyResult<Vec<f64>> {
        self.0
            .advance(time)
            .map(|j| jet_values(j).to_vec())
            .map_err(PyValueError::new_err)
    }

    fn retarget(&mut self, time: f64, target: Vec<f64>, duration: f64) -> PyResult<Vec<f64>> {
        let target = position_pair(&target).map_err(PyValueError::new_err)?;
        self.0
            .retarget(time, target, duration)
            .map(|j| jet_values(j).to_vec())
            .map_err(PyValueError::new_err)
    }

    fn state(&self) -> Vec<f64> {
        jet_values(self.0.state()).to_vec()
    }

    fn time(&self) -> f64 {
        self.0.time()
    }

    fn end_time(&self) -> Option<f64> {
        self.0.end_time()
    }

    fn version(&self) -> &'static str {
        TRAJECTORY_VERSION
    }
}


#[pyclass]
pub struct C3PerformanceScore(crate::performance::PerformanceScore);

#[pymethods]
impl C3PerformanceScore {
    #[new]
    fn new(json: &str) -> PyResult<Self> {
        crate::performance::decode_performance(json).map(Self).map_err(PyValueError::new_err)
    }
    fn sample(&self,time:f64) -> PyResult<Vec<f64>> {
        self.0.sample(time).map(|j| j.to_vec()).map_err(PyValueError::new_err)
    }
    fn render_values(&self,time:f64) -> PyResult<Vec<f64>> {
        self.0.render_values(time).map(|j| j.to_vec()).map_err(PyValueError::new_err)
    }
    fn version(&self) -> &'static str {
        crate::performance::PERFORMANCE_VERSION
    }
}


#[pyclass]
pub struct C3PerformanceExecutor(crate::performance::PerformanceExecutor);
#[pymethods]
impl C3PerformanceExecutor {
    #[new]
    fn new(time:f64,position:Vec<f64>)->PyResult<Self>{
        let position=crate::performance::position_values(&position).map_err(PyValueError::new_err)?;
        crate::performance::PerformanceExecutor::new(time,position).map(Self).map_err(PyValueError::new_err)
    }
    fn advance(&mut self,time:f64)->PyResult<Vec<f64>>{
        self.0.advance(time).map(|j|j.to_vec()).map_err(PyValueError::new_err)
    }
    fn retarget(&mut self,time:f64,target:Vec<f64>,duration:f64)->PyResult<Vec<f64>>{
        let target=crate::performance::position_values(&target).map_err(PyValueError::new_err)?;
        self.0.retarget(time,target,duration).map(|j|j.to_vec()).map_err(PyValueError::new_err)
    }
    fn state(&self)->Vec<f64>{self.0.state().to_vec()}
    fn time(&self)->f64{self.0.time()}
    fn render_values(&self)->PyResult<Vec<f64>>{
        self.0.render_values().map(|j|j.to_vec()).map_err(PyValueError::new_err)
    }
    fn version(&self)->&'static str{crate::performance::PERFORMANCE_VERSION}
}
