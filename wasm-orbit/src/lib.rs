//! Orbit synthesizer for Julia set parameter generation
//! 
//! WebAssembly bindings to runtime_core for browser use.

use wasm_bindgen::prelude::*;

#[cfg(feature = "experimental-analytic-band")]
mod analytic_band;
#[cfg(feature = "experimental-analytic-band")]
mod analytic_bank;

/// Human presentation hue addition at actual playback time.
#[wasm_bindgen]
pub fn rehearsal_human_hue(time: f64, blue: f64, orange: f64) -> Result<f64, JsValue> {
    runtime_core::choreography_human_hue::human_hue_addition(time, blue, orange).map_err(JsValue::from_str)
}

/// Returns the original transfer tables at actual playback time; cue selection stays in the page.
#[wasm_bindgen]
pub fn rehearsal_verse_palette(verse: u8, time: f64, timing: Vec<f64>) -> Result<Vec<f64>, JsValue> {
    use runtime_core::choreography_verse_palette::{verse_palette_tables, Source, Verse};
    use std::sync::OnceLock;
    static SOURCE: OnceLock<Source> = OnceLock::new();
    let source = SOURCE.get_or_init(|| serde_json::from_str(include_str!("../../docs/research/lateralus/verse-palette-source.json")).expect("checked-in verse palette source"));
    let verse = match verse { 1 => Verse::One, 2 => Verse::Two, _ => return Err(JsValue::from_str("Invalid verse")) };
    let timing: [f64; 5] = timing.try_into().map_err(|_| JsValue::from_str("Expected five transition times"))?;
    verse_palette_tables(source, verse, time, Some(timing)).map(|table| table.into_iter().flatten().collect()).map_err(JsValue::from_str)
}

/// Copy a keyed RGBA frame back to JS; rendering and snapshot storage stay in the browser.
#[wasm_bindgen]
pub fn rehearsal_echo_key_rgba(mut pixels: Vec<u8>) -> Result<Vec<u8>, JsValue> {
    if runtime_core::choreography_video_echo::rehearsal_echo_key_rgba(&mut pixels) {
        Ok(pixels)
    } else {
        Err(JsValue::from_str("RGBA buffer length must be divisible by four"))
    }
}

#[wasm_bindgen]
pub fn rehearsal_echo_tap(skipped_buckets: u32) -> Vec<f64> {
    runtime_core::choreography_video_echo::rehearsal_echo_tap(skipped_buckets)
        .map(|tap| vec![tap.scale, tap.opacity])
        .unwrap_or_default()
}

mod trajectory;

#[wasm_bindgen]
pub struct CockpitRope(runtime_core::cockpit_rope::CockpitRope);

#[wasm_bindgen]
impl CockpitRope {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self(Default::default())
    }

    pub fn step_analog(&mut self, x: f64, y: f64, rho: f64, aim_x: f64, aim_y: f64, grip: f64, reel_rate: f64, dt: f64) -> Vec<f64> {
        self.0.step_analog([x, y], rho, [aim_x, aim_y], grip, reel_rate, dt).to_vec()
    }

    pub fn state(&self) -> Vec<f64> {
        self.0.state().to_vec()
    }

    pub fn reset(&mut self) {
        self.0 = Default::default();
    }

    pub fn rider_space_points(&self, x: f64, y: f64, z: f64) -> Vec<f64> {
        self.0.rider_space_points([x, y], z).to_vec()
    }

    pub fn positions(&self) -> Vec<f64> {
        self.0.positions().to_vec()
    }

    pub fn step(&mut self, x: f64, y: f64, rho: f64, aim_x: f64, aim_y: f64, held: bool, reel: bool, dt: f64) -> Vec<f64> {
        self.0.step([x, y], rho, [aim_x, aim_y], held, reel, dt).to_vec()
    }
}

#[cfg(feature = "experimental-operational-field")]
mod operational_engine;
use js_sys::Array;
use serde::Serialize;
use num_complex::Complex64 as RustComplex;

#[wasm_bindgen(js_name = "juliaCameraSpan")]
pub fn julia_camera_span() -> f64 { runtime_core::julia_camera::SPAN }

#[wasm_bindgen(js_name = "juliaLandmarkReference")]
pub fn julia_landmark_reference() -> Result<Vec<f64>, JsValue> {
    let tracker = runtime_core::julia_landmark::Tracker::new()
        .map_err(|e| JsValue::from_str(&format!("{e:?}")))?;
    let c = tracker.frame().parameter;
    Ok(vec![c.re, c.im])
}

/// Reconstruct a Julia camera at a recorded tick; commands belong to the recording.
#[wasm_bindgen(js_name = "juliaCameraReplay")]
pub fn julia_camera_replay(ticks_json: &str, width: u32, height: u32) -> Result<Vec<f64>, JsValue> {
    let ticks: Vec<runtime_core::julia_camera::ReplayTick> = serde_json::from_str(ticks_json)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let frames = runtime_core::julia_camera::replay(&ticks, width.min(height))
        .map_err(|e| JsValue::from_str(&format!("{e:?}")))?;
    let s = frames.last().ok_or_else(|| JsValue::from_str("No camera ticks"))?;
    let (anchor, error, confidence) = match (s.anchor, s.tracking) {
        (Some(anchor), Some((error, runtime_core::julia_landmark::Confidence::NumericalEstimate))) => (anchor, error, 1.0),
        _ => (RustComplex::new(f64::NAN, f64::NAN), f64::NAN, 0.0),
    };
    let pixel = runtime_core::julia_camera::landmark_pixel(s, width, height);
    Ok(vec![s.parameter.re, s.parameter.im, s.center.re, s.center.im, s.zoom, s.rotation,
        anchor.re, anchor.im, error, pixel[0], pixel[1], confidence])
}
use runtime_core::controller::{
    OrbitState as RustOrbitState,
    PlayerState as RustPlayerState,
    OrbitController as RustOrbitController,
    ResidualParams as RustResidualParams,
    synthesize as rust_synthesize,
    DEFAULT_K_RESIDUALS,
    DEFAULT_RESIDUAL_CAP,
    DEFAULT_RESIDUAL_OMEGA_SCALE,
    CONTROLLER_VERSION,
    DEFAULT_BASE_OMEGA,
    DEFAULT_ORBIT_SEED,
    SAMPLE_RATE,
    HOP_LENGTH,
    N_FFT,
    WINDOW_FRAMES,
};
use runtime_core::features::{FEATURE_VERSION, NORM_EPS};
use runtime_core::features::FeatureExtractor as RustFeatureExtractor;

fn model_io_json<T: Serialize>(value: &T) -> Result<String, JsValue> {
    serde_json::to_string(value).map_err(|error| JsValue::from_str(&error.to_string()))
}

#[wasm_bindgen]
pub struct GesturePhysics(runtime_core::two_source_gesture::GestureTracker);

#[wasm_bindgen]
pub struct GestureCycles(
    runtime_core::two_source_gesture::PassageCycles,
    runtime_core::timebase::AnalysisTimebase,
);

#[wasm_bindgen]
impl GestureCycles {
    #[wasm_bindgen(constructor)]
    pub fn new() -> GestureCycles {
        GestureCycles(Default::default(), runtime_core::timebase::AnalysisTimebase::new())
    }

    pub fn bind(&mut self, role: usize, id: Option<u32>) -> Result<(), JsValue> {
        self.0.bind(role, id.map(u64::from)).map_err(|error| JsValue::from_str(&error))
    }

    pub fn advance(&mut self, seconds: f64) -> Result<String, JsValue> {
        let frame = self.0.advance(seconds).map_err(|error| JsValue::from_str(&error))?;
        model_io_json(&frame)
    }

    pub fn ingest(&mut self, samples: &[f32], rate: usize, start: u32) -> Result<(), JsValue> {
        for tick in self.1.ingest(samples, rate, u64::from(start))
            .map_err(|error| JsValue::from_str(&error.to_string()))? {
            self.0.observe_tick(&tick).map_err(|error| JsValue::from_str(&error))?;
        }
        Ok(())
    }

    #[wasm_bindgen(js_name = frameAt)]
    pub fn frame_at(&self, seconds: f64) -> Result<String, JsValue> {
        model_io_json(&self.0.frame_at(seconds))
    }
}

#[wasm_bindgen(js_name = "patchbayTutorialCommandJson")]
pub fn patchbay_tutorial_command_json(
    x: f64, y: f64, scale_phase: f64, turn_phase: f64,
    scale_gain: f64, turn_gain: f64, max_speed: f64,
) -> Result<String, JsValue> {
    model_io_json(&runtime_core::patchbay_tutorial::location_command(
        RustComplex::new(x, y), [scale_phase, turn_phase], [scale_gain, turn_gain], max_speed,
    ))
}

#[wasm_bindgen(js_name = "patchbayTutorialStepJson")]
pub fn patchbay_tutorial_step_json(
    x: f64, y: f64, phases: &[f64], gains: &[f64], max_speed: f64, dt: f64,
) -> Result<String, JsValue> {
    let phases = phases.try_into().map_err(|_| JsValue::from_str("Expected two source phases"))?;
    let gains = gains.try_into().map_err(|_| JsValue::from_str("Expected two gains"))?;
    model_io_json(&runtime_core::patchbay_tutorial::reference_step(
        RustComplex::new(x, y), phases, gains, max_speed, dt,
    ))
}

#[wasm_bindgen(js_name = "patchbayTutorialGainWindow")]
pub fn patchbay_tutorial_gain_window(samples: &[f64]) -> Result<Vec<f32>, JsValue> {
    let (pairs, remainder) = samples.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(JsValue::from_str("Expected two phase samples per tick"));
    }
    runtime_core::patchbay_tutorial::gain_window(pairs)
        .ok_or_else(|| JsValue::from_str("Invalid patch-bay gain window"))
}
#[wasm_bindgen(js_name = "patchbayInterferenceSpan")]
pub fn patchbay_interference_span(phases: &[f64], gains: &[f64]) -> Option<f64> {
    let (pairs, tail) = phases.as_chunks::<2>();
    if !tail.is_empty() {
        return None;
    }
    runtime_core::patchbay_tutorial::interference_span(pairs, gains.try_into().ok()?)
}

#[wasm_bindgen(js_name = "patchbayPairSupport")]
pub fn patchbay_pair_support(present: &[u8]) -> Result<f32, JsValue> {
    runtime_core::patchbay_tutorial::pair_support(present)
        .ok_or_else(|| JsValue::from_str("Invalid pair support window"))
}

#[wasm_bindgen(js_name = "patchbayTutorialPhysicsStepJson")]
pub fn patchbay_tutorial_physics_step_json(
    position: &[f64], velocity: &[f64], phases: &[f64], gains: &[f64],
    max_speed: f64, dt: f64,
) -> Result<String, JsValue> {
    let pair = |values: &[f64]| -> Result<[f64; 2], JsValue> {
        values.try_into().map_err(|_| JsValue::from_str("Expected a pair"))
    };
    let [x, y] = pair(position)?;
    let step = runtime_core::patchbay_tutorial::physics_step(
        RustComplex::new(x, y), pair(velocity)?, pair(phases)?, pair(gains)?, max_speed, dt,
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&step)
}
#[wasm_bindgen(js_name = "patchbayTutorialRotatingPhysicsStepJson")]
pub fn patchbay_tutorial_rotating_physics_step_json(
    position: &[f64], velocity: &[f64], vectors: &[f64], gains: &[f64],
    max_speed: f64, dt: f64,
) -> Result<String, JsValue> {
    let pair = |values: &[f64]| -> Result<[f64; 2], JsValue> {
        values.try_into().map_err(|_| JsValue::from_str("Expected a pair"))
    };
    let [x, y] = pair(position)?;
    let [ax, ay, bx, by] = <[f64; 4]>::try_from(vectors)
        .map_err(|_| JsValue::from_str("Expected two phase vectors"))?;
    let step = runtime_core::patchbay_tutorial::rotating_physics_step(
        RustComplex::new(x, y), pair(velocity)?, [[ax, ay], [bx, by]], pair(gains)?, max_speed, dt,
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&step)
}

#[wasm_bindgen(js_name = "patchbayTutorialRotatingTransitionExcursion")]
pub fn patchbay_tutorial_rotating_transition_excursion(
    position: &[f64],
    velocity: &[f64],
    vectors: &[f64],
    ceiling: f64,
    dt: f64,
) -> Result<Option<f64>, JsValue> {
    let pair = |values: &[f64]| -> Result<[f64; 2], JsValue> {
        values.try_into().map_err(|_| JsValue::from_str("Expected a pair"))
    };
    let [x, y] = pair(position)?;
    let [ax, ay, bx, by] = <[f64; 4]>::try_from(vectors)
        .map_err(|_| JsValue::from_str("Expected two phase vectors"))?;
    runtime_core::patchbay_tutorial::rotating_transition_excursion(
        RustComplex::new(x, y), pair(velocity)?, [[ax, ay], [bx, by]], ceiling, dt,
    ).map_err(|error| JsValue::from_str(&error))
}

#[wasm_bindgen(js_name = "patchbayTutorialGestureHeadroomJson")]
pub fn patchbay_tutorial_gesture_headroom_json(
    position: &[f64], velocity: &[f64], rates: &[f64], excursion: f64, dt: f64,
) -> Result<String, JsValue> {
    let [x, y] = position.try_into().map_err(|_| JsValue::from_str("Expected a position pair"))?;
    let velocity = velocity.try_into().map_err(|_| JsValue::from_str("Expected a velocity pair"))?;
    let chunks = rates.chunks_exact(2);
    if rates.len() > 256 || !chunks.remainder().is_empty() {
        return Err(JsValue::from_str("Expected up to 128 scale and turn pairs"));
    }
    let requested: Vec<_> = chunks.map(|pair| [pair[0], pair[1]]).collect();
    let outcome = runtime_core::patchbay_tutorial::gesture_headroom(
        RustComplex::new(x, y), velocity, &requested, excursion, 0.15, dt,
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&outcome)
}

#[wasm_bindgen(js_name = "patchbayShapeHeadroomChoiceJson")]
pub fn patchbay_shape_headroom_choice_json(
    position: &[f64],
    velocity: &[f64],
    rates: &[f64],
    ticks: usize,
    excursion: f64,
    dt: f64,
) -> Result<String, JsValue> {
    let [x, y] = position.try_into().map_err(|_| JsValue::from_str("Expected a position pair"))?;
    let velocity = velocity.try_into().map_err(|_| JsValue::from_str("Expected a velocity pair"))?;
    if ticks == 0 || ticks > 128 || rates.is_empty() || rates.len() % (2 * ticks) != 0 {
        return Err(JsValue::from_str("Expected equal shape forecasts with up to 128 ticks"));
    }
    let pairs: Vec<_> = rates.chunks_exact(2).map(|pair| [pair[0], pair[1]]).collect();
    let forecasts: Vec<_> = pairs.chunks_exact(ticks).collect();
    let result = runtime_core::patchbay_tutorial::shape_headroom_choice(
        RustComplex::new(x, y), velocity, &forecasts, excursion, dt,
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&result)
}

#[wasm_bindgen(js_name = "patchbayGainBalanceChoiceJson")]
pub fn patchbay_gain_balance_choice_json(
    position: &[f64], velocity: &[f64], rates: &[f64], excursion: f64, dt: f64,
) -> Result<String, JsValue> {
    let [x, y] = position.try_into().map_err(|_| JsValue::from_str("Expected a position pair"))?;
    let velocity = velocity.try_into().map_err(|_| JsValue::from_str("Expected a velocity pair"))?;
    if rates.is_empty() || rates.len() > 128 * 4 || rates.len() % 4 != 0 {
        return Err(JsValue::from_str("Expected up to 128 pairs of solo forecast vectors"));
    }
    let rates: Vec<_> = rates.chunks_exact(4).map(|row| [[row[0], row[1]], [row[2], row[3]]]).collect();
    let result = runtime_core::patchbay_tutorial::gain_balance_choice(
        RustComplex::new(x, y), velocity, &rates, excursion, dt,
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&result)
}

#[wasm_bindgen(js_name = "patchbayShapeTrajectoryFeatures")]
pub fn patchbay_shape_trajectory_features(
    position: &[f64],
    velocity: &[f64],
    rates: &[f64],
    excursion: f64,
    dt: f64,
) -> Result<Vec<f64>, JsValue> {
    let [x, y] = position.try_into().map_err(|_| JsValue::from_str("Expected a position pair"))?;
    let velocity = velocity.try_into().map_err(|_| JsValue::from_str("Expected a velocity pair"))?;
    if rates.is_empty() || rates.len() > 128 * 6 || rates.len() % 6 != 0 {
        return Err(JsValue::from_str("Expected up to 128 triples of forecast pairs"));
    }
    let rates: Vec<_> = rates.chunks_exact(6).map(|row| {
        [[row[0], row[1]], [row[2], row[3]], [row[4], row[5]]]
    }).collect();
    runtime_core::patchbay_tutorial::shape_trajectory_features(
        RustComplex::new(x, y), velocity, &rates, excursion, dt,
    ).map(|features| features.to_vec()).map_err(|error| JsValue::from_str(&error))
}

#[wasm_bindgen(js_name = "patchbayDirectionalGestureLimits")]
pub fn patchbay_directional_gesture_limits(
    position: &[f64], velocity: &[f64], magnitude: f64, excursion: f64, ticks: usize, dt: f64,
) -> Result<usize, JsValue> {
    let [x, y] = position.try_into().map_err(|_| JsValue::from_str("Expected a position pair"))?;
    let velocity = velocity.try_into().map_err(|_| JsValue::from_str("Expected a velocity pair"))?;
    runtime_core::patchbay_tutorial::directional_gesture_limits(
        RustComplex::new(x, y), velocity, magnitude, excursion, ticks, dt,
    ).map_err(|error| JsValue::from_str(&error))
}

#[wasm_bindgen(js_name = "patchbayArticulationRankObservations")]
pub fn patchbay_articulation_rank_observations(
    position: &[f64], velocity: &[f64], rates: &[f64], onset: &[f64],
    excursion: f64, dt: f64,
) -> Result<Vec<f32>, JsValue> {
    let [x, y] = position.try_into().map_err(|_| JsValue::from_str("Expected a position pair"))?;
    let velocity = velocity.try_into().map_err(|_| JsValue::from_str("Expected a velocity pair"))?;
    if onset.len() > 16 || rates.len() != onset.len() * 10 {
        return Err(JsValue::from_str("Expected five scale and turn pairs per onset"));
    }
    let history: Vec<_> = rates.chunks_exact(10).map(|tick| {
        std::array::from_fn(|candidate| [tick[2 * candidate], tick[2 * candidate + 1]])
    }).collect();
    let result = runtime_core::patchbay_tutorial::articulation_rank_observations(
        RustComplex::new(x, y), velocity, &history, onset, excursion, dt,
    ).map_err(|error| JsValue::from_str(&error))?;
    Ok(result.concat())
}

#[wasm_bindgen(js_name = "patchbayTutorialWaypointStepJson")]
pub fn patchbay_tutorial_waypoint_step_json(
    position: &[f64], velocity: &[f64], waypoint: &[f64], max_speed: f64, dt: f64,
) -> Result<String, JsValue> {
    let pair = |values: &[f64]| -> Result<[f64; 2], JsValue> {
        values.try_into().map_err(|_| JsValue::from_str("Expected a pair"))
    };
    let [x, y] = pair(position)?;
    let [tx, ty] = pair(waypoint)?;
    let step = runtime_core::patchbay_tutorial::waypoint_physics_step(
        RustComplex::new(x, y), pair(velocity)?, RustComplex::new(tx, ty), max_speed, dt,
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&step.map(|physics| {
        let [x, y] = physics.end;
        let [vx, vy] = physics.velocity;
        let arrived = (x - tx).hypot(y - ty) < 1e-7 && vx.hypot(vy) < 1e-6;
        serde_json::json!({"end": physics.end, "velocity": physics.velocity,
            "command": physics.command, "throttle": physics.throttle, "arrived": arrived})
    }))
}

#[wasm_bindgen(js_name = "patchbayWaypointReachable")]
pub fn patchbay_waypoint_reachable(position: &[f64], velocity: &[f64], waypoint: &[f64]) -> bool {
    let ([x, y], [vx, vy], [re, im]) = (position, velocity, waypoint) else {
        return false;
    };
    runtime_core::patchbay_tutorial::audio_waypoint_reachable(
        RustComplex::new(*x, *y), [*vx, *vy], RustComplex::new(*re, *im),
    )
}

#[wasm_bindgen(js_name = "patchbayJointAnchorScore")]
pub fn patchbay_joint_anchor_score(scale: f32, turn: f32) -> f32 {
    runtime_core::patchbay_tutorial::joint_anchor_score(scale, turn)
}

#[wasm_bindgen(js_name = "patchbayMeasureAnchorHeadroom")]
pub fn patchbay_measure_anchor_headroom(re: f64, im: f64, effect: usize) -> f64 {
    runtime_core::patchbay_tutorial::anchor_headroom(RustComplex::new(re, im), effect)
}

#[wasm_bindgen(js_name = "patchbayLocalAnchorCandidates")]
pub fn patchbay_local_anchor_candidates(re: f64, im: f64, spacing: Option<f64>) -> Vec<f64> {
    runtime_core::patchbay_tutorial::multiscale_anchor_candidates(RustComplex::new(re, im), spacing)
        .into_iter()
        .flat_map(|candidate| [candidate.re, candidate.im])
        .collect()
}

#[wasm_bindgen(js_name = "patchbayAnchorObservation")]
pub fn patchbay_anchor_observation(x: f64, y: f64) -> Vec<f32> {
    runtime_core::model_io::player_location_observation(
        RustComplex::new(x, y), (0.0, 0.0), &Default::default(),
    ).map(|value| value as f32).to_vec()
}

#[wasm_bindgen(js_name = "patchbayPresentationError")]
pub fn patchbay_presentation_error(current: &[f64], target: &[f64], fine_turn: Option<bool>) -> Result<Vec<f32>, JsValue> {
    let triple = |values: &[f64]| -> Result<[f64; 3], JsValue> {
        values.try_into().map_err(|_| JsValue::from_str("Expected zoom, rotation and hue"))
    };
    let error = runtime_core::patchbay_tutorial::presentation_error_with_fine_turn(triple(current)?, triple(target)?, fine_turn.unwrap_or(false))
        .ok_or_else(|| JsValue::from_str("Invalid patch-bay presentation state"))?;
    Ok(error.map(|value| value as f32).to_vec())
}

#[wasm_bindgen]
pub struct PatchbayGestureTransition(runtime_core::patchbay_tutorial::GestureTransition);

#[wasm_bindgen]
impl PatchbayGestureTransition {
    #[wasm_bindgen(constructor)]
    pub fn new(mix: f64, first_offset: f64, second_offset: f64, duration: f64) -> Result<Self, JsValue> {
        use runtime_core::patchbay_tutorial::{GestureInterpretation, GestureTransition};
        GestureTransition::new(GestureInterpretation {
            rotating_mix: mix, offsets: [first_offset, second_offset],
        }, duration).map(Self).ok_or_else(|| JsValue::from_str("Invalid patch-bay transition"))
    }

    pub fn retarget(&mut self, mix: f64, first_offset: f64, second_offset: f64) -> bool {
        self.0.retarget(runtime_core::patchbay_tutorial::GestureInterpretation {
            rotating_mix: mix, offsets: [first_offset, second_offset],
        })
    }

    pub fn advance(&mut self, dt: f64) -> Result<Vec<f64>, JsValue> {
        self.0.advance(dt).map(|view| vec![view.rotating_mix, view.offsets[0], view.offsets[1]])
            .ok_or_else(|| JsValue::from_str("Invalid patch-bay transition timestep"))
    }
}

#[wasm_bindgen]
pub struct PatchbaySourceShapeTransition(runtime_core::patchbay_tutorial::SourceShapeTransition);

#[wasm_bindgen]
impl PatchbaySourceShapeTransition {
    #[wasm_bindgen(constructor)]
    pub fn new(shape: &[f64], duration: f64) -> Result<Self, JsValue> {
        let shape = Self::pair_shapes(shape)?;
        runtime_core::patchbay_tutorial::SourceShapeTransition::new(shape, duration)
            .map(Self)
            .ok_or_else(|| JsValue::from_str("Invalid source shape transition"))
    }

    pub fn retarget(&mut self, shape: &[f64]) -> Result<bool, JsValue> {
        Ok(self.0.retarget(Self::pair_shapes(shape)?))
    }

    pub fn advance(&mut self, dt: f64) -> Result<Vec<f64>, JsValue> {
        self.0.advance(dt).map(|shape| shape.concat())
            .ok_or_else(|| JsValue::from_str("Invalid source shape transition timestep"))
    }

    fn pair_shapes(shape: &[f64]) -> Result<[[f64; 2]; 2], JsValue> {
        let [a, x, b, y] = shape.try_into()
            .map_err(|_| JsValue::from_str("Expected two aspect and orientation pairs"))?;
        Ok([[a, x], [b, y]])
    }
}

#[wasm_bindgen(js_name = "patchbayTutorialBlendedPhysicsStepJson")]
pub fn patchbay_tutorial_blended_physics_step_json(
    position: &[f64], velocity: &[f64], distinct: &[f64], vectors: &[f64],
    gains: &[f64], mix: f64, max_speed: f64, dt: f64,
) -> Result<String, JsValue> {
    let pair = |values: &[f64]| -> Result<[f64; 2], JsValue> {
        values.try_into().map_err(|_| JsValue::from_str("Expected a pair"))
    };
    let [x, y] = pair(position)?;
    let [ax, ay, bx, by] = <[f64; 4]>::try_from(vectors)
        .map_err(|_| JsValue::from_str("Expected two phase vectors"))?;
    let step = runtime_core::patchbay_tutorial::blended_physics_step(
        RustComplex::new(x, y), pair(velocity)?, pair(distinct)?, [[ax, ay], [bx, by]],
        pair(gains)?, mix, max_speed, dt,
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&step)
}

#[wasm_bindgen]
pub struct PatchbayAttackClock(runtime_core::patchbay_tutorial::AttackClock);

#[wasm_bindgen(js_name = "patchbayAttackBandEvidence")]
pub fn patchbay_attack_band_evidence(window: &[f64], first: f64, second: f64) -> Vec<f32> {
    let (rows, remainder) = window.as_chunks::<6>();
    if !remainder.is_empty() {
        return Vec::new();
    }
    runtime_core::patchbay_tutorial::attack_band_evidence(rows, [first, second])
        .map_or_else(Vec::new, |evidence| evidence.into_iter().flatten().collect())
}

#[wasm_bindgen(js_name = "patchbayRelationshipRankInput")]
pub fn patchbay_relationship_rank_input(
    confidence: &[f64], residual: f64, variance: f64, coefficients: &[u32],
    evidence: &[f32], scores: &[f32],
) -> Vec<f32> {
    let (rows, remainder) = evidence.as_chunks::<3>();
    if !remainder.is_empty() {
        return Vec::new();
    }
    match (confidence.try_into(), coefficients.try_into(), rows.try_into(), scores.try_into()) {
        (Ok(confidence), Ok(coefficients), Ok(evidence), Ok(scores)) => {
            runtime_core::patchbay_tutorial::relationship_rank_input(
                confidence, residual, variance, coefficients, evidence, scores,
            ).map_or_else(Vec::new, |(pair, input)| {
                pair.map(|index| index as f32).into_iter().chain(input).collect()
            })
        }
        _ => Vec::new(),
    }
}

#[wasm_bindgen(js_name = "patchbayRelationshipDepthProbes")]
pub fn patchbay_relationship_depth_probes(deviation: &[f64], floor: f64) -> Vec<f32> {
    deviation.try_into().ok()
        .and_then(|window| runtime_core::patchbay_tutorial::relationship_depth_probes(window, floor))
        .map_or_else(Vec::new, |probes| probes.to_vec())
}

#[wasm_bindgen]
impl PatchbayAttackClock {
    #[wasm_bindgen(constructor)]
    pub fn new(nominal_frequency: f64) -> Result<Self, JsValue> {
        runtime_core::patchbay_tutorial::AttackClock::new(nominal_frequency)
            .map(Self)
            .ok_or_else(|| JsValue::from_str("invalid nominal frequency"))
    }

    pub fn observe(&mut self, time: f64, amplitude: f64) -> Option<Box<[f64]>> {
        let (phase, frequency) = self.0.observe(time, amplitude)?;
        Some(Box::new([phase, frequency]))
    }
}

#[wasm_bindgen]
impl GesturePhysics {
    #[wasm_bindgen(constructor)]
    pub fn new(x: f64, y: f64) -> Result<GesturePhysics, JsValue> {
        runtime_core::two_source_gesture::GestureTracker::new([x, y], [0.0; 2])
            .map(GesturePhysics)
            .map_err(|error| JsValue::from_str(&error))
    }

    #[wasm_bindgen(getter, js_name = stepSeconds)]
    pub fn step_seconds(&self) -> f64 {
        runtime_core::two_source_gesture::TRACKING_STEP_SECONDS
    }

    pub fn step(&mut self, x: f64, y: f64) -> Result<String, JsValue> {
        let sample = self.0.step([x, y], self.step_seconds())
            .map_err(|error| JsValue::from_str(&error))?;
        model_io_json(&sample)
    }

    pub fn navigate(&mut self, x: f64, y: f64) -> Result<String, JsValue> {
        let sample = self.0.navigate([x, y], self.step_seconds())
            .map_err(|error| JsValue::from_str(&error))?;
        model_io_json(&sample)
    }
}

#[wasm_bindgen]
pub struct PatchbayRepriseMemory(runtime_core::patchbay_tutorial::RepriseMemory);

#[wasm_bindgen(js_name = "patchbayRepriseZoom")]
pub fn patchbay_reprise_zoom(zoom: f64, delta: f64) -> f64 {
    use runtime_core::controls::{JULIA_ZOOM_MAX, JULIA_ZOOM_MIN};
    (zoom * delta.exp()).clamp(JULIA_ZOOM_MIN, JULIA_ZOOM_MAX)
}

#[wasm_bindgen(js_name = "patchbayCameraTurnVerificationAngle")]
pub fn patchbay_camera_turn_verification_angle(angle: f64) -> f64 {
    runtime_core::patchbay_tutorial::camera_turn_verification_angle(angle)
}

#[wasm_bindgen(js_name = "patchbayCameraRgbChange")]
pub fn patchbay_camera_rgb_change(reference: &[u8], candidate: &[u8]) -> Option<f64> {
    runtime_core::patchbay_tutorial::camera_rgb_change(reference, candidate)
}

#[wasm_bindgen(js_name = "patchbayCameraAlignmentTurn")]
pub fn patchbay_camera_alignment_turn(errors: &[f32]) -> Option<f64> {
    runtime_core::patchbay_tutorial::camera_alignment_turn(errors)
}

#[wasm_bindgen(js_name = "patchbayCameraTurnAngles")]
pub fn patchbay_camera_turn_angles() -> Vec<f32> {
    runtime_core::patchbay_tutorial::CAMERA_TURN_ANGLES.to_vec()
}

#[wasm_bindgen(js_name = "patchbayCameraTurnAngle")]
pub fn patchbay_camera_turn_angle(changes: &[f32], requested: f64) -> Option<f64> {
    runtime_core::patchbay_tutorial::camera_turn_angle(changes, requested)
}

#[wasm_bindgen(js_name = "patchbayCameraTurnSensitivity")]
pub fn patchbay_camera_turn_sensitivity(rgba: &[u8], side: usize) -> Option<f64> {
    runtime_core::patchbay_tutorial::camera_turn_sensitivity(rgba, side)
}

#[wasm_bindgen(js_name = "patchbayRepriseHue")]
pub fn patchbay_reprise_hue(hue: f64, delta: f64) -> f64 {
    (hue + delta).rem_euclid(1.0)
}

#[wasm_bindgen]
impl PatchbayRepriseMemory {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self(Default::default())
    }

    #[wasm_bindgen(js_name = "recallReady")]
    pub fn recall_ready(&mut self, time: f64, matched: bool, pair_present: bool, spectral: Option<bool>) -> bool {
        if spectral.unwrap_or(false) {
            self.0.recall_ready_spectral(time, matched, pair_present)
        } else {
            self.0.recall_ready(time, matched, pair_present)
        }
    }

    #[wasm_bindgen(js_name = "hasReference")]
    pub fn has_reference(&self) -> bool {
        self.0.has_reference()
    }

    #[wasm_bindgen(js_name = "matchedLogLevel")]
    pub fn matched_log_level(&self) -> Option<f64> {
        self.0.matched_log_level()
    }

    #[wasm_bindgen(js_name = "matchedLogCentroid")]
    pub fn matched_log_centroid(&self) -> Option<f64> {
        self.0.matched_log_centroid()
    }

    #[wasm_bindgen(js_name = "matchedOnsetLag")]
    pub fn matched_onset_lag(&self) -> Option<i32> {
        self.0.matched_onset_lag()
    }

    #[wasm_bindgen(js_name = "observeSpectral")]
    pub fn observe_spectral(&mut self, features: &[f64], chroma: &[f64], remember: bool) -> Vec<f32> {
        self.0.observe_spectral(features, chroma, remember)
            .map_or_else(Vec::new, |row| row.to_vec())
    }

    pub fn observe(&mut self, features: &[f64], remember: bool) -> Vec<f32> {
        self.0.observe(features, remember)
            .map_or_else(Vec::new, |row| row.map(|value| value as f32).to_vec())
    }
}

#[wasm_bindgen(js_name = "juliaEffectHeadings")]
pub fn julia_effect_headings(x: f64, y: f64) -> Vec<f64> {
    runtime_core::model_io::fixed_point_effect_headings(RustComplex::new(x, y))
        .map_or_else(Vec::new, |headings| headings.to_vec())
}

#[wasm_bindgen(js_name = "juliaEffectContours")]
pub fn julia_effect_contours(positions: &[f64]) -> Vec<f32> {
    positions.chunks_exact(3).flat_map(|p| {
        runtime_core::model_io::fixed_point_inverse_contours(RustComplex::new(p[0], p[1]))
            .map_or([0.0; 4], |[scale, cosine, sine]| [scale, cosine, sine, 1.0])
    }).collect()
}

#[wasm_bindgen(js_name = "playerLocationVersion")]
pub fn player_location_version() -> String {
    runtime_core::model_io::PLAYER_LOCATION_VERSION.into()
}

/// Sample the same marked spiral for both bands on a fixed diagnostic patch.
#[wasm_bindgen(js_name = "juliaSpiralTextureJson")]
pub fn julia_spiral_texture_json() -> Result<String, JsValue> {
    use runtime_core::julia_spiral_overlay::{sample, CENTER, HALF};
    const SIZE: usize = 41;
    let mut samples = Vec::with_capacity(SIZE * SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let offset = |index| HALF * (2.0 * index as f64 / (SIZE - 1) as f64 - 1.0);
            let point = RustComplex::new(CENTER[0] + offset(x), CENTER[1] + offset(y));
            samples.push(sample(point).map(|bands| bands.map(|b| [b.rate.re, b.rate.im, b.residual])));
        }
    }
    model_io_json(&serde_json::json!({
        "center": CENTER, "half": HALF, "size": SIZE, "samples": samples,
    }))
}

/// Experimental local target; this does not apply physical tracking.
#[wasm_bindgen(js_name = "twoSourceGestureTarget")]
pub fn two_source_gesture_target(
    anchor_x: f64,
    anchor_y: f64,
    phase_a: f64,
    phase_b: f64,
    gain_a: f64,
    gain_b: f64,
    excursion: f64,
    rotating: bool,
) -> Result<Vec<f64>, JsValue> {
    use runtime_core::two_source_gesture::{Geometry, Gesture, Source};
    let anchor = RustComplex::new(anchor_x, anchor_y);
    let metric = runtime_core::manifold::induced_metric(
        anchor,
        &runtime_core::manifold::ManifoldConfig::default(),
    )
    .map_err(|error| JsValue::from_str(&error))?;
    let gesture = Gesture {
        geometry: if rotating { Geometry::Rotating } else { Geometry::Distinct },
        excursion,
    };
    gesture
        .local_target(
            [anchor_x, anchor_y],
            metric,
            Source { phase: phase_a, gain: gain_a },
            Source { phase: phase_b, gain: gain_b },
        )
        .map(|target| target.to_vec())
        .map_err(JsValue::from_str)
}

#[wasm_bindgen(js_name = "knownGesturePhases")]
pub fn known_gesture_phases(seconds: f64, misaligned: bool) -> Result<Vec<f64>, JsValue> {
    let phases = if misaligned {
        runtime_core::two_source_gesture::known_phase_misaligned(seconds)
    } else {
        runtime_core::two_source_gesture::known_phase(seconds)
    };
    phases
        .map(|(a, b)| vec![a, b])
        .map_err(JsValue::from_str)
}

#[wasm_bindgen(js_name = "knownGestureScheduleJson")]
pub fn known_gesture_schedule_json() -> Result<String, JsValue> {
    model_io_json(&serde_json::json!({
        "a_hz": runtime_core::two_source_gesture::KNOWN_A_HZ,
        "b_segments": runtime_core::two_source_gesture::KNOWN_B_SEGMENTS,
    }))
}

#[wasm_bindgen(js_name = "orbitControlSchemaJson")]
pub fn orbit_control_schema_json(k_bands: usize) -> Result<String, JsValue> {
    model_io_json(&runtime_core::model_io::orbit_control_schema(k_bands))
}

#[wasm_bindgen(js_name = "controlsV2SchemaJson")]
pub fn controls_v2_schema_json() -> Result<String, JsValue> {
    model_io_json(&runtime_core::model_io::controls_v2_schema())
}

#[wasm_bindgen(js_name = "audioFeatureAveragesJson")]
pub fn audio_feature_averages_json(values: Vec<f64>, features_per_frame: usize) -> Result<String, JsValue> {
    let averages = runtime_core::model_io::audio_feature_averages(&values, features_per_frame)
        .map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&averages)
}

#[wasm_bindgen(js_name = "legacyAudioFeatureAveragesJson")]
pub fn legacy_audio_feature_averages_json(values: Vec<f64>) -> Result<String, JsValue> {
    let averages = runtime_core::model_io::legacy_audio_feature_averages(&values)
        .map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&averages)
}

#[wasm_bindgen(js_name = "legacyVisualSchemaJson")]
pub fn legacy_visual_schema_json() -> Result<String, JsValue> {
    model_io_json(&runtime_core::model_io::legacy_visual_schema())
}

#[wasm_bindgen(js_name = "legacyVisualExportRangesJson")]
pub fn legacy_visual_export_ranges_json() -> Result<String, JsValue> {
    model_io_json(&runtime_core::model_io::legacy_visual_export_ranges())
}

#[wasm_bindgen(js_name = "decodeOrbitControlJson")]
pub fn decode_orbit_control_json(values: Vec<f64>, k_bands: usize) -> Result<String, JsValue> {
    let decoded = runtime_core::model_io::decode_orbit_control(&values, k_bands)
        .map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&decoded)
}

#[wasm_bindgen(js_name = "decodeControlsV2Json")]
pub fn decode_controls_v2_json(values: Vec<f64>) -> Result<String, JsValue> {
    let decoded = runtime_core::model_io::decode_controls_v2(&values)
        .map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&decoded)
}

#[wasm_bindgen(js_name = "decodeTetherControlsJson")]
pub fn decode_tether_controls_json(values: Vec<f64>) -> Result<String, JsValue> {
    let decoded = runtime_core::model_io::decode_tether_controls(&values)
        .map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&decoded)
}

#[wasm_bindgen(js_name = "decodeLegacyVisualJson")]
pub fn decode_legacy_visual_json(
    values: Vec<f64>,
    audio_reactive: bool,
    rms: f64,
    onset: f64,
) -> Result<String, JsValue> {
    let audio = audio_reactive.then_some(runtime_core::model_io::AudioFeatureAverages { rms, onset });
    let decoded = runtime_core::model_io::decode_legacy_visual(&values, audio)
        .map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&decoded)
}

#[wasm_bindgen(js_name = "orbitVisualParametersJson")]
pub fn orbit_visual_parameters_json(
    c_re: f64,
    c_im: f64,
    controls_json: &str,
    rms: f64,
    onset: f64,
) -> Result<String, JsValue> {
    let controls: runtime_core::model_io::OrbitControlOutput = serde_json::from_str(controls_json)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    let visual = runtime_core::model_io::orbit_visual_parameters(
        [c_re, c_im], &controls, runtime_core::model_io::AudioFeatureAverages { rms, onset },
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&visual)
}

#[wasm_bindgen(js_name = "legacyOrbitDriveInputsJson")]
pub fn legacy_orbit_drive_inputs_json(rms: f64, onset: f64) -> Result<String, JsValue> {
    let inputs = runtime_core::model_io::legacy_orbit_drive_inputs(
        runtime_core::model_io::AudioFeatureAverages { rms, onset },
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&inputs)
}

#[wasm_bindgen(js_name = "controlsV2VisualParametersJson")]
pub fn controls_v2_visual_parameters_json(
    c_re: f64,
    c_im: f64,
    controls_json: &str,
    presentation_json: Option<String>,
) -> Result<String, JsValue> {
    let controls: RustControlsV2 = serde_json::from_str(controls_json)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    let presentation = presentation_json
        .map(|json| serde_json::from_str::<[f64; 4]>(&json))
        .transpose()
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    let visual = runtime_core::model_io::controls_v2_visual_parameters(
        [c_re, c_im], &controls, presentation,
    ).map_err(|error| JsValue::from_str(&error))?;
    model_io_json(&visual)
}

#[wasm_bindgen(js_name = "modelOutputKind")]
pub fn model_output_kind(model_type: Option<String>, controls_version: Option<String>) -> String {
    match runtime_core::model_io::model_output_kind(model_type.as_deref(), controls_version.as_deref()) {
        runtime_core::model_io::ModelOutputKind::ControlsV2 => "controls_v2",
        runtime_core::model_io::ModelOutputKind::OrbitControl => "orbit_control",
        runtime_core::model_io::ModelOutputKind::LegacyVisual => "legacy_visual",
    }.to_string()
}
use runtime_core::timebase::{
    cycle_observation_from_tick, AnalysisTimebase as RustAnalysisTimebase,
    AnalysisTick as RustAnalysisTick, ResetReason as RustResetReason,
    ANALYSIS_PIPELINE_VERSION,
};
use runtime_core::cycle_bank::{
    CycleBank as RustCycleBank, CycleBankConfig as RustCycleBankConfig,
    CycleEvidenceChannel as RustCycleEvidenceChannel,
    CycleObservation as RustCycleObservation, CYCLE_BANK_VERSION,
};
use runtime_core::controls::{
    ControlsV2 as RustControlsV2, MotionControls as RustMotionControls,
    JuliaViewControls as RustJuliaViewControls, JuliaViewState as RustJuliaViewState,
    ColorIntent as RustColorIntent, Harmony as RustHarmony, CONTROLS_VERSION,
};
use runtime_core::manifold::{
    ManifoldConfig as RustManifoldConfig, embedding as rust_embedding,
    jacobian as rust_jacobian, q_dot as rust_q_dot, sigma_dot as rust_sigma_dot,
    signed_distance as rust_signed_distance,
    regularized_distance as rust_regularized_distance,
    mandelbrot_scale as rust_mandelbrot_scale,
    scale_gradient as rust_scale_gradient,
    scale_hessian as rust_scale_hessian,
    induced_metric as rust_induced_metric,
    kinetic_energy as rust_kinetic_energy,
    potential_energy as rust_potential_energy,
    total_energy as rust_total_energy,
    christoffel_symbols as rust_christoffel_symbols,
    geodesic_acceleration as rust_geodesic_acceleration,
    potential_force as rust_potential_force,
    apply_generalized_force as rust_apply_generalized_force,
    drag_force as rust_drag_force,
    integrate_step as rust_integrate_step, unsigned_distance as rust_unsigned_distance,
};
use runtime_core::debug::{
    TerrainPatch as RustTerrainPatch,
    DEBUG_SNAPSHOT_VERSION, CANONICAL_DT as DEBUG_CANONICAL_DT,
};
use serde::Deserialize;

/// Shared constants exposed to JavaScript
#[wasm_bindgen]
pub fn constants() -> JsValue {
    #[derive(Serialize)]
    struct Constants {
        sample_rate: usize,
        hop_length: usize,
        n_fft: usize,
        window_frames: usize,
        default_k_residuals: usize,
        default_residual_cap: f64,
        default_residual_omega_scale: f64,
        default_base_omega: f64,
        default_orbit_seed: u64,
        controller_version: String,
        feature_version: String,
        analysis_pipeline_version: String,
        cycle_bank_version: String,
        controls_version: String,
        norm_eps: f64,
    }

    let c = Constants {
        sample_rate: SAMPLE_RATE,
        hop_length: HOP_LENGTH,
        n_fft: N_FFT,
        window_frames: WINDOW_FRAMES,
        default_k_residuals: DEFAULT_K_RESIDUALS,
        default_residual_cap: DEFAULT_RESIDUAL_CAP,
        default_residual_omega_scale: DEFAULT_RESIDUAL_OMEGA_SCALE,
        default_base_omega: DEFAULT_BASE_OMEGA,
        controller_version: CONTROLLER_VERSION.to_string(),
        feature_version: FEATURE_VERSION.to_string(),
        analysis_pipeline_version: ANALYSIS_PIPELINE_VERSION.to_string(),
        cycle_bank_version: CYCLE_BANK_VERSION.to_string(),
        controls_version: CONTROLS_VERSION.to_string(),
        norm_eps: NORM_EPS,
        default_orbit_seed: DEFAULT_ORBIT_SEED,
    };

    serde_wasm_bindgen::to_value(&c).unwrap_or_else(|_| JsValue::NULL)
}

/// Audio feature extractor — the SAME Rust implementation the trainer uses.
///
/// The browser feeds a rolling window of PCM samples (from
/// AnalyserNode.getFloatTimeDomainData) and receives feature windows laid
/// out identically to training inputs. This eliminates the entire class of
/// browser-vs-trainer extraction drift (FFT size, smoothing, dB conversion,
/// per-file normalization, window layout) by construction: there is only
/// one implementation, executed in two places.
#[wasm_bindgen]
pub struct FeatureExtractor {
    inner: RustFeatureExtractor,
}

#[wasm_bindgen]
impl FeatureExtractor {
    /// Create an extractor with the shared runtime defaults (48 kHz,
    /// hop 1024, n_fft 4096). Callers must resample browser audio to the
    /// runtime sample rate before feeding PCM here.
    #[wasm_bindgen(constructor)]
    pub fn new() -> FeatureExtractor {
        FeatureExtractor {
            inner: RustFeatureExtractor::default(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn num_features_per_frame(&self) -> usize {
        self.inner.num_features_per_frame()
    }

    /// Extract the MOST RECENT flattened feature window from `audio`
    /// (frame-major).
    ///
    /// `audio` is the rolling PCM history in chronological order; the
    /// returned window covers the latest `window_frames` STFT frames,
    /// matching what live inference needs. Short input is padded by
    /// repeating the last frame, matching training behavior for short
    /// files.
    #[wasm_bindgen]
    pub fn extract_window(&self, audio: Vec<f32>, window_frames: usize) -> Vec<f64> {
        let windows = self.inner.extract_windowed_features(&audio, window_frames);
        windows.into_iter().last().unwrap_or_default()
    }
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

/// Authoritative sample-clock audio timebase (issue #91).
///
/// The browser's AudioWorklet transport feeds non-overlapping PCM blocks
/// here; the Rust timebase validates monotonicity, resamples statefully to
/// the canonical 48 kHz timeline, schedules exact 1024-sample hops, and runs
/// the canonical FeatureExtractor — all in Rust, so there is no TypeScript
/// mirror of the timing/scheduling math (ADR 0001).
#[wasm_bindgen]
pub struct AnalysisTimebase {
    inner: RustAnalysisTimebase,
}

// ---------------------------------------------------------------------------
// TypeScript shape of the canonical analysis-tick and timebase-diagnostics
// records. Emitted as a custom section so wasm-pack includes them verbatim
// in the generated ``orbit_synth_wasm.d.ts``. Frontend consumers import
// ``AnalysisTick`` and ``TimebaseDiagnostics`` from ``orbit-synth-wasm`` and
// do NOT redeclare them — Rust is the single source of truth for the wire
// format (ADR 0001, issue #93 strict-version review).
//
// Field names match the camelCase wire format produced by
// ``#[serde(rename_all = "camelCase")]` on the Rust structs that
// ``ingest``/``flush``/``diagnostics`` serialize. Python mirrors the same
// keys (see ``runtime_core::pybindings::tick_to_pydict``) so the trainer
// and the browser see an identical record shape — cross-surface parity.
// ---------------------------------------------------------------------------
#[wasm_bindgen(typescript_custom_section)]
const TS_TYPES: &'static str = r#"
/** Canonical analysis tick — the seam CycleBank will consume (issue #91). */
export interface AnalysisTick {
    features: number[];
  bandEnvelopes?: number[];
  /** Required for CycleBank.observe_tick; omitted only in legacy feature-only records. */
  cycleEnvelopes?: number[];
  /** Previous same-epoch hop (current at epoch start); required for timing. */
  previousCycleEnvelopes?: number[];
  repriseChroma?: number[];
    sampleIndex: number;
    timeSeconds: number;
    dtSeconds: number;
    streamEpoch: number;
}

/** Diagnostic snapshot for manual verification of the canonical clock. */
export interface TimebaseDiagnostics {
    sourceSampleRate: number;
    sourceFramesIngested: number;
    canonicalSampleIndex: number;
    analysisHopCount: number;
    timeSeconds: number;
    streamEpoch: number;
    detectedGaps: number;
    detectedOverlaps: number;
    lastSourceStartFrame: number;
    lastSourceEndFrame: number;
}
"#;

/// A single emitted analysis tick, serialized to JS.
///
/// Wire format is **camelCase** to match the generated TypeScript shape
/// emitted by the ``ts_types`` custom section below. The matching
/// Python serializer (see ``runtime_core::pybindings::tick_to_pydict``)
/// uses the same keys so a tick arriving via either binding is keyed
/// identically across surfaces (cross-surface parity, issue #93).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct AnalysisTickJs {
    features: Vec<f64>,
    band_envelopes: [f64; 6],
    cycle_envelopes: [f64; runtime_core::features::CYCLE_ENVELOPE_COUNT],
    previous_cycle_envelopes: [f64; runtime_core::features::CYCLE_ENVELOPE_COUNT],
    reprise_chroma: [f64; 12],
    sample_index: u64,
    time_seconds: f64,
    dt_seconds: f64,
    stream_epoch: u64,
}

#[wasm_bindgen]
impl AnalysisTimebase {
    #[wasm_bindgen(constructor)]
    pub fn new() -> AnalysisTimebase {
        AnalysisTimebase {
            inner: RustAnalysisTimebase::new(),
        }
    }

    /// Ingest one non-overlapping PCM block. Returns a JS array of ticks
    /// (possibly empty). Throws on overlap / mid-stream rate change.
    ///
    /// Type note: the generated .d.ts types this as `any` because the
    /// function returns a `JsValue` (it serializes via
    /// ``serde_wasm_bindgen``). The TS adapter in
    /// ``frontend/src/lib/analysisTimebase.ts`` re-types this signature
    /// as ``AnalysisTick[]`` and the ``AnalysisTick`` interface itself
    /// is provided by the ``TS_TYPES`` custom section above — so the
    /// Rust source remains the single authority for the wire shape.
    #[wasm_bindgen]
    pub fn ingest(
        &mut self,
        samples: Vec<f32>,
        source_sample_rate: usize,
        source_start_frame: u64,
    ) -> Result<JsValue, JsValue> {
        let ticks = self
            .inner
            .ingest(&samples, source_sample_rate, source_start_frame)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let js: Vec<AnalysisTickJs> = ticks
            .into_iter()
            .map(|t| AnalysisTickJs {
                features: t.features,
                band_envelopes: t.band_envelopes,
                cycle_envelopes: t.cycle_envelopes,
                previous_cycle_envelopes: t.previous_cycle_envelopes,
                reprise_chroma: t.reprise_chroma,
                sample_index: t.sample_index,
                time_seconds: t.time_seconds,
                dt_seconds: t.dt_seconds,
                stream_epoch: t.stream_epoch,
            })
            .collect();
        serde_wasm_bindgen::to_value(&js).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Flush end-of-stream (recovers the deferred final sample/tick).
    /// See ``ingest`` for the typing note about the .d.ts return type.
    #[wasm_bindgen]
    pub fn flush(&mut self) -> JsValue {
        let js: Vec<AnalysisTickJs> = self
            .inner
            .flush()
            .into_iter()
            .map(|t| AnalysisTickJs {
                features: t.features,
                band_envelopes: t.band_envelopes,
                cycle_envelopes: t.cycle_envelopes,
                previous_cycle_envelopes: t.previous_cycle_envelopes,
                reprise_chroma: t.reprise_chroma,
                sample_index: t.sample_index,
                time_seconds: t.time_seconds,
                dt_seconds: t.dt_seconds,
                stream_epoch: t.stream_epoch,
            })
            .collect();
        serde_wasm_bindgen::to_value(&js).unwrap_or(JsValue::NULL)
    }

    /// Declare a stream discontinuity. `reason` is informational; the epoch
    /// always bumps and the schedule resets.
    #[wasm_bindgen]
    pub fn reset(&mut self) {
        self.inner.reset(RustResetReason::SourceReplacement);
    }

    /// Diagnostic snapshot for verifying the clock manually.
    /// See ``ingest`` for the typing note about the .d.ts return type.
    #[wasm_bindgen]
    pub fn diagnostics(&self) -> JsValue {
        let d = self.inner.diagnostics();
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Diag {
            source_sample_rate: usize,
            source_frames_ingested: u64,
            canonical_sample_index: u64,
            analysis_hop_count: u64,
            time_seconds: f64,
            stream_epoch: u64,
            detected_gaps: u64,
            detected_overlaps: u64,
            last_source_start_frame: u64,
            last_source_end_frame: u64,
        }
        serde_wasm_bindgen::to_value(&Diag {
            source_sample_rate: d.source_sample_rate,
            source_frames_ingested: d.source_frames_ingested,
            canonical_sample_index: d.canonical_sample_index,
            analysis_hop_count: d.analysis_hop_count,
            time_seconds: d.time_seconds,
            stream_epoch: d.stream_epoch,
            detected_gaps: d.detected_gaps,
            detected_overlaps: d.detected_overlaps,
            last_source_start_frame: d.last_source_start_frame,
            last_source_end_frame: d.last_source_end_frame,
        })
        .unwrap_or(JsValue::NULL)
    }
}

impl Default for AnalysisTimebase {
    fn default() -> Self {
        Self::new()
    }
}

/// Wrapper for complex number to/from JavaScript
#[wasm_bindgen]
#[derive(Clone)]
pub struct Complex {
    pub real: f64,
    pub imag: f64,
}

impl From<RustComplex> for Complex {
    fn from(c: RustComplex) -> Self {
        Self {
            real: c.re,
            imag: c.im,
        }
    }
}

/// Orbit state wrapper for WASM
#[wasm_bindgen]
#[derive(Clone)]
pub struct OrbitState {
    inner: RustOrbitState,
}

#[wasm_bindgen]
impl OrbitState {
    /// Create new orbit state with optional seed
    #[wasm_bindgen(constructor)]
    pub fn new(
        lobe: u32,
        sub_lobe: u32,
        theta: f64,
        omega: f64,
        s: f64,
        alpha: f64,
        k_residuals: usize,
        residual_omega_scale: f64,
        seed: Option<u64>,
    ) -> OrbitState {
        let inner = match seed {
            Some(seed_val) => RustOrbitState::new_with_seed(
                lobe,
                sub_lobe,
                theta,
                omega,
                s,
                alpha,
                k_residuals,
                residual_omega_scale,
                seed_val,
            ),
            None => RustOrbitState::new(
                lobe,
                sub_lobe,
                theta,
                omega,
                s,
                alpha,
                k_residuals,
                residual_omega_scale,
            ),
        };

        OrbitState { inner }
    }

    /// Create deterministic orbit with default parameters and seed
    #[wasm_bindgen(js_name = "newDefault")]
    pub fn new_default(seed: u64) -> OrbitState {
        let inner = RustOrbitState::new_with_seed(
            1,
            0,
            0.0,
            DEFAULT_BASE_OMEGA,
            1.02,
            0.3,
            DEFAULT_K_RESIDUALS,
            DEFAULT_RESIDUAL_OMEGA_SCALE,
            seed,
        );
        OrbitState { inner }
    }

    /// Get lobe
    #[wasm_bindgen(getter)]
    pub fn lobe(&self) -> u32 {
        self.inner.lobe
    }

    /// Set lobe
    #[wasm_bindgen(setter)]
    pub fn set_lobe(&mut self, lobe: u32) {
        self.inner.lobe = lobe;
    }

    /// Set s (radius scaling)
    #[wasm_bindgen(setter)]
    pub fn set_s(&mut self, s: f64) {
        self.inner.s = s;
    }

    /// Set alpha (residual amplitude)
    #[wasm_bindgen(setter)]
    pub fn set_alpha(&mut self, alpha: f64) {
        self.inner.alpha = alpha;
    }

    /// Set omega (base angular velocity)
    #[wasm_bindgen(setter)]
    pub fn set_omega(&mut self, omega: f64) {
        self.inner.omega = omega;
    }

    /// Get sub_lobe
    #[wasm_bindgen(getter)]
    pub fn sub_lobe(&self) -> u32 {
        self.inner.sub_lobe
    }

    /// Set sub_lobe
    #[wasm_bindgen(setter)]
    pub fn set_sub_lobe(&mut self, sub_lobe: u32) {
        self.inner.sub_lobe = sub_lobe;
    }

    /// Get theta
    #[wasm_bindgen(getter)]
    pub fn theta(&self) -> f64 {
        self.inner.theta
    }

    /// Get s (radius scaling)
    #[wasm_bindgen(getter)]
    pub fn s(&self) -> f64 {
        self.inner.s
    }

    /// Get alpha (residual amplitude)
    #[wasm_bindgen(getter)]
    pub fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    /// Advance state by dt seconds
    pub fn advance(&mut self, dt: f64) {
        self.inner.advance(dt);
    }
}

/// Player c-space integrator wrapper for WASM (issue #88, Q2).
///
/// Holds `c` as persistent state and moves it toward a model-driven target
/// point on the Mandelbrot boundary, biased along the Shore's contours via
/// the minimap. This replaces the closed-loop carrier for audio-driven
/// wandering.
#[wasm_bindgen]
#[derive(Clone)]
pub struct PlayerState {
    inner: RustPlayerState,
}

#[wasm_bindgen]
impl PlayerState {
    /// Create a PlayerState starting on the boundary at (s, alpha).
    #[wasm_bindgen(constructor)]
    pub fn new(lobe: u32, sub_lobe: u32, s: f64, alpha: f64) -> PlayerState {
        PlayerState {
            inner: RustPlayerState::new(lobe, sub_lobe, s, alpha),
        }
    }

    /// Current c (real part).
    #[wasm_bindgen(getter)]
    pub fn c_re(&self) -> f64 {
        self.inner.c.re
    }

    /// Current c (imaginary part).
    #[wasm_bindgen(getter)]
    pub fn c_im(&self) -> f64 {
        self.inner.c.im
    }

    /// Current c-space velocity magnitude (Momentum diagnostic).
    #[wasm_bindgen(getter)]
    pub fn speed(&self) -> f64 {
        self.inner.velocity.norm()
    }

    /// Set the maximum world-space step per frame.
    #[wasm_bindgen(setter)]
    pub fn set_max_step(&mut self, max_step: f64) {
        self.inner.max_step = max_step;
    }

    /// Apply model-predicted control signals.
    pub fn apply_controls(&mut self, s: f64, alpha: f64, omega_scale: f64) {
        self.inner.apply_controls(s, alpha, omega_scale);
    }

    /// Switch the active Mandelbrot lobe.
    pub fn set_lobe(&mut self, lobe: u32, sub_lobe: u32) {
        self.inner.lobe = lobe;
        self.inner.sub_lobe = sub_lobe;
    }

    /// Advance the Player by dt, moving c toward the model-driven target,
    /// biased along the Shore's contours. Returns the new c.
    pub fn step(&mut self, dt: f64, h: f64, band_gates: Option<Vec<f64>>) -> Complex {
        let c = self
            .inner
            .step(dt, h, band_gates.as_deref())
            .into();
        c
    }
}

/// Residual parameters
#[wasm_bindgen]
#[derive(Clone)]
pub struct ResidualParams {
    inner: RustResidualParams,
}

#[wasm_bindgen]
impl ResidualParams {
    /// Create default residual parameters
    #[wasm_bindgen(constructor)]
    pub fn new(
        k_residuals: usize,
        residual_cap: f64,
        radius_scale: f64,
    ) -> ResidualParams {
        ResidualParams {
            inner: RustResidualParams {
                k_residuals,
                residual_cap,
                radius_scale,
            },
        }
    }
}

/// Synthesize Julia parameter from orbit state
#[wasm_bindgen(js_name = "synthesize")]
pub fn synthesize(
    state: &OrbitState,
    residual_params: &ResidualParams,
    band_gates: Option<Vec<f64>>,
) -> Complex {
    let c = rust_synthesize(
        &state.inner,
        residual_params.inner,
        band_gates.as_deref(),
    );
    c.into()
}

/// Step the orbit forward and synthesize
#[wasm_bindgen]
pub fn step(
    state: &mut OrbitState,
    dt: f64,
    residual_params: &ResidualParams,
    band_gates: Option<Vec<f64>>,
) -> Complex {
    state.inner.advance(dt);
    synthesize(state, residual_params, band_gates)
}


/// --- May-proven OrbitController bindings (restored baseline) ---

#[wasm_bindgen]
#[derive(Clone)]
pub struct OrbitController {
    inner: RustOrbitController,
}

#[wasm_bindgen]
impl OrbitController {
    #[wasm_bindgen(constructor)]
    pub fn new(s: f64, alpha: f64, omega: f64) -> OrbitController {
        OrbitController {
            inner: RustOrbitController::new(s, alpha, omega),
        }
    }

    /// Wobble phase (diagnostic).
    #[wasm_bindgen(getter)]
    pub fn theta(&self) -> f64 {
        self.inner.theta
    }

    /// Apply model-predicted control signals (s, alpha).
    pub fn apply_controls(&mut self, s: f64, alpha: f64) {
        self.inner.apply_controls(s, alpha);
    }

    /// Refinement 1 toggle: momentum (persistent velocity + drag).
    #[wasm_bindgen(setter)]
    pub fn set_momentum(&mut self, on: bool) {
        self.inner.momentum = on;
    }

    /// Friction for momentum refinement (default 0.90).
    #[wasm_bindgen(setter)]
    pub fn set_drag(&mut self, drag: f64) {
        self.inner.drag = drag;
    }

    /// Audio thrust for momentum: sustained energy builds inertia.
    #[wasm_bindgen(setter)]
    pub fn set_thrust(&mut self, thrust: f64) {
        self.inner.set_thrust(thrust);
    }

    /// Audio energy in [0, 1]: raises the servo's target shore-proximity
    /// (loud audio pulls c toward the Shore).
    #[wasm_bindgen(setter)]
    pub fn set_energy(&mut self, energy: f64) {
        self.inner.set_energy(energy);
    }

    /// Advance one frame; returns the new c. `h` is the transient signal
    /// in [0, 1] — near 1 opens the Shore wall for boundary crossing.
    pub fn step(&mut self, dt: f64, h: f64, band_gates: Option<Vec<f64>>) -> Complex {
        self.inner.step(dt, band_gates.as_deref(), h).into()
    }

    // ---- Manifold physics (issue #106) ----

    /// Enable or disable manifold physics. When on, step() routes through a
    /// LEGACY ADAPTER that translates the old (s, alpha, energy) servo into a
    /// generalized force covector for the musically-ignorant manifold kernel.
    /// Transitional; not destination Controls v2 (issue #107).
    #[wasm_bindgen(setter)]
    pub fn set_manifold_physics(&mut self, on: bool) {
        self.inner.manifold_physics = on;
    }

    /// Whether manifold physics is currently enabled.
    #[wasm_bindgen(getter)]
    pub fn manifold_physics(&self) -> bool {
        self.inner.manifold_physics
    }

    /// The most recent manifold-physics failure, if any. When manifold mode is
    /// selected and the integrator fails, the controller fails closed (holds
    /// the last valid state) and records the error here.
    #[wasm_bindgen(getter)]
    pub fn manifold_error(&self) -> Option<String> {
        self.inner.manifold_error.clone()
    }

    #[wasm_bindgen(js_name = "useManualFlightBowl")]
    pub fn use_manual_flight_bowl(&mut self) {
        self.inner.manifold_config = RustManifoldConfig::manual_flight_bowl();
    }

    /// Set the manifold configuration (used only when manifold_physics is on).
    pub fn set_manifold_config(&mut self, config: &ManifoldConfig) {
        self.inner.manifold_config = config.into();
    }

    /// Get the current manifold configuration.
    pub fn manifold_config(&self) -> ManifoldConfig {
        ManifoldConfig {
            d_ref: self.inner.manifold_config.d_ref,
            epsilon: self.inner.manifold_config.epsilon,
            lambda_sq: self.inner.manifold_config.lambda_sq,
            kappa: self.inner.manifold_config.kappa,
            mu: self.inner.manifold_config.mu,
        }
    }

    /// Set the drag coefficient for manifold physics (beta in Q_drag = -beta*G*v).
    #[wasm_bindgen(setter)]
    pub fn set_manifold_drag(&mut self, drag: f64) {
        self.inner.manifold_drag = drag;
    }

    /// Get the drag coefficient for manifold physics.
    #[wasm_bindgen(getter)]
    pub fn manifold_drag(&self) -> f64 {
        self.inner.manifold_drag
    }

    /// Authoritative player position c in the complex plane.
    /// Read/write so test harnesses and the debug cockpit can seed a
    /// non-default starting point (e.g. "approach from outside M" trajectories
    /// that begin at a seahorse-basin c without paying the launch cost of
    /// crossing the cardioid ridge).
    #[wasm_bindgen(getter)]
    pub fn c(&self) -> Complex {
        Complex { real: self.inner.c.re, imag: self.inner.c.im }
    }

    /// Seed the authoritative player position from (re, im) parts. The next
    /// step_with_controls call advances from this point. Parts (not a
    /// Complex instance) so callers never need to construct wasm objects.
    #[wasm_bindgen(js_name = "setC")]
    pub fn set_c(&mut self, re: f64, im: f64) {
        self.inner.c = RustComplex::new(re, im);
    }

    /// Authoritative planar velocity (vx, vy) used by the destination
    /// manifold integrator.
    #[wasm_bindgen(getter)]
    pub fn velocity(&self) -> Complex {
        Complex { real: self.inner.velocity.re, imag: self.inner.velocity.im }
    }

    /// Seed the planar velocity from (vx, vy) parts. The next
    /// step_with_controls call applies Q_drive and drag from this velocity.
    #[wasm_bindgen(js_name = "setVelocity")]
    pub fn set_velocity(&mut self, vx: f64, vy: f64) {
        self.inner.velocity = RustComplex::new(vx, vy);
    }

    /// Destination manifold step driven by Controls v2 (issue #107/#106).
    #[wasm_bindgen(js_name = "stepWithControls")]
    pub fn step_with_controls(&mut self, dt: f64, motion: &MotionControls) -> Complex {
        let c = self.inner.step_with_controls(dt, &motion.clone().into());
        c.into()
    }

    #[wasm_bindgen(js_name = "playerLocationObservation")]
    pub fn player_location_observation(&self) -> Vec<f64> {
        runtime_core::model_io::player_location_observation(
            self.inner.c, self.inner.planar_velocity, &self.inner.manifold_config,
        ).to_vec()
    }
}

// ---------------------------------------------------------------------------
// CycleBank (issue #92) — BROWSER surface.
//
// This is the SAME Rust CycleBank the trainer uses via PyO3. TypeScript only
// passes canonical ticks in and reads observed modes / relations out. ALL
// transform, ridge, tracking, frequency, phase, confidence, relation, and
// prediction math stays in Rust (ADR 0001, ADR 0003); there is no TypeScript
// mirror. The TS wire shapes below are emitted into the generated .d.ts via
// the custom section so the frontend imports them rather than redeclaring.
// ---------------------------------------------------------------------------

#[wasm_bindgen(typescript_custom_section)]
const TS_CYCLE_TYPES: &'static str = r#"
/** One directly observed temporal ridge (issue #92). All math is Rust-owned. */
export interface CycleMode {
    id: number;
    frequencyHz: number;
    phase: number;
    strength: number;
    confidence: number;
    channelSupport: number;
    age: number;
    missingObservations: number;
    frequencySlope: number;
    frequencyUncertainty: number;
}

/** Diagnostic rational relationship between two observed modes. */
export interface CycleRelation {
    iId: number;
    jId: number;
    m: number;
    n: number;
    freqResidual: number;
    generalizedPhase: number;
    phaseStability: number;
}

/** One named scalar evidence channel value for an explicit observation. */
export interface CycleEvidenceChannelInput {
    name: string;
    value: number;
}
"#;

/// Deserialization mirror of the canonical camelCase tick wire format. The
/// newest-frame -> observation mapping is NOT done here; the tick is passed
/// straight to the canonical Rust seam (`cycle_observation_from_tick`).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AnalysisTickJsIn {
    features: Vec<f64>,
    #[serde(default)]
    band_envelopes: [f64; 6],
    cycle_envelopes: [f64; runtime_core::features::CYCLE_ENVELOPE_COUNT],
    previous_cycle_envelopes: [f64; runtime_core::features::CYCLE_ENVELOPE_COUNT],
    #[serde(default)]
    reprise_chroma: [f64; 12],
    sample_index: u64,
    time_seconds: f64,
    dt_seconds: f64,
    stream_epoch: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CycleEvidenceChannelJsIn {
    name: String,
    value: f64,
}

/// Canonical observed-ridge CycleBank (issue #92), browser surface.
///
/// The browser feeds one canonical `AnalysisTick` per authoritative hop and
/// reads the currently observed modes / relations. It never interprets the
/// rolling feature window's offsets itself.
#[wasm_bindgen]
pub struct CycleBank {
    inner: RustCycleBank,
    patchbay_binding: Option<runtime_core::patchbay_tutorial::FixedSourceBinding>,
    patchbay_candidates: runtime_core::patchbay_tutorial::RoleCandidates,
    patchbay_articulation: Option<runtime_core::patchbay_tutorial::RelationshipArticulation>,
    patchbay_attack_bands: Option<[(usize, runtime_core::patchbay_tutorial::AttackClock); 2]>,
    patchbay_rms: Option<f64>,
    patchbay_feedback: runtime_core::patchbay_tutorial::ExcursionFeedback,
}

#[wasm_bindgen]
impl CycleBank {
    /// Construct with the canonical defaults (no config). Config overrides
    /// are a Rust-side concern; the browser runs the canonical pipeline.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Result<CycleBank, JsValue> {
        let inner = RustCycleBank::try_new(RustCycleBankConfig::default())
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(CycleBank { inner, patchbay_binding: None, patchbay_candidates: Default::default(), patchbay_articulation: None, patchbay_attack_bands: None, patchbay_rms: None, patchbay_feedback: Default::default() })
    }

    /// The Rust-owned contract version (`CYCLE_BANK_VERSION`).
    #[wasm_bindgen(getter)]
    pub fn version(&self) -> String {
        CYCLE_BANK_VERSION.to_string()
    }

    /// Feed one canonical analysis tick (the `AnalysisTick` produced by the
    /// wasm `AnalysisTimebase.ingest`/`flush`). Returns the current observed
    /// `CycleMode[]`. The newest-frame extraction is done in Rust.
    #[wasm_bindgen]
    pub fn observe_tick(&mut self, tick: JsValue) -> Result<JsValue, JsValue> {
        let js_in: AnalysisTickJsIn = serde_wasm_bindgen::from_value(tick)
            .map_err(|e| JsValue::from_str(&format!("invalid AnalysisTick: {e}")))?;
        let tick = RustAnalysisTick {
            features: js_in.features,
            band_envelopes: js_in.band_envelopes,
            cycle_envelopes: js_in.cycle_envelopes,
            previous_cycle_envelopes: js_in.previous_cycle_envelopes,
            reprise_chroma: js_in.reprise_chroma,
            sample_index: js_in.sample_index,
            time_seconds: js_in.time_seconds,
            dt_seconds: js_in.dt_seconds,
            stream_epoch: js_in.stream_epoch,
        };
        let obs = cycle_observation_from_tick(&tick).ok_or_else(|| {
            JsValue::from_str("invalid tick feature window or timing envelopes")
        })?;
        self.inner
            .observe(&obs)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.patchbay_rms = tick.newest_base_feature(runtime_core::features::BaseFeature::RmsEnergy);
        let phases = if let Some(bands) = self.patchbay_attack_bands.as_mut() {
            bands.each_mut().map(|(band, clock)| {
                clock.observe(tick.time_seconds, tick.band_envelopes[*band]).map(|(phase, _)| phase)
            })
        } else {
            self.patchbay_signal_phases().unwrap_or([None; 2])
        };
        if let Some(articulation) = self.patchbay_articulation.as_mut() {
            articulation.update(phases);
        }
        self.modes_js()
    }

    /// Feed one explicit observation of named scalar evidence channels
    /// (diagnostic entry point; the production path is `observe_tick`).
    #[wasm_bindgen]
    pub fn observe(
        &mut self,
        sample_index: u64,
        dt_seconds: f64,
        stream_epoch: u64,
        channels: JsValue,
    ) -> Result<JsValue, JsValue> {
        let channels: Vec<CycleEvidenceChannelJsIn> =
            serde_wasm_bindgen::from_value(channels)
                .map_err(|e| JsValue::from_str(&format!("invalid channels: {e}")))?;
        let obs = RustCycleObservation {
            sample_index,
            dt_seconds,
            stream_epoch,
            channels: channels
                .into_iter()
                .map(|c| RustCycleEvidenceChannel::new(c.name, c.value))
                .collect(),
        };
        self.inner
            .observe(&obs)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.modes_js()
    }

    /// Current confirmed observed modes (`CycleMode[]`).
    #[wasm_bindgen]
    pub fn modes(&self) -> JsValue {
        self.modes_js().unwrap_or(JsValue::NULL)
    }

    /// Bind two explicitly chosen confirmed modes in destination order.
    #[wasm_bindgen(js_name = "bindPatchbaySources")]
    pub fn bind_patchbay_sources(&mut self, first: u64, second: u64) -> bool {
        if let Some(binding) = runtime_core::patchbay_tutorial::FixedSourceBinding::bind(
            &self.inner, [first, second],
        ) {
            self.patchbay_binding = Some(binding);
            true
        } else {
            false
        }
    }

    #[wasm_bindgen(js_name = "canRebindPatchbaySources")]
    pub fn can_rebind_patchbay_sources(&self, time: f64) -> bool {
        self.patchbay_binding.as_ref().is_some_and(|binding| binding.can_rebind(&self.inner, time))
    }

    #[wasm_bindgen(js_name = "rebindPatchbaySources")]
    pub fn rebind_patchbay_sources(&mut self, first: u64, second: Option<u64>, time: f64) -> bool {
        if !self.can_rebind_patchbay_sources(time) {
            return false;
        }
        use runtime_core::patchbay_tutorial::FixedSourceBinding;
        let binding = match second {
            Some(second) => FixedSourceBinding::bind(&self.inner, [first, second]),
            None => FixedSourceBinding::bind_solo(&self.inner, first),
        };
        let Some(mut binding) = binding else {
            return false;
        };
        binding.fade_in(time);
        self.patchbay_binding = Some(binding);
        true
    }

    #[wasm_bindgen(js_name = "bindPatchbaySolo")]
    pub fn bind_patchbay_solo(&mut self, id: u64) -> bool {
        if self.patchbay_binding.is_some() {
            return false;
        }
        self.patchbay_binding = runtime_core::patchbay_tutorial::FixedSourceBinding::bind_solo(&self.inner, id);
        self.patchbay_binding.is_some()
    }

    #[wasm_bindgen(js_name = "addPatchbaySecond")]
    pub fn add_patchbay_second(&mut self, id: u64, time: f64) -> bool {
        self.patchbay_binding.as_mut().is_some_and(|binding| {
            binding.update_continuity(&self.inner, time);
            binding.add_second(&self.inner, id)
        })
    }

    #[wasm_bindgen(js_name = "patchbaySourcePhasesJson")]
    pub fn patchbay_source_phases_json(&self) -> Result<String, JsValue> {
        model_io_json(&self.patchbay_signal_phases())
    }

    #[wasm_bindgen(js_name = "patchbayPairPresent")]
    pub fn patchbay_pair_present(&self) -> bool {
        self.patchbay_signal_phases()
            .is_some_and(|phases| phases.iter().all(Option::is_some))
    }

    #[wasm_bindgen(js_name = "patchbayDisplayPhaseRatesJson")]
    pub fn patchbay_display_phase_rates_json(&self) -> Result<String, JsValue> {
        let rates = self.patchbay_binding.as_ref().and_then(|binding| binding.display_phase_rates(&self.inner));
        let rates = rates.map(|pair| {
            if self.patchbay_rms.is_some_and(|rms| rms <= 1e-8) { [None, None] } else { pair }
        });
        model_io_json(&rates)
    }

    #[wasm_bindgen(js_name = "patchbaySourceSamples")]
    pub fn patchbay_source_samples(&self) -> Vec<f64> {
        self.patchbay_signal_phases()
            .map_or_else(Vec::new, |pair| pair.map(|phase| phase.map_or(0.0, |p| 0.00075 * p.cos())).to_vec())
    }

    #[wasm_bindgen(js_name = "patchbaySourceVectors")]
    pub fn patchbay_source_vectors(
        &mut self, first_offset: f64, second_offset: f64,
        first_eccentricity: Option<f64>, second_eccentricity: Option<f64>,
        shape: Option<Vec<f64>>,
    ) -> Result<Vec<f64>, JsValue> {
        let flattening = self.patchbay_relationship_flattening();
        let Some(phases) = self.patchbay_display_phases() else {
            return Ok(Vec::new());
        };
        Ok(self.render_patchbay_vectors(
            phases, [first_offset, second_offset], [first_eccentricity, second_eccentricity],
            shape.as_deref(), flattening, &self.patchbay_replacement_gains(),
        )?.to_vec())
    }

    #[wasm_bindgen(js_name = "patchbayRotatingForecastJson")]
    pub fn patchbay_rotating_forecast_json(
        &mut self, offsets: &[f64], eccentricities: &[f64], shape: Option<Vec<f64>>,
        gains: &[f64], dt: f64, ticks: usize,
    ) -> Result<String, JsValue> {
        model_io_json(&self.patchbay_rotating_forecast(offsets, eccentricities, shape.as_deref(), gains, dt, ticks, None)?)
    }

    #[wasm_bindgen(js_name = "patchbayShapeTransitionForecastJson")]
    pub fn patchbay_shape_transition_forecast_json(
        &mut self, offsets: &[f64], eccentricities: &[f64],
        current: Option<Vec<f64>>, target: &[f64], gains: &[f64], dt: f64, ticks: usize,
    ) -> Result<String, JsValue> {
        use runtime_core::patchbay_tutorial::SourceShapeTransition;
        let current = current.as_deref().unwrap_or(&[1.0, 0.0, 1.0, 0.0]);
        let mut transition = SourceShapeTransition::new(PatchbaySourceShapeTransition::pair_shapes(current)?, 0.25)
            .ok_or_else(|| JsValue::from_str("Invalid current source shape"))?;
        if !transition.retarget(PatchbaySourceShapeTransition::pair_shapes(target)?) {
            return Err(JsValue::from_str("Invalid target source shape"));
        }
        model_io_json(&self.patchbay_rotating_forecast(
            offsets, eccentricities, None, gains, dt, ticks, Some(transition),
        )?)
    }

    #[wasm_bindgen(js_name = "patchbayChooseSourceShape")]
    pub fn patchbay_choose_source_shape(
        &mut self,
        position: &[f64],
        velocity: &[f64],
        offsets: &[f64],
        eccentricities: &[f64],
        shape: Option<Vec<f64>>,
        gains: &[f64],
        excursion: f64,
        dt: f64,
        ticks_since_retarget: usize,
    ) -> Result<Option<Vec<f64>>, JsValue> {
        use runtime_core::patchbay_tutorial::{shape_headroom_choice, shape_retarget_due, SHAPE_HEADROOM_TARGETS};
        let [x, y] = position.try_into().map_err(|_| JsValue::from_str("Expected a position pair"))?;
        let velocity = velocity.try_into().map_err(|_| JsValue::from_str("Expected a velocity pair"))?;
        let current = self.patchbay_rotating_forecast(offsets, eccentricities, shape.as_deref(), gains, dt, 30, None)?;
        if current.is_empty() {
            return Ok(None);
        }
        let mut forecasts = vec![current];
        for target in &SHAPE_HEADROOM_TARGETS {
            forecasts.push(self.patchbay_rotating_forecast(offsets, eccentricities, Some(target), gains, dt, 30, None)?);
        }
        let forecasts: Vec<_> = forecasts.iter().map(Vec::as_slice).collect();
        let (index, counts) = shape_headroom_choice(RustComplex::new(x, y), velocity, &forecasts, excursion, dt)
            .map_err(|error| JsValue::from_str(&error))?;
        if !shape_retarget_due(counts[0], counts[index], ticks_since_retarget) {
            return Ok(None);
        }
        Ok(index.checked_sub(1).map(|index| SHAPE_HEADROOM_TARGETS[index].to_vec()))
    }

    fn patchbay_rotating_forecast(
        &mut self, offsets: &[f64], eccentricities: &[f64], shape: Option<&[f64]>,
        gains: &[f64], dt: f64, ticks: usize,
        mut transition: Option<runtime_core::patchbay_tutorial::SourceShapeTransition>,
    ) -> Result<Vec<[f64; 2]>, JsValue> {
        let pair = |values: &[f64]| -> Result<[f64; 2], JsValue> {
            values.try_into().map_err(|_| JsValue::from_str("Expected a pair"))
        };
        if !dt.is_finite() || dt <= 0.0 || ticks > 128 {
            return Err(JsValue::from_str("Invalid forecast horizon"));
        }
        let offsets = pair(offsets)?;
        let eccentricities = pair(eccentricities)?.map(Some);
        let gains = pair(gains)?;
        let Some(rates) = self.patchbay_binding.as_ref()
            .and_then(|binding| binding.display_phase_rates(&self.inner))
            .filter(|_| !self.patchbay_rms.is_some_and(|rms| rms <= 1e-8))
        else {
            return Ok(Vec::new());
        };
        let flattening = self.patchbay_relationship_flattening();
        let replacement = self.patchbay_replacement_gains();
        let mut forecast = Vec::with_capacity(ticks);
        for tick in 0..ticks {
            let elapsed = (tick + usize::from(transition.is_some())) as f64 * dt;
            let phases = rates.map(|sample| sample.map(|(phase, hz)| {
                phase + std::f64::consts::TAU * hz * elapsed
            }));
            let next_shape = if let Some(transition) = &mut transition {
                let [[a, x], [b, y]] = transition.advance(dt)
                    .ok_or_else(|| JsValue::from_str("Invalid source shape forecast timestep"))?;
                Some([a, x, b, y])
            } else {
                None
            };
            let [ax, ay, bx, by] = self.render_patchbay_vectors(
                phases, offsets, eccentricities, next_shape.as_ref().map(|values| values.as_slice()).or(shape),
                flattening, &replacement,
            )?;
            let command = runtime_core::patchbay_tutorial::rotating_command(
                None, [[ax, ay], [bx, by]], gains, 0.15,
            ).ok_or_else(|| JsValue::from_str("Invalid forecast command"))?;
            forecast.push(command.requested);
        }
        Ok(forecast)
    }

    fn render_patchbay_vectors(
        &self, phases: [Option<f64>; 2], offsets: [f64; 2], eccentricities: [Option<f64>; 2],
        shape: Option<&[f64]>, flattening: f64, gains: &[f64],
    ) -> Result<[f64; 4], JsValue> {
        let [first, second] = phases;
        let [first_offset, second_offset] = offsets;
        let [first_eccentricity, second_eccentricity] = eccentricities;
        let vector = |phase, offset, eccentricity: Option<f64>| {
            runtime_core::patchbay_tutorial::kepler_display_vector(phase, offset, eccentricity.unwrap_or(0.0))
                .ok_or_else(|| JsValue::from_str("Invalid patch-bay Kepler articulation"))
        };
        let shape = shape.unwrap_or(&[1.0, 0.0, 1.0, 0.0]);
        let [a_aspect, a_orientation, b_aspect, b_orientation] = <[f64; 4]>::try_from(shape)
            .map_err(|_| JsValue::from_str("Expected an aspect and orientation per source"))?;
        let apply_shape = |input, aspect, orientation| {
            runtime_core::patchbay_tutorial::shape_display_vector(input, aspect, orientation)
                .ok_or_else(|| JsValue::from_str("Invalid patch-bay source shape"))
        };
        let [ax, ay] = apply_shape(vector(first, first_offset, first_eccentricity)?, a_aspect, a_orientation)?;
        let [bx, by] = apply_shape(vector(second, second_offset, second_eccentricity)?, b_aspect, b_orientation)?;
        let (a, b) = (gains[0], gains[1]);
        Ok([a * ax, a * ay * flattening, b * bx, b * by * flattening])
    }

    #[wasm_bindgen(js_name = "patchbayShiftedSamples")]
    pub fn patchbay_shifted_samples(&self, first_offset: f64, second_offset: f64) -> Vec<f64> {
        self.patchbay_display_phases()
            .map_or_else(Vec::new, |pair| pair.into_iter().zip([first_offset, second_offset])
                .zip(self.patchbay_replacement_gains())
                .map(|((phase, offset), gain)| gain * runtime_core::patchbay_tutorial::display_phase_vector(phase, offset)[0])
                .collect())
    }

    #[wasm_bindgen(js_name = "patchbayReplacementGains")]
    pub fn patchbay_replacement_gains(&self) -> Vec<f64> {
        self.patchbay_binding.as_ref().map_or([1.0; 2], |binding| binding.replacement_gains()).to_vec()
    }
    #[wasm_bindgen(js_name = "configurePatchbayRelationship")]
    pub fn configure_patchbay_relationship(&mut self, m: u32, n: u32, depth: f64) -> bool {
        let Some(articulation) = runtime_core::patchbay_tutorial::RelationshipArticulation::new([m, n], depth) else {
            return false;
        };
        self.patchbay_articulation = Some(articulation);
        true
    }

    #[wasm_bindgen(js_name = "patchbayRelationshipFlattening")]
    pub fn patchbay_relationship_flattening(&self) -> f64 {
        self.patchbay_articulation.as_ref().map_or(1.0, |articulation| articulation.flattening())
    }
    #[wasm_bindgen(js_name = "patchbayRelationshipDeviation")]
    pub fn patchbay_relationship_deviation(&self) -> f64 {
        self.patchbay_articulation.as_ref().map_or(0.0, |articulation| articulation.effective_deviation())
    }
    #[wasm_bindgen(js_name = "retargetPatchbayRelationshipDepth")]
    pub fn retarget_patchbay_relationship_depth(&mut self, depth: f64) -> bool {
        self.patchbay_articulation.as_mut().is_some_and(|articulation| articulation.retarget_depth(depth))
    }
    #[wasm_bindgen(js_name = "configurePatchbayAttackBands")]
    pub fn configure_patchbay_attack_bands(&mut self, a: usize, hz_a: f64, b: usize, hz_b: f64) -> bool {
        use runtime_core::patchbay_tutorial::AttackClock;
        if a == b || a >= 6 || b >= 6 || self.patchbay_articulation.is_none() {
            return false;
        }
        let (Some(first), Some(second)) = (AttackClock::new(hz_a), AttackClock::new(hz_b)) else {
            return false;
        };
        self.patchbay_attack_bands = Some([(a, first), (b, second)]);
        true
    }

    #[wasm_bindgen(js_name = "patchbayExcursion")]
    pub fn patchbay_excursion(&self, base: f64, depth: f64, adaptive: Option<bool>) -> Result<f64, JsValue> {
        runtime_core::patchbay_tutorial::envelope_excursion(base, depth, self.patchbay_rms.unwrap_or(0.0))
            .map(|value| if adaptive.unwrap_or(false) { value * self.patchbay_feedback.fraction() } else { value })
            .ok_or_else(|| JsValue::from_str("Invalid patch-bay RMS excursion"))
    }
    #[wasm_bindgen(js_name = "patchbayObserveThrottle")]
    pub fn patchbay_observe_throttle(&mut self, throttle: f64, limited: bool, dt: f64, geometry_blocked: Option<bool>, geometry_clipped: Option<bool>) {
        if !geometry_blocked.unwrap_or(false) && !geometry_clipped.unwrap_or(false) {
            self.patchbay_feedback.observe(throttle, limited, dt);
        }
    }

    #[wasm_bindgen(js_name = "patchbayRoleCandidatesJson")]
    pub fn patchbay_role_candidates_json(&mut self, time: f64) -> Result<String, JsValue> {
        model_io_json(&self.patchbay_candidates.observe(&self.inner, time))
    }
    #[wasm_bindgen(js_name = "patchbayRelationshipCandidatesJson")]
    pub fn patchbay_relationship_candidates_json(&self) -> Result<String, JsValue> {
        model_io_json(&runtime_core::patchbay_tutorial::relationship_candidates(&self.inner))
    }

    #[wasm_bindgen(js_name = "patchbayContinuityProposalsJson")]
    pub fn patchbay_continuity_proposals_json(&mut self, time: f64) -> Result<String, JsValue> {
        model_io_json(&self.patchbay_binding.as_mut()
            .map(|binding| binding.update_continuity(&self.inner, time)))
    }

    #[wasm_bindgen(js_name = "acceptPatchbayReplacement")]
    pub fn accept_patchbay_replacement(&mut self, slot: usize, id: u64) -> bool {
        self.patchbay_binding.as_mut().is_some_and(|binding| binding.accept_replacement(slot, id))
    }

    /// Rational relations among the currently observed modes (latest batch).
    #[wasm_bindgen]
    pub fn latest_relations(&self) -> JsValue {
        let relations = self.inner.latest_relations();
        serde_wasm_bindgen::to_value(&relations).unwrap_or(JsValue::NULL)
    }

    /// Number of currently confirmed modes.
    #[wasm_bindgen]
    pub fn num_modes(&self) -> usize {
        self.inner.num_modes()
    }

    /// Deterministic discontinuity reset.
    #[wasm_bindgen]
    pub fn reset(&mut self) {
        self.inner.reset();
        self.patchbay_binding = None;
        self.patchbay_articulation = None;
        self.patchbay_attack_bands = None;
        self.patchbay_rms = None;
        self.patchbay_feedback = Default::default();
    }

    fn patchbay_display_phases(&self) -> Option<[Option<f64>; 2]> {
        let phases = self.patchbay_binding.as_ref()?.display_phases(&self.inner)?;
        Some(if self.patchbay_rms.is_some_and(|rms| rms <= 1e-8) {
            [None, None]
        } else {
            phases
        })
    }

    fn patchbay_signal_phases(&self) -> Option<[Option<f64>; 2]> {
        self.patchbay_binding.as_ref().and_then(|binding| binding.phases(&self.inner))
            .map(|phases| if self.patchbay_rms.is_some_and(|rms| rms <= 1e-8) {
                [None, None]
            } else {
                phases
            })
    }

    fn modes_js(&self) -> Result<JsValue, JsValue> {
        let modes = self.inner.modes();
        serde_wasm_bindgen::to_value(&modes).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

impl Default for CycleBank {
    fn default() -> Self {
        Self::new().expect("canonical CycleBankConfig is valid")
    }
}

// ---------------------------------------------------------------------------
// Manifold physics (issue #106) — BROWSER surface.
//
// Mirrors the Python bindings so the browser can run the same differential
// geometry as the trainer. Rust remains canonical under ADR 0001.
// ---------------------------------------------------------------------------

/// Manifold configuration for the browser (issue #106).
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct ManifoldConfig {
    d_ref: f64,
    epsilon: f64,
    lambda_sq: f64,
    kappa: f64,
    mu: f64,
}

impl From<&ManifoldConfig> for RustManifoldConfig {
    fn from(c: &ManifoldConfig) -> RustManifoldConfig {
        RustManifoldConfig {
            d_ref: c.d_ref,
            epsilon: c.epsilon,
            lambda_sq: c.lambda_sq,
            kappa: c.kappa,
            mu: c.mu,
        }
    }
}

#[wasm_bindgen]
impl ManifoldConfig {
    #[wasm_bindgen(js_name = "manualFlightBowl")]
    pub fn manual_flight_bowl() -> ManifoldConfig {
        let config = RustManifoldConfig::manual_flight_bowl();
        ManifoldConfig::new(config.d_ref, config.epsilon, config.lambda_sq, config.kappa, config.mu)
    }

    /// Use the same defaults as OrbitController, without a second browser authority.
    pub fn defaults() -> ManifoldConfig {
        let config = RustManifoldConfig::default();
        Self::new(config.d_ref, config.epsilon, config.lambda_sq, config.kappa, config.mu)
    }

    #[wasm_bindgen(constructor)]
    pub fn new(d_ref: f64, epsilon: f64, lambda_sq: f64, kappa: f64, mu: f64) -> ManifoldConfig {
        ManifoldConfig {
            d_ref,
            epsilon,
            lambda_sq,
            kappa,
            mu,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn d_ref(&self) -> f64 {
        self.d_ref
    }
    #[wasm_bindgen(getter)]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }
    #[wasm_bindgen(getter)]
    pub fn lambda_sq(&self) -> f64 {
        self.lambda_sq
    }
    #[wasm_bindgen(getter)]
    pub fn kappa(&self) -> f64 {
        self.kappa
    }
    #[wasm_bindgen(getter)]
    pub fn mu(&self) -> f64 {
        self.mu
    }
}

/// Signed distance to the Mandelbrot boundary. Positive outside, negative inside.
#[wasm_bindgen]
pub fn manifold_signed_distance(real: f64, imag: f64) -> Result<f64, JsValue> {
    let c = RustComplex::new(real, imag);
    rust_signed_distance(c).map_err(|e| JsValue::from_str(&e))
}

/// Regularized distance rho(c) = sqrt(D^2 + epsilon^2).
#[wasm_bindgen]
pub fn manifold_regularized_distance(real: f64, imag: f64, epsilon: f64) -> Result<f64, JsValue> {
    let c = RustComplex::new(real, imag);
    rust_regularized_distance(c, epsilon).map_err(|e| JsValue::from_str(&e))
}

/// Mandelbrot scale sigma(c) = log2(d_ref / rho(c)).
#[wasm_bindgen]
pub fn manifold_mandelbrot_scale(real: f64, imag: f64, config: &ManifoldConfig) -> Result<f64, JsValue> {
    let c = RustComplex::new(real, imag);
    rust_mandelbrot_scale(c, &config.into()).map_err(|e| JsValue::from_str(&e))
}

/// Scale gradient ∇sigma(c) = (∂sigma/∂x, ∂sigma/∂y). Returns [gx, gy].
#[wasm_bindgen]
pub fn manifold_scale_gradient(real: f64, imag: f64, config: &ManifoldConfig) -> Result<Vec<f64>, JsValue> {
    let c = RustComplex::new(real, imag);
    let (gx, gy) = rust_scale_gradient(c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    Ok(vec![gx, gy])
}

/// Scale Hessian [[sigma_xx, sigma_xy], [sigma_xy, sigma_yy]].
/// Returns a flat JS array [xx, xy, xy, yy].
#[wasm_bindgen]
pub fn manifold_scale_hessian(real: f64, imag: f64, config: &ManifoldConfig) -> Result<Array, JsValue> {
    let c = RustComplex::new(real, imag);
    let h = rust_scale_hessian(c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    let arr = Array::new();
    arr.push(&JsValue::from_f64(h[0][0]));
    arr.push(&JsValue::from_f64(h[0][1]));
    arr.push(&JsValue::from_f64(h[1][0]));
    arr.push(&JsValue::from_f64(h[1][1]));
    Ok(arr)
}

/// Scale-relative induced metric
/// G(c) = rho^-2 I + lambda^2 * grad_sigma * grad_sigma^T.
/// Returns a flat JS array [g11, g12, g12, g22].
#[wasm_bindgen]
pub fn manifold_induced_metric(real: f64, imag: f64, config: &ManifoldConfig) -> Result<Array, JsValue> {
    let c = RustComplex::new(real, imag);
    let g = rust_induced_metric(c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    let arr = Array::new();
    arr.push(&JsValue::from_f64(g[0][0]));
    arr.push(&JsValue::from_f64(g[0][1]));
    arr.push(&JsValue::from_f64(g[1][0]));
    arr.push(&JsValue::from_f64(g[1][1]));
    Ok(arr)
}

/// Kinetic energy K = 1/2 v^T G v.
#[wasm_bindgen]
pub fn manifold_kinetic_energy(
    vx: f64,
    vy: f64,
    real: f64,
    imag: f64,
    config: &ManifoldConfig,
) -> Result<f64, JsValue> {
    let c = RustComplex::new(real, imag);
    rust_kinetic_energy((vx, vy), c, &config.into()).map_err(|e| JsValue::from_str(&e))
}

/// Native potential U = kappa * sigma(c).
#[wasm_bindgen]
pub fn manifold_potential_energy(real: f64, imag: f64, config: &ManifoldConfig) -> Result<f64, JsValue> {
    let c = RustComplex::new(real, imag);
    rust_potential_energy(c, &config.into()).map_err(|e| JsValue::from_str(&e))
}

/// Total mechanical energy E = K + U_sigma + U_wall.
#[wasm_bindgen]
pub fn manifold_total_energy(
    vx: f64,
    vy: f64,
    real: f64,
    imag: f64,
    config: &ManifoldConfig,
) -> Result<f64, JsValue> {
    let c = RustComplex::new(real, imag);
    rust_total_energy((vx, vy), c, &config.into()).map_err(|e| JsValue::from_str(&e))
}

/// Christoffel symbols Gamma^i_jk. Returns a flat JS array of 8 values:
/// [Gamma^0_00, Gamma^0_01, Gamma^0_10, Gamma^0_11, Gamma^1_00, Gamma^1_01, Gamma^1_10, Gamma^1_11].
#[wasm_bindgen]
pub fn manifold_christoffel_symbols(real: f64, imag: f64, config: &ManifoldConfig) -> Result<Array, JsValue> {
    let c = RustComplex::new(real, imag);
    let g = rust_christoffel_symbols(c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    let arr = Array::new();
    arr.push(&JsValue::from_f64(g[0][0][0]));
    arr.push(&JsValue::from_f64(g[0][0][1]));
    arr.push(&JsValue::from_f64(g[0][1][0]));
    arr.push(&JsValue::from_f64(g[0][1][1]));
    arr.push(&JsValue::from_f64(g[1][0][0]));
    arr.push(&JsValue::from_f64(g[1][0][1]));
    arr.push(&JsValue::from_f64(g[1][1][0]));
    arr.push(&JsValue::from_f64(g[1][1][1]));
    Ok(arr)
}

/// Geodesic acceleration term: Gamma^i_jk v^j v^k. Returns [ax, ay].
#[wasm_bindgen]
pub fn manifold_geodesic_acceleration(
    vx: f64,
    vy: f64,
    real: f64,
    imag: f64,
    config: &ManifoldConfig,
) -> Result<Vec<f64>, JsValue> {
    let c = RustComplex::new(real, imag);
    let (ax, ay) = rust_geodesic_acceleration((vx, vy), c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    Ok(vec![ax, ay])
}

/// Generalized potential force covector: Q_potential = -grad U = -kappa grad sigma.
/// Returns [Qx, Qy]. This is a covector, not a coordinate acceleration; convert
/// with `manifold_apply_generalized_force`.
#[wasm_bindgen]
pub fn manifold_potential_force(real: f64, imag: f64, config: &ManifoldConfig) -> Result<Vec<f64>, JsValue> {
    let c = RustComplex::new(real, imag);
    let (fx, fy) = rust_potential_force(c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    Ok(vec![fx, fy])
}

/// Convert a generalized force covector to coordinate acceleration: a = G^{-1} Q.
/// Returns [ax, ay]. This is the single place G^{-1} maps a covector to acceleration.
#[wasm_bindgen]
pub fn manifold_apply_generalized_force(
    qx: f64,
    qy: f64,
    real: f64,
    imag: f64,
    config: &ManifoldConfig,
) -> Result<Vec<f64>, JsValue> {
    let c = RustComplex::new(real, imag);
    let (ax, ay) = rust_apply_generalized_force((qx, qy), c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    Ok(vec![ax, ay])
}

/// Metric-consistent isotropic drag covector: Q_drag = -beta G v. Returns [Qx, Qy].
/// This is a covector, not a coordinate acceleration; its power P = v^T Q_drag <= 0.
#[wasm_bindgen]
pub fn manifold_drag_force(
    vx: f64,
    vy: f64,
    real: f64,
    imag: f64,
    beta: f64,
    config: &ManifoldConfig,
) -> Result<Vec<f64>, JsValue> {
    let c = RustComplex::new(real, imag);
    let (qx, qy) = rust_drag_force((vx, vy), c, beta, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    Ok(vec![qx, qy])
}

/// Embedding q(c) = (x, y, sigma(c)). Returns [x, y, sigma].
#[wasm_bindgen]
pub fn manifold_embedding(real: f64, imag: f64, config: &ManifoldConfig) -> Result<Array, JsValue> {
    let c = RustComplex::new(real, imag);
    let (x, y, s) = rust_embedding(c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    let arr = Array::new();
    arr.push(&JsValue::from_f64(x));
    arr.push(&JsValue::from_f64(y));
    arr.push(&JsValue::from_f64(s));
    Ok(arr)
}

/// Jacobian J_q(c) = ∂q/∂(x,y) as a 3×2 matrix. Returns flat array [1,0,0,1,sigma_x,sigma_y].
#[wasm_bindgen]
pub fn manifold_jacobian(real: f64, imag: f64, config: &ManifoldConfig) -> Result<Array, JsValue> {
    let c = RustComplex::new(real, imag);
    let j = rust_jacobian(c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    let arr = Array::new();
    for row in j { for v in row { arr.push(&JsValue::from_f64(v)); } }
    Ok(arr)
}

/// Embedded velocity q_dot = J_q(c) v. Returns [vx, vy, sigma_dot].
#[wasm_bindgen]
pub fn manifold_q_dot(vx: f64, vy: f64, real: f64, imag: f64, config: &ManifoldConfig) -> Result<Array, JsValue> {
    let c = RustComplex::new(real, imag);
    let (qx, qy, qz) = rust_q_dot(c, (vx, vy), &config.into()).map_err(|e| JsValue::from_str(&e))?;
    let arr = Array::new();
    arr.push(&JsValue::from_f64(qx));
    arr.push(&JsValue::from_f64(qy));
    arr.push(&JsValue::from_f64(qz));
    Ok(arr)
}

/// Time derivative of Mandelbrot scale: sigma_dot = ∇sigma·v. No independent v_sigma.
#[wasm_bindgen]
pub fn manifold_sigma_dot(vx: f64, vy: f64, real: f64, imag: f64, config: &ManifoldConfig) -> Result<f64, JsValue> {
    let c = RustComplex::new(real, imag);
    rust_sigma_dot(c, (vx, vy), &config.into()).map_err(|e| JsValue::from_str(&e))
}

/// Unsigned geometric distance d(c) = |D(c)|. Distinct from S sensitivity.
#[wasm_bindgen]
pub fn manifold_unsigned_distance(real: f64, imag: f64) -> Result<f64, JsValue> {
    let c = RustComplex::new(real, imag);
    rust_unsigned_distance(c).map_err(|e| JsValue::from_str(&e))
}

/// Semi-implicit Euler integration step for manifold dynamics.
///
/// Integrates: r_ddot + Gamma(r_dot, r_dot) = -G^{-1}∇U + G^{-1}Q
///
/// Returns [new_re, new_im, new_vx, new_vy, kinetic, potential, total, delta_total, delta_kinetic].
#[wasm_bindgen]
pub fn manifold_integrate_step(
    c_re: f64,
    c_im: f64,
    vx: f64,
    vy: f64,
    qx: f64,
    qy: f64,
    beta: f64,
    dt: f64,
    config: &ManifoldConfig,
) -> Result<Vec<f64>, JsValue> {
    let c = RustComplex::new(c_re, c_im);
    let (c_new, v_new, info) = rust_integrate_step(
        c,
        (vx, vy),
        (qx, qy),
        beta,
        dt,
        &config.into(),
    )
    .map_err(|e| JsValue::from_str(&e))?;
    Ok(vec![
        c_new.re,
        c_new.im,
        v_new.0,
        v_new.1,
        info.kinetic,
        info.potential,
        info.total,
        info.delta_total,
        info.delta_kinetic,
    ])
}

// ---------------------------------------------------------------------------
// Controls v2 (issue #107) — BROWSER surface.
//
// The same Rust ControlsV2 the trainer uses via PyO3. This fulfills the
// binding-symmetry gate (see shared/canonical_surfaces.json) and makes the
// 13-channel contract reachable from both surfaces via their real public
// seams (ADR 0001).
// ---------------------------------------------------------------------------

#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct MotionControls {
    direction_x: f64,
    direction_y: f64,
    throttle: f64,
    brake: f64,
    grip: f64,
    impulse: f64,
}

#[wasm_bindgen]
impl MotionControls {
    #[wasm_bindgen(constructor)]
    pub fn new(
        direction_x: f64,
        direction_y: f64,
        throttle: f64,
        brake: f64,
        grip: f64,
        impulse: f64,
    ) -> MotionControls {
        MotionControls { direction_x, direction_y, throttle, brake, grip, impulse }
    }

    #[wasm_bindgen(getter)]
    pub fn direction_x(&self) -> f64 { self.direction_x }
    #[wasm_bindgen(setter)]
    pub fn set_direction_x(&mut self, v: f64) { self.direction_x = v; }
    #[wasm_bindgen(getter)]
    pub fn direction_y(&self) -> f64 { self.direction_y }
    #[wasm_bindgen(setter)]
    pub fn set_direction_y(&mut self, v: f64) { self.direction_y = v; }
    #[wasm_bindgen(getter)]
    pub fn throttle(&self) -> f64 { self.throttle }
    #[wasm_bindgen(setter)]
    pub fn set_throttle(&mut self, v: f64) { self.throttle = v; }
    #[wasm_bindgen(getter)]
    pub fn brake(&self) -> f64 { self.brake }
    #[wasm_bindgen(setter)]
    pub fn set_brake(&mut self, v: f64) { self.brake = v; }
    #[wasm_bindgen(getter)]
    pub fn grip(&self) -> f64 { self.grip }
    #[wasm_bindgen(setter)]
    pub fn set_grip(&mut self, v: f64) { self.grip = v; }
    #[wasm_bindgen(getter)]
    pub fn impulse(&self) -> f64 { self.impulse }
    #[wasm_bindgen(setter)]
    pub fn set_impulse(&mut self, v: f64) { self.impulse = v; }

    pub fn clamped(&self) -> MotionControls {
        let inner: RustMotionControls = self.clone().into();
        inner.clamped().into()
    }

    pub fn drive_magnitude(&self) -> f64 {
        let inner: RustMotionControls = self.clone().into();
        inner.drive_magnitude()
    }

    pub fn friction_beta(&self) -> f64 {
        let inner: RustMotionControls = self.clone().into();
        inner.friction_beta()
    }
}

impl From<RustMotionControls> for MotionControls {
    fn from(m: RustMotionControls) -> Self {
        Self { direction_x: m.direction[0], direction_y: m.direction[1], throttle: m.throttle, brake: m.brake, grip: m.grip, impulse: m.impulse }
    }
}
impl From<MotionControls> for RustMotionControls {
    fn from(m: MotionControls) -> RustMotionControls {
        RustMotionControls { direction: [m.direction_x, m.direction_y], throttle: m.throttle, brake: m.brake, grip: m.grip, impulse: m.impulse }.clamped()
    }
}

#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct JuliaViewControls {
    zoom_delta: f64,
    rotation_delta: f64,
    hue_delta: f64,
    chroma_delta: f64,
    lightness_delta: f64,
    accent_delta: f64,
    harmony_shift: f64,
}

#[wasm_bindgen]
impl JuliaViewControls {
    #[wasm_bindgen(constructor)]
    pub fn new(
        zoom_delta: f64,
        rotation_delta: f64,
        hue_delta: f64,
        chroma_delta: f64,
        lightness_delta: f64,
        accent_delta: f64,
        harmony_shift: f64,
    ) -> JuliaViewControls {
        JuliaViewControls { zoom_delta, rotation_delta, hue_delta, chroma_delta, lightness_delta, accent_delta, harmony_shift }
    }

    #[wasm_bindgen(getter)]
    pub fn zoom_delta(&self) -> f64 { self.zoom_delta }
    #[wasm_bindgen(setter)]
    pub fn set_zoom_delta(&mut self, v: f64) { self.zoom_delta = v; }
    #[wasm_bindgen(getter)]
    pub fn rotation_delta(&self) -> f64 { self.rotation_delta }
    #[wasm_bindgen(setter)]
    pub fn set_rotation_delta(&mut self, v: f64) { self.rotation_delta = v; }
    #[wasm_bindgen(getter)]
    pub fn hue_delta(&self) -> f64 { self.hue_delta }
    #[wasm_bindgen(setter)]
    pub fn set_hue_delta(&mut self, v: f64) { self.hue_delta = v; }
    #[wasm_bindgen(getter)]
    pub fn chroma_delta(&self) -> f64 { self.chroma_delta }
    #[wasm_bindgen(setter)]
    pub fn set_chroma_delta(&mut self, v: f64) { self.chroma_delta = v; }
    #[wasm_bindgen(getter)]
    pub fn lightness_delta(&self) -> f64 { self.lightness_delta }
    #[wasm_bindgen(setter)]
    pub fn set_lightness_delta(&mut self, v: f64) { self.lightness_delta = v; }
    #[wasm_bindgen(getter)]
    pub fn accent_delta(&self) -> f64 { self.accent_delta }
    #[wasm_bindgen(setter)]
    pub fn set_accent_delta(&mut self, v: f64) { self.accent_delta = v; }
    #[wasm_bindgen(getter)]
    pub fn harmony_shift(&self) -> f64 { self.harmony_shift }
    #[wasm_bindgen(setter)]
    pub fn set_harmony_shift(&mut self, v: f64) { self.harmony_shift = v; }

    pub fn clamped(&self) -> JuliaViewControls {
        let inner: RustJuliaViewControls = self.clone().into();
        inner.clamped().into()
    }
}

impl From<RustJuliaViewControls> for JuliaViewControls {
    fn from(v: RustJuliaViewControls) -> Self {
        Self { zoom_delta: v.zoom_delta, rotation_delta: v.rotation_delta, hue_delta: v.hue_delta, chroma_delta: v.chroma_delta, lightness_delta: v.lightness_delta, accent_delta: v.accent_delta, harmony_shift: v.harmony_shift }
    }
}
impl From<JuliaViewControls> for RustJuliaViewControls {
    fn from(v: JuliaViewControls) -> RustJuliaViewControls {
        RustJuliaViewControls { zoom_delta: v.zoom_delta, rotation_delta: v.rotation_delta, hue_delta: v.hue_delta, chroma_delta: v.chroma_delta, lightness_delta: v.lightness_delta, accent_delta: v.accent_delta, harmony_shift: v.harmony_shift }.clamped()
    }
}

#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct ControlsV2 {
    motion: MotionControls,
    view: JuliaViewControls,
}

#[wasm_bindgen]
impl ControlsV2 {
    #[wasm_bindgen(constructor)]
    pub fn new(motion: MotionControls, view: JuliaViewControls) -> ControlsV2 {
        ControlsV2 { motion, view }
    }

    #[wasm_bindgen(getter)]
    pub fn motion(&self) -> MotionControls { self.motion.clone() }
    #[wasm_bindgen(setter)]
    pub fn set_motion(&mut self, v: MotionControls) { self.motion = v; }
    #[wasm_bindgen(getter)]
    pub fn view(&self) -> JuliaViewControls { self.view.clone() }
    #[wasm_bindgen(setter)]
    pub fn set_view(&mut self, v: JuliaViewControls) { self.view = v; }

    pub fn clamped(&self) -> ControlsV2 {
        let inner: RustControlsV2 = self.clone().into();
        inner.clamped().into()
    }

    pub fn to_model_output(&self) -> Vec<f64> {
        let inner: RustControlsV2 = self.clone().into();
        inner.to_model_output()
    }

    #[wasm_bindgen(js_name = "fromModelOutput")]
    pub fn from_model_output(output: Vec<f64>) -> Result<ControlsV2, JsValue> {
        RustControlsV2::from_model_output(&output).map(|c| c.into()).map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen(js_name = "modelOutputOrder")]
    pub fn model_output_order() -> Vec<JsValue> {
        RustControlsV2::model_output_order().into_iter().map(|s| JsValue::from_str(s)).collect()
    }
}

impl From<RustControlsV2> for ControlsV2 {
    fn from(c: RustControlsV2) -> Self {
        Self { motion: c.motion.into(), view: c.view.into() }
    }
}
impl From<ControlsV2> for RustControlsV2 {
    fn from(c: ControlsV2) -> RustControlsV2 {
        RustControlsV2 { motion: c.motion.into(), view: c.view.into() }.clamped()
    }
}

#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct ColorIntent {
    anchor_hue: f64,
    chroma: f64,
    lightness: f64,
    harmony: String,
    accent_weight: f64,
}

#[wasm_bindgen]
impl ColorIntent {
    #[wasm_bindgen(constructor)]
    pub fn new(anchor_hue: f64, chroma: f64, lightness: f64, harmony: String, accent_weight: f64) -> ColorIntent {
        ColorIntent { anchor_hue, chroma, lightness, harmony, accent_weight }
    }

    #[wasm_bindgen(getter)]
    pub fn anchor_hue(&self) -> f64 { self.anchor_hue }
    #[wasm_bindgen(setter)]
    pub fn set_anchor_hue(&mut self, v: f64) { self.anchor_hue = v; }
    #[wasm_bindgen(getter)]
    pub fn chroma(&self) -> f64 { self.chroma }
    #[wasm_bindgen(setter)]
    pub fn set_chroma(&mut self, v: f64) { self.chroma = v; }
    #[wasm_bindgen(getter)]
    pub fn lightness(&self) -> f64 { self.lightness }
    #[wasm_bindgen(setter)]
    pub fn set_lightness(&mut self, v: f64) { self.lightness = v; }
    #[wasm_bindgen(getter)]
    pub fn harmony(&self) -> String { self.harmony.clone() }
    #[wasm_bindgen(setter)]
    pub fn set_harmony(&mut self, v: String) { self.harmony = v; }
    #[wasm_bindgen(getter)]
    pub fn accent_weight(&self) -> f64 { self.accent_weight }
    #[wasm_bindgen(setter)]
    pub fn set_accent_weight(&mut self, v: f64) { self.accent_weight = v; }
}

impl From<RustColorIntent> for ColorIntent {
    fn from(c: RustColorIntent) -> Self {
        Self { anchor_hue: c.anchor_hue, chroma: c.chroma, lightness: c.lightness, harmony: c.harmony.name().to_string(), accent_weight: c.accent_weight }
    }
}
impl From<ColorIntent> for RustColorIntent {
    fn from(c: ColorIntent) -> RustColorIntent {
        let harmony = match c.harmony.as_str() {
            "monochrome" => RustHarmony::Monochrome,
            "opponent" => RustHarmony::Opponent,
            _ => RustHarmony::Analogous,
        };
        RustColorIntent { anchor_hue: c.anchor_hue, chroma: c.chroma, lightness: c.lightness, harmony, accent_weight: c.accent_weight }.clamped()
    }
}

#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct JuliaViewState {
    zoom: f64,
    rotation: f64,
    color: ColorIntent,
    harmony_cooldown: u32,
    harmony_armed: bool,
}

#[wasm_bindgen]
impl JuliaViewState {
    #[wasm_bindgen(constructor)]
    pub fn new(zoom: f64, rotation: f64, color: Option<ColorIntent>, harmony_cooldown: u32, harmony_armed: bool) -> JuliaViewState {
        JuliaViewState { zoom, rotation, color: color.unwrap_or_else(|| RustColorIntent::default().into()), harmony_cooldown, harmony_armed }
    }

    #[wasm_bindgen(getter)]
    pub fn zoom(&self) -> f64 { self.zoom }
    #[wasm_bindgen(setter)]
    pub fn set_zoom(&mut self, v: f64) { self.zoom = v; }
    #[wasm_bindgen(getter)]
    pub fn rotation(&self) -> f64 { self.rotation }
    #[wasm_bindgen(setter)]
    pub fn set_rotation(&mut self, v: f64) { self.rotation = v; }
    #[wasm_bindgen(getter)]
    pub fn color(&self) -> ColorIntent { self.color.clone() }
    #[wasm_bindgen(setter)]
    pub fn set_color(&mut self, v: ColorIntent) { self.color = v; }
    #[wasm_bindgen(getter)]
    pub fn harmony_cooldown(&self) -> u32 { self.harmony_cooldown }
    #[wasm_bindgen(setter)]
    pub fn set_harmony_cooldown(&mut self, v: u32) { self.harmony_cooldown = v; }
    #[wasm_bindgen(getter)]
    pub fn harmony_armed(&self) -> bool { self.harmony_armed }
    #[wasm_bindgen(setter)]
    pub fn set_harmony_armed(&mut self, v: bool) { self.harmony_armed = v; }

    #[wasm_bindgen(js_name = "applyControls")]
    pub fn apply_controls(&mut self, controls: &JuliaViewControls) {
        let mut inner: RustJuliaViewState = self.clone().into();
        inner.apply_controls(controls.clone().into());
        *self = inner.into();
    }

    pub fn clamped(&self) -> JuliaViewState {
        let inner: RustJuliaViewState = self.clone().into();
        inner.clamped().into()
    }
}

impl From<RustJuliaViewState> for JuliaViewState {
    fn from(s: RustJuliaViewState) -> Self {
        Self { zoom: s.zoom, rotation: s.rotation, color: s.color.into(), harmony_cooldown: s.harmony_cooldown, harmony_armed: s.harmony_armed }
    }
}
impl From<JuliaViewState> for RustJuliaViewState {
    fn from(s: JuliaViewState) -> RustJuliaViewState {
        RustJuliaViewState { zoom: s.zoom, rotation: s.rotation, color: s.color.into(), harmony_cooldown: s.harmony_cooldown, harmony_armed: s.harmony_armed }.clamped()
    }
}

// Controls-driven manifold step (destination physics seam for #107) exposed to JS for parity and
// visualization. Returns [new_re, new_im, new_vx, new_vy, kinetic, potential, total, delta_total, delta_kinetic].
#[wasm_bindgen(js_name = "controlsIntegrateStep")]
pub fn controls_integrate_step(
    c_re: f64,
    c_im: f64,
    vx: f64,
    vy: f64,
    motion: &MotionControls,
    dt: f64,
    config: &ManifoldConfig,
) -> Result<Vec<f64>, JsValue> {
    let c = RustComplex::new(c_re, c_im);
    let (c_new, v_new, info) = runtime_core::controls::integrate_motion_controls(c, (vx, vy), &motion.clone().into(), dt, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    Ok(vec![c_new.re, c_new.im, v_new.0, v_new.1, info.kinetic, info.potential, info.total, info.delta_total, info.delta_kinetic])
}

#[wasm_bindgen(js_name = "motionDriveCovector")]
pub fn motion_drive_covector(
    c_re: f64,
    c_im: f64,
    motion: &MotionControls,
    config: &ManifoldConfig,
) -> Result<Vec<f64>, JsValue> {
    let c = RustComplex::new(c_re, c_im);
    let cov = RustMotionControls::from(motion.clone()).drive_covector(c, &config.into()).map_err(|e| JsValue::from_str(&e))?;
    Ok(vec![cov.0, cov.1])
}

// ---------------------------------------------------------------------------
// DebugSnapshot (issue #111 Phase A) — BROWSER surface.
//
// Read-only diagnostic seam: Rust owns all semantics; the browser only
// renders. Snapshot creation never mutates runtime state. Wire format is
// camelCase serde, matching the PyO3 surface and the AnalysisTick parity
// convention.
// ---------------------------------------------------------------------------

#[wasm_bindgen(typescript_custom_section)]
const TS_DEBUG_TYPES: &'static str = r#"
/** Version of the read-only DebugSnapshot contract (issue #111). */
export interface DebugSnapshotMeta {
    version: string;
    canonicalDt: number;
}
"#;

/// The DebugSnapshot contract version and canonical step cadence.
#[wasm_bindgen(js_name = "debugSnapshotMeta")]
pub fn debug_snapshot_meta() -> JsValue {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Meta {
        version: &'static str,
        canonical_dt: f64,
    }
    serde_wasm_bindgen::to_value(&Meta {
        version: DEBUG_SNAPSHOT_VERSION,
        canonical_dt: DEBUG_CANONICAL_DT,
    })
    .unwrap_or(JsValue::NULL)
}

/// Compare default-profile cockpit replays against a selected ambient target.
/// Position pairs and validity flags share one ordered list of recorded frames.
#[wasm_bindgen(js_name = "mapReplayNavigation")]
#[allow(clippy::too_many_arguments)]
pub fn map_replay_navigation(
    selected_route: u32,
    goal_x: f64,
    goal_y: f64,
    radius: f64,
    ranking_frame: u32,
    positions_xy: &[f64],
    valid_steps: &[u8],
    route_lengths: &[u32],
    first_velocities: &[f64],
) -> Result<JsValue, JsValue> {
    use runtime_core::map_navigation::{evaluate_map_navigation, MapRoute};

    let error = || JsValue::from_str("Map replay frames and route lengths do not match");
    if positions_xy.len() != valid_steps.len().saturating_mul(2)
        || first_velocities.len() != route_lengths.len().saturating_mul(2)
    {
        return Err(error());
    }
    let positions: Vec<_> = positions_xy.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
    let mut routes = Vec::with_capacity(route_lengths.len());
    let mut offset = 0_usize;
    for (&length, velocity) in route_lengths.iter().zip(first_velocities.chunks_exact(2)) {
        let next = offset.checked_add(length as usize).ok_or_else(error)?;
        routes.push(MapRoute {
            positions: positions.get(offset..next).ok_or_else(error)?,
            valid_steps: valid_steps.get(offset..next).ok_or_else(error)?,
            first_velocity: [velocity[0], velocity[1]],
        });
        offset = next;
    }
    if offset != positions.len() {
        return Err(error());
    }
    let report = evaluate_map_navigation(
        selected_route as usize,
        [goal_x, goal_y],
        radius,
        ranking_frame as usize,
        &RustManifoldConfig::default(),
        &routes,
    )
    .map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&report).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Build a read-only DebugSnapshot from explicit authoritative state.
///
/// `motion_raw` is the last raw (pre-clamp) MotionControls, or null before
/// the first step. `last_delta_total` is the last step's total-energy change
/// (NaN = none). Never mutates runtime state.
#[wasm_bindgen(js_name = "debugSnapshotFromState")]
#[allow(clippy::too_many_arguments)]
pub fn debug_snapshot_from_state(
    c_re: f64,
    c_im: f64,
    vx: f64,
    vy: f64,
    motion_raw: Option<MotionControls>,
    friction_beta: f64,
    friction_power: f64,
    manifold_drag: f64,
    config: &ManifoldConfig,
    last_delta_total: f64,
    time_seconds: f64,
) -> Result<JsValue, JsValue> {
    let last_action = motion_raw.map(|m| {
        // Build the RAW struct directly: the From impl clamps, which would
        // destroy the raw-vs-effective provenance this seam exists to expose
        // (same discipline as the PyO3 surface).
        let raw = RustMotionControls {
            direction: [m.direction_x, m.direction_y],
            throttle: m.throttle,
            brake: m.brake,
            grip: m.grip,
            impulse: m.impulse,
        };
        runtime_core::debug::LastAction {
            raw,
            friction_beta,
            friction_power,
        }
    });
    let delta = if last_delta_total.is_nan() {
        None
    } else {
        Some(last_delta_total)
    };
    let mut snap = runtime_core::debug::snapshot_from_state(
        RustComplex::new(c_re, c_im),
        (vx, vy),
        last_action,
        Some(manifold_drag),
        &config.into(),
        delta,
    )
    .map_err(|e| JsValue::from_str(&e))?;
    snap.time_seconds = time_seconds;
    serde_wasm_bindgen::to_value(&snap).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Sample an n x n terrain patch of the canonical embedding
/// Q(c) = (x, y, lambda*sigma(c)) centered at (cx, cy) with half-extent
/// `half` in c-space. Returns a camelCase JSON object:
/// { n, center, half, positions, signed, realm }.
#[wasm_bindgen(js_name = "debugTerrainPatch")]
pub fn debug_terrain_patch(
    cx: f64,
    cy: f64,
    half: f64,
    n: usize,
    config: &ManifoldConfig,
) -> Result<JsValue, JsValue> {
    let patch: RustTerrainPatch = runtime_core::debug::terrain_patch(cx, cy, half, n, &config.into())
        .map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&patch).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Deep-zoom unsigned distance field for the minimap (issue #111 feedback:
/// the minimap is a Mandelbrot deep zoom whose zoom level follows the
/// player). Resolution-unlimited escape-iteration estimator — resolves
/// structure at small scales. Returns one
/// unsigned distance per input point (0 inside the set).
#[wasm_bindgen(js_name = "deepZoomField")]
pub fn deep_zoom_field(re: Vec<f64>, im: Vec<f64>) -> Result<Vec<f32>, JsValue> {
    runtime_core::minimap::deep_zoom_field(&re, &im).map_err(|e| JsValue::from_str(&e))
}

/// Convenience: DebugSnapshot for an OrbitController's current state.
#[wasm_bindgen]
impl OrbitController {
    /// Read-only DebugSnapshot of the current authoritative state.
    #[wasm_bindgen(js_name = "debugSnapshot")]
    pub fn debug_snapshot(&self) -> Result<JsValue, JsValue> {
        let snap = self.inner.debug_snapshot().map_err(|e| JsValue::from_str(&e))?;
        serde_wasm_bindgen::to_value(&snap).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}
