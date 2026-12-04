//! Runtime core for FractalSync
//!
//! This crate centralises the implementation of three major parts of
//! FractalSync's audio pipeline:
//!
//! 1. **Geometry** – mathematical functions for computing positions on
//!    the Mandelbrot set’s lobes and bulbs.  These functions are
//!    shared between the offline Python backend and the browser.
//! 2. **Controller** – state management and orbit synthesis logic.
//!    This encapsulates the deterministic carrier orbit and the
//!    residual epicycle summation used to generate the final Julia
//!    parameter `c(t)`.
//! 3. **Feature Extraction** – low level audio analysis used to
//!    convert PCM audio into a sequence of features for the control
//!    model.  The Rust implementation mirrors the logic in
//!    `backend/src/audio_features.py`, allowing both training and
//!    inference to operate on identical feature vectors.  By
//!    standardising the sample rate at 48 kHz, drift between the
//!    browser and backend pipelines is eliminated.
//!
//! The crate exposes bindings via either Python (using pyo3) or
//! WebAssembly (using wasm‑bindgen) depending on the enabled
//! feature.  When neither binding feature is enabled the crate
//! provides pure Rust types which can be used by other Rust code.

pub mod geometry;
pub mod controller;
pub mod features;
pub mod timebase;
pub mod musical_transport;
pub mod musical_observables;
pub mod temporal_support;
pub mod project_musical;

pub mod julia_spiral_overlay;
#[cfg(feature = "experimental-analytic-band")]
pub mod analytic_band;
#[cfg(feature = "experimental-analytic-band")]
pub mod analytic_bank;
#[cfg(feature = "experimental-analytic-band")]
pub mod auditory_layout;
#[cfg(feature = "experimental-analytic-band")]
pub mod phase_harmonic;
pub mod cycle_bank;
pub mod two_source_gesture;
pub mod visual_metrics;
pub mod distance_field;
pub mod minimap;
pub mod geometry_provider;
pub mod intrinsic_bounds;
pub mod map_navigation;
pub mod shore_distance;
#[cfg(feature = "experimental-operational-field")]
pub mod operational_field;
#[cfg(feature = "experimental-operational-field")]
pub mod operational_engine;
pub mod manifold;
pub mod manifold_geometry;
pub mod direct_steering;
pub mod trajectory;
pub mod trajectory_io;
#[cfg(feature = "python")]
mod trajectory_python;
pub mod proxies;
pub mod controls;
pub mod cockpit_rope;
pub mod crossing_feasibility;
pub mod curriculum_feasibility;
pub mod debug;
pub mod hyperbolic;
pub mod model_io;
pub mod map_certificates;
#[cfg(feature = "experimental-sensitivity-atlas")]
pub mod sensitivity_atlas;

// Conditional bindings.  Only compile the Python or WASM API if the
// corresponding feature flag has been enabled.

#[cfg(feature = "python")]
pub mod pybindings;

#[cfg(all(feature = "python", feature = "experimental-operational-field"))]
mod operational_python;

#[cfg(feature = "wasm")]
pub mod wasm_bindings;

#[cfg(test)]
mod features_test;
pub mod patchbay_tutorial;
pub mod map_budget;

pub mod julia_landmark;
pub mod julia_camera;



pub mod choreography;
pub mod choreography_bridge;
pub mod choreography_bridge_six;
pub mod choreography_bridge_low;
pub mod choreography_bridge_thump;
pub mod choreography_bridge_anchor;
pub mod choreography_swing_start;
pub mod choreography_pinch_held_drift;
pub mod choreography_outro_destination;
pub mod choreography_chorus_sweeps;
pub mod choreography_human_runaway;
pub mod choreography_chorus2_solo_zoom;
pub mod choreography_finale_camera_warp;
pub mod choreography_finale_kick;
pub mod choreography_outro_roll_timing;
pub mod choreography_sawtooth;
pub mod historical_crossover;
pub mod choreography_verse2;
pub mod choreography_verse1_cyan;
pub mod choreography_verse1_magenta;
pub mod choreography_verse1_wander;
pub mod choreography_verse1_articulation;
pub mod choreography_verse_rest;
pub mod choreography_verse_palette;
pub mod choreography_verse2_relocate;
pub mod point_of_interest;
pub mod choreography_tracking;
pub mod inverse_branch;
pub mod seeded_inverse_branch;
pub mod choreography_fit;
pub mod choreography_solo1;
pub mod choreography_solo1_gains;
pub mod choreography_solo2_joint;
pub mod choreography_saturation_base;
pub mod choreography_human_hue;
pub mod choreography_chorus1;
pub mod choreography_chorus1_kick_zoom;
pub mod choreography_chorus1_leadin_kick;
pub mod choreography_global_brightness;
pub mod choreography_brightness_offset;
pub mod choreography_swing_zoom;
pub mod choreography_swing_center;
pub mod choreography_intro_zoom;
pub mod choreography_instrumental_zoom;
pub mod choreography_human_phase;
pub mod choreography_finale_phase_sweep;
pub mod choreography_solo2_phase;
pub mod choreography_outro_zoom_kick;
pub mod choreography_outro_pullback;
pub mod choreography_outro_seed;
pub mod choreography_post1_gain;
pub mod choreography_post2_arc;
pub mod choreography_post2_join;
pub mod choreography_post2_reactive;
pub mod choreography_intro_radial;
pub mod choreography_intro_angle;
pub mod choreography_pitstop_gains;
pub mod choreography_pinch_phase_mid;
pub mod choreography_chorus2_radial;
pub mod choreography_chorus2_kick_zoom;
pub mod choreography_pinch_seed_high;
pub mod choreography_outro_phase_gains;
pub mod choreography_gain_curve;
pub mod choreography_gradient_width;
pub mod choreography_palette_choice;
pub mod choreography_pre2_guitar_zoom;
pub mod choreography_path;
pub mod choreography_palette_modes;
pub mod choreography_video_echo;
pub mod choreography_offline_join;

pub mod choreography_live_roll;
pub mod choreography_swing_rotation;
pub mod choreography_bridge_phase_anchor;
pub mod choreography_bridge_zoom;
pub mod choreography_solo2_zoom;
pub mod choreography_solo2_rotation;
pub mod choreography_swing_tame;
pub mod choreography_swing_seed_curve;
pub mod choreography_solo2_phase_curve;
pub mod choreography_finale_brightness;
pub mod choreography_verse_brightness;
pub mod choreography_verse_brightness_eighth;
pub mod choreography_post2_brightness;
pub mod choreography_chorus2_brightness;
pub mod choreography_chorus1_post1_brightness;
pub mod choreography_instrumental_brightness;
pub mod choreography_post2_brightness_raw;
pub mod choreography_held_brightness;
pub mod choreography_swing_brightness;
pub mod choreography_instrumental_swell;
pub mod choreography_held_brightness_fade;
pub mod choreography_bridge_brightness_base;
pub mod choreography_chorus1_post1_brightness_base;
pub mod choreography_routing;
pub mod choreography_pre2_routing_fixture;

pub mod choreography_expression;
pub mod choreography_additive_routing;
pub mod choreography_routing_batch;
pub mod choreography_brightness_batch_adapter;
pub mod choreography_recorded_additive;
pub mod choreography_routing_partition;
pub mod choreography_brightness_partition;
pub mod choreography_chorus2_brightness_routing;
pub mod choreography_finale_brightness_routing;
pub mod choreography_chorus2_routing_fixture;

pub mod project;
pub mod project_audio;
pub mod project_permeability;
pub mod project_authoring;
pub mod project_map_path;
pub mod project_map_bezier;
pub mod project_map_spline;
pub mod project_map_drive;
pub mod project_scale_twist;
pub mod project_scale_twist_path;
pub mod project_map_authoring;
pub mod project_registry;
pub mod project_spline;
pub mod project_bezier;
pub mod project_bezier_authoring;
pub mod project_transport;

pub mod project_landmark_camera;

pub mod project_inverse_landmark;
pub mod project_landmark_validation;

pub mod project_landmark_atlas;

pub mod project_landmark_path;
