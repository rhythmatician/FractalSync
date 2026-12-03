//! Compile an immutable recorded rehearsal and explicit automation into a preview.
use runtime_core::choreography_chorus1_post1_brightness_base::{apply_chorus1_post1_brightness_base,Source as Chorus1Post1BrightnessBaseSource};
use runtime_core::choreography_bridge_brightness_base::{apply_bridge_brightness_base,Source as BridgeBrightnessBaseSource};
use runtime_core::choreography_held_brightness_fade::{apply_held_brightness_fade,Source as HeldBrightnessFadeSource};
use runtime_core::choreography_instrumental_swell::{apply_instrumental_swell_mid,Source as InstrumentalSwellSource};
use runtime_core::choreography_swing_brightness::{apply_swing_brightness_with_target,bridge_target_drive_trace,BridgeTarget as SwingBridgeBrightnessTarget,Source as SwingBrightnessSource};
use runtime_core::choreography_held_brightness::{apply_held_brightness_low,Source as HeldBrightnessSource};
use runtime_core::choreography_post2_brightness_raw::{apply_post2_brightness_raw_low,Source as Post2RawBrightnessSource};
use runtime_core::choreography_instrumental_brightness::{apply_instrumental_brightness_high,Source as InstrumentalBrightnessSource};
use runtime_core::choreography_chorus1_post1_brightness::{apply_chorus1_post1_brightness,Plan as Chorus1Post1Brightness,Source as Chorus1Post1BrightnessSource};
use runtime_core::choreography_chorus2_brightness::{apply_chorus2_brightness_high,Source as Chorus2BrightnessSource};
use runtime_core::choreography_finale_brightness::Gain as BrightnessGain;
use runtime_core::choreography_post2_brightness::{apply_post2_brightness_chaos,Plan as Post2BrightnessChaos,Source as Post2BrightnessSource};
use runtime_core::choreography_verse_brightness_eighth::{apply_verse_brightness_eighth,Plan as VerseBrightnessEighth,Source as VerseBrightnessEighthSource};
use runtime_core::choreography_verse_brightness::{apply_verse_brightness_low,Plan as VerseBrightnessLow,Source as VerseBrightnessSource};
use runtime_core::choreography_finale_brightness::{apply_finale_brightness_drives,Plan as FinaleBrightnessDrives,Source as FinaleBrightnessSource};
use runtime_core::choreography_solo2_zoom::{apply_early_static_zoom_curve,apply_intro_zoom_hold_curve,apply_solo1_zoom_curve,apply_solo2_zoom_curve,CurveSource as Solo2ZoomCurveSource};
use runtime_core::choreography_solo2_rotation::{apply_post1_saturation_curve,Post1SaturationCurveSource,apply_post2_saturation_curve,Post2SaturationCurveSource,apply_swing_saturation_curve,SwingSaturationCurveSource,apply_bridge_saturation_curve,BridgeSaturationCurveSource,apply_middle_saturation_curve,MiddleSaturationCurveSource,apply_finale_saturation_curve,FinaleSaturationCurveSource,apply_opening_saturation_curve,OpeningSaturationCurveSource,apply_human_hold_phase_curve,HumanHoldPhaseCurveSource,apply_bridge_phase_curve,BridgePhaseCurveSource,apply_pinch_rotation_curve,PinchCurveSource,apply_solo2_rotation_curve,CurveSource as Solo2RotationCurveSource};
use runtime_core::choreography_solo2_phase_curve::{apply_finale_phase_curve,apply_solo2_phase_curve,Plan as Solo2PhaseCurvePlan,Source as Solo2PhaseCurveSource};
use runtime_core::choreography_swing_seed_curve::{apply_outro_center_curve,apply_finale_center_curve,apply_bridge_center_curve,apply_opening_center_curve,OpeningCenterSource,apply_swing_seed_curve,Plan as SwingSeedCurvePlan,Source as SwingSeedCurveSource};
use runtime_core::choreography_swing_tame::{apply_swing_tame,Plan as SwingTamePlan,Source as SwingTameSource};
use runtime_core::choreography_solo2_zoom::apply_solo2_camera_live;
use runtime_core::choreography_bridge_zoom::{apply_bridge_zoom_live,BridgeZoomSource};
use runtime_core::choreography_bridge_phase_anchor::{apply_bridge_phase_anchor,BridgePhaseAnchorGain,BridgePhaseAnchorSource};
use runtime_core::choreography_swing_rotation::{apply_swing_rotation_live,SwingRotationSource};
use runtime_core::choreography_live_roll::LiveRollSource;
use runtime_core::choreography::{apply_automation_with_sources, crossover_targets, Automation};
use runtime_core::choreography_bridge::BridgeTrace;
use runtime_core::choreography_sawtooth::{apply_sawtooth, SawtoothTrace};
use runtime_core::choreography_tracking::{apply_recorded_tracking, TrackingTrace};
use runtime_core::choreography_chorus1::{apply_chorus1_gains,apply_chorus1_joint,apply_chorus1_joint_timeline,Chorus1GainTimeline, Chorus1Gains, Chorus1SourceTrace};
use runtime_core::choreography_global_brightness::{apply_global_brightness,apply_global_curve,GlobalBrightness};
use runtime_core::choreography_brightness_offset::{apply_brightness_offset,BrightnessOffset};
use runtime_core::choreography_swing_zoom::{apply_swing_zoom,SwingZoom};
use runtime_core::choreography_swing_center::{apply_swing_center,SwingCenter};
use runtime_core::choreography_intro_zoom::{apply_intro_zoom,IntroZoom};
use runtime_core::choreography_human_phase::{apply_human_phase,HumanPhase};
use runtime_core::choreography_gradient_width::{gradient_width_stream,GradientWidth};
use runtime_core::choreography_verse_palette::{verse_palette_tables,Source as VersePaletteSource,Verse as PaletteVerse};
use runtime_core::choreography_human_hue::human_hue_addition;
use runtime_core::choreography_palette_choice::{apply_palette_choice,PaletteChoice};
use runtime_core::choreography_finale_phase_sweep::{apply_finale_phase_sweep,FinalePhaseSweep};
use runtime_core::choreography_solo2_phase::{apply_solo2_phase,Solo2PhaseCycles};
use runtime_core::choreography_outro_zoom_kick::{apply_outro_zoom_kick,OutroZoomKick,OutroZoomKickTrace};
use runtime_core::choreography_outro_seed::{apply_outro_seed,OutroSeedGains,Source as OutroSeedSource};
use runtime_core::choreography_post1_gain::{apply_post1_gain,Post1Gain,Source as Post1GainSource,Entry as Post1Entry};
use runtime_core::choreography_intro_radial::{apply_intro_radial,IntroRadial,Source as IntroRadialSource};
use runtime_core::choreography_intro_angle::{apply_intro_joint,Angle as IntroAngle,OrbitSource as IntroOrbitSource,SwellSource as IntroSwellSource};
use runtime_core::choreography_pitstop_gains::{apply_pitstop_gains,PitstopGains,Source as PitstopSource};
use runtime_core::choreography_pinch_phase_mid::{apply_pinch_phase_mid,PinchPhaseMid,Source as PinchPhaseMidSource};
use runtime_core::choreography_chorus2_radial::{apply_chorus2_radial,Chorus2Radial,Source as Chorus2RadialSource};
use runtime_core::choreography_pinch_seed_high::{apply_pinch_seed_high,PinchSeedHigh,Source as PinchSeedHighSource};
use runtime_core::choreography_bridge_six::{apply_bridge_six,BridgeSixGain};
use runtime_core::choreography_bridge_low::{apply_bridge_low,BridgeLow,Source as BridgeLowSource};
use runtime_core::choreography_bridge_thump::{apply_bridge_thump,BridgeThump,Source as BridgeThumpSource};
use runtime_core::choreography_bridge_anchor::{apply_bridge_anchor,BridgeAnchor};
use runtime_core::choreography_swing_start::{apply_swing_start,SwingStart};
use runtime_core::choreography_pinch_held_drift::{apply_pinch_held_drift,PinchHeldDrift,Source as PinchHeldDriftSource};
use runtime_core::choreography_outro_destination::{apply_outro_destination,OutroDestination};
use runtime_core::choreography_chorus_sweeps::{apply_chorus_sweeps,ChorusSweeps};
use runtime_core::choreography_human_runaway::{apply_human_runaway,HumanRunaway,Source as HumanRunawaySource};
use runtime_core::choreography_chorus2_solo_zoom::{apply_chorus2_solo_zoom_full,Chorus2SoloZoom,Source as Chorus2ZoomSource};
use runtime_core::choreography_finale_camera_warp::{apply_finale_camera_warp,FinaleCameraWarp,Source as FinaleCameraWarpSource};
use runtime_core::choreography_outro_roll_timing::{apply_outro_roll_timing,OutroRollTiming};
use runtime_core::choreography_outro_pullback::{apply_outro_pullback,OutroPullback};
use runtime_core::choreography_finale_kick::{apply_finale_kick,FinaleKick,Source as FinaleKickSource};
use runtime_core::choreography_pre2_guitar_zoom::{apply_pre2_guitar_zoom,GuitarZoom,Source as Pre2GuitarZoomSource};
use runtime_core::choreography_chorus2_kick_zoom::{apply_chorus2_kick_zoom,KickZoom,PreSource as Chorus2KickPreSource};
use runtime_core::choreography_routing::{Document as RoutingDocument,FrameClock as RoutingFrameClock,FrameProjection as RoutingFrameProjection,Trace as RoutingTrace,SignalSample as RoutingSignalSample,resolve_pinned};
use runtime_core::choreography_pre2_routing_fixture::Pre2Fixture;
use runtime_core::choreography_chorus2_routing_fixture::Chorus2Fixture;
use runtime_core::choreography_chorus2_brightness_routing::Chorus2BrightnessFixture;
use runtime_core::choreography_brightness_partition::split as split_brightness;
use runtime_core::choreography_finale_brightness_routing::FinaleBrightnessFixture;
use runtime_core::choreography_recorded_additive::RecordedAdditiveFixture;
use runtime_core::choreography_brightness_batch_adapter::{held_spec,post2_spec};
use runtime_core::choreography_instrumental_zoom::{apply_instrumental_zoom,InstrumentalZoom,Source as InstrumentalZoomSource};
use runtime_core::choreography_chorus1_kick_zoom::{apply_chorus1_kick_zoom,KickZoom as Chorus1KickZoom,Source as Chorus1KickZoomSource};
use runtime_core::choreography_chorus1_leadin_kick::{apply_chorus1_leadin_kick,Kick as Chorus1LeadinKick,Source as Chorus1LeadinKickSource};
use runtime_core::choreography_verse1_cyan::{apply_verse1_cyan,Cyan as Verse1Cyan,Source as Verse1CyanSource};
use runtime_core::choreography_verse1_magenta::{apply_verse1_magenta,Magenta as Verse1Magenta,Source as Verse1MagentaSource};
use runtime_core::choreography_verse1_wander::{apply_verse1_wander,Wander as Verse1Wander,Source as Verse1WanderSource};
use runtime_core::choreography_verse1_articulation::{apply_verse1_articulation,Source as Verse1ArticulationSource};
use runtime_core::choreography_verse_rest::{apply_verse_rest,Source as VerseRestSource};
use runtime_core::choreography_post2_arc::{apply_post2_arc,ArcPower as Post2Arc,Radius as Post2Radius,Source as Post2ArcSource};
use runtime_core::choreography_post2_join::{apply_post2_join,apply_post2_joint,Join as Post2Join,Source as Post2JoinSource};
use runtime_core::choreography_post2_reactive::{apply_post2_reactive_joint,Source as Post2ReactiveSource};
use runtime_core::choreography_solo1_gains::{apply_solo1_gains,Source as Solo1GainsSource};
use runtime_core::choreography_solo2_joint::{apply_solo2_joint,Source as Solo2JointSource};
use runtime_core::choreography_saturation_base::{apply_saturation_base,SaturationBase};
use runtime_core::choreography_outro_phase_gains::{apply_outro_phase_gains,OutroPhaseGains};
use runtime_core::historical_crossover::{analyze_pcm, normalize_historical};
use serde::Deserialize;
use serde_json::Value;
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SwingRotationPlan { target:f64, reference_target:f64 }
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BridgeZoomPlan { target:f64, reference_target:f64 }
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Solo2ZoomPlan { target:f64, reference_target:f64 }
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Solo2RotationPlan { rate:f64, reference_rate:f64 }
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EarlyStaticZoomPlan { id:String, nodes:Vec<runtime_core::choreography_solo2_phase_curve::Node> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VersePalettePlan { verse1:[f64;5], verse2:[f64;5] }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HumanHuePlan { blue:f64, reference_blue:f64, orange:f64, reference_orange:f64 }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Post2Reactive { low:Verse1Cyan, high:Verse1Cyan }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Solo1Gains { cyan:Verse1Cyan, magenta:Verse1Cyan, radial:Verse1Cyan }
use std::fs;
use std::io::{self, Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreviewInput {
    automation: Automation,
    score: Value,
    bands: Option<String>,
    #[serde(default)]
    pcm: Option<Pcm>,
    #[serde(default)]
    retuned_bands: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    sample_rate: Option<f64>,
    #[serde(default)]
    bridge_trace: Option<BridgeTrace>,
    #[serde(default)]
    sawtooth_trace: Option<SawtoothTrace>,
    #[serde(default)]
    tracking_trace: Option<TrackingTrace>,
    #[serde(default)]
    chorus1_gains: Option<Chorus1Gains>,
    #[serde(default)]
    chorus1_timeline: Option<Chorus1GainTimeline>,
    #[serde(default)]
    chorus1_source_trace: Option<Chorus1SourceTrace>,
    #[serde(default)]
    verse2_replays: Option<Verse2Replays>,
    #[serde(default)]
    global_brightness: Vec<GlobalBrightness>,
    #[serde(default)]
    global_saturation: Vec<GlobalBrightness>,
    #[serde(default)]
    global_rotation: Vec<GlobalBrightness>,
    #[serde(default)]
    global_palette_phase: Vec<GlobalBrightness>,
    #[serde(default)]
    brightness_offset: Option<BrightnessOffset>,
    #[serde(default)]
    swing_zoom: Option<SwingZoom>,
    #[serde(default)]
    solo2_phase_curve: Option<Solo2PhaseCurvePlan>,
    #[serde(default)]
    solo2_rotation_curve: Option<Solo2PhaseCurvePlan>,
    #[serde(default)]
    solo2_zoom_curve: Option<Solo2PhaseCurvePlan>,
    #[serde(default)]
chorus1_post1_brightness_base: Option<BrightnessGain>,
#[serde(default)]
chorus1_post1_brightness_base_source: Option<Chorus1Post1BrightnessBaseSource>,
#[serde(default)]
bridge_brightness_base: Option<BrightnessGain>,
#[serde(default)]
bridge_brightness_base_source: Option<BridgeBrightnessBaseSource>,
#[serde(default)]
held_brightness_fade: Option<BrightnessGain>,
#[serde(default)]
held_brightness_fade_source: Option<HeldBrightnessFadeSource>,
#[serde(default)]
instrumental_swell_mid: Option<BrightnessGain>,
#[serde(default)]
instrumental_swell_mid_source: Option<InstrumentalSwellSource>,
#[serde(default)]
swing_brightness_low: Option<BrightnessGain>,
#[serde(default)]
swing_brightness_low_source: Option<SwingBrightnessSource>,
#[serde(default)]
swing_bridge_brightness_target: Option<SwingBridgeBrightnessTarget>,
#[serde(default)]
held_brightness_low: Option<BrightnessGain>,
#[serde(default)]
held_brightness_low_source: Option<HeldBrightnessSource>,
#[serde(default)]
post2_brightness_raw_low: Option<BrightnessGain>,
#[serde(default)]
post2_brightness_raw_low_source: Option<Post2RawBrightnessSource>,
#[serde(default)]
instrumental_brightness_high: Option<BrightnessGain>,
#[serde(default)]
instrumental_brightness_high_source: Option<InstrumentalBrightnessSource>,
#[serde(default)]
chorus1_post1_brightness: Option<Chorus1Post1Brightness>,
#[serde(default)]
chorus1_post1_brightness_source: Option<Chorus1Post1BrightnessSource>,
#[serde(default)]
chorus2_brightness_high: Option<BrightnessGain>,
#[serde(default)]
chorus2_brightness_high_source: Option<Chorus2BrightnessSource>,
#[serde(default)]
post2_brightness_chaos: Option<Post2BrightnessChaos>,
#[serde(default)]
post2_brightness_chaos_source: Option<Post2BrightnessSource>,
#[serde(default)]
verse_brightness_eighth: Option<VerseBrightnessEighth>,
#[serde(default)]
verse_brightness_eighth_source: Option<VerseBrightnessEighthSource>,
#[serde(default)]
verse_brightness_low: Option<VerseBrightnessLow>,
#[serde(default)]
verse_brightness_low_source: Option<VerseBrightnessSource>,
#[serde(default)]
finale_brightness_drives: Option<FinaleBrightnessDrives>,
#[serde(default)]
finale_brightness_drives_source: Option<FinaleBrightnessSource>,
#[serde(default)]
post1_saturation_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
post1_saturation_curve_source: Option<Post1SaturationCurveSource>,
#[serde(default)]
post2_saturation_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
post2_saturation_curve_source: Option<Post2SaturationCurveSource>,
#[serde(default)]
swing_saturation_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
swing_saturation_curve_source: Option<SwingSaturationCurveSource>,
#[serde(default)]
bridge_saturation_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
bridge_saturation_curve_source: Option<BridgeSaturationCurveSource>,
#[serde(default)]
middle_saturation_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
middle_saturation_curve_source: Option<MiddleSaturationCurveSource>,
#[serde(default)]
finale_saturation_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
finale_saturation_curve_source: Option<FinaleSaturationCurveSource>,
#[serde(default)]
opening_saturation_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
opening_saturation_curve_source: Option<OpeningSaturationCurveSource>,
#[serde(default)]
human_hold_phase_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
human_hold_phase_curve_source: Option<HumanHoldPhaseCurveSource>,
#[serde(default)]
bridge_phase_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
bridge_phase_curve_source: Option<BridgePhaseCurveSource>,
#[serde(default)]
outro_center_curve: Option<SwingSeedCurvePlan>,
#[serde(default)]
outro_center_curve_source: Option<OpeningCenterSource>,
#[serde(default)]
finale_center_curve: Option<SwingSeedCurvePlan>,
#[serde(default)]
finale_center_curve_source: Option<OpeningCenterSource>,
#[serde(default)]
bridge_center_curve: Option<SwingSeedCurvePlan>,
#[serde(default)]
bridge_center_curve_source: Option<OpeningCenterSource>,
#[serde(default)]
opening_center_curve: Option<SwingSeedCurvePlan>,
#[serde(default)]
opening_center_curve_source: Option<OpeningCenterSource>,
#[serde(default)]
pinch_rotation_curve: Option<Solo2PhaseCurvePlan>,
#[serde(default)]
pinch_rotation_curve_source: Option<PinchCurveSource>,
#[serde(default)]
    solo1_zoom_curve: Option<Solo2PhaseCurvePlan>,
    #[serde(default)]
    solo1_zoom_curve_source: Option<Solo2ZoomCurveSource>,
    #[serde(default)]
    intro_zoom_hold_curve: Option<Solo2PhaseCurvePlan>,
    #[serde(default)]
    early_static_zoom_curves: Vec<EarlyStaticZoomPlan>,
    #[serde(default)]
    early_static_zoom_sources: Vec<Solo2ZoomCurveSource>,
    #[serde(default)]
    intro_zoom_hold_curve_source: Option<Solo2ZoomCurveSource>,
    #[serde(default)]
    solo2_zoom_curve_source: Option<Solo2ZoomCurveSource>,
    #[serde(default)]
    solo2_rotation_curve_source: Option<Solo2RotationCurveSource>,
    #[serde(default)]
    finale_phase_curve: Option<Solo2PhaseCurvePlan>,
    #[serde(default)]
    finale_phase_curve_source: Option<Solo2PhaseCurveSource>,
    #[serde(default)]
    solo2_phase_curve_source: Option<Solo2PhaseCurveSource>,
    #[serde(default)]
    swing_tame: Option<SwingTamePlan>,
    #[serde(default)]
    swing_seed_curve: Option<SwingSeedCurvePlan>,
    #[serde(default)]
    swing_seed_curve_source: Option<SwingSeedCurveSource>,
    #[serde(default)]
    swing_tame_source: Option<SwingTameSource>,
    #[serde(default)]
    bridge_zoom: Option<BridgeZoomPlan>,
    #[serde(default)]
    solo2_zoom: Option<Solo2ZoomPlan>,
    #[serde(default)]
    solo2_rotation: Option<Solo2RotationPlan>,
    #[serde(default)]
    bridge_zoom_source: Option<BridgeZoomSource>,
    #[serde(default)]
    bridge_phase_anchor: Option<BridgePhaseAnchorGain>,
    #[serde(default)]
    bridge_phase_anchor_source: Option<BridgePhaseAnchorSource>,
    #[serde(default)]
    swing_rotation: Option<SwingRotationPlan>,
    #[serde(default)]
    swing_rotation_source: Option<SwingRotationSource>,
    #[serde(default)]
    swing_live_roll_source: Option<LiveRollSource>,
    #[serde(default)]
    swing_center: Option<SwingCenter>,
    #[serde(default)]
    intro_zoom: Option<IntroZoom>,
    #[serde(default)]
    human_phase: Option<HumanPhase>,
    #[serde(default)]
    gradient_width: Option<GradientWidth>,
    #[serde(default)]
    verse_palette: Option<VersePalettePlan>,
    #[serde(default)]
    verse_palette_source: Option<VersePaletteSource>,
    #[serde(default)]
    human_hue: Option<HumanHuePlan>,
    #[serde(default)]
    palette_mode: Option<PaletteChoice>,
    #[serde(default)]
    finale_phase_sweep: Option<FinalePhaseSweep>,
    #[serde(default)]
    solo2_phase_cycles: Option<Solo2PhaseCycles>,
    #[serde(default)]
    solo2_phase_response: Option<Vec<f64>>,
    #[serde(default)]
    outro_zoom_kick: Option<OutroZoomKick>,
    #[serde(default)]
    outro_zoom_kick_trace: Option<OutroZoomKickTrace>,
    #[serde(default)]
    outro_seed_gains: Option<OutroSeedGains>,
    #[serde(default)]
    outro_seed_source: Option<OutroSeedSource>,
    #[serde(default)]
    post1_orbit_gain: Option<Post1Gain>,
    #[serde(default)]
    post1_orbit_source: Option<Post1GainSource>,
    #[serde(default)]
    post1_entry_source: Option<Post1Entry>,
    #[serde(default)]
    intro_seed_radial: Option<IntroRadial>,
    #[serde(default)]
    intro_seed_radial_source: Option<IntroRadialSource>,
    #[serde(default)]
    intro_angle: Option<IntroAngle>,
    #[serde(default)]
    intro_orbit_source: Option<IntroOrbitSource>,
    #[serde(default)]
    intro_swell_source: Option<IntroSwellSource>,
    #[serde(default)]
    pitstop_gains: Option<PitstopGains>,
    #[serde(default)]
    pitstop_source: Option<PitstopSource>,
    #[serde(default)]
    pinch_phase_mid: Option<PinchPhaseMid>,
    #[serde(default)]
    pinch_phase_mid_source: Option<PinchPhaseMidSource>,
    #[serde(default)]
    chorus2_radial: Option<Chorus2Radial>,
    #[serde(default)]
    chorus2_radial_source: Option<Chorus2RadialSource>,
    #[serde(default)]
    pinch_seed_high: Option<PinchSeedHigh>,
    #[serde(default)]
    pinch_seed_high_source: Option<PinchSeedHighSource>,
    #[serde(default)]
    outro_phase_gains: Option<OutroPhaseGains>,
    #[serde(default)]
    outro_phase_source: Option<PinchPhaseMidSource>,
    #[serde(default)]
    bridge_six_seed: Option<BridgeSixGain>,
    #[serde(default)]
    bridge_low_seed: Option<BridgeLow>,
    #[serde(default)]
    bridge_low_source: Option<BridgeLowSource>,
    #[serde(default)]
    bridge_thump_seed: Option<BridgeThump>,
    #[serde(default)]
    bridge_thump_source: Option<BridgeThumpSource>,
    #[serde(default)]
    bridge_anchor: Option<BridgeAnchor>,
    #[serde(default)]
    swing_start: Option<SwingStart>,
    #[serde(default)]
    pinch_held_drift: Option<PinchHeldDrift>,
    #[serde(default)]
    pinch_held_drift_source: Option<PinchHeldDriftSource>,
    #[serde(default)]
    outro_destination: Option<OutroDestination>,
    #[serde(default)]
    chorus_sweeps: Option<ChorusSweeps>,
    #[serde(default)]
    human_runaway: Option<HumanRunaway>,
    #[serde(default)]
    human_runaway_source: Option<HumanRunawaySource>,
    #[serde(default)]
    chorus2_handoff_zoom: Option<Chorus2SoloZoom>,
    #[serde(default)]
    chorus2_zoom_source: Option<Chorus2ZoomSource>,
    #[serde(default)]
    finale_camera_advance: Option<FinaleCameraWarp>,
    #[serde(default)]
    finale_camera_warp_source: Option<FinaleCameraWarpSource>,
    #[serde(default)]
    outro_roll_timing: Option<OutroRollTiming>,
    #[serde(default)]
    outro_pullback: Option<OutroPullback>,
    #[serde(default)]
    finale_kick: Option<FinaleKick>,
    #[serde(default)]
    finale_kick_source: Option<FinaleKickSource>,
    #[serde(default)]
    pre2_guitar_zoom: Option<GuitarZoom>,
    #[serde(default)]
    pre2_guitar_zoom_source: Option<Pre2GuitarZoomSource>,
    #[serde(default)]
    chorus2_kick_zoom: Option<KickZoom>,
    #[serde(default)]
    routing_document: Option<RoutingDocument>,
    #[serde(default)]
    chorus2_kick_pre_source: Option<Chorus2KickPreSource>,
    #[serde(default)]
    instrumental_zoom: Option<InstrumentalZoom>,
    #[serde(default)]
    instrumental_zoom_source: Option<InstrumentalZoomSource>,
    #[serde(default)]
    chorus1_kick_zoom: Option<Chorus1KickZoom>,
    #[serde(default)]
    chorus1_leadin_kick: Option<Chorus1LeadinKick>,
    #[serde(default)]
    chorus1_leadin_kick_source: Option<Chorus1LeadinKickSource>,
    #[serde(default)]
    verse1_cyan: Option<Verse1Cyan>,
    #[serde(default)]
    verse1_cyan_source: Option<Verse1CyanSource>,
    #[serde(default)]
    verse1_magenta: Option<Verse1Magenta>,
    #[serde(default)]
    verse1_magenta_source: Option<Verse1MagentaSource>,
    #[serde(default)]
    verse1_wander: Option<Verse1Wander>,
    #[serde(default)]
    verse1_wander_source: Option<Verse1WanderSource>,
    #[serde(default)]
    verse1_articulation: Option<Verse1Cyan>,
    #[serde(default)]
    verse1_articulation_source: Option<Verse1ArticulationSource>,
    #[serde(default)]
    verse1_rest: Option<Verse1Cyan>,
    #[serde(default)]
    verse1_rest_source: Option<VerseRestSource>,
    #[serde(default)]
    post2_arc: Option<Post2Arc>,
    #[serde(default)]
    post2_arc_source: Option<Post2ArcSource>,
    #[serde(default)]
    post2_join: Option<Post2Join>,
    #[serde(default)]
    post2_join_source: Option<Post2JoinSource>,
    #[serde(default)]
    post2_radius: Option<Post2Radius>,
    #[serde(default)]
    post2_reactive: Option<Post2Reactive>,
    #[serde(default)]
    post2_reactive_source: Option<Post2ReactiveSource>,
    #[serde(default)]
    solo1_gains: Option<Solo1Gains>,
    #[serde(default)]
    solo1_gains_source: Option<Solo1GainsSource>,
    #[serde(default)]
    solo2_gains: Option<Solo1Gains>,
    #[serde(default)]
    solo2_joint_source: Option<Solo2JointSource>,
    #[serde(default)]
    saturation_base: Option<SaturationBase>,
    #[serde(default)]
    verse2_rest_composition_verified: bool,
    #[serde(default)]
    chorus1_kick_zoom_source: Option<Chorus1KickZoomSource>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Verse2Replays { baseline: Vec<[f64;10]>, edited: Vec<[f64;10]> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pcm {
    path: String,
    sample_rate: f64,
    normalizers: [f64; 3],
}

fn gain_changes_before(lane: &runtime_core::choreography::FrequencyLane, end: f64) -> bool {
    gain_changes_between(lane,0.0,end)
}
fn gain_changes_between(lane: &runtime_core::choreography::FrequencyLane, start: f64, end: f64) -> bool {
    for i in (start * 60.0).ceil() as usize..=(end * 60.0) as usize {
        let t=i as f64/60.0;
        let right=lane.keyframes.partition_point(|key| key.time<=t);
        let value=if lane.keyframes.is_empty() { 1.0 } else if right==0 { lane.keyframes[0].value }
        else if right==lane.keyframes.len() { lane.keyframes[right-1].value } else {
            let a=&lane.keyframes[right-1]; let b=&lane.keyframes[right]; let x=(t-a.time)/(b.time-a.time);
            let weight=match lane.interpolation {
                runtime_core::choreography::Interpolation::Linear=>x,
                runtime_core::choreography::Interpolation::Quintic=>x*x*x*(10.0+x*(-15.0+6.0*x)),
                runtime_core::choreography::Interpolation::Smooth=>x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x))),
            }; a.value+(b.value-a.value)*weight
        };
        if value != 1.0 { return true; }
    }
    false
}

#[cfg(test)]
mod chorus_tests {
    use super::*;
    use runtime_core::choreography::{FrequencyLane, Interpolation, Keyframe};
    #[test]
    fn later_gain_edits_are_allowed_but_filter_history_and_ramps_are_checked() {
        let mut lane=FrequencyLane { interpolation:Interpolation::Linear, keyframes:vec![
            Keyframe {time:170.0,value:1.0}, Keyframe {time:171.0,value:2.0}] };
        assert!(!gain_changes_before(&lane,167.0));
        lane.keyframes[0].time=160.0;
        assert!(gain_changes_before(&lane,167.0));
        lane.keyframes=vec![Keyframe {time:1.0,value:2.0},Keyframe {time:100.0,value:1.0}];
        assert!(gain_changes_before(&lane,167.0));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw)?;
    let PreviewInput {
        automation,
        mut score,
        bands,
        pcm,
        retuned_bands,
        sample_rate,
        bridge_trace,
        sawtooth_trace,
        tracking_trace,
        chorus1_gains,
        chorus1_timeline,
        chorus1_source_trace,
        verse2_replays,
        global_brightness,
        global_saturation,
        global_rotation,
        global_palette_phase,
        brightness_offset,
        swing_zoom,
        solo2_phase_curve,
        solo2_rotation_curve,
        solo2_zoom_curve,
chorus1_post1_brightness_base,
chorus1_post1_brightness_base_source,
bridge_brightness_base,
bridge_brightness_base_source,
held_brightness_fade,
held_brightness_fade_source,
instrumental_swell_mid,
instrumental_swell_mid_source,
swing_brightness_low,
swing_brightness_low_source,
swing_bridge_brightness_target,
held_brightness_low,
held_brightness_low_source,
post2_brightness_raw_low,
post2_brightness_raw_low_source,
instrumental_brightness_high,
instrumental_brightness_high_source,
chorus1_post1_brightness,
chorus1_post1_brightness_source,
chorus2_brightness_high,
chorus2_brightness_high_source,
post2_brightness_chaos,
post2_brightness_chaos_source,
verse_brightness_eighth,
verse_brightness_eighth_source,
verse_brightness_low,
verse_brightness_low_source,
finale_brightness_drives,
finale_brightness_drives_source,
post1_saturation_curve,
post1_saturation_curve_source,
post2_saturation_curve,
post2_saturation_curve_source,
swing_saturation_curve,
swing_saturation_curve_source,
bridge_saturation_curve,
bridge_saturation_curve_source,
middle_saturation_curve,
middle_saturation_curve_source,
finale_saturation_curve,
finale_saturation_curve_source,
opening_saturation_curve,
opening_saturation_curve_source,
human_hold_phase_curve,
human_hold_phase_curve_source,
bridge_phase_curve,
bridge_phase_curve_source,
outro_center_curve,
outro_center_curve_source,
finale_center_curve,
finale_center_curve_source,
bridge_center_curve,
bridge_center_curve_source,
opening_center_curve,
opening_center_curve_source,
pinch_rotation_curve,
pinch_rotation_curve_source,
        solo1_zoom_curve,
        solo1_zoom_curve_source,
        intro_zoom_hold_curve,
        early_static_zoom_curves,
        early_static_zoom_sources,
        intro_zoom_hold_curve_source,
        solo2_zoom_curve_source,
        solo2_rotation_curve_source,
        finale_phase_curve,
        finale_phase_curve_source,
        solo2_phase_curve_source,
        swing_tame,
        swing_seed_curve,
        swing_seed_curve_source,
        swing_tame_source,
        bridge_zoom,
        solo2_zoom,
        solo2_rotation,
        bridge_zoom_source,
        bridge_phase_anchor,
        bridge_phase_anchor_source,
        swing_rotation,
        swing_rotation_source,
        swing_live_roll_source,
        swing_center,
        intro_zoom,
        human_phase,
        gradient_width,
        verse_palette,
        verse_palette_source,
        human_hue,
        palette_mode,
        finale_phase_sweep,
        solo2_phase_cycles,
        solo2_phase_response,
        outro_zoom_kick,
        outro_zoom_kick_trace,
        outro_seed_gains,
        outro_seed_source,
        post1_orbit_gain,
        post1_orbit_source,
        post1_entry_source,
        intro_seed_radial,
        intro_seed_radial_source,
        intro_angle,
        intro_orbit_source,
        intro_swell_source,
        pitstop_gains,
        pitstop_source,
        pinch_phase_mid,
        pinch_phase_mid_source,
        chorus2_radial,
        chorus2_radial_source,
        pinch_seed_high,
        pinch_seed_high_source,
        outro_phase_gains,
        outro_phase_source,
        bridge_six_seed,
        bridge_low_seed,
        bridge_low_source,
        bridge_thump_seed,
        bridge_thump_source,
        bridge_anchor,
        swing_start,
        pinch_held_drift,
        pinch_held_drift_source,
        outro_destination,
        chorus_sweeps,
        human_runaway,
        human_runaway_source,
        chorus2_handoff_zoom,
        chorus2_zoom_source,
        finale_camera_advance,
        finale_camera_warp_source,
        outro_roll_timing,
        outro_pullback,
        finale_kick,
        finale_kick_source,
        pre2_guitar_zoom,
        pre2_guitar_zoom_source,
        chorus2_kick_zoom,
        routing_document,
        chorus2_kick_pre_source,
        instrumental_zoom,
        instrumental_zoom_source,
        chorus1_kick_zoom,
        chorus1_leadin_kick,
        chorus1_leadin_kick_source,
        verse1_cyan,
        verse1_cyan_source,
        verse1_magenta,
        verse1_magenta_source,
        verse1_wander,
        verse1_wander_source,
        verse1_articulation,
        verse1_articulation_source,
        verse1_rest,
        verse1_rest_source,
        post2_arc,
        post2_arc_source,
        post2_join,
        post2_join_source,
        post2_radius,
        post2_reactive,
        post2_reactive_source,
        solo1_gains,
        solo1_gains_source,
        solo2_gains,
        solo2_joint_source,
        saturation_base,
        verse2_rest_composition_verified,
        chorus1_kick_zoom_source,
    } = serde_json::from_str(&raw)?;
    let fps = score["fps"].as_f64().ok_or("missing score fps")?;
    let mut frames: Vec<[f64; 10]> = serde_json::from_value(score["frames"].take())?;
    let approved_frames = frames.clone();
    let mut verse2_changed=false;
    if let Some(replays)=verse2_replays {
        let changed=replays.baseline != replays.edited;
        verse2_changed=changed;
        if changed && (automation.verse2_path.is_some() || automation.scenes.iter().any(|scene|
            scene.start < 203.55 && scene.lanes.iter().any(|lane|
                matches!(lane.parameter, runtime_core::choreography::Parameter::SeedReal |
                    runtime_core::choreography::Parameter::SeedImag | runtime_core::choreography::Parameter::CyanOffset |
                    runtime_core::choreography::Parameter::MagentaOffset) &&
                ((scene.end>178.68 && lane.routes.iter().any(|route|route.gain!=route.reference_gain)) ||
                ((scene.end>178.68 || lane.carry_after) &&
                    (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                     lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))))) ) {
            return Err("Verse 2 routing replay cannot be combined with overlapping seed/path edits".into());
        }
        frames=runtime_core::choreography_verse2::apply_verse2_delta(&frames,&replays.baseline,&replays.edited,fps)?;
    }
    let bands: Option<Vec<[f64; 3]>> = bands
        .map(|text| -> Result<_, Box<dyn std::error::Error>> {
            text.lines()
                .map(|line| {
                    let values: Vec<f64> = line
                        .split_whitespace()
                        .map(str::parse)
                        .collect::<Result<_, _>>()?;
                    if values.len() < 3 {
                        return Err("RMS row must have at least three values".into());
                    }
                    Ok([values[0], values[1], values[2]])
                })
                .collect()
        })
        .transpose()?;
    let rate = pcm
        .as_ref()
        .map_or(sample_rate.unwrap_or(48_000.0), |p| p.sample_rate);
    let targets = crossover_targets(&automation, fps, frames.len(), rate)?;
    let retuned = if retuned_bands.is_some() {
        retuned_bands
    } else if let Some(targets) = targets {
        let pcm = pcm.ok_or("automated crossovers require decoded and calibrated source audio")?;
        let bytes = fs::read(pcm.path)?;
        if bytes.len() % 4 != 0 {
            return Err("decoded PCM is invalid".into());
        }
        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let raw = analyze_pcm(&samples, pcm.sample_rate, fps, frames.len(), Some(&targets))?;
        Some(
            raw.into_iter()
                .map(|r| normalize_historical(r, pcm.normalizers))
                .collect::<Result<Vec<_>, _>>()?,
        )
    } else {
        None
    };
    if verse2_changed {
        let crossover_changed = |channel:usize| {
            let samples_changed=retuned.as_ref().is_some_and(|new| bands.as_ref().map_or(true, |old|
                new.len()!=old.len() || new.iter().zip(old).skip((178.68_f64*60.0).ceil() as usize).take(1492).any(|(a,b)|a[channel]!=b[channel])));
            let gain_changed=automation.crossovers.as_ref().is_some_and(|c| {
                let lane=match channel {0=>&c.low_gain,1=>&c.mid_gain,_=>&c.high_gain};
                gain_changes_between(lane,178.68,203.55)
            }); samples_changed || gain_changed
        };
        if crossover_changed(0) || crossover_changed(2) {
            return Err("Verse 2 routing currently uses historical low/high bands; retain their original crossover during Verse 2 or disable the routing edit".into());
        }
    }
    let mut output = apply_automation_with_sources(
        &frames,
        fps,
        &automation,
        bands.as_deref(),
        retuned.as_deref(),
        bridge_trace.as_ref(),
    )?;
    if let Some(choice)=&palette_mode {apply_palette_choice(&mut output,fps,choice)?;}
    if let Some(lane)=&brightness_offset { apply_brightness_offset(&mut output,fps,lane)?; }
    for (index,curve) in global_brightness.iter().enumerate() {
        if index>0 && global_brightness[index-1].keyframes.last().zip(curve.keyframes.first()).is_some_and(|(a,b)|a.time>b.time) {
            return Err("Global brightness segments must be ordered and non-overlapping".into());
        }
        if curve.keyframes!=curve.reference_keyframes {
            let start=curve.keyframes.first().ok_or("Global brightness needs nodes")?.time;
            let end=curve.keyframes.last().ok_or("Global brightness needs nodes")?.time;
            if automation.scenes.iter().any(|scene|scene.start<end && (scene.end>start || scene.lanes.iter().any(|l|l.carry_after)) &&
                scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::Brightness &&
                    (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                     lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {
                return Err("Global brightness cannot be combined with overlapping edited scene brightness curves".into());
            }
        }
        apply_global_brightness(&mut output,fps,curve)?;
    }
    for (index,curve) in global_saturation.iter().enumerate() {
        if index>0 && global_saturation[index-1].keyframes.last().zip(curve.keyframes.first()).is_some_and(|(a,b)|a.time>b.time) {
            return Err("Global saturation segments must be ordered and non-overlapping".into());
        }
        if curve.keyframes!=curve.reference_keyframes {
            let start=curve.keyframes.first().ok_or("Global saturation needs nodes")?.time;
            let end=curve.keyframes.last().ok_or("Global saturation needs nodes")?.time;
            if automation.scenes.iter().any(|scene|scene.start<end && (scene.end>start || scene.lanes.iter().any(|l|l.carry_after)) &&
                scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::Saturation &&
                    (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                     lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {
                return Err("Global saturation cannot be combined with overlapping edited scene saturation curves".into());
            }
        }
        apply_global_curve(&mut output,fps,curve,6)?;
    }
    if let Some(base)=saturation_base {
        if (base.keyframes.is_empty()&&base.value!=base.reference_value)||base.keyframes.iter().any(|k|k.value!=base.reference_value) {
            if automation.scenes.iter().any(|scene|scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::Saturation&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Saturation baseline cannot yet combine with edited saturation lanes".into());}
        }
        apply_saturation_base(&mut output,fps,base)?;
    }
    for (index,curve) in global_rotation.iter().enumerate() {
        if index>0 && global_rotation[index-1].keyframes.last().zip(curve.keyframes.first()).is_some_and(|(a,b)|a.time>b.time) {
            return Err("Global rotation segments must be ordered and non-overlapping".into());
        }
        if curve.keyframes!=curve.reference_keyframes {
            let start=curve.keyframes.first().ok_or("Global rotation needs nodes")?.time;
            let end=curve.keyframes.last().ok_or("Global rotation needs nodes")?.time;
            if automation.scenes.iter().any(|scene|scene.start<end && (scene.end>start || scene.lanes.iter().any(|l|l.carry_after)) &&
                scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::Rotation &&
                    (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                     lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {
                return Err("Global rotation cannot be combined with overlapping edited scene rotation curves".into());
            }
        }
        apply_global_curve(&mut output,fps,curve,9)?;
        if curve.keyframes!=curve.reference_keyframes {
            let start=curve.keyframes[0].time;let end=curve.keyframes.last().unwrap().time;
            if output.iter().enumerate().any(|(i,frame)| {let t=i as f64/fps;t>=start&&t<end&&frame[4]<2.5}) {
                return Err("Outro rotation edits require camera zoom at least 2.5x".into());
            }
        }
    }
    for (index,curve) in global_palette_phase.iter().enumerate() {
        if index>0 && global_palette_phase[index-1].keyframes.last().zip(curve.keyframes.first()).is_some_and(|(a,b)|a.time>b.time) {
            return Err("Global palette phase segments must be ordered and non-overlapping".into());
        }
        if curve.keyframes!=curve.reference_keyframes {
            let start=curve.keyframes.first().ok_or("Global palette phase needs nodes")?.time;
            let end=curve.keyframes.last().ok_or("Global palette phase needs nodes")?.time;
            if automation.scenes.iter().any(|scene|scene.start<end && (scene.end>start || scene.lanes.iter().any(|l|l.carry_after)) &&
                scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::PalettePhase &&
                    (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                     lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {
                return Err("Global palette phase cannot be combined with overlapping edited scene phase curves".into());
            }
        }
        apply_global_curve(&mut output,fps,curve,5)?;
    }
    if let Some(curve)=&swing_zoom {
        if curve.keyframes!=curve.reference_keyframes {
            let start=curve.keyframes.first().ok_or("Swing zoom needs nodes")?.time-curve.handoff_seconds;
            let end=curve.keyframes.last().ok_or("Swing zoom needs nodes")?.time+curve.handoff_seconds;
            if automation.scenes.iter().any(|scene|scene.start<end && (scene.end>start || scene.lanes.iter().any(|l|l.carry_after)) &&
                scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::Zoom &&
                    (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                     lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {
                return Err("Swing zoom cannot be combined with overlapping edited scene zoom curves".into());
            }
        }
        apply_swing_zoom(&mut output,&approved_frames,fps,curve)?;
    }
    if let Some(curve)=&intro_zoom {
        let changed=curve.keyframes.len()!=curve.reference_keyframes.len()||curve.keyframes.iter().zip(&curve.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value);
        if changed {
            let end=curve.keyframes.last().ok_or("Intro zoom needs nodes")?.time+curve.handoff_seconds;
            if automation.scenes.iter().any(|scene|scene.start<end && scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::Zoom &&
                (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                 lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {
                return Err("Intro zoom cannot be combined with overlapping edited scene zoom curves".into());
            }
        }
        apply_intro_zoom(&mut output,fps,curve)?;
    }
    if let Some(curve)=&swing_center {
        let changed=curve.target!=curve.reference_target || [&curve.entry,&curve.aim].iter().any(|e|
            e.keyframes.len()!=e.reference_keyframes.len()||e.keyframes.iter().zip(&e.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value));
        if changed {
            let start=curve.entry.keyframes.first().ok_or("Swing center entry needs nodes")?.time.min(curve.aim.keyframes.first().ok_or("Swing center aim needs nodes")?.time)-curve.incoming_seconds;
            let end=curve.return_end;
            if automation.scenes.iter().any(|scene|scene.start<end && (scene.end>start || scene.lanes.iter().any(|l|l.carry_after)) && scene.lanes.iter().any(|lane|
                matches!(lane.parameter,runtime_core::choreography::Parameter::CenterReal|runtime_core::choreography::Parameter::CenterImag) &&
                (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) || lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {
                return Err("Swing center cannot be combined with overlapping edited scene center curves".into());
            }
        }
        apply_swing_center(&mut output,fps,curve)?;
    }
    if let Some(curve)=&human_phase {
        if curve.keyframes!=curve.reference_keyframes {
            let start=curve.keyframes.first().ok_or("Human phase needs nodes")?.time-curve.handoff_seconds;
            let end=curve.keyframes.last().ok_or("Human phase needs nodes")?.time+curve.handoff_seconds;
            if automation.scenes.iter().any(|scene|scene.start<end && (scene.end>start || scene.lanes.iter().any(|l|l.carry_after)) &&
                scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::PalettePhase &&
                    (std::mem::discriminant(&lane.interpolation)!=std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                     lane.keyframes.len()!=lane.reference_keyframes.len() || lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {
                return Err("Human phase cannot be combined with overlapping edited scene phase curves".into());
            }
        }
        apply_human_phase(&mut output,fps,curve)?;
    }
    if let Some(sweep)=finale_phase_sweep { apply_finale_phase_sweep(&mut output,fps,sweep)?; }
    if let Some(setting)=solo2_phase_cycles { apply_solo2_phase(&mut output,fps,setting,solo2_phase_response.as_deref().ok_or("Missing Solo 2 source response")?)?; }
    if let Some(setting)=outro_zoom_kick { apply_outro_zoom_kick(&mut output,fps,setting,outro_zoom_kick_trace.as_ref().ok_or("Missing outro kick source trace")?)?; }
    if let Some(g)=outro_seed_gains {
        if (g.cyan_keyframes.is_empty()&&g.cyan!=g.reference_cyan)||g.cyan_keyframes.iter().any(|k|k.value!=g.reference_cyan)||(g.magenta_keyframes.is_empty()&&g.magenta!=g.reference_magenta)||g.magenta_keyframes.iter().any(|k|k.value!=g.reference_magenta) {
            let low_changed=retuned.as_ref().is_some_and(|replacement| bands.as_ref().map_or(true,|original| replacement.iter().zip(original).skip(531*60).any(|(a,b)|a[0]!=b[0])));
            if low_changed || automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.low_gain,531.0,(frames.len()-1) as f64/fps)) {
                return Err("Held-chord seed gains require the original studio low-band crossover".into());
            }
            if automation.scenes.iter().any(|scene| (scene.end>531.0 || scene.lanes.iter().any(|l|l.carry_after)) && scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset) && (lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))) {return Err("Held-chord seed gains cannot combine with overlapping seed edits".into());}
        }
        apply_outro_seed(&mut output,fps,g,outro_seed_source.as_ref().ok_or("Missing held-chord seed source")?)?;
    }
    if let Some(g)=verse1_wander.as_ref() {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(13862).any(|(a,b)|a!=b)));
            if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,13862.0/60.0))){return Err("Verse 1 wander replay requires original studio band history".into());}
            if automation.scenes.iter().any(|scene|scene.start<13862.0/60.0&&(scene.end>5931.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Verse 1 wander cannot combine with overlapping seed edits".into());}
            if chorus2_radial.as_ref().is_some_and(|x|x.scale!=x.reference_scale){return Err("Verse 1 wander cannot yet combine with Chorus 2 radial edits at their shared boundary".into());}
        }
        apply_verse1_wander(&mut output,fps,g.clone(),verse1_wander_source.as_ref().ok_or("Missing Verse 1 wander source")?)?;
    }
    if let Some(g)=verse1_magenta.as_ref() {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(13862).any(|(a,b)|a!=b)));
            if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,13862.0/60.0))){return Err("Verse 1 magenta replay requires original studio band history".into());}
            if automation.scenes.iter().any(|scene|scene.start<13862.0/60.0&&(scene.end>5931.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Verse 1 magenta cannot combine with overlapping seed edits".into());}
            if chorus2_radial.as_ref().is_some_and(|x|x.scale!=x.reference_scale){return Err("Verse 1 magenta cannot yet combine with Chorus 2 radial edits at their shared boundary".into());}
        }
        apply_verse1_magenta(&mut output,fps,g.clone(),verse1_magenta_source.as_ref().ok_or("Missing Verse 1 magenta source")?)?;
    }
    if let Some(g)=verse1_cyan.as_ref() {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(13862).any(|(a,b)|a!=b)));
            if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,13862.0/60.0))){return Err("Verse 1 cyan replay requires original studio band history".into());}
            if automation.scenes.iter().any(|scene|scene.start<13862.0/60.0&&(scene.end>5931.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Verse 1 cyan cannot combine with overlapping seed edits".into());}
            if chorus2_radial.as_ref().is_some_and(|x|x.scale!=x.reference_scale){return Err("Verse 1 cyan cannot yet combine with Chorus 2 radial edits at their shared boundary".into());}
        }
        apply_verse1_cyan(&mut output,fps,g.clone(),verse1_cyan_source.as_ref().ok_or("Missing Verse 1 cyan source")?)?;
    }
    if let Some(g)=solo1_gains.as_ref() {
        let changed=[&g.cyan,&g.magenta,&g.radial].iter().any(|x|(x.keyframes.is_empty()&&x.gain!=x.reference_gain)||x.keyframes.iter().any(|k|k.value!=x.reference_gain));
        if changed {
            let changed_bands=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(16345).any(|(a,b)|a!=b)));
            if changed_bands||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,16345.0/60.0))){return Err("Solo 1 gains require original studio band history".into());}
            if tracking_trace.is_none(){return Err("Solo 1 gains require the original camera tracking trace".into());}
            if chorus2_radial.as_ref().is_some_and(|x|x.scale!=x.reference_scale){return Err("Solo 1 gains cannot yet combine with Chorus 2 radial edits at their shared handoff".into());}
            if automation.scenes.iter().any(|scene|scene.start<16345.0/60.0&&(scene.end>14876.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset|runtime_core::choreography::Parameter::CenterReal|runtime_core::choreography::Parameter::CenterImag)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Solo 1 gains cannot combine with overlapping seed or camera center edits".into());}
        }
        apply_solo1_gains(&mut output,fps,Some(&g.cyan),Some(&g.magenta),Some(&g.radial),solo1_gains_source.as_ref().ok_or("Missing Solo 1 gains source")?)?;
    }
    if let Some(g)=post2_join {
        if g.start_seconds!=g.reference_start_seconds {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(16896).any(|(a,b)|a!=b)));
            if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,281.6))){return Err("Post 2 join requires original recorded wobble and band history".into());}
            if automation.scenes.iter().any(|scene|scene.start<281.6&&(scene.end>278.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Post 2 join cannot combine with overlapping seed edits".into());}
        }
        if post2_radius.is_none()&&post2_reactive.is_none(){apply_post2_join(&mut output,fps,g,post2_join_source.as_ref().ok_or("Missing Post 2 join source")?)?;}
    }
    if let Some(g)=post2_arc.as_ref() {
        if (g.keyframes.is_empty()&&g.power!=g.reference_power)||g.keyframes.iter().any(|k|k.value!=g.reference_power)||g.end_angle!=g.reference_end_angle {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(17340).any(|(a,b)|a!=b)));
            if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,289.0))){return Err("Post 2 arc requires original recorded wobble and band history".into());}
            if automation.scenes.iter().any(|scene|scene.start<289.0&&(scene.end>281.6||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Post 2 arc cannot combine with overlapping seed edits".into());}
        }
        if post2_radius.is_none()&&post2_reactive.is_none(){apply_post2_arc(&mut output,fps,g,post2_arc_source.as_ref().ok_or("Missing Post 2 arc source")?)?;}
    }
    if let Some(radius)=post2_radius {
        if radius.base!=radius.reference_base||radius.noise_gain!=radius.reference_noise_gain {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(17340).any(|(a,b)|a!=b)));
            if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,289.0))){return Err("Post 2 radius requires original recorded wobble and band history".into());}
            if automation.scenes.iter().any(|scene|scene.start<289.0&&(scene.end>278.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Post 2 radius cannot combine with overlapping seed edits".into());}
        }
        let join=post2_join.unwrap_or(Post2Join{start_seconds:280.0,reference_start_seconds:280.0});
        let arc_default=Post2Arc{power:2.1,reference_power:2.1,interpolation:runtime_core::choreography::Interpolation::Linear,keyframes:vec![],end_angle:0.18,reference_end_angle:0.18};
        if post2_reactive.is_none(){apply_post2_joint(&mut output,fps,join,post2_join_source.as_ref().ok_or("Missing Post 2 join source")?,post2_arc.as_ref().unwrap_or(&arc_default),post2_arc_source.as_ref().ok_or("Missing Post 2 arc source")?,radius)?;}
    }
    if let Some(reactive)=post2_reactive.as_ref() {
        let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(17460).any(|(a,b)|a!=b)));
        if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,291.0))){return Err("Post 2 reactive replay requires original recorded band history".into());}
        if automation.scenes.iter().any(|scene|scene.start<289.0&&(scene.end>273.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Post 2 reactive replay cannot combine with overlapping seed edits".into());}
        let join=post2_join.unwrap_or(Post2Join{start_seconds:280.0,reference_start_seconds:280.0});
        let arc_default=Post2Arc{power:2.1,reference_power:2.1,interpolation:runtime_core::choreography::Interpolation::Linear,keyframes:vec![],end_angle:0.18,reference_end_angle:0.18};
        apply_post2_reactive_joint(&mut output,fps,&reactive.low,&reactive.high,post2_reactive_source.as_ref().ok_or("Missing Post 2 reactive source")?,join,post2_join_source.as_ref().ok_or("Missing Post 2 join source")?,post2_arc.as_ref().unwrap_or(&arc_default),post2_arc_source.as_ref().ok_or("Missing Post 2 arc source")?,post2_radius.unwrap_or_default())?;
    }
    if let Some(g)=verse1_rest.as_ref() {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(12269).any(|(a,b)|a!=b)));
            if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,12269.0/60.0))){return Err("Verse rest replay requires original studio band history".into());}
            if verse2_changed&&!verse2_rest_composition_verified{return Err("Verse rest and Verse 2 routing require matching composition evidence".into());}
            if automation.scenes.iter().any(|scene|scene.start<12269.0/60.0&&(scene.end>6714.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Verse rest cannot combine with overlapping seed edits".into());}
        }
        apply_verse_rest(&mut output,fps,g,verse1_rest_source.as_ref().ok_or("Missing verse rest source")?)?;
    }
    if let Some(g)=verse1_articulation.as_ref() {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(13862).any(|(a,b)|a!=b)));
            if changed||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,13862.0/60.0))){return Err("Verse 1 articulation replay requires original studio band history".into());}
            if automation.scenes.iter().any(|scene|scene.start<13862.0/60.0&&(scene.end>5931.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Verse 1 articulation cannot combine with overlapping seed edits".into());}
            if chorus2_radial.as_ref().is_some_and(|x|x.scale!=x.reference_scale){return Err("Verse 1 articulation cannot yet combine with Chorus 2 radial edits at their shared boundary".into());}
        }
        apply_verse1_articulation(&mut output,fps,g,verse1_cyan.as_ref(),verse1_magenta.as_ref(),verse1_wander.as_ref(),verse1_articulation_source.as_ref().ok_or("Missing Verse 1 articulation source")?)?;
    }
    if let Some(g)=chorus1_leadin_kick.as_ref() {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(9351).any(|(a,b)|a[0]!=b[0])));
            if changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_before(&x.low_gain,9351.0/60.0)){return Err("Chorus 1 lead-in kick requires original studio low-band filter history".into());}
            if automation.scenes.iter().any(|scene|scene.start<9351.0/60.0&&(scene.end>9046.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Chorus 1 lead-in kick cannot combine with overlapping zoom or rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes&&curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<9351.0/60.0&&b.time>9046.0/60.0)){return Err("Chorus 1 lead-in kick cannot combine with overlapping global rotation edits".into());}
        }
        apply_chorus1_leadin_kick(&mut output,fps,g,chorus1_leadin_kick_source.as_ref().ok_or("Missing Chorus 1 lead-in kick source")?)?;
    }
    if let Some(g)=chorus1_kick_zoom.as_ref() {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(10248).any(|(a,b)|a[0]!=b[0])));
            if changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_before(&x.low_gain,170.8)){return Err("Chorus 1 kick zoom requires original studio low-band filter history".into());}
            if automation.scenes.iter().any(|scene|scene.start<170.8&&(scene.end>155.84||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation|runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Chorus 1 kick zoom cannot combine with overlapping camera or seed edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes&&curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<170.8&&b.time>155.84)){return Err("Chorus 1 kick zoom cannot combine with overlapping global rotation edits".into());}
        }
        if chorus1_timeline.is_none()&&!chorus1_gains.is_some_and(|x|x!=Chorus1Gains::default()) {apply_chorus1_kick_zoom(&mut output,fps,g,chorus1_kick_zoom_source.as_ref().ok_or("Missing Chorus 1 kick zoom source")?)?;}
    }
    if let Some(g)=instrumental_zoom {
        if (g.keyframes.is_empty()&&g.peak!=g.reference_peak)||g.keyframes.iter().any(|k|k.value!=g.reference_peak) {
            if automation.scenes.iter().any(|scene|scene.start<98.85&&(scene.end>4426.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Instrumental chorus zoom cannot combine with overlapping zoom or rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes&&curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<98.85&&b.time>4426.0/60.0)){return Err("Instrumental chorus zoom cannot combine with overlapping global rotation edits".into());}
        }
        apply_instrumental_zoom(&mut output,fps,&g,instrumental_zoom_source.as_ref().ok_or("Missing instrumental zoom source")?)?;
    }
    let mut routing_zoom_document=routing_document.as_ref().cloned();
    let mut routing_brightness_high=None;let mut routing_brightness_finale=None;let mut routing_brightness_held=None;let mut routing_brightness_post2=None;
    if let Some(document)=routing_document.as_ref().filter(|d|d.parameters.iter().any(|p|p.id=="color.brightness")) {
        let (zoom,parts)=split_brightness(document)?;routing_zoom_document=Some(zoom);routing_brightness_high=parts.high;routing_brightness_finale=parts.finale;routing_brightness_held=parts.held;routing_brightness_post2=parts.post2;
    }
    let (routing_neutral,routing_expanded)=if let Some(document)=routing_zoom_document.as_ref(){let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let chorus=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");let fixture=Pre2Fixture::from_pinned_bytes(score,pre,chorus)?;if fixture.validate_pinned_document(document).is_ok(){(*document==fixture.document,false)}else{let expanded=Chorus2Fixture::from_pinned_bytes(score,pre,chorus)?;(expanded.is_reference_document(document)?,true)}}else{(false,false)};
    let routing_signal_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(14073).any(|(a,b)|a!=b)))||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,14073.0/60.0)));
    if routing_zoom_document.is_some()&&!routing_neutral{
        if pre2_guitar_zoom.as_ref().is_some_and(|g|(g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain)) || chorus2_kick_zoom.as_ref().is_some_and(|g|(g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain)){return Err("Typed routing and legacy Pre2 zoom controls cannot both be edited".into());}
        if routing_signal_changed{return Err("Typed Pre2 routing requires its authenticated recorded studio signals".into());}
    }
    if let Some(g)=chorus2_kick_zoom {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let low_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(14073).any(|(a,b)|a[0]!=b[0])));
            if low_changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_before(&x.low_gain,14073.0/60.0)){return Err("Chorus 2 kick zoom requires original studio low-band filter history".into());}
            if automation.scenes.iter().any(|scene|scene.start<14073.0/60.0&&(scene.end>13748.0/60.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Chorus 2 kick zoom cannot combine with overlapping zoom or rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes&&curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<14073.0/60.0&&b.time>13748.0/60.0)){return Err("Chorus 2 kick zoom cannot combine with overlapping global rotation edits".into());}
        }
        apply_chorus2_kick_zoom(&mut output,fps,&g,chorus2_kick_pre_source.as_ref().ok_or("Missing pre-chorus kick source")?,chorus2_zoom_source.as_ref().ok_or("Missing chorus kick source")?)?;
    }
    if let Some(g)=pre2_guitar_zoom {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            if automation.scenes.iter().any(|scene|scene.start<231.02&&(scene.end>203.55||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Pre-chorus 2 guitar zoom cannot combine with overlapping zoom or rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes&&curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<231.02&&b.time>203.55)){return Err("Pre-chorus 2 guitar zoom cannot combine with overlapping global rotation edits".into());}
        }
        apply_pre2_guitar_zoom(&mut output,fps,&g,pre2_guitar_zoom_source.as_ref().ok_or("Missing Pre-chorus 2 guitar zoom source")?)?;
    }
    if let Some(g)=finale_kick {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            if finale_camera_advance.is_some_and(|x|x.amount_seconds!=x.reference_amount_seconds){return Err("Finale kick gain cannot combine with a changed finale camera advance".into());}
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(29040).any(|(a,b)|a[0]!=b[0])));
            if changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_before(&x.low_gain,29040.0/60.0)){return Err("Finale kick gain requires original studio low-band filter history".into());}
            if automation.scenes.iter().any(|scene|scene.start<484.0&&(scene.end>437.5||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Finale kick gain cannot combine with overlapping zoom or rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes&&curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<484.0&&b.time>437.5)){return Err("Finale kick gain cannot combine with overlapping global rotation edits".into());}
        }
        apply_finale_kick(&mut output,fps,&g,finale_kick_source.as_ref().ok_or("Missing finale kick source")?,finale_camera_warp_source.as_ref().ok_or("Missing finale camera warp source")?)?;
    }
    if let Some(g)=outro_pullback {
        let r=OutroPullback::default();
        if g.pullback_start!=r.pullback_start||g.pullback_duration!=r.pullback_duration||g.exit_start!=r.exit_start||g.exit_duration!=r.exit_duration {
            if automation.scenes.iter().any(|scene|scene.start<frames.len() as f64/fps&&(scene.end>531.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Outro pullback cannot combine with overlapping zoom or rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes&&curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<frames.len() as f64/fps&&b.time>531.0)){return Err("Outro pullback cannot combine with overlapping global rotation edits".into());}
        }
        apply_outro_pullback(&mut output,fps,g)?;
    }
    if let Some(g)=outro_roll_timing {
        if g.start_seconds!=g.reference_start_seconds||g.end_seconds!=g.reference_end_seconds {
            let start=31249.0/60.0;
            if automation.scenes.iter().any(|scene|scene.start<531.0&&(scene.end>start||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|lane.parameter==runtime_core::choreography::Parameter::Rotation&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Outro roll timing cannot combine with overlapping rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes && curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<531.0&&b.time>start)){return Err("Outro roll timing cannot combine with overlapping global rotation edits".into());}
        }
        apply_outro_roll_timing(&mut output,fps,g)?;
    }
    if let Some(g)=finale_camera_advance {
        if g.amount_seconds!=g.reference_amount_seconds {
            if automation.scenes.iter().any(|scene|scene.start<440.0&&(scene.end>437.5||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Finale camera advance cannot combine with overlapping zoom or rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes&&curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<440.0&&b.time>437.5)){return Err("Finale camera advance cannot combine with overlapping global rotation edits".into());}
        }
        apply_finale_camera_warp(&mut output,fps,g,finale_camera_warp_source.as_ref().ok_or("Missing finale camera warp source")?)?;
    }
    if let Some(g)=chorus2_handoff_zoom {
        let endpoints_changed=g.peak_zoom!=g.reference_peak_zoom||g.solo_zoom!=g.reference_solo_zoom;
        let post2_changed=g.post2_start_seconds!=g.reference_post2_start_seconds||g.post2_end_seconds!=g.reference_post2_end_seconds;
        if g.start_seconds!=g.reference_start_seconds||g.end_seconds!=g.reference_end_seconds||endpoints_changed||post2_changed {
            let (start,end)=if endpoints_changed||post2_changed{(231.02,289.0)}else{(234.55,271.71)};
            if automation.scenes.iter().any(|scene|scene.start<end&&(scene.end>start||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::Zoom|runtime_core::choreography::Parameter::Rotation)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Chorus 2 zoom controls cannot combine with overlapping zoom or rotation edits".into());}
            if global_rotation.iter().any(|curve|curve.keyframes!=curve.reference_keyframes && curve.keyframes.first().zip(curve.keyframes.last()).is_some_and(|(a,b)|a.time<end&&b.time>start)){return Err("Chorus 2 zoom controls cannot combine with overlapping global rotation edits".into());}
            if endpoints_changed||post2_changed {
                let low_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(14819).any(|(a,b)|a[0]!=b[0])));
                if low_changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_before(&x.low_gain,14819.0/60.0)){return Err("Chorus 2 endpoint editing requires the original studio kick filter history".into());}
            }
        }
        apply_chorus2_solo_zoom_full(&mut output,fps,g,chorus2_zoom_source.as_ref())?;
    }
    if let Some(g)=human_runaway {
        if g.gain!=g.reference_gain && automation.scenes.iter().any(|scene|scene.start<24081.0/60.0&&(scene.end>399.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Human runaway gain cannot combine with overlapping seed edits".into());}
        apply_human_runaway(&mut output,fps,g,human_runaway_source.as_ref().ok_or("Missing Human runaway source")?)?;
    }
    if let Some(g)=chorus_sweeps { apply_chorus_sweeps(&mut output,fps,&g)?; }
    if let Some(g)=outro_destination {
        if (g.keyframes.is_empty()&&g.target!=g.reference_target)||g.keyframes.iter().any(|k|k.value!=g.reference_target) {
            if automation.scenes.iter().any(|scene|scene.start<frames.len() as f64/fps&&(scene.end>546.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Outro destination cannot combine with overlapping seed edits".into());}
        }
        apply_outro_destination(&mut output,fps,&g)?;
    }
    if let Some(g)=pinch_held_drift {
        let changed=|lane:&runtime_core::choreography_pinch_held_drift::Lane| (lane.keyframes.is_empty()&&lane.gain!=lane.reference_gain)||lane.keyframes.iter().any(|k|k.value!=lane.reference_gain);
        if changed(&g.pinch_re)||changed(&g.pinch_im)||changed(&g.held_re)||changed(&g.held_im) {
            if automation.scenes.iter().any(|scene|scene.start<frames.len() as f64/fps&&(scene.end>517.05||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Pinch/held drift cannot combine with overlapping seed edits".into());}
        }
        apply_pinch_held_drift(&mut output,fps,&g,pinch_held_drift_source.as_ref().ok_or("Missing pinch drift source")?)?;
    }
    if let Some(g)=swing_start {
        if g.offset!=g.reference_offset && automation.scenes.iter().any(|scene|scene.start<377.0&&(scene.end>370.5||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Swing start offset cannot combine with overlapping seed edits".into());}
        apply_swing_start(&mut output,fps,&g)?;
    }
    if let Some(g)=bridge_anchor {
        let changed=|lane:&runtime_core::choreography_bridge_anchor::Lane| (lane.keyframes.is_empty()&&lane.value!=lane.reference_value)||lane.keyframes.iter().any(|k|k.value!=lane.reference_value);
        if changed(&g.route_start)||changed(&g.route_span)||changed(&g.kick_target) {
            if automation.scenes.iter().any(|scene|scene.start<377.0&&(scene.end>289.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Bridge anchor cannot combine with overlapping seed edits".into());}
        }
        apply_bridge_anchor(&mut output,fps,&g)?;
    }
    if let Some(g)=bridge_thump_seed {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let low_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(377*60).any(|(a,b)|a[0]!=b[0])));
            if low_changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_before(&x.low_gain,377.0)){return Err("Bridge thump gain requires original studio low-band filter history".into());}
            if automation.scenes.iter().any(|scene|scene.start<377.0&&(scene.end>289.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Bridge thump gain cannot combine with overlapping seed edits".into());}
        }
        apply_bridge_thump(&mut output,fps,&g,bridge_thump_source.as_ref().ok_or("Missing bridge thump source")?)?;
    }
    if let Some(g)=bridge_low_seed {
        let changed=|lane:&runtime_core::choreography_bridge_low::Gain| (lane.keyframes.is_empty()&&lane.gain!=lane.reference_gain)||lane.keyframes.iter().any(|k|k.value!=lane.reference_gain);
        if changed(&g.quiet)||changed(&g.kick) {
            let low_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).skip(289*60).take(82*60+1).any(|(a,b)|a[0]!=b[0])));
            if low_changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.low_gain,289.0,371.0)){return Err("Bridge low seed gains require the original studio low-band crossover".into());}
            if automation.scenes.iter().any(|scene|scene.start<377.0&&(scene.end>289.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Bridge low seed gains cannot combine with overlapping seed edits".into());}
        }
        apply_bridge_low(&mut output,fps,&g,bridge_low_source.as_ref().ok_or("Missing bridge low source")?)?;
    }
    if let Some(g)=bridge_six_seed {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            if automation.scenes.iter().any(|scene|scene.start<377.0&&(scene.end>289.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Bridge six pulse cannot combine with overlapping seed edits".into());}
        }
        apply_bridge_six(&mut output,fps,&g)?;
    }
    if let Some(g)=outro_phase_gains {
        if (g.low_keyframes.is_empty()&&g.low!=g.reference_low)||g.low_keyframes.iter().any(|k|k.value!=g.reference_low)||(g.mid_keyframes.is_empty()&&g.mid!=g.reference_mid)||g.mid_keyframes.iter().any(|k|k.value!=g.reference_mid) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).skip(531*60).any(|(a,b)|a[0]!=b[0]||a[1]!=b[1])));
            if changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.low_gain,531.0,(frames.len()-1) as f64/fps)||gain_changes_between(&x.mid_gain,531.0,(frames.len()-1) as f64/fps)){return Err("Outro phase gains require original studio low/mid crossover".into());}
        }
        apply_outro_phase_gains(&mut output,fps,g,outro_phase_source.as_ref().ok_or("Missing outro phase source")?)?;
    }
    if let Some(g)=pinch_seed_high {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).skip(31023).take(879).any(|(a,b)|a[2]!=b[2])));
            if changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.high_gain,517.05,531.7)){return Err("Pinch seed gain requires original studio high-band crossover through the handoff".into());}
            if automation.scenes.iter().any(|scene|scene.start<531.7&&(scene.end>517.05||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Pinch seed gain cannot combine with overlapping seed edits".into());}
        }
        apply_pinch_seed_high(&mut output,fps,g,pinch_seed_high_source.as_ref().ok_or("Missing pinch seed source")?)?;
    }
    if let Some(g)=chorus2_radial {
        if (g.keyframes.is_empty()&&g.scale!=g.reference_scale)||g.keyframes.iter().any(|k|k.value!=g.reference_scale) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(14918).any(|(a,b)|a[0]!=b[0])));
            if changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_before(&x.low_gain,14918.0/60.0)){return Err("Chorus 2 radial replay requires the original studio low-band filter history".into());}
            if automation.scenes.iter().any(|scene|scene.start<14918.0/60.0&&(scene.end>231.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Chorus 2 radial replay cannot combine with overlapping seed edits".into());}
        }
        apply_chorus2_radial(&mut output,fps,g,chorus2_radial_source.as_ref().ok_or("Missing Chorus 2 radial source")?)?;
    }
    if let Some(g)=pinch_phase_mid {
        if (g.keyframes.is_empty() && g.gain!=g.reference_gain) || g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).skip(31023).take(900).any(|(a,b)|a[1]!=b[1])));
            if changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.mid_gain,517.05,531.7)){return Err("Pinch phase gain requires original studio mid-band crossover through its transition".into());}
        }
        apply_pinch_phase_mid(&mut output,fps,g,pinch_phase_mid_source.as_ref().ok_or("Missing pinch phase source")?)?;
    }
    if let Some(g)=pitstop_gains.as_ref() {
        if (g.cyan_keyframes.is_empty()&&g.cyan!=g.reference_cyan)||g.cyan_keyframes.iter().any(|k|k.value!=g.reference_cyan)||(g.magenta_keyframes.is_empty()&&g.magenta!=g.reference_magenta)||g.magenta_keyframes.iter().any(|k|k.value!=g.reference_magenta) {
            let changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).skip(430*60).take(11*60).any(|(a,b)|a[0]!=b[0]||a[2]!=b[2])));
            if changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.low_gain,430.0,441.0)||gain_changes_between(&x.high_gain,430.0,441.0)){return Err("Pit-stop gains require original studio low/high crossover through the filtered input window".into());}
            if automation.scenes.iter().any(|scene|scene.start<439.0&&(scene.end>432.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Pit-stop gains cannot combine with overlapping seed edits".into());}
        }
        if solo2_gains.is_none(){apply_pitstop_gains(&mut output,fps,g.clone(),pitstop_source.as_ref().ok_or("Missing pit-stop source")?)?;}
    }
    if let Some(g)=solo2_gains.as_ref() {
        let changed=[&g.cyan,&g.magenta,&g.radial].iter().any(|x|(x.keyframes.is_empty()&&x.gain!=x.reference_gain)||x.keyframes.iter().any(|k|k.value!=x.reference_gain));
        if changed {
            let changed_bands=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(26400).any(|(a,b)|a!=b)));
            if changed_bands||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,440.0))){return Err("Solo 2 gains require original studio band history".into());}
            if automation.scenes.iter().any(|scene|scene.start<440.0&&(scene.end>405.0||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Solo 2 gains cannot combine with overlapping seed edits".into());}
        }
        apply_solo2_joint(&mut output,fps,Some(&g.cyan),Some(&g.magenta),Some(&g.radial),pitstop_gains.as_ref(),solo2_joint_source.as_ref().ok_or("Missing Solo 2 joint source")?)?;
    }
    if let Some(a)=intro_angle.as_ref() {
        if (a.keyframes.is_empty()&&a.start_angle!=a.reference_start_angle)||a.keyframes.iter().any(|k|k.value!=a.reference_start_angle) {
            let low_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(4405).any(|(a,b)|a[0]!=b[0])));
            if low_changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.low_gain,0.0,4404.0/60.0)){return Err("Intro angle requires original studio low-band crossover through the swell".into());}
            if automation.scenes.iter().any(|scene|scene.start<4405.0/60.0&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Intro angle cannot combine with overlapping seed edits".into());}
        }
    }
    if let Some(g)=intro_seed_radial.as_ref() {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let low_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(4405).any(|(a,b)|a[0]!=b[0])));
            if low_changed||automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.low_gain,0.0,4404.0/60.0)){return Err("Intro radial gain requires the original studio low-band crossover through the swell".into());}
            if automation.scenes.iter().any(|scene|scene.start<4405.0/60.0&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Intro radial gain cannot combine with overlapping seed edits".into());}
        }
        if intro_angle.is_none(){apply_intro_radial(&mut output,fps,g.clone(),intro_seed_radial_source.as_ref().ok_or("Missing intro radial source")?)?;}
    }
    if let Some(a)=intro_angle.as_ref(){let default_radial=IntroRadial{gain:0.19,reference_gain:0.19,interpolation:runtime_core::choreography::Interpolation::Linear,keyframes:vec![]};apply_intro_joint(&mut output,fps,a,intro_seed_radial.as_ref().unwrap_or(&default_radial),intro_orbit_source.as_ref().ok_or("Missing intro orbit source")?,intro_swell_source.as_ref().ok_or("Missing intro swell source")?)?;}
    if let Some(g)=post1_orbit_gain {
        if (g.keyframes.is_empty()&&g.gain!=g.reference_gain)||g.keyframes.iter().any(|k|k.value!=g.reference_gain) {
            let low_changed=retuned.as_ref().is_some_and(|replacement| bands.as_ref().map_or(true,|original|replacement.iter().zip(original).skip(10100).take(700).any(|(a,b)|a[0]!=b[0])));
            if low_changed || automation.crossovers.as_ref().is_some_and(|x|gain_changes_between(&x.low_gain,168.0,179.4)){return Err("Post 1 gain requires the original studio low-band crossover through its handoffs".into());}
            if verse2_changed || chorus1_timeline.is_some() || chorus1_gains.is_some_and(|g|g!=Chorus1Gains::default()){return Err("Post 1 gain cannot yet be combined with changed Chorus 1 or Verse 2 routing through the handoffs".into());}
            if automation.scenes.iter().any(|scene|scene.start<179.4&&(scene.end>169.96||scene.lanes.iter().any(|l|l.carry_after))&&scene.lanes.iter().any(|lane|matches!(lane.parameter,runtime_core::choreography::Parameter::SeedReal|runtime_core::choreography::Parameter::SeedImag|runtime_core::choreography::Parameter::CyanOffset|runtime_core::choreography::Parameter::MagentaOffset)&&(lane.routes.iter().any(|r|r.gain!=r.reference_gain)||lane.keyframes.len()!=lane.reference_keyframes.len()||lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)|a.time!=b.time||a.value!=b.value)))){return Err("Post 1 gain cannot combine with overlapping seed edits".into());}
        }
        apply_post1_gain(&mut output,fps,g,post1_orbit_source.as_ref().ok_or("Missing Post 1 orbit source")?,post1_entry_source.as_ref().ok_or("Missing Post 1 retimed entry source")?)?;
    }
    if chorus1_timeline.is_some()||chorus1_gains.is_some_and(|g|g!=Chorus1Gains::default()) {
        let gains=chorus1_gains.unwrap_or_default();
        let changed_bands=retuned.as_ref().is_some_and(|replacement| bands.as_ref().map_or(true, |original|
            replacement.iter().zip(original).take(10021).any(|(a,b)| a[0]!=b[0] || a[2]!=b[2])));
        if fps != 60.0 || changed_bands {
            return Err("Chorus 1 source routing requires original 60 Hz crossover bands".into());
        }
        if automation.scenes.iter().any(|scene| scene.start < 170.8 &&
            scene.lanes.iter().any(|lane| matches!(lane.parameter,
                runtime_core::choreography::Parameter::SeedReal | runtime_core::choreography::Parameter::SeedImag |
                runtime_core::choreography::Parameter::CyanOffset | runtime_core::choreography::Parameter::MagentaOffset)
                && ((scene.end > 153.35 && lane.routes.iter().any(|route| route.gain != route.reference_gain)) ||
                    ((scene.end > 153.35 || lane.carry_after) &&
                        (std::mem::discriminant(&lane.interpolation) != std::mem::discriminant(&lane.reference_interpolation.unwrap_or(lane.interpolation)) ||
                         lane.keyframes.len() != lane.reference_keyframes.len() ||
                         lane.keyframes.iter().zip(&lane.reference_keyframes).any(|(a,b)| a.time != b.time || a.value != b.value)))))) {
            return Err("Chorus 1 source routing cannot be combined with overlapping seed edits".into());
        }
        if automation.crossovers.as_ref().is_some_and(|x| [&x.low_gain, &x.high_gain].iter().any(|lane|
            gain_changes_before(lane,167.0))) {
            return Err("Chorus 1 source routing requires original low/high crossover gains".into());
        }
        let source_bands=bands.as_deref().ok_or("Chorus 1 source routing requires studio bands")?;
        let source_trace=chorus1_source_trace.as_ref().ok_or("Chorus 1 source trace missing")?;
        let ref_hash=automation.reference_sha256.as_deref().unwrap_or("");let band_hash=automation.bands_sha256.as_deref().unwrap_or("");
        if let Some(timeline)=chorus1_timeline.as_ref(){let default_kick=Chorus1KickZoom{gain:0.045,reference_gain:0.045,interpolation:runtime_core::choreography::Interpolation::Linear,keyframes:vec![]};apply_chorus1_joint_timeline(&mut output,source_bands,source_trace,ref_hash,band_hash,gains,Some(timeline),chorus1_kick_zoom.as_ref().unwrap_or(&default_kick))?;}
        else if let Some(kick)=chorus1_kick_zoom.as_ref(){apply_chorus1_joint(&mut output,source_bands,source_trace,ref_hash,band_hash,gains,kick)?;}
        else{apply_chorus1_gains(&mut output,source_bands,source_trace,ref_hash,band_hash,gains)?;}
    }
    for edit in &automation.finale_sawtooth {
        apply_sawtooth(&mut output, fps, edit, sawtooth_trace.as_ref(), automation.reference_sha256.as_deref().unwrap_or(""))?;
    }
    if let Some(path) = &automation.verse2_path {
        output = runtime_core::choreography_path::apply_verse2_path(
            &output, fps, path, &runtime_core::manifold::ManifoldConfig::default(),
        )?;
    }
    apply_recorded_tracking(&approved_frames,&mut output,fps,tracking_trace.as_ref(),automation.reference_sha256.as_deref().unwrap_or(""))?;
    if solo2_rotation.is_some() || solo2_zoom.is_some() {
        if solo2_rotation.as_ref().is_some_and(|p|p.reference_rate!=0.46){return Err("Solo 2 rotation reference rate mismatch".into());}
        if solo2_zoom.as_ref().is_some_and(|p|p.reference_target!=3.7){return Err("Solo 2 zoom reference target mismatch".into());}
        let rate=solo2_rotation.as_ref().map_or(0.46,|p|p.rate);let target=solo2_zoom.as_ref().map_or(3.7,|p|p.target);
        if rate!=0.46 || target!=3.7 {
            if fps!=60.0 || output.iter().zip(&approved_frames).enumerate().any(|(i,(a,b))|i>=24318&&i<=531*60&&([2,3,4,9].iter().any(|&k|a[k].to_bits()!=b[k].to_bits())||([0,1].iter().any(|&k|a[k].to_bits()!=b[k].to_bits())&&!(i<26340&&solo2_gains.is_some())))){return Err("Solo 2 camera requires original camera and unchanged seed outside the verified Solo 2 source replay".into());}
            let swing=swing_rotation_source.as_ref().ok_or("Missing Swing rotation source")?;
            let live=swing_live_roll_source.as_ref().ok_or("Missing live roll geometry")?;
            apply_solo2_camera_live(&mut output,swing,live,automation.reference_sha256.as_deref().unwrap_or(""),live.source_sha256.as_str(),target,rate)?;
        }
    }
    if let Some(plan)=bridge_zoom {
        if plan.reference_target != 1.35{return Err("Bridge zoom reference target mismatch".into());}
        if plan.target != plan.reference_target {
            if fps!=60.0 || output.iter().zip(&approved_frames).enumerate().any(|(i,(a,b))|i>=289*60&&i<=531*60&&[0,1,2,3,4,9].iter().any(|&k|a[k].to_bits()!=b[k].to_bits())){return Err("Bridge zoom requires unchanged seed, camera center, zoom and rotation over its full live span".into());}
            let bridge=bridge_zoom_source.as_ref().ok_or("Missing bridge zoom source")?;
            let swing=swing_rotation_source.as_ref().ok_or("Missing Swing rotation source")?;
            let live=swing_live_roll_source.as_ref().ok_or("Missing live roll geometry")?;
            apply_bridge_zoom_live(&mut output,bridge,swing,live,automation.reference_sha256.as_deref().unwrap_or(""),live.source_sha256.as_str(),plan.target)?;
        }
    }
    if let Some(plan)=swing_rotation {
        if plan.reference_target != -1.1 {return Err("Swing rotation reference target mismatch".into());}
        if plan.target != plan.reference_target {
            if fps!=60.0 || output.iter().zip(&approved_frames).enumerate().any(|(i,(a,b))|i>=372*60 && i<=531*60 && [0,1,2,3,4,9].iter().any(|&k|a[k].to_bits()!=b[k].to_bits())) {return Err("Swing rotation requires unchanged seed, camera center, zoom and rotation over its full live span".into());}
            let source=swing_rotation_source.as_ref().ok_or("Missing Swing rotation source")?;
            let live=swing_live_roll_source.as_ref().ok_or("Missing live roll geometry")?;
            apply_swing_rotation_live(&mut output,source,live,automation.reference_sha256.as_deref().unwrap_or(""),"522e14456ccfdde444f09e929c8a831ebc832339a7139f4e68f67b64a0589076",plan.target)?;
        }
    }
    if let Some(plan)=bridge_phase_anchor {
        if plan.gain!=plan.reference_gain {
            if fps!=60.0 || output.iter().zip(&approved_frames).enumerate().any(|(i,(a,b))|i>=289*60&&i<24318&&a[5].to_bits()!=b[5].to_bits()){return Err("Bridge phase anchor cannot combine with other changed stored-phase controls from 4:49 to 6:45.3".into());}
        }
        let source=bridge_phase_anchor_source.as_ref().ok_or("Missing bridge phase anchor source")?;
        apply_bridge_phase_anchor(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),plan)?;
    }
    if let Some(plan)=swing_tame {
        if fps!=60.0{return Err("Swing tame requires original 60 Hz source clock".into());}
        let source=swing_tame_source.as_ref().ok_or("Missing Swing tame source")?;
        apply_swing_tame(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),plan)?;
    }
    if let Some(plan)=swing_seed_curve {
        if fps!=60.0{return Err("Swing seed curve requires original 60 Hz source clock".into());}
        let source=swing_seed_curve_source.as_ref().ok_or("Missing Swing seed curve source")?;
        apply_swing_seed_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
    }
    if let Some(plan)=solo2_phase_curve {
        if fps!=60.0{return Err("Solo 2 phase curve requires original 60 Hz source clock".into());}
        let source=solo2_phase_curve_source.as_ref().ok_or("Missing Solo 2 phase curve source")?;
        apply_solo2_phase_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
    }
    if let Some(plan)=finale_phase_curve {
        if fps!=60.0{return Err("Finale phase curve requires original 60 Hz source clock".into());}
        let source=finale_phase_curve_source.as_ref().ok_or("Missing finale phase curve source")?;
        apply_finale_phase_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
    }
    if let Some(plan)=solo2_rotation_curve {
        if fps!=60.0{return Err("Solo 2 rotation curve requires original 60 Hz source clock".into());}
        let source=solo2_rotation_curve_source.as_ref().ok_or("Missing Solo 2 rotation curve source")?;
        apply_solo2_rotation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
    }
    if let Some(plan)=solo2_zoom_curve {
        if fps!=60.0{return Err("Solo 2 zoom curve requires original 60 Hz source clock".into());}
        let source=solo2_zoom_curve_source.as_ref().ok_or("Missing Solo 2 zoom curve source")?;
        apply_solo2_zoom_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
    }
    if let Some(plan)=intro_zoom_hold_curve {
        if fps!=60.0{return Err("Intro zoom hold requires original 60 Hz source clock".into());}
        let source=intro_zoom_hold_curve_source.as_ref().ok_or("Missing intro zoom hold source")?;
        apply_intro_zoom_hold_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
    }
    if !early_static_zoom_curves.is_empty(){
        if fps!=60.0{return Err("Early static zoom curves require the original 60 Hz clock".into());}
        let mut seen=[false;2];for edit in early_static_zoom_curves {
            let (slot,first)=match edit.id.as_str(){"verse1_prechorus"=>(0,5931),"postchorus1_verse2"=>(1,10198),_=>return Err("Unknown early static zoom source".into())};
            if seen[slot]{return Err("Duplicate early static zoom source".into())}seen[slot]=true;
            let source=early_static_zoom_sources.iter().find(|s|s.first_frame==first).ok_or("Missing early static zoom source")?;
            apply_early_static_zoom_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&Solo2PhaseCurvePlan{nodes:edit.nodes})?;
        }
    }
    if let Some(plan)=post1_saturation_curve {
if fps!=60.0{return Err("Post1 saturation requires original 60 Hz source clock".into());}
let source=post1_saturation_curve_source.as_ref().ok_or("Missing Post1 saturation source")?;
apply_post1_saturation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=post2_saturation_curve {
if fps!=60.0{return Err("Post2 saturation requires original 60 Hz source clock".into());}
let source=post2_saturation_curve_source.as_ref().ok_or("Missing Post2 saturation source")?;
apply_post2_saturation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=swing_saturation_curve {
if fps!=60.0{return Err("Swing saturation requires original 60 Hz source clock".into());}
let source=swing_saturation_curve_source.as_ref().ok_or("Missing Swing saturation source")?;
apply_swing_saturation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=bridge_saturation_curve {
if fps!=60.0{return Err("Bridge saturation requires original 60 Hz source clock".into());}
let source=bridge_saturation_curve_source.as_ref().ok_or("Missing bridge saturation source")?;
apply_bridge_saturation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=middle_saturation_curve {
if fps!=60.0{return Err("Middle saturation requires original 60 Hz source clock".into());}
let source=middle_saturation_curve_source.as_ref().ok_or("Missing middle saturation source")?;
apply_middle_saturation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=finale_saturation_curve {
if fps!=60.0{return Err("Finale saturation requires original 60 Hz source clock".into());}
let source=finale_saturation_curve_source.as_ref().ok_or("Missing finale saturation source")?;
apply_finale_saturation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=opening_saturation_curve {
if fps!=60.0{return Err("Opening saturation requires original 60 Hz source clock".into());}
let source=opening_saturation_curve_source.as_ref().ok_or("Missing opening saturation source")?;
apply_opening_saturation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=human_hold_phase_curve {
if fps!=60.0{return Err("Human held phase requires original 60 Hz source clock".into());}
let source=human_hold_phase_curve_source.as_ref().ok_or("Missing Human held phase source")?;
apply_human_hold_phase_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=bridge_phase_curve {
if fps!=60.0{return Err("Bridge phase requires original 60 Hz source clock".into());}
let source=bridge_phase_curve_source.as_ref().ok_or("Missing bridge phase source")?;
apply_bridge_phase_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=outro_center_curve {
if fps!=60.0{return Err("Outro center requires original 60 Hz source clock".into());}
let source=outro_center_curve_source.as_ref().ok_or("Missing outro center source")?;
apply_outro_center_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=finale_center_curve {
if fps!=60.0{return Err("Finale center requires original 60 Hz source clock".into());}
let source=finale_center_curve_source.as_ref().ok_or("Missing finale center source")?;
apply_finale_center_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=bridge_center_curve {
if fps!=60.0{return Err("Bridge center requires original 60 Hz source clock".into());}
let source=bridge_center_curve_source.as_ref().ok_or("Missing bridge center source")?;
apply_bridge_center_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=opening_center_curve {
if fps!=60.0{return Err("Opening center requires original 60 Hz source clock".into());}
let source=opening_center_curve_source.as_ref().ok_or("Missing opening center source")?;
apply_opening_center_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=pinch_rotation_curve {
if fps!=60.0{return Err("Pinch rotation requires original 60 Hz source clock".into());}
let source=pinch_rotation_curve_source.as_ref().ok_or("Missing pinch rotation source")?;
apply_pinch_rotation_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
}
if let Some(plan)=solo1_zoom_curve {
        if fps!=60.0{return Err("Solo 1 zoom curve requires original 60 Hz source clock".into());}
        let source=solo1_zoom_curve_source.as_ref().ok_or("Missing Solo 1 zoom curve source")?;
        apply_solo1_zoom_curve(&mut output,source,automation.reference_sha256.as_deref().unwrap_or(""),&plan)?;
    }
    if let Some(plan)=finale_brightness_drives {
let source=finale_brightness_drives_source.as_ref().ok_or("Missing finale brightness source")?;
apply_finale_brightness_drives(&mut output,fps,&plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=verse_brightness_low {
let source=verse_brightness_low_source.as_ref().ok_or("Missing verse brightness source")?;
apply_verse_brightness_low(&mut output,fps,&plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=verse_brightness_eighth {
let source=verse_brightness_eighth_source.as_ref().ok_or("Missing verse eighth brightness source")?;
apply_verse_brightness_eighth(&mut output,fps,&plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=post2_brightness_chaos {
let source=post2_brightness_chaos_source.as_ref().ok_or("Missing Post2 brightness source")?;
apply_post2_brightness_chaos(&mut output,fps,&plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=chorus2_brightness_high {
let source=chorus2_brightness_high_source.as_ref().ok_or("Missing Chorus2 brightness source")?;
apply_chorus2_brightness_high(&mut output,fps,&plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=chorus1_post1_brightness {
let source=chorus1_post1_brightness_source.as_ref().ok_or("Missing Chorus1/Post1 brightness source")?;
apply_chorus1_post1_brightness(&mut output,fps,&plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=&instrumental_brightness_high {
let source=instrumental_brightness_high_source.as_ref().ok_or("Missing instrumental brightness source")?;
apply_instrumental_brightness_high(&mut output,fps,plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=post2_brightness_raw_low {
let source=post2_brightness_raw_low_source.as_ref().ok_or("Missing Post2 raw brightness source")?;
apply_post2_brightness_raw_low(&mut output,fps,&plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=&held_brightness_low {
let source=held_brightness_low_source.as_ref().ok_or("Missing held brightness source")?;
apply_held_brightness_low(&mut output,fps,plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
if let Some(plan)=&swing_brightness_low {
let source=swing_brightness_low_source.as_ref().ok_or("Missing Swing brightness source")?;
let target=swing_bridge_brightness_target.as_ref().ok_or("Missing Swing bridge brightness target")?;
apply_swing_brightness_with_target(&mut output,fps,plan,source,target,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
}
let instrumental_swell_trace=if let Some(plan)=&instrumental_swell_mid {
let source=instrumental_swell_mid_source.as_ref().ok_or("Missing instrumental swell source")?;
Some((source.first_frame,apply_instrumental_swell_mid(&mut output,fps,plan,instrumental_brightness_high.as_ref(),source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?))
}else{None};
let held_fade_trace=if let Some(plan)=&held_brightness_fade {
let source=held_brightness_fade_source.as_ref().ok_or("Missing held brightness fade source")?;
let (automation,drive)=apply_held_brightness_fade(&mut output,fps,plan,held_brightness_low.as_ref(),source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?;
Some((source.first_frame,automation,drive))
}else{None};
let bridge_base_trace=if let Some(plan)=&bridge_brightness_base {
let source=bridge_brightness_base_source.as_ref().ok_or("Missing bridge brightness base source")?;
Some((source.first_frame,apply_bridge_brightness_base(&mut output,fps,plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?))
}else{None};
let chorus1_base_trace=if let Some(plan)=&chorus1_post1_brightness_base {
let source=chorus1_post1_brightness_base_source.as_ref().ok_or("Missing Chorus1/Post1 brightness base source")?;
Some((source.first_frame,apply_chorus1_post1_brightness_base(&mut output,fps,plan,source,automation.reference_sha256.as_deref().unwrap_or(""),automation.bands_sha256.as_deref().unwrap_or(""))?))
}else{None};
let routing_output_changed=(12213..if routing_expanded{17340}else{14073}).any(|i|output[i][4].to_bits()!=approved_frames[i][4].to_bits());
if let Some(document)=routing_zoom_document.as_ref().filter(|_|!routing_neutral||(!routing_signal_changed&&!routing_output_changed)){
    if automation.reference_sha256.as_deref()!=Some("adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565"){return Err("Typed Pre2 routing belongs to a different score".into());}
    if routing_expanded {
        let fixture=Chorus2Fixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json"),include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json"))?;
        fixture.validate_pinned_document(document)?;
        let mut frames=Vec::new();
        for i in 12213..17340 {
            if output[i][4].to_bits()!=approved_frames[i][4].to_bits(){return Err("Typed zoom routing cannot combine with another zoom edit in its source window".into());}
            let p=fixture.evaluate_frame(i,document)?;let z=p.resolved_physical;
            if (output[i][9]-output[i-1][9]).abs()>1e-9&&z<2.5&&z+1e-12<output[i][4].min(2.5){return Err("Typed zoom routing worsens a rotation constraint".into());}
            output[i][4]=z;frames.push(RoutingFrameProjection{frame:i,value:p.edited});
        }
        let trace=RoutingTrace{clock:RoutingFrameClock{fps:60,first_frame:12213,end_frame_exclusive:17340},parameter_id:"camera.zoom".into(),frames};score["routing_projection"]=serde_json::to_value(vec![trace])?;
    } else {
    let fixture=Pre2Fixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json"),include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json"))?;
    fixture.validate_pinned_document(document)?;
    let mut frames=Vec::new();
    for i in fixture.coverage.first_frame..fixture.coverage.zoom_end_frame_exclusive {
        if output[i][4].to_bits()!=approved_frames[i][4].to_bits(){return Err("Typed Pre2 routing cannot combine with another zoom edit in its source window".into());}
        let p=fixture.evaluate_frame(i,document)?;let z=p.resolved_physical;if (output[i][9]-output[i-1][9]).abs()>1e-9&&z<2.5&&z+1e-12<output[i][4].min(2.5){return Err("Typed Pre2 routing worsens a rotation constraint".into());}output[i][4]=z;frames.push(RoutingFrameProjection{frame:i,value:p.edited});
    }
    for i in fixture.coverage.zoom_end_frame_exclusive..fixture.coverage.kick_end_frame_exclusive {
        if output[i][4].to_bits()!=approved_frames[i][4].to_bits(){return Err("Typed Pre2 kick continuation cannot combine with another zoom edit".into());}
        let mut signals=std::collections::BTreeMap::new();signals.insert("studio.guitar.zoom_response".into(),RoutingSignalSample::Silent);signals.insert("studio.kick.zoom_response".into(),RoutingSignalSample::Valid{value:fixture.kick_sample(i).ok_or("Missing kick continuation")?});
        let t=i as f64/fps;let a=fixture.document.evaluate_unscoped_ratio_only("camera.zoom",t,&signals)?;let b=document.evaluate_unscoped_ratio_only("camera.zoom",t,&signals)?;let bounds=&document.parameters.iter().find(|p|p.id=="camera.zoom").ok_or("Missing zoom parameter")?.bounds;
        let z=resolve_pinned(&a,&b,approved_frames[i][4],bounds)?;if (output[i][9]-output[i-1][9]).abs()>1e-9&&z<2.5&&z+1e-12<output[i][4].min(2.5){return Err("Typed kick continuation worsens a rotation constraint".into());}output[i][4]=z;
    }
    let trace=RoutingTrace{clock:RoutingFrameClock{fps:60,first_frame:fixture.coverage.first_frame,end_frame_exclusive:fixture.coverage.zoom_end_frame_exclusive},parameter_id:"camera.zoom".into(),frames};
    score["routing_projection"]=serde_json::to_value(vec![trace])?;
    }
}
if let Some(document)=routing_brightness_high.as_ref(){
    if automation.reference_sha256.as_deref()!=Some("adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565"){return Err("Typed brightness routing belongs to a different score".into());}
    let fixture=Chorus2BrightnessFixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/chorus2-brightness-high-drive.json"),include_bytes!("../../docs/research/lateralus/choreography-chorus2-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-solo1-brightness-components.json"))?;
    fixture.validate_pinned_document(document)?;
    let neutral=*document==fixture.document;
    let signal_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(14918).any(|(a,b)|a!=b)))||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,14918.0/60.0)));
    if !neutral&&signal_changed{return Err("Typed brightness routing requires authenticated studio signals".into());}
    let changed=(13862..14918).any(|i|output[i][7].to_bits()!=approved_frames[i][7].to_bits());
    if !neutral||(!changed&&!signal_changed) {
        let mut frames=Vec::new();
        for i in 13862..14918 {if output[i][7].to_bits()!=approved_frames[i][7].to_bits(){return Err("Typed brightness routing cannot combine with another brightness edit in its source window".into());}let (v,projection)=fixture.evaluate_frame(i,document)?;output[i][7]=v;frames.push(serde_json::json!({"frame":i,"value":projection}));}
        let trace=serde_json::json!({"clock":{"fps":60,"first_frame":13862,"end_frame_exclusive":14918},"parameter_id":"color.brightness","frames":frames});
        if !score.get("routing_projection").is_some_and(|v|v.is_array()){score["routing_projection"]=serde_json::json!([])}
        score["routing_projection"].as_array_mut().ok_or("invalid routing projection")?.push(trace);
    }
}
if let Some(document)=routing_brightness_finale.as_ref(){
    if automation.reference_sha256.as_deref()!=Some("adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565"){return Err("Typed brightness routing belongs to a different score".into());}
    let fixture=FinaleBrightnessFixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/finale-brightness-drives.json"),[include_bytes!("../../docs/research/lateralus/choreography-finale-guitar-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-fullband-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-feet-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-wind-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-ride-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-spiral-brightness-components.json")])?;
    fixture.validate_pinned_document(document)?;let neutral=*document==fixture.document;
    let signal_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(30047).any(|(a,b)|a!=b)))||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,30047.0/60.0)));
    if !neutral&&signal_changed{return Err("Typed finale brightness requires authenticated studio signals".into());}
    let changed=(26340..30047).any(|i|output[i][7].to_bits()!=approved_frames[i][7].to_bits());
    if !neutral||(!changed&&!signal_changed){let mut frames=Vec::new();for i in 26340..30047{if output[i][7].to_bits()!=approved_frames[i][7].to_bits(){return Err("Typed finale brightness cannot combine with another brightness edit in its source window".into());}let(v,projection)=fixture.evaluate_frame(i,document)?;output[i][7]=v;frames.push(serde_json::json!({"frame":i,"value":projection}));}let trace=serde_json::json!({"clock":{"fps":60,"first_frame":26340,"end_frame_exclusive":30047},"parameter_id":"color.brightness","frames":frames});if !score.get("routing_projection").is_some_and(|v|v.is_array()){score["routing_projection"]=serde_json::json!([])}score["routing_projection"].as_array_mut().ok_or("invalid routing projection")?.push(trace);}
}
if let Some(document)=routing_brightness_held.as_ref(){
    if automation.reference_sha256.as_deref()!=Some("adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565"){return Err("Typed brightness routing belongs to a different score".into());}
    let fixture=RecordedAdditiveFixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/held-brightness-low-drive.json"),include_bytes!("../../docs/research/lateralus/choreography-held-chords-brightness-components.json"),&held_spec())?;
    fixture.validate_pinned_document(document)?;let neutral=*document==fixture.document;
    let signal_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(33856).any(|(a,b)|a!=b)))||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,33856.0/60.0)));
    if !neutral&&signal_changed{return Err("Typed held brightness requires authenticated studio signals".into());}
    let changed=(31860..33856).any(|i|output[i][7].to_bits()!=approved_frames[i][7].to_bits());
    if !neutral||(!changed&&!signal_changed){let mut frames=Vec::new();for i in 31860..33856{if output[i][7].to_bits()!=approved_frames[i][7].to_bits(){return Err("Typed held brightness cannot combine with another brightness edit in its source window".into());}let(v,projection)=fixture.evaluate_frame(i,document)?;output[i][7]=v;frames.push(serde_json::json!({"frame":i,"value":projection}));}let trace=serde_json::json!({"clock":{"fps":60,"first_frame":31860,"end_frame_exclusive":33856},"parameter_id":"color.brightness","frames":frames});if !score.get("routing_projection").is_some_and(|v|v.is_array()){score["routing_projection"]=serde_json::json!([])}score["routing_projection"].as_array_mut().ok_or("invalid routing projection")?.push(trace);}
}
if let Some(document)=routing_brightness_post2.as_ref(){
    if automation.reference_sha256.as_deref()!=Some("adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565"){return Err("Typed brightness routing belongs to a different score".into());}
    let fixture=RecordedAdditiveFixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/post2-brightness-raw-low-drive.json"),include_bytes!("../../docs/research/lateralus/choreography-postchorus2-brightness-components.json"),&post2_spec())?;
    fixture.validate_pinned_document(document)?;let neutral=*document==fixture.document;
    let signal_changed=retuned.as_ref().is_some_and(|replacement|bands.as_ref().map_or(true,|original|replacement.iter().zip(original).take(17160).any(|(a,b)|a!=b)))||automation.crossovers.as_ref().is_some_and(|x|[&x.low_gain,&x.mid_gain,&x.high_gain].iter().any(|lane|gain_changes_before(lane,17160.0/60.0)));
    if !neutral&&signal_changed{return Err("Typed Post2 brightness requires authenticated studio signals".into());}
    let changed=(16303..17160).any(|i|output[i][7].to_bits()!=approved_frames[i][7].to_bits());
    if !neutral||(!changed&&!signal_changed){let mut frames=Vec::new();for i in 16303..17160{if output[i][7].to_bits()!=approved_frames[i][7].to_bits(){return Err("Typed Post2 brightness cannot combine with another brightness edit in its source window".into());}let(v,projection)=fixture.evaluate_frame(i,document)?;output[i][7]=v;frames.push(serde_json::json!({"frame":i,"value":projection}));}let trace=serde_json::json!({"clock":{"fps":60,"first_frame":16303,"end_frame_exclusive":17160},"parameter_id":"color.brightness","frames":frames});if !score.get("routing_projection").is_some_and(|v|v.is_array()){score["routing_projection"]=serde_json::json!([])}score["routing_projection"].as_array_mut().ok_or("invalid routing projection")?.push(trace);}
}
score["frames"] = serde_json::to_value(output)?;
if let Some((first_frame,values))=chorus1_base_trace{score["studio_automation_traces"]["chorus1_post1_brightness_base"]=serde_json::json!({"first_frame":first_frame,"values":values});}
if let Some((first_frame,values))=bridge_base_trace{score["studio_automation_traces"]["bridge_brightness_base"]=serde_json::json!({"first_frame":first_frame,"values":values});}
if let Some((first_frame,automation,drive))=held_fade_trace{score["studio_automation_traces"]["held_brightness_fade"]=serde_json::json!({"first_frame":first_frame,"values":automation});score["studio_drive_traces"]["held_brightness_fade"]=serde_json::json!({"first_frame":first_frame,"values":drive});}
if let Some((first_frame,values))=instrumental_swell_trace{score["studio_drive_traces"]["instrumental_swell_mid"]=serde_json::json!({"first_frame":first_frame,"values":values});}
if let (Some(plan),Some(target))=(&swing_brightness_low,&swing_bridge_brightness_target){
 score["studio_drive_traces"]["swing_bridge_brightness"]=serde_json::json!({"first_frame":target.first_frame,"values":bridge_target_drive_trace(plan,target)});
}
    if let Some(plan)=human_hue {
        if plan.reference_blue!=0.5||plan.reference_orange!=0.4{return Err("Invalid Human hue references".into());}
        human_hue_addition(399.,plan.blue,plan.orange)?;
        if plan.blue!=plan.reference_blue||plan.orange!=plan.reference_orange {
            if score.get("presentation").is_some_and(|v|!v.is_object()){return Err("Invalid presentation metadata".into());}
            if score.get("presentation").is_none(){score["presentation"]=serde_json::json!({});}
            score["presentation"]["human_hue"]=serde_json::json!({"blue":plan.blue,"orange":plan.orange});
        }
    }
    if let Some(plan)=verse_palette {
        let source=verse_palette_source.as_ref().ok_or("Missing verse palette source")?;
        verse_palette_tables(source,PaletteVerse::One,source.timing.verse1[0],Some(plan.verse1))?;
        verse_palette_tables(source,PaletteVerse::Two,source.timing.verse2[0],Some(plan.verse2))?;
        if plan.verse1!=source.timing.verse1||plan.verse2!=source.timing.verse2 {
            if score.get("presentation").is_some_and(|v|!v.is_object()){return Err("Invalid presentation metadata".into());}
            if score.get("presentation").is_none(){score["presentation"]=serde_json::json!({});}
            score["presentation"]["verse_palette"]=serde_json::json!({"verse1":plan.verse1,"verse2":plan.verse2});
        }
    }
    if let Some(curve)=&gradient_width {
        if let Some(stream)=gradient_width_stream(frames.len() as f64/fps,curve)? {
            if score.get("presentation").is_some_and(|v|!v.is_object()){return Err("Invalid presentation metadata".into());}
            if score.get("presentation").is_none(){score["presentation"]=serde_json::json!({});}
            score["presentation"]["gradient_width"]=serde_json::to_value(stream)?;
        }
    }
    println!("{}", serde_json::to_string(&score)?);
    Ok(())
}
