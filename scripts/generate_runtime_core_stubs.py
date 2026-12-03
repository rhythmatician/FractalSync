"""Generate runtime_core Python stubs by introspecting the live module.

Replaces the previous metadata-based generator (which consumed a
hand-written ``export_binding_metadata()`` copy of every signature in
pybindings.rs — a third copy of the API surface that could drift
unchecked). Structure (names, parameters, defaults, member presence) now
comes from the compiled module itself, so it can never drift from the
bindings. Only Python-facing type annotations live in the table below,
because PyO3 0.21 does not expose Python types through introspection.

Usage:
    python scripts/generate_runtime_core_stubs.py
    # writes to backend/stubs/runtime_core/__init__.pyi
    python scripts/generate_runtime_core_stubs.py -o /tmp/stubs
    # writes to /tmp/stubs/runtime_core/__init__.pyi

Requires the ``runtime_core`` extension to be importable (run
``maturin develop --release`` in runtime-core/ first).
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any, Callable

import runtime_core as rc

# ---------------------------------------------------------------------------
# Type-annotation table.
#
# Keys are "callable or member" identifiers; values are (params, return)
# annotation strings where params maps parameter name -> annotation. A
# parameter present in the live signature but absent here gets no
# annotation (rendered bare, which mypy treats as Unknown). Defaults are
# always taken from the live module, never from this table.
#
# This table is the ONLY hand-maintained part. It changes rarely (types
# are stable; names/params/defaults are not) and any mismatch between
# table keys and the live module is reported by the generator.
# ---------------------------------------------------------------------------

RET = "__return__"

FUNCTION_TYPES: dict[str, dict[str, str]] = {
    "orbit_control_schema_json": {"k_bands": "int", RET: "str"},
    "player_location_schema": {RET: "tuple[str, int]"},
    "patchbay_tutorial_gain_window": {"samples": "Sequence[Sequence[float]]", RET: "list[float] | None"},
    "patchbay_attack_band_evidence": {"window": "Sequence[Sequence[float]]", "tempos": "Sequence[float]", RET: "list[list[float]] | None"},
    "camera_turn_sensitivity": {"rgba": "Sequence[int]", "side": "int", RET: "float | None"},
    "reprise_spectral_similarity": {
        "reference": "Sequence[Sequence[float]]", "current": "Sequence[Sequence[float]]",
        RET: "list[float] | None",
    },
    "patchbay_relationship_rank_input": {
        "confidence": "Sequence[float]", "residual": "float", "variance": "float",
        "coefficients": "Sequence[int]", "evidence": "Sequence[Sequence[float]]",
        "scores": "Sequence[float]", RET: "tuple[list[int], list[float]] | None",
    },
    "patchbay_tutorial_command_json": {
        "x": "float", "y": "float", "phases": "Sequence[float]",
        "gains": "Sequence[float]", "max_speed": "float", RET: "str",
    },
    "patchbay_tutorial_step_json": {
        "x": "float", "y": "float", "phases": "Sequence[float]",
        "gains": "Sequence[float]", "max_speed": "float", "dt": "float", RET: "str",
    },
    "patchbay_tutorial_rotating_step_json": {
        "x": "float", "y": "float", "phase_vectors": "Sequence[Sequence[float]]",
        "gains": "Sequence[float]", "max_speed": "float", "dt": "float", RET: "str",
    },
    "player_location_observation": {
        "c_re": "float", "c_im": "float", "vx": "float", "vy": "float", RET: "list[float]",
    },
    "principal_fixed_point": {"c": "complex", RET: "complex"},
    "fixed_point_effect_headings": {"c": "complex", RET: "list[float] | None"},
    "tether_schema_json": {RET: "str"},
    "tether_rho": {"c": "complex", "epsilon": "float", RET: "float"},
    "controls_v2_schema_json": {RET: "str"},
    "legacy_visual_schema_json": {RET: "str"},
    "legacy_visual_export_ranges_json": {RET: "str"},
    "audio_feature_averages_json": {
        "values": "Sequence[float]",
        "features_per_frame": "int",
        RET: "str",
    },
    "legacy_audio_feature_averages_json": {"values": "Sequence[float]", RET: "str"},
    "decode_orbit_control_json": {
        "values": "Sequence[float]",
        "k_bands": "int",
        RET: "str",
    },
    "decode_controls_v2_json": {"values": "Sequence[float]", RET: "str"},
    "decode_legacy_visual_json": {
        "values": "Sequence[float]",
        "rms": "Optional[float]",
        "onset": "Optional[float]",
        RET: "str",
    },
    "orbit_visual_parameters_json": {
        "c_re": "float",
        "c_im": "float",
        "controls_json": "str",
        "rms": "float",
        "onset": "float",
        RET: "str",
    },
    "legacy_orbit_drive_inputs_json": {
        "rms": "float",
        "onset": "float",
        RET: "str",
    },
    "controls_v2_visual_parameters_json": {
        "c_re": "float",
        "c_im": "float",
        "controls_json": "str",
        "presentation": "Optional[tuple[float, float, float, float]]",
        RET: "str",
    },
    "model_output_kind": {
        "model_type": "Optional[str]",
        "controls_version": "Optional[str]",
        RET: "str",
    },
    "set_distance_field_py": {
        "data": "Sequence[Sequence[float]]",
        "xmin": "float",
        "xmax": "float",
        "ymin": "float",
        "ymax": "float",
        RET: "None",
    },
    "sample_distance_field_py": {
        "coords": "Sequence[complex]",
        RET: "list[float]",
    },
    "get_builtin_distance_field_py": {
        "name": "str",
        RET: "tuple[int, int, float, float, float, float]",
    },
    "residual_phases_for_seed_py": {
        "seed": "int",
        "k_residuals": "int",
        RET: "list[float]",
    },
    "mandelbrot_distance_estimate": {
        "coords": "Union[Sequence[complex], tuple[Sequence[float], Sequence[float]]]",
        "ys": "Optional[Sequence[float]]",
        RET: "list[float]",
    },
    "mandelbrot_distance_estimate_py": {
        "coords": "Union[Sequence[complex], tuple[Sequence[float], Sequence[float]]]",
        "ys": "Optional[Sequence[float]]",
        RET: "list[float]",
    },
    "mandelbrot_cardioid_proximity_batch": {
        "coords": "Sequence[complex]",
        RET: "list[float]",
    },
    "orbit_path_metrics_py": {
        "coords": "Sequence[complex]",
        RET: "tuple[float, float, float]",
    },
    "compute_runtime_visual_metrics": {
        "image": "Sequence[float]",
        "width": "int",
        "height": "int",
        "channels": "int",
        "c": "complex",
        "max_iter": "int",
        RET: "RuntimeVisualMetrics",
    },
    "lobe_point_at_angle": {
        "lobe": "int",
        "sub_lobe": "int",
        "theta": "float",
        "s": "float",
        RET: "complex",
    },
    "cycle_observation_channels_from_tick": {
        "tick": "dict",
        RET: "list[tuple[str, float]]",
    },
    "base_feature_channels_from_tick": {
        "tick": "dict",
        RET: "list[tuple[str, float]]",
    },
    # ---- Manifold physics (issue #106) ----
    "manifold_signed_distance": {"c": "complex", RET: "float"},
    "manifold_regularized_distance": {
        "c": "complex",
        "epsilon": "float",
        RET: "float",
    },
    "manifold_mandelbrot_scale": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "float",
    },
    "manifold_scale_gradient": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "tuple[float, float]",
    },
    "manifold_scale_hessian": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "list[list[float]]",
    },
    "manifold_induced_metric": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "list[list[float]]",
    },
    "manifold_kinetic_energy": {
        "vx": "float",
        "vy": "float",
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "float",
    },
    "manifold_potential_energy": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "float",
    },
    "manifold_wall_potential": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "float",
    },
    "manifold_wall_force": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "tuple[float, float]",
    },
    "manifold_total_energy": {
        "vx": "float",
        "vy": "float",
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "float",
    },
    "manifold_christoffel_symbols": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "list[list[list[float]]]",
    },
    "manifold_geodesic_acceleration": {
        "vx": "float",
        "vy": "float",
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "tuple[float, float]",
    },
    "manifold_potential_force": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "tuple[float, float]",
    },
    "manifold_apply_generalized_force": {
        "qx": "float",
        "qy": "float",
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "tuple[float, float]",
    },
    "manifold_drag_force": {
        "vx": "float",
        "vy": "float",
        "c": "complex",
        "beta": "float",
        "config": "ManifoldConfig",
        RET: "tuple[float, float]",
    },
    "manifold_integrate_step": {
        "c_re": "float",
        "c_im": "float",
        "vx": "float",
        "vy": "float",
        "qx": "float",
        "qy": "float",
        "beta": "float",
        "dt": "float",
        "config": "ManifoldConfig",
        RET: "tuple[float, float, float, float, EnergyInfo]",
    },
    "manifold_embedding": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "tuple[float, float, float]",
    },
    "manifold_jacobian": {
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "list[list[float]]",
    },
    "manifold_q_dot": {
        "vx": "float",
        "vy": "float",
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "tuple[float, float, float]",
    },
    "manifold_sigma_dot": {
        "vx": "float",
        "vy": "float",
        "c": "complex",
        "config": "ManifoldConfig",
        RET: "float",
    },
    "manifold_unsigned_distance": {"c": "complex", RET: "float"},
    "geometry_provider_query": {"c": "complex", "epsilon": "float", RET: "str"},
    "evaluate_curriculum_feasibility": {
        "start": "tuple[float, float]",
        "target": "tuple[float, float]",
        "metric": "str",
        "intrinsic_tolerance": "float",
        "start_sample": "int",
        "deadline_sample": "int",
        "kinetic_action_budget": "float | None",
        "default_raster_window": "tuple[tuple[float, float], tuple[float, float]] | None",
        RET: "str",
    },
    "geometry_provider_version": {RET: "str"},
    "geometry_provider_scale_alpha": {RET: "float"},
}

# Per-class member annotations. "__init__" uses the constructor's
# __text_signature__ parameter names. Getters (getset_descriptor) are
# rendered as @property with the annotation from ATTR_TYPES.
CLASS_METHOD_TYPES: dict[str, dict[str, dict[str, str]]] = {
    "C3PerformanceExecutor": {
        "__init__": {"time": "float", "position": "Sequence[float]", RET: "None"},
        "advance": {"time": "float", RET: "list[float]"},
        "retarget": {"time": "float", "target": "Sequence[float]", "duration": "float", RET: "list[float]"},
        "state": {RET: "list[float]"},
        "time": {RET: "float"},
        "render_values": {RET: "list[float]"},
        "version": {RET: "str"},
    },
    "C3PerformanceScore": {
        "__init__": {"json": "str", RET: "None"},
        "sample": {"time": "float", RET: "list[float]"},
        "render_values": {"time": "float", RET: "list[float]"},
        "version": {RET: "str"},
    },
    "C3TrajectoryScore": {
        "__init__": {"json": "str", RET: "None"},
        "sample": {"time": "float", RET: "list[float]"},
        "version": {RET: "str"},
    },
    "C3TrajectoryExecutor": {
        "__init__": {"time": "float", "position": "Sequence[float]", RET: "None"},
        "advance": {"time": "float", RET: "list[float]"},
        "retarget": {"time": "float", "target": "Sequence[float]", "duration": "float", RET: "list[float]"},
        "state": {RET: "list[float]"},
        "time": {RET: "float"},
        "end_time": {RET: "Optional[float]"},
        "version": {RET: "str"},
    },
    "FeatureExtractor": {
        "__init__": {
            "sr": "int",
            "hop_length": "int",
            "n_fft": "int",
            "include_delta": "bool",
            "include_delta_delta": "bool",
            RET: "None",
        },
        "num_features_per_frame": {RET: "int"},
        "extract_reprise_chroma": {"audio": "Sequence[float]", RET: "list[list[float]]"},
        "extract_windowed_features": {
            "audio": "Union[Sequence[float], NDArray[np.floating]]",
            "window_frames": "int",
            RET: "NDArray",
        },
        "test_simple": {RET: "list[float]"},
        "compute_normalization_stats": {
            "all_features": "Union[Sequence[Sequence[float]], Sequence[NDArray[np.floating]]]",
            RET: "None",
        },
        "normalize_features": {
            "features": "Union[Sequence[float], NDArray[np.floating]]",
            RET: "list[float]",
        },
    },
    "ResidualParams": {
        "__init__": {
            "k_residuals": "int",
            "residual_cap": "float",
            "radius_scale": "float",
            RET: "None",
        },
    },
    "OrbitState": {
        "__init__": {
            "lobe": "int",
            "sub_lobe": "int",
            "theta": "float",
            "omega": "float",
            "s": "float",
            "alpha": "float",
            "k_residuals": "int",
            "residual_omega_scale": "float",
            "seed": "Optional[int]",
            RET: "None",
        },
        "new_with_seed": {
            "lobe": "int",
            "sub_lobe": "int",
            "theta": "float",
            "omega": "float",
            "s": "float",
            "alpha": "float",
            "k_residuals": "int",
            "residual_omega_scale": "float",
            "seed": "int",
            RET: "OrbitState",
        },
        "new_default_seeded": {"seed": "int", RET: "OrbitState"},
        "advance": {"dt": "float", RET: "None"},
        "carrier": {RET: "complex"},
        "residual_phases": {RET: "list[float]"},
        "residual_omegas": {RET: "list[float]"},
        "synthesize": {
            "residual_params": "ResidualParams",
            "band_gates": "Optional[list[float]]",
            RET: "complex",
        },
        "step": {
            "dt": "float",
            "residual_params": "ResidualParams",
            "band_gates": "Optional[list[float]]",
            RET: "complex",
        },
    },
    "PlayerState": {
        "__init__": {
            "lobe": "int",
            "sub_lobe": "int",
            "s": "float",
            "alpha": "float",
            RET: "None",
        },
        "apply_controls": {
            "s": "float",
            "alpha": "float",
            "omega_scale": "float",
            RET: "None",
        },
        "set_lobe": {"lobe": "int", "sub_lobe": "int", RET: "None"},
        "set_max_step": {"max_step": "float", RET: "None"},
        "step": {
            "dt": "float",
            "h": "float",
            "band_gates": "Optional[list[float]]",
            RET: "tuple[float, float]",
        },
    },
    "OrbitController": {
        "__init__": {
            "s": "float",
            "alpha": "float",
            "omega": "float",
            RET: "None",
        },
        "apply_controls": {"s": "float", "alpha": "float", RET: "None"},
        "set_momentum": {"on": "bool", RET: "None"},
        "set_drag": {"drag": "float", RET: "None"},
        "set_thrust": {"thrust": "float", RET: "None"},
        "set_energy": {"energy": "float", RET: "None"},
        "set_c": {"re": "float", "im": "float", RET: "None"},
        "set_manifold_physics": {"on": "bool", RET: "None"},
        "set_manifold_config": {"config": "ManifoldConfig", RET: "None"},
        "set_manifold_drag": {"drag": "float", RET: "None"},
        "step": {
            "dt": "float",
            "band_gates": "Optional[list[float]]",
            "h": "float",
            RET: "tuple[float, float]",
        },
        "step_with_controls": {
            "dt": "float",
            "controls": "MotionControls",
            RET: "tuple[float, float]",
        },
        "debug_snapshot": {RET: "dict[str, object]"},
    },
    "AnalysisTimebase": {
        "__init__": {RET: "None"},
        "ingest": {
            "samples": "Union[Sequence[float], NDArray[np.floating]]",
            "source_sample_rate": "int",
            "source_start_frame": "int",
            RET: "list[dict]",
        },
        "flush": {RET: "list[dict]"},
        "reset": {RET: "None"},
        "diagnostics": {RET: "dict"},
    },
    "ManifoldConfig": {
        "__init__": {
            "d_ref": "float",
            "epsilon": "float",
            "lambda_sq": "float",
            "kappa": "float",
            "mu": "float",
            RET: "None",
        },
    },
    "CycleMode": {
        "phase_at": {"delta_seconds": "float", RET: "float"},
        "time_to_next": {"reference_phase": "float", RET: "Optional[float]"},
        "to_dict": {RET: "dict"},
    },
    "CockpitRope": {
        "__init__": {RET: "None"},
        "step_analog": {
            "x": "float", "y": "float", "rho": "float", "aim_x": "float",
            "aim_y": "float", "grip": "float", "reel_rate": "float", "dt": "float",
            RET: "tuple[float, float]",
        },
        "state": {RET: "tuple[float, float, float, float, float, float, float]"},
        "fork": {RET: "CockpitRope"},
        "reset": {RET: "None"},
    },
    "PatchbayAttackClock": {
        "__init__": {"nominal_frequency": "float", RET: "None"},
        "observe": {"time": "float", "amplitude": "float", RET: "tuple[float, float] | None"},
    },
    "CycleBank": {
        "__init__": {"config": "Optional[dict]", RET: "None"},
        "observe_tick": {"tick": "dict", RET: "list[CycleMode]"},
        "observe": {
            "sample_index": "int",
            "dt_seconds": "float",
            "stream_epoch": "int",
            "channels": "Sequence[tuple[str, float]]",
            RET: "list[CycleMode]",
        },
        "modes": {RET: "list[CycleMode]"},
        "modes_as_dicts": {RET: "list[dict]"},
        "latest_relations": {RET: "list[dict]"},
        "patchbay_relationship_candidates_json": {RET: "str"},
        "num_modes": {RET: "int"},
        "reset": {RET: "None"},
    },
}

# Attribute annotations for getset_descriptor members (rendered as
# @property). Types inferred from a live instance where possible; this
# table is the fallback / authority.
ATTR_TYPES: dict[str, dict[str, str]] = {
    "EnergyInfo": {"ledger_json": "str"},
    "ResidualParams": {
        "k_residuals": "int",
        "residual_cap": "float",
        "radius_scale": "float",
    },
    "OrbitState": {
        "lobe": "int",
        "sub_lobe": "int",
        "theta": "float",
        "omega": "float",
        "s": "float",
        "alpha": "float",
    },
    "PlayerState": {"c_re": "float", "c_im": "float", "speed": "float"},
    "OrbitController": {
        "c_re": "float",
        "c_im": "float",
        "theta": "float",
        "manifold_physics": "bool",
        "manifold_error": "Optional[str]",
        "manifold_config": "ManifoldConfig",
        "manifold_drag": "float",
        "planar_velocity": "tuple[float, float]",
    },
    "ManifoldConfig": {
        "d_ref": "float",
        "epsilon": "float",
        "lambda_sq": "float",
        "kappa": "float",
        "mu": "float",
    },
    "FeatureExtractor": {
        "feature_mean": "Optional[list[float]]",
        "feature_std": "Optional[list[float]]",
    },
    "CycleBank": {"version": "str"},
    "CycleMode": {
        "id": "int",
        "frequency_hz": "float",
        "phase": "float",
        "strength": "float",
        "confidence": "float",
        "channel_support": "float",
        "age": "int",
        "missing_observations": "int",
        "frequency_slope": "float",
        "frequency_uncertainty": "float",
    },
    "RuntimeVisualMetrics": {
        "edge_density": "float",
        "color_uniformity": "float",
        "brightness_mean": "float",
        "brightness_std": "float",
        "brightness_range": "float",
        "mandelbrot_membership": "bool",
    },
}

# Constants rendered as module-level typed names. Values come from the
# live module; only the annotation is declared here.
CONSTANT_TYPES: dict[str, str] = {
    "SAMPLE_RATE": "int",
    "HOP_LENGTH": "int",
    "N_FFT": "int",
    "WINDOW_FRAMES": "int",
    "DEFAULT_K_RESIDUALS": "int",
    "DEFAULT_RESIDUAL_CAP": "float",
    "DEFAULT_RESIDUAL_OMEGA_SCALE": "float",
    "DEFAULT_BASE_OMEGA": "float",
    "DEFAULT_ORBIT_SEED": "int",
    "CONTROLLER_VERSION": "str",
    "TRAJECTORY_VERSION": "str",
    "FEATURE_VERSION": "str",
    "ANALYSIS_PIPELINE_VERSION": "str",
    "CYCLE_BANK_VERSION": "str",
    "NORM_EPS": "float",
}

# Classes to document, in stable order.
CLASS_ORDER = [
    "C3PerformanceScore",
    "C3PerformanceExecutor",
    "C3TrajectoryScore",
    "C3TrajectoryExecutor",
    "FeatureExtractor",
    "AnalysisTimebase",
    "CycleMode",
    "CycleBank",
    "PatchbayAttackClock",
    "ResidualParams",
    "OrbitState",
    "OrbitController",
    "RuntimeVisualMetrics",
    "ManifoldConfig",
    "EnergyInfo",
    "CockpitRope",
    "MotionControls",
    "JuliaViewControls",
    "ControlsV2",
    "ColorIntent",
    "JuliaViewState",
]

# Functions to document, in stable order.
FUNCTION_ORDER = [
    "orbit_control_schema_json",
    "tether_schema_json",
    "tether_rho",
    "player_location_schema",
    "patchbay_tutorial_gain_window",
    "patchbay_attack_band_evidence",
    "camera_turn_sensitivity",
    "reprise_spectral_similarity",
    "patchbay_relationship_rank_input",
    "patchbay_tutorial_command_json",
    "patchbay_tutorial_step_json",
    "patchbay_tutorial_rotating_step_json",
    "player_location_observation",
    "principal_fixed_point",
    "fixed_point_effect_headings",
    "controls_v2_schema_json",
    "legacy_visual_schema_json",
    "legacy_visual_export_ranges_json",
    "audio_feature_averages_json",
    "legacy_audio_feature_averages_json",
    "decode_orbit_control_json",
    "decode_controls_v2_json",
    "decode_legacy_visual_json",
    "orbit_visual_parameters_json",
    "legacy_orbit_drive_inputs_json",
    "controls_v2_visual_parameters_json",
    "model_output_kind",
    "set_distance_field_py",
    "sample_distance_field_py",
    "get_builtin_distance_field_py",
    "residual_phases_for_seed_py",
    "controls_integrate_step",
    "motion_drive_covector",
    "mandelbrot_distance_estimate",
    "mandelbrot_distance_estimate_py",
    "mandelbrot_cardioid_proximity_batch",
    "orbit_path_metrics_py",
    "compute_runtime_visual_metrics",
    "lobe_point_at_angle",
    "cycle_observation_channels_from_tick",
    "base_feature_channels_from_tick",
    "manifold_signed_distance",
    "manifold_regularized_distance",
    "manifold_mandelbrot_scale",
    "manifold_scale_gradient",
    "manifold_scale_hessian",
    "manifold_induced_metric",
    "manifold_embedding",
    "manifold_jacobian",
    "manifold_q_dot",
    "manifold_sigma_dot",
    "manifold_unsigned_distance",
    "manifold_kinetic_energy",
    "manifold_potential_energy",
    "manifold_wall_potential",
    "manifold_wall_force",
    "manifold_total_energy",
    "manifold_christoffel_symbols",
    "manifold_geodesic_acceleration",
    "manifold_potential_force",
    "manifold_apply_generalized_force",
    "manifold_drag_force",
    "manifold_integrate_step",
    "geometry_provider_query",
    "evaluate_curriculum_feasibility",
    "geometry_provider_version",
    "geometry_provider_scale_alpha",
]
HEADER = '''"""Type stubs for the ``runtime_core`` native extension.
Generated by ``scripts/generate_runtime_core_stubs.py`` — do not edit by
hand. Structure (names, parameters, defaults) is introspected from the
compiled module; Python-facing type annotations come from the generator's
annotation tables. Regenerate with:

    maturin develop --release   # in runtime-core/
    python scripts/generate_runtime_core_stubs.py
"""

from typing import Optional, Sequence, Union
from numpy.typing import NDArray
import numpy as np

'''

# Instance-construction recipes for attribute type inference. Classes
# absent from this map fall back to the annotation table. Lookups go
# through getattr because Pylance resolves `runtime_core` to the
# installed stub, which does not declare these classes.
INSTANCE_RECIPES: dict[str, Callable[[], Any]] = {
    "ResidualParams": lambda: getattr(rc, "ResidualParams")(),
    "OrbitState": lambda: getattr(rc, "OrbitState").new_default_seeded(42),
    "FeatureExtractor": lambda: getattr(rc, "FeatureExtractor")(),
}


def _format_default(value: Any) -> str:
    """Render a live default value as stub syntax."""
    if value is Ellipsis:
        # PyO3 renders Optional params with no explicit default as
        # Ellipsis; the stub convention is `...`.
        return "..."
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return repr(value)
    return repr(value)


def _signature_parts(
    func: Any,
    annotations: dict[str, str] | None,
    skip_first_self: bool,
) -> tuple[list[str], str | None]:
    """Build (param strings, return annotation) from a live callable."""
    annotations = annotations or {}
    sig = inspect.signature(func)
    params: list[str] = []
    for i, (name, p) in enumerate(sig.parameters.items()):
        if skip_first_self and i == 0 and name == "self":
            continue
        ann = annotations.get(name)
        if p.default is inspect.Parameter.empty:
            piece = f"{name}: {ann}" if ann else name
        else:
            default = _format_default(p.default)
            piece = f"{name}: {ann} = {default}" if ann else f"{name} = {default}"
        params.append(piece)
    ret = annotations.get(RET)
    return params, ret


def _render_function(name: str, func: Any, annotations: dict[str, str] | None) -> str:
    params, ret = _signature_parts(func, annotations, skip_first_self=False)
    ret_part = f" -> {ret}" if ret else ""
    return f"def {name}({', '.join(params)}){ret_part}: ...\n"


def _render_method(
    cls_name: str, name: str, func: Any, annotations: dict[str, str] | None
) -> str:
    # PyO3 staticmethods surface as plain builtin functions (no `self`
    # first param); instance methods surface as method_descriptor with a
    # leading `self`. Instance methods KEEP `self` in the stub; the
    # skip flag only exists for the (unused) case where a live signature
    # carries an implicit self that the stub must not show.
    is_static = "self" not in inspect.signature(func).parameters
    params, ret = _signature_parts(func, annotations, skip_first_self=False)
    ret_part = f" -> {ret}" if ret else ""
    prefix = "    @staticmethod\n" if is_static else ""
    return f"{prefix}    def {name}({', '.join(params)}){ret_part}: ...\n"


def _render_property(name: str, annotation: str | None, settable: bool) -> str:
    ann = f" -> {annotation}" if annotation else ""
    if settable:
        # Descriptor has fset: render as a mutable attribute so mypy
        # accepts writes (e.g. live_controller mutating OrbitState.s).
        return f"    {name}: {annotation or 'Any'}\n"
    return f"    @property\n    def {name}(self){ann}: ...\n"


def _descriptor_is_settable(cls: type, name: str, descriptor: Any) -> bool:
    """Return True if a getset_descriptor accepts writes.

    PyO3 getset_descriptors do not expose ``fset``, so the only reliable
    test is to attempt a write against a throwaway instance and catch the
    AttributeError that read-only descriptors raise. Instances come from
    INSTANCE_RECIPES (``cls.__new__`` routes to PyO3's ``#[new]`` and
    needs full constructor args).
    """
    recipe = INSTANCE_RECIPES.get(cls.__name__)
    if recipe is None:
        return False
    try:
        instance = recipe()
    except Exception:
        return False
    try:
        descriptor.__set__(instance, None)
    except AttributeError:
        return False
    except Exception:
        # Writable but rejected the None probe value (e.g. type check):
        # the attribute is still settable.
        return True
    return True


def _render_class(cls_name: str, cls: type) -> str:
    lines = [f"class {cls_name}:", ""]
    # Prefer Rust-authored schema if the pyclass exposes `__fields__` /
    # `__methods__` (the single-source-of-truth contract that prevents
    # adding a CycleMode field from silently desyncing seven files).
    # The hand-maintained tables remain a fallback for older classes that
    # have not yet been migrated.
    rust_attr_types: dict | None = getattr(cls, "__fields__", None)
    if callable(rust_attr_types):
        rust_attr_types = rust_attr_types()
    rust_method_types: dict | None = getattr(cls, "__methods__", None)
    if callable(rust_method_types):
        rust_method_types = rust_method_types()
    method_types: dict = rust_method_types or CLASS_METHOD_TYPES.get(cls_name, {})
    attr_types: dict = rust_attr_types or ATTR_TYPES.get(cls_name, {})

    # Constructor from __text_signature__ (PyO3 exposes it on the class).
    init_ann = method_types.get("__init__")
    text_sig = getattr(cls, "__text_signature__", None)
    if text_sig:
        params: list[str] = []
        for raw in text_sig.strip("()").split(","):
            raw = raw.strip()
            if not raw:
                continue
            if "=" in raw:
                pname, default = raw.split("=", 1)
                pname = pname.strip()
                ann = (init_ann or {}).get(pname)
                rendered = _render_text_sig_default(default)
                params.append(
                    f"{pname}: {ann} = {rendered}" if ann else f"{pname} = {rendered}"
                )
            else:
                ann = (init_ann or {}).get(raw)
                params.append(f"{raw}: {ann}" if ann else raw)
        ret = (init_ann or {}).get(RET, "None")
        lines.append(f"    def __init__(self, {', '.join(params)}) -> {ret}: ...")
        lines.append("")

    # Members from the live class, in dir() order (alphabetical, stable).
    # PyO3 `#[pyo3(get)]` fields and `#[getter]` methods surface as
    # getset_descriptors; a descriptor with fset (getter+setter pair or
    # `#[pyo3(get, set)]` field) is rendered as a mutable attribute so
    # mypy accepts writes. Read-only descriptors render as @property.
    for member_name in dir(cls):
        if member_name.startswith("_"):
            continue
        member = getattr(cls, member_name)
        kind = type(member).__name__
        if kind == "getset_descriptor" or not callable(member):
            settable = kind == "getset_descriptor" and _descriptor_is_settable(
                cls, member_name, member
            )
            lines.append(
                _render_property(member_name, attr_types.get(member_name), settable)
            )
        elif callable(member):
            lines.append(
                _render_method(
                    cls_name, member_name, member, method_types.get(member_name)
                )
            )

    lines.append("")
    return "\n".join(lines)


def _coerce_default(raw: str) -> Any:
    """Convert a __text_signature__ default string to a Python value."""
    raw = raw.strip()
    if raw == "None":
        return None
    if raw == "True":
        return True
    if raw == "False":
        return False
    if raw == "...":
        return Ellipsis
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _render_text_sig_default(raw: str) -> str:
    """Render a __text_signature__ default token directly as stub syntax."""
    raw = raw.strip()
    # PyO3 renders Optional params without explicit defaults as `...`;
    # numeric/bool/None tokens pass through unchanged.
    return raw


def _infer_attr_type(cls_name: str, attr: str) -> str | None:
    """Infer an attribute annotation from a live instance value."""
    recipe = INSTANCE_RECIPES.get(cls_name)
    if recipe is None:
        return None
    try:
        inst = recipe()
        value = getattr(inst, attr)
        return type(value).__name__
    except Exception:
        return None


def generate_pyi() -> str:
    out = [HEADER]

    # Constants (values verified live; annotation from table).
    out.append("# Module-level constants (values from the compiled module).\n")
    for name, ann in CONSTANT_TYPES.items():
        if not hasattr(rc, name):
            raise RuntimeError(
                f"Constant {name!r} in annotation table is missing from the live module; "
                "update CONSTANT_TYPES."
            )
        out.append(f"{name}: {ann}\n")
    out.append("\n")

    # Classes.
    for cls_name in CLASS_ORDER:
        if not hasattr(rc, cls_name):
            raise RuntimeError(
                f"Class {cls_name!r} in CLASS_ORDER is missing from the live module; "
                "update CLASS_ORDER."
            )
        out.append(_render_class(cls_name, getattr(rc, cls_name)))
        out.append("\n")

    # Module-level functions.
    for name in FUNCTION_ORDER:
        if not hasattr(rc, name):
            raise RuntimeError(
                f"Function {name!r} in FUNCTION_ORDER is missing from the live module; "
                "update FUNCTION_ORDER."
            )
        out.append(_render_function(name, getattr(rc, name), FUNCTION_TYPES.get(name)))

    # Report table keys that no longer match the live module (drift guard
    # for the annotation tables themselves).
    live_funcs = {
        n for n in dir(rc) if not n.startswith("_") and callable(getattr(rc, n))
    }
    stale = sorted(set(FUNCTION_TYPES) - live_funcs)
    if stale:
        raise RuntimeError(
            f"FUNCTION_TYPES has stale entries not on the module: {stale}"
        )

    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    # The installed wheel exports a *package* (has ``__init__.py``), so
    # the matching Pyright stub must be at
    # ``<out_dir>/runtime_core/__init__.pyi``. Writing a flat
    # ``<out_dir>/runtime_core.pyi`` would be silently ignored by Pyright
    # for ``import runtime_core`` resolution because the stub is searched
    # by import name, not by filename. Always write the package form.
    parser.add_argument(
        "-o",
        "--output-dir",
        default="backend/stubs",
        help=(
            "Parent directory that will contain the ``runtime_core`` "
            "package stub. The script always writes to "
            "``<output-dir>/runtime_core/__init__.pyi``."
        ),
    )
    args = parser.parse_args()

    pyi_text = generate_pyi()

    package_dir = Path(args.output_dir) / "runtime_core"
    package_dir.mkdir(parents=True, exist_ok=True)
    out_path = package_dir / "__init__.pyi"
    out_path.write_text(pyi_text, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
