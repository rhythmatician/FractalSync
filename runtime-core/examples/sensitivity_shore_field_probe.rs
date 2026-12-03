//! Reproducible diagnostics for the smooth quartic response field.
//!
//! This does not install a Physics provider, reuse a signed-distance slot, or
//! assert natural-sensitivity fidelity through the Shore. The mechanical cases
//! integrate the stated conformal, zero-force, zero-potential model only.

use num_complex::Complex64;
use num_traits::ToPrimitive;
use runtime_core::operational_field::verification::neighboring_evidence;
use runtime_core::operational_field::{FieldJet, GeometryUnavailable};
use runtime_core::sensitivity_atlas::interval::{ComplexInterval, Interval, Rational};
use runtime_core::sensitivity_atlas::shore_bounds::quartic_field_bounds;
use runtime_core::sensitivity_atlas::shore_field::{
    quartic_log_gain_epsilon_derivative, quartic_preimage_jet, reciprocal_square_jet,
};
use serde_json::{json, Value};
use std::path::Path;

const FIELD_VERSION: &str = "experimental-quartic-response-field/1";
type State = [f64; 5]; // x, y, vx, vy, accumulated metric-modulation work

fn exact(value: f64) -> Rational {
    Rational::from_float(value).expect("finite diagnostic constant")
}

fn bound_json(value: &Rational) -> Value {
    let mut upper = value.to_f64().expect("representable diagnostic bound");
    if exact(upper) < *value {
        upper = upper.next_up();
    }
    json!({"exact": value.to_string(), "upper_binary64": upper})
}

fn rectangle(bounds: [[f64; 2]; 2]) -> ComplexInterval {
    ComplexInterval::new(
        Interval::new(exact(bounds[0][0]), exact(bounds[0][1])).unwrap(),
        Interval::new(exact(bounds[1][0]), exact(bounds[1][1])).unwrap(),
    )
}

fn field_report(epsilon: f64) -> Result<Value, String> {
    let shore = quartic_preimage_jet(Complex64::new(-2.0, 0.0), epsilon)?;
    let region = [[-2.125, -1.875], [-0.125, 0.125]];
    let bounds =
        quartic_field_bounds(&rectangle(region), &exact(epsilon)).map_err(|e| e.to_string())?;
    let transition_width = epsilon * epsilon / 6.0;
    let mut differential = Vec::new();
    for x in [-2.0, -1.0, 0.0, 1.0, 2.0] {
        for y in [-1.0, 0.0, 1.0] {
            let point = [-2.0 + x * transition_width, y * transition_width];
            let evidence = neighboring_evidence(
                |p| {
                    quartic_preimage_jet(Complex64::new(p[0], p[1]), epsilon)
                        .map(|jet| FieldJet {
                            value: jet.log_gain,
                            gradient: jet.gradient,
                            hessian: jet.hessian,
                        })
                        .map_err(|_| GeometryUnavailable)
                },
                point,
                transition_width * 1e-3,
            )
            .map_err(|e| format!("differential verifier failed: {e:?}"))?;
            let passed = evidence.passes(1e-4);
            if !passed {
                return Err(format!(
                    "differential consistency failed at {point:?}: {evidence:?}"
                ));
            }
            differential.push(json!({"point":point,"evidence":evidence,"passed":passed}));
        }
    }
    let mut cusp = Vec::new();
    for fraction in [1e-2, 1e-3, 1e-4] {
        let delta = transition_width * fraction;
        let mut sides = Vec::new();
        for sign in [-1.0, 1.0] {
            let c = Complex64::new(-2.0 + sign * delta, 0.0);
            let actual_displacement = c.re + 2.0;
            let z = reciprocal_square_jet(c)?;
            // Continuation of the original quadratic-floor scalar. It has a
            // well-defined value at -2 but no differentiable extension there.
            let quadratic_h = -0.5 * (z.value.norm() + epsilon * epsilon).ln();
            let quartic_h = quartic_preimage_jet(c, epsilon)?.log_gain;
            sides.push(json!({
                "displacement":actual_displacement,
                "quadratic_difference_quotient":(quadratic_h+epsilon.ln())/actual_displacement,
                "quartic_difference_quotient":(quartic_h+epsilon.ln())/actual_displacement
            }));
        }
        cusp.push(json!({"relative_to_transition_width":fraction,"sides":sides}));
    }
    let mut profile = Vec::new();
    for i in 0..=400 {
        let x = -2.125 + 0.25 * i as f64 / 400.0;
        let c = Complex64::new(x, 0.0);
        let z = reciprocal_square_jet(c)?;
        let jet = quartic_preimage_jet(c, epsilon)?;
        let quadratic = 1.0 / (z.value.norm() + epsilon * epsilon).sqrt();
        profile.push(json!({
            "real":x,"quartic_gain":jet.log_gain.exp(),"quadratic_gain":quadratic,
            "quartic_gradient_x":jet.gradient[0],"quartic_hessian_xx":jet.hessian[0][0],
            "quadratic_gradient_x":if z.value.norm()>0.0 {
                Some(-0.5*(z.value.conj()*z.first).re / (z.value.norm()*(z.value.norm()+epsilon*epsilon)))
            } else {None}
        }));
    }
    Ok(json!({
        "epsilon":epsilon,
        "shore":{"gain":shore.log_gain.exp(),"gradient":shore.gradient,"hessian":shore.hessian,
            "curvature":-(-2.0*shore.log_gain).exp()*(shore.hessian[0][0]+shore.hessian[1][1]),
            "epsilon_partial":quartic_log_gain_epsilon_derivative(Complex64::new(-2.0,0.0),epsilon)?},
        "leading_transition_width":transition_width,
        "regional_bounds":{"rectangle":region,
            "invariant_derivative_abs_upper":bounds.invariant_derivative_abs_upper.iter().map(bound_json).collect::<Vec<_>>(),
            "metric_coefficient_exact":[bounds.metric_coefficient.lo.to_string(),bounds.metric_coefficient.hi.to_string()],
            "gradient_norm":bound_json(&bounds.gradient_norm_upper),
            "hessian_norm":bound_json(&bounds.hessian_norm_upper),
            "hessian_lipschitz":bound_json(&bounds.hessian_lipschitz_upper),
            "curvature":bound_json(&bounds.curvature_upper),
            "norm_convention":"Euclidean induced norms; exact mathematical field, excluding f64 evaluation error"},
        "differential_checks":{"tolerance":1e-4,"passed":true,"samples":differential},
        "cusp_comparison":{"quadratic_left_limit":3.0/(epsilon*epsilon),
            "quadratic_right_limit":-3.0/(epsilon*epsilon),"quartic_both_limits":0.0,"samples":cusp},
        "real_axis_profile":profile
    }))
}

#[derive(Clone, Copy)]
enum Floor {
    Fixed(f64),
    Pulse { low: f64, high: f64, duration: f64 },
}

impl Floor {
    fn at(self, time: f64) -> (f64, f64) {
        match self {
            Self::Fixed(epsilon) => (epsilon, 0.0),
            Self::Pulse {
                low,
                high,
                duration,
            } => {
                if time <= 0.0 || time >= duration {
                    return (low, 0.0);
                }
                let s = time / duration;
                let envelope = 256.0 * s.powi(4) * (1.0 - s).powi(4);
                let derivative =
                    1024.0 * s.powi(3) * (1.0 - s).powi(3) * (1.0 - 2.0 * s) / duration;
                let log_range = (high / low).ln();
                let epsilon = low * (log_range * envelope).exp();
                // The envelope and its first three derivatives vanish at both
                // ends. Its constant extension is C3 at this pulse's endpoints.
                (epsilon, epsilon * log_range * derivative)
            }
        }
    }
}

fn kinetic(state: State, floor: Floor, time: f64) -> Result<f64, String> {
    let jet = quartic_preimage_jet(Complex64::new(state[0], state[1]), floor.at(time).0)?;
    Ok(0.5 * (2.0 * jet.log_gain).exp() * (state[2] * state[2] + state[3] * state[3]))
}

fn derivative(
    state: State,
    floor: Floor,
    time: f64,
    metric_time_term: bool,
) -> Result<State, String> {
    let c = Complex64::new(state[0], state[1]);
    let (epsilon, epsilon_dot) = floor.at(time);
    let jet = quartic_preimage_jet(c, epsilon)?;
    let h_time = quartic_log_gain_epsilon_derivative(c, epsilon)? * epsilon_dot;
    let velocity_squared = state[2] * state[2] + state[3] * state[3];
    let along = jet.gradient[0] * state[2] + jet.gradient[1] * state[3];
    let temporal = if metric_time_term { 2.0 * h_time } else { 0.0 };
    // For G=exp(2h)I and Q=U=0, Euler-Lagrange gives
    // v_dot=|v|² grad(h)-2(grad(h).v)v-2h_t v and E_dot=-2h_t E.
    let result = [
        state[2],
        state[3],
        velocity_squared * jet.gradient[0] - (2.0 * along + temporal) * state[2],
        velocity_squared * jet.gradient[1] - (2.0 * along + temporal) * state[3],
        -h_time * (2.0 * jet.log_gain).exp() * velocity_squared,
    ];
    if result.iter().all(|v| v.is_finite()) {
        Ok(result)
    } else {
        Err("nonfinite diagnostic derivative".into())
    }
}

fn shifted(state: State, rate: State, scale: f64) -> State {
    std::array::from_fn(|i| state[i] + scale * rate[i])
}

fn run(
    initial: State,
    floor: Floor,
    duration: f64,
    steps: usize,
    metric_time_term: bool,
) -> Result<Value, String> {
    let mut state = initial;
    let energy_initial = kinetic(state, floor, 0.0)?;
    let dt = duration / steps as f64;
    let mut worst_balance: f64 = 0.0;
    let mut crossing_time = None;
    let mut trace = Vec::new();
    for step in 0..steps {
        let time = step as f64 * dt;
        let previous = state;
        let k1 = derivative(state, floor, time, metric_time_term)?;
        let k2 = derivative(
            shifted(state, k1, dt / 2.0),
            floor,
            time + dt / 2.0,
            metric_time_term,
        )?;
        let k3 = derivative(
            shifted(state, k2, dt / 2.0),
            floor,
            time + dt / 2.0,
            metric_time_term,
        )?;
        let k4 = derivative(shifted(state, k3, dt), floor, time + dt, metric_time_term)?;
        state = std::array::from_fn(|i| {
            state[i] + dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
        });
        let endpoint_time = (step + 1) as f64 * dt;
        let energy = kinetic(state, floor, endpoint_time)?;
        let balance = energy - energy_initial - state[4];
        worst_balance = worst_balance.max(balance.abs());
        if crossing_time.is_none()
            && (previous[0] + 2.0) * (state[0] + 2.0) <= 0.0
            && previous[0] != state[0]
        {
            crossing_time = Some(time + dt * (-2.0 - previous[0]) / (state[0] - previous[0]));
        }
        if step % (steps / 64).max(1) == 0 || step + 1 == steps {
            trace.push(json!({"time":endpoint_time,"position":[state[0],state[1]],
                "velocity":[state[2],state[3]],"epsilon":floor.at(endpoint_time).0,
                "kinetic_energy":energy,"metric_work":state[4],"balance_residual":balance}));
        }
    }
    Ok(
        json!({"steps":steps,"dt":dt,"duration":duration,"initial_state":initial,
        "final_state":state,"initial_kinetic_energy":energy_initial,"final_kinetic_energy":kinetic(state,floor,duration)?,
        "max_absolute_energy_work_residual":worst_balance,"crossing_time_linear_interpolation":crossing_time,
        "metric_time_term_included":metric_time_term,"trace":trace}),
    )
}

fn intrinsic_time(epsilon: f64, left: f64, right: f64, panels: usize) -> Result<f64, String> {
    let dx = (right - left) / panels as f64;
    let mut sum = 0.0;
    for i in 0..=panels {
        let weight = if i == 0 || i == panels {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        sum += weight
            * quartic_preimage_jet(Complex64::new(left + dx * i as f64, 0.0), epsilon)?
                .log_gain
                .exp();
    }
    Ok(sum * dx / 3.0)
}

fn last_state_difference(refinements: &[Value]) -> f64 {
    let last = &refinements[refinements.len() - 1]["final_state"];
    let previous = &refinements[refinements.len() - 2]["final_state"];
    (0..5)
        .map(|i| (last[i].as_f64().unwrap() - previous[i].as_f64().unwrap()).abs())
        .fold(0.0, f64::max)
}

fn mechanics_report() -> Result<Value, String> {
    let mut fixed = Vec::new();
    for epsilon in [0.125, 0.25, 0.5] {
        let duration = intrinsic_time(epsilon, -2.125, -1.875, 16384)?;
        let coarse_quadrature = intrinsic_time(epsilon, -2.125, -1.875, 8192)?;
        if (duration - coarse_quadrature).abs() > 1e-10 {
            return Err(format!(
                "intrinsic quadrature did not converge: epsilon={epsilon}"
            ));
        }
        for direction in [-1.0, 1.0] {
            let (start, goal) = if direction > 0.0 {
                (-2.125, -1.875)
            } else {
                (-1.875, -2.125)
            };
            let jet = quartic_preimage_jet(Complex64::new(start, 0.0), epsilon)?;
            let initial = [start, 0.0, direction * (-jet.log_gain).exp(), 0.0, 0.0];
            let mut refinements = Vec::new();
            for steps in [128, 256, 512, 1024] {
                let mut result = run(initial, Floor::Fixed(epsilon), duration, steps, true)?;
                result["endpoint_error_from_intrinsic_quadrature"] =
                    (result["final_state"][0].as_f64().unwrap() - goal)
                        .abs()
                        .into();
                refinements.push(result);
            }
            let final_run = refinements.last().unwrap();
            if final_run["endpoint_error_from_intrinsic_quadrature"]
                .as_f64()
                .unwrap()
                > 1e-7
                || final_run["max_absolute_energy_work_residual"]
                    .as_f64()
                    .unwrap()
                    > 1e-7
                || final_run["crossing_time_linear_interpolation"].is_null()
                || last_state_difference(&refinements) > 1e-7
            {
                return Err(format!("fixed-floor mechanical diagnostic did not converge: epsilon={epsilon}, direction={direction}"));
            }
            fixed.push(json!({"epsilon":epsilon,"direction":direction,"goal":goal,
                "independent_intrinsic_travel_time":duration,"quadrature_resolution_difference":(duration-coarse_quadrature).abs(),
                "initial_convention":"matched kinetic energy 1/2; Cartesian velocity depends on the metric",
                "final_pair_max_state_difference":last_state_difference(&refinements),
                "refinements":refinements}));
        }
    }
    let pulse = Floor::Pulse {
        low: 0.125,
        high: 0.5,
        duration: 0.5,
    };
    let initial = [
        -2.125,
        0.0,
        (-quartic_preimage_jet(Complex64::new(-2.125, 0.0), 0.125)?.log_gain).exp(),
        0.0,
        0.0,
    ];
    let mut moving = Vec::new();
    let mut incorrect = Vec::new();
    for steps in [128, 256, 512, 1024] {
        moving.push(run(initial, pulse, 0.5, steps, true)?);
        incorrect.push(run(initial, pulse, 0.5, steps, false)?);
    }
    let moving_error = moving.last().unwrap()["max_absolute_energy_work_residual"]
        .as_f64()
        .unwrap();
    let omitted_error = incorrect.last().unwrap()["max_absolute_energy_work_residual"]
        .as_f64()
        .unwrap();
    if moving_error > 1e-7
        || omitted_error < 1e-3
        || last_state_difference(&moving) > 1e-7
        || last_state_difference(&incorrect) > 1e-7
    {
        return Err(format!(
            "modulation work diagnostic failed: correct={moving_error}, omitted={omitted_error}"
        ));
    }
    let stationary = run([-2.0, 0.0, 0.0, 0.0, 0.0], pulse, 0.5, 128, true)?;
    if stationary["final_state"] != json!([-2.0, 0.0, 0.0, 0.0, 0.0]) {
        return Err("a metric-only floor cycle moved the stationary diagnostic state".into());
    }
    Ok(
        json!({"scope":"Research ODE G=exp(2h)I, no force or potential. No existing flight profile, signed Shore provider, renderer, or crossing-probability claim.",
        "fixed_floor_crossings":fixed,
        "prescribed_metric_only_pulse":{"low":0.125,"high":0.5,"duration":0.5,
            "formula":"epsilon=low*exp(log(high/low)*256*s^4*(1-s)^4), s=t/duration; constant low outside; C3 joins",
            "initial_convention":"same Cartesian position and velocity at the same initial low-floor metric",
            "correct_final_pair_max_state_difference":last_state_difference(&moving),
            "negative_control_final_pair_max_state_difference":last_state_difference(&incorrect),
            "correct_time_dependent_dynamics":moving,"omitted_metric_time_term_negative_control":incorrect,"stationary_cycle":stationary},
        "acceptance_thresholds":{"quadrature_pair_difference":1e-10,"final_pair_state_difference":1e-7,
            "fixed_endpoint_error":1e-7,"correct_energy_work_residual":1e-7,"negative_control_min_residual":1e-3},
        "validation":"Numerical RK4 refinement and independent scalar quadrature; no certified integrator error or adopted C3 presentation interpolation. Event times use linear within-step interpolation and have separate, generally second-order, error."}),
    )
}

fn main() -> Result<(), String> {
    let output = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "tmp/sensitivity-shore-field.json".into());
    let path = Path::new(&output);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let fields = [0.125, 0.25, 0.5]
        .into_iter()
        .map(field_report)
        .collect::<Result<Vec<_>, _>>()?;
    let mechanics = mechanics_report()?;
    let report = json!({"version":FIELD_VERSION,"fields":fields,"mechanics":mechanics,
        "scope":"Operational continuation and derivative bounds of one marked response expression. Whole-Julia sensitivity fidelity remains restricted to separately certified exterior patches.",
        "floor_comparison":"For equal |B| and epsilon, 1 <= quartic_gain/quadratic_gain <= 2^(1/4). The changed floor order is an explicit experimental choice."});
    std::fs::write(
        path,
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "saved {}; all differential, quadrature, refinement, and work-ledger diagnostics passed",
        path.display()
    );
    for field in report["fields"].as_array().unwrap() {
        println!(
            "epsilon={}: peak_gain={}, Hxx(-2)={}, curvature(-2)={}",
            field["epsilon"],
            field["shore"]["gain"],
            field["shore"]["hessian"][0][0],
            field["shore"]["curvature"]
        );
    }
    Ok(())
}
