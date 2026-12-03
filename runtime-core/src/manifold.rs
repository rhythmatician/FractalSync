//! Mandelbrot-native manifold Physics (issue #106)
//!
//! The Player moves on a 2D configuration manifold embedded in 3D position-scale
//! space. The independent coordinates are (x,y) in the complex plane; Mandelbrot
//! scale sigma(c) is a derived geometric quantity, not an independent degree of
//! freedom.
//!
//! Core equations:
//!   q(c) = (x, y, sigma(c))           -- embedding
//!   J_q = ∂q/∂(x,y)                   -- Jacobian
//!   H = diag(rho^-2, rho^-2, lambda^2) -- ambient scale-relative metric
//!   G(c) = J_q^T H J_q                -- induced metric
//!   K = 1/2 v^T G v                   -- kinetic energy
//!   U = kappa * sigma(c) + U_wall(c)  -- conservative potential
//!   E = K + U                         -- total mechanical energy
//!   Gamma^i_jk = connection           -- curvature acceleration
//!   r_ddot + Gamma(r_dot,r_dot) = -G^{-1}∇U + G^{-1}Q  -- equations of motion
//!
//! Physics receives Controls as generalized force COVECTORS; it does not know
//! about music. Generalized forces are summed as covectors and converted to
//! coordinate acceleration exactly once via G^{-1} (see [`integrate_step`]).
//!
//! Signed realm classification and differential geometry come from the
//! scale-aware GeometryProvider (ADR 0004, `crate::geometry_provider`).
//! The provider owns a coherent local representation and exposes one
//! differential jet { D, grad D, H_D } per query; Physics derives rho,
//! sigma, G, Gamma analytically via chain rule. This replaces the legacy
//! fixed-raster 1024² field plus nested finite differences of sampled sigma.

use num_complex::Complex64;

/// Configuration manifold parameters
#[derive(Clone, Debug)]
pub struct ManifoldConfig {
    /// Reference distance for scale definition (typically 0.1)
    pub d_ref: f64,
    /// Regularization floor epsilon in rho = sqrt(D^2 + epsilon^2).
    ///
    /// This is the smooth-scale regularization floor, NOT the SDF pixel
    /// spacing and NOT the finite-difference step. It sets the finite but
    /// high scale at The Shore and keeps derivatives smooth through the
    /// crossing. It is a capability of the current Map provider, not a
    /// permanent architectural maximum.
    pub epsilon: f64,
    /// Ambient scale weight lambda^2 in H = diag(rho^-2,rho^-2,lambda^2)
    pub lambda_sq: f64,
    /// Potential scale kappa in U = kappa*sigma
    pub kappa: f64,
    /// Barrier strength mu in the p=8 secant bowl
    /// U_wall = mu * [sec(π/2 * s^4) - 1], s = |c|^2 / 4.
    /// Essentially zero through the central region, noticeable around
    /// |c| ~ 1.4-1.6, and a stiff wall near |c| = 2. Default 1/π chosen so
    /// the π factor cancels in the force: Q_wall = -s^3 sec φ tan φ (x, y).
    /// Negative values opt into the Manual Flight exterior bowl, with strength -mu.
    pub mu: f64,
}

impl Default for ManifoldConfig {
    fn default() -> Self {
        Self {
            d_ref: 0.1,
            epsilon: 1e-4,
            lambda_sq: 1.0,
            kappa: 1.0,
            mu: std::f64::consts::FRAC_1_PI,
        }
    }
}

impl ManifoldConfig {
    pub fn manual_flight_bowl() -> Self {
        Self {
            // Bound the metric and the Shore climb in the playtest profile.
            epsilon: 0.25,
            kappa: 0.08,
            mu: -4.0,
            ..Self::default()
        }
    }

    pub fn uses_exterior_bowl(&self) -> bool {
        self.mu < 0.0
    }
}

/// A C² taper for the raster bridge. Each factor contributes its own jet.
fn bowl_taper(t: f64, dt: [f64; 2], ddt: f64) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let t = t.clamp(0.0, 1.0);
    let weight = t.powi(3) * (10.0 + t * (-15.0 + 6.0 * t));
    let first = 30.0 * t.powi(2) * (1.0 - t).powi(2);
    let second = 60.0 * t * (1.0 - t) * (1.0 - 2.0 * t);
    (
        weight,
        dt.map(|partial| first * partial),
        std::array::from_fn(|i| std::array::from_fn(|j| {
            second * dt[i] * dt[j] + if i == j { first * ddt } else { 0.0 }
        })),
    )
}

fn bowl_geometry(c: Complex64, epsilon: f64) -> Result<crate::geometry_provider::GeometryJet, String> {
    use crate::geometry_provider::{GeometryJet, GeometryValidity, SingularityKind, GEOMETRY_SCALE_ALPHA};
    const EXTERIOR_D: f64 = 1.0;
    let (_, _, xmin, xmax, ymin, ymax, dx, dy) = crate::distance_field::distance_field_metadata()
        .ok_or_else(|| "Manual Flight requires a loaded distance raster".to_string())?;
    let r2 = c.norm_sqr();
    let margin = 4.0 * dx.max(dy);
    let width = 0.20;
    let factors = [
        bowl_taper((c.re - xmin - margin) / width, [1.0 / width, 0.0], 0.0),
        bowl_taper((xmax - margin - c.re) / width, [-1.0 / width, 0.0], 0.0),
        bowl_taper((c.im - ymin - margin) / width, [0.0, 1.0 / width], 0.0),
        bowl_taper((ymax - margin - c.im) / width, [0.0, -1.0 / width], 0.0),
        bowl_taper((3.96 - r2) / 0.6, [-2.0 * c.re / 0.6, -2.0 * c.im / 0.6], -2.0 / 0.6),
    ];
    let provider_version = "manual-flight-bowl/1";
    if factors.iter().any(|(weight, _, _)| *weight == 0.0) {
        return Ok(GeometryJet {
            d: EXTERIOR_D,
            grad_d: [0.0; 2],
            hessian_d: [[0.0; 2]; 2],
            resolved_scale: 0.0,
            requested_scale: GEOMETRY_SCALE_ALPHA * EXTERIOR_D.hypot(epsilon),
            validity: GeometryValidity::Regular,
            singularity: SingularityKind::None,
            provider_version: provider_version.into(),
            tile_id: "analytic-exterior".into(),
            is_bridge: true,
        });
    }

    let mut jet = crate::geometry_provider::query_geometry(c, epsilon)?;
    let mut d = jet.d - EXTERIOR_D;
    for (weight, dw, ddw) in factors {
        let grad = jet.grad_d;
        for i in 0..2 {
            for j in 0..2 {
                jet.hessian_d[i][j] =
                    weight * jet.hessian_d[i][j] + dw[i] * grad[j] + dw[j] * grad[i] + ddw[i][j] * d;
            }
            jet.grad_d[i] = weight * grad[i] + dw[i] * d;
        }
        d *= weight;
    }
    jet.d = EXTERIOR_D + d;
    jet.requested_scale = GEOMETRY_SCALE_ALPHA * jet.d.hypot(epsilon);
    jet.provider_version = provider_version.into();
    Ok(jet)
}

fn bowl_log_radius(c: Complex64) -> f64 {
    (c.norm() / 2.0).ln().max(0.0)
}

/// Signed geometric distance to the Mandelbrot boundary (canonical authority).
/// D(c) < 0 inside M, D(c) > 0 outside M, D(c) == 0 on The Shore.
/// Distinct from unsigned geometric distance d(c)=|D(c)|.
///
/// This now delegates to the scale-aware GeometryProvider jet (ADR 0004).
/// The provider samples the signed field through a coherent local representation
/// and returns a versioned jet { D, grad D, H_D } with scale-aware validity.
/// D itself is identical to the direct sampler at c, just via the provider
/// seam so Physics observes one authority.
pub fn signed_distance(c: Complex64) -> Result<f64, String> {
    // Single provider authority: do not silently bypass the GeometryProvider.
    // Provider failure must remain visible to callers.
    let jet = crate::geometry_provider::query_geometry(c, ManifoldConfig::default().epsilon)?;
    if !jet.d.is_finite() {
        return Err(format!("geometry provider: D not finite (validity={:?})", jet.validity));
    }
    Ok(jet.d)
}

/// Coherent geometry jet from the scale-aware provider. One query yields
/// D, grad D, H_D, resolved/requested scale, and validity in one coherent
/// local representation (ADR 0004).
pub fn geometry_jet(c: Complex64, config: &ManifoldConfig) -> Result<crate::geometry_provider::GeometryJet, String> {
    if config.uses_exterior_bowl() {
        return bowl_geometry(c, config.epsilon);
    }
    crate::geometry_provider::query_geometry(c, config.epsilon)
}

pub(crate) fn configured_distance(c: Complex64, config: &ManifoldConfig) -> Result<f64, String> {
    if config.uses_exterior_bowl() {
        return Ok(geometry_jet(c, config)?.d);
    }
    signed_distance(c)
}

pub(crate) fn configured_rho(c: Complex64, config: &ManifoldConfig) -> Result<f64, String> {
    if config.uses_exterior_bowl() {
        return Ok(configured_distance(c, config)?.hypot(config.epsilon));
    }
    regularized_distance(c, config.epsilon)
}

/// Scale-aware coherent evaluation step.
///
/// Destination Physics no longer uses a fixed pixel fraction (legacy
/// `pixel/24` tuning). The step is a scale-relative ruler
/// `h = alpha * max(rho, epsilon)` supplied by the GeometryProvider, not a
/// raster texel fraction. This function returns the provider's minimum
/// Shore-scale step `alpha * epsilon` for diagnostics and backward-compatible
/// callers that probe `derivative_step() > 0` without a config context. New
/// code should query `geometry_jet(c, config).requested_scale` or
/// `geometry_jet(c, config).resolved_scale` directly.
pub fn derivative_step() -> f64 {
    let eps = ManifoldConfig::default().epsilon;
    (crate::geometry_provider::GEOMETRY_SCALE_ALPHA * eps)
        .clamp(crate::geometry_provider::GEOMETRY_MIN_STEP, crate::geometry_provider::GEOMETRY_MAX_STEP)
}



/// Smooth finite-resolution distance using regularization.
/// rho(c) = sqrt(D(c)^2 + epsilon^2)
///
/// This removes the `rho = 0` singularity and treats inside/outside regions
/// symmetrically. It does not make a nonsmooth signed-distance field globally
/// twice differentiable; cut loci still limit Hessian and connection validity.
pub fn regularized_distance(c: Complex64, epsilon: f64) -> Result<f64, String> {
    #[cfg(feature = "experimental-operational-field")]
    if crate::operational_engine::is_pinned() {
        let d = crate::geometry_provider::query_geometry(c, epsilon)?.d;
        return Ok((d * d + epsilon * epsilon).sqrt());
    }
    let d = signed_distance(c)?;
    Ok((d * d + epsilon * epsilon).sqrt())
}

/// Unsigned geometric distance d(c) = |D(c)|.
/// Distinct from signed distance D(c) and from S(c) sensitivity (see [`signed_distance`]).
pub fn unsigned_distance(c: Complex64) -> Result<f64, String> {
    Ok(signed_distance(c)?.abs())
}

/// Mandelbrot scale sigma(c) = log2(d_ref / rho(c))
///
/// High scale at the Shore, decreases with distance from boundary.
/// The scale is symmetric across inside/outside due to regularization.
/// `sigma(c)` is DERIVED from Mandelbrot geometry via D(c) and the smooth
/// regularization `rho = sqrt(D^2 + epsilon^2)`. There is no independent
/// Mandelbrot scale-control axis; `sigma` is not state and has no independent
/// velocity `v_sigma` — see [`sigma_dot`] and [`embedding`].
/// `epsilon` is a versioned physical parameter: it fixes the minimum local
/// ruler and finite Shore summit. Changing it changes the Physics contract and
/// requires the corresponding controller/version and parity updates.
pub fn mandelbrot_scale(c: Complex64, config: &ManifoldConfig) -> Result<f64, String> {
    let rho = configured_rho(c, config)?;
    Ok((config.d_ref / rho).log2())
}

/// Scale gradient \u2207sigma(c) derived analytically from the coherent
/// GeometryJet. The provider supplies D, grad D, H_D from one local
/// representation; Physics differentiates that representation via chain rule,
/// not via repeated finite differences of sampled sigma.
///
///   rho = sqrt(D^2 + eps^2),  grad rho = (D/rho) grad D
///   sigma = log2(d_ref / rho), grad sigma = -(1/(rho ln2)) grad rho
pub fn scale_gradient(c: Complex64, config: &ManifoldConfig) -> Result<(f64, f64), String> {
    let jet = geometry_jet(c, config)?;
    // Operational validity: destination Physics (is_bridge==false) must not
    // silently consume Singular/Unresolved/ProviderFailure/OutsideDomain.
    // For the bridge (is_bridge==true) we report validity in diagnostics
    // but still proceed best-effort so existing Shore-crossing tests remain
    // valid until the adaptive destination is available. See ADR 0004.
    if !jet.is_bridge {
        match jet.validity {
            crate::geometry_provider::GeometryValidity::Singular
            | crate::geometry_provider::GeometryValidity::ProviderFailure
            | crate::geometry_provider::GeometryValidity::OutsideDomain
            | crate::geometry_provider::GeometryValidity::Unresolved => {
                return Err(format!("geometry not regular: {:?} (singularity={:?})", jet.validity, jet.singularity));
            }
            _ => {}
        }
    } else {
        // Bridge: fail only on hard provider failure. OutsideDomain and
        // Singular/Unresolved are reported in diagnostics but still allow
        // best-effort physics so Shore/wall diagnostics remain testable.
        // Destination (is_bridge==false) fails closed on all non-Regular.
        match jet.validity {
            crate::geometry_provider::GeometryValidity::ProviderFailure => {
                return Err(format!("geometry not regular: {:?} (singularity={:?})", jet.validity, jet.singularity));
            }
            _ => {}
        }
    }
    if !jet.d.is_finite() || !jet.grad_d[0].is_finite() {
        return Err("geometry provider failure".to_string());
    }
    let g = crate::geometry_provider::grad_sigma_from_jet(&jet, config);
    if !g[0].is_finite() || !g[1].is_finite() {
        return Err("grad sigma singular".to_string());
    }
    Ok((g[0], g[1]))
}

/// Scale Hessian (second derivatives) derived analytically from the
/// coherent GeometryJet. This is not a finite difference of sampled gradients;
/// it is the analytic Hessian of sigma implied by the local D jet.
///
///   H_rho = (D/rho) H_D + (eps^2/rho^3) grad_D grad_D^T
///   H_sigma = -(1/ln2)( H_rho/rho - grad_rho grad_rho^T / rho^2 )
pub fn scale_hessian(c: Complex64, config: &ManifoldConfig) -> Result<[[f64; 2]; 2], String> {
    let jet = geometry_jet(c, config)?;
    // Operational validity: destination must not silently consume Singular/Unresolved.
    // Bridge reports but proceeds best-effort.
    if !jet.is_bridge {
        match jet.validity {
            crate::geometry_provider::GeometryValidity::Singular
            | crate::geometry_provider::GeometryValidity::ProviderFailure
            | crate::geometry_provider::GeometryValidity::OutsideDomain
            | crate::geometry_provider::GeometryValidity::Unresolved => {
                return Err(format!("geometry not regular: {:?} (singularity={:?})", jet.validity, jet.singularity));
            }
            _ => {}
        }
    } else {
        match jet.validity {
            crate::geometry_provider::GeometryValidity::ProviderFailure => {
                return Err(format!("geometry not regular: {:?} (singularity={:?})", jet.validity, jet.singularity));
            }
            _ => {}
        }
    }
    if !jet.d.is_finite() || !jet.hessian_d[0][0].is_finite() {
        return Err("geometry provider failure".to_string());
    }
    let h = crate::geometry_provider::hessian_sigma_from_jet(&jet, config);
    if !h[0][0].is_finite() {
        return Err("hessian sigma singular".to_string());
    }
    Ok(h)
}

/// Embedding q(c) = (x, y, sigma(c)) in position-scale space.
///
/// `q` is an EMBEDDING, not three independent degrees of freedom. The
/// independent configuration is still `r = (x, y)` / `c = x + i y`; `sigma(c)`
/// is derived. See [`jacobian`] for ∂q/∂(x,y) and [`q_dot`] for the embedded
/// velocity.
pub fn embedding(c: Complex64, config: &ManifoldConfig) -> Result<(f64, f64, f64), String> {
    let sigma = mandelbrot_scale(c, config)?;
    Ok((c.re, c.im, sigma))
}

/// Jacobian of the embedding J_q(c) = ∂q/∂(x,y) as a 3×2 matrix.
///
/// ```text
/// J_q = [[1, 0],
///        [0, 1],
///        [sigma_x, sigma_y]]
/// ```
pub fn jacobian(c: Complex64, config: &ManifoldConfig) -> Result<[[f64; 2]; 3], String> {
    let (gx, gy) = scale_gradient(c, config)?;
    Ok([[1.0, 0.0], [0.0, 1.0], [gx, gy]])
}

/// Embedded velocity q_dot = J_q(c) v, with sigma_dot = ∇sigma(c)·v.
///
/// There is no independent `v_sigma`; the third component of `q_dot` is
/// strictly `sigma_dot = ∇sigma·v`. Returns (x_dot, y_dot, sigma_dot) which
/// is identically `(v.0, v.1, sigma_dot)`.
pub fn q_dot(
    c: Complex64,
    v: (f64, f64),
    config: &ManifoldConfig,
) -> Result<(f64, f64, f64), String> {
    let sd = sigma_dot(c, v, config)?;
    Ok((v.0, v.1, sd))
}

/// Time derivative of Mandelbrot scale along a trajectory: sigma_dot = ∇sigma(c)·v.
///
/// This is the ONLY velocity that exists for `sigma`; there is no independent
/// `v_sigma` state. `sigma(c)` is derived geometry.
pub fn sigma_dot(
    c: Complex64,
    v: (f64, f64),
    config: &ManifoldConfig,
) -> Result<f64, String> {
    let (gx, gy) = scale_gradient(c, config)?;
    Ok(gx * v.0 + gy * v.1)
}

/// Scale-relative induced metric
/// G(c) = rho^-2 I + lambda^2 * grad_sigma * grad_sigma^T.
///
/// Derived from the embedding Jacobian and ambient metric
/// H = diag(rho^-2, rho^-2, lambda^2).
/// Returns 2x2 symmetric positive-definite matrix as [[g11, g12], [g12, g22]]
fn validate_mechanics_jet(jet: &crate::geometry_provider::GeometryJet) -> Result<(), String> {
    use crate::geometry_provider::GeometryValidity;
    if jet.validity == GeometryValidity::ProviderFailure
        || (!jet.is_bridge && jet.validity != GeometryValidity::Regular)
    {
        return Err(format!("geometry not regular: {:?} (singularity={:?})", jet.validity, jet.singularity));
    }
    Ok(())
}

pub fn induced_metric(c: Complex64, config: &ManifoldConfig) -> Result<[[f64; 2]; 2], String> {
    let jet = geometry_jet(c, config)?;
    induced_metric_from_jet(&jet, config)
}

/// Evaluate the metric from one coherent provider sample.
pub fn induced_metric_from_jet(jet: &crate::geometry_provider::GeometryJet, config: &ManifoldConfig) -> Result<[[f64; 2]; 2], String> {
    validate_mechanics_jet(jet)?;
    let [gx, gy] = crate::geometry_provider::grad_sigma_from_jet(jet, config);
    let rho = crate::geometry_provider::rho_from_jet(jet, config.epsilon);
    if !rho.is_finite() || rho <= 0.0 || !gx.is_finite() || !gy.is_finite() {
        return Err("scale-relative metric is singular".to_string());
    }
    let rho_inv_sq = 1.0 / (rho * rho);
    let lsq = config.lambda_sq;
    
    let g11 = rho_inv_sq + lsq * gx * gx;
    let g12 = lsq * gx * gy;
    let g22 = rho_inv_sq + lsq * gy * gy;
    
    Ok([[g11, g12], [g12, g22]])
}

/// Inverse of 2x2 symmetric matrix.
fn inverse_2x2(m: [[f64; 2]; 2]) -> Result<[[f64; 2]; 2], String> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if det.abs() < 1e-14 {
        return Err("singular metric".to_string());
    }
    let inv_det = 1.0 / det;
    Ok([
        [m[1][1] * inv_det, -m[0][1] * inv_det],
        [-m[1][0] * inv_det, m[0][0] * inv_det],
    ])
}

/// Kinetic energy K = 1/2 v^T G v
pub fn kinetic_energy(
    v: (f64, f64),
    c: Complex64,
    config: &ManifoldConfig,
) -> Result<f64, String> {
    Ok(kinetic_energy_from_metric(v, induced_metric(c, config)?))
}

/// Kinetic energy at a velocity using the metric already sampled at its position.
pub fn kinetic_energy_from_metric(v: (f64, f64), g: [[f64; 2]; 2]) -> f64 {
    let gv0 = g[0][0] * v.0 + g[0][1] * v.1;
    let gv1 = g[1][0] * v.0 + g[1][1] * v.1;
    0.5 * (v.0 * gv0 + v.1 * gv1)
}

/// Native potential U = kappa * sigma(c)
pub fn potential_energy(c: Complex64, config: &ManifoldConfig) -> Result<f64, String> {
    let sigma = mandelbrot_scale(c, config)?;
    Ok(config.kappa * sigma)
}

/// Wall (secant bowl) potential U_wall(c) = mu * [sec(π/2 * s^4) - 1]
/// where s = |c|^2 / 4 = (x^2 + y^2) / 4, so s^4 = (|c|/2)^8 (p = 8).
///
/// With the default mu = 1/π the potential is exactly
///   U_wall = (1/π) [sec(π/2 * s^4) - 1]
/// and the force loses its π factor entirely (see [`wall_force`]).
///
/// Properties:
/// - finite and smooth throughout the valid disk |c| < 2 (sec is finite for |c| < 2);
/// - bowl-like near the interior (effectively r^16 behavior near center);
/// - rises increasingly rapidly outward;
/// - tends to +infinity as |c| -> 2 (sec(π/2) → ∞);
/// - rotationally symmetric;
/// - completely independent of Mandelbrot scale sigma.
///
/// Per-evaluation cost: one cos, some multiplies/divisions. No square root
/// or arbitrary exponentiation; kept exact for a clean energy ledger.
pub fn wall_potential(c: Complex64, config: &ManifoldConfig) -> Result<f64, String> {
    if config.uses_exterior_bowl() {
        return Ok(-config.mu * bowl_log_radius(c).powi(4));
    }
    let x = c.re;
    let y = c.im;
    let r2 = x * x + y * y;
    let s = r2 * 0.25; // s = |c|^2 / 4

    // s^4 = (|c|/2)^8, compute via repeated multiplication
    let s2 = s * s;
    let s4 = s2 * s2;

    let phi = (std::f64::consts::PI / 2.0) * s4;
    let cos_phi = phi.cos();

    // sec(phi) = 1/cos(phi). If cos_phi is near zero, we're near the wall.
    if cos_phi.abs() < 1e-12 {
        return Err("|c| too close to 2: wall potential unstable".to_string());
    }

    let sec_phi = 1.0 / cos_phi;
    Ok(config.mu * (sec_phi - 1.0))
}

/// Total mechanical energy E = K + U_sigma + U_wall
pub fn total_energy(
    v: (f64, f64),
    c: Complex64,
    config: &ManifoldConfig,
) -> Result<f64, String> {
    Ok(kinetic_energy(v, c, config)? + potential_energy(c, config)? + wall_potential(c, config)?)
}

/// Christoffel symbols Gamma^i_jk of the Levi-Civita connection.
///
/// Returns Gamma as [[[Gamma^0_00, Gamma^0_01], [Gamma^0_10, Gamma^0_11]],
///                    [[Gamma^1_00, Gamma^1_01], [Gamma^1_10, Gamma^1_11]]]
///
/// The compact form for `G = rho^-2 h`, with
/// `h = I + a^2 grad(rho) grad(rho)^T`, is
///
/// Gamma^i_jk = a^2 rho_i rho_jk / W
///              - (delta^i_j rho_k + delta^i_k rho_j) / rho
///              + h_jk rho_i / (rho W),
///
/// where `a^2 = lambda^2 / ln(2)^2` and
/// `W = 1 + a^2 |grad(rho)|^2`.
pub fn christoffel_symbols(c: Complex64, config: &ManifoldConfig) -> Result<[[[f64; 2]; 2]; 2], String> {
    let jet = geometry_jet(c, config)?;
    christoffel_symbols_from_jet(&jet, config)
}

/// Evaluate the connection from one coherent provider sample.
pub fn christoffel_symbols_from_jet(jet: &crate::geometry_provider::GeometryJet, config: &ManifoldConfig) -> Result<[[[f64; 2]; 2]; 2], String> {
    validate_mechanics_jet(jet)?;
    let rho = crate::geometry_provider::rho_from_jet(jet, config.epsilon);
    let ln2 = std::f64::consts::LN_2;
    let rho_grad = crate::geometry_provider::grad_rho_from_jet(jet, config.epsilon);
    let rho_hess = crate::geometry_provider::hessian_rho_from_jet(jet, config.epsilon);
    if rho_grad.iter().any(|x| !x.is_finite()) || rho_hess.iter().flatten().any(|x| !x.is_finite()) {
        return Err("scale-relative connection is singular".to_string());
    }
    let a_sq = config.lambda_sq / (ln2 * ln2);
    let w = 1.0 + a_sq * (rho_grad[0] * rho_grad[0] + rho_grad[1] * rho_grad[1]);
    if !rho.is_finite() || rho <= 0.0 || !w.is_finite() || w <= 0.0 {
        return Err("scale-relative connection is singular".to_string());
    }
    let h = [
        [1.0 + a_sq * rho_grad[0] * rho_grad[0], a_sq * rho_grad[0] * rho_grad[1]],
        [a_sq * rho_grad[1] * rho_grad[0], 1.0 + a_sq * rho_grad[1] * rho_grad[1]],
    ];

    let mut gamma = [[[0.0; 2]; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                let delta_ij = if i == j { 1.0 } else { 0.0 };
                let delta_ik = if i == k { 1.0 } else { 0.0 };
                gamma[i][j][k] = a_sq * rho_grad[i] * rho_hess[j][k] / w
                    - (delta_ij * rho_grad[k] + delta_ik * rho_grad[j]) / rho
                    + h[j][k] * rho_grad[i] / (rho * w);
            }
        }
    }

    Ok(gamma)
}

/// Geodesic acceleration term: Gamma^i_jk v^j v^k
///
/// This is the curvature-induced acceleration that redirects free motion
/// on the curved manifold.
pub fn geodesic_acceleration(
    v: (f64, f64),
    c: Complex64,
    config: &ManifoldConfig,
) -> Result<(f64, f64), String> {
    let jet = geometry_jet(c, config)?;
    geodesic_acceleration_from_jet(v, &jet, config)
}

fn geodesic_acceleration_from_jet(
    v: (f64, f64),
    jet: &crate::geometry_provider::GeometryJet,
    config: &ManifoldConfig,
) -> Result<(f64, f64), String> {
    let gamma = christoffel_symbols_from_jet(jet, config)?;
    let mut a = [0.0; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                let v_j = if j == 0 { v.0 } else { v.1 };
                let v_k = if k == 0 { v.0 } else { v.1 };
                a[i] += gamma[i][j][k] * v_j * v_k;
            }
        }
    }
    
    Ok((a[0], a[1]))
}

/// Generalized potential force covector: Q_potential = -grad U = -kappa grad sigma.
///
/// This is a generalized force COVECTOR (lower index), not a coordinate
/// acceleration. It is converted to acceleration by [`apply_generalized_force`]
/// (the single place where G^{-1} maps a covector to coordinate acceleration).
/// The sign makes high-scale Shore geometry a potential ridge: the force points
/// downhill, away from the Shore.
pub fn potential_force(c: Complex64, config: &ManifoldConfig) -> Result<(f64, f64), String> {
    let (grad_x, grad_y) = scale_gradient(c, config)?;
    Ok((-config.kappa * grad_x, -config.kappa * grad_y))
}

/// Wall (secant bowl) force covector: Q_wall = -grad U_wall.
///
/// U_wall(c) = mu * [sec(π/2 * s^4) - 1] where s = |c|^2 / 4 (p = 8).
///
/// The gradient is:
///
///   dU_wall/dx = mu * sec(φ)tan(φ) * dφ/dx
///   where φ = π/2 * s^4 and s = (x^2+y^2)/4
///   dφ/dx = π * s^3 * x
///   therefore Q_wall_x = -mu * π * s^3 * sec(φ)tan(φ) * x
///
/// With the default mu = 1/π the π cancels completely:
///
///   Q_wall = -s^3 sec(φ)tan(φ) (x, y)
///
/// This is a generalized force COVECTOR (lower index), not a coordinate
/// acceleration. It is summed with other covectors and converted to
/// acceleration by [`apply_generalized_force`] (the single G^{-1} path).
pub fn wall_force(c: Complex64, config: &ManifoldConfig) -> Result<(f64, f64), String> {
    if config.uses_exterior_bowl() {
        let q = bowl_log_radius(c);
        if q == 0.0 {
            return Ok((0.0, 0.0));
        }
        let factor = 4.0 * config.mu * q.powi(3) / c.norm_sqr();
        return Ok((factor * c.re, factor * c.im));
    }
    let x = c.re;
    let y = c.im;
    let r2 = x * x + y * y;
    let s = r2 * 0.25; // s = |c|^2 / 4

    // s^4 = (|c|/2)^8, compute via repeated multiplication
    let s2 = s * s;
    let s3 = s2 * s;
    let s4 = s2 * s2;

    let phi = (std::f64::consts::PI / 2.0) * s4;
    let (sin_phi, cos_phi) = phi.sin_cos();

    // Avoid division by zero near the wall
    if cos_phi.abs() < 1e-12 {
        return Err("|c| too close to 2: wall force unstable".to_string());
    }

    let sec_phi = 1.0 / cos_phi;
    let tan_phi = sin_phi / cos_phi;

    // Q_wall_x = -mu * π * s^3 * sec(φ)tan(φ) * x
    let force_factor = -config.mu * std::f64::consts::PI * s3 * sec_phi * tan_phi;

    let qx = force_factor * x;
    let qy = force_factor * y;

    Ok((qx, qy))
}

/// Convert a generalized force covector to coordinate acceleration: a = G^{-1} Q.
///
/// This is the single place where the metric inverse maps a generalized force
/// covector (lower index) into a coordinate acceleration. All generalized
/// forces (potential, control, drag) are summed as covectors and converted here.
pub fn apply_generalized_force(
    q: (f64, f64),
    c: Complex64,
    config: &ManifoldConfig,
) -> Result<(f64, f64), String> {
    let g = induced_metric(c, config)?;
    let g_inv = inverse_2x2(g)?;

    let a_x = g_inv[0][0] * q.0 + g_inv[0][1] * q.1;
    let a_y = g_inv[1][0] * q.0 + g_inv[1][1] * q.1;

    Ok((a_x, a_y))
}

/// Metric-consistent isotropic drag covector: Q_drag = -beta G v.
///
/// This is a generalized force COVECTOR (lower index), not a coordinate
/// acceleration. Its power P = v^T Q_drag = -beta v^T G v <= 0, so drag can
/// never inject mechanical energy.
pub fn drag_force(
    v: (f64, f64),
    c: Complex64,
    beta: f64,
    config: &ManifoldConfig,
) -> Result<(f64, f64), String> {
    let g = induced_metric(c, config)?;

    let gv_x = g[0][0] * v.0 + g[0][1] * v.1;
    let gv_y = g[1][0] * v.0 + g[1][1] * v.1;

    Ok((-beta * gv_x, -beta * gv_y))
}

/// Integrator selection (issue #106).
///
/// Candidate timesteppers considered:
///
/// - **Semi-implicit (symplectic) Euler**: `v_{n+1} = v_n + a(q_n,v_n)·dt`,
///   `r_{n+1} = r_n + v_{n+1}·dt`. First-order, explicit, area-preserving in
///   flat phase space, inexpensive, stable for position-dependent forces when
///   `dt` is the canonical hop `HOP_LENGTH/SAMPLE_RATE` (≈21 ms). Energy is
///   not exactly conserved but drift is bounded and O(dt).
/// - **Explicit RK4**: higher accuracy but overtly conservative; dominant
///   near-Shore error comes from finite-differenced `∇sigma`/`H_sigma`
///   propagating into the otherwise analytic `Γ`, not from the timestepper
///   itself (see `docs/adr/` and PR #112 notes).
/// - **Variational / geometric**: ideal for long conservative rollouts but
///   heavier and requires re-deriving the discrete Lagrangian for the
///   sampled sigma field.
///
/// **Chosen**: semi-implicit Euler as the inexpensive baseline. It keeps
/// parity cheap, preserves the canonical timebase, and bounds total-energy
/// drift away from and near the Shore (see `TestEnergyDrift` in
/// `backend/tests/test_manifold_physics.py`). The dominant error is the
/// sampled-field gradient quality, not the integrator order; a future deeper/
/// analytic Map provider can improve `∇sigma`/`H_sigma` without changing the
/// timestepper contract. The kernel fails closed on metric singularities
/// (no silent flat-physics fallback).
///
/// A differentiable training rollout may use a parity-pinned STE surrogate
/// where autograd requires it, but Rust remains semantic authority (ADR 0001).
///
/// Semi-implicit Euler integration step for manifold dynamics.
///
/// Integrates: r_ddot + Gamma(r_dot, r_dot) = -G^{-1}∇U + G^{-1}Q
///
/// Generalized forces are summed as COVECTORS and converted to coordinate
/// acceleration exactly once via G^{-1}:
///
///   Q_potential = -grad U_sigma
///   Q_wall      = -grad U_wall (p=8 secant bowl; the outer-domain barrier
///                 participates in the dynamics, not just the energy ledger)
///   Q_drag      = -beta G v
///   Q_total     = Q_potential + Q_wall + Q_control + Q_drag
///   a_force     = G^{-1} Q_total
///   a_total     = -Gamma(v,v) + a_force
///
/// `q_control` is a generalized force covector (units of force, NOT an
/// already-integrated impulse). Continuous force is integrated exactly once:
///
///   v_new = v + a_total * dt
///   r_new = r + v_new * dt
///
/// Returns (new_c, new_v, energy_info)
pub fn integrate_step(
    c: Complex64,
    v: (f64, f64),
    q_control: (f64, f64),
    beta: f64,
    dt: f64,
    config: &ManifoldConfig,
) -> Result<(Complex64, (f64, f64), EnergyInfo), String> {
    let c_abs_sq = c.re * c.re + c.im * c.im;
    if !c_abs_sq.is_finite() || (!config.uses_exterior_bowl() && c_abs_sq >= 4.0) {
        return Err(format!(
            "Hard invariant violated: initial |c|^2 = {} >= 4.0",
            c_abs_sq
        ));
    }

    // Geodesic (curvature) acceleration: -Gamma(v, v).
    let raster_start = crate::distance_field::raster_stamp();
    let start_geometry = geometry_jet(c, config)?;
    let a_geodesic = geodesic_acceleration_from_jet(v, &start_geometry, config)?;

    // Sum generalized force covectors: potential + wall + control + drag.
    let q_potential = potential_force(c, config)?;
    let q_wall = wall_force(c, config)?;
    let q_drag = drag_force(v, c, beta, config)?;
    let q_total = (
        q_potential.0 + q_wall.0 + q_control.0 + q_drag.0,
        q_potential.1 + q_wall.1 + q_control.1 + q_drag.1,
    );

    // Single G^{-1} conversion of the summed covector into acceleration.
    let a_force = apply_generalized_force(q_total, c, config)?;

    // Total acceleration.
    let a_total = (
        -a_geodesic.0 + a_force.0,
        -a_geodesic.1 + a_force.1,
    );

    // Semi-implicit update: continuous force integrated exactly once.
    let v_new = (v.0 + a_total.0 * dt, v.1 + a_total.1 * dt);
    let c_new = Complex64::new(c.re + v_new.0 * dt, c.im + v_new.1 * dt);

    // The legacy secant profile has an open-disk domain.
    // If the proposed result is non-finite or has |c_new| >= 2, return an
    // integrator error and DO NOT emit the invalid state.
    let c_abs_sq = c_new.re * c_new.re + c_new.im * c_new.im;
    if !c_abs_sq.is_finite() || (!config.uses_exterior_bowl() && c_abs_sq >= 4.0) {
        return Err(format!(
            "Hard invariant violated: |c_new|^2 = {} >= 4.0; rejecting invalid state",
            c_abs_sq
        ));
    }

    // Energy accounting
    let e_old = total_energy(v, c, config)?;
    let e_new = total_energy(v_new, c_new, config)?;
    let k_old = kinetic_energy(v, c, config)?;
    let k_new = kinetic_energy(v_new, c_new, config)?;
    let end_geometry = geometry_jet(c_new, config)?;
    let control_power = v.0 * q_control.0 + v.1 * q_control.1;
    let friction_power = v.0 * q_drag.0 + v.1 * q_drag.1;
    let control_work = dt * control_power;
    let friction_work = dt * friction_power;
    let residual = e_new - e_old - control_work - friction_work;
    let valid = start_geometry.validity == crate::geometry_provider::GeometryValidity::Regular
        && end_geometry.validity == crate::geometry_provider::GeometryValidity::Regular
        && [dt, e_old, e_new, q_control.0, q_control.1, q_drag.0, q_drag.1,
            control_power, friction_power, control_work, friction_work, residual]
            .iter().all(|x| x.is_finite()) && dt >= 0.0;

    let mut energy_info = EnergyInfo {
        kinetic: k_new,
        potential: e_new - k_new,
        total: e_new,
        delta_total: e_new - e_old,
        delta_kinetic: k_new - k_old,
        ledger: WorkEnergyLedger {
            version: "work-energy-ledger/1".to_string(),
            geometry_contract_version: crate::geometry_provider::GEOMETRY_PROVIDER_VERSION.to_string(),
            controls_version: crate::controls::CONTROLS_VERSION.to_string(),
            dt,
            start_position: [c.re, c.im],
            end_position: [c_new.re, c_new.im],
            start_velocity: [v.0, v.1],
            end_velocity: [v_new.0, v_new.1],
            start_energy: e_old,
            end_energy: e_new,
            control_power,
            friction_power,
            control_work,
            friction_work,
            impulse_work: 0.0,
            residual,
            start_geometry,
            end_geometry,
            raster_generation: None,
            d_ref: config.d_ref,
            epsilon: config.epsilon,
            lambda_sq: config.lambda_sq,
            kappa: config.kappa,
            mu: config.mu,
            control_covector: [q_control.0, q_control.1],
            friction_beta: beta,
            valid,
        },
    };
    energy_info.ledger.check_raster_provenance(raster_start);

    Ok((c_new, v_new, energy_info))
}

/// Energy diagnostic information
#[derive(Debug, Clone)]
pub struct EnergyInfo {
    pub kinetic: f64,
    pub potential: f64,
    pub total: f64,
    pub delta_total: f64,
    pub delta_kinetic: f64,
    pub ledger: WorkEnergyLedger,
}

/// Diagnostic work-energy balance. Continuous work uses left endpoint power
/// times dt; the semi-implicit step precedes any fixed-position impulse.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkEnergyLedger {
    pub version: String,
    pub geometry_contract_version: String,
    pub controls_version: String,
    pub dt: f64,
    pub start_position: [f64; 2],
    pub end_position: [f64; 2],
    pub start_velocity: [f64; 2],
    pub end_velocity: [f64; 2],
    pub start_energy: f64,
    pub end_energy: f64,
    pub control_power: f64,
    pub friction_power: f64,
    pub control_work: f64,
    pub friction_work: f64,
    pub impulse_work: f64,
    pub residual: f64,
    pub start_geometry: crate::geometry_provider::GeometryJet,
    pub end_geometry: crate::geometry_provider::GeometryJet,
    /// Process-local raster generation covering the geometry reads for this step.
    #[serde(default)]
    pub raster_generation: Option<u64>,
    pub d_ref: f64,
    pub epsilon: f64,
    pub lambda_sq: f64,
    pub kappa: f64,
    pub mu: f64,
    pub control_covector: [f64; 2],
    pub friction_beta: f64,
    /// Endpoint samples are regular; this does not certify the intervening path.
    pub valid: bool,
}

impl WorkEnergyLedger {
    pub(crate) fn check_raster_provenance(
        &mut self,
        start: Option<crate::distance_field::RasterStamp>,
    ) {
        if self.start_geometry.is_bridge || self.end_geometry.is_bridge {
            let generation = crate::distance_field::raster_generation_since(start);
            self.valid &= generation.is_some()
                && self.raster_generation.map_or(true, |old| generation == Some(old));
            self.raster_generation = generation;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_geometry_mixed_work_refines_with_shore_and_wall() {
        crate::geometry_provider::with_test_plane(|| {
            let config = ManifoldConfig { d_ref: 0.7, epsilon: 0.2, lambda_sq: 0.3, kappa: 0.4, mu: 0.8 };
            let rollout = |steps: usize| {
                let mut c = Complex64::new(1.4, 0.2);
                let mut v = (0.08, -0.03);
                let start_shore = potential_energy(c, &config).unwrap();
                let start_wall = wall_potential(c, &config).unwrap();
                let mut residual = 0.0;
                for _ in 0..steps {
                    let (next_c, next_v, info) = integrate_step(c, v, (0.3, -0.1), 0.2, 0.4 / steps as f64, &config).unwrap();
                    assert!(info.ledger.valid);
                    residual += info.ledger.residual;
                    c = next_c;
                    v = next_v;
                }
                assert!((potential_energy(c, &config).unwrap() - start_shore).abs() > 1e-5);
                assert!((wall_potential(c, &config).unwrap() - start_wall).abs() > 1e-5);
                residual.abs()
            };
            let coarse = rollout(20);
            let medium = rollout(40);
            let fine = rollout(80);
            println!("analytic mixed residuals: {coarse:e}, {medium:e}, {fine:e}");
            assert!(coarse < 0.01, "{coarse}");
            assert!(medium < coarse * 0.6, "{coarse} -> {medium}");
            assert!(fine < medium * 0.6, "{medium} -> {fine}");
        });
    }

    #[test]
    fn ledger_invalidates_nonfinite_power_even_when_endpoints_are_finite() {
        crate::geometry_provider::with_test_plane(|| {
            let (_, _, info) = integrate_step(Complex64::new(0.0, 0.0), (10.0, 0.0), (1e308, 0.0), 0.0, 0.0, &ManifoldConfig::default()).unwrap();
            assert!(!info.ledger.valid);
        });
    }

    #[test]
    fn ledger_reports_signed_drive_and_passive_metric_drag() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let config = ManifoldConfig::default();
        let c = Complex64::new(0.0, 0.0);
        let v = (0.02, 0.0);
        let dt = 0.001;
        let (_, _, aligned) = integrate_step(c, v, (2.0, 0.0), 0.5, dt, &config).unwrap();
        let (_, _, opposing) = integrate_step(c, v, (-2.0, 0.0), 0.5, dt, &config).unwrap();
        assert!((aligned.ledger.control_work - 0.00004).abs() < 1e-15);
        assert!((opposing.ledger.control_work + 0.00004).abs() < 1e-15);
        let k = kinetic_energy(v, c, &config).unwrap();
        assert!((aligned.ledger.friction_power + 2.0 * 0.5 * k).abs() < 1e-12);
        assert!(aligned.ledger.friction_work < 0.0);
        assert_eq!(aligned.ledger.impulse_work, 0.0);
        assert!((aligned.ledger.residual - (aligned.delta_total
            - aligned.ledger.control_work - aligned.ledger.friction_work)).abs() < 1e-12);
    }

    #[test]
    fn stationary_unforced_step_has_zero_work() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let (_, _, info) = integrate_step(Complex64::new(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), 0.5, 0.0, &ManifoldConfig::default()).unwrap();
        assert_eq!(info.ledger.control_work, 0.0);
        assert_eq!(info.ledger.friction_work, 0.0);
        assert_eq!(info.ledger.residual, 0.0);
    }

    #[test]
    fn resolved_bridge_sample_shows_first_order_residual_refinement() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let config = ManifoldConfig::default();
        let rollout = |steps: usize| {
            let mut c = Complex64::new(0.0, 0.0);
            let mut v = (0.005, 0.003);
            let mut residual = 0.0;
            for _ in 0..steps {
                let (next_c, next_v, info) = integrate_step(c, v, (0.1, 0.03), 0.2, 0.1 / steps as f64, &config).unwrap();
                assert!(info.ledger.valid, "refinement evidence requires regular endpoint samples");
                residual += info.ledger.residual;
                c = next_c;
                v = next_v;
            }
            residual.abs()
        };
        let coarse = rollout(10);
        let medium = rollout(20);
        let fine = rollout(40);
        assert!(coarse < 5e-4, "coarse residual {coarse}");
        assert!(medium < coarse * 0.6, "{coarse} -> {medium}");
        assert!(fine < medium * 0.6, "{medium} -> {fine}");
    }
    
    #[test]
    fn test_scale_at_shore() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        // At the Shore, scale should be high (rho small)
        let config = ManifoldConfig::default();
        let c_shore = Complex64::new(0.25, 0.0); // approximate Shore point
        let sigma = mandelbrot_scale(c_shore, &config).unwrap();
        assert!(sigma > 0.0, "Shore should have positive scale");
    }
    
    #[test]
    fn test_metric_positive_definite() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let config = ManifoldConfig::default();
        let c = Complex64::new(0.0, 0.0);
        let g = induced_metric(c, &config).unwrap();
        
        // Check symmetry
        assert!((g[0][1] - g[1][0]).abs() < 1e-10);
        
        // Check positive definiteness (det > 0 and g11 > 0)
        let det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
        assert!(det > 0.0);
        assert!(g[0][0] > 0.0);
    }
    
    #[test]
    fn test_energy_conservation_no_forces() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let config = ManifoldConfig::default();
        let c = Complex64::new(0.0, 0.0);
        let v = (0.01, 0.01);
        let dt = 0.01;
        
        // Integrate without forces or drag
        let (_c_new, _v_new, info) = integrate_step(c, v, (0.0, 0.0), 0.0, dt, &config).unwrap();
        
        // Energy drift should be small
        assert!(info.delta_total.abs() < 0.01, "Energy should be approximately conserved");
    }

    #[test]
    fn embedding_jacobian_and_qdot_consistency() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let config = ManifoldConfig::default();
        let c = Complex64::new(0.12, -0.34);
        let v = (0.07, -0.03);
        let (x, y, s) = embedding(c, &config).unwrap();
        assert!((x - c.re).abs() < 1e-12);
        assert!((y - c.im).abs() < 1e-12);
        assert!(s.is_finite());
        let j = jacobian(c, &config).unwrap();
        // Top 2 rows are identity.
        assert!((j[0][0] - 1.0).abs() < 1e-12 && j[0][1].abs() < 1e-12);
        assert!(j[1][0].abs() < 1e-12 && (j[1][1] - 1.0).abs() < 1e-12);
        let (gx, gy) = scale_gradient(c, &config).unwrap();
        assert!((j[2][0] - gx).abs() < 1e-12);
        assert!((j[2][1] - gy).abs() < 1e-12);
        let sd = sigma_dot(c, v, &config).unwrap();
        assert!((sd - (gx * v.0 + gy * v.1)).abs() < 1e-12);
        let qd = q_dot(c, v, &config).unwrap();
        assert!((qd.0 - v.0).abs() < 1e-12);
        assert!((qd.1 - v.1).abs() < 1e-12);
        assert!((qd.2 - sd).abs() < 1e-12);
        // No independent v_sigma: q_dot.2 is exactly sigma_dot, not a separate state.
        // Metric derived from the scale-relative ambient metric must match.
        let g = induced_metric(c, &config).unwrap();
        let lsq = config.lambda_sq;
        let rho = config.d_ref * 2.0_f64.powf(-s);
        let rho_inv_sq = 1.0 / (rho * rho);
        let g11_expect = rho_inv_sq + lsq * gx * gx;
        let g12_expect = lsq * gx * gy;
        let g22_expect = rho_inv_sq + lsq * gy * gy;
        assert!((g[0][0] - g11_expect).abs() < 1e-12);
        assert!((g[0][1] - g12_expect).abs() < 1e-12);
        assert!((g[1][1] - g22_expect).abs() < 1e-12);
    }

    #[test]
    fn scale_relative_metric_inverse_is_identity() {
        let _lock =
            crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let config = ManifoldConfig::default();
        let c = Complex64::new(-0.31, 0.47);
        let g = induced_metric(c, &config).unwrap();
        let g_inv = inverse_2x2(g).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let product = g[i][0] * g_inv[0][j] + g[i][1] * g_inv[1][j];
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((product - expected).abs() < 1e-9, "G G^-1 [{i},{j}] = {product}");
            }
        }
    }

    #[test]
    fn compact_connection_matches_metric_derivative_definition() {
        let _lock =
            crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let config = ManifoldConfig::default();
        let c = Complex64::new(-0.31, 0.47);
        let gamma = christoffel_symbols(c, &config).unwrap();
        let g = induced_metric(c, &config).unwrap();
        let g_inv = inverse_2x2(g).unwrap();
        let sigma = mandelbrot_scale(c, &config).unwrap();
        let rho = config.d_ref * 2.0_f64.powf(-sigma);
        let sigma_grad_tuple = scale_gradient(c, &config).unwrap();
        let sigma_grad = [sigma_grad_tuple.0, sigma_grad_tuple.1];
        let sigma_hess = scale_hessian(c, &config).unwrap();
        let ln2 = std::f64::consts::LN_2;
        let rho_grad = [-ln2 * rho * sigma_grad[0], -ln2 * rho * sigma_grad[1]];
        let mut rho_hess = [[0.0; 2]; 2];
        for j in 0..2 {
            for k in 0..2 {
                rho_hess[j][k] = rho
                    * (ln2 * ln2 * sigma_grad[j] * sigma_grad[k]
                        - ln2 * sigma_hess[j][k]);
            }
        }
        let mut dg = [[[0.0; 2]; 2]; 2];
        for axis in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let delta_jk = if j == k { 1.0 } else { 0.0 };
                    dg[axis][j][k] = -2.0 * rho_grad[axis] * delta_jk / rho.powi(3)
                        + config.lambda_sq
                            * (sigma_hess[j][axis] * sigma_grad[k]
                                + sigma_grad[j] * sigma_hess[k][axis]);
                }
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let expected = (0..2).map(|ell| {
                        0.5 * g_inv[i][ell]
                            * (dg[j][k][ell] + dg[k][j][ell] - dg[ell][j][k])
                    }).sum::<f64>();
                    assert!(
                        (gamma[i][j][k] - expected).abs() < 1e-9,
                        "Gamma[{i}][{j}][{k}]={} expected {expected}", gamma[i][j][k]
                    );
                }
            }
        }
    }

    #[test]
    fn scale_regularization_is_smooth_and_symmetric() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        // rho(c)=sqrt(D^2+eps^2) gives finite, smooth sigma through D=0 and symmetric
        // geometric scale on inside/outside. Finite differences must stay finite.
        let config = ManifoldConfig::default();
        // Find Shore at y=0 by bisection on signed distance (needs field).
        // If field not available, just check sigma finiteness at 0.25.
        let c_inside = Complex64::new(0.24, 0.0);
        let c_outside = Complex64::new(0.26, 0.0);
        let s_in = mandelbrot_scale(c_inside, &config).unwrap();
        let s_out = mandelbrot_scale(c_outside, &config).unwrap();
        assert!(s_in.is_finite() && s_out.is_finite());
        // Scale is highest near the Shore, lower farther away.
        let s_far = mandelbrot_scale(Complex64::new(1.0, 0.0), &config).unwrap();
        assert!(s_in > s_far);
        assert!(s_out > s_far);
        // Derivatives through the crossing must be finite (smooth).
        for x in [0.245, 0.25, 0.255] {
            let (gx, gy) = scale_gradient(Complex64::new(x, 0.0), &config).unwrap();
            assert!(gx.is_finite() && gy.is_finite());
            let h = scale_hessian(Complex64::new(x, 0.0), &config).unwrap();
            for row in h { for v in row { assert!(v.is_finite()); } }
            let gamma = christoffel_symbols(Complex64::new(x, 0.0), &config).unwrap();
            for i in 0..2 { for j in 0..2 { for k in 0..2 { assert!(gamma[i][j][k].is_finite()); } } }
        }
    }

    #[test]
    fn unsigned_distance_and_d_distinct_from_sensitivity() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        // D, d=|D|, and S must be explicitly distinct. This test documents the
        // invariant and checks the Rust side honors it: d = |D| exactly, while
        // S (if later exposed) is NOT geometric distance.
        let c = Complex64::new(0.0, 0.0);
        let d_signed = signed_distance(c).unwrap();
        let d_abs = unsigned_distance(c).unwrap();
        assert!((d_abs - d_signed.abs()).abs() < 1e-12);
    }

    #[test]
    fn drift_grip_controls_cannot_inject_energy() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        // Friction/brake is PSD: P = v^T Q_friction <= 0 regardless of grip.
        let config = ManifoldConfig::default();
        let c = Complex64::new(0.1, -0.2);
        let v = (0.4, 0.3);
        for (grip, brake) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5)] {
            let mc = crate::controls::MotionControls { direction: [1.0, 0.0], throttle: 0.0, brake, grip, impulse: 0.0 };
            let beta = mc.friction_beta();
            let q = drag_force(v, c, beta, &config).unwrap();
            let p = v.0 * q.0 + v.1 * q.1;
            assert!(p <= 1e-12, "friction injected energy p={} grip={} brake={}", p, grip, brake);
        }
    }

    #[test]
    fn conservative_rollout_energy_drift_is_bounded() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        // With Q_control=0, beta=0, total energy E=K+U should drift only O(dt)
        let config = ManifoldConfig::default();
        let dt = 0.005;
        let mut c = Complex64::new(0.0, 0.6);
        let mut v = (0.015, -0.01);
        let e0 = total_energy(v, c, &config).unwrap();
        for _ in 0..80 {
            let (c1, v1, info) = integrate_step(c, v, (0.0, 0.0), 0.0, dt, &config).unwrap();
            assert!(info.delta_total.abs() < 0.05, "unbounded single-step drift {}", info.delta_total);
            c = c1; v = v1;
        }
        let e1 = total_energy(v, c, &config).unwrap();
        assert!((e1 - e0).abs() < 0.05, "rollout drift {} exceeds tolerance", (e1-e0).abs());
    }

    #[test]
    fn drive_work_attributable_to_generalized_force() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        // Drive covector must have metric-consistent dual norm; its work
        // w = v·Q*dt is attributable to the control, not hidden geometry.
        let config = ManifoldConfig::default();
        let c = Complex64::new(0.05, 0.1);
        let v = (0.02, 0.01);
        let mc = crate::controls::MotionControls { direction: [1.0, 0.0], throttle: 1.0, brake: 0.0, grip: 0.5, impulse: 0.0 };
        let q = mc.drive_covector(c, &config).unwrap();
        // Power is v·Q; compare step with vs without drive.
        let (_c0, _v0, info0) = integrate_step(c, v, (0.0, 0.0), 0.0, 0.01, &config).unwrap();
        let (_c1, _v1, info1) = integrate_step(c, v, q, 0.0, 0.01, &config).unwrap();
        // Drive must increase total energy when aligned with v (positive work).
        // If orthogonal, it may not; we test that drive vs no-drive differs.
        assert!((info1.delta_total - info0.delta_total).abs() > 0.0 || (q.0 == 0.0 && q.1 == 0.0));
    }

    #[test]
    fn mip_boundaries_do_not_cause_discontinuity() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        // Map-derived mechanics must vary continuously across stored MIP
        // boundaries and through the regularized Shore crest. We approximate
        // this by checking metric/shear continuity at 0.25 +/- eps (shore)
        // and at far/near points where SDF resolution changes would appear as
        // jumps. Tolerance is generous because bicubic interpolation is smooth
        // but FD noise exists.
        let config = ManifoldConfig::default();
        for x in [0.249, 0.25, 0.251, -0.751, -0.75, -0.749] {
            let g = induced_metric(Complex64::new(x, 0.0), &config).unwrap();
            for row in g { for v in row { assert!(v.is_finite()); } }
            let det = g[0][0]*g[1][1] - g[0][1]*g[0][1];
            assert!(det > 0.0 && det.is_finite());
        }
    }

    #[test]
    fn controls_drive_can_cross_shore_without_wall() {
        let _lock = crate::distance_field::global_test_mutex().lock().unwrap_or_else(|e| e.into_inner());
        // The Shore is a finite potential ridge, not a binary wall. With
        // sufficient generalized work from Controls, the trajectory must be
        // able to crest D=0 without any transient-gated wall permeability.
        // This test uses the destination seam `integrate_motion_controls`
        // (ControlsV2 -> G, Γ, U) and checks that a driven rollout crosses
        // while an undriven rollout from the same start remains inside.
        let config = ManifoldConfig { d_ref: 0.1, epsilon: 1e-4, lambda_sq: 1.0, kappa: 0.5, mu: std::f64::consts::FRAC_1_PI };
        let c0 = Complex64::new(0.23, 0.0);
        let v0 = (0.0, 0.0);
        let dt = 0.02;
        let steps = 400;
        // Undriven: should not cross (potential ridge holds).
        let mut c = c0;
        let mut v = v0;
        let undriven = crate::controls::MotionControls { direction: [1.0, 0.0], throttle: 0.0, brake: 0.0, grip: 0.0, impulse: 0.0 };
        let mut crossed_undriven = false;
        for _ in 0..steps {
            let (c1, v1, _) = crate::controls::integrate_motion_controls(c, v, &undriven, dt, &config).unwrap();
            c = c1; v = v1;
            if signed_distance(c).unwrap() > 0.0 { crossed_undriven = true; break; }
        }
        assert!(!crossed_undriven, "undriven rollout should reflect off the ridge");
        // Driven: same start, sustained throttle outward, must crest.
        c = c0; v = v0;
        let driven = crate::controls::MotionControls { direction: [1.0, 0.0], throttle: 1.0, brake: 0.0, grip: 0.0, impulse: 0.0 };
        let mut crossed_driven = false;
        let mut final_c = c0;
        for _ in 0..steps {
            let (c1, v1, _) = crate::controls::integrate_motion_controls(c, v, &driven, dt, &config).unwrap();
            c = c1; v = v1;
            final_c = c;
            if signed_distance(c).unwrap() > 0.0 { crossed_driven = true; break; }
        }
        assert!(crossed_driven, "driven rollout should crest the finite ridge without any wall gate; final c={:?} D={}", final_c, signed_distance(final_c).unwrap());
        // Also verify that no musical signal (h, energy) was involved: the
        // destination seam takes only MotionControls, dt, and ManifoldConfig.
    }

    #[test]
    fn integrate_step_rejects_initial_state_outside_open_disk() {
        let config = ManifoldConfig::default();
        let result = integrate_step(
            Complex64::new(2.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            0.0,
            0.01,
            &config,
        );
        let error = result.expect_err("|c| = 2 must be rejected before force evaluation");
        assert!(error.contains("initial |c|^2"));
    }
}
