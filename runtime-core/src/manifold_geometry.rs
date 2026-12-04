//! Shared manifold geometry for project paths and Physics.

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
    /// U_wall = mu * [sec(Ï€/2 * s^4) - 1], s = |c|^2 / 4.
    /// Essentially zero through the central region, noticeable around
    /// |c| ~ 1.4-1.6, and a stiff wall near |c| = 2. Default 1/Ï€ chosen so
    /// the Ï€ factor cancels in the force: Q_wall = -s^3 sec Ï† tan Ï† (x, y).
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

/// A CÂ² taper for the raster bridge. Each factor contributes its own jet.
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
/// velocity `v_sigma` â€” see [`sigma_dot`] and [`embedding`].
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
/// is derived. See [`jacobian`] for âˆ‚q/âˆ‚(x,y) and [`q_dot`] for the embedded
/// velocity.
pub fn embedding(c: Complex64, config: &ManifoldConfig) -> Result<(f64, f64, f64), String> {
    let sigma = mandelbrot_scale(c, config)?;
    Ok((c.re, c.im, sigma))
}

/// Jacobian of the embedding J_q(c) = âˆ‚q/âˆ‚(x,y) as a 3Ã—2 matrix.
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

/// Embedded velocity q_dot = J_q(c) v, with sigma_dot = âˆ‡sigma(c)Â·v.
///
/// There is no independent `v_sigma`; the third component of `q_dot` is
/// strictly `sigma_dot = âˆ‡sigmaÂ·v`. Returns (x_dot, y_dot, sigma_dot) which
/// is identically `(v.0, v.1, sigma_dot)`.
pub fn q_dot(
    c: Complex64,
    v: (f64, f64),
    config: &ManifoldConfig,
) -> Result<(f64, f64, f64), String> {
    let sd = sigma_dot(c, v, config)?;
    Ok((v.0, v.1, sd))
}

/// Time derivative of Mandelbrot scale along a trajectory: sigma_dot = âˆ‡sigma(c)Â·v.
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
