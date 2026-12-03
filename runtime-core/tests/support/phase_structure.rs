//! Research-only causal phase regression (#343).
//! This module lives in the integration-test harness, not the Player or CycleBank.
//! It is deliberately independent of the production observation contract.

use std::f64::consts::{SQRT_2, TAU};

pub const MEMORY_CYCLES: f64 = 1.5;
pub const SOLVE_EVERY: usize = 8;
const MIN_MASS: f64 = 0.35;
const MIN_PIVOT: f64 = 0.02;
const RIDGE: f64 = 1e-4;

/// Orthonormal real Fourier coordinates with respect to *uniform phase*.
/// cos/sin pairs retain the full complex coefficient, not only magnitude.
pub fn basis(theta: f64, harmonics: &[usize]) -> Vec<f64> {
    let mut out = vec![1.0];
    for &k in harmonics {
        let (s, c) = (k as f64 * theta.rem_euclid(TAU)).sin_cos();
        out.extend([SQRT_2 * c, SQRT_2 * s]);
    }
    out
}

/// Exact denominator in a declared L-point phase grid. This is a period in
/// grid samples, not a count of cycles per common turn or a Julia orbit period.
pub fn denominator(l: usize, k: usize) -> usize {
    assert!(l > 0);
    let (mut a, mut b) = (l, k % l);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    l / a
}

#[derive(Clone)]
pub struct Fit {
    dim: usize,
    gram: Vec<f64>,
    rhs: Vec<f64>,
    mass: f64,
    span: f64,
    steps: usize,
    beta: Option<Vec<f64>>,
    naive: Option<Vec<f64>>,
}

impl Fit {
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0);
        Self {
            dim,
            gram: vec![0.0; dim * dim],
            rhs: vec![0.0; dim],
            mass: 0.0,
            span: 0.0,
            steps: 0,
            beta: None,
            naive: None,
        }
    }

    /// Phase-increment EWLS; end-point quadrature. Reject nonfinite samples,
    /// backwards/zero clock increments, and under-sampled harmonic advances.
    /// Masked evidence is absent, not a zero-valued observation. The caller
    /// owns clock epochs and discards the fit on identity/validity changes.
    pub fn update(&mut self, delta: f64, features: &[f64], x: Option<f64>, max_harmonic: usize) -> bool {
        if features.len() != self.dim
            || !delta.is_finite()
            || delta <= 0.0
            || delta * max_harmonic as f64 >= std::f64::consts::PI
            || features.iter().any(|v| !v.is_finite())
            || x.is_some_and(|v| !v.is_finite())
        {
            return false;
        }
        let u = -delta / (TAU * MEMORY_CYCLES);
        let alpha = u.exp();
        let w = -u.exp_m1();
        self.span += delta;
        self.steps += 1;
        self.mass *= alpha;
        for v in &mut self.gram {
            *v *= alpha;
        }
        for v in &mut self.rhs {
            *v *= alpha;
        }
        if let Some(value) = x {
            self.mass += w;
            for i in 0..self.dim {
                self.rhs[i] += w * features[i] * value;
                for j in 0..=i {
                    self.gram[i * self.dim + j] += w * features[i] * features[j];
                }
            }
        }
        if self.span < TAU || self.mass < MIN_MASS {
            self.beta = None;
            self.naive = None;
        } else if self.steps % SOLVE_EVERY == 0 {
            // Compare identical data, history, cadence and availability with
            // and without correcting the non-orthogonal weighted Gram matrix.
            self.beta = self.solve();
            self.naive = self.beta.as_ref().map(|_| {
                self.rhs.iter().map(|v| v / self.mass).collect()
            });
        }
        true
    }

    fn solve(&self) -> Option<Vec<f64>> {
        let d = self.dim;
        // Unregularized pivot gate is a heuristic numerical/coverage check,
        // NOT a certified eigenvalue or statistical confidence bound.
        let mut lower = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut v = self.gram[i * d + j] / self.mass;
                for k in 0..j {
                    v -= lower[i * d + k] * lower[j * d + k];
                }
                if i == j {
                    if !v.is_finite() || v < MIN_PIVOT {
                        return None;
                    }
                    lower[i * d + j] = v.sqrt();
                } else {
                    lower[i * d + j] = v / lower[j * d + j];
                }
            }
        }
        // Isotropic small ridge (including DC) preserves phase-origin
        // equivariance in exact arithmetic for the cos/sin basis.
        lower.fill(0.0);
        for i in 0..d {
            for j in 0..=i {
                let mut v = self.gram[i * d + j] / self.mass;
                if i == j {
                    v += RIDGE;
                }
                for k in 0..j {
                    v -= lower[i * d + k] * lower[j * d + k];
                }
                lower[i * d + j] = if i == j {
                    v.sqrt()
                } else {
                    v / lower[j * d + j]
                };
            }
        }
        let mut b = vec![0.0; d];
        for i in 0..d {
            let mut v = self.rhs[i] / self.mass;
            for j in 0..i {
                v -= lower[i * d + j] * b[j];
            }
            b[i] = v / lower[i * d + i];
        }
        for i in (0..d).rev() {
            let mut v = b[i];
            for j in (i + 1)..d {
                v -= lower[j * d + i] * b[j];
            }
            b[i] = v / lower[i * d + i];
        }
        b.iter().all(|v| v.is_finite()).then_some(b)
    }

    pub fn coefficients(&self) -> Option<&[f64]> {
        self.beta.as_deref()
    }

    pub fn forecast(&self, features: &[f64]) -> Option<f64> {
        dot(self.beta.as_deref()?, features)
    }

    pub fn naive_forecast(&self, features: &[f64]) -> Option<f64> {
        dot(self.naive.as_deref()?, features)
    }
}

fn dot(beta: &[f64], features: &[f64]) -> Option<f64> {
    if beta.len() != features.len() || features.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let y: f64 = beta.iter().zip(features).map(|(b, f)| b * f).sum();
    y.is_finite().then_some(y)
}

/// Group the retained non-DC Fourier energy by exact denominator.
/// This does NOT complete omitted bins or add information to the DFT.
pub fn grouped_energy(beta: &[f64], harmonics: &[usize], grid: usize) -> Vec<(usize, f64)> {
    assert_eq!(beta.len(), 1 + 2 * harmonics.len());
    let mut out = std::collections::BTreeMap::new();
    for (i, &k) in harmonics.iter().enumerate() {
        assert!(k > 0 && k < grid / 2); // strictly below Nyquist for this real basis
        let q = denominator(grid, k);
        let e = beta[1 + 2 * i].powi(2) + beta[2 + 2 * i].powi(2);
        *out.entry(q).or_insert(0.0) += e;
    }
    out.into_iter().collect()
}
