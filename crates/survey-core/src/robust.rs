//! Alternative GLM sandwich estimators on the working weighted least squares scale.
use crate::math::{cholesky_factor, jacobi_sym_eigen, sandwich_aba_t};
use crate::{Result, SurveyDesign, SurveyError};

/// GLM covariance choice. Only Design uses stratification, FPC and calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GlmVce {
    /// Taylor linearization or supplied replicate design.
    #[default]
    Design,
    /// Unadjusted independent score sandwich.
    Hc0,
    /// Multiply HC0 by n/(n-p).
    Hc1,
    /// Adjust squared residuals by 1/(1-h).
    Hc2,
    /// Adjust squared residuals by 1/(1-h)^2.
    Hc3,
    /// Cluster scores with G/(G-1) times (n-1)/(n-p).
    Crv1,
    /// Cluster inverse square root leverage correction.
    Crv2,
    /// Cluster inverse leverage correction, scaled by (G-1)/G.
    Crv3,
    /// Bartlett kernel in active row order, no degrees of freedom multiplier.
    Hac(usize),
}

fn outer(out: &mut [f64], a: &[f64], b: &[f64], scale: f64) {
    for (row, x) in out.chunks_exact_mut(a.len()).zip(a) {
        for (v, y) in row.iter_mut().zip(b) {
            *v += scale * x * y;
        }
    }
}

fn multiply(a: &[f64], x: &[f64], out: &mut [f64]) {
    for (v, row) in out.iter_mut().zip(a.chunks_exact(x.len())) {
        *v = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn covariance(
    vce: GlmVce,
    d: &SurveyDesign,
    x: &[f64],
    w: &[f64],
    scores: &[f64],
    bread: &[f64],
    p: usize,
    n: usize,
) -> Result<(Vec<f64>, usize)> {
    let mut meat = vec![0.; p * p];
    let mut df = n - p;
    let mut tmp = vec![0.; p];
    match vce {
        GlmVce::Design => {
            return Ok((
                sandwich_aba_t(bread, p, p, &d.taylor_variance(scores, p)?)?,
                d.degf(),
            ))
        }
        GlmVce::Hac(lags) => {
            if lags >= n {
                return Err(SurveyError::InvalidSpec(
                    "HAC lag must be smaller than active row count".into(),
                ));
            }
            let rows: Vec<_> = scores
                .chunks_exact(p)
                .zip(w)
                .filter(|(_, wi)| **wi > 0.)
                .map(|(r, _)| r)
                .collect();
            for (i, &row) in rows.iter().enumerate() {
                outer(&mut meat, row, row, 1.);
                for lag in 1..=i.min(lags) {
                    let scale = 1. - lag as f64 / (lags + 1) as f64;
                    outer(&mut meat, row, rows[i - lag], scale);
                    outer(&mut meat, rows[i - lag], row, scale);
                }
            }
        }
        GlmVce::Crv1 | GlmVce::Crv2 | GlmVce::Crv3 => {
            let mut groups = vec![Vec::new(); d.n_psus_stage1()];
            for (i, &g) in d.stage1_cluster_ids().iter().enumerate() {
                if w[i] > 0. {
                    groups[g].push(i);
                }
            }
            groups.retain(|g| !g.is_empty());
            let g = groups.len();
            if g < 2 {
                return Err(SurveyError::InvalidDesign(
                    "cluster covariance needs two active PSUs".into(),
                ));
            }
            df = g - 1;
            let scale = match vce {
                GlmVce::Crv1 => g as f64 / df as f64 * (n - 1) as f64 / (n - p) as f64,
                GlmVce::Crv3 => df as f64 / g as f64,
                _ => 1.,
            };
            let mut u = vec![0.; p];
            let mut gram = vec![0.; p * p];
            // B = LL'. Move the cluster adjustment to coefficient space:
            // Z' (I-ZZ')^-a = (I-Z'Z)^-a Z', Z = sqrt(W_g) X_g L.
            let factor = if vce == GlmVce::Crv1 {
                None
            } else {
                Some(cholesky_factor(bread, p)?)
            };
            let mut lt = vec![0.; p * p];
            if let Some(l) = &factor {
                for i in 0..p {
                    for j in 0..p {
                        lt[i * p + j] = l[j * p + i];
                    }
                }
            }
            for rows in groups {
                u.fill(0.);
                gram.fill(0.);
                for i in rows {
                    let row = &x[i * p..(i + 1) * p];
                    for j in 0..p {
                        u[j] += scores[i * p + j];
                    }
                    if factor.is_some() {
                        multiply(&lt, row, &mut tmp);
                        outer(&mut gram, &tmp, &tmp, w[i]);
                    }
                }
                if let Some(l) = &factor {
                    multiply(&lt, &u, &mut tmp);
                    let (values, basis) = jacobi_sym_eigen(&gram, p)?;
                    u.fill(0.);
                    for (k, lambda) in values.iter().enumerate() {
                        let gap = 1. - lambda;
                        if gap <= 1e-12 {
                            return Err(SurveyError::NumericalFailure(
                                "singular cluster leverage".into(),
                            ));
                        }
                        let s = (0..p).map(|j| basis[j * p + k] * tmp[j]).sum::<f64>()
                            / if vce == GlmVce::Crv2 { gap.sqrt() } else { gap };
                        for j in 0..p {
                            u[j] += s * basis[j * p + k];
                        }
                    }
                    multiply(l, &u, &mut tmp);
                    outer(&mut meat, &tmp, &tmp, scale);
                } else {
                    outer(&mut meat, &u, &u, scale);
                }
            }
            if factor.is_some() {
                return Ok((meat, df));
            }
        }
        _ => {
            for (i, row) in scores.chunks_exact(p).enumerate() {
                if w[i] == 0. {
                    continue;
                }
                let scale = match vce {
                    GlmVce::Hc1 => n as f64 / df as f64,
                    GlmVce::Hc2 | GlmVce::Hc3 => {
                        let xi = &x[i * p..(i + 1) * p];
                        multiply(bread, xi, &mut tmp);
                        let gap = 1. - w[i] * xi.iter().zip(&tmp).map(|(a, b)| a * b).sum::<f64>();
                        if gap <= 1e-12 {
                            return Err(SurveyError::NumericalFailure(format!(
                                "unit leverage at row {i}"
                            )));
                        }
                        if vce == GlmVce::Hc2 {
                            1. / gap
                        } else {
                            1. / (gap * gap)
                        }
                    }
                    _ => 1.,
                };
                outer(&mut meat, row, row, scale);
            }
        }
    }
    Ok((sandwich_aba_t(bread, p, p, &meat)?, df))
}
