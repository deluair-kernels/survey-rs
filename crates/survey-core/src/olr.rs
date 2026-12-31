//! Survey-weighted proportional odds / cumulative-link ordinal regression (`svyolr`).

use crate::error::{Result, SurveyError};
use crate::estimators::DesignRef;
use crate::math::{f_sf, lu_inverse, lu_solve, norm_cdf, norm_pdf, sandwich_aba_t, t_ppf};

/// Cumulative link function for `svyolr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OlrLink {
    /// Logistic link (proportional odds).
    Logistic,
    /// Probit link (ordered probit).
    Probit,
    /// Complementary log-log link.
    CLogLog,
}

impl OlrLink {
    /// Parses an ordinal link name string.
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "logistic" | "logit" => Ok(Self::Logistic),
            "probit" => Ok(Self::Probit),
            "cloglog" => Ok(Self::CLogLog),
            other => Err(SurveyError::InvalidSpec(format!(
                "unknown svyolr link '{other}' (expected logistic, probit, or cloglog)"
            ))),
        }
    }

    /// Canonical string label.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Logistic => "logistic",
            Self::Probit => "probit",
            Self::CLogLog => "cloglog",
        }
    }
}

/// Options for `svyolr`.
#[derive(Debug, Clone)]
pub struct SvyOlrOptions {
    /// Cumulative link function.
    pub link: OlrLink,
    /// Maximum BFGS iterations.
    pub max_iter: usize,
    /// Convergence tolerance on gradient infinity norm.
    pub tol: f64,
    /// Confidence level (default `0.95`).
    pub level: f64,
}

impl Default for SvyOlrOptions {
    fn default() -> Self {
        Self {
            link: OlrLink::Logistic,
            max_iter: 200,
            tol: 1e-11,
            level: 0.95,
        }
    }
}

/// Fitted `svyolr` result.
#[derive(Debug, Clone)]
pub struct SvyOlrFit {
    /// Link function used.
    pub link: OlrLink,
    /// Slope coefficient names (length `p`).
    pub coef_names: Vec<String>,
    /// Threshold (cutpoint) labels (length `K - 1`).
    pub threshold_names: Vec<String>,
    /// Slope estimates `beta_hat` (length `p`).
    pub coefficients: Vec<f64>,
    /// Threshold estimates `zeta_0 < zeta_1 < ... < zeta_{K-2}` (length `K - 1`).
    pub thresholds: Vec<f64>,
    /// Combined parameter vector `[beta..., zeta...]` (length `p + K - 1`).
    pub all_params: Vec<f64>,
    /// Survey-robust standard errors for `all_params`.
    pub std_errors: Vec<f64>,
    /// Full `(p + K - 1) x (p + K - 1)` survey VCOV.
    pub vcov: Vec<f64>,
    /// t-statistics for `all_params`.
    pub t_values: Vec<f64>,
    /// Two-sided p-values using `degf`.
    pub p_values: Vec<f64>,
    /// Lower confidence limits for `all_params`.
    pub ci_low: Vec<f64>,
    /// Upper confidence limits for `all_params`.
    pub ci_high: Vec<f64>,
    /// Weighted log-likelihood (normalized sample-weight scale).
    pub log_likelihood: f64,
    /// Residual deviance `-2 * log_likelihood`.
    pub deviance: f64,
    /// Design degrees of freedom.
    pub degf: usize,
    /// Active observations count.
    pub n_active: usize,
    /// Number of ordered categories `K`.
    pub n_categories: usize,
    /// Optimizer iterations.
    pub iterations: usize,
}

/// Fits a survey-weighted ordered cumulative-link regression (`svyolr`).
///
/// - `y_cat`: integer category indices `0..n_categories` (`n_categories >= 2`).
/// - `x`: row-major `n_obs x p` covariate matrix (without an intercept column).
#[allow(clippy::too_many_arguments)]
pub fn svyolr(
    design: DesignRef<'_>,
    y_cat: &[usize],
    n_categories: usize,
    x: &[f64],
    n_obs: usize,
    p: usize,
    coef_names: &[String],
    opts: &SvyOlrOptions,
) -> Result<SvyOlrFit> {
    if n_categories < 2 {
        return Err(SurveyError::InvalidSpec(
            "svyolr requires at least 2 ordered categories".to_string(),
        ));
    }
    if n_obs == 0 {
        return Err(SurveyError::EmptyData(
            "svyolr requires >= 1 observation".to_string(),
        ));
    }
    if y_cat.len() != n_obs || x.len() != n_obs * p || coef_names.len() != p {
        return Err(SurveyError::DimensionMismatch(
            "y_cat, x, or coef_names dimensions do not match".to_string(),
        ));
    }
    if !opts.level.is_finite() || opts.level <= 0.0 || opts.level >= 1.0 {
        return Err(SurveyError::InvalidSpec(format!(
            "confidence level must lie in (0, 1), got {}",
            opts.level
        )));
    }

    let (n, weights, domain, degf) = match design {
        DesignRef::Taylor(d) => (d.len(), d.weights(), d.domain(), d.degf()),
        DesignRef::Replicate(r, _) => (r.len(), r.weights(), r.domain(), r.degf()),
    };
    if n != n_obs {
        return Err(SurveyError::DimensionMismatch(format!(
            "design length {n} != n_obs {n_obs}"
        )));
    }
    let active_mask: Vec<bool> = match domain {
        Some(m) => m.to_vec(),
        None => vec![true; n],
    };

    let mut cat_seen = vec![false; n_categories];
    let mut n_active = 0usize;
    let mut sum_w = 0.0;
    for i in 0..n {
        if !active_mask[i] {
            continue;
        }
        let c = y_cat[i];
        if c >= n_categories {
            return Err(SurveyError::InvalidSpec(format!(
                "y_cat[{i}]={c} out of range 0..{n_categories}"
            )));
        }
        cat_seen[c] = true;
        n_active += 1;
        sum_w += weights[i];
        for j in 0..p {
            if !x[i * p + j].is_finite() {
                return Err(SurveyError::NumericalFailure(format!(
                    "non-finite covariate x[{i}, {j}]"
                )));
            }
        }
    }
    let n_cuts = n_categories - 1;
    let total_params = p + n_cuts;
    if n_active <= total_params {
        return Err(SurveyError::EmptyData(format!(
            "active observations ({n_active}) must exceed parameters ({total_params})"
        )));
    }
    for (c, &seen) in cat_seen.iter().enumerate() {
        if !seen {
            return Err(SurveyError::InvalidSpec(format!(
                "ordered category {c} has zero active observations"
            )));
        }
    }

    let scale_norm = (n_active as f64) / sum_w;
    let norm_weights: Vec<f64> = (0..n)
        .map(|i| {
            if active_mask[i] {
                weights[i] * scale_norm
            } else {
                0.0
            }
        })
        .collect();

    let (beta, zeta, log_lik, iters) = fit_olr_mle(
        y_cat,
        n_categories,
        x,
        n,
        p,
        &norm_weights,
        &active_mask,
        opts.link,
        opts.max_iter,
        opts.tol,
    )?;

    let mut all_params = Vec::with_capacity(total_params);
    all_params.extend_from_slice(&beta);
    all_params.extend_from_slice(&zeta);

    let vcov = match design {
        DesignRef::Taylor(d) => {
            // Compute observation-level scores (n x total_params) and observed Hessian (total_params^2)
            let (_, _, scores) = eval_olr_ll_and_scores(
                y_cat,
                n_categories,
                x,
                n,
                p,
                &norm_weights,
                &active_mask,
                &beta,
                &zeta,
                opts.link,
                true,
            )?;
            // Observed negative Hessian via central finite differences on analytical total gradient
            let mut hess = vec![0.0; total_params * total_params];
            for j in 0..total_params {
                let h = 1e-5 * all_params[j].abs().max(1.0);
                let mut pp = all_params.clone();
                let mut pm = all_params.clone();
                pp[j] += h;
                pm[j] -= h;
                let (_, gp, _) = eval_olr_ll_and_scores(
                    y_cat,
                    n_categories,
                    x,
                    n,
                    p,
                    &norm_weights,
                    &active_mask,
                    &pp[..p],
                    &pp[p..],
                    opts.link,
                    false,
                )?;
                let (_, gm, _) = eval_olr_ll_and_scores(
                    y_cat,
                    n_categories,
                    x,
                    n,
                    p,
                    &norm_weights,
                    &active_mask,
                    &pm[..p],
                    &pm[p..],
                    opts.link,
                    false,
                )?;
                for i in 0..total_params {
                    // Since gp, gm are gradients of log-likelihood, -H_{ij} = (gp_i - gm_i)/(2h)
                    hess[i * total_params + j] = -(gp[i] - gm[i]) / (2.0 * h);
                }
            }
            for i in 0..total_params {
                for j in (i + 1)..total_params {
                    let avg = 0.5 * (hess[i * total_params + j] + hess[j * total_params + i]);
                    hess[i * total_params + j] = avg;
                    hess[j * total_params + i] = avg;
                }
            }
            let bread = lu_inverse(&hess, total_params)?;
            let meat = d.taylor_variance(&scores, total_params)?;
            sandwich_aba_t(&bread, total_params, total_params, &meat)?
        }
        DesignRef::Replicate(rep, threads) => rep.variance_with(&all_params, threads, |rw| {
            let mut sw = 0.0;
            for i in 0..n {
                if active_mask[i] {
                    sw += rw[i];
                }
            }
            if sw <= 0.0 {
                return Err(SurveyError::EmptyData(
                    "zero domain weight in replicate svyolr".to_string(),
                ));
            }
            let r_scale = (n_active as f64) / sw;
            let r_norm: Vec<f64> = (0..n)
                .map(|i| if active_mask[i] { rw[i] * r_scale } else { 0.0 })
                .collect();
            let (rb, rz, _, _) = fit_olr_mle(
                y_cat,
                n_categories,
                x,
                n,
                p,
                &r_norm,
                &active_mask,
                opts.link,
                opts.max_iter,
                opts.tol,
            )?;
            let mut out = Vec::with_capacity(total_params);
            out.extend_from_slice(&rb);
            out.extend_from_slice(&rz);
            Ok(out)
        })?,
    };

    let t_crit = t_ppf(0.5 + 0.5 * opts.level, degf as f64)?;
    let mut std_errors = Vec::with_capacity(total_params);
    let mut t_values = Vec::with_capacity(total_params);
    let mut p_values = Vec::with_capacity(total_params);
    let mut ci_low = Vec::with_capacity(total_params);
    let mut ci_high = Vec::with_capacity(total_params);

    for j in 0..total_params {
        let se = vcov[j * total_params + j].max(0.0).sqrt();
        let val = all_params[j];
        let t_stat = if se > 0.0 { val / se } else { 0.0 };
        let p_val = f_sf(t_stat * t_stat, 1.0, degf as f64);
        std_errors.push(se);
        t_values.push(t_stat);
        p_values.push(p_val);
        ci_low.push(val - t_crit * se);
        ci_high.push(val + t_crit * se);
    }

    let threshold_names: Vec<String> = (0..n_cuts).map(|j| format!("{j}|{}", j + 1)).collect();

    Ok(SvyOlrFit {
        link: opts.link,
        coef_names: coef_names.to_vec(),
        threshold_names,
        coefficients: beta,
        thresholds: zeta,
        all_params,
        std_errors,
        vcov,
        t_values,
        p_values,
        ci_low,
        ci_high,
        log_likelihood: log_lik,
        deviance: -2.0 * log_lik,
        degf,
        n_active,
        n_categories,
        iterations: iters,
    })
}

#[allow(clippy::too_many_arguments)]
fn fit_olr_mle(
    y_cat: &[usize],
    n_categories: usize,
    x: &[f64],
    n: usize,
    p: usize,
    w: &[f64],
    active_mask: &[bool],
    link: OlrLink,
    max_iter: usize,
    tol: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64, usize)> {
    let n_cuts = n_categories - 1;
    let dim = p + n_cuts;

    // Initialize thresholds from weighted marginal category proportions
    let mut cat_w = vec![0.0; n_categories];
    let mut tot_w = 0.0;
    for i in 0..n {
        if active_mask[i] {
            cat_w[y_cat[i]] += w[i];
            tot_w += w[i];
        }
    }
    let mut init_zeta = Vec::with_capacity(n_cuts);
    let mut cum = 0.0;
    for &cw in cat_w.iter().take(n_cuts) {
        cum += cw / tot_w.max(1e-12);
        let p_c = cum.clamp(1e-3, 1.0 - 1e-3);
        let z0 = match link {
            OlrLink::Logistic => (p_c / (1.0 - p_c)).ln(),
            OlrLink::Probit => crate::math::norm_ppf(p_c).unwrap_or(0.0),
            OlrLink::CLogLog => (-(1.0 - p_c).ln()).ln(),
        };
        init_zeta.push(z0);
    }

    // Reparameterize theta = [beta (p), zeta_0, log(zeta_1 - zeta_0), ..., log(zeta_{K-2} - zeta_{K-3})]
    let mut theta = vec![0.0; dim];
    if n_cuts >= 1 {
        theta[p] = init_zeta[0];
        for j in 1..n_cuts {
            let gap = (init_zeta[j] - init_zeta[j - 1]).max(1e-3);
            theta[p + j] = gap.ln();
        }
    }

    let unpack = |th: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let beta = th[..p].to_vec();
        let mut zeta = vec![0.0; n_cuts];
        zeta[0] = th[p];
        for j in 1..n_cuts {
            zeta[j] = zeta[j - 1] + th[p + j].clamp(-20.0, 20.0).exp();
        }
        (beta, zeta)
    };

    let eval_nll_grad = |th: &[f64]| -> Result<(f64, Vec<f64>)> {
        let (beta, zeta) = unpack(th);
        let (ll, grad_bz, _) = eval_olr_ll_and_scores(
            y_cat,
            n_categories,
            x,
            n,
            p,
            w,
            active_mask,
            &beta,
            &zeta,
            link,
            false,
        )?;
        let mut g_th = vec![0.0; dim];
        for j in 0..p {
            g_th[j] = -grad_bz[j];
        }
        // Chain rule from zeta to theta[p..]:
        // dL/d(th[p]) = sum_{m=0..n_cuts} dL/dzeta_m
        // dL/d(th[p+j]) = exp(th[p+j]) * sum_{m=j..n_cuts} dL/dzeta_m
        let mut suffix_sum = 0.0;
        for j in (0..n_cuts).rev() {
            suffix_sum += grad_bz[p + j];
            if j == 0 {
                g_th[p] = -suffix_sum;
            } else {
                g_th[p + j] = -suffix_sum * th[p + j].clamp(-20.0, 20.0).exp();
            }
        }
        Ok((-ll, g_th))
    };

    // BFGS optimizer with Armijo line search
    let (mut fx, mut gx) = eval_nll_grad(&theta)?;
    let mut inv_h = vec![0.0; dim * dim];
    for i in 0..dim {
        inv_h[i * dim + i] = 1.0;
    }
    let mut iters = 0usize;

    for it in 1..=max_iter {
        let g_inf = gx.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if g_inf < tol {
            break;
        }
        let mut dir = vec![0.0; dim];
        for i in 0..dim {
            let mut s = 0.0;
            for j in 0..dim {
                s -= inv_h[i * dim + j] * gx[j];
            }
            dir[i] = s;
        }
        let mut dg: f64 = dir.iter().zip(&gx).map(|(&d, &g)| d * g).sum();
        if dg >= 0.0 || !dg.is_finite() {
            for i in 0..dim {
                for j in 0..dim {
                    inv_h[i * dim + j] = if i == j { 1.0 } else { 0.0 };
                }
                dir[i] = -gx[i];
            }
            dg = dir.iter().zip(&gx).map(|(&d, &g)| d * g).sum();
        }

        let mut alpha = 1.0;
        let mut accepted = false;
        let mut next_theta = theta.clone();
        let mut next_fx = fx;
        let mut next_gx = gx.clone();

        while alpha >= 1e-10 {
            for i in 0..dim {
                next_theta[i] = theta[i] + alpha * dir[i];
            }
            if let Ok((cf, cg)) = eval_nll_grad(&next_theta) {
                if cf.is_finite() && cf <= fx + 1e-4 * alpha * dg {
                    next_fx = cf;
                    next_gx = cg;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }

        let mut s_vec = vec![0.0; dim];
        let mut y_vec = vec![0.0; dim];
        let mut sy = 0.0;
        for i in 0..dim {
            s_vec[i] = next_theta[i] - theta[i];
            y_vec[i] = next_gx[i] - gx[i];
            sy += s_vec[i] * y_vec[i];
        }
        let step_inf = s_vec.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let df_abs = (fx - next_fx).abs();
        theta = next_theta;
        fx = next_fx;
        gx = next_gx;
        iters = it;

        if step_inf < tol * 1e-1 && df_abs < tol * 1e-2 {
            // Also check gradient
            let g_inf2 = gx.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            if g_inf2 < tol * 10.0 {
                break;
            }
        }

        if sy > 1e-14 {
            let rho = 1.0 / sy;
            let mut hy = vec![0.0; dim];
            for i in 0..dim {
                let mut acc = 0.0;
                for j in 0..dim {
                    acc += inv_h[i * dim + j] * y_vec[j];
                }
                hy[i] = acc;
            }
            let yhy: f64 = y_vec.iter().zip(&hy).map(|(&a, &b)| a * b).sum();
            let coeff = rho + rho * rho * yhy;
            for i in 0..dim {
                for j in 0..dim {
                    inv_h[i * dim + j] +=
                        coeff * s_vec[i] * s_vec[j] - rho * (hy[i] * s_vec[j] + s_vec[i] * hy[j]);
                }
            }
        }
    }

    // Polish with Newton-Raphson steps in unconstrained (beta, zeta)
    let (mut beta, mut zeta) = unpack(&theta);
    let total = p + n_cuts;
    for _ in 0..10 {
        let (_, g_bz, _) = eval_olr_ll_and_scores(
            y_cat,
            n_categories,
            x,
            n,
            p,
            w,
            active_mask,
            &beta,
            &zeta,
            link,
            false,
        )?;
        let g_inf = g_bz.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if g_inf < tol {
            break;
        }
        let mut cur = Vec::with_capacity(total);
        cur.extend_from_slice(&beta);
        cur.extend_from_slice(&zeta);
        let mut hess = vec![0.0; total * total];
        for j in 0..total {
            let h = 1e-5 * cur[j].abs().max(1.0);
            let mut pp = cur.clone();
            let mut pm = cur.clone();
            pp[j] += h;
            pm[j] -= h;
            let (_, gp, _) = eval_olr_ll_and_scores(
                y_cat,
                n_categories,
                x,
                n,
                p,
                w,
                active_mask,
                &pp[..p],
                &pp[p..],
                link,
                false,
            )?;
            let (_, gm, _) = eval_olr_ll_and_scores(
                y_cat,
                n_categories,
                x,
                n,
                p,
                w,
                active_mask,
                &pm[..p],
                &pm[p..],
                link,
                false,
            )?;
            for i in 0..total {
                hess[i * total + j] = -(gp[i] - gm[i]) / (2.0 * h);
            }
        }
        if let Ok(step) = lu_solve(&hess, total, &g_bz) {
            let mut cand = vec![0.0; total];
            for j in 0..total {
                cand[j] = cur[j] + step[j];
            }
            let valid_cuts = (1..n_cuts).all(|k| cand[p + k] > cand[p + k - 1] + 1e-9);
            if valid_cuts {
                if let Ok((cll, _, _)) = eval_olr_ll_and_scores(
                    y_cat,
                    n_categories,
                    x,
                    n,
                    p,
                    w,
                    active_mask,
                    &cand[..p],
                    &cand[p..],
                    link,
                    false,
                ) {
                    if cll >= -fx - 1e-12 {
                        beta = cand[..p].to_vec();
                        zeta = cand[p..].to_vec();
                        fx = -cll;
                    }
                }
            }
        }
    }

    Ok((beta, zeta, -fx, iters))
}

#[allow(clippy::too_many_arguments)]
fn eval_olr_ll_and_scores(
    y_cat: &[usize],
    n_categories: usize,
    x: &[f64],
    n: usize,
    p: usize,
    w: &[f64],
    active_mask: &[bool],
    beta: &[f64],
    zeta: &[f64],
    link: OlrLink,
    need_obs_scores: bool,
) -> Result<(f64, Vec<f64>, Vec<f64>)> {
    let n_cuts = n_categories - 1;
    let total = p + n_cuts;
    let mut ll = 0.0;
    let mut total_grad = vec![0.0; total];
    let mut obs_scores = if need_obs_scores {
        vec![0.0; n * total]
    } else {
        Vec::new()
    };

    for i in 0..n {
        if !active_mask[i] {
            continue;
        }
        let wi = w[i];
        let row = &x[i * p..(i + 1) * p];
        let mut xb = 0.0;
        for j in 0..p {
            xb += row[j] * beta[j];
        }
        let c = y_cat[i];
        let (f_hi, g_hi) = if c < n_cuts {
            olr_cdf_pdf(link, zeta[c] - xb)
        } else {
            (1.0, 0.0)
        };
        let (f_lo, g_lo) = if c > 0 {
            olr_cdf_pdf(link, zeta[c - 1] - xb)
        } else {
            (0.0, 0.0)
        };
        let prob = (f_hi - f_lo).max(1e-18);
        ll += wi * prob.ln();

        let d_beta_coef = -wi * (g_hi - g_lo) / prob;
        for j in 0..p {
            let s = d_beta_coef * row[j];
            total_grad[j] += s;
            if need_obs_scores {
                obs_scores[i * total + j] = s;
            }
        }
        if c < n_cuts {
            let s_hi = wi * g_hi / prob;
            total_grad[p + c] += s_hi;
            if need_obs_scores {
                obs_scores[i * total + p + c] += s_hi;
            }
        }
        if c > 0 {
            let s_lo = -wi * g_lo / prob;
            total_grad[p + c - 1] += s_lo;
            if need_obs_scores {
                obs_scores[i * total + p + c - 1] += s_lo;
            }
        }
    }
    Ok((ll, total_grad, obs_scores))
}

fn olr_cdf_pdf(link: OlrLink, z: f64) -> (f64, f64) {
    match link {
        OlrLink::Logistic => {
            let zc = z.clamp(-35.0, 35.0);
            let f = 1.0 / (1.0 + (-zc).exp());
            (f, f * (1.0 - f))
        }
        OlrLink::Probit => (norm_cdf(z), norm_pdf(z)),
        OlrLink::CLogLog => {
            let zc = z.clamp(-35.0, 10.0);
            let ez = zc.exp();
            let s = (-ez).exp();
            (1.0 - s, ez * s)
        }
    }
}
