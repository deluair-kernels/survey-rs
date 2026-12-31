//! Survey-weighted Cox Proportional Hazards regression (`svycoxph`) with
//! Breslow and Efron tie handling, optional delayed entry, and Binder/Lin
//! survey-weighted score-residual Taylor & replicate VCEs.

use crate::error::{Result, SurveyError};
use crate::estimators::DesignRef;
use crate::math::{f_sf, lu_inverse, lu_solve, sandwich_aba_t, t_ppf};
use std::cmp::Ordering;

/// Tie-handling method for `svycoxph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoxTies {
    /// Efron approximation (default in R `survival::coxph` and `survey::svycoxph`).
    Efron,
    /// Breslow approximation.
    Breslow,
}

impl CoxTies {
    /// Parses a tie-handling label.
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "efron" => Ok(Self::Efron),
            "breslow" => Ok(Self::Breslow),
            other => Err(SurveyError::InvalidSpec(format!(
                "unknown Cox ties method '{other}' (expected efron or breslow)"
            ))),
        }
    }

    /// Canonical string label.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Efron => "efron",
            Self::Breslow => "breslow",
        }
    }
}

/// Options for `svycoxph`.
#[derive(Debug, Clone)]
pub struct SvyCoxphOptions {
    /// Tie-handling method (`Efron` or `Breslow`).
    pub ties: CoxTies,
    /// Maximum Newton-Raphson iterations.
    pub max_iter: usize,
    /// Convergence tolerance on relative log-likelihood / step size.
    pub tol: f64,
    /// Confidence level (default `0.95`).
    pub level: f64,
}

impl Default for SvyCoxphOptions {
    fn default() -> Self {
        Self {
            ties: CoxTies::Efron,
            max_iter: 100,
            tol: 1e-10,
            level: 0.95,
        }
    }
}

/// Fitted `svycoxph` result.
#[derive(Debug, Clone)]
pub struct SvyCoxphFit {
    /// Tie-handling method used.
    pub ties: CoxTies,
    /// Covariate names.
    pub coef_names: Vec<String>,
    /// Log hazard-ratio estimates `beta_hat`.
    pub coefficients: Vec<f64>,
    /// Hazard ratios `exp(beta_hat)`.
    pub hazard_ratios: Vec<f64>,
    /// Survey-robust standard errors.
    pub std_errors: Vec<f64>,
    /// Naive model-based inverse-information VCOV (`I(beta_hat)^-1`).
    pub naive_vcov: Vec<f64>,
    /// Full `p x p` survey sandwich or replicate VCOV.
    pub vcov: Vec<f64>,
    /// t-statistics (`beta_hat / se`).
    pub t_values: Vec<f64>,
    /// Two-sided p-values using `degf`.
    pub p_values: Vec<f64>,
    /// Lower confidence limits for `beta_hat`.
    pub ci_low: Vec<f64>,
    /// Upper confidence limits for `beta_hat`.
    pub ci_high: Vec<f64>,
    /// Weighted partial log-likelihood at `beta_hat` (normalized sample-weight scale).
    pub log_likelihood: f64,
    /// Weighted partial log-likelihood at `beta = 0`.
    pub null_log_likelihood: f64,
    /// Design degrees of freedom.
    pub degf: usize,
    /// Number of active observations.
    pub n_active: usize,
    /// Number of active uncensored events.
    pub n_events: usize,
    /// Newton-Raphson iterations taken.
    pub iterations: usize,
}

/// Fits a survey-weighted Cox proportional hazards model (`svycoxph`).
///
/// - `time`: exit/censoring times (`time[i] > 0` or `time[i] > entry[i]`).
/// - `event`: censoring indicator (`true` = event, `false` = right-censored).
/// - `entry`: optional left-truncation / entry times (`None` => all `0.0`).
/// - `x`: row-major `n_obs x p` covariate matrix (no intercept).
#[allow(clippy::too_many_arguments)]
pub fn svycoxph(
    design: DesignRef<'_>,
    time: &[f64],
    event: &[bool],
    entry: Option<&[f64]>,
    x: &[f64],
    n_obs: usize,
    p: usize,
    coef_names: &[String],
    opts: &SvyCoxphOptions,
) -> Result<SvyCoxphFit> {
    if n_obs == 0 || p == 0 {
        return Err(SurveyError::EmptyData(
            "svycoxph requires non-empty observations and >= 1 covariate".to_string(),
        ));
    }
    if time.len() != n_obs || event.len() != n_obs || x.len() != n_obs * p || coef_names.len() != p
    {
        return Err(SurveyError::DimensionMismatch(
            "time, event, x, or coef_names dimensions do not match".to_string(),
        ));
    }
    if let Some(ent) = entry {
        if ent.len() != n_obs {
            return Err(SurveyError::DimensionMismatch(
                "entry time vector length != n_obs".to_string(),
            ));
        }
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

    let mut n_active = 0usize;
    let mut n_events = 0usize;
    let mut sum_w = 0.0;
    for i in 0..n {
        if !active_mask[i] {
            continue;
        }
        let ent = entry.map_or(0.0, |e| e[i]);
        if !time[i].is_finite() || !ent.is_finite() || time[i] <= ent {
            return Err(SurveyError::InvalidSpec(format!(
                "row {i} has invalid interval (entry={ent}, time={})",
                time[i]
            )));
        }
        n_active += 1;
        if event[i] {
            n_events += 1;
        }
        sum_w += weights[i];
        for j in 0..p {
            if !x[i * p + j].is_finite() {
                return Err(SurveyError::NumericalFailure(format!(
                    "non-finite covariate x[{i}, {j}]"
                )));
            }
        }
    }
    if n_active <= p || n_events == 0 {
        return Err(SurveyError::EmptyData(
            "svycoxph requires active events and n_active > p".to_string(),
        ));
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

    // Pre-sort active indices by time descending (and entry times) for O(N) risk-set sweeps
    let active_idx: Vec<usize> = (0..n).filter(|&i| active_mask[i]).collect();
    let entry_buf: Vec<f64> = match entry {
        Some(e) => e.to_vec(),
        None => vec![0.0; n],
    };
    let has_delayed_entry = entry.is_some();

    let (null_ll, _, _) = eval_cox_ll_grad_info(
        time,
        event,
        &entry_buf,
        has_delayed_entry,
        x,
        p,
        &norm_weights,
        &active_idx,
        &vec![0.0; p],
        opts.ties,
    )?;

    let (beta, log_ll, info_mat, iters) = fit_cox_nr(
        time,
        event,
        &entry_buf,
        has_delayed_entry,
        x,
        p,
        &norm_weights,
        &active_idx,
        opts.ties,
        opts.max_iter,
        opts.tol,
    )?;

    let naive_vcov = lu_inverse(&info_mat, p)?;

    let vcov = match design {
        DesignRef::Taylor(d) => {
            let scores = compute_cox_score_residuals(
                time,
                event,
                &entry_buf,
                has_delayed_entry,
                x,
                n,
                p,
                &norm_weights,
                &active_idx,
                &beta,
                opts.ties,
            )?;
            let meat = d.taylor_variance(&scores, p)?;
            sandwich_aba_t(&naive_vcov, p, p, &meat)?
        }
        DesignRef::Replicate(rep, threads) => rep.variance_with(&beta, threads, |rw| {
            let mut sw = 0.0;
            for &i in &active_idx {
                sw += rw[i];
            }
            if sw <= 0.0 {
                return Err(SurveyError::EmptyData(
                    "zero domain weight in replicate svycoxph".to_string(),
                ));
            }
            let r_scale = (n_active as f64) / sw;
            let r_norm: Vec<f64> = (0..n)
                .map(|i| if active_mask[i] { rw[i] * r_scale } else { 0.0 })
                .collect();
            let (rb, _, _, _) = fit_cox_nr(
                time,
                event,
                &entry_buf,
                has_delayed_entry,
                x,
                p,
                &r_norm,
                &active_idx,
                opts.ties,
                opts.max_iter,
                opts.tol,
            )?;
            Ok(rb)
        })?,
    };

    let t_crit = t_ppf(0.5 + 0.5 * opts.level, degf as f64)?;
    let mut hazard_ratios = Vec::with_capacity(p);
    let mut std_errors = Vec::with_capacity(p);
    let mut t_values = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut ci_low = Vec::with_capacity(p);
    let mut ci_high = Vec::with_capacity(p);

    for j in 0..p {
        let b = beta[j];
        let se = vcov[j * p + j].max(0.0).sqrt();
        let t_stat = if se > 0.0 { b / se } else { 0.0 };
        let p_val = f_sf(t_stat * t_stat, 1.0, degf as f64);
        hazard_ratios.push(b.exp());
        std_errors.push(se);
        t_values.push(t_stat);
        p_values.push(p_val);
        ci_low.push(b - t_crit * se);
        ci_high.push(b + t_crit * se);
    }

    Ok(SvyCoxphFit {
        ties: opts.ties,
        coef_names: coef_names.to_vec(),
        coefficients: beta,
        hazard_ratios,
        std_errors,
        naive_vcov,
        vcov,
        t_values,
        p_values,
        ci_low,
        ci_high,
        log_likelihood: log_ll,
        null_log_likelihood: null_ll,
        degf,
        n_active,
        n_events,
        iterations: iters,
    })
}

#[allow(clippy::too_many_arguments)]
fn fit_cox_nr(
    time: &[f64],
    event: &[bool],
    entry: &[f64],
    has_delayed_entry: bool,
    x: &[f64],
    p: usize,
    w: &[f64],
    active_idx: &[usize],
    ties: CoxTies,
    max_iter: usize,
    tol: f64,
) -> Result<(Vec<f64>, f64, Vec<f64>, usize)> {
    let mut beta = vec![0.0; p];
    let (mut ll, mut grad, mut info) = eval_cox_ll_grad_info(
        time,
        event,
        entry,
        has_delayed_entry,
        x,
        p,
        w,
        active_idx,
        &beta,
        ties,
    )?;
    let mut iters = 0usize;

    for it in 1..=max_iter {
        let g_inf = grad.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if g_inf < tol {
            break;
        }
        let step = lu_solve(&info, p, &grad)?;
        let mut alpha = 1.0;
        let mut accepted = false;
        while alpha >= 1e-6 {
            let mut cand = vec![0.0; p];
            for j in 0..p {
                cand[j] = beta[j] + alpha * step[j];
            }
            if let Ok((cll, cgrad, cinfo)) = eval_cox_ll_grad_info(
                time,
                event,
                entry,
                has_delayed_entry,
                x,
                p,
                w,
                active_idx,
                &cand,
                ties,
            ) {
                if cll.is_finite() && cll >= ll - 1e-12 * ll.abs().max(1.0) {
                    let step_norm = step
                        .iter()
                        .fold(0.0f64, |acc, &v| acc.max((alpha * v).abs()));
                    let dll = (cll - ll).abs();
                    beta = cand;
                    ll = cll;
                    grad = cgrad;
                    info = cinfo;
                    accepted = true;
                    iters = it;
                    if step_norm < tol && dll < tol * ll.abs().max(1.0) {
                        return Ok((beta, ll, info, iters));
                    }
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    Ok((beta, ll, info, iters))
}

/// Groups active observations sorted by exit time ascending into blocks of equal time `t_m`.
fn sorted_time_blocks(time: &[f64], active_idx: &[usize]) -> Vec<(f64, Vec<usize>)> {
    let mut idx = active_idx.to_vec();
    idx.sort_by(|&a, &b| time[a].partial_cmp(&time[b]).unwrap_or(Ordering::Equal));
    let mut blocks: Vec<(f64, Vec<usize>)> = Vec::new();
    for i in idx {
        let ti = time[i];
        if let Some((last_t, grp)) = blocks.last_mut() {
            if (ti - *last_t).abs() <= 1e-14 {
                grp.push(i);
                continue;
            }
        }
        blocks.push((ti, vec![i]));
    }
    blocks
}

#[allow(clippy::too_many_arguments)]
fn eval_cox_ll_grad_info(
    time: &[f64],
    event: &[bool],
    entry: &[f64],
    has_delayed_entry: bool,
    x: &[f64],
    p: usize,
    w: &[f64],
    active_idx: &[usize],
    beta: &[f64],
    ties: CoxTies,
) -> Result<(f64, Vec<f64>, Vec<f64>)> {
    let blocks = sorted_time_blocks(time, active_idx);
    let n_total = time.len();
    let mut r_vals = vec![0.0; n_total];
    for &i in active_idx {
        let row = &x[i * p..(i + 1) * p];
        let mut eta = 0.0;
        for j in 0..p {
            eta += row[j] * beta[j];
        }
        if !eta.is_finite() {
            return Err(SurveyError::NumericalFailure(
                "non-finite linear predictor in svycoxph".to_string(),
            ));
        }
        r_vals[i] = eta.clamp(-50.0, 50.0).exp();
    }

    let mut ll = 0.0;
    let mut grad = vec![0.0; p];
    let mut info = vec![0.0; p * p];

    if !has_delayed_entry {
        // O(N) reverse accumulation from largest time down to smallest time!
        let mut s0 = 0.0;
        let mut s1 = vec![0.0; p];
        let mut s2 = vec![0.0; p * p];

        for (_tm, grp) in blocks.iter().rev() {
            let mut d0 = 0.0;
            let mut d1 = vec![0.0; p];
            let mut d2 = vec![0.0; p * p];
            let mut w_ev = 0.0;
            let mut d_count = 0usize;

            for &i in grp {
                let wr = w[i] * r_vals[i];
                let row = &x[i * p..(i + 1) * p];
                s0 += wr;
                for a in 0..p {
                    s1[a] += wr * row[a];
                    for b in a..p {
                        s2[a * p + b] += wr * row[a] * row[b];
                    }
                }
                if event[i] && w[i] > 0.0 {
                    d_count += 1;
                    w_ev += w[i];
                    d0 += wr;
                    let mut eta = 0.0;
                    for a in 0..p {
                        eta += row[a] * beta[a];
                        d1[a] += wr * row[a];
                        for b in a..p {
                            d2[a * p + b] += wr * row[a] * row[b];
                        }
                    }
                    ll += w[i] * eta;
                    for a in 0..p {
                        grad[a] += w[i] * row[a];
                    }
                }
            }

            if d_count == 0 || w_ev <= 0.0 {
                continue;
            }

            match ties {
                CoxTies::Breslow => {
                    ll -= w_ev * s0.max(1e-300).ln();
                    for a in 0..p {
                        let xbar_a = s1[a] / s0;
                        grad[a] -= w_ev * xbar_a;
                        for b in a..p {
                            let xbar_b = s1[b] / s0;
                            let val = w_ev * (s2[a * p + b] / s0 - xbar_a * xbar_b);
                            info[a * p + b] += val;
                            if a != b {
                                info[b * p + a] += val;
                            }
                        }
                    }
                }
                CoxTies::Efron => {
                    let w_step = w_ev / (d_count as f64);
                    for l in 0..d_count {
                        let alpha = (l as f64) / (d_count as f64);
                        let s0l = (s0 - alpha * d0).max(1e-300);
                        ll -= w_step * s0l.ln();
                        for a in 0..p {
                            let s1la = s1[a] - alpha * d1[a];
                            let xbar_a = s1la / s0l;
                            grad[a] -= w_step * xbar_a;
                            for b in a..p {
                                let s1lb = s1[b] - alpha * d1[b];
                                let s2lab = s2[a * p + b] - alpha * d2[a * p + b];
                                let xbar_b = s1lb / s0l;
                                let val = w_step * (s2lab / s0l - xbar_a * xbar_b);
                                info[a * p + b] += val;
                                if a != b {
                                    info[b * p + a] += val;
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Delayed entry: risk set R(t_m) = {k : entry[k] < t_m <= time[k]}
        for (tm, grp) in &blocks {
            let mut d0 = 0.0;
            let mut d1 = vec![0.0; p];
            let mut d2 = vec![0.0; p * p];
            let mut w_ev = 0.0;
            let mut d_count = 0usize;
            for &i in grp {
                if event[i] && w[i] > 0.0 {
                    d_count += 1;
                    w_ev += w[i];
                    let wr = w[i] * r_vals[i];
                    let row = &x[i * p..(i + 1) * p];
                    d0 += wr;
                    let mut eta = 0.0;
                    for a in 0..p {
                        eta += row[a] * beta[a];
                        d1[a] += wr * row[a];
                        for b in a..p {
                            d2[a * p + b] += wr * row[a] * row[b];
                        }
                    }
                    ll += w[i] * eta;
                    for a in 0..p {
                        grad[a] += w[i] * row[a];
                    }
                }
            }
            if d_count == 0 || w_ev <= 0.0 {
                continue;
            }
            let mut s0 = 0.0;
            let mut s1 = vec![0.0; p];
            let mut s2 = vec![0.0; p * p];
            for &k in active_idx {
                if entry[k] < *tm && time[k] >= *tm {
                    let wr = w[k] * r_vals[k];
                    let row = &x[k * p..(k + 1) * p];
                    s0 += wr;
                    for a in 0..p {
                        s1[a] += wr * row[a];
                        for b in a..p {
                            s2[a * p + b] += wr * row[a] * row[b];
                        }
                    }
                }
            }
            match ties {
                CoxTies::Breslow => {
                    ll -= w_ev * s0.max(1e-300).ln();
                    for a in 0..p {
                        let xbar_a = s1[a] / s0;
                        grad[a] -= w_ev * xbar_a;
                        for b in a..p {
                            let xbar_b = s1[b] / s0;
                            let val = w_ev * (s2[a * p + b] / s0 - xbar_a * xbar_b);
                            info[a * p + b] += val;
                            if a != b {
                                info[b * p + a] += val;
                            }
                        }
                    }
                }
                CoxTies::Efron => {
                    let w_step = w_ev / (d_count as f64);
                    for l in 0..d_count {
                        let alpha = (l as f64) / (d_count as f64);
                        let s0l = (s0 - alpha * d0).max(1e-300);
                        ll -= w_step * s0l.ln();
                        for a in 0..p {
                            let s1la = s1[a] - alpha * d1[a];
                            let xbar_a = s1la / s0l;
                            grad[a] -= w_step * xbar_a;
                            for b in a..p {
                                let s1lb = s1[b] - alpha * d1[b];
                                let s2lab = s2[a * p + b] - alpha * d2[a * p + b];
                                let xbar_b = s1lb / s0l;
                                let val = w_step * (s2lab / s0l - xbar_a * xbar_b);
                                info[a * p + b] += val;
                                if a != b {
                                    info[b * p + a] += val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((ll, grad, info))
}

#[allow(clippy::too_many_arguments)]
fn compute_cox_score_residuals(
    time: &[f64],
    event: &[bool],
    entry: &[f64],
    has_delayed_entry: bool,
    x: &[f64],
    n: usize,
    p: usize,
    w: &[f64],
    active_idx: &[usize],
    beta: &[f64],
    ties: CoxTies,
) -> Result<Vec<f64>> {
    let blocks = sorted_time_blocks(time, active_idx);
    let mut r_vals = vec![0.0; n];
    for &i in active_idx {
        let row = &x[i * p..(i + 1) * p];
        let mut eta = 0.0;
        for j in 0..p {
            eta += row[j] * beta[j];
        }
        r_vals[i] = eta.clamp(-50.0, 50.0).exp();
    }

    let mut scores = vec![0.0; n * p];

    if !has_delayed_entry {
        // Compute S0, S1 at each block in reverse, then prefix-accumulate hazard terms forward!
        let m_blocks = blocks.len();
        let mut s0_vec = vec![0.0; m_blocks];
        let mut s1_vec = vec![vec![0.0; p]; m_blocks];
        let mut d0_vec = vec![0.0; m_blocks];
        let mut d1_vec = vec![vec![0.0; p]; m_blocks];
        let mut w_ev_vec = vec![0.0; m_blocks];
        let mut d_count_vec = vec![0usize; m_blocks];

        let mut s0 = 0.0;
        let mut s1 = vec![0.0; p];
        for (m, (_tm, grp)) in blocks.iter().enumerate().rev() {
            let mut d0 = 0.0;
            let mut d1 = vec![0.0; p];
            let mut w_ev = 0.0;
            let mut d_count = 0usize;
            for &i in grp {
                let wr = w[i] * r_vals[i];
                let row = &x[i * p..(i + 1) * p];
                s0 += wr;
                for a in 0..p {
                    s1[a] += wr * row[a];
                }
                if event[i] && w[i] > 0.0 {
                    d_count += 1;
                    w_ev += w[i];
                    d0 += wr;
                    for a in 0..p {
                        d1[a] += wr * row[a];
                    }
                }
            }
            s0_vec[m] = s0;
            s1_vec[m] = s1.clone();
            d0_vec[m] = d0;
            d1_vec[m] = d1;
            w_ev_vec[m] = w_ev;
            d_count_vec[m] = d_count;
        }

        // Prefix cumulative sums of dh_0(t) and dh_1(t) across t_m <= t_i
        let mut cum_dh0 = 0.0;
        let mut cum_dh1 = vec![0.0; p];

        for (m, (_tm, grp)) in blocks.iter().enumerate() {
            let d_count = d_count_vec[m];
            let w_ev = w_ev_vec[m];
            if d_count == 0 || w_ev <= 0.0 {
                // No events at this block: censored observations inherit cumulative hazard up to here
                for &i in grp {
                    let wr = w[i] * r_vals[i];
                    let row = &x[i * p..(i + 1) * p];
                    let out = &mut scores[i * p..(i + 1) * p];
                    for a in 0..p {
                        out[a] = -wr * (row[a] * cum_dh0 - cum_dh1[a]);
                    }
                }
                continue;
            }

            let s0_m = s0_vec[m];
            let s1_m = &s1_vec[m];
            let d0_m = d0_vec[m];
            let d1_m = &d1_vec[m];

            match ties {
                CoxTies::Breslow => {
                    let dh0 = w_ev / s0_m;
                    cum_dh0 += dh0;
                    for a in 0..p {
                        cum_dh1[a] += dh0 * (s1_m[a] / s0_m);
                    }
                    for &i in grp {
                        let wr = w[i] * r_vals[i];
                        let row = &x[i * p..(i + 1) * p];
                        let out = &mut scores[i * p..(i + 1) * p];
                        for a in 0..p {
                            let ev_part = if event[i] && w[i] > 0.0 {
                                w[i] * (row[a] - s1_m[a] / s0_m)
                            } else {
                                0.0
                            };
                            out[a] = ev_part - wr * (row[a] * cum_dh0 - cum_dh1[a]);
                        }
                    }
                }
                CoxTies::Efron => {
                    // Contribution from earlier event times < t_m is cum_dh0 / cum_dh1
                    // Plus at block m: for censored obs weight in Efron risk set is 1.0,
                    // for failed obs weight in Efron risk set l is (1 - l/d_count) and failure score is (1/d_count)*(row - xbar_{m,l})
                    let w_step = w_ev / (d_count as f64);
                    let mut blk_dh0_full = 0.0;
                    let mut blk_dh1_full = vec![0.0; p];
                    let mut blk_dh0_fail = 0.0;
                    let mut blk_dh1_fail = vec![0.0; p];
                    let mut mean_xbar_fail = vec![0.0; p];

                    for l in 0..d_count {
                        let alpha = (l as f64) / (d_count as f64);
                        let s0l = (s0_m - alpha * d0_m).max(1e-300);
                        let dh0 = w_step / s0l;
                        for a in 0..p {
                            let xbar = (s1_m[a] - alpha * d1_m[a]) / s0l;
                            mean_xbar_fail[a] += xbar / (d_count as f64);
                            blk_dh1_full[a] += dh0 * xbar;
                            blk_dh1_fail[a] += (1.0 - alpha) * dh0 * xbar;
                        }
                        blk_dh0_full += dh0;
                        blk_dh0_fail += (1.0 - alpha) * dh0;
                    }

                    for &i in grp {
                        let wr = w[i] * r_vals[i];
                        let row = &x[i * p..(i + 1) * p];
                        let out = &mut scores[i * p..(i + 1) * p];
                        if event[i] && w[i] > 0.0 {
                            let h0 = cum_dh0 + blk_dh0_fail;
                            for a in 0..p {
                                let h1 = cum_dh1[a] + blk_dh1_fail[a];
                                out[a] =
                                    w[i] * (row[a] - mean_xbar_fail[a]) - wr * (row[a] * h0 - h1);
                            }
                        } else {
                            let h0 = cum_dh0 + blk_dh0_full;
                            for a in 0..p {
                                let h1 = cum_dh1[a] + blk_dh1_full[a];
                                out[a] = -wr * (row[a] * h0 - h1);
                            }
                        }
                    }

                    cum_dh0 += blk_dh0_full;
                    for a in 0..p {
                        cum_dh1[a] += blk_dh1_full[a];
                    }
                }
            }
        }
    } else {
        // Delayed entry score residuals (exact O(n_events * n_active))
        for (tm, grp) in &blocks {
            let mut d_count = 0usize;
            let mut w_ev = 0.0;
            let mut d0 = 0.0;
            let mut d1 = vec![0.0; p];
            for &i in grp {
                if event[i] && w[i] > 0.0 {
                    d_count += 1;
                    w_ev += w[i];
                    let wr = w[i] * r_vals[i];
                    let row = &x[i * p..(i + 1) * p];
                    d0 += wr;
                    for a in 0..p {
                        d1[a] += wr * row[a];
                    }
                }
            }
            if d_count == 0 || w_ev <= 0.0 {
                continue;
            }
            let mut s0 = 0.0;
            let mut s1 = vec![0.0; p];
            for &k in active_idx {
                if entry[k] < *tm && time[k] >= *tm {
                    let wr = w[k] * r_vals[k];
                    let row = &x[k * p..(k + 1) * p];
                    s0 += wr;
                    for a in 0..p {
                        s1[a] += wr * row[a];
                    }
                }
            }
            match ties {
                CoxTies::Breslow => {
                    let dh0 = w_ev / s0;
                    for &k in active_idx {
                        if entry[k] < *tm && time[k] >= *tm {
                            let wr = w[k] * r_vals[k];
                            let row = &x[k * p..(k + 1) * p];
                            let is_ev = (time[k] - *tm).abs() <= 1e-14 && event[k] && w[k] > 0.0;
                            let out = &mut scores[k * p..(k + 1) * p];
                            for a in 0..p {
                                let xbar = s1[a] / s0;
                                if is_ev {
                                    out[a] += w[k] * (row[a] - xbar);
                                }
                                out[a] -= wr * dh0 * (row[a] - xbar);
                            }
                        }
                    }
                }
                CoxTies::Efron => {
                    let w_step = w_ev / (d_count as f64);
                    for l in 0..d_count {
                        let alpha = (l as f64) / (d_count as f64);
                        let s0l = (s0 - alpha * d0).max(1e-300);
                        let dh0 = w_step / s0l;
                        for &k in active_idx {
                            if entry[k] < *tm && time[k] >= *tm {
                                let wr = w[k] * r_vals[k];
                                let row = &x[k * p..(k + 1) * p];
                                let is_ev =
                                    (time[k] - *tm).abs() <= 1e-14 && event[k] && w[k] > 0.0;
                                let out = &mut scores[k * p..(k + 1) * p];
                                let risk_mult = if is_ev { 1.0 - alpha } else { 1.0 };
                                for a in 0..p {
                                    let xbar = (s1[a] - alpha * d1[a]) / s0l;
                                    if is_ev {
                                        out[a] += (w[k] / (d_count as f64)) * (row[a] - xbar);
                                    }
                                    out[a] -= risk_mult * wr * dh0 * (row[a] - xbar);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(scores)
}
