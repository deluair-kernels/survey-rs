//! Descriptive complex-survey estimators: `svymean`, `svytotal`, `svyratio`,
//! `svyquantile` (Woodruff and exact test-inversion CIs), and design effects (`DEFF`/`DEFT`).

use crate::design::SurveyDesign;
use crate::error::{Result, SurveyError};
use crate::math::t_ppf;
use crate::replicate::ReplicateDesign;
use std::collections::BTreeMap;

/// Variance backend for descriptive estimators: Taylor linearization or replicate weights.
#[derive(Debug, Clone, Copy)]
pub enum DesignRef<'a> {
    /// Multistage Taylor linearization (`SurveyDesign`).
    Taylor(&'a SurveyDesign),
    /// Replicate-weight variance (`ReplicateDesign`) with optional thread cap.
    Replicate(&'a ReplicateDesign, Option<usize>),
}

/// Confidence interval & SE method for `svyquantile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantileMethod {
    /// Woodruff (1952) interval via inverting `[p - t*se(F(q)), p + t*se(F(q))]`.
    Woodruff,
    /// Exact test-inversion confidence interval `{q : |F_hat(q) - p| / se(F_hat(q)) <= t_crit}`.
    Exact,
}

/// Output of `svymean` or `svytotal` for `p` variables.
#[derive(Debug, Clone)]
pub struct MeanTotalResult {
    /// Variable names.
    pub names: Vec<String>,
    /// Point estimates (length `p`).
    pub estimates: Vec<f64>,
    /// Standard errors (length `p`).
    pub std_errors: Vec<f64>,
    /// Full `p x p` variance-covariance matrix (row-major).
    pub vcov: Vec<f64>,
    /// Lower confidence limits at requested `level`.
    pub ci_low: Vec<f64>,
    /// Upper confidence limits at requested `level`.
    pub ci_high: Vec<f64>,
    /// Design effect `DEFF = V_complex / V_srs` (if computable).
    pub deff: Vec<Option<f64>>,
    /// Root design effect `DEFT = sqrt(DEFF)`.
    pub deft: Vec<Option<f64>>,
    /// Degrees of freedom used for `t`-critical intervals.
    pub degf: usize,
    /// Active domain weighted total `N_hat_domain`.
    pub domain_total_weight: f64,
    /// Active domain observation count.
    pub domain_n: usize,
}

/// Output of `svyratio` for `k` numerator/denominator pairs.
#[derive(Debug, Clone)]
pub struct RatioResult {
    /// Ratio labels (`"num/den"`).
    pub names: Vec<String>,
    /// Ratio point estimates `Y_hat / X_hat`.
    pub estimates: Vec<f64>,
    /// Standard errors.
    pub std_errors: Vec<f64>,
    /// Full `k x k` variance-covariance matrix.
    pub vcov: Vec<f64>,
    /// Lower confidence limits.
    pub ci_low: Vec<f64>,
    /// Upper confidence limits.
    pub ci_high: Vec<f64>,
    /// Degrees of freedom.
    pub degf: usize,
}

/// Single quantile estimate with confidence interval and SE.
#[derive(Debug, Clone)]
pub struct QuantileEntry {
    /// Target probability `p in (0, 1)`.
    pub prob: f64,
    /// Weighted quantile point estimate.
    pub estimate: f64,
    /// Derived standard error `(ci_high - ci_low) / (2 * t_crit)`.
    pub std_error: f64,
    /// Lower confidence limit.
    pub ci_low: f64,
    /// Upper confidence limit.
    pub ci_high: f64,
}

/// Output of `svyquantile`.
#[derive(Debug, Clone)]
pub struct QuantileResult {
    /// Method used (`Woodruff` or `Exact`).
    pub method: QuantileMethod,
    /// Confidence level (e.g. `0.95`).
    pub level: f64,
    /// Degrees of freedom.
    pub degf: usize,
    /// Quantile entries in order of requested probabilities.
    pub entries: Vec<QuantileEntry>,
}

/// Computes `svymean` across `p` variables (`cols[j]` has length `n`).
pub fn svymean(
    design: DesignRef<'_>,
    cols: &[&[f64]],
    names: &[String],
    level: f64,
) -> Result<MeanTotalResult> {
    svy_mean_or_total(design, cols, names, level, false)
}

/// Computes `svytotal` across `p` variables (`cols[j]` has length `n`).
pub fn svytotal(
    design: DesignRef<'_>,
    cols: &[&[f64]],
    names: &[String],
    level: f64,
) -> Result<MeanTotalResult> {
    svy_mean_or_total(design, cols, names, level, true)
}

fn svy_mean_or_total(
    design: DesignRef<'_>,
    cols: &[&[f64]],
    names: &[String],
    level: f64,
    is_total: bool,
) -> Result<MeanTotalResult> {
    let p = cols.len();
    if p == 0 {
        return Err(SurveyError::EmptyData(
            "at least 1 variable required".to_string(),
        ));
    }
    if names.len() != p {
        return Err(SurveyError::DimensionMismatch(
            "names length must match cols length".to_string(),
        ));
    }
    if !level.is_finite() || level <= 0.0 || level >= 1.0 {
        return Err(SurveyError::InvalidSpec(format!(
            "confidence level must lie in (0, 1), got {level}"
        )));
    }

    let (n, weights, domain, degf) = match design {
        DesignRef::Taylor(d) => (d.len(), d.weights(), d.domain(), d.degf()),
        DesignRef::Replicate(r, _) => (r.len(), r.weights(), r.domain(), r.degf()),
    };

    for (j, col) in cols.iter().enumerate() {
        if col.len() != n {
            return Err(SurveyError::DimensionMismatch(format!(
                "column {} length {} != n={n}",
                names[j],
                col.len()
            )));
        }
        for (i, &v) in col.iter().enumerate() {
            if !v.is_finite() {
                return Err(SurveyError::NumericalFailure(format!(
                    "non-finite value in column '{}' at row {i}",
                    names[j]
                )));
            }
        }
    }

    // Active domain sums
    let mut sum_w = 0.0;
    let mut n_act = 0usize;
    let mut sum_wy = vec![0.0; p];
    for i in 0..n {
        if domain.is_some_and(|m| !m[i]) {
            continue;
        }
        let wi = weights[i];
        sum_w += wi;
        n_act += 1;
        for j in 0..p {
            sum_wy[j] += wi * cols[j][i];
        }
    }
    if n_act == 0 || sum_w <= 0.0 {
        return Err(SurveyError::EmptyData(
            "active domain has zero weight".to_string(),
        ));
    }

    let means: Vec<f64> = sum_wy.iter().map(|&s| s / sum_w).collect();
    let estimates = if is_total {
        sum_wy.clone()
    } else {
        means.clone()
    };

    let vcov = match design {
        DesignRef::Taylor(d) => {
            let mut u = vec![0.0; n * p];
            for i in 0..n {
                if domain.is_some_and(|m| !m[i]) {
                    continue;
                }
                let wi = weights[i];
                let row = &mut u[i * p..(i + 1) * p];
                if is_total {
                    for j in 0..p {
                        row[j] = wi * cols[j][i];
                    }
                } else {
                    let inv_n = wi / sum_w;
                    for j in 0..p {
                        row[j] = inv_n * (cols[j][i] - means[j]);
                    }
                }
            }
            d.taylor_variance(&u, p)?
        }
        DesignRef::Replicate(rep, threads) => {
            if let Some((obs_to_psu, n_psu, psu_mults)) = rep.psu_table() {
                // Fast O(N) pre-aggregation into PSU totals!
                let mut psu_w = vec![0.0; n_psu];
                let mut psu_wy = vec![0.0; n_psu * p];
                for i in 0..n {
                    if domain.is_some_and(|m| !m[i]) {
                        continue;
                    }
                    let pid = obs_to_psu[i];
                    let wi = weights[i];
                    psu_w[pid] += wi;
                    let row = &mut psu_wy[pid * p..(pid + 1) * p];
                    for j in 0..p {
                        row[j] += wi * cols[j][i];
                    }
                }
                replicate_psu_mean_total_vcov(
                    &estimates,
                    &psu_w,
                    &psu_wy,
                    n_psu,
                    p,
                    psu_mults,
                    rep.n_reps(),
                    rep.scale(),
                    rep.rscales(),
                    rep.mse(),
                    is_total,
                    threads,
                )?
            } else {
                rep.variance_with(&estimates, threads, |rw| {
                    let mut sw = 0.0;
                    let mut swy = vec![0.0; p];
                    for i in 0..n {
                        if domain.is_some_and(|m| !m[i]) {
                            continue;
                        }
                        let wi = rw[i];
                        sw += wi;
                        for j in 0..p {
                            swy[j] += wi * cols[j][i];
                        }
                    }
                    if is_total {
                        Ok(swy)
                    } else if sw > 0.0 {
                        Ok(swy.into_iter().map(|v| v / sw).collect())
                    } else {
                        Err(SurveyError::EmptyData(
                            "zero domain weight in replicate".to_string(),
                        ))
                    }
                })?
            }
        }
    };

    let t_crit = t_ppf(0.5 + 0.5 * level, degf as f64)?;
    let mut std_errors = Vec::with_capacity(p);
    let mut ci_low = Vec::with_capacity(p);
    let mut ci_high = Vec::with_capacity(p);
    let mut deff = Vec::with_capacity(p);
    let mut deft = Vec::with_capacity(p);

    // Weighted sample variance for SRS DEFF denominator
    let mut srs_var_mean = vec![0.0; p];
    if n_act >= 2 {
        let bessel = (n_act as f64) / ((n_act - 1) as f64);
        for i in 0..n {
            if domain.is_some_and(|m| !m[i]) {
                continue;
            }
            let wi = weights[i];
            for j in 0..p {
                let d = cols[j][i] - means[j];
                srs_var_mean[j] += wi * d * d;
            }
        }
        for s in &mut srs_var_mean {
            *s = (*s / sum_w) * bessel / (n_act as f64);
        }
    }

    for j in 0..p {
        let v = vcov[j * p + j].max(0.0);
        let se = v.sqrt();
        std_errors.push(se);
        ci_low.push(estimates[j] - t_crit * se);
        ci_high.push(estimates[j] + t_crit * se);

        let v_srs = if is_total {
            srs_var_mean[j] * sum_w * sum_w
        } else {
            srs_var_mean[j]
        };
        if n_act >= 2 && v_srs > 1e-30 {
            let df = v / v_srs;
            deff.push(Some(df));
            deft.push(Some(df.sqrt()));
        } else {
            deff.push(None);
            deft.push(None);
        }
    }

    Ok(MeanTotalResult {
        names: names.to_vec(),
        estimates,
        std_errors,
        vcov,
        ci_low,
        ci_high,
        deff,
        deft,
        degf,
        domain_total_weight: sum_w,
        domain_n: n_act,
    })
}

#[allow(clippy::too_many_arguments)]
fn replicate_psu_mean_total_vcov(
    full_est: &[f64],
    psu_w: &[f64],
    psu_wy: &[f64],
    n_psu: usize,
    p: usize,
    psu_mults: &[f64],
    n_reps: usize,
    scale: f64,
    rscales: &[f64],
    mse: bool,
    is_total: bool,
    threads: Option<usize>,
) -> Result<Vec<f64>> {
    let max_threads = threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
    });
    let n_workers = max_threads.clamp(1, n_reps);

    let eval_rep = |r: usize| -> Result<Vec<f64>> {
        let mult = &psu_mults[r * n_psu..(r + 1) * n_psu];
        let mut sw = 0.0;
        let mut swy = vec![0.0; p];
        for pid in 0..n_psu {
            let m = mult[pid];
            if m == 0.0 {
                continue;
            }
            sw += m * psu_w[pid];
            let row = &psu_wy[pid * p..(pid + 1) * p];
            for j in 0..p {
                swy[j] += m * row[j];
            }
        }
        if is_total {
            Ok(swy)
        } else if sw > 0.0 {
            Ok(swy.into_iter().map(|v| v / sw).collect())
        } else {
            Err(SurveyError::EmptyData(
                "zero domain weight in replicate".to_string(),
            ))
        }
    };

    let rep_estimates: Vec<Vec<f64>> = if n_workers == 1 || n_reps <= 4 {
        let mut out = Vec::with_capacity(n_reps);
        for r in 0..n_reps {
            out.push(eval_rep(r)?);
        }
        out
    } else {
        let chunk = n_reps.div_ceil(n_workers);
        let parts: Vec<Result<Vec<Vec<f64>>>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for w in 0..n_workers {
                let start = w * chunk;
                if start >= n_reps {
                    break;
                }
                let end = (start + chunk).min(n_reps);
                handles.push(scope.spawn(move || -> Result<Vec<Vec<f64>>> {
                    let mut loc = Vec::with_capacity(end - start);
                    for r in start..end {
                        loc.push(eval_rep(r)?);
                    }
                    Ok(loc)
                }));
            }
            let mut res = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(v) => res.push(v),
                    Err(_) => res.push(Err(SurveyError::NumericalFailure(
                        "replicate estimator thread aborted".to_string(),
                    ))),
                }
            }
            res
        });
        let mut flat = Vec::with_capacity(n_reps);
        for part in parts {
            flat.extend(part?);
        }
        flat
    };

    let center: Vec<f64> = if mse {
        full_est.to_vec()
    } else {
        let mut mean = vec![0.0; p];
        for est in &rep_estimates {
            for j in 0..p {
                mean[j] += est[j];
            }
        }
        let inv_r = 1.0 / (n_reps as f64);
        for m in &mut mean {
            *m *= inv_r;
        }
        mean
    };

    let mut vcov = vec![0.0; p * p];
    for (r, est) in rep_estimates.iter().enumerate() {
        let mult = scale * rscales[r];
        for a in 0..p {
            let da = est[a] - center[a];
            for b in a..p {
                let db = est[b] - center[b];
                let val = mult * da * db;
                vcov[a * p + b] += val;
                if a != b {
                    vcov[b * p + a] += val;
                }
            }
        }
    }
    Ok(vcov)
}

/// Computes `svyratio` for `k` `(numerator, denominator)` variable pairs.
pub fn svyratio(
    design: DesignRef<'_>,
    numerators: &[&[f64]],
    denominators: &[&[f64]],
    names: &[String],
    level: f64,
) -> Result<RatioResult> {
    let k = numerators.len();
    if k == 0 || denominators.len() != k || names.len() != k {
        return Err(SurveyError::DimensionMismatch(
            "svyratio numerator, denominator, and name lengths must match and be non-empty"
                .to_string(),
        ));
    }
    if !level.is_finite() || level <= 0.0 || level >= 1.0 {
        return Err(SurveyError::InvalidSpec(format!(
            "confidence level must lie in (0, 1), got {level}"
        )));
    }
    let (n, weights, domain, degf) = match design {
        DesignRef::Taylor(d) => (d.len(), d.weights(), d.domain(), d.degf()),
        DesignRef::Replicate(r, _) => (r.len(), r.weights(), r.domain(), r.degf()),
    };

    for j in 0..k {
        if numerators[j].len() != n || denominators[j].len() != n {
            return Err(SurveyError::DimensionMismatch(format!(
                "ratio pair '{}' length mismatch",
                names[j]
            )));
        }
        for (i, (&yv, &xv)) in numerators[j].iter().zip(denominators[j].iter()).enumerate() {
            if !yv.is_finite() {
                return Err(SurveyError::NumericalFailure(format!(
                    "non-finite numerator value in ratio '{}' at row {i}",
                    names[j]
                )));
            }
            if !xv.is_finite() {
                return Err(SurveyError::NumericalFailure(format!(
                    "non-finite denominator value in ratio '{}' at row {i}",
                    names[j]
                )));
            }
        }
    }

    let mut sum_y = vec![0.0; k];
    let mut sum_x = vec![0.0; k];
    let mut n_act = 0usize;
    for i in 0..n {
        if domain.is_some_and(|m| !m[i]) {
            continue;
        }
        n_act += 1;
        let wi = weights[i];
        for j in 0..k {
            sum_y[j] += wi * numerators[j][i];
            sum_x[j] += wi * denominators[j][i];
        }
    }
    if n_act == 0 {
        return Err(SurveyError::EmptyData(
            "active domain is empty in svyratio".to_string(),
        ));
    }
    let mut ratios = Vec::with_capacity(k);
    for j in 0..k {
        if sum_x[j].abs() <= 1e-30 {
            return Err(SurveyError::NumericalFailure(format!(
                "denominator total is zero for ratio '{}'",
                names[j]
            )));
        }
        ratios.push(sum_y[j] / sum_x[j]);
    }

    let vcov = match design {
        DesignRef::Taylor(d) => {
            let mut u = vec![0.0; n * k];
            for i in 0..n {
                if domain.is_some_and(|m| !m[i]) {
                    continue;
                }
                let wi = weights[i];
                let row = &mut u[i * k..(i + 1) * k];
                for j in 0..k {
                    row[j] = wi * (numerators[j][i] - ratios[j] * denominators[j][i]) / sum_x[j];
                }
            }
            d.taylor_variance(&u, k)?
        }
        DesignRef::Replicate(rep, threads) => rep.variance_with(&ratios, threads, |rw| {
            let mut ry = vec![0.0; k];
            let mut rx = vec![0.0; k];
            for i in 0..n {
                if domain.is_some_and(|m| !m[i]) {
                    continue;
                }
                let wi = rw[i];
                for j in 0..k {
                    ry[j] += wi * numerators[j][i];
                    rx[j] += wi * denominators[j][i];
                }
            }
            let mut out = Vec::with_capacity(k);
            for j in 0..k {
                if rx[j].abs() <= 1e-30 {
                    return Err(SurveyError::NumericalFailure(
                        "zero denominator total in replicate ratio".to_string(),
                    ));
                }
                out.push(ry[j] / rx[j]);
            }
            Ok(out)
        })?,
    };

    let t_crit = t_ppf(0.5 + 0.5 * level, degf as f64)?;
    let mut std_errors = Vec::with_capacity(k);
    let mut ci_low = Vec::with_capacity(k);
    let mut ci_high = Vec::with_capacity(k);
    for j in 0..k {
        let se = vcov[j * k + j].max(0.0).sqrt();
        std_errors.push(se);
        ci_low.push(ratios[j] - t_crit * se);
        ci_high.push(ratios[j] + t_crit * se);
    }

    Ok(RatioResult {
        names: names.to_vec(),
        estimates: ratios,
        std_errors,
        vcov,
        ci_low,
        ci_high,
        degf,
    })
}

/// Computes `svyquantile` for one or more probabilities `probs` using `QuantileMethod::Woodruff`
/// or `QuantileMethod::Exact` (test inversion).
pub fn svyquantile(
    design: DesignRef<'_>,
    y: &[f64],
    probs: &[f64],
    method: QuantileMethod,
    level: f64,
) -> Result<QuantileResult> {
    if probs.is_empty() {
        return Err(SurveyError::EmptyData(
            "svyquantile requires at least 1 probability".to_string(),
        ));
    }
    for &p in probs {
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(SurveyError::InvalidSpec(format!(
                "quantile probability must lie in (0, 1), got {p}"
            )));
        }
    }
    if !level.is_finite() || level <= 0.0 || level >= 1.0 {
        return Err(SurveyError::InvalidSpec(format!(
            "confidence level must lie in (0, 1), got {level}"
        )));
    }
    let (n, weights, domain, degf) = match design {
        DesignRef::Taylor(d) => (d.len(), d.weights(), d.domain(), d.degf()),
        DesignRef::Replicate(r, _) => (r.len(), r.weights(), r.domain(), r.degf()),
    };
    if y.len() != n {
        return Err(SurveyError::DimensionMismatch(format!(
            "y length {} != n={n}",
            y.len()
        )));
    }

    // Build sorted unique active values with aggregated weights.
    let mut grouped: BTreeMap<u64, (f64, f64)> = BTreeMap::new();
    let mut total_w = 0.0;
    for i in 0..n {
        if domain.is_some_and(|m| !m[i]) {
            continue;
        }
        let val = y[i];
        if !val.is_finite() {
            return Err(SurveyError::NumericalFailure(format!(
                "non-finite value in y at row {i}"
            )));
        }
        let norm_val = if val == 0.0 { 0.0 } else { val };
        // Order-preserving IEEE-754 key for finite f64
        let bits = norm_val.to_bits();
        let key = if (bits >> 63) != 0 {
            !bits
        } else {
            bits ^ (1u64 << 63)
        };
        let entry = grouped.entry(key).or_insert((norm_val, 0.0));
        entry.1 += weights[i];
        total_w += weights[i];
    }
    if grouped.is_empty() || total_w <= 0.0 {
        return Err(SurveyError::EmptyData(
            "active domain is empty in svyquantile".to_string(),
        ));
    }

    let u_vals: Vec<f64> = grouped.values().map(|&(v, _)| v).collect();
    let mut cum_p = Vec::with_capacity(u_vals.len());
    let mut acc = 0.0;
    for &(_, w) in grouped.values() {
        acc += w;
        cum_p.push(acc / total_w);
    }

    // Weighted quantile inversion helper (left-continuous step inverse matching R survey)
    let invert_cdf = |prob: f64| -> f64 {
        let clamped = prob.clamp(0.0, 1.0);
        if clamped <= cum_p[0] {
            return u_vals[0];
        }
        for idx in 0..u_vals.len() {
            if cum_p[idx] >= clamped - 1e-15 {
                return u_vals[idx];
            }
        }
        u_vals[u_vals.len() - 1]
    };

    // Helper: compute F_hat(q) and se(F_hat(q)) for a threshold `q`.
    let cdf_and_se = |q: f64| -> Result<(f64, f64)> {
        let ind: Vec<f64> = y
            .iter()
            .map(|&v| if v <= q + 1e-15 { 1.0 } else { 0.0 })
            .collect();
        let res = svymean(design, &[ind.as_slice()], &["cdf".to_string()], level)?;
        Ok((res.estimates[0], res.std_errors[0]))
    };

    let t_crit = t_ppf(0.5 + 0.5 * level, degf as f64)?;
    let mut entries = Vec::with_capacity(probs.len());

    for &p in probs {
        let est = invert_cdf(p);
        let (ci_low, ci_high) = match method {
            QuantileMethod::Woodruff => {
                let (p_hat, se_p) = cdf_and_se(est)?;
                let p_lo = (p_hat - t_crit * se_p).clamp(0.0, 1.0);
                let p_hi = (p_hat + t_crit * se_p).clamp(0.0, 1.0);
                (invert_cdf(p_lo), invert_cdf(p_hi))
            }
            QuantileMethod::Exact => {
                // Find index of `est` in `u_vals`
                let est_idx = u_vals
                    .iter()
                    .position(|&v| (v - est).abs() <= 1e-15)
                    .unwrap_or(0);

                // Binary search on [0..=est_idx] for smallest index `l` where
                // (F_hat(u[l]) - p) / se >= -t_crit (or F_hat(u[l]) >= p).
                let mut lo = 0usize;
                let mut hi = est_idx;
                let mut best_lo = est_idx;
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    let (fh, se) = cdf_and_se(u_vals[mid])?;
                    let accepted = if se <= 1e-15 {
                        (fh - p).abs() <= 1e-12
                    } else {
                        ((fh - p) / se).abs() <= t_crit
                    };
                    if accepted || fh >= p {
                        best_lo = mid;
                        if mid == 0 {
                            break;
                        }
                        hi = mid - 1;
                    } else {
                        lo = mid + 1;
                    }
                }

                // Binary search on [est_idx..u_vals.len()] for largest index `r` where
                // (F_hat(u[r]) - p) / se <= t_crit (or F_hat(u[r]) <= p).
                let mut lo_r = est_idx;
                let mut hi_r = u_vals.len() - 1;
                let mut best_hi = est_idx;
                while lo_r <= hi_r {
                    let mid = lo_r + (hi_r - lo_r) / 2;
                    let (fh, se) = cdf_and_se(u_vals[mid])?;
                    let accepted = if se <= 1e-15 {
                        (fh - p).abs() <= 1e-12
                    } else {
                        ((fh - p) / se).abs() <= t_crit
                    };
                    if accepted || fh <= p {
                        best_hi = mid;
                        lo_r = mid + 1;
                    } else {
                        if mid == 0 {
                            break;
                        }
                        hi_r = mid - 1;
                    }
                }

                (u_vals[best_lo], u_vals[best_hi])
            }
        };
        let std_error = ((ci_high - ci_low) / (2.0 * t_crit)).max(0.0);
        entries.push(QuantileEntry {
            prob: p,
            estimate: est,
            std_error,
            ci_low,
            ci_high,
        });
    }

    Ok(QuantileResult {
        method,
        level,
        degf,
        entries,
    })
}
