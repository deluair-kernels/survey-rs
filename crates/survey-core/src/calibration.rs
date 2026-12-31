//! Deville-Särndal (1992) calibration (GREG/linear, raking, bounded logit),
//! iterative proportional fitting (`rake`), post-stratification (`post_stratify`),
//! and parallel replicate-weight recalibration.

use crate::design::{CalibrationProjection, SurveyDesign};
use crate::error::{Result, SurveyError};
use crate::math::lu_solve;
use crate::replicate::ReplicateDesign;
use std::collections::{BTreeMap, HashMap};

/// Deville-Särndal calibration distance function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CalibrationMethod {
    /// Linear (GREG) calibration: `F(u) = 1 + u` (chi-squared distance).
    Linear,
    /// Raking (exponential / multiplicative) calibration: `F(u) = exp(u)` (KL divergence).
    Raking,
    /// Bounded logit calibration: `l < F(u) < u` with `0 <= l < 1 < u`.
    Logit {
        /// Lower bound on weight adjustment factor `g_i = w_i / d_i` (`0 <= lower < 1`).
        lower: f64,
        /// Upper bound on weight adjustment factor `g_i = w_i / d_i` (`upper > 1`).
        upper: f64,
    },
}

/// Options controlling iterative calibration solvers.
#[derive(Debug, Clone, Copy)]
pub struct CalibrationOptions {
    /// Convergence tolerance on max relative total discrepancy.
    pub tol: f64,
    /// Maximum Newton-Raphson / IPF iterations.
    pub max_iter: usize,
}

impl Default for CalibrationOptions {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            max_iter: 200,
        }
    }
}

/// Result of calibrating a [`SurveyDesign`].
#[derive(Debug, Clone)]
pub struct CalibratedDesign {
    /// Updated survey design with calibrated weights and Taylor calibration projection.
    pub design: SurveyDesign,
    /// Weight adjustment factors `g_i = w_cal[i] / w_init[i]`.
    pub g_weights: Vec<f64>,
    /// Number of iterations used (`1` for linear GREG).
    pub iterations: usize,
    /// Maximum absolute relative discrepancy across population totals.
    pub max_rel_error: f64,
}

/// A single categorical margin target for iterative proportional fitting (`rake`).
#[derive(Debug, Clone)]
pub struct RakingMargin {
    /// Group label per observation (length `n`).
    pub labels: Vec<String>,
    /// Known population total for each distinct group label.
    pub targets: BTreeMap<String, f64>,
}

/// Tuple `(w_cal, g_weights, metric_weights, iterations, max_rel_error)` returned by [`calibrate_weights`].
pub type CalibratedWeightsOutput = (Vec<f64>, Vec<f64>, Vec<f64>, usize, f64);

type ResJacOutput = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Calibrates base weights `d` against `n x k` auxiliary matrix `x_mat` and target totals `totals`
/// using Deville-Särndal (1992) calibration.
pub fn calibrate_weights(
    d: &[f64],
    x_mat: &[f64],
    k: usize,
    totals: &[f64],
    q_weights: Option<&[f64]>,
    method: CalibrationMethod,
    opts: CalibrationOptions,
) -> Result<CalibratedWeightsOutput> {
    if !opts.tol.is_finite()
        || opts.tol <= 0.
        || opts.max_iter == 0
        || d.iter().any(|&v| !v.is_finite() || v < 0.)
        || x_mat.iter().any(|v| !v.is_finite())
    {
        return Err(SurveyError::InvalidSpec(
            "invalid calibration weights, controls or matrix".into(),
        ));
    }
    let n = d.len();
    if n == 0 || k == 0 {
        return Err(SurveyError::EmptyData(
            "calibration requires non-empty weights and >= 1 auxiliary column".to_string(),
        ));
    }
    if x_mat.len() != n * k || totals.len() != k {
        return Err(SurveyError::DimensionMismatch(
            "x_mat or totals dimension mismatch in calibrate".to_string(),
        ));
    }
    if let Some(q) = q_weights {
        if q.len() != n {
            return Err(SurveyError::DimensionMismatch(
                "q_weights length does not match n".to_string(),
            ));
        }
        for (i, &qv) in q.iter().enumerate() {
            if !qv.is_finite() || qv <= 0.0 {
                return Err(SurveyError::InvalidSpec(format!(
                    "q_weights[{i}] must be positive and finite, got {qv}"
                )));
            }
        }
    }
    for (j, &t) in totals.iter().enumerate() {
        if !t.is_finite() {
            return Err(SurveyError::InvalidSpec(format!(
                "calibration target totals[{j}] must be finite, got {t}"
            )));
        }
    }

    if let CalibrationMethod::Logit { lower, upper } = method {
        if !lower.is_finite() || !upper.is_finite() || !(0.0..1.0).contains(&lower) || upper <= 1.0
        {
            return Err(SurveyError::InvalidSpec(format!(
                "logit calibration bounds require 0 <= lower < 1 < upper, got ({lower}, {upper})"
            )));
        }
    }

    let q_buf: Vec<f64>;
    let q = match q_weights {
        Some(slice) => slice,
        None => {
            q_buf = vec![1.0; n];
            &q_buf
        }
    };

    let eval_f_fp = |u: f64| -> (f64, f64) {
        match method {
            CalibrationMethod::Linear => (1.0 + u, 1.0),
            CalibrationMethod::Raking => {
                let uc = u.clamp(-40.0, 40.0);
                let e = uc.exp();
                (e, e)
            }
            CalibrationMethod::Logit { lower, upper } => {
                let a = (upper - lower) / ((1.0 - lower) * (upper - 1.0));
                let au = (a * u).clamp(-50.0, 50.0);
                let e = au.exp();
                let um1 = upper - 1.0;
                let oml = 1.0 - lower;
                let denom = um1 + oml * e;
                let f = (lower * um1 + upper * oml * e) / denom;
                let fp = ((upper - f) * (f - lower) * a) / (upper - lower);
                (f, fp.max(1e-18))
            }
        }
    };

    let mut lambda = vec![0.0; k];
    let mut g = vec![1.0; n];
    let mut metric_w = vec![0.0; n];
    let mut iters = 0usize;

    let compute_res_and_jac = |lam: &[f64]| -> Result<ResJacOutput> {
        let mut res = vec![0.0; k];
        for (j, &t) in totals.iter().enumerate() {
            res[j] = -t;
        }
        let mut jac = vec![0.0; k * k];
        let mut g_cur = vec![0.0; n];
        let mut fp_cur = vec![0.0; n];

        for i in 0..n {
            let x_row = &x_mat[i * k..(i + 1) * k];
            let mut dot = 0.0;
            for j in 0..k {
                dot += x_row[j] * lam[j];
            }
            let u = q[i] * dot;
            let (f, fp) = eval_f_fp(u);
            g_cur[i] = f;
            fp_cur[i] = fp;
            let wi = d[i] * f;
            let j_scale = d[i] * q[i] * fp;
            for a in 0..k {
                res[a] += wi * x_row[a];
                let ja = j_scale * x_row[a];
                for b in a..k {
                    jac[a * k + b] += ja * x_row[b];
                }
            }
        }
        for a in 0..k {
            for b in 0..a {
                jac[a * k + b] = jac[k * b + a];
            }
        }
        Ok((res, jac, g_cur, fp_cur))
    };

    let rel_err = |res: &[f64]| -> f64 {
        let mut max_e = 0.0f64;
        for j in 0..k {
            let denom = totals[j].abs().max(1.0);
            max_e = max_e.max(res[j].abs() / denom);
        }
        max_e
    };

    if matches!(method, CalibrationMethod::Linear) {
        let (res, jac, _, _) = compute_res_and_jac(&lambda)?;
        let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
        lambda = lu_solve(&jac, k, &neg_res)?;
        let (res_after, _, g_after, fp_after) = compute_res_and_jac(&lambda)?;
        g = g_after;
        for i in 0..n {
            metric_w[i] = d[i] * q[i] * fp_after[i];
        }
        iters = 1;
        let err = rel_err(&res_after);
        if !err.is_finite() || err > opts.tol {
            return Err(SurveyError::NumericalFailure(format!(
                "GREG residual {err} exceeds tolerance"
            )));
        }
        let w_cal: Vec<f64> = d.iter().zip(&g).map(|(&di, &gi)| di * gi).collect();
        return Ok((w_cal, g, metric_w, iters, err));
    }

    let (mut res, mut jac, mut g_cur, mut fp_cur) = compute_res_and_jac(&lambda)?;
    let mut err = rel_err(&res);
    let mut norm2: f64 = res.iter().map(|&r| r * r).sum();

    for it in 1..=opts.max_iter {
        if err <= opts.tol {
            iters = it - 1;
            g = g_cur;
            for i in 0..n {
                metric_w[i] = d[i] * q[i] * fp_cur[i];
            }
            let w_cal: Vec<f64> = d.iter().zip(&g).map(|(&di, &gi)| di * gi).collect();
            return Ok((w_cal, g, metric_w, iters, err));
        }
        let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
        let step = lu_solve(&jac, k, &neg_res)?;

        let mut alpha = 1.0;
        let mut accepted = false;
        while alpha >= 1e-6 {
            let mut cand_lam = lambda.clone();
            for j in 0..k {
                cand_lam[j] += alpha * step[j];
            }
            let (c_res, c_jac, c_g, c_fp) = compute_res_and_jac(&cand_lam)?;
            let c_norm2: f64 = c_res.iter().map(|&r| r * r).sum();
            if c_norm2 < norm2 || rel_err(&c_res) <= opts.tol {
                lambda = cand_lam;
                res = c_res;
                jac = c_jac;
                g_cur = c_g;
                fp_cur = c_fp;
                norm2 = c_norm2;
                err = rel_err(&res);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        iters = it;
        if !accepted {
            break;
        }
    }

    if err > opts.tol {
        return Err(SurveyError::ConvergenceFailure(format!(
            "calibration did not converge within {} iterations (max_rel_err={err:.3e})",
            opts.max_iter
        )));
    }
    g = g_cur;
    for i in 0..n {
        metric_w[i] = d[i] * q[i] * fp_cur[i];
    }
    let w_cal: Vec<f64> = d.iter().zip(&g).map(|(&di, &gi)| di * gi).collect();
    Ok((w_cal, g, metric_w, iters, err))
}

/// Calibrates a [`SurveyDesign`] using Deville-Särndal calibration and attaches
/// the Taylor calibration projection to the returned design.
pub fn calibrate(
    design: &SurveyDesign,
    x_mat: &[f64],
    k: usize,
    totals: &[f64],
    q_weights: Option<&[f64]>,
    method: CalibrationMethod,
    opts: CalibrationOptions,
) -> Result<CalibratedDesign> {
    let (w_cal, g_weights, metric_w, iterations, max_rel_error) =
        calibrate_weights(design.weights(), x_mat, k, totals, q_weights, method, opts)?;

    let mut out_design = design.with_weights(w_cal)?;
    let proj = SurveyDesign::compute_cal_projection(x_mat.to_vec(), k, metric_w)?;
    out_design.push_projection(proj);

    Ok(CalibratedDesign {
        design: out_design,
        g_weights,
        iterations,
        max_rel_error,
    })
}

/// Post-stratifies a [`SurveyDesign`] to match exact population counts/totals per stratum.
pub fn post_stratify(
    design: &SurveyDesign,
    strata: &[String],
    population_totals: &BTreeMap<String, f64>,
) -> Result<CalibratedDesign> {
    let n = design.len();
    if strata.len() != n {
        return Err(SurveyError::DimensionMismatch(format!(
            "post_stratify strata len {} != n={n}",
            strata.len()
        )));
    }
    let mut group_map: HashMap<&str, usize> = HashMap::new();
    let mut group_names: Vec<&str> = Vec::new();
    let mut group_ids = Vec::with_capacity(n);

    for s in strata {
        let gid = match group_map.get(s.as_str()) {
            Some(&id) => id,
            None => {
                if !population_totals.contains_key(s) {
                    return Err(SurveyError::InvalidSpec(format!(
                        "post_stratify missing target total for stratum '{s}'"
                    )));
                }
                let id = group_names.len();
                group_map.insert(s.as_str(), id);
                group_names.push(s.as_str());
                id
            }
        };
        group_ids.push(gid);
    }
    let n_groups = group_names.len();
    let mut sample_totals = vec![0.0; n_groups];
    let w_init = design.weights();
    for i in 0..n {
        sample_totals[group_ids[i]] += w_init[i];
    }

    let mut mults = vec![0.0; n_groups];
    for (gid, name) in group_names.iter().enumerate() {
        let target = population_totals[*name];
        if !target.is_finite() || target <= 0.0 {
            return Err(SurveyError::InvalidSpec(format!(
                "post_stratify target for '{name}' must be positive and finite, got {target}"
            )));
        }
        if sample_totals[gid] <= 0.0 {
            return Err(SurveyError::EmptyData(format!(
                "post-stratum '{name}' has zero sample weight"
            )));
        }
        mults[gid] = target / sample_totals[gid];
    }

    let mut g_weights = Vec::with_capacity(n);
    let mut w_cal = Vec::with_capacity(n);
    for i in 0..n {
        let g = mults[group_ids[i]];
        g_weights.push(g);
        w_cal.push(w_init[i] * g);
    }

    let mut out_design = design.with_weights(w_cal)?;
    out_design.push_projection(CalibrationProjection::PostStratify {
        group_ids,
        n_groups,
    });

    Ok(CalibratedDesign {
        design: out_design,
        g_weights,
        iterations: 1,
        max_rel_error: 0.0,
    })
}

/// Rakes (Iterative Proportional Fitting) a [`SurveyDesign`] onto one or more categorical
/// marginal population tables and attaches the equivalent full-rank margin projection.
pub fn rake(
    design: &SurveyDesign,
    margins: &[RakingMargin],
    opts: CalibrationOptions,
) -> Result<CalibratedDesign> {
    if !opts.tol.is_finite() || opts.tol <= 0. || opts.max_iter == 0 {
        return Err(SurveyError::InvalidSpec(
            "invalid rake tolerance or iteration limit".into(),
        ));
    }
    if margins.is_empty() {
        return Err(SurveyError::InvalidSpec(
            "rake requires at least one margin".to_string(),
        ));
    }
    let n = design.len();

    struct CompiledMargin {
        gids: Vec<usize>,
        targets: Vec<f64>,
    }

    let mut compiled = Vec::with_capacity(margins.len());
    let mut total_cols = 0usize;

    for (m_idx, m) in margins.iter().enumerate() {
        if m.labels.len() != n {
            return Err(SurveyError::DimensionMismatch(format!(
                "rake margin {m_idx} labels length {} != n={n}",
                m.labels.len()
            )));
        }
        let mut gmap: HashMap<&str, usize> = HashMap::new();
        let mut gnames: Vec<&str> = Vec::new();
        let mut gids = Vec::with_capacity(n);
        for lbl in &m.labels {
            let gid = match gmap.get(lbl.as_str()) {
                Some(&id) => id,
                None => {
                    if !m.targets.contains_key(lbl) {
                        return Err(SurveyError::InvalidSpec(format!(
                            "rake margin {m_idx} missing target for '{lbl}'"
                        )));
                    }
                    let id = gnames.len();
                    gmap.insert(lbl.as_str(), id);
                    gnames.push(lbl.as_str());
                    id
                }
            };
            gids.push(gid);
        }
        let mut targets = Vec::with_capacity(gnames.len());
        for name in &gnames {
            let t = m.targets[*name];
            if !t.is_finite() || t <= 0.0 {
                return Err(SurveyError::InvalidSpec(format!(
                    "rake target for '{name}' must be positive and finite, got {t}"
                )));
            }
            targets.push(t);
        }
        if m_idx == 0 {
            total_cols += targets.len();
        } else {
            total_cols += targets.len().saturating_sub(1);
        }
        compiled.push(CompiledMargin { gids, targets });
    }

    let w_init = design.weights();
    let mut w = w_init.to_vec();
    let mut iters = 0usize;
    let mut max_rel_error = f64::INFINITY;

    for it in 1..=opts.max_iter {
        for cm in &compiled {
            let ng = cm.targets.len();
            let mut cur_sums = vec![0.0; ng];
            for i in 0..n {
                cur_sums[cm.gids[i]] += w[i];
            }
            let mut ratios = vec![1.0; ng];
            for g in 0..ng {
                if cur_sums[g] <= 0.0 {
                    return Err(SurveyError::EmptyData(
                        "rake encountered zero-weight category".to_string(),
                    ));
                }
                ratios[g] = cm.targets[g] / cur_sums[g];
            }
            for i in 0..n {
                w[i] *= ratios[cm.gids[i]];
            }
        }

        let mut max_err = 0.0f64;
        for cm in &compiled {
            let ng = cm.targets.len();
            let mut cur_sums = vec![0.0; ng];
            for i in 0..n {
                cur_sums[cm.gids[i]] += w[i];
            }
            for (g, &cur_sum) in cur_sums.iter().enumerate().take(ng) {
                let rel = (cur_sum - cm.targets[g]).abs() / cm.targets[g].max(1.0);
                max_err = max_err.max(rel);
            }
        }
        iters = it;
        max_rel_error = max_err;
        if max_err <= opts.tol {
            break;
        }
    }

    if max_rel_error > opts.tol {
        return Err(SurveyError::ConvergenceFailure(format!(
            "rake did not converge in {} iterations (max_rel_err={max_rel_error:.3e})",
            opts.max_iter
        )));
    }

    let g_weights: Vec<f64> = w.iter().zip(w_init).map(|(&wc, &wi)| wc / wi).collect();
    let mut out_design = design.with_weights(w.clone())?;

    // Build full-rank auxiliary matrix of margin indicators for exact Taylor variance projection.
    if total_cols > 0 {
        let mut z_mat = vec![0.0; n * total_cols];
        for i in 0..n {
            let mut col_offset = 0usize;
            for (m_idx, cm) in compiled.iter().enumerate() {
                let ng = cm.targets.len();
                let gid = cm.gids[i];
                if m_idx == 0 {
                    z_mat[i * total_cols + col_offset + gid] = 1.0;
                    col_offset += ng;
                } else if ng > 1 {
                    if gid > 0 {
                        z_mat[i * total_cols + col_offset + (gid - 1)] = 1.0;
                    }
                    col_offset += ng - 1;
                }
            }
        }
        out_design.push_projection(SurveyDesign::compute_cal_projection(z_mat, total_cols, w)?);
    }

    Ok(CalibratedDesign {
        design: out_design,
        g_weights,
        iterations: iters,
        max_rel_error,
    })
}

/// Recalibrates a [`ReplicateDesign`] (base weights + all replicate weight columns) in parallel.
pub fn calibrate_replicates(
    rep_design: &ReplicateDesign,
    x_mat: &[f64],
    k: usize,
    totals: &[f64],
    q_weights: Option<&[f64]>,
    method: CalibrationMethod,
    opts: CalibrationOptions,
) -> Result<ReplicateDesign> {
    let (w_cal, _, _, _, _) = calibrate_weights(
        rep_design.weights(),
        x_mat,
        k,
        totals,
        q_weights,
        method,
        opts,
    )?;

    let n_reps = rep_design.n_reps();
    let n_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(n_reps);

    let chunk_size = n_reps.div_ceil(n_threads);
    let cal_cols = std::thread::scope(|scope| -> Result<Vec<Vec<f64>>> {
        let mut handles = Vec::new();
        for start in (0..n_reps).step_by(chunk_size) {
            handles.push(scope.spawn(move || -> Result<Vec<Vec<f64>>> {
                let mut raw = vec![0.; rep_design.len()];
                let mut scratch = Vec::new();
                let mut local = Vec::with_capacity(chunk_size);
                for r in start..(start + chunk_size).min(n_reps) {
                    rep_design.fill_with_scratch(r, &mut raw, &mut scratch)?;
                    local.push(
                        calibrate_weights(&raw, x_mat, k, totals, q_weights, method, opts)?.0,
                    );
                }
                Ok(local)
            }));
        }
        let mut out = Vec::with_capacity(n_reps);
        for h in handles {
            out.extend(h.join().map_err(|_| {
                SurveyError::NumericalFailure("replicate calibration thread aborted".into())
            })??);
        }
        Ok(out)
    })?;

    let calibrated = ReplicateDesign::from_explicit(
        w_cal,
        cal_cols,
        rep_design.scale(),
        Some(rep_design.rscales().to_vec()),
        rep_design.mse(),
        Some(rep_design.degf()),
    )?;
    match rep_design.domain() {
        Some(mask) => calibrated.subpop(mask.to_vec()),
        None => Ok(calibrated),
    }
}
