//! Survey-weighted Generalized Linear Models (`svyglm`) with Taylor sandwich and
//! parallel replicate-weight VCEs, plus Rao-Scott Wald and working-LRT tests (`reg_term_test`).

use crate::design::SurveyDesign;
use crate::error::{Result, SurveyError};
use crate::estimators::DesignRef;
use crate::math::{
    chi2_sf, f_sf, generalized_eigen_spd, lu_inverse, lu_solve, norm_cdf, norm_pdf, norm_ppf,
    sandwich_aba_t, sym_pinv, t_ppf, xt_w_x,
};
use crate::replicate::ReplicateDesign;

/// GLM exponential-dispersion / quasi-likelihood family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmFamily {
    /// Gaussian (normal) family (`V(mu) = 1`).
    Gaussian,
    /// Binomial family (`V(mu) = mu * (1 - mu)`, nominal dispersion 1).
    Binomial,
    /// Poisson family (`V(mu) = mu`, nominal dispersion 1).
    Poisson,
    /// Quasi-binomial family (`V(mu) = mu * (1 - mu)`, free dispersion).
    Quasibinomial,
    /// Quasi-poisson family (`V(mu) = mu`, free dispersion).
    Quasipoisson,
    /// Gamma family (`V(mu) = mu^2`, free dispersion).
    Gamma,
}

impl GlmFamily {
    /// Parses a family name string.
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gaussian" | "normal" => Ok(Self::Gaussian),
            "binomial" => Ok(Self::Binomial),
            "poisson" => Ok(Self::Poisson),
            "quasibinomial" => Ok(Self::Quasibinomial),
            "quasipoisson" => Ok(Self::Quasipoisson),
            "gamma" => Ok(Self::Gamma),
            other => Err(SurveyError::InvalidSpec(format!(
                "unknown GLM family '{other}'"
            ))),
        }
    }

    /// Default canonical link function for the family.
    pub fn default_link(&self) -> GlmLink {
        match self {
            Self::Gaussian => GlmLink::Identity,
            Self::Binomial | Self::Quasibinomial => GlmLink::Logit,
            Self::Poisson | Self::Quasipoisson => GlmLink::Log,
            Self::Gamma => GlmLink::Inverse,
        }
    }

    /// Canonical string label.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Binomial => "binomial",
            Self::Poisson => "poisson",
            Self::Quasibinomial => "quasibinomial",
            Self::Quasipoisson => "quasipoisson",
            Self::Gamma => "gamma",
        }
    }
}

/// GLM link function `g(mu) = eta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmLink {
    /// Identity link `eta = mu`.
    Identity,
    /// Log link `eta = ln(mu)`.
    Log,
    /// Inverse link `eta = 1 / mu`.
    Inverse,
    /// Logit link `eta = ln(mu / (1 - mu))`.
    Logit,
    /// Probit link `eta = Phi^-1(mu)`.
    Probit,
    /// Complementary log-log link `eta = ln(-ln(1 - mu))`.
    CLogLog,
    /// Square-root link `eta = sqrt(mu)`.
    Sqrt,
}

impl GlmLink {
    /// Parses a link function name string.
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "identity" => Ok(Self::Identity),
            "log" => Ok(Self::Log),
            "inverse" | "reciprocal" => Ok(Self::Inverse),
            "logit" => Ok(Self::Logit),
            "probit" => Ok(Self::Probit),
            "cloglog" => Ok(Self::CLogLog),
            "sqrt" => Ok(Self::Sqrt),
            other => Err(SurveyError::InvalidSpec(format!(
                "unknown GLM link '{other}'"
            ))),
        }
    }

    /// Canonical string label.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Log => "log",
            Self::Inverse => "inverse",
            Self::Logit => "logit",
            Self::Probit => "probit",
            Self::CLogLog => "cloglog",
            Self::Sqrt => "sqrt",
        }
    }
}

/// Options for `svyglm`.
#[derive(Debug, Clone)]
pub struct SvyGlmOptions {
    /// Exponential/quasi-likelihood family.
    pub family: GlmFamily,
    /// Optional link override (`None` selects family's canonical link).
    pub link: Option<GlmLink>,
    /// Maximum IRLS iterations.
    pub max_iter: usize,
    /// Convergence tolerance on relative deviance / parameter step.
    pub tol: f64,
    /// Confidence level (default `0.95`).
    pub level: f64,
}

impl Default for SvyGlmOptions {
    fn default() -> Self {
        Self {
            family: GlmFamily::Gaussian,
            link: None,
            max_iter: 100,
            tol: 1e-10,
            level: 0.95,
        }
    }
}

/// Fitted `svyglm` result.
#[derive(Debug, Clone)]
pub struct SvyGlmFit {
    /// Family used.
    pub family: GlmFamily,
    /// Link function used.
    pub link: GlmLink,
    /// Coefficient names.
    pub coef_names: Vec<String>,
    /// Estimated regression coefficients `beta_hat`.
    pub coefficients: Vec<f64>,
    /// Survey-robust standard errors.
    pub std_errors: Vec<f64>,
    /// Full `p x p` survey variance-covariance matrix.
    pub vcov: Vec<f64>,
    /// Unscaled working `(X^T W_irls X)^-1` inverse (normalized sample-weight scale).
    pub naive_cov_unscaled: Vec<f64>,
    /// t-statistics (`beta_hat / se`).
    pub t_values: Vec<f64>,
    /// Two-sided p-values using `t(df = degf)`.
    pub p_values: Vec<f64>,
    /// Lower confidence limits.
    pub ci_low: Vec<f64>,
    /// Upper confidence limits.
    pub ci_high: Vec<f64>,
    /// Estimated Pearson dispersion parameter `phi_hat` (normalized sample-weight scale).
    pub dispersion: f64,
    /// Working deviance (normalized sample-weight scale).
    pub deviance: f64,
    /// Null working deviance (intercept-only, normalized sample-weight scale).
    pub null_deviance: f64,
    /// Design degrees of freedom.
    pub degf: usize,
    /// Residual degrees of freedom (`n_active - p`).
    pub df_residual: usize,
    /// Active observation count.
    pub n_active: usize,
    /// IRLS iterations taken.
    pub iterations: usize,
    /// Design-matrix metadata retained for nested working-LRT (`reg_term_test`).
    x_active_subset_info: Vec<f64>,
    /// Active weights normalized to mean 1 (for working-LRT).
    norm_weights: Vec<f64>,
    /// Active outcome vector `y`.
    y_data: Vec<f64>,
    /// Full `n x p` design matrix (row-major).
    x_full: Vec<f64>,
    /// Active observation mask (`true` = in domain).
    active_mask: Vec<bool>,
}

/// Hypothesis test output from `reg_term_test` (Rao-Scott Wald or Working LRT).
#[derive(Debug, Clone)]
pub struct RegTermTestResult {
    /// Method (`"Wald"` or `"WorkingLRT"`).
    pub method: String,
    /// Tested coefficient indices.
    pub term_indices: Vec<usize>,
    /// Test statistic (`F` for Wald and Rao-Scott 2nd-order).
    pub f_statistic: f64,
    /// Chi-square scaled statistic (`W` for Wald, `dD / mean_lambda` for Rao-Scott).
    pub chi2_statistic: f64,
    /// Numerator degrees of freedom (`q` for Wald / 1st-order; Satterthwaite `d_eff` for 2nd-order LRT).
    pub df_num: f64,
    /// Denominator design degrees of freedom.
    pub df_den: usize,
    /// F-distribution p-value using `(df_num, df_den)`.
    pub p_value: f64,
    /// Chi-square asymptotic p-value.
    pub p_value_chi2: f64,
    /// Generalized design-effect eigenvalues `lambda_1 >= ... >= lambda_q` (populated for WorkingLRT).
    pub eigenvalues: Vec<f64>,
    /// Mean eigenvalue `lambda_bar` (first-order Rao-Scott scaling factor).
    pub mean_deff: f64,
}

/// Fits a survey-weighted generalized linear model (`svyglm`).
pub fn svyglm(
    design: DesignRef<'_>,
    y: &[f64],
    x: &[f64],
    n_obs: usize,
    p: usize,
    coef_names: &[String],
    opts: &SvyGlmOptions,
) -> Result<SvyGlmFit> {
    if n_obs == 0 || p == 0 {
        return Err(SurveyError::EmptyData(
            "svyglm requires non-empty observations and >= 1 predictor".to_string(),
        ));
    }
    if y.len() != n_obs || x.len() != n_obs * p || coef_names.len() != p {
        return Err(SurveyError::DimensionMismatch(
            "y, x, or coef_names dimensions do not match (n_obs, p)".to_string(),
        ));
    }
    if !opts.level.is_finite() || opts.level <= 0.0 || opts.level >= 1.0 {
        return Err(SurveyError::InvalidSpec(format!(
            "confidence level must lie in (0, 1), got {}",
            opts.level
        )));
    }
    let link = opts.link.unwrap_or_else(|| opts.family.default_link());
    validate_family_link(opts.family, link)?;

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
    let n_active = active_mask.iter().filter(|&&b| b).count();
    if n_active <= p {
        return Err(SurveyError::EmptyData(format!(
            "active domain size ({n_active}) must exceed number of parameters ({p})"
        )));
    }

    // Validate response values on active rows
    for i in 0..n {
        if !active_mask[i] {
            continue;
        }
        let yi = y[i];
        if !yi.is_finite() {
            return Err(SurveyError::NumericalFailure(format!(
                "non-finite response y[{i}]"
            )));
        }
        match opts.family {
            GlmFamily::Binomial | GlmFamily::Quasibinomial => {
                if !(0.0..=1.0).contains(&yi) {
                    return Err(SurveyError::InvalidSpec(format!(
                        "binomial response y[{i}]={yi} must lie in [0, 1]"
                    )));
                }
            }
            GlmFamily::Poisson | GlmFamily::Quasipoisson => {
                if yi < 0.0 {
                    return Err(SurveyError::InvalidSpec(format!(
                        "poisson response y[{i}]={yi} must be >= 0"
                    )));
                }
            }
            GlmFamily::Gamma => {
                if yi <= 0.0 {
                    return Err(SurveyError::InvalidSpec(format!(
                        "gamma response y[{i}]={yi} must be > 0"
                    )));
                }
            }
            GlmFamily::Gaussian => {}
        }
        for j in 0..p {
            if !x[i * p + j].is_finite() {
                return Err(SurveyError::NumericalFailure(format!(
                    "non-finite covariate x[{i}, {j}]"
                )));
            }
        }
    }

    // Normalize weights on active domain to sum = n_active for well-scaled working deviance/IRLS
    let mut sum_w_act = 0.0;
    for i in 0..n {
        if active_mask[i] {
            sum_w_act += weights[i];
        }
    }
    if sum_w_act <= 0.0 {
        return Err(SurveyError::EmptyData(
            "active domain total weight must be positive".to_string(),
        ));
    }
    let scale_norm = (n_active as f64) / sum_w_act;
    let norm_weights: Vec<f64> = (0..n)
        .map(|i| {
            if active_mask[i] {
                weights[i] * scale_norm
            } else {
                0.0
            }
        })
        .collect();

    let fit_res = fit_weighted_irls(
        y,
        x,
        n,
        p,
        &norm_weights,
        &active_mask,
        opts.family,
        link,
        opts.max_iter,
        opts.tol,
        None,
    )?;

    // Null deviance (intercept-only weighted mean)
    let mut y_bar = 0.0;
    for i in 0..n {
        if active_mask[i] {
            y_bar += norm_weights[i] * y[i];
        }
    }
    y_bar /= n_active as f64;
    let mut null_deviance = 0.0;
    for i in 0..n {
        if active_mask[i] {
            null_deviance += norm_weights[i] * unit_deviance(opts.family, y[i], y_bar);
        }
    }

    let xtwx = xt_w_x(x, n, p, &fit_res.irls_weights)?;
    let naive_cov_unscaled = lu_inverse(&xtwx, p)?;

    let vcov = match design {
        DesignRef::Taylor(d) => {
            // Influence vector per row:
            // u_i = H^-1 * (w_i * x_i * (y_i - mu_i) / (V(mu_i) * g'(mu_i)))
            // Note: because weights[i] and H both scale identically if unnormalized or normalized,
            // using norm_weights[i] in both `naive_cov_unscaled` and score gives exact scale invariance!
            let mut scores = vec![0.0; n * p];
            for i in 0..n {
                if !active_mask[i] {
                    continue;
                }
                let mu = fit_res.mu[i];
                let v_mu = variance_fn(opts.family, mu);
                let gp = link_deriv(link, mu);
                let factor = norm_weights[i] * (y[i] - mu) / (v_mu * gp);
                let x_row = &x[i * p..(i + 1) * p];
                let s_row = &mut scores[i * p..(i + 1) * p];
                for j in 0..p {
                    s_row[j] = factor * x_row[j];
                }
            }
            let meat = d.taylor_variance(&scores, p)?;
            sandwich_aba_t(&naive_cov_unscaled, p, p, &meat)?
        }
        DesignRef::Replicate(rep, threads) => rep.variance_with(&fit_res.beta, threads, |rw| {
            let mut sw = 0.0;
            for i in 0..n {
                if active_mask[i] {
                    sw += rw[i];
                }
            }
            if sw <= 0.0 {
                return Err(SurveyError::EmptyData(
                    "zero domain weight in replicate svyglm".to_string(),
                ));
            }
            let r_fit = fit_weighted_irls(
                y,
                x,
                n,
                p,
                rw,
                &active_mask,
                opts.family,
                link,
                opts.max_iter,
                opts.tol,
                Some(&fit_res.beta),
            )?;
            Ok(r_fit.beta)
        })?,
    };

    let df_residual = n_active - p;
    let mut pearson_chi2 = 0.0;
    for i in 0..n {
        if active_mask[i] {
            let mu = fit_res.mu[i];
            let v_mu = variance_fn(opts.family, mu);
            let diff = y[i] - mu;
            pearson_chi2 += norm_weights[i] * (diff * diff) / v_mu;
        }
    }
    let dispersion = (pearson_chi2 / (df_residual as f64)).max(1e-12);

    let t_crit = t_ppf(0.5 + 0.5 * opts.level, degf as f64)?;
    let mut std_errors = Vec::with_capacity(p);
    let mut t_values = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut ci_low = Vec::with_capacity(p);
    let mut ci_high = Vec::with_capacity(p);

    for j in 0..p {
        let se = vcov[j * p + j].max(0.0).sqrt();
        let b = fit_res.beta[j];
        let t_stat = if se > 0.0 { b / se } else { 0.0 };
        let p_val = f_sf(t_stat * t_stat, 1.0, degf as f64);
        std_errors.push(se);
        t_values.push(t_stat);
        p_values.push(p_val);
        ci_low.push(b - t_crit * se);
        ci_high.push(b + t_crit * se);
    }

    Ok(SvyGlmFit {
        family: opts.family,
        link,
        coef_names: coef_names.to_vec(),
        coefficients: fit_res.beta,
        std_errors,
        vcov,
        naive_cov_unscaled,
        t_values,
        p_values,
        ci_low,
        ci_high,
        dispersion,
        deviance: fit_res.deviance,
        null_deviance,
        degf,
        df_residual,
        n_active,
        iterations: fit_res.iterations,
        x_active_subset_info: fit_res.irls_weights,
        norm_weights,
        y_data: y.to_vec(),
        x_full: x.to_vec(),
        active_mask,
    })
}

/// Runs a Rao-Scott Wald test or Rao-Scott Working Likelihood Ratio Test (`reg_term_test`)
/// on a subset of coefficient indices `term_indices`.
pub fn reg_term_test(
    fit: &SvyGlmFit,
    term_indices: &[usize],
    use_working_lrt: bool,
) -> Result<RegTermTestResult> {
    let p = fit.coefficients.len();
    if term_indices.is_empty() {
        return Err(SurveyError::InvalidSpec(
            "reg_term_test requires at least 1 coefficient index".to_string(),
        ));
    }
    let mut seen = vec![false; p];
    for &idx in term_indices {
        if idx >= p {
            return Err(SurveyError::InvalidSpec(format!(
                "term index {idx} out of range (p={p})"
            )));
        }
        if seen[idx] {
            return Err(SurveyError::InvalidSpec(format!(
                "duplicate term index {idx}"
            )));
        }
        seen[idx] = true;
    }

    let q = term_indices.len();
    let mut beta_s = Vec::with_capacity(q);
    let mut v_ss = vec![0.0; q * q];
    let mut cov_unscaled_ss = vec![0.0; q * q];
    for (a, &ia) in term_indices.iter().enumerate() {
        beta_s.push(fit.coefficients[ia]);
        for (b, &ib) in term_indices.iter().enumerate() {
            v_ss[a * q + b] = fit.vcov[ia * p + ib];
            cov_unscaled_ss[a * q + b] = fit.naive_cov_unscaled[ia * p + ib];
        }
    }

    if !use_working_lrt {
        // Rao-Scott / Design-based Wald test: W = beta_S^T V_SS^-1 beta_S
        let (v_pinv, rank) = sym_pinv(&v_ss, q, 1e-11)?;
        if rank == 0 {
            return Err(SurveyError::NumericalFailure(
                "zero-rank covariance submatrix in Wald test".to_string(),
            ));
        }
        let mut w_stat = 0.0;
        for a in 0..q {
            for b in 0..q {
                w_stat += beta_s[a] * v_pinv[a * q + b] * beta_s[b];
            }
        }
        w_stat = w_stat.max(0.0);
        let f_stat = w_stat / (rank as f64);
        let p_f = f_sf(f_stat, rank as f64, fit.degf as f64);
        let p_chi2 = chi2_sf(w_stat, rank as f64);
        return Ok(RegTermTestResult {
            method: "Wald".to_string(),
            term_indices: term_indices.to_vec(),
            f_statistic: f_stat,
            chi2_statistic: w_stat,
            df_num: rank as f64,
            df_den: fit.degf,
            p_value: p_f,
            p_value_chi2: p_chi2,
            eigenvalues: Vec::new(),
            mean_deff: 1.0,
        });
    }

    // Rao-Scott Working LRT (Lumley & Scott 2014):
    // Refit reduced model dropping `term_indices` to obtain exact working deviance difference dD.
    let keep_indices: Vec<usize> = (0..p).filter(|idx| !seen[*idx]).collect();
    let n = fit.y_data.len();
    let null_dev_reduced = if keep_indices.is_empty() {
        // Reduced model has zero covariates -> deviance at fixed intercept eta=0 -> mu0 = g^-1(0)
        let mu0 = link_inv(fit.link, 0.0);
        let mut dev0 = 0.0;
        for i in 0..n {
            if fit.active_mask[i] {
                dev0 += fit.norm_weights[i] * unit_deviance(fit.family, fit.y_data[i], mu0);
            }
        }
        dev0
    } else {
        let p_red = keep_indices.len();
        let mut x_red = vec![0.0; n * p_red];
        for i in 0..n {
            for (col_new, &col_old) in keep_indices.iter().enumerate() {
                x_red[i * p_red + col_new] = fit.x_full[i * p + col_old];
            }
        }
        let red_fit = fit_weighted_irls(
            &fit.y_data,
            &x_red,
            n,
            p_red,
            &fit.norm_weights,
            &fit.active_mask,
            fit.family,
            fit.link,
            100,
            1e-10,
            None,
        )?;
        red_fit.deviance
    };

    let delta_dev = (null_dev_reduced - fit.deviance).max(0.0);
    // Use nominal dispersion 1 for Binomial/Poisson, and estimated dispersion for Gaussian/Quasi/Gamma
    let phi = match fit.family {
        GlmFamily::Binomial | GlmFamily::Poisson => 1.0,
        GlmFamily::Gaussian
        | GlmFamily::Quasibinomial
        | GlmFamily::Quasipoisson
        | GlmFamily::Gamma => fit.dispersion,
    };

    // Effective working model information submatrix: H_{SS|1} = (cov_unscaled_SS * phi)^-1
    // Wait: V_SS is survey covariance, and model covariance under SRS is phi * cov_unscaled_SS!
    // Generalized design-effect matrix M = (phi * cov_unscaled_SS)^-1 V_SS.
    let mut model_cov_ss = vec![0.0; q * q];
    for i in 0..(q * q) {
        model_cov_ss[i] = cov_unscaled_ss[i] * phi;
    }
    let evals = generalized_eigen_spd(&model_cov_ss, &v_ss, q)?;
    let _ = &fit.x_active_subset_info;

    let sum_lam: f64 = evals.iter().map(|&v| v.max(0.0)).sum();
    let sum_lam2: f64 = evals.iter().map(|&v| v.max(0.0).powi(2)).sum();
    if sum_lam <= 1e-15 || sum_lam2 <= 1e-24 {
        return Err(SurveyError::NumericalFailure(
            "degenerate generalized eigenvalues in Rao-Scott LRT".to_string(),
        ));
    }

    let mean_deff = sum_lam / (q as f64);
    let dev_scaled = delta_dev / phi;
    // First-order Rao-Scott chi2: (delta_dev / phi) / mean_deff
    let chi2_rs1 = dev_scaled / mean_deff;
    // Second-order Satterthwaite F approximation (Lumley & Scott 2014):
    // F = (delta_dev / phi) / sum(lambda) ~ F(d_eff, degf) where d_eff = (sum lambda)^2 / sum(lambda^2)
    let d_eff = (sum_lam * sum_lam) / sum_lam2;
    let f_rs2 = dev_scaled / sum_lam;
    let p_f = f_sf(f_rs2, d_eff, fit.degf as f64);
    let p_chi2 = chi2_sf(chi2_rs1 * (d_eff / (q as f64)), d_eff);

    Ok(RegTermTestResult {
        method: "WorkingLRT".to_string(),
        term_indices: term_indices.to_vec(),
        f_statistic: f_rs2,
        chi2_statistic: chi2_rs1,
        df_num: d_eff,
        df_den: fit.degf,
        p_value: p_f,
        p_value_chi2: p_chi2,
        eigenvalues: evals,
        mean_deff,
    })
}

struct IrlsOutput {
    beta: Vec<f64>,
    mu: Vec<f64>,
    irls_weights: Vec<f64>,
    deviance: f64,
    iterations: usize,
}

#[allow(clippy::too_many_arguments)]
fn fit_weighted_irls(
    y: &[f64],
    x: &[f64],
    n: usize,
    p: usize,
    w: &[f64],
    active_mask: &[bool],
    family: GlmFamily,
    link: GlmLink,
    max_iter: usize,
    tol: f64,
    beta_init: Option<&[f64]>,
) -> Result<IrlsOutput> {
    let all_active = active_mask.iter().all(|&b| b);
    let mut mu = vec![0.0; n];
    let mut eta = vec![0.0; n];
    let mut beta = vec![0.0; p];
    let mut prev_dev = f64::INFINITY;

    if let Some(b0) = beta_init {
        beta.copy_from_slice(b0);
        let mut d0 = 0.0;
        for i in 0..n {
            if !all_active && !active_mask[i] {
                continue;
            }
            let row = &x[i * p..(i + 1) * p];
            let mut et = 0.0;
            for j in 0..p {
                et += row[j] * beta[j];
            }
            let m = clamp_mu(family, link, link_inv(link, et));
            eta[i] = et;
            mu[i] = m;
            if w[i] > 0.0 {
                d0 += w[i] * unit_deviance(family, y[i], m);
            }
        }
        prev_dev = d0;
    } else {
        let mut sum_w = 0.0;
        let mut sum_wy = 0.0;
        for i in 0..n {
            if all_active || active_mask[i] {
                sum_w += w[i];
                sum_wy += w[i] * y[i];
            }
        }
        let y_mean = (sum_wy / sum_w.max(1e-30)).clamp(
            if matches!(
                family,
                GlmFamily::Binomial
                    | GlmFamily::Quasibinomial
                    | GlmFamily::Poisson
                    | GlmFamily::Quasipoisson
                    | GlmFamily::Gamma
            ) {
                1e-4
            } else {
                -1e30
            },
            if matches!(family, GlmFamily::Binomial | GlmFamily::Quasibinomial) {
                1.0 - 1e-4
            } else {
                1e30
            },
        );
        for i in 0..n {
            if !all_active && !active_mask[i] {
                continue;
            }
            let m0 = match family {
                GlmFamily::Gaussian => y[i],
                GlmFamily::Binomial | GlmFamily::Quasibinomial => 0.5 * (y[i] + 0.5),
                GlmFamily::Poisson | GlmFamily::Quasipoisson => (y[i] + 0.1).max(y_mean),
                GlmFamily::Gamma => y[i].max(1e-4),
            };
            mu[i] = clamp_mu(family, link, m0);
            eta[i] = link_fn(link, mu[i])?;
        }
    }

    let mut irls_w = vec![0.0; n];
    let mut cand_beta = vec![0.0; p];
    let mut cand_eta = vec![0.0; n];
    let mut cand_mu = vec![0.0; n];
    let mut xtwx = vec![0.0; p * p];
    let mut xtwz = vec![0.0; p];
    let mut dev = prev_dev;
    let mut iters = 0usize;
    let is_canonical_logit =
        matches!(family, GlmFamily::Binomial | GlmFamily::Quasibinomial) && link == GlmLink::Logit;

    for it in 1..=max_iter {
        xtwx.fill(0.0);
        xtwz.fill(0.0);
        if is_canonical_logit {
            for i in 0..n {
                if (!all_active && !active_mask[i]) || w[i] == 0.0 {
                    irls_w[i] = 0.0;
                    continue;
                }
                let mui = mu[i];
                let v_mu = (mui * (1.0 - mui)).max(1e-12);
                let wi = w[i] * v_mu;
                let wz = wi * eta[i] + w[i] * (y[i] - mui);
                irls_w[i] = wi;
                let row = &x[i * p..(i + 1) * p];
                for a in 0..p {
                    xtwz[a] += row[a] * wz;
                    let wa = wi * row[a];
                    for b in a..p {
                        xtwx[a * p + b] += wa * row[b];
                    }
                }
            }
        } else {
            for i in 0..n {
                if (!all_active && !active_mask[i]) || w[i] == 0.0 {
                    irls_w[i] = 0.0;
                    continue;
                }
                let mui = mu[i];
                let v_mu = variance_fn(family, mui).max(1e-12);
                let gp = link_deriv(link, mui);
                let wi = w[i] / (v_mu * gp * gp).max(1e-14);
                let zi = eta[i] + (y[i] - mui) * gp;
                irls_w[i] = wi;
                let row = &x[i * p..(i + 1) * p];
                let wz = wi * zi;
                for a in 0..p {
                    xtwz[a] += row[a] * wz;
                    let wa = wi * row[a];
                    for b in a..p {
                        xtwx[a * p + b] += wa * row[b];
                    }
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                xtwx[a * p + b] = xtwx[b * p + a];
            }
        }

        let beta_new = lu_solve(&xtwx, p, &xtwz)?;

        // Quick parameter-convergence check before step-halving when warm-started
        let mut max_db_full = 0.0f64;
        for j in 0..p {
            let denom = beta[j].abs().max(1.0);
            max_db_full = max_db_full.max((beta_new[j] - beta[j]).abs() / denom);
        }

        let mut step_alpha = 1.0;
        let mut accepted = false;
        while step_alpha >= 1e-4 {
            for j in 0..p {
                cand_beta[j] = beta[j] + step_alpha * (beta_new[j] - beta[j]);
            }
            let mut cand_dev = 0.0;
            let mut ok = true;
            if is_canonical_logit {
                for i in 0..n {
                    if !all_active && !active_mask[i] {
                        continue;
                    }
                    let row = &x[i * p..(i + 1) * p];
                    let mut et = 0.0;
                    for j in 0..p {
                        et += row[j] * cand_beta[j];
                    }
                    if !et.is_finite() {
                        ok = false;
                        break;
                    }
                    let ec = et.clamp(-30.0, 30.0);
                    let m = (1.0 / (1.0 + (-ec).exp())).clamp(1e-12, 1.0 - 1e-12);
                    cand_eta[i] = et;
                    cand_mu[i] = m;
                    if w[i] > 0.0 {
                        // Exact fast logistic deviance: 2*(log1p(exp(-|eta|)) + max(eta,0) - y*eta) for binary y,
                        // or general unit_deviance when fractional y in (0, 1).
                        let yi = y[i];
                        if yi == 0.0 || yi == 1.0 {
                            let log1p_exp = (-ec.abs()).exp().ln_1p() + ec.max(0.0);
                            cand_dev += 2.0 * w[i] * (log1p_exp - yi * ec);
                        } else {
                            cand_dev += w[i] * unit_deviance(family, yi, m);
                        }
                    }
                }
            } else {
                for i in 0..n {
                    if !all_active && !active_mask[i] {
                        continue;
                    }
                    let row = &x[i * p..(i + 1) * p];
                    let mut et = 0.0;
                    for j in 0..p {
                        et += row[j] * cand_beta[j];
                    }
                    if !et.is_finite() {
                        ok = false;
                        break;
                    }
                    let m = clamp_mu(family, link, link_inv(link, et));
                    if !m.is_finite() {
                        ok = false;
                        break;
                    }
                    cand_eta[i] = et;
                    cand_mu[i] = m;
                    if w[i] > 0.0 {
                        cand_dev += w[i] * unit_deviance(family, y[i], m);
                    }
                }
            }

            if ok
                && ((it == 1 && beta_init.is_none())
                    || cand_dev <= prev_dev + 1e-9 * prev_dev.abs().max(1.0))
            {
                let mut max_db = 0.0f64;
                for j in 0..p {
                    let denom = beta[j].abs().max(1.0);
                    max_db = max_db.max((cand_beta[j] - beta[j]).abs() / denom);
                }
                beta.copy_from_slice(&cand_beta);
                std::mem::swap(&mut eta, &mut cand_eta);
                std::mem::swap(&mut mu, &mut cand_mu);
                dev = cand_dev;
                accepted = true;
                iters = it;
                if (it > 1 || beta_init.is_some())
                    && (prev_dev - dev).abs() / (dev.abs().max(1.0)) < tol
                    && max_db < tol
                {
                    for i in 0..n {
                        if (!all_active && !active_mask[i]) || w[i] == 0.0 {
                            irls_w[i] = 0.0;
                            continue;
                        }
                        let v_mu = variance_fn(family, mu[i]).max(1e-12);
                        let gp = link_deriv(link, mu[i]);
                        irls_w[i] = w[i] / (v_mu * gp * gp).max(1e-14);
                    }
                    return Ok(IrlsOutput {
                        beta,
                        mu,
                        irls_weights: irls_w,
                        deviance: dev,
                        iterations: iters,
                    });
                }
                prev_dev = dev;
                break;
            }
            step_alpha *= 0.5;
        }
        if !accepted {
            if max_db_full < tol {
                break;
            }
            break;
        }
        if matches!(family, GlmFamily::Gaussian) && link == GlmLink::Identity {
            for i in 0..n {
                if all_active || active_mask[i] {
                    irls_w[i] = w[i];
                }
            }
            return Ok(IrlsOutput {
                beta,
                mu,
                irls_weights: irls_w,
                deviance: dev,
                iterations: iters,
            });
        }
    }

    for i in 0..n {
        if (!all_active && !active_mask[i]) || w[i] == 0.0 {
            irls_w[i] = 0.0;
            continue;
        }
        let v_mu = variance_fn(family, mu[i]).max(1e-12);
        let gp = link_deriv(link, mu[i]);
        irls_w[i] = w[i] / (v_mu * gp * gp).max(1e-14);
    }

    Ok(IrlsOutput {
        beta,
        mu,
        irls_weights: irls_w,
        deviance: dev,
        iterations: iters,
    })
}

fn validate_family_link(family: GlmFamily, link: GlmLink) -> Result<()> {
    let ok = match family {
        GlmFamily::Gaussian => matches!(link, GlmLink::Identity | GlmLink::Log | GlmLink::Inverse),
        GlmFamily::Binomial | GlmFamily::Quasibinomial => {
            matches!(
                link,
                GlmLink::Logit | GlmLink::Probit | GlmLink::CLogLog | GlmLink::Log
            )
        }
        GlmFamily::Poisson | GlmFamily::Quasipoisson => {
            matches!(link, GlmLink::Log | GlmLink::Identity | GlmLink::Sqrt)
        }
        GlmFamily::Gamma => matches!(link, GlmLink::Inverse | GlmLink::Log | GlmLink::Identity),
    };
    if !ok {
        return Err(SurveyError::InvalidSpec(format!(
            "unsupported link '{}' for family '{}'",
            link.as_str(),
            family.as_str()
        )));
    }
    Ok(())
}

fn clamp_mu(family: GlmFamily, link: GlmLink, mu: f64) -> f64 {
    match family {
        GlmFamily::Binomial | GlmFamily::Quasibinomial => mu.clamp(1e-12, 1.0 - 1e-12),
        GlmFamily::Poisson | GlmFamily::Quasipoisson | GlmFamily::Gamma => mu.max(1e-12),
        GlmFamily::Gaussian => match link {
            GlmLink::Log => mu.max(1e-12),
            GlmLink::Inverse => {
                if mu.abs() < 1e-12 {
                    1e-12
                } else {
                    mu
                }
            }
            _ => mu,
        },
    }
}

fn variance_fn(family: GlmFamily, mu: f64) -> f64 {
    match family {
        GlmFamily::Gaussian => 1.0,
        GlmFamily::Binomial | GlmFamily::Quasibinomial => (mu * (1.0 - mu)).max(1e-12),
        GlmFamily::Poisson | GlmFamily::Quasipoisson => mu.max(1e-12),
        GlmFamily::Gamma => (mu * mu).max(1e-18),
    }
}

fn unit_deviance(family: GlmFamily, y: f64, mu: f64) -> f64 {
    match family {
        GlmFamily::Gaussian => {
            let d = y - mu;
            d * d
        }
        GlmFamily::Binomial | GlmFamily::Quasibinomial => {
            let m = mu.clamp(1e-15, 1.0 - 1e-15);
            let t1 = if y > 0.0 { y * (y / m).ln() } else { 0.0 };
            let t2 = if y < 1.0 {
                (1.0 - y) * ((1.0 - y) / (1.0 - m)).ln()
            } else {
                0.0
            };
            2.0 * (t1 + t2)
        }
        GlmFamily::Poisson | GlmFamily::Quasipoisson => {
            let m = mu.max(1e-15);
            let t1 = if y > 0.0 { y * (y / m).ln() } else { 0.0 };
            2.0 * (t1 - (y - m))
        }
        GlmFamily::Gamma => {
            let m = mu.max(1e-15);
            2.0 * (-(y / m).ln() + (y - m) / m)
        }
    }
}

fn link_fn(link: GlmLink, mu: f64) -> Result<f64> {
    match link {
        GlmLink::Identity => Ok(mu),
        GlmLink::Log => Ok(mu.max(1e-15).ln()),
        GlmLink::Inverse => Ok(1.0 / mu),
        GlmLink::Logit => {
            let m = mu.clamp(1e-15, 1.0 - 1e-15);
            Ok((m / (1.0 - m)).ln())
        }
        GlmLink::Probit => norm_ppf(mu.clamp(1e-15, 1.0 - 1e-15)),
        GlmLink::CLogLog => {
            let m = mu.clamp(1e-15, 1.0 - 1e-15);
            Ok((-(1.0 - m).ln()).ln())
        }
        GlmLink::Sqrt => Ok(mu.max(1e-15).sqrt()),
    }
}

fn link_inv(link: GlmLink, eta: f64) -> f64 {
    match link {
        GlmLink::Identity => eta,
        GlmLink::Log => eta.clamp(-30.0, 30.0).exp(),
        GlmLink::Inverse => {
            if eta.abs() < 1e-12 {
                1e12
            } else {
                1.0 / eta
            }
        }
        GlmLink::Logit => {
            let ec = eta.clamp(-30.0, 30.0);
            1.0 / (1.0 + (-ec).exp())
        }
        GlmLink::Probit => norm_cdf(eta).clamp(1e-15, 1.0 - 1e-15),
        GlmLink::CLogLog => {
            let ec = eta.clamp(-30.0, 10.0);
            (1.0 - (-ec.exp()).exp()).clamp(1e-15, 1.0 - 1e-15)
        }
        GlmLink::Sqrt => {
            let s = eta.max(1e-8);
            s * s
        }
    }
}

/// Derivative `d(eta)/d(mu) = g'(mu)`.
fn link_deriv(link: GlmLink, mu: f64) -> f64 {
    match link {
        GlmLink::Identity => 1.0,
        GlmLink::Log => 1.0 / mu.max(1e-15),
        GlmLink::Inverse => -1.0 / (mu * mu),
        GlmLink::Logit => {
            let m = mu.clamp(1e-15, 1.0 - 1e-15);
            1.0 / (m * (1.0 - m))
        }
        GlmLink::Probit => {
            let z = norm_ppf(mu.clamp(1e-15, 1.0 - 1e-15)).unwrap_or(0.0);
            1.0 / norm_pdf(z).max(1e-30)
        }
        GlmLink::CLogLog => {
            let m = mu.clamp(1e-15, 1.0 - 1e-15);
            let om = (1.0 - m).max(1e-15);
            -1.0 / (om * om.ln())
        }
        GlmLink::Sqrt => 0.5 / mu.max(1e-15).sqrt(),
    }
}

/// Helper to build a [`DesignRef`] from a Taylor [`SurveyDesign`] (used in tests/callers).
pub fn as_taylor_ref(d: &SurveyDesign) -> DesignRef<'_> {
    DesignRef::Taylor(d)
}

/// Helper to build a [`DesignRef`] from a [`ReplicateDesign`].
pub fn as_rep_ref(r: &ReplicateDesign, threads: Option<usize>) -> DesignRef<'_> {
    DesignRef::Replicate(r, threads)
}
