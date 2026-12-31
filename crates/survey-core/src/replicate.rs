//! Streaming replicate-weight generator and parallel replicate variance engine
//! (BRR, Fay's BRR, JK1, JKn, and Rao-Wu-Yue-Beaumont rescaled bootstrap).

use crate::design::SurveyDesign;
use crate::error::{Result, SurveyError};
use crate::math::{hadamard_matrix, SplitMix64, Xoshiro256PlusPlus};
use std::collections::BTreeMap;

/// Replicate-weight generation method.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReplicateMethod {
    /// Balanced Repeated Replication (Hadamard matrix).
    Brr,
    /// Fay's modified BRR with perturbation parameter `rho in [0, 1)`.
    FayBrr {
        /// Fay's rho parameter (`0.0 <= rho < 1.0`; `rho = 0.0` equals standard BRR).
        rho: f64,
    },
    /// Unstratified delete-1 Jackknife (`JK1`).
    Jk1,
    /// Stratified delete-1 Jackknife (`JKn`) with optional stratum FPC.
    Jkn,
    /// Rao-Wu-Yue-Beaumont rescaled bootstrap (`m_h = n_h - 1`, exact non-negative weights + FPC).
    Bootstrap {
        /// Number of bootstrap replicates (`R >= 2`).
        replicates: usize,
        /// Deterministic 64-bit PRNG seed.
        seed: u64,
    },
}

#[derive(Debug, Clone)]
struct BootstrapStage {
    ids: Vec<usize>,
    groups: Vec<(Vec<usize>, f64)>,
    units: usize,
}

impl BootstrapStage {
    fn compile(d: &SurveyDesign) -> Result<Vec<Self>> {
        let mut prior = vec![1.; d.len()];
        let mut stages = Vec::new();
        for stage in 0..d.stages().len() {
            if prior.iter().all(|&p| p == 0.) {
                break;
            }
            let (h, ids, f, units) = d.stage_indices(stage);
            let mut groups = vec![(Vec::new(), 0.); f.len()];
            let mut seen = vec![false; units];
            for (i, &id) in ids.iter().enumerate() {
                let sid = h[i];
                if !seen[id] {
                    seen[id] = true;
                    groups[sid].0.push(id);
                    // Beaumont-Emond correction for the product of all prior
                    // conditional sampling fractions (svrep make_rwyb_bootstrap_weights).
                    groups[sid].1 = ((1. - f[sid]) * prior[i] / (2. - prior[i])).sqrt();
                }
                prior[i] *= f[sid];
            }
            for (sid, (members, root)) in groups.iter().enumerate() {
                if members.len() == 1 && *root > 0. {
                    return Err(SurveyError::InvalidDesign(format!(
                        "bootstrap singleton in stage {}, stratum {sid}",
                        stage + 1
                    )));
                }
            }
            stages.push(Self {
                ids: ids.to_vec(),
                groups,
                units,
            });
        }
        Ok(stages)
    }

    fn apply(&self, rng: &mut Xoshiro256PlusPlus, buf: &mut Vec<f64>, dst: &mut [f64]) {
        buf.resize(self.units, 0.);
        for (members, root) in &self.groups {
            let n = members.len();
            for &id in members {
                buf[id] = 1. - root;
            }
            if *root == 0. {
                continue;
            }
            let step = root * n as f64 / (n - 1) as f64;
            for _ in 1..n {
                buf[members[rng.gen_range(n)]] += step;
            }
        }
        for (v, &id) in dst.iter_mut().zip(&self.ids) {
            *v *= buf[id];
        }
    }
}

#[derive(Debug, Clone)]
enum ReplicateStorage {
    Bootstrap {
        stages: Vec<BootstrapStage>,
        seeds: Vec<u64>,
    },
    Jackknife {
        obs_to_psu: Vec<usize>,
        group: Vec<usize>,
        sizes: Vec<usize>,
        deleted: Vec<usize>,
    },
    PsuMultipliers {
        obs_to_psu: Vec<usize>,
        n_psu: usize,
        psu_mults: Vec<f64>,
    },
    /// Explicit user-supplied replicate weights stored column-major (`R` columns of length `n`).
    ExplicitColumns {
        /// Replicate weight columns (`rep_cols[r][i]`).
        rep_cols: Vec<Vec<f64>>,
    },
}

/// Replicate-weight survey design (`svrepdesign` / `as.svrepdesign` equivalent).
#[derive(Debug, Clone)]
pub struct ReplicateDesign {
    /// Base observation weights (`length = n`).
    weights: Vec<f64>,
    /// Number of replicates `R`.
    n_reps: usize,
    /// Overall variance scaling factor (`scale`).
    scale: f64,
    /// Per-replicate scaling multipliers (`rscales`, length `R`).
    rscales: Vec<f64>,
    /// If `true`, center deviations around full-sample estimate (`mse = true`);
    /// if `false`, center around mean of replicates.
    mse: bool,
    /// Effective degrees of freedom.
    degf: usize,
    /// Optional subpopulation domain mask (`None` = all observations).
    domain: Option<Vec<bool>>,
    /// Compact replicate storage.
    storage: ReplicateStorage,
}

impl ReplicateDesign {
    /// Constructs a [`ReplicateDesign`] from an existing [`SurveyDesign`] using the chosen method.
    pub fn from_design(design: &SurveyDesign, method: ReplicateMethod, mse: bool) -> Result<Self> {
        let n = design.len();
        let weights = design.weights().to_vec();
        let s1_strata = design.stage1_strata_ids();
        let s1_clusters = design.stage1_cluster_ids();
        let s1_fpc = design.stage1_fpc();

        // Compiled cluster IDs already encode nesting, in encounter order.
        let n_psu = design.n_psus_stage1();
        let obs_to_psu = s1_clusters.to_vec();
        let mut strata_psus: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut seen = vec![false; n_psu];
        for i in 0..n {
            let id = obs_to_psu[i];
            if !seen[id] {
                seen[id] = true;
                strata_psus.entry(s1_strata[i]).or_default().push(id);
            }
        }
        match method {
            ReplicateMethod::Brr | ReplicateMethod::FayBrr { .. } => {
                let rho = match method {
                    ReplicateMethod::FayBrr { rho } => {
                        if !rho.is_finite() || !(0.0..1.0).contains(&rho) {
                            return Err(SurveyError::InvalidSpec(format!(
                                "Fay's BRR requires 0 <= rho < 1, got {rho}"
                            )));
                        }
                        rho
                    }
                    _ => 0.0,
                };
                if strata_psus.is_empty() {
                    return Err(SurveyError::InvalidDesign(
                        "BRR requires at least 1 stratum".to_string(),
                    ));
                }
                let mut pairs = Vec::with_capacity(strata_psus.len());
                for (&sid, psus) in &strata_psus {
                    if s1_fpc[sid] == 1. {
                        continue;
                    }
                    if psus.len() != 2 {
                        return Err(SurveyError::InvalidDesign(format!("BRR requires exactly two non-certainty PSUs per stratum, got {} in stratum {sid}",psus.len())));
                    }
                    pairs.push((psus[0], psus[1], (1. - s1_fpc[sid]).sqrt()));
                }
                if pairs.is_empty() {
                    return Err(SurveyError::InvalidDesign(
                        "all strata are certainty PSUs; cannot form BRR replicates".to_string(),
                    ));
                }
                let l_strata = pairs.len();
                let had = hadamard_matrix(l_strata + 1)?;
                let order = had.len();
                // Each stratum uses a distinct balanced column. Rows index replicates.
                let n_reps = order;
                let mut psu_mults = vec![1.0; n_reps * n_psu];
                let delta = 1.0 - rho;
                for r in 0..n_reps {
                    let rep_slice = &mut psu_mults[r * n_psu..(r + 1) * n_psu];
                    for (h_idx, &(a, b, root)) in pairs.iter().enumerate() {
                        let contrast = delta * root * had[r][h_idx + 1] as f64;
                        rep_slice[a] = 1. + contrast;
                        rep_slice[b] = 1. - contrast;
                    }
                }
                let scale = 1.0 / ((n_reps as f64) * delta * delta);
                let rscales = vec![1.0; n_reps];
                Ok(Self {
                    weights,
                    n_reps,
                    scale,
                    rscales,
                    mse,
                    degf: l_strata.max(1),
                    domain: design.domain().map(|d| d.to_vec()),
                    storage: ReplicateStorage::PsuMultipliers {
                        obs_to_psu,
                        n_psu,
                        psu_mults,
                    },
                })
            }
            ReplicateMethod::Jk1 | ReplicateMethod::Jkn => {
                let jk1 = matches!(method, ReplicateMethod::Jk1);
                let mut group = vec![0; n_psu];
                let mut sizes = Vec::new();
                let mut deleted = Vec::with_capacity(n_psu);
                let mut rscales = Vec::with_capacity(n_psu);
                let mut degf = 0;
                if jk1 {
                    if n_psu < 2 {
                        return Err(SurveyError::InvalidDesign("JK1 needs two PSUs".into()));
                    }
                    if strata_psus.len() > 1 && s1_fpc.iter().any(|&f| f > 0.) {
                        return Err(SurveyError::InvalidDesign(
                            "use JKn for stratified FPC".into(),
                        ));
                    }
                    sizes.push(n_psu);
                    deleted.extend(0..n_psu);
                    degf = n_psu - 1;
                    rscales.resize(n_psu, 1.);
                } else {
                    for (&sid, psus) in &strata_psus {
                        let m = psus.len();
                        let f = s1_fpc[sid];
                        sizes.push(m);
                        for &id in psus {
                            group[id] = sid;
                        }
                        if f == 1. {
                            continue;
                        }
                        if m < 2 {
                            return Err(SurveyError::InvalidDesign(format!(
                                "JKn needs two PSUs in non-certainty stratum {sid}"
                            )));
                        }
                        degf += m - 1;
                        deleted.extend_from_slice(psus);
                        rscales.resize(deleted.len(), (1. - f) * (m - 1) as f64 / m as f64);
                    }
                }
                let n_reps = deleted.len();
                if n_reps == 0 {
                    return Err(SurveyError::InvalidDesign("no non-certainty PSUs".into()));
                }
                let scale = if jk1 {
                    (1. - s1_fpc[0]) * (n_psu - 1) as f64 / n_psu as f64
                } else {
                    1.
                };
                Ok(Self {
                    weights,
                    n_reps,
                    scale,
                    rscales,
                    mse,
                    degf,
                    domain: design.domain().map(|d| d.to_vec()),
                    storage: ReplicateStorage::Jackknife {
                        obs_to_psu,
                        group,
                        sizes,
                        deleted,
                    },
                })
            }
            ReplicateMethod::Bootstrap { replicates, seed } => {
                if replicates < 2 {
                    return Err(SurveyError::InvalidSpec(
                        "bootstrap needs at least two replicates".into(),
                    ));
                }
                let stages = BootstrapStage::compile(design)?;
                let mut stream = SplitMix64::new(seed);
                let seeds = (0..replicates).map(|_| stream.next_u64()).collect();
                Ok(Self {
                    weights,
                    n_reps: replicates,
                    scale: 1. / (replicates - usize::from(!mse)) as f64,
                    rscales: vec![1.; replicates],
                    mse,
                    degf: design.degf().min(replicates - 1),
                    domain: design.domain().map(|m| m.to_vec()),
                    storage: ReplicateStorage::Bootstrap { stages, seeds },
                })
            }
        }
    }

    /// Constructs a [`ReplicateDesign`] from explicit user-supplied replicate weight columns (`rep_cols[r][i]`).
    pub fn from_explicit(
        weights: Vec<f64>,
        rep_cols: Vec<Vec<f64>>,
        scale: f64,
        rscales: Option<Vec<f64>>,
        mse: bool,
        degf: Option<usize>,
    ) -> Result<Self> {
        let n = weights.len();
        if n == 0 {
            return Err(SurveyError::EmptyData(
                "replicate design requires >= 1 observation".to_string(),
            ));
        }
        if rep_cols.is_empty() {
            return Err(SurveyError::InvalidDesign(
                "replicate design requires >= 1 replicate column".to_string(),
            ));
        }
        for (i, &w) in weights.iter().enumerate() {
            if !w.is_finite() || w <= 0.0 {
                return Err(SurveyError::InvalidDesign(format!(
                    "base weight at row {i} must be positive and finite, got {w}"
                )));
            }
        }
        let n_reps = rep_cols.len();
        for (r, col) in rep_cols.iter().enumerate() {
            if col.len() != n {
                return Err(SurveyError::DimensionMismatch(format!(
                    "replicate column {r} has length {} != n={n}",
                    col.len()
                )));
            }
            for (i, &v) in col.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(SurveyError::InvalidDesign(format!(
                        "replicate weight ({r}, {i}) must be finite and >= 0, got {v}"
                    )));
                }
            }
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(SurveyError::InvalidSpec(format!(
                "replicate scale must be positive and finite, got {scale}"
            )));
        }
        let rscales = match rscales {
            Some(rs) => {
                if rs.len() != n_reps {
                    return Err(SurveyError::DimensionMismatch(format!(
                        "rscales length {} != n_reps={n_reps}",
                        rs.len()
                    )));
                }
                if rs.iter().any(|v| !v.is_finite() || *v < 0.) {
                    return Err(SurveyError::InvalidSpec("invalid replicate scales".into()));
                }
                rs
            }
            None => vec![1.0; n_reps],
        };
        Ok(Self {
            weights,
            n_reps,
            scale,
            rscales,
            mse,
            degf: degf.unwrap_or(n_reps.max(1)),
            domain: None,
            storage: ReplicateStorage::ExplicitColumns { rep_cols },
        })
    }

    /// Returns a cloned replicate design restricted to a subpopulation domain mask.
    pub fn subpop(&self, mask: Vec<bool>) -> Result<Self> {
        let n = self.weights.len();
        if mask.len() != n {
            return Err(SurveyError::DimensionMismatch(format!(
                "subpop mask length {} != n={n}",
                mask.len()
            )));
        }
        let combined = match &self.domain {
            Some(prev) => prev.iter().zip(&mask).map(|(&a, &b)| a && b).collect(),
            None => mask,
        };
        if !combined.iter().any(|&b| b) {
            return Err(SurveyError::EmptyData(
                "subpopulation domain contains zero active observations".to_string(),
            ));
        }
        let mut out = self.clone();
        out.domain = Some(combined);
        Ok(out)
    }

    /// Base weights slice.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Number of observations.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Returns `true` if the design is empty.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Number of replicates `R`.
    pub fn n_reps(&self) -> usize {
        self.n_reps
    }

    /// Overall variance scaling factor `scale`.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Per-replicate scaling factors `rscales`.
    pub fn rscales(&self) -> &[f64] {
        &self.rscales
    }

    /// Whether MSE centering around the full-sample estimate is enabled.
    pub fn mse(&self) -> bool {
        self.mse
    }

    /// Degrees of freedom.
    pub fn degf(&self) -> usize {
        self.degf
    }

    /// Active domain mask (`None` = all observations).
    pub fn domain(&self) -> Option<&[bool]> {
        self.domain.as_deref()
    }

    /// Fills `dst` (length `n`) with replicate `r` weights without materializing other columns.
    pub fn fill_replicate_weights(&self, r: usize, dst: &mut [f64]) -> Result<()> {
        self.fill_with_scratch(r, dst, &mut Vec::new())
    }

    pub(crate) fn fill_with_scratch(
        &self,
        r: usize,
        dst: &mut [f64],
        scratch: &mut Vec<f64>,
    ) -> Result<()> {
        let n = self.weights.len();
        if r >= self.n_reps {
            return Err(SurveyError::InvalidSpec(format!(
                "replicate index {r} out of range (n_reps={})",
                self.n_reps
            )));
        }
        if dst.len() != n {
            return Err(SurveyError::DimensionMismatch(format!(
                "dst length {} != n={n}",
                dst.len()
            )));
        }
        match &self.storage {
            ReplicateStorage::Bootstrap { stages, seeds } => {
                let mut rng = Xoshiro256PlusPlus::from_seed(seeds[r]);
                dst.copy_from_slice(&self.weights);
                for stage in stages {
                    stage.apply(&mut rng, scratch, dst);
                }
            }
            ReplicateStorage::PsuMultipliers {
                obs_to_psu,
                n_psu,
                psu_mults,
            } => {
                let mult = &psu_mults[r * n_psu..(r + 1) * n_psu];
                for i in 0..n {
                    dst[i] = self.weights[i] * mult[obs_to_psu[i]];
                }
            }
            ReplicateStorage::Jackknife {
                obs_to_psu,
                group,
                sizes,
                deleted,
            } => {
                let id = deleted[r];
                let g = group[id];
                let m = sizes[g] as f64;
                for (i, &psu) in obs_to_psu.iter().enumerate() {
                    dst[i] = if psu == id {
                        0.
                    } else if group[psu] == g {
                        self.weights[i] * (m / (m - 1.))
                    } else {
                        self.weights[i]
                    };
                }
            }
            ReplicateStorage::ExplicitColumns { rep_cols } => {
                dst.copy_from_slice(&rep_cols[r]);
            }
        }
        Ok(())
    }

    /// Materializes a replicate design into explicit weight columns (used when calibrating replicates).
    pub fn to_explicit_columns(&self) -> Result<Vec<Vec<f64>>> {
        let n = self.weights.len();
        let mut scratch = Vec::new();
        let mut cols = Vec::with_capacity(self.n_reps);
        for r in 0..self.n_reps {
            let mut buf = vec![0.0; n];
            self.fill_with_scratch(r, &mut buf, &mut scratch)?;
            cols.push(buf);
        }
        Ok(cols)
    }

    /// Computes replicate-weight variance-covariance matrix (`p x p`) in parallel using
    /// `std::thread::scope`. `eval_fn(rep_weights)` evaluates the `p`-dimensional estimator
    /// on a single replicate weight vector of length `n`.
    pub fn variance_with<F>(
        &self,
        full_estimate: &[f64],
        threads: Option<usize>,
        eval_fn: F,
    ) -> Result<Vec<f64>>
    where
        F: Fn(&[f64]) -> Result<Vec<f64>> + Sync,
    {
        let p = full_estimate.len();
        if p == 0 {
            return Ok(Vec::new());
        }
        let n = self.weights.len();
        let r_total = self.n_reps;
        let max_threads = threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
        });
        let n_workers = max_threads.clamp(1, r_total);

        let rep_estimates: Vec<Vec<f64>> = if n_workers == 1 || r_total <= 2 {
            let mut wbuf = vec![0.0; n];
            let mut scratch = Vec::new();
            let mut out = Vec::with_capacity(r_total);
            for r in 0..r_total {
                self.fill_with_scratch(r, &mut wbuf, &mut scratch)?;
                let est = eval_fn(&wbuf)?;
                if est.len() != p {
                    return Err(SurveyError::DimensionMismatch(format!(
                        "replicate {r} returned {} params, expected {p}",
                        est.len()
                    )));
                }
                out.push(est);
            }
            out
        } else {
            let chunk_size = r_total.div_ceil(n_workers);
            let chunk_results: Vec<Result<Vec<Vec<f64>>>> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for w_idx in 0..n_workers {
                    let start = w_idx * chunk_size;
                    if start >= r_total {
                        break;
                    }
                    let end = (start + chunk_size).min(r_total);
                    let eval_ref = &eval_fn;
                    handles.push(scope.spawn(move || -> Result<Vec<Vec<f64>>> {
                        let mut wbuf = vec![0.0; n];
                        let mut scratch = Vec::new();
                        let mut local = Vec::with_capacity(end - start);
                        for r in start..end {
                            self.fill_with_scratch(r, &mut wbuf, &mut scratch)?;
                            let est = eval_ref(&wbuf)?;
                            if est.len() != p {
                                return Err(SurveyError::DimensionMismatch(format!(
                                    "replicate {r} returned {} params, expected {p}",
                                    est.len()
                                )));
                            }
                            local.push(est);
                        }
                        Ok(local)
                    }));
                }
                let mut collected = Vec::with_capacity(handles.len());
                for h in handles {
                    match h.join() {
                        Ok(res) => collected.push(res),
                        Err(_) => {
                            collected.push(Err(SurveyError::NumericalFailure(
                                "replicate worker thread aborted".to_string(),
                            )));
                        }
                    }
                }
                collected
            });
            let mut out = Vec::with_capacity(r_total);
            for res in chunk_results {
                out.extend(res?);
            }
            out
        };

        let center: Vec<f64> = if self.mse {
            full_estimate.to_vec()
        } else {
            let mut mean = vec![0.0; p];
            for est in &rep_estimates {
                for j in 0..p {
                    mean[j] += est[j];
                }
            }
            let inv_r = 1.0 / (r_total as f64);
            for m in &mut mean {
                *m *= inv_r;
            }
            mean
        };

        let mut vcov = vec![0.0; p * p];
        for (r, est) in rep_estimates.iter().enumerate() {
            let mult = self.scale * self.rscales[r];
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

    // Update the full total by (stratum total - m * deleted PSU total)/(m - 1).
    // Two passes over deletions suffice even with replicate-mean centering.
    pub(crate) fn jackknife_cov(
        &self,
        cols: &[&[f64]],
        full: &[f64],
        sw: f64,
        total: bool,
    ) -> Option<Result<Vec<f64>>> {
        let ReplicateStorage::Jackknife {
            obs_to_psu,
            group,
            sizes,
            deleted,
        } = &self.storage
        else {
            return None;
        };
        let p = cols.len();
        let width = p + 1;
        let mut psu = vec![0.; group.len() * width];
        let mut strata = vec![0.; sizes.len() * width];
        let mut occupied = 0;
        for (i, &id) in obs_to_psu.iter().enumerate() {
            if self.domain.as_ref().is_some_and(|m| !m[i]) {
                continue;
            }
            let w = self.weights[i];
            let a = id * width;
            let b = group[id] * width;
            if psu[a] == 0. {
                occupied += 1;
            }
            psu[a] += w;
            strata[b] += w;
            for (j, col) in cols.iter().enumerate() {
                let v = w * col[i];
                psu[a + 1 + j] += v;
                strata[b + 1 + j] += v;
            }
        }
        let estimate = |id: usize, out: &mut [f64]| -> Result<()> {
            let g = group[id];
            let m = sizes[g] as f64;
            let delta = |j: usize| (strata[g * width + j] - m * psu[id * width + j]) / (m - 1.);
            let den = sw + delta(0);
            if !total && (den <= 0. || (occupied == 1 && psu[id * width] > 0.)) {
                return Err(SurveyError::EmptyData(
                    "zero domain weight after PSU deletion".into(),
                ));
            }
            for j in 0..p {
                out[j] = if total {
                    delta(j + 1)
                } else {
                    (delta(j + 1) - full[j] * delta(0)) / den
                };
            }
            Ok(())
        };
        let mut out = vec![0.; p];
        let mut center = vec![0.; p];
        let mut cov = vec![0.; p * p];
        Some((|| {
            if !self.mse {
                for &id in deleted {
                    estimate(id, &mut out)?;
                    for j in 0..p {
                        center[j] += out[j] / self.n_reps as f64;
                    }
                }
            }
            for (r, &id) in deleted.iter().enumerate() {
                estimate(id, &mut out)?;
                for j in 0..p {
                    for k in 0..p {
                        cov[j * p + k] += self.scale
                            * self.rscales[r]
                            * (out[j] - center[j])
                            * (out[k] - center[k]);
                    }
                }
            }
            Ok(cov)
        })())
    }

    /// Streams PSU-level replicate multipliers directly for fast vectorized descriptive
    /// estimators (mean/total/ratio) without calling a generic closure if desired, or
    /// reuses `variance_with` cleanly.
    pub fn psu_table(&self) -> Option<(&[usize], usize, &[f64])> {
        match &self.storage {
            ReplicateStorage::PsuMultipliers {
                obs_to_psu,
                n_psu,
                psu_mults,
            } => Some((obs_to_psu, *n_psu, psu_mults)),
            _ => None,
        }
    }
}
