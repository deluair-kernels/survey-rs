//! Complex multistage stratified cluster survey design and Taylor linearization variance
//! (Lumley 2004/2010 `svydesign`, `svyrecvar`, `subpop`, FPC, and lonely-PSU adjustments).

use crate::error::{Result, SurveyError};
use crate::qr::Qr;
use std::collections::{BTreeMap, HashMap};

/// Adjustment policy when a stratum at any stage contains only a single PSU (`n_h == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LonelyPsu {
    /// Contribute zero variance for single-PSU strata (default when FPC = 1).
    Certainty,
    /// Remove single-PSU strata from variance and average calculations.
    Remove,
    /// Center the single PSU total around the grand mean of PSUs in that stage.
    Adjust,
    /// Replace single-PSU stratum variance with the average variance of multi-PSU strata in that stage.
    Average,
}

impl LonelyPsu {
    /// Parses a lonely-PSU adjustment policy from a string label.
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "certainty" => Ok(Self::Certainty),
            "remove" => Ok(Self::Remove),
            "adjust" => Ok(Self::Adjust),
            "average" => Ok(Self::Average),
            other => Err(SurveyError::InvalidSpec(format!(
                "unknown lonely_psu policy '{other}' (expected certainty, remove, adjust, or average)"
            ))),
        }
    }

    /// Returns canonical string label.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Certainty => "certainty",
            Self::Remove => "remove",
            Self::Adjust => "adjust",
            Self::Average => "average",
        }
    }
}

/// Specification of a single sampling stage (stage 1 = PSU, stage 2 = SSU, etc.).
#[derive(Debug, Clone)]
pub struct StageSpec {
    /// Cluster/unit identifiers at this stage. `None` means element sampling (`id = ~1`).
    pub clusters: Option<Vec<String>>,
    /// Stratification labels at this stage. `None` means unstratified at this stage.
    pub strata: Option<Vec<String>>,
    /// Finite population correction at this stage: either population sizes `N_h >= n_h`
    /// (all > 1) or sampling fractions `f_h in (0, 1]`. `None` means with-replacement / no FPC.
    pub fpc: Option<Vec<f64>>,
}

/// Calibration or post-stratification projection stored on a design so Taylor variance
/// accounts for reduced variance on calibration auxiliary totals (Deville-Särndal 1992).
#[derive(Debug, Clone)]
pub enum CalibrationProjection {
    /// Exact post-stratification projection by post-stratum index `0..n_post`.
    PostStratify {
        /// Post-stratum index per observation.
        group_ids: Vec<usize>,
        /// Number of post-strata.
        n_groups: usize,
    },
    /// General Deville-Särndal calibration projection on auxiliary matrix `Z (n x k)`
    /// with diagonal metric weights `d_i` (usually calibrated weights * `q_i`).
    LinearProjection {
        /// Row-major `n x k` auxiliary matrix.
        z_mat: Vec<f64>,
        /// Number of calibration columns `k`.
        k: usize,
        /// Metric weights of length `n` (typically `w_cal[i]`).
        metric_weights: Vec<f64>,
        /// Precomputed `(Z^T D Z)^-1` of shape `k x k`.
        zt_d_z_inv: Vec<f64>,
    },
}

/// Compiled internal representation of one sampling stage.
#[derive(Debug, Clone)]
struct CompiledStage {
    /// Stratum index for each observation within this stage (within parent cluster if stage > 0).
    /// Actually, we store global stratum IDs scoped by parent cluster!
    strata_ids: Vec<usize>,
    /// Cluster ID for each observation (scoped by stratum if nested).
    cluster_ids: Vec<usize>,
    /// Sampling fraction `f_h in [0, 1]` for each scoped stratum ID (`0.0` if no FPC).
    stratum_fpc: Vec<f64>,
    /// Number of unique strata at this stage.
    n_strata: usize,
    /// Number of unique clusters at this stage.
    n_clusters: usize,
}

/// Complex multistage stratified cluster survey design.
#[derive(Debug, Clone)]
pub struct SurveyDesign {
    /// Number of observations.
    n: usize,
    /// Base or calibrated sampling weights (`w_i > 0`).
    weights: Vec<f64>,
    /// Original stage specifications.
    stage_specs: Vec<StageSpec>,
    /// Compiled stage representations for fast recursive `svyrecvar`.
    compiled_stages: Vec<CompiledStage>,
    /// Whether stage-1 cluster IDs are nested inside stage-1 strata (`nest = true`).
    nest: bool,
    /// Lonely-PSU variance policy.
    lonely_psu: LonelyPsu,
    /// Optional active subpopulation indicator (`None` = entire sample).
    domain: Option<Vec<bool>>,
    /// Optional calibration/post-stratification residual projections (applied in order).
    projections: Vec<CalibrationProjection>,
}

impl SurveyDesign {
    /// Builds and validates a complex multistage survey design.
    ///
    /// - `weights`: positive finite survey weights (length `n`).
    /// - `stages`: one or more [`StageSpec`] entries (stage 1 first). If empty, a single
    ///   unstratified element-sampling stage is used.
    /// - `nest`: whether stage-1 cluster IDs are scoped inside stage-1 strata (default `true`).
    /// - `lonely_psu`: policy for single-PSU strata.
    pub fn new(
        weights: Vec<f64>,
        stages: Vec<StageSpec>,
        nest: bool,
        lonely_psu: LonelyPsu,
    ) -> Result<Self> {
        let n = weights.len();
        if n == 0 {
            return Err(SurveyError::EmptyData(
                "survey design requires at least 1 observation".to_string(),
            ));
        }
        for (i, &w) in weights.iter().enumerate() {
            if !w.is_finite() || w <= 0.0 {
                return Err(SurveyError::InvalidDesign(format!(
                    "weight at row {i} must be positive and finite, got {w}"
                )));
            }
        }

        let stage_specs = if stages.is_empty() {
            vec![StageSpec {
                clusters: None,
                strata: None,
                fpc: None,
            }]
        } else {
            stages
        };

        let compiled_stages = compile_stages(n, &stage_specs, nest)?;

        Ok(Self {
            n,
            weights,
            stage_specs,
            compiled_stages,
            nest,
            lonely_psu,
            domain: None,
            projections: Vec::new(),
        })
    }

    /// Creates a design from sampling probabilities (`probs_i in (0, 1]`), setting `w_i = 1 / probs_i`.
    pub fn from_probs(
        probs: Vec<f64>,
        stages: Vec<StageSpec>,
        nest: bool,
        lonely_psu: LonelyPsu,
    ) -> Result<Self> {
        let mut weights = Vec::with_capacity(probs.len());
        for (i, &p) in probs.iter().enumerate() {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(SurveyError::InvalidDesign(format!(
                    "sampling probability at row {i} must lie in (0, 1], got {p}"
                )));
            }
            weights.push(1.0 / p);
        }
        Self::new(weights, stages, nest, lonely_psu)
    }

    /// Returns a cloned design restricted to a subpopulation domain mask while preserving
    /// the full survey design structure, all strata/PSUs, and full design degrees of freedom.
    pub fn subpop(&self, mask: Vec<bool>) -> Result<Self> {
        if mask.len() != self.n {
            return Err(SurveyError::DimensionMismatch(format!(
                "subpop mask length {} does not match n={}",
                mask.len(),
                self.n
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

    /// Returns a cloned design with updated weights (used after calibration/post-stratification).
    pub fn with_weights(&self, new_weights: Vec<f64>) -> Result<Self> {
        if new_weights.len() != self.n {
            return Err(SurveyError::DimensionMismatch(format!(
                "new_weights length {} does not match n={}",
                new_weights.len(),
                self.n
            )));
        }
        for (i, &w) in new_weights.iter().enumerate() {
            if !w.is_finite() || w <= 0.0 {
                return Err(SurveyError::InvalidDesign(format!(
                    "calibrated weight at row {i} must be positive and finite, got {w}"
                )));
            }
        }
        let mut out = self.clone();
        out.weights = new_weights;
        Ok(out)
    }

    /// Appends a calibration/post-stratification projection for Taylor variance adjustment.
    pub fn push_projection(&mut self, proj: CalibrationProjection) {
        self.projections.push(proj);
    }

    /// Number of observations in the full design.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` if the design has zero observations.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Survey weights slice.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Original stage specifications.
    pub fn stages(&self) -> &[StageSpec] {
        &self.stage_specs
    }

    /// Nest flag.
    pub fn nest(&self) -> bool {
        self.nest
    }

    /// Lonely-PSU policy.
    pub fn lonely_psu(&self) -> LonelyPsu {
        self.lonely_psu
    }

    /// Active domain mask (`None` = all observations active).
    pub fn domain(&self) -> Option<&[bool]> {
        self.domain.as_deref()
    }

    /// Active observation indicator for index `i`.
    #[inline]
    pub fn is_active(&self, i: usize) -> bool {
        match &self.domain {
            Some(m) => m[i],
            None => true,
        }
    }

    /// Number of active observations in the current subpopulation.
    pub fn active_count(&self) -> usize {
        match &self.domain {
            Some(m) => m.iter().filter(|&&b| b).count(),
            None => self.n,
        }
    }

    /// Design degrees of freedom at stage 1: `(n_psus_stage1 - n_strata_stage1).max(1)`.
    pub fn degf(&self) -> usize {
        let s0 = &self.compiled_stages[0];
        s0.n_clusters.saturating_sub(s0.n_strata).max(1)
    }

    /// Number of stage-1 strata.
    pub fn n_strata_stage1(&self) -> usize {
        self.compiled_stages[0].n_strata
    }

    /// Number of stage-1 PSUs.
    pub fn n_psus_stage1(&self) -> usize {
        self.compiled_stages[0].n_clusters
    }

    /// Stage-1 stratum index per observation.
    pub fn stage1_strata_ids(&self) -> &[usize] {
        &self.compiled_stages[0].strata_ids
    }

    /// Stage-1 PSU index per observation.
    pub fn stage1_cluster_ids(&self) -> &[usize] {
        &self.compiled_stages[0].cluster_ids
    }

    /// Stage-1 FPC fraction per stage-1 stratum (`0.0` if no FPC).
    pub fn stage1_fpc(&self) -> &[f64] {
        &self.compiled_stages[0].stratum_fpc
    }

    pub(crate) fn stage_indices(&self, stage: usize) -> (&[usize], &[usize], &[f64], usize) {
        let st = &self.compiled_stages[stage];
        (
            &st.strata_ids,
            &st.cluster_ids,
            &st.stratum_fpc,
            st.n_clusters,
        )
    }

    /// Applies any stored calibration/post-stratification projections to row-major
    /// observation-level influence matrix `u` (`n x p`, already weighted by `w_i`).
    fn apply_projections(&self, u: &[f64], p: usize) -> Result<Vec<f64>> {
        if self.projections.is_empty() {
            return Ok(u.to_vec());
        }
        let n = self.n;
        let mut cur = u.to_vec();
        for proj in &self.projections {
            match proj {
                CalibrationProjection::PostStratify {
                    group_ids,
                    n_groups,
                } => {
                    let mut sum_w = vec![0.0; *n_groups];
                    let mut sum_u = vec![0.0; n_groups * p];
                    for i in 0..n {
                        let g = group_ids[i];
                        sum_w[g] += self.weights[i];
                        let cur_row = &cur[i * p..(i + 1) * p];
                        let acc_row = &mut sum_u[g * p..(g + 1) * p];
                        for j in 0..p {
                            acc_row[j] += cur_row[j];
                        }
                    }
                    for i in 0..n {
                        let g = group_ids[i];
                        let sw = sum_w[g];
                        if sw > 0.0 {
                            let ratio = self.weights[i] / sw;
                            let acc_row = &sum_u[g * p..(g + 1) * p];
                            let cur_row = &mut cur[i * p..(i + 1) * p];
                            for j in 0..p {
                                cur_row[j] -= ratio * acc_row[j];
                            }
                        }
                    }
                }
                CalibrationProjection::LinearProjection {
                    z_mat,
                    k,
                    metric_weights,
                    zt_d_z_inv,
                } => {
                    // Residualize e_i = cur_i / w_i on z_mat with metric weights d_i:
                    // Z^T (d_i * e_i) = Z^T (d_i / w_i * cur_i).
                    let mut rhs = vec![0.0; k * p];
                    for i in 0..n {
                        let scale = if self.weights[i] > 0.0 {
                            metric_weights[i] / self.weights[i]
                        } else {
                            0.0
                        };
                        let z_row = &z_mat[i * k..(i + 1) * k];
                        let cur_row = &cur[i * p..(i + 1) * p];
                        for a in 0..*k {
                            let za = z_row[a] * scale;
                            for j in 0..p {
                                rhs[a * p + j] += za * cur_row[j];
                            }
                        }
                    }
                    // beta = (Z^T D Z)^-1 rhs  (k x p)
                    let mut beta = vec![0.0; k * p];
                    for a in 0..*k {
                        for b in 0..*k {
                            let inv_ab = zt_d_z_inv[a * k + b];
                            if inv_ab == 0.0 {
                                continue;
                            }
                            for j in 0..p {
                                beta[a * p + j] += inv_ab * rhs[b * p + j];
                            }
                        }
                    }
                    for i in 0..n {
                        let wi = self.weights[i];
                        let z_row = &z_mat[i * k..(i + 1) * k];
                        let cur_row = &mut cur[i * p..(i + 1) * p];
                        for j in 0..p {
                            let mut pred = 0.0;
                            for a in 0..*k {
                                pred += z_row[a] * beta[a * p + j];
                            }
                            cur_row[j] -= wi * pred;
                        }
                    }
                }
            }
        }
        Ok(cur)
    }

    /// Computes the Lumley (2004/2010) multistage stratified cluster variance matrix (`p x p`)
    /// of the total $\sum_{i=1}^n u_i$, where `u` is row-major `n x p` containing the
    /// observation-level weighted influence vectors (with `u_i = 0` outside the subpopulation).
    pub fn taylor_variance(&self, u: &[f64], p: usize) -> Result<Vec<f64>> {
        if u.len() != self.n * p {
            return Err(SurveyError::DimensionMismatch(format!(
                "influence matrix len {} != n*p ({}*{})",
                u.len(),
                self.n,
                p
            )));
        }
        if p == 0 {
            return Ok(Vec::new());
        }
        let projected;
        let u_proj = if self.projections.is_empty() {
            u
        } else {
            projected = self.apply_projections(u, p)?;
            &projected
        };
        let first = &self.compiled_stages[0];
        if self.compiled_stages.len() == 1
            && !matches!(self.lonely_psu, LonelyPsu::Average | LonelyPsu::Adjust)
        {
            // IDs are dense and nested. Accumulate directly, avoiding one
            // tree node and at least two vector allocations per PSU.
            let mut totals = vec![0.; first.n_clusters * p];
            let mut means = vec![0.; first.n_strata * p];
            let mut counts = vec![0usize; first.n_strata];
            let mut strata = vec![usize::MAX; first.n_clusters];
            for (i, row) in u_proj.chunks_exact(p).enumerate() {
                let id = first.cluster_ids[i];
                let h = first.strata_ids[i];
                if strata[id] == usize::MAX {
                    counts[h] += 1;
                    strata[id] = h;
                }
                for j in 0..p {
                    totals[id * p + j] += row[j];
                    means[h * p + j] += row[j];
                }
            }
            for (h, mean) in means.chunks_exact_mut(p).enumerate() {
                for v in mean {
                    *v /= counts[h] as f64;
                }
            }
            let mut result = vec![0.; p * p];
            for (row, h) in totals.chunks_exact_mut(p).zip(strata) {
                let m = counts[h] as f64;
                if m <= 1. {
                    continue;
                }
                let scale = (1. - first.stratum_fpc[h]) * m / (m - 1.);
                for j in 0..p {
                    row[j] -= means[h * p + j];
                }
                for a in 0..p {
                    for b in a..p {
                        result[a * p + b] += row[a] * row[b] * scale;
                    }
                }
            }
            for a in 0..p {
                for b in 0..a {
                    result[a * p + b] = result[b * p + a];
                }
            }
            return Ok(result);
        }
        let obs_indices: Vec<usize> = (0..self.n).collect();
        self.recvar_stage(0, &obs_indices, u_proj, p)
    }

    fn recvar_stage(
        &self,
        stage_idx: usize,
        obs_indices: &[usize],
        u: &[f64],
        p: usize,
    ) -> Result<Vec<f64>> {
        let st = &self.compiled_stages[stage_idx];

        // Group observations in this node by stage stratum, and within each stratum by cluster.
        let mut by_stratum: BTreeMap<usize, BTreeMap<usize, Vec<usize>>> = BTreeMap::new();
        for &obs in obs_indices {
            let sid = st.strata_ids[obs];
            let cid = st.cluster_ids[obs];
            by_stratum
                .entry(sid)
                .or_default()
                .entry(cid)
                .or_default()
                .push(obs);
        }

        // Gather cluster totals across all strata in this node for grand-mean (`LonelyPsu::Adjust`)
        let mut all_cluster_totals: Vec<Vec<f64>> = Vec::new();
        type StratumClusterEntry = (usize, f64, Vec<(Vec<usize>, Vec<f64>)>);
        let mut stratum_entries: Vec<StratumClusterEntry> = Vec::with_capacity(by_stratum.len());

        for (sid, clusters_map) in by_stratum {
            let f_h = st.stratum_fpc[sid];
            let mut clus_vec = Vec::with_capacity(clusters_map.len());
            for (_cid, c_obs) in clusters_map {
                let mut tot = vec![0.0; p];
                for &obs in &c_obs {
                    let row = &u[obs * p..(obs + 1) * p];
                    for j in 0..p {
                        tot[j] += row[j];
                    }
                }
                all_cluster_totals.push(tot.clone());
                clus_vec.push((c_obs, tot));
            }
            stratum_entries.push((sid, f_h, clus_vec));
        }

        let mut grand_mean = vec![0.0; p];
        if !all_cluster_totals.is_empty() {
            let denom = all_cluster_totals.len() as f64;
            for ct in &all_cluster_totals {
                for j in 0..p {
                    grand_mean[j] += ct[j];
                }
            }
            for g in &mut grand_mean {
                *g /= denom;
            }
        }

        let mut total_var = vec![0.0; p * p];
        let mut non_lonely_var_sum = vec![0.0; p * p];
        let mut non_lonely_strata_count = 0usize;
        let mut lonely_pending_fpc: Vec<f64> = Vec::new();

        let has_next_stage = stage_idx + 1 < self.compiled_stages.len();

        for (_sid, f_h, clus_vec) in &stratum_entries {
            let nh = clus_vec.len();
            let one_minus_f = (1.0 - *f_h).max(0.0);

            // Stage k within-stratum between-cluster contribution
            if nh >= 2 {
                let mut s_mean = vec![0.0; p];
                for (_cobs, tot) in clus_vec {
                    for j in 0..p {
                        s_mean[j] += tot[j];
                    }
                }
                let nh_f = nh as f64;
                for m in &mut s_mean {
                    *m /= nh_f;
                }
                let mut v_h = vec![0.0; p * p];
                let scale = nh_f / (nh_f - 1.0);
                for (_cobs, tot) in clus_vec {
                    for a in 0..p {
                        let da = tot[a] - s_mean[a];
                        for b in a..p {
                            let db = tot[b] - s_mean[b];
                            v_h[a * p + b] += da * db;
                        }
                    }
                }
                for a in 0..p {
                    for b in a..p {
                        let val = v_h[a * p + b] * scale;
                        v_h[a * p + b] = val;
                        v_h[b * p + a] = val;
                    }
                }

                for k in 0..(p * p) {
                    total_var[k] += one_minus_f * v_h[k];
                    non_lonely_var_sum[k] += v_h[k];
                }
                non_lonely_strata_count += 1;
            } else if nh == 1 && one_minus_f > 0.0 {
                match self.lonely_psu {
                    LonelyPsu::Certainty | LonelyPsu::Remove => {}
                    LonelyPsu::Adjust => {
                        let tot = &clus_vec[0].1;
                        for a in 0..p {
                            let da = tot[a] - grand_mean[a];
                            for b in a..p {
                                let db = tot[b] - grand_mean[b];
                                let val = one_minus_f * da * db;
                                total_var[a * p + b] += val;
                                if a != b {
                                    total_var[b * p + a] += val;
                                }
                            }
                        }
                    }
                    LonelyPsu::Average => {
                        lonely_pending_fpc.push(one_minus_f);
                    }
                }
            }

            // Recursive stage k+1 contribution scaled by f_h (zero if no FPC at stage k!)
            if has_next_stage && *f_h > 0.0 {
                for (c_obs, _tot) in clus_vec {
                    if c_obs.len() >= 2 {
                        let sub_var = self.recvar_stage(stage_idx + 1, c_obs, u, p)?;
                        for k in 0..(p * p) {
                            total_var[k] += (*f_h) * sub_var[k];
                        }
                    }
                }
            }
        }

        if !lonely_pending_fpc.is_empty() && non_lonely_strata_count > 0 {
            let inv_c = 1.0 / (non_lonely_strata_count as f64);
            for one_minus_f in lonely_pending_fpc {
                let mult = one_minus_f * inv_c;
                for k in 0..(p * p) {
                    total_var[k] += mult * non_lonely_var_sum[k];
                }
            }
        }

        Ok(total_var)
    }

    /// Computes `(Z^T D Z)^-1` helper for linear calibration projection.
    pub(crate) fn compute_cal_projection(
        z_mat: Vec<f64>,
        k: usize,
        metric_weights: Vec<f64>,
    ) -> Result<CalibrationProjection> {
        let n = metric_weights.len();
        let mut qr = Qr::new(n, k);
        qr.factor(&z_mat, &metric_weights, &vec![0.; n])?;
        let ztz_inv = qr.bread()?;
        Ok(CalibrationProjection::LinearProjection {
            z_mat,
            k,
            metric_weights,
            zt_d_z_inv: ztz_inv,
        })
    }
}

fn compile_stages(n: usize, specs: &[StageSpec], nest: bool) -> Result<Vec<CompiledStage>> {
    let mut compiled = Vec::with_capacity(specs.len());
    let mut prev_clusters: Vec<usize> = vec![0; n];

    for (s_idx, spec) in specs.iter().enumerate() {
        if let Some(c) = &spec.clusters {
            if c.len() != n {
                return Err(SurveyError::DimensionMismatch(format!(
                    "stage {} clusters length {} != n={}",
                    s_idx + 1,
                    c.len(),
                    n
                )));
            }
        }
        if let Some(st) = &spec.strata {
            if st.len() != n {
                return Err(SurveyError::DimensionMismatch(format!(
                    "stage {} strata length {} != n={}",
                    s_idx + 1,
                    st.len(),
                    n
                )));
            }
        }
        if let Some(fpc) = &spec.fpc {
            if fpc.len() != n {
                return Err(SurveyError::DimensionMismatch(format!(
                    "stage {} fpc length {} != n={}",
                    s_idx + 1,
                    fpc.len(),
                    n
                )));
            }
            for (i, &val) in fpc.iter().enumerate() {
                if !val.is_finite() || val <= 0.0 {
                    return Err(SurveyError::InvalidDesign(format!(
                        "stage {} fpc at row {i} must be positive and finite, got {val}",
                        s_idx + 1
                    )));
                }
            }
        }

        // Map scoped stratum IDs
        let mut stratum_map: HashMap<(usize, &str), usize> = HashMap::new();
        let mut strata_ids = Vec::with_capacity(n);
        let mut next_sid = 0usize;

        for i in 0..n {
            let parent = prev_clusters[i];
            let s_label = match &spec.strata {
                Some(st) => st[i].as_str(),
                None => "__ALL__",
            };
            let key = (parent, s_label);
            let sid = match stratum_map.get(&key) {
                Some(&id) => id,
                None => {
                    let id = next_sid;
                    next_sid += 1;
                    stratum_map.insert(key, id);
                    id
                }
            };
            strata_ids.push(sid);
        }
        let n_strata = next_sid;

        // Map cluster IDs
        // For stage 0 with `nest == false`, cluster IDs are global across strata (though
        // if a cluster spans multiple strata, R rejects or warns; here we enforce unambiguous
        // cluster-to-stratum nesting or track per-stratum cluster counts).
        let mut cluster_ids = Vec::with_capacity(n);
        let mut next_cid = 0usize;
        if let Some(c_vec) = &spec.clusters {
            if s_idx == 0 && !nest {
                let mut cmap: HashMap<&str, usize> = HashMap::new();
                let mut cid_to_sid: Vec<usize> = Vec::new();
                for i in 0..n {
                    let cl = c_vec[i].as_str();
                    let cid = match cmap.get(cl) {
                        Some(&id) => {
                            if cid_to_sid[id] != strata_ids[i] {
                                return Err(SurveyError::InvalidDesign(format!(
                                    "cluster '{cl}' spans multiple strata at stage 1 (set nest=true if cluster IDs repeat across strata)"
                                )));
                            }
                            id
                        }
                        None => {
                            let id = next_cid;
                            next_cid += 1;
                            cmap.insert(cl, id);
                            cid_to_sid.push(strata_ids[i]);
                            id
                        }
                    };
                    cluster_ids.push(cid);
                }
            } else {
                // Scoped within (parent_cluster, stratum) when nested or stage > 0
                let mut cmap: HashMap<(usize, &str), usize> = HashMap::new();
                for i in 0..n {
                    let key = (strata_ids[i], c_vec[i].as_str());
                    let cid = match cmap.get(&key) {
                        Some(&id) => id,
                        None => {
                            let id = next_cid;
                            next_cid += 1;
                            cmap.insert(key, id);
                            id
                        }
                    };
                    cluster_ids.push(cid);
                }
            }
        } else {
            // Element sampling: every observation is its own cluster
            for i in 0..n {
                cluster_ids.push(i);
            }
            next_cid = n;
        }
        let n_clusters = next_cid;

        // Count unique clusters per stratum
        let mut seen_per_stratum: Vec<HashMap<usize, ()>> = vec![HashMap::new(); n_strata];
        for i in 0..n {
            seen_per_stratum[strata_ids[i]].insert(cluster_ids[i], ());
        }
        let stratum_n_clusters: Vec<usize> = seen_per_stratum.iter().map(|m| m.len()).collect();

        // Compute FPC fraction `f_h in [0, 1]` per stratum
        let mut stratum_fpc = vec![0.0; n_strata];
        if let Some(fpc_vec) = &spec.fpc {
            let all_fractions = fpc_vec.iter().all(|&v| v <= 1.0);
            let mut stratum_raw_fpc: Vec<Option<f64>> = vec![None; n_strata];
            for (i, &val) in fpc_vec.iter().enumerate() {
                let sid = strata_ids[i];
                if let Some(prev) = stratum_raw_fpc[sid] {
                    if (prev - val).abs() > 1e-8 * prev.abs().max(1.0) {
                        return Err(SurveyError::InvalidDesign(format!(
                            "stage {} fpc varies within stratum (saw {prev} and {val})",
                            s_idx + 1
                        )));
                    }
                } else {
                    stratum_raw_fpc[sid] = Some(val);
                }
            }
            for sid in 0..n_strata {
                if let Some(raw_val) = stratum_raw_fpc[sid] {
                    let nh = stratum_n_clusters[sid] as f64;
                    let f = if all_fractions {
                        raw_val
                    } else {
                        if raw_val + 1e-9 < nh {
                            return Err(SurveyError::InvalidDesign(format!(
                                "stage {} population size ({raw_val}) is smaller than sampled clusters ({nh})",
                                s_idx + 1
                            )));
                        }
                        (nh / raw_val).clamp(0.0, 1.0)
                    };
                    stratum_fpc[sid] = f;
                }
            }
        }

        prev_clusters = cluster_ids.clone();
        compiled.push(CompiledStage {
            strata_ids,
            cluster_ids,
            stratum_fpc,
            n_strata,
            n_clusters,
        });
    }

    Ok(compiled)
}
