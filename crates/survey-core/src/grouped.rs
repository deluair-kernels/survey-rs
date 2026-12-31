//! Reusable one-stage Taylor plan for sorted, stratified survey data.

use crate::{Result, SurveyError};

/// With-replacement stratified means on contiguous PSUs. Design compilation
/// caches only weight totals and offsets, never outcome-dependent quantities.
pub struct GroupedMean<'a> {
    weights: &'a [f64],
    equal: bool,
    balanced: bool,
    ends: Vec<usize>,
    totals: Vec<f64>,
    strata: Vec<usize>,
    sum: f64,
    scratch: Vec<f64>,
}

impl<'a> GroupedMean<'a> {
    /// Rows must be sorted by (stratum, PSU). Zero weights preserve
    /// out-of-domain PSUs. Every stratum needs at least two PSUs.
    pub fn new(h: &[u64], ids: &[u64], weights: &'a [f64]) -> Result<Self> {
        let n = weights.len();
        if n == 0 || h.len() != n || ids.len() != n {
            return Err(SurveyError::DimensionMismatch(
                "expected equal nonempty design columns".into(),
            ));
        }
        let mut ends = vec![0];
        let mut strata = vec![0];
        let mut totals = vec![];
        let mut sw = 0.;
        for i in 0..n {
            if !weights[i].is_finite()
                || weights[i] < 0.
                || (i > 0 && (h[i], ids[i]) < (h[i - 1], ids[i - 1]))
            {
                return Err(SurveyError::InvalidDesign(format!(
                    "invalid weight or out-of-order row {i}"
                )));
            }
            sw += weights[i];
            if i + 1 == n || (h[i], ids[i]) != (h[i + 1], ids[i + 1]) {
                ends.push(i + 1);
                totals.push(sw);
                sw = 0.;
            }
            if i + 1 == n || h[i] != h[i + 1] {
                if totals.len() - strata[strata.len() - 1] < 2 {
                    return Err(SurveyError::InvalidDesign(
                        "singleton stratum requires SurveyDesign".into(),
                    ));
                }
                strata.push(totals.len());
            }
        }
        let sum: f64 = totals.iter().sum();
        if !sum.is_finite() || sum <= 0. {
            return Err(SurveyError::InvalidDesign("invalid total weight".into()));
        }
        let scratch = vec![0.; totals.len()];
        Ok(Self {
            balanced: totals.iter().all(|&s| s == totals[0]),
            equal: weights.iter().all(|&w| w == weights[0]),
            weights,
            ends,
            totals,
            strata,
            sum,
            scratch,
        })
    }

    /// Returns (weighted mean, Taylor standard error). Supply finite outcomes.
    pub fn estimate(&mut self, y: &[f64]) -> Result<(f64, f64)> {
        if y.len() != self.weights.len() {
            return Err(SurveyError::DimensionMismatch(
                "outcome length differs from design".into(),
            ));
        }
        let mut sum = 0.;
        for (pair, out) in self.ends.windows(2).zip(&mut self.scratch) {
            let r = pair[0]..pair[1];
            let w = &self.weights[r.clone()];
            let x = &y[r];
            let mut a = [0.0; 8];
            let (xx, xt) = x.as_chunks::<8>();
            let mut tail = 0.;
            if self.equal {
                for xs in xx {
                    for j in 0..8 {
                        a[j] += xs[j];
                    }
                }
                for xi in xt {
                    tail += xi;
                }
            } else {
                let (wx, wt) = w.as_chunks::<8>();
                for (ws, xs) in wx.iter().zip(xx) {
                    for j in 0..8 {
                        a[j] = ws[j].mul_add(xs[j], a[j]);
                    }
                }
                for (wi, xi) in wt.iter().zip(xt) {
                    tail = wi.mul_add(*xi, tail);
                }
            }
            let t = (a[0] + a[4] + (a[2] + a[6])) + (a[1] + a[5] + (a[3] + a[7])) + tail;
            let t = if self.equal { t * self.weights[0] } else { t };
            *out = t;
            sum += t;
        }
        let mean = sum / self.sum;
        let mut v = 0.;
        for pair in self.strata.windows(2) {
            let r = pair[0]..pair[1];
            let z = &mut self.scratch[r.clone()];
            let m = z.len() as f64;
            // Equal PSU weights contribute the same shift to every
            // influence total. It cancels under within-stratum centering.
            if !self.balanced {
                for (s, w) in z.iter_mut().zip(&self.totals[r]) {
                    *s -= w * mean;
                }
            }
            let (chunks, tail) = z.as_chunks::<4>();
            let mut sums = [0.; 4];
            for block in chunks {
                for j in 0..4 {
                    sums[j] += block[j];
                }
            }
            let center = (sums.iter().sum::<f64>() + tail.iter().sum::<f64>()) / m;
            let mut squares = [0.; 4];
            for block in chunks {
                for j in 0..4 {
                    let d = block[j] - center;
                    squares[j] = d.mul_add(d, squares[j]);
                }
            }
            let ss = squares.iter().sum::<f64>()
                + tail.iter().map(|s| (s - center).powi(2)).sum::<f64>();
            v += ss * m / (m - 1.);
        }
        let se = v.sqrt() / self.sum;
        if !mean.is_finite() || !se.is_finite() {
            return Err(SurveyError::NumericalFailure(
                "nonfinite mean or Taylor SE".into(),
            ));
        }
        Ok((mean, se))
    }
}
