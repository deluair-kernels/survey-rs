//! Column-scaled Householder QR with residual-norm pivoting for weighted models.
use crate::{Result, SurveyError};

pub(crate) struct Qr {
    cols: Vec<Vec<f64>>,
    scales: Vec<f64>,
    pub(crate) order: Vec<usize>,
    pub(crate) rank: usize,
    rhs: Vec<f64>,
}

impl Qr {
    pub(crate) fn new(n: usize, p: usize) -> Self {
        Self {
            cols: vec![vec![0.; n]; p],
            scales: vec![0.; p],
            order: (0..p).collect(),
            rank: 0,
            rhs: vec![0.; n],
        }
    }

    pub(crate) fn factor(&mut self, x: &[f64], w: &[f64], y: &[f64]) -> Result<()> {
        let p = self.cols.len();
        let n = w.len();
        for (i, &wi) in w.iter().enumerate() {
            let root = wi.sqrt();
            self.rhs[i] = if wi == 0. { 0. } else { root * y[i] };
            for j in 0..p {
                self.cols[j][i] = if wi == 0. { 0. } else { root * x[i * p + j] };
            }
        }
        for (j, col) in self.cols.iter_mut().enumerate() {
            self.order[j] = j;
            let scale = col.iter().fold(0_f64, |a, b| a.max(b.abs()));
            if !scale.is_finite() {
                return Err(SurveyError::NumericalFailure(
                    "nonfinite weighted predictor".into(),
                ));
            }
            self.scales[j] = scale;
            if scale > 0. {
                for v in col {
                    *v /= scale;
                }
            }
        }
        self.rank = 0;
        let mut tol = 0.;
        for k in 0..p.min(n) {
            let mut pivot = k;
            let mut best = 0.;
            for (j, col) in self.cols.iter().enumerate().skip(k) {
                let ss = col[k..].iter().map(|v| v * v).sum::<f64>();
                if ss > best {
                    pivot = j;
                    best = ss;
                }
            }
            let norm = best.sqrt();
            if k == 0 {
                tol = f64::EPSILON * n.max(p) as f64 * norm;
            }
            if norm <= tol {
                break;
            }
            self.cols.swap(k, pivot);
            self.order.swap(k, pivot);
            let (left, right) = self.cols.split_at_mut(k + 1);
            let v = &mut left[k][k..];
            let diag = -norm.copysign(v[0]);
            v[0] -= diag;
            let tau = -1. / (diag * v[0]);
            for col in right.iter_mut().chain(std::iter::once(&mut self.rhs)) {
                let target = &mut col[k..];
                let dot = v.iter().zip(target.iter()).map(|(a, b)| a * b).sum::<f64>() * tau;
                for (a, b) in target.iter_mut().zip(v.iter()) {
                    *a -= dot * b;
                }
            }
            v[0] = diag;
            self.rank += 1;
        }
        Ok(())
    }

    fn full_rank(&self) -> Result<usize> {
        if self.rank != self.cols.len() {
            return Err(SurveyError::NumericalFailure(format!(
                "weighted QR rank {} of {}",
                self.rank,
                self.cols.len()
            )));
        }
        Ok(self.rank)
    }

    pub(crate) fn solve(&self, out: &mut [f64]) -> Result<()> {
        let p = self.full_rank()?;
        for i in (0..p).rev() {
            let mut b = self.rhs[i];
            for j in i + 1..p {
                b -= self.cols[j][i] * out[self.order[j]];
            }
            out[self.order[i]] = b / self.cols[i][i];
        }
        for (v, s) in out.iter_mut().zip(&self.scales) {
            *v /= s;
        }
        Ok(())
    }

    // Undo the pivot and column scaling in R^-1 R^-T.
    pub(crate) fn bread(&self) -> Result<Vec<f64>> {
        let p = self.full_rank()?;
        let mut inv = vec![0.; p * p];
        for k in 0..p {
            for i in (0..=k).rev() {
                let mut b = f64::from(i == k);
                for j in i + 1..=k {
                    b -= self.cols[j][i] * inv[j * p + k];
                }
                inv[i * p + k] = b / self.cols[i][i];
            }
        }
        let mut result = vec![0.; p * p];
        for (i, &a) in self.order.iter().enumerate() {
            for (j, &b) in self.order.iter().enumerate() {
                let s: f64 = (i.max(j)..p).map(|k| inv[i * p + k] * inv[j * p + k]).sum();
                result[a * p + b] = s / self.scales[a] / self.scales[b];
            }
        }
        Ok(result)
    }
}
