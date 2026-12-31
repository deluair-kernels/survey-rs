//! Pure `std` linear algebra, probability distributions, Hadamard matrices, and PRNG utilities.

use crate::error::{Result, SurveyError};
use std::f64::consts::{LN_2, PI, SQRT_2};

/// Deterministic `SplitMix64` generator used for seeding and integer hashing.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new `SplitMix64` PRNG from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Deterministic `Xoshiro256++` PRNG for fast parallel-safe bootstrap resampling.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Seeds `Xoshiro256++` via `SplitMix64`.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    /// Generates the next `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        let u = self.next_u64() >> 11;
        (u as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates an integer uniformly distributed in `0..bound` (unbiased).
    pub fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % b) as usize;
            }
        }
    }
}

/// Computes `X^T W X` for an `n x p` row-major matrix `x` and length-`n` weight vector `w`.
pub fn xt_w_x(x: &[f64], n: usize, p: usize, w: &[f64]) -> Result<Vec<f64>> {
    if x.len() != n * p || w.len() != n {
        return Err(SurveyError::DimensionMismatch(
            "xt_w_x dimension mismatch".to_string(),
        ));
    }
    let mut out = vec![0.0; p * p];
    for i in 0..n {
        let wi = w[i];
        if wi == 0.0 {
            continue;
        }
        let row = &x[i * p..(i + 1) * p];
        for j in 0..p {
            let w_xij = wi * row[j];
            let out_row = &mut out[j * p..(j + 1) * p];
            for k in j..p {
                out_row[k] += w_xij * row[k];
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            out[j * p + k] = out[k * p + j];
        }
    }
    Ok(out)
}

/// Computes `X^T W y` for an `n x p` row-major matrix `x`, weights `w`, and vector `y`.
pub fn xt_w_y(x: &[f64], n: usize, p: usize, w: &[f64], y: &[f64]) -> Result<Vec<f64>> {
    if x.len() != n * p || w.len() != n || y.len() != n {
        return Err(SurveyError::DimensionMismatch(
            "xt_w_y dimension mismatch".to_string(),
        ));
    }
    let mut out = vec![0.0; p];
    for i in 0..n {
        let wy = w[i] * y[i];
        if wy == 0.0 {
            continue;
        }
        let row = &x[i * p..(i + 1) * p];
        for j in 0..p {
            out[j] += wy * row[j];
        }
    }
    Ok(out)
}

/// Multiplies row-major matrices `A (m x k)` and `B (k x n)`.
pub fn mat_mul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != m * k || b.len() != k * n {
        return Err(SurveyError::DimensionMismatch(
            "mat_mul dimension mismatch".to_string(),
        ));
    }
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for l in 0..k {
            let ail = a[i * k + l];
            if ail == 0.0 {
                continue;
            }
            let b_row = &b[l * n..(l + 1) * n];
            let o_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                o_row[j] += ail * b_row[j];
            }
        }
    }
    Ok(out)
}

/// Computes `A * B * A^T` where `A` is `m x k` and `B` is `k x k`.
pub fn sandwich_aba_t(a: &[f64], m: usize, k: usize, b: &[f64]) -> Result<Vec<f64>> {
    if a.len() != m * k || b.len() != k * k {
        return Err(SurveyError::DimensionMismatch(
            "sandwich_aba_t dimension mismatch".to_string(),
        ));
    }
    let ab = mat_mul(a, m, k, b, k)?;
    let mut out = vec![0.0; m * m];
    for i in 0..m {
        let ab_row = &ab[i * k..(i + 1) * k];
        for j in i..m {
            let a_row = &a[j * k..(j + 1) * k];
            let mut sum = 0.0;
            for l in 0..k {
                sum += ab_row[l] * a_row[l];
            }
            out[i * m + j] = sum;
            out[j * m + i] = sum;
        }
    }
    Ok(out)
}

/// Solves `A x = b` via Gaussian elimination with scaled partial pivoting.
pub fn lu_solve(a: &[f64], n: usize, b: &[f64]) -> Result<Vec<f64>> {
    if a.len() != n * n || b.len() != n {
        return Err(SurveyError::DimensionMismatch(
            "lu_solve dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();
    let mut scale = vec![0.0; n];
    for i in 0..n {
        let mut max_val = 0.0f64;
        for j in 0..n {
            let v = m[i * n + j].abs();
            if !v.is_finite() {
                return Err(SurveyError::NumericalFailure(
                    "non-finite matrix entry in lu_solve".to_string(),
                ));
            }
            if v > max_val {
                max_val = v;
            }
        }
        if max_val <= 1e-300 {
            return Err(SurveyError::NumericalFailure(
                "singular matrix row in lu_solve".to_string(),
            ));
        }
        scale[i] = 1.0 / max_val;
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut best_ratio = -1.0;
        for i in k..n {
            let ratio = m[i * n + k].abs() * scale[i];
            if ratio > best_ratio {
                best_ratio = ratio;
                pivot_row = i;
            }
        }
        if best_ratio <= 1e-15 {
            return Err(SurveyError::NumericalFailure(
                "singular or near-singular matrix in lu_solve".to_string(),
            ));
        }
        if pivot_row != k {
            for j in k..n {
                m.swap(k * n + j, pivot_row * n + j);
            }
            rhs.swap(k, pivot_row);
            scale.swap(k, pivot_row);
        }
        let piv = m[k * n + k];
        for i in (k + 1)..n {
            let factor = m[i * n + k] / piv;
            if factor == 0.0 {
                continue;
            }
            m[i * n + k] = 0.0;
            for j in (k + 1)..n {
                m[i * n + j] -= factor * m[k * n + j];
            }
            rhs[i] -= factor * rhs[k];
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= m[i * n + j] * x[j];
        }
        x[i] = sum / m[i * n + i];
    }
    Ok(x)
}

/// Computes the matrix inverse `A^-1` via LU decomposition with partial pivoting.
pub fn lu_inverse(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(SurveyError::DimensionMismatch(
            "lu_inverse dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut inv = vec![0.0; n * n];
    let mut rhs = vec![0.0; n];
    for col in 0..n {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        let sol = lu_solve(a, n, &rhs)?;
        for row in 0..n {
            inv[row * n + col] = sol[row];
        }
    }
    Ok(inv)
}

/// Solves symmetric positive definite `A x = b` via Cholesky factorization `L L^T`.
pub fn cholesky_solve(a: &[f64], n: usize, b: &[f64]) -> Result<Vec<f64>> {
    if a.len() != n * n || b.len() != n {
        return Err(SurveyError::DimensionMismatch(
            "cholesky_solve dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let l = cholesky_factor(a, n)?;
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * y[j];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    Ok(x)
}

/// Computes lower-triangular Cholesky factor `L` of SPD matrix `A`.
pub fn cholesky_factor(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(SurveyError::DimensionMismatch(
            "cholesky_factor dimension mismatch".to_string(),
        ));
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * n + j] + a[j * n + i]);
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(SurveyError::NumericalFailure(
                        "matrix is not positive definite".to_string(),
                    ));
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Computes the inverse of an SPD matrix via Cholesky factorization.
pub fn cholesky_inverse(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(SurveyError::DimensionMismatch(
            "cholesky_inverse dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let l = cholesky_factor(a, n)?;
    let mut linv = vec![0.0; n * n];
    for i in 0..n {
        linv[i * n + i] = 1.0 / l[i * n + i];
        for j in (i + 1)..n {
            let mut s = 0.0;
            for k in i..j {
                s -= l[j * n + k] * linv[k * n + i];
            }
            linv[j * n + i] = s / l[j * n + j];
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for k in j..n {
                s += linv[k * n + i] * linv[k * n + j];
            }
            inv[i * n + j] = s;
            inv[j * n + i] = s;
        }
    }
    Ok(inv)
}

/// Computes eigenvalues and eigenvectors of a real symmetric `n x n` matrix via cyclic Jacobi.
/// Returns `(eigenvalues_desc, eigenvectors_col_major)` where column `j` is the `j`-th eigenvector.
pub fn jacobi_sym_eigen(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.len() != n * n {
        return Err(SurveyError::DimensionMismatch(
            "jacobi_sym_eigen dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut mat = vec![0.0; n * n];
    let mut scale = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let v = 0.5 * (a[i * n + j] + a[j * n + i]);
            if !v.is_finite() {
                return Err(SurveyError::NumericalFailure(
                    "non-finite entry in symmetric matrix".to_string(),
                ));
            }
            mat[i * n + j] = v;
            scale = scale.max(v.abs());
        }
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if scale == 0.0 {
        return Ok((vec![0.0; n], v));
    }
    let tol = 1e-14 * scale;
    let max_sweeps = 100;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(mat[p * n + q].abs());
            }
        }
        if max_off <= tol {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = mat[p * n + q];
                if apq.abs() <= tol {
                    continue;
                }
                let app = mat[p * n + p];
                let aqq = mat[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                mat[p * n + p] = app - t * apq;
                mat[q * n + q] = aqq + t * apq;
                mat[p * n + q] = 0.0;
                mat[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = mat[r * n + p];
                        let arq = mat[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        mat[r * n + p] = nrp;
                        mat[p * n + r] = nrp;
                        mat[r * n + q] = nrq;
                        mat[q * n + r] = nrq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (mat[i * n + i], i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0; n * n];
    for (new_col, &(lam, old_col)) in pairs.iter().enumerate() {
        evals.push(lam);
        for row in 0..n {
            evecs[row * n + new_col] = v[row * n + old_col];
        }
    }
    Ok((evals, evecs))
}

/// Computes the symmetric Moore-Penrose pseudoinverse and its numerical rank.
pub fn sym_pinv(a: &[f64], n: usize, rel_tol: f64) -> Result<(Vec<f64>, usize)> {
    let (evals, evecs) = jacobi_sym_eigen(a, n)?;
    let max_ev = evals.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
    let thresh = max_ev * rel_tol;
    let mut pinv = vec![0.0; n * n];
    let mut rank = 0usize;
    for (k, &lam) in evals.iter().enumerate() {
        if lam.abs() > thresh && lam > 0.0 {
            rank += 1;
            let inv_l = 1.0 / lam;
            for i in 0..n {
                let vik = evecs[i * n + k] * inv_l;
                for j in i..n {
                    let val = vik * evecs[j * n + k];
                    pinv[i * n + j] += val;
                    if i != j {
                        pinv[j * n + i] += val;
                    }
                }
            }
        }
    }
    Ok((pinv, rank))
}

/// Computes generalized eigenvalues of `A^-1 B` where `A` is SPD (`n x n`) and `B` is symmetric (`n x n`).
pub fn generalized_eigen_spd(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n || b.len() != n * n {
        return Err(SurveyError::DimensionMismatch(
            "generalized_eigen_spd dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let (evals_a, evecs_a) = jacobi_sym_eigen(a, n)?;
    let max_a = evals_a.iter().fold(0.0f64, |acc, &x| acc.max(x));
    if max_a <= 0.0 {
        return Err(SurveyError::NumericalFailure(
            "model information matrix is not positive definite".to_string(),
        ));
    }
    let mut a_inv_sqrt = vec![0.0; n * n];
    for (k, &lam) in evals_a.iter().enumerate() {
        if lam <= 1e-12 * max_a {
            return Err(SurveyError::NumericalFailure(
                "singular model submatrix in Rao-Scott test".to_string(),
            ));
        }
        let s = 1.0 / lam.sqrt();
        for i in 0..n {
            for j in i..n {
                let val = evecs_a[i * n + k] * evecs_a[j * n + k] * s;
                a_inv_sqrt[i * n + j] += val;
                if i != j {
                    a_inv_sqrt[j * n + i] += val;
                }
            }
        }
    }
    let sym_m = sandwich_aba_t(&a_inv_sqrt, n, n, b)?;
    let (evals, _) = jacobi_sym_eigen(&sym_m, n)?;
    Ok(evals)
}

/// Complementary error function `erfc(x)` accurate to ~1e-15 across all `f64`.
pub fn erfc_approx(x: f64) -> f64 {
    // Abramowitz & Stegun / Numerical Recipes rational Chebyshev approximation (exact to ~1.2e-7? No, use Cody 1969!)
    cody_erfc(x)
}

/// Error function `erf(x)` accurate to ~1e-15.
pub fn erf_approx(x: f64) -> f64 {
    if x < 0.0 {
        -(1.0 - cody_erfc(-x))
    } else {
        1.0 - cody_erfc(x)
    }
}

fn cody_erfc(x: f64) -> f64 {
    // W. J. Cody (1969) Chebyshev rational approximation for erf/erfc.
    const THRESH: f64 = 0.46875;
    let abs_x = x.abs();
    if abs_x <= THRESH {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e00,
            1.138_641_541_510_501_6e02,
            3.774_852_376_853_02e02,
            3.209_377_589_138_469_5e03,
            1.857_777_061_846_031_5e-01,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e01,
            2.440_246_379_344_441_7e02,
            1.282_616_526_077_372_3e03,
            2.844_236_833_439_171e03,
        ];
        let ysq = abs_x * abs_x;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_val;
    }

    if abs_x <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_701e-01,
            8.883_149_794_388_375e00,
            6.611_919_063_714_163e01,
            2.986_351_381_974_001e02,
            8.819_522_212_417_69e02,
            1.712_047_612_634_070_6e03,
            2.051_078_377_826_071_5e03,
            1.230_339_354_797_997_2e03,
            2.153_115_354_744_038_5e-08,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e01,
            1.176_939_508_913_125e02,
            5.371_811_018_620_099e02,
            1.621_389_574_566_690_2e03,
            3.290_799_235_733_459_6e03,
            4.362_619_090_143_247e03,
            3.439_367_674_143_721_6e03,
            1.230_339_354_803_749_4e03,
        ];
        let mut xnum = C[8] * abs_x;
        let mut xden = abs_x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * abs_x;
            xden = (xden + D[i]) * abs_x;
        }
        let mut res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (abs_x * 16.0).trunc() / 16.0;
        let del = (abs_x - ysq) * (abs_x + ysq);
        res *= (-ysq * ysq).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else {
        if abs_x > 26.6 {
            return if x < 0.0 { 2.0 } else { 0.0 };
        }
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-01,
            3.603_448_999_498_044_4e-01,
            1.257_817_261_112_292_5e-01,
            1.608_378_514_874_228e-02,
            6.587_491_615_298_378e-04,
            1.631_538_713_730_209_8e-02,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822e00,
            1.872_952_849_923_460_5e00,
            5.279_051_029_514_285e-01,
            6.051_834_131_244_132e-02,
            2.335_204_976_268_691_9e-03,
        ];
        let ysq = 1.0 / (abs_x * abs_x);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut res = ysq * (xnum + P[4]) / (xden + Q[4]);
        res = (1.0 / PI.sqrt() - res) / abs_x;
        let ysq2 = (abs_x * 16.0).trunc() / 16.0;
        let del = (abs_x - ysq2) * (abs_x + ysq2);
        res *= (-ysq2 * ysq2).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    }
}

/// Standard normal CDF `Phi(x)`.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * cody_erfc(-x / SQRT_2)
}

/// Standard normal PDF `phi(x)`.
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Standard normal quantile `Phi^-1(p)` for `0 < p < 1`.
pub fn norm_ppf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(SurveyError::InvalidSpec(format!(
            "norm_ppf requires 0 < p < 1, got {p}"
        )));
    }
    // Acklam rational approximation + Newton refinement.
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    let plow = 0.02425;
    let phigh = 1.0 - plow;
    let mut x = if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= phigh {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    for _ in 0..3 {
        let err = norm_cdf(x) - p;
        let pdf = norm_pdf(x);
        if pdf > 0.0 {
            x -= err / pdf;
        }
    }
    Ok(x)
}

/// Natural log of the Gamma function `ln(Gamma(z))` via Lanczos approximation (`z > 0`).
pub fn lgamma(z: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let s = (PI * z).sin();
        return PI.ln() - s.abs().ln() - lgamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized lower incomplete gamma `P(a, x)`.
pub fn gammainc_lower_reg(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..400 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        (sum * (-x + a * x.ln() - lgamma(a)).exp()).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=400 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let q = (h * (-x + a * x.ln() - lgamma(a)).exp()).clamp(0.0, 1.0);
        (1.0 - q).clamp(0.0, 1.0)
    }
}

/// Chi-square upper-tail survival probability `P(X^2_df >= x)`.
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if df <= 0.0 {
        return 0.0;
    }
    (1.0 - gammainc_lower_reg(0.5 * df, 0.5 * x)).clamp(0.0, 1.0)
}

/// Regularized incomplete beta `I_x(a, b)`.
pub fn betainc_reg(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < 1e-30 {
        d = 1e-30;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=300 {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;
        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-14 {
            break;
        }
    }
    h
}

/// Student's t CDF `P(T_df <= t)`.
pub fn t_cdf(t: f64, df: f64) -> f64 {
    if !df.is_finite() || df > 1e8 {
        return norm_cdf(t);
    }
    let x = df / (df + t * t);
    let ib = betainc_reg(0.5 * df, 0.5, x);
    if t >= 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

/// Student's t quantile `qt(p, df)` for `0 < p < 1` and `df > 0`.
pub fn t_ppf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(SurveyError::InvalidSpec(format!(
            "invalid t_ppf arguments p={p}, df={df}"
        )));
    }
    if df > 1e8 {
        return norm_ppf(p);
    }
    if (p - 0.5).abs() < 1e-15 {
        return Ok(0.0);
    }
    let z = norm_ppf(p)?;
    // Cornish-Fisher initial guess + Newton-Raphson.
    let z2 = z * z;
    let mut x = z + (z * (z2 + 1.0)) / (4.0 * df);
    let log_norm_const = lgamma(0.5 * (df + 1.0)) - lgamma(0.5 * df) - 0.5 * (df * PI).ln();
    for _ in 0..30 {
        let err = t_cdf(x, df) - p;
        if err.abs() < 1e-13 {
            break;
        }
        let pdf = (log_norm_const - 0.5 * (df + 1.0) * (1.0 + x * x / df).ln()).exp();
        if pdf <= 1e-30 {
            break;
        }
        let step = err / pdf;
        x -= step;
        if step.abs() <= 1e-13 * x.abs().max(1.0) {
            break;
        }
    }
    Ok(x)
}

/// Upper-tail survival probability `P(F_{df1, df2} >= f)`.
pub fn f_sf(f: f64, df1: f64, df2: f64) -> f64 {
    if f <= 0.0 {
        return 1.0;
    }
    if !df2.is_finite() || df2 > 1e8 {
        return chi2_sf(f * df1, df1);
    }
    let x = df2 / (df2 + df1 * f);
    betainc_reg(0.5 * df2, 0.5 * df1, x).clamp(0.0, 1.0)
}

/// Beta distribution quantile `I_x(a, b) = p` via bisection + Newton-Raphson (used for Korn-Graubard CIs).
pub fn beta_ppf(p: f64, a: f64, b: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || a <= 0.0 || b <= 0.0 {
        return Err(SurveyError::InvalidSpec(format!(
            "invalid beta_ppf args p={p}, a={a}, b={b}"
        )));
    }
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut x = (a / (a + b)).clamp(1e-6, 1.0 - 1e-6);
    let log_b = lgamma(a) + lgamma(b) - lgamma(a + b);
    for _ in 0..80 {
        let cdf = betainc_reg(a, b, x);
        let diff = cdf - p;
        if diff.abs() < 1e-13 {
            break;
        }
        if diff < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_pdf = (a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - log_b;
        let pdf = if log_pdf > -700.0 { log_pdf.exp() } else { 0.0 };
        let next = if pdf > 1e-15 {
            let cand = x - diff / pdf;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 1e-14 {
            x = next;
            break;
        }
        x = next;
    }
    Ok(x)
}

/// Generates a Hadamard matrix of order `m >= min_order` (`m` divisible by 4 or power of 2).
/// Entries are `+1` or `-1`.
pub fn hadamard_matrix(min_order: usize) -> Result<Vec<Vec<i8>>> {
    let target = min_order.max(2);
    if target <= 2 {
        return Ok(vec![vec![1, 1], vec![1, -1]]);
    }
    // Search smallest valid order >= target among powers of 2, Paley I (q+1), or 2^k * Paley I.
    let max_pow2 = target.next_power_of_two();
    let mut best_order = max_pow2;
    let mut best_paley_q: Option<usize> = None;

    for cand in target..max_pow2 {
        if !cand.is_multiple_of(4) {
            continue;
        }
        let mut p2 = 1usize;
        while p2 <= cand {
            if cand.is_multiple_of(p2) {
                let m = cand / p2;
                if m >= 4 && (m - 1) % 4 == 3 && is_prime(m - 1) {
                    best_order = cand;
                    best_paley_q = Some(m - 1);
                    break;
                }
            }
            p2 *= 2;
        }
        if best_paley_q.is_some() {
            break;
        }
    }

    let mut h = if let Some(q) = best_paley_q {
        paley_hadamard(q)
    } else {
        vec![vec![1i8]]
    };

    while h.len() < best_order {
        h = sylvester_double(&h);
    }
    if h.len() != best_order {
        return Err(SurveyError::NumericalFailure(
            "failed constructing Hadamard matrix".to_string(),
        ));
    }
    Ok(h)
}

fn sylvester_double(h: &[Vec<i8>]) -> Vec<Vec<i8>> {
    let n = h.len();
    let mut out = vec![vec![1i8; 2 * n]; 2 * n];
    for i in 0..n {
        for j in 0..n {
            let v = h[i][j];
            out[i][j] = v;
            out[i][j + n] = v;
            out[i + n][j] = v;
            out[i + n][j + n] = -v;
        }
    }
    out
}

fn paley_hadamard(q: usize) -> Vec<Vec<i8>> {
    // q is prime with q % 4 == 3; order is q + 1.
    let n = q + 1;
    let mut jac = vec![0i8; q];
    for (a, slot) in jac.iter_mut().enumerate().skip(1) {
        let mut is_qr = false;
        for x in 1..q {
            if (x * x) % q == a {
                is_qr = true;
                break;
            }
        }
        *slot = if is_qr { 1 } else { -1 };
    }
    let mut h = vec![vec![1i8; n]; n];
    for (i, row) in h.iter_mut().enumerate().skip(1) {
        for (j, cell) in row.iter_mut().enumerate().skip(1) {
            if i == j {
                *cell = -1;
            } else {
                let diff = (i - 1 + q - (j - 1)) % q;
                *cell = jac[diff];
            }
        }
    }
    h
}

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut d = 5usize;
    while d * d <= n {
        if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
            return false;
        }
        d += 6;
    }
    true
}

/// Computes `log(2)` constant re-export helper if needed.
pub fn ln2() -> f64 {
    LN_2
}
