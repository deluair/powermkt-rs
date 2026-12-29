//! Numerical primitives, compensated statistics, dense/sparse linear algebra,
//! special probability functions, and exact monotone LCP solvers.
//!
//! All algorithms are written in pure Rust `std` using strict IEEE-754 `f64`
//! arithmetic with zero external dependencies and zero panicking `unwrap()` calls.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{PowermktError, Result};

/// Neumaier (improved Kahan-Babuška) compensated accumulator for high-precision summation.
///
/// Prevents catastrophic rounding drift when accumulating across 8,760 hours or
/// large Monte Carlo ensembles.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    /// Initialize an empty accumulator equal to `0.0`.
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Add a finite value to the accumulator using Neumaier compensation.
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Return the compensated total.
    pub fn total(&self) -> f64 {
        self.sum + self.compensation
    }

    /// Merge another compensated accumulator into `self`.
    pub fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.compensation);
    }
}

/// Single-pass online summary statistics using Welford's algorithm and Chan's parallel merge.
///
/// Sample variance uses exact Bessel `(n - 1)` degrees-of-freedom correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl Default for WelfordStats {
    fn default() -> Self {
        Self::new()
    }
}

impl WelfordStats {
    /// Create an empty online statistics accumulator.
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Incorporate one observation into the running moments.
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
    }

    /// Combine two independent [`WelfordStats`] accumulators using Chan's parallel formula.
    pub fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other;
            return;
        }
        let na = self.count as f64;
        let nb = other.count as f64;
        let n_tot = na + nb;
        let delta = other.mean - self.mean;
        self.mean += delta * (nb / n_tot);
        self.m2 += other.m2 + delta * delta * (na * nb / n_tot);
        self.count += other.count;
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
    }

    /// Number of observations accumulated.
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Arithmetic mean (`None` if empty).
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Unbiased sample variance with `n - 1` degrees of freedom (`None` if `count < 2`).
    pub fn variance_sample(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2 / ((self.count - 1) as f64)).max(0.0))
        }
    }

    /// Population variance with denominator `n` (`None` if empty).
    pub fn variance_population(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some((self.m2 / (self.count as f64)).max(0.0))
        }
    }

    /// Unbiased sample standard deviation (`None` if `count < 2`).
    pub fn std_dev_sample(&self) -> Option<f64> {
        self.variance_sample().map(f64::sqrt)
    }

    /// Standard error of the sample mean `s / sqrt(n)` (`None` if `count < 2`).
    pub fn std_error(&self) -> Option<f64> {
        self.variance_sample()
            .map(|v| (v / (self.count as f64)).sqrt())
    }

    /// Minimum observed value (`None` if empty).
    pub fn min(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.min)
        }
    }

    /// Maximum observed value (`None` if empty).
    pub fn max(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.max)
        }
    }
}

/// Compute the empirical quantile `p in [0.0, 1.0]` from a slice already sorted in ascending order
/// using Hyndman-Fan Type 7 linear interpolation.
pub fn empirical_quantile_sorted(sorted: &[f64], p: f64) -> Result<f64> {
    if sorted.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "empirical_quantile_sorted",
        });
    }
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(PowermktError::InvalidParameter {
            name: "p",
            value: p,
            reason: "quantile probability must be finite and in [0.0, 1.0]",
        });
    }
    let n = sorted.len();
    if n == 1 {
        return Ok(sorted[0]);
    }
    let h = p * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (h.ceil() as usize).min(n - 1);
    let frac = h - (lo as f64);
    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Numerically stable log-sum-exp `ln(sum_i exp(values[i]))`.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "log_sum_exp",
        });
    }
    let mut max_v = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v.is_nan() {
            return Err(PowermktError::NonFiniteValue {
                context: "log_sum_exp",
                index: idx,
                value: v,
            });
        }
        if v > max_v {
            max_v = v;
        }
    }
    if max_v.is_infinite() {
        return Ok(max_v);
    }
    let mut acc = CompensatedSum::new();
    for &v in values {
        acc.add((v - max_v).exp());
    }
    Ok(max_v + acc.total().ln())
}

/// Compute the inner product `sum_i a[i] * b[i]` over `min(a.len(), b.len())` elements
/// using 4x unrolled independent accumulators for AVX2/NEON auto-vectorization and
/// pairwise rounding accuracy.
#[inline]
pub fn dot_unrolled_4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    let mut rem = 0.0_f64;
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        rem += av * bv;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Compute `sum_i a[i]` using 4x unrolled independent accumulators for AVX2/NEON auto-vectorization.
#[inline]
pub fn sum_unrolled_4(a: &[f64]) -> f64 {
    let (chunks, tail) = a.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for c in chunks {
        s0 += c[0];
        s1 += c[1];
        s2 += c[2];
        s3 += c[3];
    }
    let mut rem = 0.0_f64;
    for &v in tail {
        rem += v;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Compute `sum_i a[i]^2` using 4x unrolled independent accumulators for AVX2/NEON auto-vectorization.
#[inline]
pub fn sum_sq_unrolled_4(a: &[f64]) -> f64 {
    let (chunks, tail) = a.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for c in chunks {
        s0 += c[0] * c[0];
        s1 += c[1] * c[1];
        s2 += c[2] * c[2];
        s3 += c[3] * c[3];
    }
    let mut rem = 0.0_f64;
    for &v in tail {
        rem += v * v;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

#[inline]
pub(crate) fn sum_abs_unrolled_4(a: &[f64]) -> f64 {
    let (chunks, tail) = a.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for c in chunks {
        s0 += c[0].abs();
        s1 += c[1].abs();
        s2 += c[2].abs();
        s3 += c[3].abs();
    }
    let mut rem = 0.0_f64;
    for &v in tail {
        rem += v.abs();
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Update `y[i] += alpha * x[i]` over `min(y.len(), x.len())` elements using 4x unrolling.
#[inline]
pub fn axpy_unrolled_4(y: &mut [f64], alpha: f64, x: &[f64]) {
    if alpha == 0.0 {
        return;
    }
    let n = y.len().min(x.len());
    let (y_chunks, y_rem) = y[..n].as_chunks_mut::<4>();
    let (x_chunks, x_rem) = x[..n].as_chunks::<4>();
    for (yc, xc) in y_chunks.iter_mut().zip(x_chunks.iter()) {
        yc[0] += alpha * xc[0];
        yc[1] += alpha * xc[1];
        yc[2] += alpha * xc[2];
        yc[3] += alpha * xc[3];
    }
    for (yv, &xv) in y_rem.iter_mut().zip(x_rem.iter()) {
        *yv += alpha * xv;
    }
}

#[inline]
pub(crate) fn scale_unrolled_4(y: &mut [f64], alpha: f64) {
    let (chunks, tail) = y.as_chunks_mut::<4>();
    for c in chunks {
        c[0] *= alpha;
        c[1] *= alpha;
        c[2] *= alpha;
        c[3] *= alpha;
    }
    for v in tail {
        *v *= alpha;
    }
}

/// Block-compensated 4x-unrolled inner product combining AVX2/NEON vectorization with Neumaier compensation.
#[inline]
pub(crate) fn compensated_dot_unrolled_4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = CompensatedSum::new();
    for (ac, bc) in a[..n].chunks(256).zip(b[..n].chunks(256)) {
        acc.add(dot_unrolled_4(ac, bc));
    }
    acc.total()
}

/// Block-compensated 4x-unrolled sum combining AVX2/NEON vectorization with Neumaier compensation.
#[inline]
pub(crate) fn compensated_sum_unrolled_4(a: &[f64]) -> f64 {
    let mut acc = CompensatedSum::new();
    for chunk in a.chunks(256) {
        acc.add(sum_unrolled_4(chunk));
    }
    acc.total()
}

/// Block-compensated 4x-unrolled sum of squares combining AVX2/NEON vectorization with Neumaier compensation.
#[inline]
pub(crate) fn compensated_sum_sq_unrolled_4(a: &[f64]) -> f64 {
    let mut acc = CompensatedSum::new();
    for chunk in a.chunks(256) {
        acc.add(sum_sq_unrolled_4(chunk));
    }
    acc.total()
}

/// Row-major dense matrix stored in contiguous `Vec<f64>`.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl DenseMatrix {
    /// Allocate an `nrows x ncols` zero-initialized dense matrix.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows.saturating_mul(ncols)],
        }
    }

    /// Construct an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Construct a matrix from validated row-major storage.
    pub fn from_row_major(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = nrows.saturating_mul(ncols);
        if data.len() != expected {
            return Err(PowermktError::DimensionMismatch {
                expected,
                actual: data.len(),
                context: "DenseMatrix::from_row_major",
            });
        }
        for (idx, &v) in data.iter().enumerate() {
            PowermktError::check_finite(v, "DenseMatrix::data", idx)?;
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Number of rows.
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Contiguous row-major slice view.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Checked element read at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.nrows {
            return Err(PowermktError::DimensionMismatch {
                expected: self.nrows,
                actual: row + 1,
                context: "DenseMatrix::get row",
            });
        }
        if col >= self.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: self.ncols,
                actual: col + 1,
                context: "DenseMatrix::get col",
            });
        }
        Ok(self.data[row * self.ncols + col])
    }

    /// Checked element write at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.nrows {
            return Err(PowermktError::DimensionMismatch {
                expected: self.nrows,
                actual: row + 1,
                context: "DenseMatrix::set row",
            });
        }
        if col >= self.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: self.ncols,
                actual: col + 1,
                context: "DenseMatrix::set col",
            });
        }
        PowermktError::check_finite(value, "DenseMatrix::set", row * self.ncols + col)?;
        self.data[row * self.ncols + col] = value;
        Ok(())
    }

    /// Add `delta` to element `(row, col)` with bounds and finiteness checks.
    pub fn add_at(&mut self, row: usize, col: usize, delta: f64) -> Result<()> {
        let cur = self.get(row, col)?;
        self.set(row, col, cur + delta)
    }

    /// Return the transpose `A^T` using 32x32 cache-blocked tiling for large matrices.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.ncols, self.nrows);
        if self.nrows > 64 && self.ncols > 64 {
            const TB: usize = 32;
            for r0 in (0..self.nrows).step_by(TB) {
                let r_end = (r0 + TB).min(self.nrows);
                for c0 in (0..self.ncols).step_by(TB) {
                    let c_end = (c0 + TB).min(self.ncols);
                    for r in r0..r_end {
                        let src_row = r * self.ncols;
                        for c in c0..c_end {
                            out.data[c * self.nrows + r] = self.data[src_row + c];
                        }
                    }
                }
            }
        } else {
            for r in 0..self.nrows {
                let src_row = r * self.ncols;
                for c in 0..self.ncols {
                    out.data[c * self.nrows + r] = self.data[src_row + c];
                }
            }
        }
        out
    }

    /// Compute the matrix-vector product `y = A x` into a pre-allocated output slice `out`.
    pub fn mat_vec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: self.ncols,
                actual: x.len(),
                context: "DenseMatrix::mat_vec_into x",
            });
        }
        if out.len() != self.nrows {
            return Err(PowermktError::DimensionMismatch {
                expected: self.nrows,
                actual: out.len(),
                context: "DenseMatrix::mat_vec_into out",
            });
        }
        let ncols = self.ncols;
        for (r, slot) in out.iter_mut().enumerate() {
            let row_offset = r * ncols;
            *slot = dot_unrolled_4(&self.data[row_offset..row_offset + ncols], x);
        }
        Ok(())
    }

    /// Compute the matrix-vector product `y = A x`.
    pub fn mat_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.nrows];
        self.mat_vec_into(x, &mut out)?;
        Ok(out)
    }

    /// Compute the matrix-matrix product `C = A B` into a pre-allocated matrix `out`.
    ///
    /// Uses a cache-blocked 4x4 register-tiled micro-kernel when any dimension exceeds 64.
    pub fn mat_mul_into(&self, rhs: &Self, out: &mut Self) -> Result<()> {
        if self.ncols != rhs.nrows {
            return Err(PowermktError::DimensionMismatch {
                expected: self.ncols,
                actual: rhs.nrows,
                context: "DenseMatrix::mat_mul_into",
            });
        }
        if out.nrows != self.nrows || out.ncols != rhs.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: self.nrows * rhs.ncols,
                actual: out.data.len(),
                context: "DenseMatrix::mat_mul_into out",
            });
        }
        out.data.fill(0.0);
        let m = self.nrows;
        let k_dim = self.ncols;
        let n = rhs.ncols;
        if m == 0 || k_dim == 0 || n == 0 {
            return Ok(());
        }

        if m > 64 || k_dim > 64 || n > 64 {
            gemm_blocked_add(&self.data, &rhs.data, &mut out.data, m, k_dim, n, 1.0);
        } else {
            for i in 0..m {
                let a_row = i * k_dim;
                let c_row = i * n;
                let out_row = &mut out.data[c_row..c_row + n];
                for k in 0..k_dim {
                    let aik = self.data[a_row + k];
                    if aik == 0.0 {
                        continue;
                    }
                    let b_row = k * n;
                    axpy_unrolled_4(out_row, aik, &rhs.data[b_row..b_row + n]);
                }
            }
        }
        Ok(())
    }

    /// Compute the matrix-matrix product `C = A B`.
    ///
    /// Dispatches to a cache-blocked 4x4 register-tiled GEMM kernel when any dimension exceeds 64.
    pub fn mat_mul(&self, rhs: &Self) -> Result<Self> {
        if self.ncols != rhs.nrows {
            return Err(PowermktError::DimensionMismatch {
                expected: self.ncols,
                actual: rhs.nrows,
                context: "DenseMatrix::mat_mul",
            });
        }
        let mut out = Self::zeros(self.nrows, rhs.ncols);
        self.mat_mul_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Infinity norm `max_i sum_j |A_{ij}|`.
    pub fn inf_norm(&self) -> f64 {
        let mut max_sum = 0.0_f64;
        let nc = self.ncols;
        for r in 0..self.nrows {
            let base = r * nc;
            let row_sum = sum_abs_unrolled_4(&self.data[base..base + nc]);
            if row_sum > max_sum {
                max_sum = row_sum;
            }
        }
        max_sum
    }

    /// Frobenius norm `sqrt(sum_{i,j} A_{ij}^2)`.
    pub fn frobenius_norm(&self) -> f64 {
        let mut acc = CompensatedSum::new();
        for chunk in self.data.chunks(64) {
            acc.add(sum_sq_unrolled_4(chunk));
        }
        acc.total().sqrt()
    }
}

/// Compressed Sparse Row (CSR) matrix for large sparse power-flow and incidence products.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Build a CSR matrix from validated `(row, col, value)` triplets (summing duplicates).
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut sorted: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for (idx, &(r, c, v)) in triplets.iter().enumerate() {
            if r >= nrows {
                return Err(PowermktError::DimensionMismatch {
                    expected: nrows,
                    actual: r + 1,
                    context: "CsrMatrix::from_triplets row",
                });
            }
            if c >= ncols {
                return Err(PowermktError::DimensionMismatch {
                    expected: ncols,
                    actual: c + 1,
                    context: "CsrMatrix::from_triplets col",
                });
            }
            PowermktError::check_finite(v, "CsrMatrix::from_triplets value", idx)?;
            if v != 0.0 {
                sorted.push((r, c, v));
            }
        }
        sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut row_ptr = vec![0usize; nrows + 1];
        let mut col_idx = Vec::with_capacity(sorted.len());
        let mut values = Vec::with_capacity(sorted.len());

        let mut prev: Option<(usize, usize)> = None;
        for (r, c, v) in sorted {
            if prev == Some((r, c)) {
                if let Some(last) = values.last_mut() {
                    *last += v;
                }
            } else {
                col_idx.push(c);
                values.push(v);
                row_ptr[r + 1] += 1;
                prev = Some((r, c));
            }
        }
        for r in 0..nrows {
            row_ptr[r + 1] += row_ptr[r];
        }
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Number of rows.
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored non-zero entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Compute sparse matrix-vector product `y = A x`.
    pub fn mat_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: self.ncols,
                actual: x.len(),
                context: "CsrMatrix::mat_vec",
            });
        }
        let mut y = vec![0.0; self.nrows];
        for (r, slot) in y.iter_mut().enumerate() {
            let mut acc = CompensatedSum::new();
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc.add(self.values[idx] * x[self.col_idx[idx]]);
            }
            *slot = acc.total();
        }
        Ok(y)
    }
}

/// LU factorization with scaled partial pivoting (`P A = L U`).
#[derive(Debug, Clone, PartialEq)]
pub struct LuFactorization {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
    sign: f64,
}

impl LuFactorization {
    /// Factorize a square matrix `A` from a raw row-major slice into pre-allocated scratch buffers
    /// (`lu_out`, `piv_out`, `row_scale_buf`), eliminating inner-loop heap allocations.
    pub(crate) fn factorize_into_bufs(
        n: usize,
        src: &[f64],
        lu_out: &mut Vec<f64>,
        piv_out: &mut Vec<usize>,
        row_scale_buf: &mut Vec<f64>,
    ) -> Result<f64> {
        if n == 0 {
            return Err(PowermktError::EmptyInput {
                context: "LuFactorization::factorize",
            });
        }
        if src.len() != n * n {
            return Err(PowermktError::DimensionMismatch {
                expected: n * n,
                actual: src.len(),
                context: "LuFactorization::factorize square matrix",
            });
        }
        lu_out.resize(n * n, 0.0);
        lu_out.copy_from_slice(src);
        piv_out.clear();
        piv_out.extend(0..n);
        row_scale_buf.resize(n, 0.0);

        for (r, scale_slot) in row_scale_buf.iter_mut().enumerate().take(n) {
            let mut max_abs = 0.0_f64;
            let row_off = r * n;
            for c in 0..n {
                let v = lu_out[row_off + c].abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
            if max_abs == 0.0 {
                return Err(PowermktError::SingularMatrix {
                    context: "LuFactorization::factorize",
                    pivot_row: r,
                    pivot_abs: 0.0,
                });
            }
            *scale_slot = 1.0 / max_abs;
        }

        let lu = lu_out.as_mut_slice();
        let piv = piv_out.as_mut_slice();
        let row_scale = row_scale_buf.as_mut_slice();
        let mut sign = 1.0;

        if n > 64 {
            const NB: usize = 64;
            let mut u_pack = [0.0_f64; 32 * 64];
            let mut k0 = 0usize;
            while k0 < n {
                let k1 = (k0 + NB).min(n);
                for k in k0..k1 {
                    let mut best_row = k;
                    let mut best_score = 0.0_f64;
                    for r in k..n {
                        let score = lu[r * n + k].abs() * row_scale[r];
                        if score > best_score {
                            best_score = score;
                            best_row = r;
                        }
                    }
                    let pivot_abs = lu[best_row * n + k].abs();
                    if best_score <= 1e-14 || pivot_abs == 0.0 || !pivot_abs.is_finite() {
                        return Err(PowermktError::SingularMatrix {
                            context: "LuFactorization::factorize",
                            pivot_row: k,
                            pivot_abs,
                        });
                    }
                    if best_row != k {
                        let (lo_part, hi_part) = lu.split_at_mut(best_row * n);
                        lo_part[k * n..(k + 1) * n].swap_with_slice(&mut hi_part[..n]);
                        piv.swap(k, best_row);
                        row_scale.swap(k, best_row);
                        sign = -sign;
                    }
                    let pivot = lu[k * n + k];
                    let (top_rows, tail_rows) = lu.split_at_mut((k + 1) * n);
                    let k_tail = &top_rows[k * n + (k + 1)..k * n + k1];
                    for r_idx in 0..(n - (k + 1)) {
                        let r_slice = &mut tail_rows[r_idx * n..(r_idx + 1) * n];
                        let mult = r_slice[k] / pivot;
                        r_slice[k] = mult;
                        axpy_unrolled_4(&mut r_slice[(k + 1)..k1], -mult, k_tail);
                    }
                }

                if k1 < n {
                    for i in (k0 + 1)..k1 {
                        let (prev_rows, cur_and_rest) = lu.split_at_mut(i * n);
                        let (l_part, u_rest) = cur_and_rest.split_at_mut(k1);
                        let u_i = &mut u_rest[..n - k1];
                        for p in k0..i {
                            let mult = l_part[p];
                            if mult != 0.0 {
                                axpy_unrolled_4(u_i, -mult, &prev_rows[p * n + k1..p * n + n]);
                            }
                        }
                    }

                    let (top_lu, bot_lu) = lu.split_at_mut(k1 * n);
                    let m_rem = n - k1;
                    let mut p0 = k0;
                    while p0 < k1 {
                        let pb = (k1 - p0).min(32);
                        let mut j0 = k1;
                        while j0 < n {
                            let nb = (n - j0).min(64);
                            for p in 0..pb {
                                let src_row = &top_lu[(p0 + p) * n + j0..(p0 + p) * n + j0 + nb];
                                u_pack[p * 64..p * 64 + nb].copy_from_slice(src_row);
                            }
                            let nb4 = nb & !3;
                            let mut r = 0usize;
                            while r + 4 <= m_rem {
                                let r0 = r * n;
                                let r1 = (r + 1) * n;
                                let r2 = (r + 2) * n;
                                let r3 = (r + 3) * n;
                                let mut c = 0usize;
                                while c < nb4 {
                                    let mut a0 = [0.0_f64; 4];
                                    let mut a1 = [0.0_f64; 4];
                                    let mut a2 = [0.0_f64; 4];
                                    let mut a3 = [0.0_f64; 4];
                                    for p in 0..pb {
                                        let l0 = bot_lu[r0 + p0 + p];
                                        let l1 = bot_lu[r1 + p0 + p];
                                        let l2 = bot_lu[r2 + p0 + p];
                                        let l3 = bot_lu[r3 + p0 + p];
                                        let bp = p * 64 + c;
                                        let b0 = u_pack[bp];
                                        let b1 = u_pack[bp + 1];
                                        let b2 = u_pack[bp + 2];
                                        let b3 = u_pack[bp + 3];
                                        a0[0] += l0 * b0;
                                        a0[1] += l0 * b1;
                                        a0[2] += l0 * b2;
                                        a0[3] += l0 * b3;
                                        a1[0] += l1 * b0;
                                        a1[1] += l1 * b1;
                                        a1[2] += l1 * b2;
                                        a1[3] += l1 * b3;
                                        a2[0] += l2 * b0;
                                        a2[1] += l2 * b1;
                                        a2[2] += l2 * b2;
                                        a2[3] += l2 * b3;
                                        a3[0] += l3 * b0;
                                        a3[1] += l3 * b1;
                                        a3[2] += l3 * b2;
                                        a3[3] += l3 * b3;
                                    }
                                    let cj = j0 + c;
                                    for lane in 0..4 {
                                        bot_lu[r0 + cj + lane] -= a0[lane];
                                        bot_lu[r1 + cj + lane] -= a1[lane];
                                        bot_lu[r2 + cj + lane] -= a2[lane];
                                        bot_lu[r3 + cj + lane] -= a3[lane];
                                    }
                                    c += 4;
                                }
                                if nb4 < nb {
                                    for p in 0..pb {
                                        let l0 = bot_lu[r0 + p0 + p];
                                        let l1 = bot_lu[r1 + p0 + p];
                                        let l2 = bot_lu[r2 + p0 + p];
                                        let l3 = bot_lu[r3 + p0 + p];
                                        let bp = p * 64;
                                        for cc in nb4..nb {
                                            let bv = u_pack[bp + cc];
                                            bot_lu[r0 + j0 + cc] -= l0 * bv;
                                            bot_lu[r1 + j0 + cc] -= l1 * bv;
                                            bot_lu[r2 + j0 + cc] -= l2 * bv;
                                            bot_lu[r3 + j0 + cc] -= l3 * bv;
                                        }
                                    }
                                }
                                r += 4;
                            }
                            while r < m_rem {
                                let ro = r * n;
                                for p in 0..pb {
                                    let lv = bot_lu[ro + p0 + p];
                                    if lv != 0.0 {
                                        axpy_unrolled_4(
                                            &mut bot_lu[ro + j0..ro + j0 + nb],
                                            -lv,
                                            &u_pack[p * 64..p * 64 + nb],
                                        );
                                    }
                                }
                                r += 1;
                            }
                            j0 += 64;
                        }
                        p0 += 32;
                    }
                }
                k0 = k1;
            }
        } else {
            for k in 0..n {
                let mut best_row = k;
                let mut best_score = 0.0_f64;
                for r in k..n {
                    let score = lu[r * n + k].abs() * row_scale[r];
                    if score > best_score {
                        best_score = score;
                        best_row = r;
                    }
                }
                let pivot_abs = lu[best_row * n + k].abs();
                if best_score <= 1e-14 || pivot_abs == 0.0 || !pivot_abs.is_finite() {
                    return Err(PowermktError::SingularMatrix {
                        context: "LuFactorization::factorize",
                        pivot_row: k,
                        pivot_abs,
                    });
                }
                if best_row != k {
                    let (lo_part, hi_part) = lu.split_at_mut(best_row * n);
                    lo_part[k * n..(k + 1) * n].swap_with_slice(&mut hi_part[..n]);
                    piv.swap(k, best_row);
                    row_scale.swap(k, best_row);
                    sign = -sign;
                }
                let pivot = lu[k * n + k];
                let (top_rows, tail_rows) = lu.split_at_mut((k + 1) * n);
                let k_tail = &top_rows[k * n + (k + 1)..k * n + n];
                for r_idx in 0..(n - (k + 1)) {
                    let r_slice = &mut tail_rows[r_idx * n..(r_idx + 1) * n];
                    let mult = r_slice[k] / pivot;
                    r_slice[k] = mult;
                    axpy_unrolled_4(&mut r_slice[(k + 1)..n], -mult, k_tail);
                }
            }
        }

        Ok(sign)
    }

    /// Solve `A x = rhs` from pre-factorized `(lu, piv)` slices into pre-allocated `y_buf` and `x_out`.
    pub(crate) fn solve_raw_into(
        n: usize,
        lu: &[f64],
        piv: &[usize],
        rhs: &[f64],
        y_buf: &mut [f64],
        x_out: &mut [f64],
    ) {
        for i in 0..n {
            y_buf[i] = rhs[piv[i]] - dot_unrolled_4(&lu[i * n..i * n + i], &y_buf[..i]);
        }
        for i in (0..n).rev() {
            let tail_dot = if i + 1 < n {
                dot_unrolled_4(&lu[i * n + (i + 1)..i * n + n], &x_out[(i + 1)..n])
            } else {
                0.0
            };
            x_out[i] = (y_buf[i] - tail_dot) / lu[i * n + i];
        }
    }

    /// Factorize a square matrix `A` via Gaussian elimination with scaled partial pivoting.
    ///
    /// Uses blocked right-looking LU (`NB = 64`) with 4x4 register-tiled Schur complement
    /// updates when `n > 64`.
    pub fn factorize(a: &DenseMatrix) -> Result<Self> {
        if a.nrows == 0 || a.ncols == 0 {
            return Err(PowermktError::EmptyInput {
                context: "LuFactorization::factorize",
            });
        }
        if a.nrows != a.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: a.nrows,
                actual: a.ncols,
                context: "LuFactorization::factorize square matrix",
            });
        }
        let n = a.nrows;
        let mut lu = Vec::with_capacity(n * n);
        let mut piv = Vec::with_capacity(n);
        let mut row_scale = Vec::with_capacity(n);
        let sign = Self::factorize_into_bufs(n, &a.data, &mut lu, &mut piv, &mut row_scale)?;
        Ok(Self { n, lu, piv, sign })
    }

    /// Solve `A x = rhs` into pre-allocated workspace `y_buf` and output `x_out` with zero allocations.
    pub fn solve_into(&self, rhs: &[f64], y_buf: &mut [f64], x_out: &mut [f64]) -> Result<()> {
        let n = self.n;
        if rhs.len() != n || y_buf.len() != n || x_out.len() != n {
            return Err(PowermktError::DimensionMismatch {
                expected: n,
                actual: rhs.len(),
                context: "LuFactorization::solve_into",
            });
        }
        for i in 0..n {
            y_buf[i] = rhs[self.piv[i]] - dot_unrolled_4(&self.lu[i * n..i * n + i], &y_buf[..i]);
        }
        for i in (0..n).rev() {
            let tail_dot = if i + 1 < n {
                dot_unrolled_4(&self.lu[i * n + (i + 1)..i * n + n], &x_out[(i + 1)..n])
            } else {
                0.0
            };
            x_out[i] = (y_buf[i] - tail_dot) / self.lu[i * n + i];
        }
        Ok(())
    }

    /// Solve `A x = rhs` using forward and backward substitution.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if rhs.len() != self.n {
            return Err(PowermktError::DimensionMismatch {
                expected: self.n,
                actual: rhs.len(),
                context: "LuFactorization::solve",
            });
        }
        let mut y = vec![0.0; self.n];
        let mut x = vec![0.0; self.n];
        self.solve_into(rhs, &mut y, &mut x)?;
        Ok(x)
    }

    /// Determinant `det(A)`.
    pub fn determinant(&self) -> f64 {
        let mut prod = self.sign;
        for i in 0..self.n {
            prod *= self.lu[i * self.n + i];
        }
        prod
    }

    /// Compute the explicit matrix inverse `A^{-1}` using the stored LU factors.
    pub fn inverse(&self) -> Result<DenseMatrix> {
        let n = self.n;
        let mut inv = DenseMatrix::zeros(n, n);
        let mut e = vec![0.0_f64; n];
        let mut y_buf = vec![0.0_f64; n];
        let mut x_buf = vec![0.0_f64; n];
        for col in 0..n {
            e[col] = 1.0;
            self.solve_into(&e, &mut y_buf, &mut x_buf)?;
            e[col] = 0.0;
            for (row, &val) in x_buf.iter().enumerate() {
                inv.data[row * n + col] = val;
            }
        }
        Ok(inv)
    }
}

/// Lower-triangular Cholesky factorization `A = L L^T` for symmetric positive definite matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct CholeskyFactorization {
    n: usize,
    lower: Vec<f64>,
}

impl CholeskyFactorization {
    /// Factorize a symmetric positive definite matrix `A`.
    ///
    /// Uses blocked right-looking Cholesky (`NB = 64`) with a 4x4 register-tiled SYRK
    /// kernel whenever `n > 64`.
    pub fn factorize(a: &DenseMatrix) -> Result<Self> {
        if a.nrows == 0 || a.ncols == 0 {
            return Err(PowermktError::EmptyInput {
                context: "CholeskyFactorization::factorize",
            });
        }
        if a.nrows != a.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: a.nrows,
                actual: a.ncols,
                context: "CholeskyFactorization::factorize square matrix",
            });
        }
        let n = a.nrows;
        let mut lower = vec![0.0; n * n];

        if n > 64 {
            // Copy lower triangle of A into `lower`.
            for i in 0..n {
                lower[i * n..i * n + i + 1].copy_from_slice(&a.data[i * n..i * n + i + 1]);
            }

            const NB: usize = 64;
            let mut j0 = 0usize;
            while j0 < n {
                let j1 = (j0 + NB).min(n);
                let jb = j1 - j0;

                // 1. Unblocked Cholesky on diagonal block L_11 (rows j0..j1, cols j0..j1).
                for i in j0..j1 {
                    let row_diag_tol = 1e-14 * a.data[i * n + i].abs();
                    let i_off = i * n;
                    for j in j0..=i {
                        let sum = lower[i_off + j]
                            - dot_unrolled_4(
                                &lower[i_off + j0..i_off + j],
                                &lower[j * n + j0..j * n + j],
                            );
                        if i == j {
                            if sum <= row_diag_tol || sum <= 0.0 || !sum.is_finite() {
                                return Err(PowermktError::SingularMatrix {
                                    context: "CholeskyFactorization::factorize (not SPD)",
                                    pivot_row: i,
                                    pivot_abs: sum,
                                });
                            }
                            lower[i_off + j] = sum.sqrt();
                        } else {
                            lower[i_off + j] = sum / lower[j * n + j];
                        }
                    }
                }

                if j1 < n {
                    // 2. Triangular solve L_21 * L_11^T = A_21 (rows j1..n, cols j0..j1).
                    for i in j1..n {
                        let i_off = i * n;
                        for j in j0..j1 {
                            let sum = lower[i_off + j]
                                - dot_unrolled_4(
                                    &lower[i_off + j0..i_off + j],
                                    &lower[j * n + j0..j * n + j],
                                );
                            lower[i_off + j] = sum / lower[j * n + j];
                        }
                    }

                    // 3. Blocked symmetric rank-jb update: A_22 -= L_21 * L_21^T (lower triangle).
                    let mut i0 = j1;
                    while i0 < n {
                        let i_end = (i0 + NB).min(n);
                        let mut k0 = j1;
                        while k0 < i_end {
                            let k_end = (k0 + NB).min(i_end);
                            let mut i = i0.max(k0);
                            while i + 4 <= i_end {
                                let ri0 = i * n + j0;
                                let ri1 = (i + 1) * n + j0;
                                let ri2 = (i + 2) * n + j0;
                                let ri3 = (i + 3) * n + j0;
                                let k_lim = k_end.min(i);
                                let mut k = k0;
                                while k + 4 <= k_lim {
                                    let rk0 = k * n + j0;
                                    let rk1 = (k + 1) * n + j0;
                                    let rk2 = (k + 2) * n + j0;
                                    let rk3 = (k + 3) * n + j0;
                                    let mut s0 = [0.0_f64; 4];
                                    let mut s1 = [0.0_f64; 4];
                                    let mut s2 = [0.0_f64; 4];
                                    let mut s3 = [0.0_f64; 4];
                                    for p in 0..jb {
                                        let li0 = lower[ri0 + p];
                                        let li1 = lower[ri1 + p];
                                        let li2 = lower[ri2 + p];
                                        let li3 = lower[ri3 + p];
                                        let lk0 = lower[rk0 + p];
                                        let lk1 = lower[rk1 + p];
                                        let lk2 = lower[rk2 + p];
                                        let lk3 = lower[rk3 + p];
                                        s0[0] += li0 * lk0;
                                        s0[1] += li0 * lk1;
                                        s0[2] += li0 * lk2;
                                        s0[3] += li0 * lk3;
                                        s1[0] += li1 * lk0;
                                        s1[1] += li1 * lk1;
                                        s1[2] += li1 * lk2;
                                        s1[3] += li1 * lk3;
                                        s2[0] += li2 * lk0;
                                        s2[1] += li2 * lk1;
                                        s2[2] += li2 * lk2;
                                        s2[3] += li2 * lk3;
                                        s3[0] += li3 * lk0;
                                        s3[1] += li3 * lk1;
                                        s3[2] += li3 * lk2;
                                        s3[3] += li3 * lk3;
                                    }
                                    for lane in 0..4 {
                                        lower[i * n + k + lane] -= s0[lane];
                                        lower[(i + 1) * n + k + lane] -= s1[lane];
                                        lower[(i + 2) * n + k + lane] -= s2[lane];
                                        lower[(i + 3) * n + k + lane] -= s3[lane];
                                    }
                                    k += 4;
                                }
                                // Handle remaining columns up to diagonal for the 4 rows i..i+4.
                                for r in i..(i + 4) {
                                    let r_off = r * n;
                                    let r_k_end = k_end.min(r + 1);
                                    for kk in k..r_k_end {
                                        let dot = dot_unrolled_4(
                                            &lower[r_off + j0..r_off + j1],
                                            &lower[kk * n + j0..kk * n + j1],
                                        );
                                        lower[r_off + kk] -= dot;
                                    }
                                }
                                i += 4;
                            }
                            while i < i_end {
                                let r_off = i * n;
                                let r_k_end = k_end.min(i + 1);
                                for kk in k0..r_k_end {
                                    let dot = dot_unrolled_4(
                                        &lower[r_off + j0..r_off + j1],
                                        &lower[kk * n + j0..kk * n + j1],
                                    );
                                    lower[r_off + kk] -= dot;
                                }
                                i += 1;
                            }
                            k0 = k_end;
                        }
                        i0 = i_end;
                    }
                }
                j0 = j1;
            }
        } else {
            for i in 0..n {
                let row_diag_tol = 1e-14 * a.data[i * n + i].abs();
                for j in 0..=i {
                    let sum = a.data[i * n + j]
                        - dot_unrolled_4(&lower[i * n..i * n + j], &lower[j * n..j * n + j]);
                    if i == j {
                        if sum <= row_diag_tol || sum <= 0.0 || !sum.is_finite() {
                            return Err(PowermktError::SingularMatrix {
                                context: "CholeskyFactorization::factorize (not SPD)",
                                pivot_row: i,
                                pivot_abs: sum,
                            });
                        }
                        lower[i * n + j] = sum.sqrt();
                    } else {
                        lower[i * n + j] = sum / lower[j * n + j];
                    }
                }
            }
        }
        Ok(Self { n, lower })
    }

    /// Solve `A x = rhs` given `A = L L^T` into pre-allocated buffers `y_buf` and `x_out`.
    ///
    /// Uses contiguous row-oriented AXPY back-substitution on `L^T` to eliminate strided reads.
    pub fn solve_into(&self, rhs: &[f64], y_buf: &mut [f64], x_out: &mut [f64]) -> Result<()> {
        let n = self.n;
        if rhs.len() != n || y_buf.len() != n || x_out.len() != n {
            return Err(PowermktError::DimensionMismatch {
                expected: n,
                actual: rhs.len(),
                context: "CholeskyFactorization::solve_into",
            });
        }
        for i in 0..n {
            let sum = rhs[i] - dot_unrolled_4(&self.lower[i * n..i * n + i], &y_buf[..i]);
            y_buf[i] = sum / self.lower[i * n + i];
        }
        x_out.copy_from_slice(y_buf);
        for j in (0..n).rev() {
            let xj = x_out[j] / self.lower[j * n + j];
            x_out[j] = xj;
            if j > 0 {
                axpy_unrolled_4(&mut x_out[..j], -xj, &self.lower[j * n..j * n + j]);
            }
        }
        Ok(())
    }

    /// Solve `A x = rhs` given `A = L L^T`.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if rhs.len() != self.n {
            return Err(PowermktError::DimensionMismatch {
                expected: self.n,
                actual: rhs.len(),
                context: "CholeskyFactorization::solve",
            });
        }
        let mut y = vec![0.0; self.n];
        let mut x = vec![0.0; self.n];
        self.solve_into(rhs, &mut y, &mut x)?;
        Ok(x)
    }

    /// Natural logarithm of the determinant `ln det(A) = 2 sum_i ln L_{ii}`.
    pub fn log_determinant(&self) -> f64 {
        let mut acc = CompensatedSum::new();
        for i in 0..self.n {
            acc.add(self.lower[i * self.n + i].ln());
        }
        2.0 * acc.total()
    }

    /// Compute the explicit matrix inverse `A^{-1}` using the stored Cholesky factor.
    pub fn inverse(&self) -> Result<DenseMatrix> {
        let n = self.n;
        let mut inv = DenseMatrix::zeros(n, n);
        let mut e = vec![0.0_f64; n];
        let mut y_buf = vec![0.0_f64; n];
        let mut x_buf = vec![0.0_f64; n];
        for col in 0..n {
            e[col] = 1.0;
            self.solve_into(&e, &mut y_buf, &mut x_buf)?;
            e[col] = 0.0;
            for (row, &val) in x_buf.iter().enumerate() {
                inv.data[row * n + col] = val;
            }
        }
        Ok(inv)
    }
}

/// Compact Householder QR factorization `A = Q R` for `m x n` matrices with `m >= n`.
///
/// Stores the `n x n` upper-triangular factor `R` and the `n` Householder reflectors
/// in flat `O(m * n)` contiguous storage (avoiding `O(m^2)` explicit `Q` materialization).
#[derive(Debug, Clone, PartialEq)]
pub struct QrFactorization {
    m: usize,
    n: usize,
    /// Upper-triangular `n x n` factor `R` in row-major order.
    r: Vec<f64>,
    /// Flat column-major storage (`n * m`) of Householder vectors `v_k` in `[k..m]` of column `k`.
    householder_v: Vec<f64>,
    /// Householder scaling factors `beta_k = 2 / ||v_k||_2^2` (length `n`).
    householder_beta: Vec<f64>,
}

impl QrFactorization {
    /// Compute compact Householder QR factorization of `A` (`m >= n`) in `O(m * n^2)` time
    /// and `O(m * n)` memory using 4x-unrolled contiguous column operations and blocked
    /// compact WY panel updates (`NB = 64`) when `n > 64`.
    pub fn factorize(a: &DenseMatrix) -> Result<Self> {
        if a.nrows == 0 || a.ncols == 0 {
            return Err(PowermktError::EmptyInput {
                context: "QrFactorization::factorize",
            });
        }
        if a.nrows < a.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: a.ncols,
                actual: a.nrows,
                context: "QrFactorization::factorize requires nrows >= ncols",
            });
        }
        let m = a.nrows;
        let n = a.ncols;

        // Transpose A into flat column-major storage `cols` (`n * m`) so every Householder
        // reduction and column update operates on contiguous slices via 4x-unrolled SIMD kernels.
        let mut cols = vec![0.0_f64; n * m];
        if m > 64 && n > 64 {
            const TB: usize = 32;
            for i0 in (0..m).step_by(TB) {
                let i_end = (i0 + TB).min(m);
                for j0 in (0..n).step_by(TB) {
                    let j_end = (j0 + TB).min(n);
                    for i in i0..i_end {
                        let row_off = i * n;
                        for j in j0..j_end {
                            cols[j * m + i] = a.data[row_off + j];
                        }
                    }
                }
            }
        } else {
            for i in 0..m {
                let row_off = i * n;
                for j in 0..n {
                    cols[j * m + i] = a.data[row_off + j];
                }
            }
        }

        let mut householder_v = vec![0.0_f64; n * m];
        let mut householder_beta = vec![0.0_f64; n];

        if n > 64 {
            // Blocked Compact WY Householder QR (Schreiber & Van Loan 1989; NB = 64).
            const NB: usize = 64;
            let mut scratch = QrBlockScratch::new(NB);
            let mut k0 = 0usize;
            while k0 < n {
                let k1 = (k0 + NB).min(n);
                let kb = k1 - k0;

                // 1. Unblocked Householder reduction on the kb-column panel k0..k1.
                for k in k0..k1 {
                    let col_k_off = k * m;
                    let norm_sq = sum_sq_unrolled_4(&cols[col_k_off + k..col_k_off + m]);
                    let norm = norm_sq.sqrt();
                    if norm == 0.0 {
                        continue;
                    }
                    let x0 = cols[col_k_off + k];
                    let alpha = if x0 >= 0.0 { -norm } else { norm };

                    let v_col = &mut householder_v[col_k_off + k..col_k_off + m];
                    v_col.copy_from_slice(&cols[col_k_off + k..col_k_off + m]);
                    v_col[0] = x0 - alpha;

                    let v_norm_sq = sum_sq_unrolled_4(v_col);
                    if v_norm_sq == 0.0 {
                        continue;
                    }
                    let beta = 2.0 / v_norm_sq;
                    householder_beta[k] = beta;

                    cols[col_k_off + k] = alpha;
                    cols[col_k_off + k + 1..col_k_off + m].fill(0.0);

                    let v_slice = &householder_v[col_k_off + k..col_k_off + m];
                    for j in (k + 1)..k1 {
                        let col_j = &mut cols[j * m + k..j * m + m];
                        let dot = dot_unrolled_4(v_slice, col_j);
                        axpy_unrolled_4(col_j, -beta * dot, v_slice);
                    }
                }

                if k1 < n {
                    // 2. Assemble upper-triangular kb x kb block reflector factor T (DLARFT).
                    scratch.t_mat[..kb * kb].fill(0.0);
                    for r in 0..kb {
                        let k = k0 + r;
                        let beta_r = householder_beta[k];
                        scratch.t_mat[r * kb + r] = beta_r;
                        if beta_r == 0.0 || r == 0 {
                            continue;
                        }
                        let vr = &householder_v[k * m + k..k * m + m];
                        for p in 0..r {
                            let vp = &householder_v[(k0 + p) * m + k..(k0 + p) * m + m];
                            scratch.tmp_vec[p] = -beta_r * dot_unrolled_4(vp, vr);
                        }
                        // T[0..r, r] = T[0..r, 0..r] * tmp_vec[0..r]
                        for i in 0..r {
                            let mut sum = 0.0_f64;
                            let t_row = i * kb;
                            for p in i..r {
                                sum += scratch.t_mat[t_row + p] * scratch.tmp_vec[p];
                            }
                            scratch.t_mat[t_row + r] = sum;
                        }
                    }

                    // 3. Apply Q_panel^T = I - V * T^T * V^T to trailing column blocks (DLARFB).
                    let mut j0 = k1;
                    while j0 < n {
                        let jb = (n - j0).min(NB);

                        // 3a. W = V^T * C_block (kb x jb)
                        for r in 0..kb {
                            let kr = k0 + r;
                            let vr = &householder_v[kr * m + kr..kr * m + m];
                            let w_row = &mut scratch.w_mat[r * jb..(r + 1) * jb];
                            for (jj, slot) in w_row.iter_mut().enumerate() {
                                let cj = &cols[(j0 + jj) * m + kr..(j0 + jj) * m + m];
                                *slot = dot_unrolled_4(vr, cj);
                            }
                        }

                        // 3b. Z = T^T * W (kb x jb, where T^T is lower triangular)
                        scratch.z_mat[..kb * jb].fill(0.0);
                        for r in 0..kb {
                            let z_row = &mut scratch.z_mat[r * jb..(r + 1) * jb];
                            for p in 0..=r {
                                let tp_r = scratch.t_mat[p * kb + r];
                                if tp_r != 0.0 {
                                    axpy_unrolled_4(
                                        z_row,
                                        tp_r,
                                        &scratch.w_mat[p * jb..(p + 1) * jb],
                                    );
                                }
                            }
                        }

                        // 3c. C_block -= V * Z in cache-friendly row strips (row_strip = 256)
                        const ROW_STRIP: usize = 256;
                        let mut i0 = k0;
                        while i0 < m {
                            let i_end = (i0 + ROW_STRIP).min(m);
                            for jj in 0..jb {
                                let col_base = (j0 + jj) * m;
                                for r in 0..kb {
                                    let z_rj = scratch.z_mat[r * jb + jj];
                                    if z_rj == 0.0 {
                                        continue;
                                    }
                                    let kr = k0 + r;
                                    if kr >= i_end {
                                        break;
                                    }
                                    let r_start = i0.max(kr);
                                    let v_base = kr * m;
                                    axpy_unrolled_4(
                                        &mut cols[col_base + r_start..col_base + i_end],
                                        -z_rj,
                                        &householder_v[v_base + r_start..v_base + i_end],
                                    );
                                }
                            }
                            i0 = i_end;
                        }

                        j0 += jb;
                    }
                }
                k0 = k1;
            }
        } else {
            for k in 0..n {
                let col_k_off = k * m;
                let norm_sq = sum_sq_unrolled_4(&cols[col_k_off + k..col_k_off + m]);
                let norm = norm_sq.sqrt();
                if norm == 0.0 {
                    continue;
                }
                let x0 = cols[col_k_off + k];
                let alpha = if x0 >= 0.0 { -norm } else { norm };

                let v_col = &mut householder_v[col_k_off + k..col_k_off + m];
                v_col.copy_from_slice(&cols[col_k_off + k..col_k_off + m]);
                v_col[0] = x0 - alpha;

                let v_norm_sq = sum_sq_unrolled_4(v_col);
                if v_norm_sq == 0.0 {
                    continue;
                }
                let beta = 2.0 / v_norm_sq;
                householder_beta[k] = beta;

                // Update column k directly: diagonal becomes alpha, subdiagonal zeroed.
                cols[col_k_off + k] = alpha;
                cols[col_k_off + k + 1..col_k_off + m].fill(0.0);

                // Apply reflector H_k = I - beta * v * v^T from the left to trailing columns j in (k+1)..n.
                let v_slice = &householder_v[col_k_off + k..col_k_off + m];
                for j in (k + 1)..n {
                    let col_j = &mut cols[j * m + k..j * m + m];
                    let dot = dot_unrolled_4(v_slice, col_j);
                    axpy_unrolled_4(col_j, -beta * dot, v_slice);
                }
            }
        }

        // Extract upper-triangular n x n R in row-major order.
        let mut r = vec![0.0_f64; n * n];
        for row in 0..n {
            for col in row..n {
                r[row * n + col] = cols[col * m + row];
            }
        }

        Ok(Self {
            m,
            n,
            r,
            householder_v,
            householder_beta,
        })
    }

    /// Solve least-squares problem `min_x ||A x - b||_2` in `O(m * n)` time without forming `Q`.
    pub fn solve_least_squares(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.m {
            return Err(PowermktError::DimensionMismatch {
                expected: self.m,
                actual: b.len(),
                context: "QrFactorization::solve_least_squares",
            });
        }
        // Compute y = Q^T b by sequentially applying H_k = I - beta_k v_k v_k^T for k = 0..n.
        let mut qtb = b.to_vec();
        for k in 0..self.n {
            let beta = self.householder_beta[k];
            if beta == 0.0 {
                continue;
            }
            let v_slice = &self.householder_v[k * self.m + k..k * self.m + self.m];
            let sub = &mut qtb[k..self.m];
            let dot = compensated_dot_unrolled_4(v_slice, sub);
            axpy_unrolled_4(sub, -beta * dot, v_slice);
        }

        // Back-substitute R[0..n, 0..n] x = qtb[0..n] with scale-invariant rank check.
        let r_scale = (0..self.n)
            .map(|j| self.r[j * self.n + j].abs())
            .fold(0.0_f64, f64::max);
        let r_tol = 1e-14 * r_scale;
        let mut x = vec![0.0; self.n];
        for i in (0..self.n).rev() {
            let tail_dot = if i + 1 < self.n {
                dot_unrolled_4(
                    &self.r[i * self.n + (i + 1)..i * self.n + self.n],
                    &x[(i + 1)..self.n],
                )
            } else {
                0.0
            };
            let diag = self.r[i * self.n + i];
            if r_scale == 0.0 || diag.abs() <= r_tol || !diag.is_finite() {
                return Err(PowermktError::SingularMatrix {
                    context: "QrFactorization::solve_least_squares",
                    pivot_row: i,
                    pivot_abs: diag.abs(),
                });
            }
            x[i] = (qtb[i] - tail_dot) / diag;
        }
        Ok(x)
    }
}

/// Reusable scratch buffers for blocked compact WY QR panel factorizations.
struct QrBlockScratch {
    t_mat: Vec<f64>,
    w_mat: Vec<f64>,
    z_mat: Vec<f64>,
    tmp_vec: Vec<f64>,
}

impl QrBlockScratch {
    fn new(nb: usize) -> Self {
        Self {
            t_mat: vec![0.0_f64; nb * nb],
            w_mat: vec![0.0_f64; nb * nb],
            z_mat: vec![0.0_f64; nb * nb],
            tmp_vec: vec![0.0_f64; nb],
        }
    }
}

/// Cache-blocked 4x4 register-tiled GEMM kernel: `C += alpha * A * B` (row-major `m x k` by `k x n`).
///
/// Packs `B` tiles (`32 x 64`, 16 KiB) onto the stack so every inner micro-kernel stays L1-resident
/// with zero heap allocations and zero `unsafe` code.
fn gemm_blocked_add(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    k_dim: usize,
    n: usize,
    alpha: f64,
) {
    const TK: usize = 32;
    const TN: usize = 64;
    let mut b_pack = [0.0_f64; TK * TN];

    let mut j0 = 0usize;
    while j0 < n {
        let nb = (n - j0).min(TN);
        let nb4 = nb & !3;
        let mut k0 = 0usize;
        while k0 < k_dim {
            let kb = (k_dim - k0).min(TK);
            // Pack B[k0..k0+kb, j0..j0+nb] into contiguous L1-resident tile.
            for p in 0..kb {
                let src = &b[(k0 + p) * n + j0..(k0 + p) * n + j0 + nb];
                let dst = &mut b_pack[p * TN..p * TN + nb];
                if alpha == 1.0 {
                    dst.copy_from_slice(src);
                } else {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = alpha * s;
                    }
                }
            }

            let mut i = 0usize;
            while i + 4 <= m {
                let a0_off = i * k_dim + k0;
                let a1_off = (i + 1) * k_dim + k0;
                let a2_off = (i + 2) * k_dim + k0;
                let a3_off = (i + 3) * k_dim + k0;
                let c0_off = i * n + j0;
                let c1_off = (i + 1) * n + j0;
                let c2_off = (i + 2) * n + j0;
                let c3_off = (i + 3) * n + j0;

                let mut col = 0usize;
                while col < nb4 {
                    let mut acc0 = [0.0_f64; 4];
                    let mut acc1 = [0.0_f64; 4];
                    let mut acc2 = [0.0_f64; 4];
                    let mut acc3 = [0.0_f64; 4];
                    for p in 0..kb {
                        let av0 = a[a0_off + p];
                        let av1 = a[a1_off + p];
                        let av2 = a[a2_off + p];
                        let av3 = a[a3_off + p];
                        let bp = p * TN + col;
                        let bv0 = b_pack[bp];
                        let bv1 = b_pack[bp + 1];
                        let bv2 = b_pack[bp + 2];
                        let bv3 = b_pack[bp + 3];
                        acc0[0] += av0 * bv0;
                        acc0[1] += av0 * bv1;
                        acc0[2] += av0 * bv2;
                        acc0[3] += av0 * bv3;
                        acc1[0] += av1 * bv0;
                        acc1[1] += av1 * bv1;
                        acc1[2] += av1 * bv2;
                        acc1[3] += av1 * bv3;
                        acc2[0] += av2 * bv0;
                        acc2[1] += av2 * bv1;
                        acc2[2] += av2 * bv2;
                        acc2[3] += av2 * bv3;
                        acc3[0] += av3 * bv0;
                        acc3[1] += av3 * bv1;
                        acc3[2] += av3 * bv2;
                        acc3[3] += av3 * bv3;
                    }
                    for lane in 0..4 {
                        c[c0_off + col + lane] += acc0[lane];
                        c[c1_off + col + lane] += acc1[lane];
                        c[c2_off + col + lane] += acc2[lane];
                        c[c3_off + col + lane] += acc3[lane];
                    }
                    col += 4;
                }
                if nb4 < nb {
                    for p in 0..kb {
                        let av0 = a[a0_off + p];
                        let av1 = a[a1_off + p];
                        let av2 = a[a2_off + p];
                        let av3 = a[a3_off + p];
                        let bp = p * TN;
                        for cc in nb4..nb {
                            let bv = b_pack[bp + cc];
                            c[c0_off + cc] += av0 * bv;
                            c[c1_off + cc] += av1 * bv;
                            c[c2_off + cc] += av2 * bv;
                            c[c3_off + cc] += av3 * bv;
                        }
                    }
                }
                i += 4;
            }

            while i < m {
                let a_off = i * k_dim + k0;
                let c_row = &mut c[i * n + j0..i * n + j0 + nb];
                for p in 0..kb {
                    let av = a[a_off + p];
                    if av != 0.0 {
                        axpy_unrolled_4(c_row, av, &b_pack[p * TN..p * TN + nb]);
                    }
                }
                i += 1;
            }

            k0 += kb;
        }
        j0 += nb;
    }
}

/// Eigen-decomposition of a real symmetric matrix via cyclic Jacobi rotations.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in ascending order.
    pub eigenvalues: Vec<f64>,
    /// Columns are the corresponding orthonormal eigenvectors.
    pub eigenvectors: DenseMatrix,
}

impl SymmetricEigen {
    /// Compute eigenvalues and orthonormal eigenvectors of a symmetric `n x n` matrix.
    pub fn compute(a: &DenseMatrix, max_sweeps: usize, tol: f64) -> Result<Self> {
        if a.nrows == 0 || a.ncols == 0 {
            return Err(PowermktError::EmptyInput {
                context: "SymmetricEigen::compute",
            });
        }
        if a.nrows != a.ncols {
            return Err(PowermktError::DimensionMismatch {
                expected: a.nrows,
                actual: a.ncols,
                context: "SymmetricEigen::compute square matrix",
            });
        }
        PowermktError::check_finite(tol, "SymmetricEigen::tol", 0)?;
        if tol <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "tol",
                value: tol,
                reason: "Jacobi tolerance must be strictly positive",
            });
        }
        if max_sweeps == 0 {
            return Err(PowermktError::InvalidParameter {
                name: "max_sweeps",
                value: 0.0,
                reason: "max_sweeps must be >= 1",
            });
        }
        let n = a.nrows;
        let mut d = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                d[i * n + j] = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
            }
        }
        let mut v = DenseMatrix::identity(n);
        let mut final_max_off = 0.0_f64;

        for _sweep in 0..max_sweeps {
            let mut max_off = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    let val = d[p * n + q].abs();
                    if val > max_off {
                        max_off = val;
                    }
                }
            }
            final_max_off = max_off;
            if max_off <= tol {
                break;
            }
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = d[p * n + q];
                    if apq.abs() <= tol * 0.1 {
                        continue;
                    }
                    let app = d[p * n + p];
                    let aqq = d[q * n + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    d[p * n + p] = app - t * apq;
                    d[q * n + q] = aqq + t * apq;
                    d[p * n + q] = 0.0;
                    d[q * n + p] = 0.0;

                    for r in 0..n {
                        if r != p && r != q {
                            let drp = d[r * n + p];
                            let drq = d[r * n + q];
                            let new_p = c * drp - s * drq;
                            let new_q = s * drp + c * drq;
                            d[r * n + p] = new_p;
                            d[p * n + r] = new_p;
                            d[r * n + q] = new_q;
                            d[q * n + r] = new_q;
                        }
                    }
                    for r in 0..n {
                        let vrp = v.data[r * n + p];
                        let vrq = v.data[r * n + q];
                        v.data[r * n + p] = c * vrp - s * vrq;
                        v.data[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }

        let mut post_max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let val = d[p * n + q].abs();
                if val > post_max_off {
                    post_max_off = val;
                }
            }
        }
        let diag_scale = (0..n).map(|i| d[i * n + i].abs()).fold(0.0_f64, f64::max);
        if post_max_off > tol * (1.0 + diag_scale) && final_max_off > tol {
            return Err(PowermktError::NonConvergence {
                algorithm: "SymmetricEigen::compute",
                iterations: max_sweeps,
                residual: post_max_off,
                tolerance: tol,
            });
        }

        let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (d[i * n + i], i)).collect();
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));

        let mut eigenvalues = Vec::with_capacity(n);
        let mut eigenvectors = DenseMatrix::zeros(n, n);
        for (new_col, &(lam, old_col)) in pairs.iter().enumerate() {
            eigenvalues.push(lam);
            for r in 0..n {
                eigenvectors.data[r * n + new_col] = v.data[r * n + old_col];
            }
        }

        Ok(Self {
            eigenvalues,
            eigenvectors,
        })
    }
}

/// Natural logarithm of the Gamma function `ln Gamma(x)` for `x > 0` (Lanczos approximation, 1e-14 accuracy).
pub fn ln_gamma(x: f64) -> Result<f64> {
    PowermktError::check_finite(x, "ln_gamma::x", 0)?;
    if x <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "x",
            value: x,
            reason: "ln_gamma requires strictly positive x",
        });
    }
    const COEFFS: [f64; 9] = [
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
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + (i as f64));
    }
    let t = z + 7.5;
    Ok(0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Error function `erf(x)` accurate to ~1.5e-15 across all real `x`.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax >= 6.0 {
        return sign;
    }
    // Use regularized lower incomplete gamma: erf(x) = P(1/2, x^2)
    let p = regularized_lower_gamma_unchecked(0.5, ax * ax);
    sign * p
}

/// Complementary error function `erfc(x) = 1 - erf(x)` evaluated directly without
/// catastrophic cancellation in the extreme right tail (accurate down to `~1e-300`).
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < 0.0 {
        return (2.0 - erfc(-x)).clamp(0.0, 2.0);
    }
    if x >= 27.5 {
        return 0.0;
    }
    regularized_upper_gamma_unchecked(0.5, x * x)
}

/// Standard normal cumulative distribution function `Phi(x)` without left-tail cancellation.
pub fn normal_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        0.5 * (1.0 + erf(x * FRAC_1_SQRT_2))
    } else {
        0.5 * erfc((-x) * FRAC_1_SQRT_2)
    }
}

/// Standard normal inverse CDF (Acklam's rational approximation + 2 Halley refinement steps, ~1e-15).
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(PowermktError::InvalidParameter {
            name: "p",
            value: p,
            reason: "normal_inv_cdf probability must lie strictly in (0, 1)",
        });
    }
    if p == 0.5 {
        return Ok(0.0);
    }
    if p > 0.5 {
        return Ok(-normal_inv_cdf(1.0 - p)?);
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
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
    const P_LOW: f64 = 0.02425;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    };

    // Two Halley refinement steps on the cancellation-free left tail (p <= 0.5).
    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();
    for _ in 0..2 {
        let err = normal_cdf(x) - p;
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if pdf > 0.0 && pdf.is_finite() {
            let u = err / pdf;
            let denom = 1.0 + 0.5 * x * u;
            if denom.abs() > 1e-12 {
                x -= u / denom;
            }
        }
    }
    Ok(x)
}

/// Regularized lower incomplete gamma function `P(a, x) = gamma(a, x) / Gamma(a)`.
pub fn regularized_lower_gamma(a: f64, x: f64) -> Result<f64> {
    PowermktError::check_finite(a, "regularized_lower_gamma::a", 0)?;
    PowermktError::check_finite(x, "regularized_lower_gamma::x", 0)?;
    if a <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "a",
            value: a,
            reason: "shape parameter a must be strictly positive",
        });
    }
    if x < 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "x",
            value: x,
            reason: "argument x must be non-negative",
        });
    }
    Ok(regularized_lower_gamma_unchecked(a, x))
}

fn regularized_lower_gamma_series(a: f64, x: f64, lg_a: f64) -> f64 {
    let max_iter = (400 + (20.0 * a.sqrt()) as usize).min(100_000);
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..max_iter {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() < sum.abs() * 1e-15 {
            break;
        }
    }
    let log_pref = -x + a * x.ln() - lg_a;
    if log_pref < -745.0 {
        0.0
    } else {
        (sum * log_pref.exp()).clamp(0.0, 1.0)
    }
}

fn regularized_upper_gamma_cf(a: f64, x: f64, lg_a: f64) -> f64 {
    let max_iter = (400 + (20.0 * a.sqrt()) as usize).min(100_000);
    let fpmin = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / fpmin;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=max_iter {
        let an = -(i as f64) * ((i as f64) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = b + an / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    let log_pref = -x + a * x.ln() - lg_a;
    if log_pref < -745.0 {
        0.0
    } else {
        (log_pref.exp() * h).clamp(0.0, 1.0)
    }
}

fn regularized_lower_gamma_unchecked(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let lg_a = ln_gamma(a).unwrap_or(0.0);
    if x < a + 1.0 {
        regularized_lower_gamma_series(a, x, lg_a)
    } else {
        (1.0 - regularized_upper_gamma_cf(a, x, lg_a)).clamp(0.0, 1.0)
    }
}

fn regularized_upper_gamma_unchecked(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let lg_a = ln_gamma(a).unwrap_or(0.0);
    if x < a + 1.0 {
        (1.0 - regularized_lower_gamma_series(a, x, lg_a)).clamp(0.0, 1.0)
    } else {
        regularized_upper_gamma_cf(a, x, lg_a)
    }
}

/// Regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`, `a > 0`, `b > 0`.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    PowermktError::check_finite(x, "regularized_incomplete_beta::x", 0)?;
    PowermktError::check_finite(a, "regularized_incomplete_beta::a", 0)?;
    PowermktError::check_finite(b, "regularized_incomplete_beta::b", 0)?;
    if !(0.0..=1.0).contains(&x) {
        return Err(PowermktError::InvalidParameter {
            name: "x",
            value: x,
            reason: "x must lie in [0, 1]",
        });
    }
    if a <= 0.0 || b <= 0.0 {
        return Err(PowermktError::InvalidDomain {
            message: "regularized_incomplete_beta requires a > 0 and b > 0".to_string(),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(a, b, x) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0))
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let max_iter = (400 + (20.0 * (a + b).sqrt()) as usize).min(100_000);
    let fpmin = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=max_iter {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// Chi-squared cumulative distribution function `P(X <= x)` for `df > 0`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if x <= 0.0 {
        PowermktError::check_finite(x, "chi2_cdf::x", 0)?;
        PowermktError::check_finite(df, "chi2_cdf::df", 0)?;
        if df <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "df",
                value: df,
                reason: "chi-squared df must be strictly positive",
            });
        }
        return Ok(0.0);
    }
    regularized_lower_gamma(0.5 * df, 0.5 * x)
}

/// Student-t cumulative distribution function `P(T <= t)` for `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    PowermktError::check_finite(t, "student_t_cdf::t", 0)?;
    PowermktError::check_finite(df, "student_t_cdf::df", 0)?;
    if df <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "df",
            value: df,
            reason: "Student-t df must be strictly positive",
        });
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let r = t / df.sqrt();
    let x = if r.abs() > 1e150 {
        0.0
    } else {
        1.0 / (1.0 + r * r)
    };
    let ib = regularized_incomplete_beta(x, 0.5 * df, 0.5)?;
    if t > 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Snedecor F cumulative distribution function `P(F <= f)` for `d1 > 0`, `d2 > 0`.
pub fn f_cdf(f_stat: f64, d1: f64, d2: f64) -> Result<f64> {
    PowermktError::check_finite(f_stat, "f_cdf::f_stat", 0)?;
    PowermktError::check_finite(d1, "f_cdf::d1", 0)?;
    PowermktError::check_finite(d2, "f_cdf::d2", 0)?;
    if d1 <= 0.0 || d2 <= 0.0 {
        return Err(PowermktError::InvalidDomain {
            message: "F distribution degrees of freedom must be strictly positive".to_string(),
        });
    }
    if f_stat <= 0.0 {
        return Ok(0.0);
    }
    let x = (d1 * f_stat) / (d1 * f_stat + d2);
    regularized_incomplete_beta(x, 0.5 * d1, 0.5 * d2)
}

/// Two-sided p-value from a standard normal z-statistic without tail cancellation.
pub fn two_sided_z_pvalue(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    erfc(z.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0)
}

/// Two-sided p-value from a Student-t statistic with `df` degrees of freedom without tail cancellation.
pub fn two_sided_t_pvalue(t: f64, df: f64) -> Result<f64> {
    PowermktError::check_finite(t, "two_sided_t_pvalue::t", 0)?;
    PowermktError::check_finite(df, "two_sided_t_pvalue::df", 0)?;
    if df <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "df",
            value: df,
            reason: "Student-t df must be strictly positive",
        });
    }
    if t == 0.0 {
        return Ok(1.0);
    }
    let r = t / df.sqrt();
    let x = if r.abs() > 1e150 {
        0.0
    } else {
        1.0 / (1.0 + r * r)
    };
    let ib = regularized_incomplete_beta(x, 0.5 * df, 0.5)?;
    Ok(ib.clamp(0.0, 1.0))
}

/// Linear Complementarity Problem `LCP(M, q)`: find `z >= 0` such that
/// `w = M z + q >= 0` and `z^T w = 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct LcpProblem {
    /// Square `n x n` complementarity matrix `M`.
    pub m: DenseMatrix,
    /// Constant vector `q` of length `n`.
    pub q: Vec<f64>,
}

impl LcpProblem {
    /// Validate dimensions and finiteness of `M` and `q`.
    pub fn validate(&self) -> Result<()> {
        let n = self.m.nrows();
        if n == 0 {
            return Err(PowermktError::EmptyInput {
                context: "LcpProblem::m",
            });
        }
        if self.m.ncols() != n {
            return Err(PowermktError::DimensionMismatch {
                expected: n,
                actual: self.m.ncols(),
                context: "LcpProblem::m square matrix",
            });
        }
        if self.q.len() != n {
            return Err(PowermktError::DimensionMismatch {
                expected: n,
                actual: self.q.len(),
                context: "LcpProblem::q",
            });
        }
        for (idx, &v) in self.q.iter().enumerate() {
            PowermktError::check_finite(v, "LcpProblem::q", idx)?;
        }
        Ok(())
    }

    /// Compute the natural-map KKT complementarity residual `max_i |min(z_i, (Mz + q)_i)|`.
    pub fn natural_residual(&self, z: &[f64]) -> Result<f64> {
        self.validate()?;
        let mut mz = vec![0.0_f64; z.len()];
        self.natural_residual_unchecked(z, &mut mz)
    }

    #[inline]
    fn natural_residual_unchecked(&self, z: &[f64], mz_buf: &mut [f64]) -> Result<f64> {
        self.m.mat_vec_into(z, mz_buf)?;
        let mut max_res = 0.0_f64;
        for i in 0..z.len() {
            let wi = mz_buf[i] + self.q[i];
            let res = z[i].min(wi).abs();
            if res > max_res {
                max_res = res;
            }
        }
        Ok(max_res)
    }
}

/// Algorithm selector for solving [`LcpProblem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LcpMethod {
    /// Lemke's complementary pivoting algorithm with lexicographic anti-cycling.
    Lemke,
    /// Projected Gauss-Seidel / extragradient iterative complementarity solver.
    ProjectedGaussSeidel,
}

/// Solver configuration for [`solve_lcp`].
#[derive(Debug, Clone, PartialEq)]
pub struct LcpConfig {
    /// Choice of complementarity algorithm.
    pub method: LcpMethod,
    /// Maximum pivot steps (Lemke) or sweeps (PGS).
    pub max_iterations: usize,
    /// Target infinity-norm natural-map KKT residual.
    pub tolerance: f64,
    /// Over/under-relaxation parameter `omega in (0, 2)` for PGS.
    pub relaxation: f64,
    /// Minimum pivot magnitude threshold for Lemke's tableau.
    pub pivot_tolerance: f64,
}

impl Default for LcpConfig {
    fn default() -> Self {
        Self {
            method: LcpMethod::Lemke,
            max_iterations: 10_000,
            tolerance: 1e-11,
            relaxation: 1.0,
            pivot_tolerance: 1e-13,
        }
    }
}

/// Solution returned by [`solve_lcp`].
#[derive(Debug, Clone, PartialEq)]
pub struct LcpSolution {
    /// Primal/dual solution vector `z >= 0`.
    pub z: Vec<f64>,
    /// Slack vector `w = M z + q >= 0`.
    pub w: Vec<f64>,
    /// Achieved natural-map KKT residual `max_i |min(z_i, w_i)|`.
    pub residual: f64,
    /// Pivots or sweeps executed.
    pub iterations: usize,
    /// Whether `residual <= tolerance`.
    pub converged: bool,
}

/// Solve an [`LcpProblem`] using the configured algorithm.
pub fn solve_lcp(problem: &LcpProblem, config: &LcpConfig) -> Result<LcpSolution> {
    problem.validate()?;
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "tolerance",
            value: config.tolerance,
            reason: "LCP tolerance must be finite and strictly positive",
        });
    }
    if !config.relaxation.is_finite() || config.relaxation <= 0.0 || config.relaxation >= 2.0 {
        return Err(PowermktError::InvalidParameter {
            name: "relaxation",
            value: config.relaxation,
            reason: "LCP relaxation parameter must lie in (0, 2)",
        });
    }

    // Trivial solution check: if q >= 0, then z = 0, w = q is exact.
    if problem.q.iter().all(|&qi| qi >= -config.tolerance) {
        let n = problem.q.len();
        let z = vec![0.0; n];
        let w = problem.q.clone();
        let residual = problem.natural_residual(&z)?;
        return Ok(LcpSolution {
            z,
            w,
            residual,
            iterations: 0,
            converged: residual <= config.tolerance,
        });
    }

    match config.method {
        LcpMethod::Lemke => solve_lcp_lemke(problem, config),
        LcpMethod::ProjectedGaussSeidel => solve_lcp_pgs(problem, config),
    }
}

/// Lemke's complementary pivoting algorithm with lexicographic anti-cycling (Cottle, Pang & Stone 1992).
fn solve_lcp_lemke(problem: &LcpProblem, config: &LcpConfig) -> Result<LcpSolution> {
    let n = problem.q.len();
    // Try standard covering vector d = 1 first; if degenerate secondary ray occurs, retry with
    // slight positive perturbation d_i = 1 + 1e-3 * (i+1)/n.
    let covering_variants = [false, true];
    let mut last_err = None;

    for use_perturbed_d in covering_variants {
        let d: Vec<f64> = if use_perturbed_d {
            (0..n)
                .map(|i| 1.0 + 1e-3 * ((i + 1) as f64) / (n as f64))
                .collect()
        } else {
            vec![1.0; n]
        };
        match run_lemke_with_covering(problem, config, &d) {
            Ok(sol) => return Ok(sol),
            Err(e) => last_err = Some(e),
        }
    }

    Err(
        last_err.unwrap_or_else(|| PowermktError::InfeasibleProblem {
            context: "solve_lcp_lemke",
            detail: "Lemke algorithm terminated on a secondary ray".to_string(),
        }),
    )
}

fn run_lemke_with_covering(
    problem: &LcpProblem,
    config: &LcpConfig,
    covering: &[f64],
) -> Result<LcpSolution> {
    let n = problem.q.len();
    let z0_col = 2 * n;
    let rhs_col = 2 * n + 1;
    let ncols = 2 * n + 2;

    // Tableau layout: [I_n | -M | -d | q]
    // Note: columns 0..n always equal B^{-1}, providing the exact lexicographic perturbation matrix.
    let mut tab = vec![0.0_f64; n * ncols];
    for i in 0..n {
        let row_off = i * ncols;
        tab[row_off + i] = 1.0;
        for j in 0..n {
            tab[row_off + n + j] = -problem.m.as_slice()[i * n + j];
        }
        tab[row_off + z0_col] = -covering[i];
        tab[row_off + rhs_col] = problem.q[i];
    }

    // basis[i] stores the variable index in row i:
    //   0..n    => w_0..w_{n-1}
    //   n..2n   => z_0..z_{n-1}
    //   2n      => artificial z_0
    let mut basis: Vec<usize> = (0..n).collect();

    // Initial pivot: choose row r minimizing q_i / d_i (lexicographically using B^{-1} = I_n).
    let mut init_row = 0usize;
    let mut min_ratio = f64::INFINITY;
    for i in 0..n {
        let ratio = tab[i * ncols + rhs_col] / covering[i];
        if ratio < min_ratio - 1e-14 {
            min_ratio = ratio;
            init_row = i;
        } else if (ratio - min_ratio).abs() <= 1e-14 {
            // Lexicographic tie-break: compare row i / d_i vs init_row / d_{init_row} across cols 0..n.
            let mut i_is_smaller = false;
            for col in 0..n {
                let a = tab[i * ncols + col] / covering[i];
                let b = tab[init_row * ncols + col] / covering[init_row];
                if (a - b).abs() > 1e-14 {
                    i_is_smaller = a < b;
                    break;
                }
            }
            if i_is_smaller {
                init_row = i;
            }
        }
    }

    // Pivot z_0 into init_row.
    tableau_pivot(&mut tab, n, ncols, init_row, z0_col);
    let dropped_var = basis[init_row];
    basis[init_row] = z0_col;
    let mut entering = complement_var(dropped_var, n);

    let mut iterations = 1usize;
    let mut terminated_cleanly = false;

    while iterations <= config.max_iterations {
        // Find blocking row via lexicographic minimum ratio test.
        // Always prefer z_0 leaving if it ties for the minimum ratio.
        let mut best_row: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;

        for i in 0..n {
            let a_ic = tab[i * ncols + entering];
            if a_ic <= config.pivot_tolerance {
                continue;
            }
            let rhs_i = tab[i * ncols + rhs_col].max(0.0);
            let ratio = rhs_i / a_ic;

            match best_row {
                None => {
                    best_row = Some(i);
                    best_ratio = ratio;
                }
                Some(br) => {
                    if ratio < best_ratio - 1e-13 * (1.0 + best_ratio) {
                        best_row = Some(i);
                        best_ratio = ratio;
                    } else if (ratio - best_ratio).abs() <= 1e-13 * (1.0 + best_ratio) {
                        // Prefer dropping z_0 immediately if tied!
                        if basis[i] == z0_col {
                            best_row = Some(i);
                            best_ratio = ratio;
                        } else if basis[br] != z0_col {
                            // Lexicographic comparison across B^{-1} columns 0..n
                            let a_bc = tab[br * ncols + entering];
                            let mut i_is_smaller = false;
                            for col in 0..n {
                                let vi = tab[i * ncols + col] / a_ic;
                                let vb = tab[br * ncols + col] / a_bc;
                                if (vi - vb).abs() > 1e-13 * (1.0 + vi.abs().max(vb.abs())) {
                                    i_is_smaller = vi < vb;
                                    break;
                                }
                            }
                            if i_is_smaller {
                                best_row = Some(i);
                                best_ratio = ratio;
                            }
                        }
                    }
                }
            }
        }

        let leave_row = match best_row {
            Some(r) => r,
            None => {
                // Check if z_0 is already effectively 0 in the current basis.
                if let Some(z0_row) = basis.iter().position(|&b| b == z0_col) {
                    if tab[z0_row * ncols + rhs_col].abs() <= config.tolerance {
                        terminated_cleanly = true;
                        break;
                    }
                }
                return Err(PowermktError::InfeasibleProblem {
                    context: "solve_lcp_lemke",
                    detail: format!(
                        "secondary ray termination at pivot {iterations} (entering var {entering})"
                    ),
                });
            }
        };

        tableau_pivot(&mut tab, n, ncols, leave_row, entering);
        let leaving = basis[leave_row];
        basis[leave_row] = entering;
        iterations += 1;

        if leaving == z0_col {
            terminated_cleanly = true;
            break;
        }
        entering = complement_var(leaving, n);
    }

    if !terminated_cleanly {
        let z_partial = extract_z_from_tableau(&tab, &basis, n, ncols, rhs_col);
        let res = problem.natural_residual(&z_partial)?;
        return Err(PowermktError::NonConvergence {
            algorithm: "LcpMethod::Lemke",
            iterations,
            residual: res,
            tolerance: config.tolerance,
        });
    }

    let mut z = extract_z_from_tableau(&tab, &basis, n, ncols, rhs_col);
    // Optional active-set LU polish to remove accumulated Gauss-Jordan rounding drift.
    z = polish_active_set(problem, &z);

    let mz = problem.m.mat_vec(&z)?;
    let w: Vec<f64> = mz
        .iter()
        .zip(&problem.q)
        .map(|(mzi, qi)| mzi + qi)
        .collect();
    let residual = z
        .iter()
        .zip(&w)
        .map(|(zi, wi)| zi.min(*wi).abs())
        .fold(0.0_f64, f64::max);

    Ok(LcpSolution {
        z,
        w,
        residual,
        iterations,
        converged: residual <= config.tolerance,
    })
}

fn complement_var(var: usize, n: usize) -> usize {
    if var < n {
        var + n
    } else {
        var - n
    }
}

fn tableau_pivot(tab: &mut [f64], n: usize, ncols: usize, pivot_row: usize, pivot_col: usize) {
    let p_off = pivot_row * ncols;
    let inv_pivot = 1.0 / tab[p_off + pivot_col];
    scale_unrolled_4(&mut tab[p_off..p_off + ncols], inv_pivot);
    tab[p_off + pivot_col] = 1.0;

    let (head_and_piv, after_piv) = tab[..n * ncols].split_at_mut((pivot_row + 1) * ncols);
    let (before_piv, piv_row_slice) = head_and_piv.split_at_mut(p_off);

    for r_slice in before_piv.chunks_exact_mut(ncols) {
        let factor = r_slice[pivot_col];
        if factor != 0.0 {
            axpy_unrolled_4(r_slice, -factor, piv_row_slice);
            r_slice[pivot_col] = 0.0;
        }
    }
    for r_slice in after_piv.chunks_exact_mut(ncols) {
        let factor = r_slice[pivot_col];
        if factor != 0.0 {
            axpy_unrolled_4(r_slice, -factor, piv_row_slice);
            r_slice[pivot_col] = 0.0;
        }
    }
}

fn extract_z_from_tableau(
    tab: &[f64],
    basis: &[usize],
    n: usize,
    ncols: usize,
    rhs_col: usize,
) -> Vec<f64> {
    let mut z = vec![0.0; n];
    for (row, &var) in basis.iter().enumerate() {
        if var >= n && var < 2 * n {
            z[var - n] = tab[row * ncols + rhs_col].max(0.0);
        }
    }
    z
}

/// Pre-allocated scratch buffers eliminating inner-loop heap allocations during LCP
/// iterative solving and active-set polishing.
struct LcpScratch {
    mz: Vec<f64>,
    z_bar: Vec<f64>,
    mz_bar: Vec<f64>,
    active: Vec<usize>,
    sub_m_data: Vec<f64>,
    sub_rhs: Vec<f64>,
    lu_buf: Vec<f64>,
    lu_piv: Vec<usize>,
    lu_scale: Vec<f64>,
    y_buf: Vec<f64>,
    z_act: Vec<f64>,
    candidate: Vec<f64>,
}

impl LcpScratch {
    fn new(n: usize) -> Self {
        Self {
            mz: vec![0.0_f64; n],
            z_bar: vec![0.0_f64; n],
            mz_bar: vec![0.0_f64; n],
            active: Vec::with_capacity(n),
            sub_m_data: Vec::new(),
            sub_rhs: Vec::with_capacity(n),
            lu_buf: Vec::new(),
            lu_piv: Vec::with_capacity(n),
            lu_scale: Vec::with_capacity(n),
            y_buf: Vec::with_capacity(n),
            z_act: Vec::with_capacity(n),
            candidate: vec![0.0_f64; n],
        }
    }
}

fn polish_active_set(problem: &LcpProblem, z: &[f64]) -> Vec<f64> {
    let mut scratch = LcpScratch::new(z.len());
    let mut out = z.to_vec();
    let _ = polish_active_set_in_place(problem, &mut out, &mut scratch);
    out
}

/// Polish an LCP iterate `z` in-place via an active-set linear solve using reusable `scratch` buffers.
/// Returns the resulting natural-map residual.
fn polish_active_set_in_place(
    problem: &LcpProblem,
    z: &mut [f64],
    scratch: &mut LcpScratch,
) -> f64 {
    let base_res = match problem.natural_residual_unchecked(z, &mut scratch.mz) {
        Ok(r) => r,
        Err(_) => return f64::INFINITY,
    };
    if base_res <= 1e-14 {
        return base_res;
    }
    scratch.active.clear();
    for (i, &zi) in z.iter().enumerate() {
        if zi > 1e-13 {
            scratch.active.push(i);
        }
    }
    let k = scratch.active.len();
    if k == 0 {
        return base_res;
    }
    let n = problem.q.len();
    let m_data = problem.m.as_slice();
    scratch.sub_m_data.resize(k * k, 0.0);
    scratch.sub_rhs.resize(k, 0.0);
    for (ri, &orig_r) in scratch.active.iter().enumerate() {
        scratch.sub_rhs[ri] = -problem.q[orig_r];
        let src_off = orig_r * n;
        let dst_off = ri * k;
        for (ci, &orig_c) in scratch.active.iter().enumerate() {
            scratch.sub_m_data[dst_off + ci] = m_data[src_off + orig_c];
        }
    }
    if LuFactorization::factorize_into_bufs(
        k,
        &scratch.sub_m_data,
        &mut scratch.lu_buf,
        &mut scratch.lu_piv,
        &mut scratch.lu_scale,
    )
    .is_err()
    {
        return base_res;
    }
    scratch.y_buf.resize(k, 0.0);
    scratch.z_act.resize(k, 0.0);
    LuFactorization::solve_raw_into(
        k,
        &scratch.lu_buf,
        &scratch.lu_piv,
        &scratch.sub_rhs,
        &mut scratch.y_buf,
        &mut scratch.z_act,
    );
    if scratch.z_act.iter().any(|&v| !v.is_finite() || v < -1e-12) {
        return base_res;
    }
    scratch.candidate.fill(0.0);
    for (ri, &orig_r) in scratch.active.iter().enumerate() {
        scratch.candidate[orig_r] = scratch.z_act[ri].max(0.0);
    }
    match problem.natural_residual_unchecked(&scratch.candidate, &mut scratch.mz) {
        Ok(cand_res) if cand_res < base_res => {
            z.copy_from_slice(&scratch.candidate);
            cand_res
        }
        _ => base_res,
    }
}

/// Projected Gauss-Seidel (for strictly positive-diagonal LCPs) and Korpelevich
/// Extragradient with diagonal preconditioning (for monotone saddle-point LCPs
/// with zero-diagonal multiplier rows).
fn solve_lcp_pgs(problem: &LcpProblem, config: &LcpConfig) -> Result<LcpSolution> {
    let n = problem.q.len();
    let m_data = problem.m.as_slice();
    let has_zero_diag = (0..n).any(|i| m_data[i * n + i] <= 1e-14);

    if !has_zero_diag {
        let mut z = vec![0.0_f64; n];
        let mut mz_buf = vec![0.0_f64; n];
        let omega = config.relaxation;
        let mut residual = problem.natural_residual_unchecked(&z, &mut mz_buf)?;
        let mut iter = 0usize;

        while iter < config.max_iterations && residual > config.tolerance {
            for i in 0..n {
                let row_off = i * n;
                let sum = problem.q[i] + dot_unrolled_4(&m_data[row_off..row_off + n], &z);
                let diag = m_data[row_off + i];
                let z_gs = z[i] - sum / diag;
                z[i] = ((1.0 - omega) * z[i] + omega * z_gs).max(0.0);
            }
            iter += 1;
            if iter % 5 == 0 || iter == config.max_iterations {
                residual = problem.natural_residual_unchecked(&z, &mut mz_buf)?;
            }
        }
        residual = problem.natural_residual_unchecked(&z, &mut mz_buf)?;
        let w: Vec<f64> = mz_buf.iter().zip(&problem.q).map(|(a, b)| a + b).collect();
        return Ok(LcpSolution {
            z,
            w,
            residual,
            iterations: iter,
            converged: residual <= config.tolerance,
        });
    }

    // Saddle-point monotone LCP (zero diagonal rows present): Korpelevich Extragradient
    // with reusable flat scratch buffers (zero heap allocations inside iteration loop).
    let mut z = vec![0.0_f64; n];
    let mut scratch = LcpScratch::new(n);
    let norm_m = problem
        .m
        .frobenius_norm()
        .max(problem.m.inf_norm())
        .max(1.0);
    let mut step = (0.7 / norm_m).min(1.0);
    let mut residual = problem.natural_residual_unchecked(&z, &mut scratch.mz)?;
    let mut iter = 0usize;

    while iter < config.max_iterations && residual > config.tolerance {
        problem.m.mat_vec_into(&z, &mut scratch.mz)?;
        for i in 0..n {
            scratch.z_bar[i] = (z[i] - step * (scratch.mz[i] + problem.q[i])).max(0.0);
        }
        problem
            .m
            .mat_vec_into(&scratch.z_bar, &mut scratch.mz_bar)?;

        // Check Lipschitz contraction condition: step * ||M(z - z_bar)|| <= 0.9 * ||z - z_bar||
        let mut d0 = 0.0_f64;
        let mut d1 = 0.0_f64;
        let mut d2 = 0.0_f64;
        let mut d3 = 0.0_f64;
        let mut f0 = 0.0_f64;
        let mut f1 = 0.0_f64;
        let mut f2 = 0.0_f64;
        let mut f3 = 0.0_f64;
        let chunks = n / 4;
        for c in 0..chunks {
            let base = c * 4;
            let dz0 = z[base] - scratch.z_bar[base];
            let dz1 = z[base + 1] - scratch.z_bar[base + 1];
            let dz2 = z[base + 2] - scratch.z_bar[base + 2];
            let dz3 = z[base + 3] - scratch.z_bar[base + 3];
            d0 += dz0 * dz0;
            d1 += dz1 * dz1;
            d2 += dz2 * dz2;
            d3 += dz3 * dz3;

            let df0 = scratch.mz[base] - scratch.mz_bar[base];
            let df1 = scratch.mz[base + 1] - scratch.mz_bar[base + 1];
            let df2 = scratch.mz[base + 2] - scratch.mz_bar[base + 2];
            let df3 = scratch.mz[base + 3] - scratch.mz_bar[base + 3];
            f0 += df0 * df0;
            f1 += df1 * df1;
            f2 += df2 * df2;
            f3 += df3 * df3;
        }
        let mut d_rem = 0.0_f64;
        let mut f_rem = 0.0_f64;
        for i in (chunks * 4)..n {
            let dz = z[i] - scratch.z_bar[i];
            let df = scratch.mz[i] - scratch.mz_bar[i];
            d_rem += dz * dz;
            f_rem += df * df;
        }
        let diff_sq = ((d0 + d1) + (d2 + d3)) + d_rem;
        let fdiff_sq = ((f0 + f1) + (f2 + f3)) + f_rem;

        if fdiff_sq > 0.0 && step * step * fdiff_sq > 0.81 * diff_sq {
            step = 0.7 * (diff_sq / fdiff_sq).sqrt();
            continue;
        }

        for i in 0..n {
            z[i] = (z[i] - step * (scratch.mz_bar[i] + problem.q[i])).max(0.0);
        }
        if fdiff_sq > 0.0 && step * step * fdiff_sq < 0.25 * diff_sq {
            step = (step * 1.15).min(10.0 / norm_m);
        }

        iter += 1;
        if iter % 25 == 0 || iter == config.max_iterations {
            residual = problem.natural_residual_unchecked(&z, &mut scratch.mz)?;
            if residual < 1e-4 {
                let pres = polish_active_set_in_place(problem, &mut z, &mut scratch);
                if pres <= config.tolerance {
                    residual = pres;
                    break;
                }
            }
        }
    }

    if residual > config.tolerance {
        residual = polish_active_set_in_place(problem, &mut z, &mut scratch);
    }
    problem.m.mat_vec_into(&z, &mut scratch.mz)?;
    let w: Vec<f64> = scratch
        .mz
        .iter()
        .zip(&problem.q)
        .map(|(a, b)| a + b)
        .collect();

    Ok(LcpSolution {
        z,
        w,
        residual,
        iterations: iter,
        converged: residual <= config.tolerance,
    })
}

/// Natural logarithm of the Beta function `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)`.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    PowermktError::check_finite(a, "ln_beta::a", 0)?;
    PowermktError::check_finite(b, "ln_beta::b", 0)?;
    if a <= 0.0 || b <= 0.0 {
        return Err(PowermktError::InvalidDomain {
            message: "ln_beta requires strictly positive parameters a > 0 and b > 0".to_string(),
        });
    }
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

/// Inverse of the regularized incomplete beta function `I_x(a, b) = p` solved to `~1e-14` precision.
pub fn regularized_incomplete_beta_inv(p: f64, a: f64, b: f64) -> Result<f64> {
    PowermktError::check_finite(p, "regularized_incomplete_beta_inv::p", 0)?;
    PowermktError::check_finite(a, "regularized_incomplete_beta_inv::a", 0)?;
    PowermktError::check_finite(b, "regularized_incomplete_beta_inv::b", 0)?;
    if !(0.0..=1.0).contains(&p) {
        return Err(PowermktError::InvalidParameter {
            name: "p",
            value: p,
            reason: "probability p must lie in [0, 1]",
        });
    }
    if a <= 0.0 || b <= 0.0 {
        return Err(PowermktError::InvalidDomain {
            message: "regularized_incomplete_beta_inv requires a > 0 and b > 0".to_string(),
        });
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if p == 1.0 {
        return Ok(1.0);
    }

    let lnb = ln_beta(a, b)?;

    // AS 109 / Cranfield-Majumder-Bhattacharjee initial approximation
    let mut x = if a >= 1.0 && b >= 1.0 {
        let pp = if p < 0.5 { p } else { 1.0 - p };
        let t = (-2.0 * pp.ln()).sqrt();
        let mut s = t - (2.30753 + 0.27061 * t) / (1.0 + t * (0.99229 + 0.04481 * t));
        if p < 0.5 {
            s = -s;
        }
        let al = (s * s - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = (s * (al + h).sqrt()) / h
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * (2.0 * w).exp())
    } else {
        let lna = (a / (a + b)).ln();
        let lnbb = (b / (a + b)).ln();
        let t1 = (a * lna).exp() / a;
        let t2 = (b * lnbb).exp() / b;
        let w = t1 + t2;
        if p < t1 / w {
            (a * w * p).powf(1.0 / a)
        } else {
            1.0 - (b * w * (1.0 - p)).powf(1.0 / b)
        }
    }
    .clamp(1e-300, 1.0 - 1e-16);

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let a1 = a - 1.0;
    let b1 = b - 1.0;
    let f_tol = 1e-15 * p.min(1.0 - p).max(1e-300);

    for _ in 0..100 {
        let fx = regularized_incomplete_beta(x, a, b)? - p;
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if fx.abs() <= f_tol || (hi - lo) <= 1e-15 * x.min(1.0 - x).max(1e-300) {
            break;
        }
        let ln_pdf = a1 * x.ln() + b1 * (-x).ln_1p() - lnb;
        let pdf = ln_pdf.exp();
        let cand = if pdf > 0.0 && pdf.is_finite() {
            let u = fx / pdf;
            let dlog_pdf = a1 / x - b1 / (1.0 - x);
            let denom = 1.0 - 0.5 * u * dlog_pdf;
            let step = if denom > 0.25 && denom < 4.0 && u.abs() <= (hi - lo) {
                Some(u / denom)
            } else if u.abs() <= (hi - lo) {
                Some(u)
            } else {
                None
            };
            if let Some(s) = step {
                if s.abs() <= 4.0 * f64::EPSILON * x.max(1.0 - x)
                    && fx.abs() <= 1e-12 * p.max(1e-15)
                {
                    break;
                }
                x - s
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }

    Ok(x.clamp(0.0, 1.0))
}

/// Inverse Student-t cumulative distribution function `F_T^{-1}(p; df)` accurate to `~1e-13`.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    PowermktError::check_finite(p, "student_t_inv_cdf::p", 0)?;
    PowermktError::check_finite(df, "student_t_inv_cdf::df", 0)?;
    if p <= 0.0 || p >= 1.0 {
        return Err(PowermktError::InvalidParameter {
            name: "p",
            value: p,
            reason: "student_t_inv_cdf requires probability strictly in (0, 1)",
        });
    }
    if df <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "df",
            value: df,
            reason: "Student-t df must be strictly positive",
        });
    }
    if (p - 0.5).abs() <= 1e-16 {
        return Ok(0.0);
    }
    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let q = p.min(1.0 - p);
    let x = regularized_incomplete_beta_inv(2.0 * q, 0.5 * df, 0.5)?;
    let mut t_neg = -(df * (1.0 - x) / x.max(1e-300)).max(0.0).sqrt();

    // Two Halley refinement steps on the cancellation-free left tail (`t_neg <= 0`, target `q <= 0.5`).
    let ln_norm = ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * PI).ln();
    for _ in 0..2 {
        let err = student_t_cdf(t_neg, df)? - q;
        if err.abs() <= 1e-15 * q {
            break;
        }
        let pdf = (ln_norm - 0.5 * (df + 1.0) * ((t_neg * t_neg) / df).ln_1p()).exp();
        if pdf > 0.0 && pdf.is_finite() {
            let u = err / pdf;
            let dlog_pdf = -((df + 1.0) * t_neg) / (df + t_neg * t_neg);
            let denom = 1.0 - 0.5 * u * dlog_pdf;
            if denom.abs() > 1e-12 {
                t_neg -= u / denom;
            }
        }
    }
    Ok(sign * (-t_neg))
}

/// Inverse Chi-squared cumulative distribution function `F_{chi^2}^{-1}(p; df)` accurate to `~1e-13`.
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    PowermktError::check_finite(p, "chi2_inv_cdf::p", 0)?;
    PowermktError::check_finite(df, "chi2_inv_cdf::df", 0)?;
    if !(0.0..1.0).contains(&p) {
        return Err(PowermktError::InvalidParameter {
            name: "p",
            value: p,
            reason: "chi2_inv_cdf requires probability in [0, 1)",
        });
    }
    if df <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "df",
            value: df,
            reason: "chi-squared df must be strictly positive",
        });
    }
    if p == 0.0 {
        return Ok(0.0);
    }

    let a = 0.5 * df;
    let lg_a = ln_gamma(a)?;
    let use_upper = p > 0.5;
    let q_tail = 1.0 - p;
    let f_tol = 1e-15 * p.min(q_tail).max(1e-300);

    // Initial guess for y = x / 2 solving P(a, y) = p (or Q(a, y) = 1 - p for upper tail)
    let mut y = if a > 0.25 {
        let z = normal_inv_cdf(p)?;
        let c = 1.0 / (9.0 * a);
        let w = (1.0 - c + z * c.sqrt()).max(0.05);
        a * w * w * w
    } else {
        let lg_ap1 = ln_gamma(a + 1.0)?;
        (p.ln() + lg_ap1).exp().powf(1.0 / a).max(1e-300)
    };

    let mut lo = 0.0_f64;
    let mut hi = y.max(1.0);
    while if use_upper {
        regularized_upper_gamma_unchecked(a, hi) > q_tail
    } else {
        regularized_lower_gamma_unchecked(a, hi) < p
    } {
        lo = hi;
        hi = 2.0 * hi + 2.0;
    }
    if y <= lo || y >= hi {
        y = 0.5 * (lo + hi);
    }

    for _ in 0..64 {
        let fy = if use_upper {
            q_tail - regularized_upper_gamma_unchecked(a, y)
        } else {
            regularized_lower_gamma_unchecked(a, y) - p
        };
        if fy < 0.0 {
            lo = y;
        } else {
            hi = y;
        }
        if fy.abs() <= f_tol || (hi - lo) <= 1e-14 * y.max(1e-300) {
            break;
        }
        let pdf = ((a - 1.0) * y.ln() - y - lg_a).exp();
        let cand = if pdf > 0.0 && pdf.is_finite() {
            let u = fy / pdf;
            let dlog_pdf = (a - 1.0) / y - 1.0;
            let denom = 1.0 - 0.5 * u * dlog_pdf;
            if denom.abs() > 1e-12 {
                y - u / denom
            } else {
                y - u
            }
        } else {
            0.5 * (lo + hi)
        };
        y = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }

    Ok(2.0 * y.max(0.0))
}

/// Inverse Snedecor-F cumulative distribution function `F_F^{-1}(p; d1, d2)` accurate to `~1e-13`.
pub fn f_inv_cdf(p: f64, d1: f64, d2: f64) -> Result<f64> {
    PowermktError::check_finite(p, "f_inv_cdf::p", 0)?;
    PowermktError::check_finite(d1, "f_inv_cdf::d1", 0)?;
    PowermktError::check_finite(d2, "f_inv_cdf::d2", 0)?;
    if !(0.0..1.0).contains(&p) {
        return Err(PowermktError::InvalidParameter {
            name: "p",
            value: p,
            reason: "f_inv_cdf requires probability in [0, 1)",
        });
    }
    if d1 <= 0.0 || d2 <= 0.0 {
        return Err(PowermktError::InvalidDomain {
            message: "F distribution degrees of freedom must be strictly positive".to_string(),
        });
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    let x = regularized_incomplete_beta_inv(p, 0.5 * d1, 0.5 * d2)?;
    Ok((d2 * x) / (d1 * (1.0 - x).max(1e-300)))
}

/// Standard bivariate normal CDF `P(X <= x, Y <= y)` with correlation `rho in [-1, 1]`
/// via Genz (2004) cancellation-free 20-point Gauss-Legendre quadrature (`~1e-15` precision).
pub fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> Result<f64> {
    PowermktError::check_finite(x, "bivariate_normal_cdf::x", 0)?;
    PowermktError::check_finite(y, "bivariate_normal_cdf::y", 0)?;
    PowermktError::check_finite(rho, "bivariate_normal_cdf::rho", 0)?;
    if !(-1.0..=1.0).contains(&rho) {
        return Err(PowermktError::InvalidParameter {
            name: "rho",
            value: rho,
            reason: "correlation rho must lie in [-1, 1]",
        });
    }
    if rho == 0.0 {
        return Ok(normal_cdf(x) * normal_cdf(y));
    }
    if rho == 1.0 {
        return Ok(normal_cdf(x.min(y)));
    }
    if rho == -1.0 {
        return Ok((normal_cdf(x) + normal_cdf(y) - 1.0).max(0.0));
    }
    if rho < 0.0 {
        let pos = bivariate_normal_cdf(x, -y, -rho)?;
        return Ok((normal_cdf(x) - pos).clamp(0.0, 1.0));
    }

    // Positive half of 20-point Gauss-Legendre abscissas & weights on [-1, 1]
    const GL_X: [f64; 10] = [
        0.076_526_521_133_497_33,
        0.227_785_851_141_645_08,
        0.373_706_088_715_419_56,
        0.510_867_001_950_827_1,
        0.636_053_680_726_515,
        0.746_331_906_460_150_8,
        0.839_116_971_822_218_8,
        0.912_234_428_251_326,
        0.963_971_927_277_913_8,
        0.993_128_599_185_094_9,
    ];
    const GL_W: [f64; 10] = [
        0.152_753_387_130_725_85,
        0.149_172_986_472_603_75,
        0.142_096_109_318_382_05,
        0.131_688_638_449_176_63,
        0.118_194_531_961_518_42,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_07,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_12,
    ];

    if rho < 0.925 {
        let asin_r = rho.asin();
        let half = 0.5 * asin_r;
        let x2_y2 = x * x + y * y;
        let two_xy = 2.0 * x * y;
        let mut integral = 0.0;
        for (&xi, &wi) in GL_X.iter().zip(&GL_W) {
            for sign in [-1.0, 1.0] {
                let theta = half * (1.0 + sign * xi);
                let sin_t = theta.sin();
                let cos2_t = 1.0 - sin_t * sin_t;
                integral += wi * (-(x2_y2 - two_xy * sin_t) / (2.0 * cos2_t)).exp();
            }
        }
        let val = normal_cdf(x) * normal_cdf(y) + half * integral / (2.0 * PI);
        Ok(val.clamp(0.0, 1.0))
    } else {
        // Genz (2004, Section 2.4) asymptotic singularity subtraction for 0.925 <= rho < 1.0.
        let a = ((1.0 - rho) * (1.0 + rho)).sqrt();
        let b = (x - y).abs();
        let bs = b * b;
        let xy = x * y;
        let c = (4.0 - xy) / 8.0;
        let d = (12.0 - xy) / 16.0;
        let asr = -0.5 * (bs / (a * a) + xy);

        let mut bvn = 0.0_f64;
        if asr > -100.0 {
            let a2 = a * a;
            bvn = a
                * asr.exp()
                * (1.0 - c * (bs - a2) * (1.0 - d * bs / 5.0) / 3.0 + c * d * a2 * a2 / 5.0);
        }
        if -xy < 100.0 && b > 0.0 {
            let sqrt_2pi = (2.0 * PI).sqrt();
            bvn -= (-0.5 * xy).exp()
                * sqrt_2pi
                * b
                * normal_cdf(-b / a)
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        let a_half = 0.5 * a;
        for (&xi, &wi) in GL_X.iter().zip(&GL_W) {
            for sign in [-1.0, 1.0] {
                let s_val = a_half * (1.0 + sign * xi);
                let xs = s_val * s_val;
                let rs = (1.0 - xs).sqrt();
                let asr_i = -0.5 * (bs / xs + xy);
                if asr_i > -100.0 {
                    let sp = 1.0 + c * xs * (1.0 + d * xs);
                    let ep = (-xy * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs;
                    bvn += a_half * wi * asr_i.exp() * (ep - sp);
                }
            }
        }
        let val = normal_cdf(x.min(y)) - bvn / (2.0 * PI);
        Ok(val.clamp(0.0, 1.0))
    }
}

/// Brent-Dekker safeguarded 1D root finder solving `f(x) = 0` on a bracket `[a, b]`.
pub fn brent_root<F>(mut f: F, mut a: f64, mut b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: FnMut(f64) -> f64,
{
    PowermktError::check_finite(a, "brent_root::a", 0)?;
    PowermktError::check_finite(b, "brent_root::b", 0)?;
    PowermktError::check_finite(tol, "brent_root::tol", 0)?;
    if tol <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "tol",
            value: tol,
            reason: "tolerance must be strictly positive",
        });
    }
    let mut fa = f(a);
    let mut fb = f(b);
    PowermktError::check_finite(fa, "brent_root::f(a)", 0)?;
    PowermktError::check_finite(fb, "brent_root::f(b)", 0)?;
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(PowermktError::InvalidDomain {
            message: format!(
                "brent_root requires opposite signs at bracket endpoints: f({a})={fa}, f({b})={fb}"
            ),
        });
    }

    let mut c = b;
    let mut fc = fb;
    let mut d = b - a;
    let mut e = d;

    for iter in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if a == c {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0)),
                    (q0 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let bound1 = 3.0 * xm * q - (tol1 * q).abs();
            let bound2 = (e * q).abs();
            if 2.0 * p < bound1.min(bound2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += if xm >= 0.0 { tol1 } else { -tol1 };
        }
        fb = f(b);
        PowermktError::check_finite(fb, "brent_root::f(b)", iter)?;
    }

    Err(PowermktError::NonConvergence {
        algorithm: "brent_root",
        iterations: max_iter,
        residual: fb.abs(),
        tolerance: tol,
    })
}

/// Damped Newton-Raphson solver for smooth nonlinear systems `F(x) = 0` with Armijo backtracking.
pub fn newton_raphson_system<F, J>(
    mut f_eval: F,
    mut jac_eval: J,
    x0: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
    J: FnMut(&[f64]) -> Result<DenseMatrix>,
{
    if x0.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "newton_raphson_system::x0",
        });
    }
    PowermktError::check_finite(tol, "newton_raphson_system::tol", 0)?;
    if tol <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "tol",
            value: tol,
            reason: "tolerance must be strictly positive",
        });
    }

    let n = x0.len();
    let mut x = x0.to_vec();
    let mut fx = f_eval(&x)?;
    if fx.len() != n {
        return Err(PowermktError::DimensionMismatch {
            expected: n,
            actual: fx.len(),
            context: "newton_raphson_system residual",
        });
    }

    let max_abs = |v: &[f64]| v.iter().map(|z| z.abs()).fold(0.0_f64, f64::max);
    let mut neg_fx = vec![0.0_f64; n];
    let mut y_buf = vec![0.0_f64; n];
    let mut dx = vec![0.0_f64; n];
    let mut x_cand = vec![0.0_f64; n];

    let mut res_inf = max_abs(&fx);
    for _iter in 0..max_iter {
        if res_inf <= tol {
            return Ok(x);
        }
        let jac = jac_eval(&x)?;
        let lu = LuFactorization::factorize(&jac)?;
        for (dst, &v) in neg_fx.iter_mut().zip(&fx) {
            *dst = -v;
        }
        lu.solve_into(&neg_fx, &mut y_buf, &mut dx)?;

        let merit0 = 0.5 * sum_sq_unrolled_4(&fx);
        let mut alpha = 1.0_f64;
        let mut accepted = false;

        for _ls in 0..30 {
            for ((slot, &xi), &dxi) in x_cand.iter_mut().zip(&x).zip(&dx) {
                *slot = xi + alpha * dxi;
            }
            if let Ok(f_cand) = f_eval(&x_cand) {
                let merit_cand = 0.5 * sum_sq_unrolled_4(&f_cand);
                if merit_cand <= (1.0 - 1e-4 * alpha) * merit0 || max_abs(&f_cand) <= tol {
                    x.copy_from_slice(&x_cand);
                    fx = f_cand;
                    res_inf = max_abs(&fx);
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    if res_inf <= tol {
        Ok(x)
    } else {
        Err(PowermktError::NonConvergence {
            algorithm: "newton_raphson_system",
            iterations: max_iter,
            residual: res_inf,
            tolerance: tol,
        })
    }
}

/// Configuration for the BFGS quasi-Newton unconstrained optimizer [`bfgs_minimize`].
#[derive(Debug, Clone, PartialEq)]
pub struct BfgsConfig {
    /// Gradient infinity-norm stopping tolerance (default `1e-10`).
    pub grad_tolerance: f64,
    /// Maximum quasi-Newton iterations (default `500`).
    pub max_iterations: usize,
    /// Armijo sufficient-decrease constant `c1 in (0, 0.5)` (default `1e-4`).
    pub armijo_c1: f64,
}

impl Default for BfgsConfig {
    fn default() -> Self {
        Self {
            grad_tolerance: 1e-10,
            max_iterations: 500,
            armijo_c1: 1e-4,
        }
    }
}

/// Output from [`bfgs_minimize`].
#[derive(Debug, Clone, PartialEq)]
pub struct BfgsSolution {
    /// Minimizer `x*`.
    pub x: Vec<f64>,
    /// Minimum objective value `f(x*)`.
    pub objective: f64,
    /// Final gradient `nabla f(x*)`.
    pub gradient: Vec<f64>,
    /// Achieved gradient infinity norm `max_i |g_i|`.
    pub grad_inf_norm: f64,
    /// Number of quasi-Newton iterations executed.
    pub iterations: usize,
    /// Whether `grad_inf_norm <= grad_tolerance`.
    pub converged: bool,
}

/// Minimize a smooth unconstrained objective `f(x)` via the BFGS quasi-Newton algorithm.
pub fn bfgs_minimize<F>(mut f_and_grad: F, x0: &[f64], config: &BfgsConfig) -> Result<BfgsSolution>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    if x0.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "bfgs_minimize::x0",
        });
    }
    PowermktError::check_finite(config.grad_tolerance, "BfgsConfig::grad_tolerance", 0)?;
    PowermktError::check_finite(config.armijo_c1, "BfgsConfig::armijo_c1", 0)?;
    if config.grad_tolerance <= 0.0 {
        return Err(PowermktError::InvalidParameter {
            name: "grad_tolerance",
            value: config.grad_tolerance,
            reason: "BFGS gradient tolerance must be strictly positive",
        });
    }
    if config.armijo_c1 <= 0.0 || config.armijo_c1 >= 1.0 {
        return Err(PowermktError::InvalidParameter {
            name: "armijo_c1",
            value: config.armijo_c1,
            reason: "BFGS Armijo constant c1 must lie strictly in (0, 1)",
        });
    }

    let n = x0.len();
    let mut x = x0.to_vec();
    let (mut f_val, mut g) = f_and_grad(&x)?;
    PowermktError::check_finite(f_val, "bfgs_minimize::f(x0)", 0)?;
    if g.len() != n {
        return Err(PowermktError::DimensionMismatch {
            expected: n,
            actual: g.len(),
            context: "bfgs_minimize gradient",
        });
    }
    for (idx, &gi) in g.iter().enumerate() {
        PowermktError::check_finite(gi, "bfgs_minimize::grad(x0)", idx)?;
    }
    let mut h_inv = DenseMatrix::identity(n);
    let mut grad_norm = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let mut iter = 0usize;

    // Reusable flat workspace buffers (zero internal allocations per BFGS step)
    let mut hg = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut x_next = vec![0.0_f64; n];
    let mut g_next = vec![0.0_f64; n];
    let mut s = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    let mut hy = vec![0.0_f64; n];

    while iter < config.max_iterations && grad_norm > config.grad_tolerance {
        h_inv.mat_vec_into(&g, &mut hg)?;
        for (pi, &hgi) in p.iter_mut().zip(&hg) {
            *pi = -hgi;
        }
        let mut dg = dot_unrolled_4(&p, &g);
        if dg >= 0.0 {
            // Reset inverse Hessian to identity if numerical roundoff lost descent
            h_inv.data.fill(0.0);
            for i in 0..n {
                h_inv.data[i * n + i] = 1.0;
                p[i] = -g[i];
            }
            dg = dot_unrolled_4(&p, &g);
        }

        let mut alpha = 1.0_f64;
        let mut f_next = f_val;
        let mut ls_ok = false;

        for _ in 0..40 {
            for ((slot, &xi), &pi) in x_next.iter_mut().zip(&x).zip(&p) {
                *slot = xi + alpha * pi;
            }
            if let Ok((fc, gc)) = f_and_grad(&x_next) {
                if fc.is_finite() && gc.len() == n && fc <= f_val + config.armijo_c1 * alpha * dg {
                    f_next = fc;
                    g_next.copy_from_slice(&gc);
                    ls_ok = true;
                    break;
                }
            }
            alpha *= 0.5;
        }

        if !ls_ok {
            break;
        }

        for i in 0..n {
            s[i] = x_next[i] - x[i];
            y[i] = g_next[i] - g[i];
        }
        let sy = dot_unrolled_4(&s, &y);
        let sy_scale = (sum_sq_unrolled_4(&s) * sum_sq_unrolled_4(&y)).sqrt();

        if sy > 1e-12 * sy_scale && sy > 0.0 {
            let rho = 1.0 / sy;
            h_inv.mat_vec_into(&y, &mut hy)?;
            let yhy = dot_unrolled_4(&y, &hy);
            let s_coeff = rho * (1.0 + rho * yhy);
            for i in 0..n {
                let row = &mut h_inv.data[i * n..(i + 1) * n];
                axpy_unrolled_4(row, -rho * s[i], &hy);
                axpy_unrolled_4(row, s_coeff * s[i] - rho * hy[i], &s);
            }
        }

        x.copy_from_slice(&x_next);
        f_val = f_next;
        g.copy_from_slice(&g_next);
        grad_norm = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        iter += 1;
    }

    Ok(BfgsSolution {
        x,
        objective: f_val,
        gradient: g,
        grad_inf_norm: grad_norm,
        iterations: iter,
        converged: grad_norm <= config.grad_tolerance,
    })
}

/// Configuration for the generic Dormand-Prince RK45(4) adaptive ODE integrator [`rk45_integrate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Rk45Config {
    /// Relative local error tolerance (default `1e-12`).
    pub rtol: f64,
    /// Absolute local error tolerance (default `1e-12`).
    pub atol: f64,
    /// Initial trial step magnitude.
    pub initial_step: f64,
    /// Minimum allowed step magnitude before underflow error.
    pub min_step: f64,
    /// Maximum allowed step magnitude.
    pub max_step: f64,
    /// Maximum accepted integration steps.
    pub max_steps: usize,
}

impl Default for Rk45Config {
    fn default() -> Self {
        Self {
            rtol: 1e-12,
            atol: 1e-12,
            initial_step: 1e-2,
            min_step: 1e-14,
            max_step: 1.0,
            max_steps: 100_000,
        }
    }
}

/// Accepted trajectory node from [`rk45_integrate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Rk45Step {
    /// Independent variable `t`.
    pub t: f64,
    /// State vector `y(t)`.
    pub y: Vec<f64>,
    /// Derivative `y'(t) = f(t, y(t))`.
    pub dy: Vec<f64>,
}

/// Output trajectory from [`rk45_integrate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Rk45Solution {
    /// Trajectory points from `t_start` to `t_end`.
    pub steps: Vec<Rk45Step>,
    /// Accepted step count.
    pub accepted_steps: usize,
    /// Rejected trial step count.
    pub rejected_steps: usize,
}

/// Integrate a smooth initial-value ODE system `y'(t) = rhs(t, y)` from `t_start` to `t_end`
/// via adaptive 7-stage Dormand-Prince RK45(4) with FSAL.
pub fn rk45_integrate<F>(
    mut rhs: F,
    t_start: f64,
    t_end: f64,
    y0: &[f64],
    config: &Rk45Config,
) -> Result<Rk45Solution>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
{
    if y0.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "rk45_integrate::y0",
        });
    }
    for (name, val) in [
        ("t_start", t_start),
        ("t_end", t_end),
        ("rtol", config.rtol),
        ("atol", config.atol),
        ("initial_step", config.initial_step),
        ("min_step", config.min_step),
        ("max_step", config.max_step),
    ] {
        PowermktError::check_finite(val, name, 0)?;
    }
    if config.rtol <= 0.0
        || config.atol <= 0.0
        || config.min_step <= 0.0
        || config.max_step < config.min_step
    {
        return Err(PowermktError::InvalidDomain {
            message: "invalid tolerances or step bounds in Rk45Config".to_string(),
        });
    }

    const C2: f64 = 1.0 / 5.0;
    const C3: f64 = 3.0 / 10.0;
    const C4: f64 = 4.0 / 5.0;
    const C5: f64 = 8.0 / 9.0;
    const A21: f64 = 1.0 / 5.0;
    const A31: f64 = 3.0 / 40.0;
    const A32: f64 = 9.0 / 40.0;
    const A41: f64 = 44.0 / 45.0;
    const A42: f64 = -56.0 / 15.0;
    const A43: f64 = 32.0 / 9.0;
    const A51: f64 = 19_372.0 / 6_561.0;
    const A52: f64 = -25_360.0 / 2_187.0;
    const A53: f64 = 64_448.0 / 6_561.0;
    const A54: f64 = -212.0 / 729.0;
    const A61: f64 = 9_017.0 / 3_168.0;
    const A62: f64 = -355.0 / 33.0;
    const A63: f64 = 46_732.0 / 5_247.0;
    const A64: f64 = 49.0 / 176.0;
    const A65: f64 = -5_103.0 / 18_656.0;
    const B1: f64 = 35.0 / 384.0;
    const B3: f64 = 500.0 / 1_113.0;
    const B4: f64 = 125.0 / 192.0;
    const B5: f64 = -2_187.0 / 6_784.0;
    const B6: f64 = 11.0 / 84.0;
    const E1: f64 = 71.0 / 57_600.0;
    const E3: f64 = -71.0 / 16_695.0;
    const E4: f64 = 71.0 / 1_920.0;
    const E5: f64 = -17_253.0 / 339_200.0;
    const E6: f64 = 22.0 / 525.0;
    const E7: f64 = -1.0 / 40.0;

    let n = y0.len();
    let mut t = t_start;
    let mut y = y0.to_vec();
    let mut k1 = rhs(t, &y)?;
    let mut steps = vec![Rk45Step {
        t,
        y: y.clone(),
        dy: k1.clone(),
    }];
    if (t_end - t_start).abs() <= 1e-15 {
        return Ok(Rk45Solution {
            steps,
            accepted_steps: 0,
            rejected_steps: 0,
        });
    }

    let dir = if t_end >= t_start { 1.0 } else { -1.0 };
    let mut h = dir
        * config
            .initial_step
            .min((t_end - t_start).abs())
            .clamp(config.min_step, config.max_step);
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let mut y_tmp = vec![0.0_f64; n];
    let mut y_new = vec![0.0_f64; n];

    while (t_end - t) * dir > 1e-14 * (1.0 + t_end.abs()) {
        if accepted >= config.max_steps {
            return Err(PowermktError::OdeIntegrationFailed {
                context: "rk45_integrate",
                step: accepted,
                position: t,
                detail: "exceeded max_steps".to_string(),
            });
        }
        let rem = t_end - t;
        let h_try = if h.abs() > rem.abs() { rem } else { h };

        for i in 0..n {
            y_tmp[i] = y[i] + h_try * A21 * k1[i];
        }
        let k2 = rhs(t + C2 * h_try, &y_tmp)?;

        for i in 0..n {
            y_tmp[i] = y[i] + h_try * (A31 * k1[i] + A32 * k2[i]);
        }
        let k3 = rhs(t + C3 * h_try, &y_tmp)?;

        for i in 0..n {
            y_tmp[i] = y[i] + h_try * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]);
        }
        let k4 = rhs(t + C4 * h_try, &y_tmp)?;

        for i in 0..n {
            y_tmp[i] = y[i] + h_try * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
        }
        let k5 = rhs(t + C5 * h_try, &y_tmp)?;

        for i in 0..n {
            y_tmp[i] = y[i]
                + h_try * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i]);
        }
        let t_new = t + h_try;
        let k6 = rhs(t_new, &y_tmp)?;

        for i in 0..n {
            y_new[i] =
                y[i] + h_try * (B1 * k1[i] + B3 * k3[i] + B4 * k4[i] + B5 * k5[i] + B6 * k6[i]);
        }
        let k7 = rhs(t_new, &y_new)?;

        let mut sum_sq = 0.0;
        for i in 0..n {
            let err_i = h_try
                * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7[i]);
            let sc = config.atol + config.rtol * y[i].abs().max(y_new[i].abs());
            let r = err_i / sc;
            sum_sq += r * r;
        }
        let err_norm = (sum_sq / (n as f64)).sqrt();

        if err_norm <= 1.0 {
            t = t_new;
            std::mem::swap(&mut y, &mut y_new);
            k1 = k7;
            accepted += 1;
            steps.push(Rk45Step {
                t,
                y: y.clone(),
                dy: k1.clone(),
            });
            let factor = if err_norm == 0.0 {
                5.0
            } else {
                (0.9 * err_norm.powf(-0.2)).clamp(0.2, 5.0)
            };
            h = dir * (h_try.abs() * factor).clamp(config.min_step, config.max_step);
        } else {
            rejected += 1;
            let factor = (0.9 * err_norm.powf(-0.2)).clamp(0.1, 0.5);
            let next_mag = h_try.abs() * factor;
            if next_mag < config.min_step {
                return Err(PowermktError::OdeIntegrationFailed {
                    context: "rk45_integrate",
                    step: accepted,
                    position: t,
                    detail: "step size underflow".to_string(),
                });
            }
            h = dir * next_mag;
        }
    }

    Ok(Rk45Solution {
        steps,
        accepted_steps: accepted,
        rejected_steps: rejected,
    })
}

/// Bounded Linear Program `min c^T x` subject to `A_ub x <= b_ub`, `A_eq x = b_eq`, `l <= x <= u`.
#[derive(Debug, Clone, PartialEq)]
pub struct LpProblem {
    /// Objective cost vector `c` (length `n`).
    pub c: Vec<f64>,
    /// Inequality constraint matrix `A_ub` (`m_ub x n`).
    pub a_ub: DenseMatrix,
    /// Inequality right-hand side `b_ub` (length `m_ub`).
    pub b_ub: Vec<f64>,
    /// Equality constraint matrix `A_eq` (`m_eq x n`).
    pub a_eq: DenseMatrix,
    /// Equality right-hand side `b_eq` (length `m_eq`).
    pub b_eq: Vec<f64>,
    /// Finite variable lower bounds `l` (length `n`).
    pub lower_bounds: Vec<f64>,
    /// Variable upper bounds `u` (length `n`; `f64::INFINITY` for unbounded above).
    pub upper_bounds: Vec<f64>,
}

/// Solution returned by the two-phase Simplex LP solver [`solve_lp`].
#[derive(Debug, Clone, PartialEq)]
pub struct LpSolution {
    /// Optimal primal vector `x*`.
    pub x: Vec<f64>,
    /// Optimal objective value `c^T x*`.
    pub objective: f64,
    /// Maximum constraint violation `max(max(A_ub x - b_ub, 0), |A_eq x - b_eq|)`.
    pub max_violation: f64,
    /// Total Phase-I + Phase-II Simplex pivots executed.
    pub iterations: usize,
}

/// Solve a [`LpProblem`] via exact Two-Phase Simplex with Bland's anti-cycling rule.
pub fn solve_lp(problem: &LpProblem) -> Result<LpSolution> {
    let n = problem.c.len();
    if n == 0 {
        return Err(PowermktError::EmptyInput {
            context: "LpProblem::c",
        });
    }
    if problem.lower_bounds.len() != n || problem.upper_bounds.len() != n {
        return Err(PowermktError::DimensionMismatch {
            expected: n,
            actual: problem.lower_bounds.len(),
            context: "LpProblem bounds",
        });
    }
    for (i, &ci) in problem.c.iter().enumerate() {
        PowermktError::check_finite(ci, "LpProblem::c", i)?;
        PowermktError::check_finite(problem.lower_bounds[i], "LpProblem::lower_bounds", i)?;
        if problem.upper_bounds[i].is_nan() || problem.upper_bounds[i] == f64::NEG_INFINITY {
            return Err(PowermktError::NonFiniteValue {
                context: "LpProblem::upper_bounds",
                index: i,
                value: problem.upper_bounds[i],
            });
        }
        if problem.upper_bounds[i] < problem.lower_bounds[i] - 1e-12 {
            return Err(PowermktError::InfeasibleProblem {
                context: "solve_lp",
                detail: format!("variable {i} has upper_bound < lower_bound"),
            });
        }
    }

    let m_ub = problem.b_ub.len();
    let m_eq = problem.b_eq.len();
    if (m_ub > 0 && problem.a_ub.ncols() != n) || problem.a_ub.nrows() != m_ub {
        return Err(PowermktError::DimensionMismatch {
            expected: m_ub,
            actual: problem.a_ub.nrows(),
            context: "LpProblem::a_ub",
        });
    }
    if (m_eq > 0 && problem.a_eq.ncols() != n) || problem.a_eq.nrows() != m_eq {
        return Err(PowermktError::DimensionMismatch {
            expected: m_eq,
            actual: problem.a_eq.nrows(),
            context: "LpProblem::a_eq",
        });
    }

    // Shift x_tilde = x - lower_bounds >= 0
    let finite_ub: Vec<(usize, f64)> = (0..n)
        .filter_map(|j| {
            if problem.upper_bounds[j].is_finite() {
                Some((
                    j,
                    (problem.upper_bounds[j] - problem.lower_bounds[j]).max(0.0),
                ))
            } else {
                None
            }
        })
        .collect();

    let total_ub = m_ub + finite_ub.len();
    let m_rows = total_ub + m_eq;
    if m_rows == 0 {
        // Trivial bound-only LP
        let mut x = problem.lower_bounds.clone();
        for (j, &cj) in problem.c.iter().enumerate() {
            if cj < 0.0 {
                if !problem.upper_bounds[j].is_finite() {
                    return Err(PowermktError::InfeasibleProblem {
                        context: "solve_lp",
                        detail: format!("LP is unbounded below along variable {j}"),
                    });
                }
                x[j] = problem.upper_bounds[j];
            }
        }
        let obj: f64 = problem.c.iter().zip(&x).map(|(c, v)| c * v).sum();
        return Ok(LpSolution {
            x,
            objective: obj,
            max_violation: 0.0,
            iterations: 0,
        });
    }

    // Build standard equality constraints A_std * y = b_std >= 0 where y = [x_tilde (n) | slacks (total_ub)]
    // using a single flat contiguous row-major Vec<f64> buffer (zero Vec<Vec<f64>>).
    let n_structural = n + total_ub;
    let mut rows_mat = vec![0.0_f64; m_rows * n_structural];
    let mut rhs = vec![0.0_f64; m_rows];
    let mut row_has_unit_slack = vec![None; m_rows];

    for (r, &b_orig) in problem.b_ub.iter().enumerate() {
        PowermktError::check_finite(b_orig, "LpProblem::b_ub", r)?;
        let r_off = r * n_structural;
        let a_row = &problem.a_ub.as_slice()[r * n..(r + 1) * n];
        rows_mat[r_off..r_off + n].copy_from_slice(a_row);
        let shift = dot_unrolled_4(a_row, &problem.lower_bounds);
        rows_mat[r_off + n + r] = 1.0;
        rhs[r] = b_orig - shift;
        if rhs[r] >= 0.0 {
            row_has_unit_slack[r] = Some(n + r);
        }
    }

    for (idx, &(j_var, ub_diff)) in finite_ub.iter().enumerate() {
        let r = m_ub + idx;
        let r_off = r * n_structural;
        rows_mat[r_off + j_var] = 1.0;
        rows_mat[r_off + n + r] = 1.0;
        rhs[r] = ub_diff;
        row_has_unit_slack[r] = Some(n + r);
    }

    for (idx, &b_orig) in problem.b_eq.iter().enumerate() {
        PowermktError::check_finite(b_orig, "LpProblem::b_eq", idx)?;
        let r = total_ub + idx;
        let r_off = r * n_structural;
        let a_row = &problem.a_eq.as_slice()[idx * n..(idx + 1) * n];
        rows_mat[r_off..r_off + n].copy_from_slice(a_row);
        let shift = dot_unrolled_4(a_row, &problem.lower_bounds);
        rhs[r] = b_orig - shift;
    }

    // Flip any row with negative RHS and attach artificial variables where needed
    let mut basis = vec![0usize; m_rows];
    let mut n_art = 0usize;
    let mut row_art_idx = vec![None; m_rows];
    for r in 0..m_rows {
        let r_off = r * n_structural;
        if rhs[r] < -1e-15 {
            scale_unrolled_4(&mut rows_mat[r_off..r_off + n_structural], -1.0);
            rhs[r] = -rhs[r];
            row_has_unit_slack[r] = None;
        } else if rhs[r] < 0.0 {
            rhs[r] = 0.0;
        }
        if let Some(s_col) = row_has_unit_slack[r] {
            basis[r] = s_col;
        } else {
            let art_col = n_structural + n_art;
            row_art_idx[r] = Some(art_col);
            basis[r] = art_col;
            n_art += 1;
        }
    }

    let n_total = n_structural + n_art;
    let ncols = n_total + 1;
    let rhs_col = n_total;

    // Tableau has (m_rows + 1) rows: rows 0..m_rows are constraints, row m_rows is reduced costs
    let mut tab = vec![0.0_f64; (m_rows + 1) * ncols];
    for r in 0..m_rows {
        let off = r * ncols;
        let r_off = r * n_structural;
        tab[off..off + n_structural].copy_from_slice(&rows_mat[r_off..r_off + n_structural]);
        if let Some(ac) = row_art_idx[r] {
            tab[off + ac] = 1.0;
        }
        tab[off + rhs_col] = rhs[r];
    }

    let mut total_pivots = 0usize;
    let max_pivots = 20_000usize;

    // Phase I if artificial variables exist
    if n_art > 0 {
        let obj_off = m_rows * ncols;
        for ac in n_structural..n_total {
            tab[obj_off + ac] = 1.0;
        }
        // Eliminate basic artificial variables from Phase-I objective row
        {
            let (rows_part, obj_row) = tab.split_at_mut(obj_off);
            for (r, &b_col) in basis.iter().enumerate() {
                if b_col >= n_structural {
                    let r_off = r * ncols;
                    axpy_unrolled_4(
                        &mut obj_row[..ncols],
                        -1.0,
                        &rows_part[r_off..r_off + ncols],
                    );
                }
            }
        }

        total_pivots += simplex_loop(&mut tab, &mut basis, m_rows, n_total, ncols, max_pivots)?;
        let phase1_obj = -tab[obj_off + rhs_col];
        if phase1_obj > 1e-8 {
            return Err(PowermktError::InfeasibleProblem {
                context: "solve_lp (Phase I)",
                detail: format!("linear program is infeasible (artificial sum = {phase1_obj:.3e})"),
            });
        }

        // Drive any zero-valued basic artificial variables out of the basis if a structural pivot exists
        for r in 0..m_rows {
            if basis[r] >= n_structural {
                if let Some(enter_c) = (0..n_structural).find(|&c| tab[r * ncols + c].abs() > 1e-11)
                {
                    tableau_pivot(&mut tab, m_rows + 1, ncols, r, enter_c);
                    basis[r] = enter_c;
                }
            }
        }
    }

    // Set up Phase-II objective row (zero out artificial columns so they can never re-enter)
    let obj_off = m_rows * ncols;
    for c in 0..ncols {
        tab[obj_off + c] = 0.0;
    }
    for (j, &cj) in problem.c.iter().enumerate() {
        tab[obj_off + j] = cj;
    }
    // Canonicalize Phase-II objective with respect to current basis
    {
        let (rows_part, obj_row) = tab.split_at_mut(obj_off);
        for (r, &b_col) in basis.iter().enumerate() {
            let cb = if b_col < n { problem.c[b_col] } else { 0.0 };
            if cb != 0.0 {
                let r_off = r * ncols;
                axpy_unrolled_4(&mut obj_row[..ncols], -cb, &rows_part[r_off..r_off + ncols]);
            }
        }
    }

    total_pivots += simplex_loop(
        &mut tab,
        &mut basis,
        m_rows,
        n_structural,
        ncols,
        max_pivots,
    )?;

    let mut x_tilde = vec![0.0_f64; n_structural];
    for (r, &b_col) in basis.iter().enumerate() {
        if b_col < n_structural {
            x_tilde[b_col] = tab[r * ncols + rhs_col].max(0.0);
        }
    }
    let x: Vec<f64> = (0..n)
        .map(|j| x_tilde[j] + problem.lower_bounds[j])
        .collect();
    let objective: f64 = problem.c.iter().zip(&x).map(|(c, v)| c * v).sum();

    let mut max_viol = 0.0_f64;
    if m_ub > 0 {
        let ax = problem.a_ub.mat_vec(&x)?;
        for (axi, &bi) in ax.iter().zip(&problem.b_ub) {
            max_viol = max_viol.max((axi - bi).max(0.0));
        }
    }
    if m_eq > 0 {
        let ax = problem.a_eq.mat_vec(&x)?;
        for (axi, &bi) in ax.iter().zip(&problem.b_eq) {
            max_viol = max_viol.max((axi - bi).abs());
        }
    }

    Ok(LpSolution {
        x,
        objective,
        max_violation: max_viol,
        iterations: total_pivots,
    })
}

fn simplex_loop(
    tab: &mut [f64],
    basis: &mut [usize],
    m_rows: usize,
    n_allowed_cols: usize,
    ncols: usize,
    max_pivots: usize,
) -> Result<usize> {
    let obj_off = m_rows * ncols;
    let rhs_col = ncols - 1;
    let mut pivots = 0usize;

    while pivots < max_pivots {
        // Bland's rule: choose lowest column index with strictly negative reduced cost
        let enter_col = match (0..n_allowed_cols).find(|&c| tab[obj_off + c] < -1e-11) {
            Some(c) => c,
            None => return Ok(pivots),
        };

        let mut best_row: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;
        for (r, &b_var) in basis.iter().enumerate() {
            let a_rc = tab[r * ncols + enter_col];
            if a_rc <= 1e-12 {
                continue;
            }
            let ratio = tab[r * ncols + rhs_col].max(0.0) / a_rc;
            match best_row {
                None => {
                    best_row = Some(r);
                    best_ratio = ratio;
                }
                Some(br) => {
                    if ratio < best_ratio - 1e-13 * (1.0 + best_ratio)
                        || ((ratio - best_ratio).abs() <= 1e-13 * (1.0 + best_ratio)
                            && b_var < basis[br])
                    {
                        best_row = Some(r);
                        best_ratio = ratio;
                    }
                }
            }
        }

        let leave_row = best_row.ok_or_else(|| PowermktError::InfeasibleProblem {
            context: "solve_lp",
            detail: format!("linear program is unbounded below (entering col {enter_col})"),
        })?;

        tableau_pivot(tab, m_rows + 1, ncols, leave_row, enter_col);
        basis[leave_row] = enter_col;
        pivots += 1;
    }

    Err(PowermktError::NonConvergence {
        algorithm: "solve_lp (Simplex)",
        iterations: pivots,
        residual: 1.0,
        tolerance: 1e-11,
    })
}

/// Ordinary Least Squares regression fit with exact classical, White HC1 heteroskedasticity-robust,
/// Newey-West (1987) Bartlett-kernel HAC, and Cameron-Gelbach-Miller CR1 cluster-robust inference.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsFit {
    /// Sample size `N`.
    pub n_obs: usize,
    /// Number of regressors `k`.
    pub n_params: usize,
    /// Residual degrees of freedom `N - k`.
    pub df_resid: usize,
    /// Point estimates `beta_hat` (length `k`).
    pub coefficients: Vec<f64>,
    /// Fitted values `y_hat = X * beta_hat` (length `N`).
    pub fitted: Vec<f64>,
    /// Residuals `u_hat = y - y_hat` (length `N`).
    pub residuals: Vec<f64>,
    /// Classical homoskedastic standard errors (length `k`).
    pub std_errors_ols: Vec<f64>,
    /// Classical Student-t statistics (`df = N - k`).
    pub t_stats_ols: Vec<f64>,
    /// Classical two-sided p-values (`df = N - k`).
    pub p_values_ols: Vec<f64>,
    /// White HC1 sandwich standard errors with `N / (N - k)` small-sample correction.
    pub std_errors_hc1: Vec<f64>,
    /// White HC1 Student-t statistics (`df = N - k`).
    pub t_stats_hc1: Vec<f64>,
    /// White HC1 two-sided p-values (`df = N - k`).
    pub p_values_hc1: Vec<f64>,
    /// Newey-West Bartlett-kernel HAC lag truncation bandwidth `L`.
    pub hac_bandwidth: usize,
    /// Newey-West HAC sandwich standard errors.
    pub std_errors_hac: Vec<f64>,
    /// Newey-West HAC Student-t statistics (`df = N - k`).
    pub t_stats_hac: Vec<f64>,
    /// Newey-West HAC two-sided p-values (`df = N - k`).
    pub p_values_hac: Vec<f64>,
    /// Number of distinct clusters `G` (`None` if unclustered).
    pub num_clusters: Option<usize>,
    /// Cameron-Gelbach-Miller CR1 cluster-robust standard errors (`None` if unclustered).
    pub std_errors_cluster: Option<Vec<f64>>,
    /// Cluster-robust Student-t statistics (`df = G - 1`).
    pub t_stats_cluster: Option<Vec<f64>>,
    /// Cluster-robust two-sided p-values (`df = G - 1`).
    pub p_values_cluster: Option<Vec<f64>>,
    /// Unadjusted `R^2`.
    pub r_squared: f64,
    /// Degrees-of-freedom adjusted `R^2`.
    pub adj_r_squared: f64,
    /// Regression F-statistic (`None` if `k < 2` with constant or zero residual variance).
    pub f_statistic: Option<f64>,
    /// Upper-tail p-value of the regression F-statistic.
    pub f_p_value: Option<f64>,
}

impl OlsFit {
    /// Estimate OLS via Householder QR and compute classical, HC1, Newey-West HAC, and optional CR1 cluster SEs.
    pub fn fit(
        x: &DenseMatrix,
        y: &[f64],
        hac_lags: Option<usize>,
        clusters: Option<&[usize]>,
    ) -> Result<Self> {
        let n = x.nrows();
        let k = x.ncols();
        if n == 0 || k == 0 {
            return Err(PowermktError::EmptyInput {
                context: "OlsFit::fit",
            });
        }
        if y.len() != n {
            return Err(PowermktError::DimensionMismatch {
                expected: n,
                actual: y.len(),
                context: "OlsFit::fit y",
            });
        }
        if n <= k {
            return Err(PowermktError::InvalidDomain {
                message: format!("OlsFit requires n_obs ({n}) > n_params ({k})"),
            });
        }
        for (i, &yi) in y.iter().enumerate() {
            PowermktError::check_finite(yi, "OlsFit::y", i)?;
        }
        if let Some(cl) = clusters {
            if cl.len() != n {
                return Err(PowermktError::DimensionMismatch {
                    expected: n,
                    actual: cl.len(),
                    context: "OlsFit::clusters",
                });
            }
        }

        let qr = QrFactorization::factorize(x)?;
        let beta = qr.solve_least_squares(y)?;
        let fitted = x.mat_vec(&beta)?;
        let residuals: Vec<f64> = y.iter().zip(&fitted).map(|(yi, fi)| yi - fi).collect();

        // Compute R_1^{-1} directly from upper-triangular R[0..k, 0..k] so (X^T X)^{-1} = R_1^{-1} R_1^{-T}
        let r_scale = (0..k)
            .map(|j| qr.r[j * k + j].abs())
            .fold(0.0_f64, f64::max);
        let r_tol = 1e-14 * r_scale;
        let mut r_inv = DenseMatrix::zeros(k, k);
        for col in 0..k {
            for row in (0..=col).rev() {
                let mut sum = if row == col { 1.0 } else { 0.0 };
                for m_idx in (row + 1)..=col {
                    sum -= qr.r[row * k + m_idx] * r_inv.data[m_idx * k + col];
                }
                let diag = qr.r[row * k + row];
                if r_scale == 0.0 || diag.abs() <= r_tol || !diag.is_finite() {
                    return Err(PowermktError::SingularMatrix {
                        context: "OlsFit::fit (rank-deficient design matrix)",
                        pivot_row: row,
                        pivot_abs: diag.abs(),
                    });
                }
                r_inv.data[row * k + col] = sum / diag;
            }
        }
        let bread = r_inv.mat_mul(&r_inv.transpose())?;

        let df_resid = n - k;
        let ssr = compensated_sum_sq_unrolled_4(&residuals).max(0.0);
        let y_mean = compensated_sum_unrolled_4(y) / (n as f64);
        let mut tss_acc = CompensatedSum::new();
        for chunk in y.chunks(256) {
            let (c4, tail) = chunk.as_chunks::<4>();
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2_acc = 0.0_f64;
            let mut s3 = 0.0_f64;
            for c in c4 {
                let d0 = c[0] - y_mean;
                let d1 = c[1] - y_mean;
                let d2 = c[2] - y_mean;
                let d3 = c[3] - y_mean;
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2_acc += d2 * d2;
                s3 += d3 * d3;
            }
            let mut rem = 0.0_f64;
            for &yi in tail {
                let d = yi - y_mean;
                rem += d * d;
            }
            tss_acc.add(((s0 + s1) + (s2_acc + s3)) + rem);
        }
        let tss = tss_acc.total().max(0.0);
        let s2 = ssr / (df_resid as f64);

        let has_intercept =
            (0..k).any(|c| (0..n).all(|r| (x.data[r * k + c] - 1.0).abs() <= 1e-12));
        let (r_squared, adj_r_squared) = if has_intercept {
            let r2 = if tss > 0.0 {
                (1.0 - ssr / tss).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let adj = if tss > 0.0 && df_resid > 0 {
                1.0 - (1.0 - r2) * ((n - 1) as f64) / (df_resid as f64)
            } else {
                r2
            };
            (r2, adj)
        } else {
            // Uncentered R^2 and adjusted R^2 for regression through the origin (matches Stata/R).
            let tss_unc = compensated_sum_sq_unrolled_4(y).max(0.0);
            let r2 = if tss_unc > 0.0 {
                (1.0 - ssr / tss_unc).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let adj = if tss_unc > 0.0 && df_resid > 0 {
                1.0 - (1.0 - r2) * (n as f64) / (df_resid as f64)
            } else {
                r2
            };
            (r2, adj)
        };
        let (f_statistic, f_p_value) = if has_intercept && k >= 2 && s2 > 0.0 && tss >= ssr {
            let df1 = (k - 1) as f64;
            let df2 = df_resid as f64;
            let f_val = ((tss - ssr) / df1) / s2;
            let p_val = if f_val <= 0.0 {
                1.0
            } else {
                let x_upper = df2 / (df1 * f_val + df2);
                regularized_incomplete_beta(x_upper, 0.5 * df2, 0.5 * df1)?.clamp(0.0, 1.0)
            };
            (Some(f_val), Some(p_val))
        } else {
            (None, None)
        };

        let build_inference =
            |cov: &DenseMatrix, df: f64| -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
                let mut ses = Vec::with_capacity(k);
                let mut ts = Vec::with_capacity(k);
                let mut ps = Vec::with_capacity(k);
                for (j, &bj) in beta.iter().enumerate() {
                    let se = cov.data[j * k + j].max(0.0).sqrt();
                    let t_stat = if se > 0.0 { bj / se } else { 0.0 };
                    let p_val = if se > 0.0 {
                        two_sided_t_pvalue(t_stat, df)?
                    } else if bj == 0.0 {
                        1.0
                    } else {
                        0.0
                    };
                    ses.push(se);
                    ts.push(t_stat);
                    ps.push(p_val);
                }
                Ok((ses, ts, ps))
            };

        // 1. Classical OLS covariance s^2 * (X^T X)^{-1}
        let mut cov_ols = DenseMatrix::zeros(k, k);
        for (dst, &b_val) in cov_ols.data.iter_mut().zip(&bread.data) {
            *dst = s2 * b_val;
        }
        let (std_errors_ols, t_stats_ols, p_values_ols) =
            build_inference(&cov_ols, df_resid as f64)?;

        // 2. White HC1 covariance: (N / (N - k)) * B * (sum_t u_t^2 x_t x_t^T) * B
        // Precompute transposed score columns ux_cols[a * n + t] = u_t * x_{t,a} for 4x-unrolled dot products.
        let hc1_scale = (n as f64) / (df_resid as f64);
        let mut ux_cols = vec![0.0_f64; k * n];
        for (t, &ut) in residuals.iter().enumerate() {
            let row_off = t * k;
            for a in 0..k {
                ux_cols[a * n + t] = ut * x.data[row_off + a];
            }
        }
        let mut gamma0 = DenseMatrix::zeros(k, k);
        for a in 0..k {
            let ua = &ux_cols[a * n..(a + 1) * n];
            gamma0.data[a * k + a] = compensated_sum_sq_unrolled_4(ua);
            for b in (a + 1)..k {
                let ub = &ux_cols[b * n..(b + 1) * n];
                let val = compensated_dot_unrolled_4(ua, ub);
                gamma0.data[a * k + b] = val;
                gamma0.data[b * k + a] = val;
            }
        }
        let mut meat_hc1 = DenseMatrix::zeros(k, k);
        for (dst, &g_val) in meat_hc1.data.iter_mut().zip(&gamma0.data) {
            *dst = hc1_scale * g_val;
        }
        let cov_hc1 = bread.mat_mul(&meat_hc1)?.mat_mul(&bread)?;
        let (std_errors_hc1, t_stats_hc1, p_values_hc1) =
            build_inference(&cov_hc1, df_resid as f64)?;

        // 3. Newey-West (1987) Bartlett-kernel HAC covariance via 4x-unrolled contiguous score dots
        let default_bw = (4.0 * ((n as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
        let hac_bandwidth = hac_lags.unwrap_or(default_bw).min(n.saturating_sub(1));
        let mut meat_hac = gamma0;
        for lag in 1..=hac_bandwidth {
            let weight = 1.0 - (lag as f64) / ((hac_bandwidth + 1) as f64);
            let m_len = n - lag;
            for a in 0..k {
                let ua_lead = &ux_cols[a * n + lag..a * n + n];
                let ua_lag = &ux_cols[a * n..a * n + m_len];
                meat_hac.data[a * k + a] +=
                    2.0 * weight * compensated_dot_unrolled_4(ua_lead, ua_lag);
                for b in (a + 1)..k {
                    let ub_lead = &ux_cols[b * n + lag..b * n + n];
                    let ub_lag = &ux_cols[b * n..b * n + m_len];
                    let cross = compensated_dot_unrolled_4(ua_lead, ub_lag)
                        + compensated_dot_unrolled_4(ub_lead, ua_lag);
                    meat_hac.data[a * k + b] += weight * cross;
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                meat_hac.data[b * k + a] = meat_hac.data[a * k + b];
            }
        }
        scale_unrolled_4(&mut meat_hac.data, hc1_scale);
        let cov_hac = bread.mat_mul(&meat_hac)?.mat_mul(&bread)?;
        let (std_errors_hac, t_stats_hac, p_values_hac) =
            build_inference(&cov_hac, df_resid as f64)?;

        // 4. Optional Cameron-Gelbach-Miller CR1 cluster-robust covariance
        let (num_clusters, std_errors_cluster, t_stats_cluster, p_values_cluster) =
            if let Some(cl_ids) = clusters {
                let mut distinct: Vec<usize> = cl_ids.to_vec();
                distinct.sort_unstable();
                distinct.dedup();
                let g_cl = distinct.len();
                if g_cl >= 2 {
                    // Contiguous flat g_cl x k cluster score buffer (zero Vec<Vec<f64>>)
                    let mut scores = vec![0.0_f64; g_cl * k];
                    for (t, (&cid, &ut)) in cl_ids.iter().zip(&residuals).enumerate() {
                        if let Ok(c_pos) = distinct.binary_search(&cid) {
                            let row_off = t * k;
                            let sc_off = c_pos * k;
                            axpy_unrolled_4(
                                &mut scores[sc_off..sc_off + k],
                                ut,
                                &x.data[row_off..row_off + k],
                            );
                        }
                    }
                    let cr1_scale = ((g_cl as f64) / ((g_cl - 1) as f64))
                        * (((n - 1) as f64) / (df_resid as f64));
                    let mut meat_cl = DenseMatrix::zeros(k, k);
                    for g_vec in scores.chunks_exact(k) {
                        for a in 0..k {
                            let ga = cr1_scale * g_vec[a];
                            for b in a..k {
                                meat_cl.data[a * k + b] += ga * g_vec[b];
                            }
                        }
                    }
                    for a in 0..k {
                        for b in (a + 1)..k {
                            meat_cl.data[b * k + a] = meat_cl.data[a * k + b];
                        }
                    }
                    let cov_cl = bread.mat_mul(&meat_cl)?.mat_mul(&bread)?;
                    let (ses, ts, ps) = build_inference(&cov_cl, (g_cl - 1) as f64)?;
                    (Some(g_cl), Some(ses), Some(ts), Some(ps))
                } else {
                    (Some(g_cl), None, None, None)
                }
            } else {
                (None, None, None, None)
            };

        Ok(Self {
            n_obs: n,
            n_params: k,
            df_resid,
            coefficients: beta,
            fitted,
            residuals,
            std_errors_ols,
            t_stats_ols,
            p_values_ols,
            std_errors_hc1,
            t_stats_hc1,
            p_values_hc1,
            hac_bandwidth,
            std_errors_hac,
            t_stats_hac,
            p_values_hac,
            num_clusters,
            std_errors_cluster,
            t_stats_cluster,
            p_values_cluster,
            r_squared,
            adj_r_squared,
            f_statistic,
            f_p_value,
        })
    }
}
