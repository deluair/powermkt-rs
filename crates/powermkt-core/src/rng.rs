//! Deterministic, zero-dependency pseudorandom number generators and continuous samplers.
//!
//! Provides [`SplitMix64`] for seed expansion and stream splitting, and
//! [`Xoshiro256StarStar`] for high-quality 256-bit uniform, Bernoulli, integer,
//! Normal (Box-Muller), Gamma (Marsaglia-Tsang), Beta, Dirichlet, and Student-t
//! sampling. Deterministic stream splitting ensures bit-for-bit identical Monte
//! Carlo BBW outage simulations and block bootstraps regardless of thread
//! scheduling under `std::thread::scope`.

use std::f64::consts::TAU;

use crate::error::{PowermktError, Result};

/// SplitMix64 generator used for seeding and stream diversification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Construct a new `SplitMix64` state from a 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generate the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Xoshiro256** 64-bit pseudorandom number generator (Blackman & Vigna 2018).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Construct a generator from a 64-bit seed via [`SplitMix64`] expansion.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Derive an independent, deterministic substream for a `(seed, stream_id)` pair.
    ///
    /// Used to assign each hour or Monte Carlo replication its own PRNG stream
    /// so parallel execution across threads produces identical draws to serial execution.
    pub fn from_seed_and_stream(seed: u64, stream_id: u64) -> Self {
        let mut mixer = SplitMix64::new(seed ^ stream_id.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let derived_seed = mixer.next_u64() ^ mixer.next_u64().rotate_left(17);
        Self::from_seed(derived_seed)
    }

    /// Generate the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generate a uniform IEEE-754 `f64` in `[0.0, 1.0)` using the top 53 random bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generate a uniform variate on `[low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> Result<f64> {
        PowermktError::check_finite(low, "uniform::low", 0)?;
        PowermktError::check_finite(high, "uniform::high", 0)?;
        if high <= low {
            return Err(PowermktError::InvalidDomain {
                message: format!("uniform range requires high ({high}) > low ({low})"),
            });
        }
        Ok(low + (high - low) * self.next_f64())
    }

    /// Draw an unbiased uniform integer in `[0, bound)` using Lemire's divisionless rejection method.
    #[inline]
    pub fn next_usize_below(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(PowermktError::InvalidParameter {
                name: "bound",
                value: 0.0,
                reason: "upper bound must be strictly positive",
            });
        }
        let bound_u64 = bound as u64;
        let mut x = self.next_u64();
        let mut m = (x as u128) * (bound_u64 as u128);
        let mut l = m as u64;
        if l < bound_u64 {
            let threshold = bound_u64.wrapping_neg() % bound_u64;
            while l < threshold {
                x = self.next_u64();
                m = (x as u128) * (bound_u64 as u128);
                l = m as u64;
            }
        }
        Ok((m >> 64) as usize)
    }

    /// Draw a Bernoulli trial returning `true` with probability `p in [0.0, 1.0]`.
    pub fn bernoulli(&mut self, p: f64) -> Result<bool> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(PowermktError::InvalidParameter {
                name: "p",
                value: p,
                reason: "Bernoulli probability must be finite and in [0.0, 1.0]",
            });
        }
        Ok(self.bernoulli_fast(p))
    }

    /// Fast unchecked Bernoulli trial for pre-validated finite `p in [0.0, 1.0]`.
    /// Consumes the exact same PRNG state sequence as [`Self::bernoulli`].
    #[inline]
    pub(crate) fn bernoulli_fast(&mut self, p: f64) -> bool {
        if p <= 0.0 {
            false
        } else if p >= 1.0 {
            true
        } else {
            self.next_f64() < p
        }
    }

    /// Precompute the exact 53-bit integer threshold for [`Self::bernoulli_with_threshold`].
    ///
    /// Returns `0` when `p <= 0.0` (always `false`, no PRNG draw), `1 << 53` when `p >= 1.0`
    /// (always `true`, no PRNG draw), and `ceil(p * 2^53)` in `1..(1 << 53)` otherwise so
    /// `(next_u64() >> 11) < threshold` is bit-for-bit identical to `next_f64() < p`.
    #[inline]
    pub(crate) fn bernoulli_u64_threshold(p: f64) -> u64 {
        const FULL: u64 = 1u64 << 53;
        if p <= 0.0 {
            0
        } else if p >= 1.0 {
            FULL
        } else {
            (p * (FULL as f64)).ceil() as u64
        }
    }

    /// Draw a Bernoulli trial using a precomputed threshold from [`Self::bernoulli_u64_threshold`].
    /// Eliminates `u64 -> f64` conversion and floating-point multiplication per trial while
    /// producing bit-for-bit identical outcomes and PRNG state transitions to [`Self::bernoulli_fast`].
    #[inline]
    pub(crate) fn bernoulli_with_threshold(&mut self, thresh: u64) -> bool {
        const FULL: u64 = 1u64 << 53;
        if thresh == 0 {
            false
        } else if thresh >= FULL {
            true
        } else {
            (self.next_u64() >> 11) < thresh
        }
    }

    /// Branchless Bernoulli trial for thresholds guaranteed strictly inside `1..(1 << 53)`.
    #[inline]
    pub(crate) fn bernoulli_strict_threshold(&mut self, thresh: u64) -> bool {
        (self.next_u64() >> 11) < thresh
    }

    /// Draw a standard normal `N(0, 1)` variate via the Box-Muller transform.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = TAU * u2;
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }

    /// Draw a normal `N(mean, std_dev^2)` variate.
    pub fn normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        PowermktError::check_finite(mean, "normal::mean", 0)?;
        PowermktError::check_finite(std_dev, "normal::std_dev", 0)?;
        if std_dev < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "std_dev",
                value: std_dev,
                reason: "standard deviation must be non-negative",
            });
        }
        Ok(mean + std_dev * self.standard_normal())
    }

    /// Draw a Gamma(`shape`, `scale`) variate via the Marsaglia-Tsang (2000) rejection method.
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        PowermktError::check_finite(shape, "gamma::shape", 0)?;
        PowermktError::check_finite(scale, "gamma::scale", 0)?;
        if shape <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "shape",
                value: shape,
                reason: "Gamma shape parameter must be strictly positive",
            });
        }
        if scale <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "scale",
                value: scale,
                reason: "Gamma scale parameter must be strictly positive",
            });
        }
        Ok(self.gamma_unit_scale(shape) * scale)
    }

    fn gamma_unit_scale(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let g = self.gamma_unit_scale(shape + 1.0);
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            return g * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Draw a Beta(`alpha`, `beta`) variate via two independent Gamma draws.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        PowermktError::check_finite(alpha, "beta::alpha", 0)?;
        PowermktError::check_finite(beta, "beta::beta", 0)?;
        if alpha <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "alpha",
                value: alpha,
                reason: "Beta alpha parameter must be strictly positive",
            });
        }
        if beta <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "beta",
                value: beta,
                reason: "Beta beta parameter must be strictly positive",
            });
        }
        let x = self.gamma_unit_scale(alpha);
        let y = self.gamma_unit_scale(beta);
        let sum = x + y;
        if sum == 0.0 {
            Ok(0.5)
        } else {
            Ok(x / sum)
        }
    }

    /// Draw a Dirichlet(`alphas`) probability vector summing to `1.0`.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(PowermktError::EmptyInput {
                context: "dirichlet::alphas",
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0;
        for (idx, &a) in alphas.iter().enumerate() {
            PowermktError::check_finite(a, "dirichlet::alphas", idx)?;
            if a <= 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name: "alpha",
                    value: a,
                    reason: "Dirichlet concentration parameters must be strictly positive",
                });
            }
            let g = self.gamma_unit_scale(a);
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 {
            let uniform = 1.0 / (alphas.len() as f64);
            draws.fill(uniform);
        } else {
            for slot in &mut draws {
                *slot /= sum;
            }
        }
        Ok(draws)
    }

    /// Draw a Student-t variate with `df > 0` degrees of freedom.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        PowermktError::check_finite(df, "student_t::df", 0)?;
        if df <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "df",
                value: df,
                reason: "Student-t degrees of freedom must be strictly positive",
            });
        }
        let z = self.standard_normal();
        let chi2 = (2.0 * self.gamma_unit_scale(0.5 * df)).max(f64::MIN_POSITIVE);
        Ok(z / (chi2 / df).sqrt())
    }

    /// Draw a Rademacher variate (`+1.0` or `-1.0` with equal probability `0.5`).
    pub fn rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Perform an in-place unbiased Fisher-Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> Result<()> {
        let len = slice.len();
        if len <= 1 {
            return Ok(());
        }
        for i in (1..len).rev() {
            let j = self.next_usize_below(i + 1)?;
            slice.swap(i, j);
        }
        Ok(())
    }
}
