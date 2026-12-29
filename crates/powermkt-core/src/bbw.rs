//! Borenstein, Bushnell & Wolak (2002, AER) competitive benchmark marginal-cost stack
//! and three-way wholesale markup decomposition.
//!
//! Decomposes observed wholesale electricity expenditure `E_t = P_t^obs * Q_t^res` into:
//! 1. Competitive production cost (`PC_t`),
//! 2. Competitive inframarginal Ricardian rent (`IR_t`) and capacity scarcity rent (`SR_t`),
//! 3. Oligopoly market-power markup rent (`Delta R_t = (P_t^obs - P_t^comp) * Q_t^res`).
//!
//! Also provides load-weighted Lerner indices, elastic-demand deadweight loss,
//! Monte Carlo forced-outage simulation variance, and circular moving-block bootstrap CIs.

use std::thread;

use crate::error::{PowermktError, Result};
use crate::linalg::{
    compensated_dot_unrolled_4, empirical_quantile_sorted, two_sided_t_pvalue, two_sided_z_pvalue,
    CompensatedSum, WelfordStats,
};
use crate::rng::Xoshiro256StarStar;
use crate::types::{Fleet, GeneratorUnit, MarketHour};

/// Unit forced-outage treatment in the BBW competitive counterfactual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutageMode {
    /// Independent Bernoulli(`1 - EFOR_i`) availability draws across `num_draws` replications (BBW 2002).
    MonteCarloOutages {
        /// Number of Monte Carlo forced-outage draws `S` per hour (typically 100).
        num_draws: usize,
        /// Deterministic 64-bit PRNG seed.
        seed: u64,
    },
    /// Deterministic EFOR-derated capacity `(1 - EFOR_i) * K_i` (`S = 1`).
    DeterministicDerated,
    /// Deterministic full dependable capacity `K_i` ignoring EFOR (`S = 1`).
    DeterministicFullCapacity,
}

/// Tie-breaking rule when residual demand lands exactly on a step boundary of a constant-MC stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StackTieConvention {
    /// Left-continuous marginal cost `c_{1, m*}` (standard BBW lower-bound convention).
    LeftLimit,
    /// Midpoint `0.5 * (c_{1, m*} + c_{1, m*+1})` between adjacent available steps.
    Midpoint,
    /// Right-continuous marginal cost `c_{1, m*+1}` of the next available unit.
    RightLimit,
}

/// Configuration for [`BbwEstimator`].
#[derive(Debug, Clone, PartialEq)]
pub struct BbwConfig {
    /// Outage availability simulation mode.
    pub outage_mode: OutageMode,
    /// Step-boundary clearing price tie convention.
    pub tie_convention: StackTieConvention,
    /// Default administrative price cap / VOLL ($/MWh) applied when `Q_t^res > K_t^avail`.
    pub default_price_cap: f64,
    /// Optional global constant price elasticity `epsilon < 0` for BBW Section IV.C sensitivity.
    pub demand_elasticity: Option<f64>,
    /// Number of circular moving-block bootstrap replications (`0` disables bootstrapping).
    pub bootstrap_replications: usize,
    /// Block length in hours for the circular moving-block bootstrap (e.g., `24` or `168`).
    pub bootstrap_block_hours: usize,
    /// Deterministic 64-bit seed for bootstrap resampling.
    pub bootstrap_seed: u64,
    /// Confidence level `(1 - alpha) in (0, 1)` for bootstrap intervals (default `0.95`).
    pub confidence_level: f64,
    /// Number of worker threads (`0` = auto-detect available parallelism).
    pub num_threads: usize,
}

impl Default for BbwConfig {
    fn default() -> Self {
        Self {
            outage_mode: OutageMode::MonteCarloOutages {
                num_draws: 100,
                seed: 20_021_201,
            },
            tie_convention: StackTieConvention::LeftLimit,
            default_price_cap: 1_000.0,
            demand_elasticity: None,
            bootstrap_replications: 0,
            bootstrap_block_hours: 24,
            bootstrap_seed: 20_021_202,
            confidence_level: 0.95,
            num_threads: 0,
        }
    }
}

impl BbwConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<()> {
        PowermktError::check_finite(self.default_price_cap, "BbwConfig::default_price_cap", 0)?;
        if self.default_price_cap < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "default_price_cap",
                value: self.default_price_cap,
                reason: "price cap must be non-negative",
            });
        }
        if let OutageMode::MonteCarloOutages { num_draws, .. } = self.outage_mode {
            if num_draws == 0 {
                return Err(PowermktError::InvalidParameter {
                    name: "num_draws",
                    value: 0.0,
                    reason: "Monte Carlo outage draw count must be >= 1",
                });
            }
        }
        if let Some(eps) = self.demand_elasticity {
            PowermktError::check_finite(eps, "BbwConfig::demand_elasticity", 0)?;
            if eps > 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name: "demand_elasticity",
                    value: eps,
                    reason: "demand elasticity must be non-positive",
                });
            }
        }
        if self.bootstrap_replications > 0 {
            if self.bootstrap_block_hours == 0 {
                return Err(PowermktError::InvalidParameter {
                    name: "bootstrap_block_hours",
                    value: 0.0,
                    reason: "bootstrap block length must be >= 1",
                });
            }
            if !self.confidence_level.is_finite()
                || self.confidence_level <= 0.0
                || self.confidence_level >= 1.0
            {
                return Err(PowermktError::InvalidParameter {
                    name: "confidence_level",
                    value: self.confidence_level,
                    reason: "confidence level must lie strictly inside (0, 1)",
                });
            }
        }
        Ok(())
    }
}

/// Hourly competitive benchmark and markup decomposition output for a single hour `t`.
#[derive(Debug, Clone, PartialEq)]
pub struct BbwHourResult {
    /// Hour index matching [`MarketHour::hour`].
    pub hour: usize,
    /// Residual dispatchable demand `Q_t^res` (MW).
    pub residual_demand_mw: f64,
    /// Observed wholesale clearing price `P_t^obs` ($/MWh).
    pub observed_price: f64,
    /// Expected competitive benchmark price `P_hat_t^comp` ($/MWh).
    pub competitive_price: f64,
    /// Monte Carlo standard error of `competitive_price` (`0.0` in deterministic mode).
    pub competitive_price_mc_se: f64,
    /// Observed wholesale expenditure `E_t = P_t^obs * Q_t^res` ($).
    pub observed_expenditure: f64,
    /// Expected competitive production cost `PC_hat_t` ($).
    pub production_cost: f64,
    /// Expected inframarginal Ricardian rent `IR_hat_t` ($).
    pub inframarginal_rent: f64,
    /// Expected capacity scarcity rent `SR_hat_t` ($) triggered when demand exceeds available capacity.
    pub scarcity_rent: f64,
    /// Oligopoly market-power markup rent `Delta R_hat_t = (P_t^obs - P_hat_t^comp) * Q_t^res` ($).
    pub oligopoly_rent: f64,
    /// Hourly price-cost margin (Lerner index) `(P_t^obs - P_hat_t^comp) / P_t^obs` (`None` if `P_t^obs <= 0`).
    pub lerner_index: Option<f64>,
    /// Fraction of outage draws in which residual demand exceeded available fleet capacity.
    pub shortage_probability: f64,
    /// Expected elastic-demand competitive clearing price `P_t^*(epsilon)` (when elasticity is enabled).
    pub elastic_competitive_price: Option<f64>,
    /// Expected elastic-demand competitive quantity `Q_t^*(epsilon)` (MW, when elasticity is enabled).
    pub elastic_competitive_quantity_mw: Option<f64>,
    /// Expected Harberger deadweight loss `DWL_t(epsilon)` ($, when elasticity is enabled).
    pub deadweight_loss: Option<f64>,
}

/// Circular moving-block bootstrap uncertainty summary for aggregate BBW metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct BbwBootstrapSummary {
    /// Number of bootstrap replications `B`.
    pub replications: usize,
    /// Circular block length in hours.
    pub block_hours: usize,
    /// Confidence level `(1 - alpha)`.
    pub confidence_level: f64,
    /// Bootstrap standard error of total oligopoly rent ($).
    pub oligopoly_rent_se: f64,
    /// Lower percentile confidence bound of total oligopoly rent ($).
    pub oligopoly_rent_ci_low: f64,
    /// Upper percentile confidence bound of total oligopoly rent ($).
    pub oligopoly_rent_ci_high: f64,
    /// Bootstrap standard error of load-weighted Lerner index `L_bar_w`.
    pub lerner_index_se: f64,
    /// Lower percentile confidence bound of `L_bar_w`.
    pub lerner_index_ci_low: f64,
    /// Upper percentile confidence bound of `L_bar_w`.
    pub lerner_index_ci_high: f64,
    /// Bootstrap standard error of quantity-weighted competitive price ($/MWh).
    pub competitive_price_se: f64,
}

/// Complete aggregate and hourly results from [`BbwEstimator::estimate`].
#[derive(Debug, Clone, PartialEq)]
pub struct BbwSummary {
    /// Number of market hours analyzed.
    pub num_hours: usize,
    /// Total residual dispatchable energy `sum_t Q_t^res` (MWh).
    pub total_residual_energy_mwh: f64,
    /// Total observed wholesale expenditure `sum_t E_t` ($).
    pub total_observed_expenditure: f64,
    /// Total competitive production cost `sum_t PC_hat_t` ($).
    pub total_production_cost: f64,
    /// Total competitive inframarginal Ricardian rent `sum_t IR_hat_t` ($).
    pub total_inframarginal_rent: f64,
    /// Total competitive capacity scarcity rent `sum_t SR_hat_t` ($).
    pub total_scarcity_rent: f64,
    /// Total oligopoly markup rent `sum_t Delta R_hat_t` ($).
    pub total_oligopoly_rent: f64,
    /// Total Harberger deadweight loss `sum_t DWL_t` ($, `None` if inelastic).
    pub total_deadweight_loss: Option<f64>,
    /// Quantity-weighted average observed wholesale price ($/MWh).
    pub weighted_observed_price: f64,
    /// Quantity-weighted average competitive benchmark price ($/MWh).
    pub weighted_competitive_price: f64,
    /// Aggregate load-weighted BBW Lerner index `sum Delta R_t / sum E_t`.
    pub weighted_lerner_index: f64,
    /// Monte Carlo simulation standard error of `total_oligopoly_rent` from outage draws ($).
    pub oligopoly_rent_mc_se: f64,
    /// Accounting identity check `|E - (PC + IR + SR + Delta R)|` ($).
    pub decomposition_residual: f64,
    /// Analytic, Newey-West HAC, cluster-robust, and sign-permutation inference for BBW markups.
    pub inference: BbwInferenceSummary,
    /// Optional circular moving-block bootstrap summary.
    pub bootstrap: Option<BbwBootstrapSummary>,
    /// Per-hour decomposition records.
    pub hourly: Vec<BbwHourResult>,
}

/// Parametric sandwich (i.i.d., Newey-West HAC, day-cluster CR1) and non-parametric
/// block sign-permutation hypothesis tests for `H_0: E[Delta R_t] = 0` and `H_0: L_bar_w = 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct BbwInferenceSummary {
    /// Mean hourly oligopoly markup rent `sum_t Delta R_t / T` ($/h).
    pub mean_hourly_oligopoly_rent: f64,
    /// Analytic i.i.d. standard error of `total_oligopoly_rent` ($).
    pub analytic_se_total_rent: f64,
    /// Newey-West Bartlett-kernel HAC lag truncation bandwidth `L`.
    pub hac_bandwidth: usize,
    /// Newey-West HAC standard error of `total_oligopoly_rent` ($).
    pub hac_se_total_rent: f64,
    /// Number of time clusters `M` used for cluster-robust standard errors.
    pub num_clusters: usize,
    /// Cluster-robust degrees of freedom `M - 1`.
    pub cluster_df: usize,
    /// Cluster-robust CR1 standard error of `total_oligopoly_rent` ($).
    pub cluster_se_total_rent: f64,
    /// Delta-method analytic i.i.d. standard error of `weighted_lerner_index`.
    pub lerner_analytic_se: f64,
    /// Delta-method Newey-West HAC standard error of `weighted_lerner_index`.
    pub lerner_hac_se: f64,
    /// Delta-method cluster-robust standard error of `weighted_lerner_index`.
    pub lerner_cluster_se: f64,
    /// Asymptotic Newey-West HAC z-statistic testing `H_0: total_oligopoly_rent = 0`.
    pub hac_z_stat: f64,
    /// Two-sided asymptotic p-value from `hac_z_stat`.
    pub hac_p_value: f64,
    /// Small-sample cluster-robust Student-t statistic (`df = M - 1`).
    pub cluster_t_stat: f64,
    /// Two-sided Student-t p-value (`df = M - 1`) from `cluster_t_stat`.
    pub cluster_p_value: f64,
    /// Two-sided finite-sample block sign-flip randomization p-value (1,000 draws).
    pub sign_permutation_p_value: f64,
}

/// Dispatch productive inefficiency decomposition (BBW 2002, Section III.B) when
/// actual unit-level generation `q_{i,t}^obs` is observed.
#[derive(Debug, Clone, PartialEq)]
pub struct BbwProductiveInefficiency {
    /// Total observed actual generation production cost `sum_{t,i} C_{i,t}(q_{i,t}^obs)` ($).
    pub total_actual_production_cost: f64,
    /// Total competitive benchmark production cost `sum_t PC_hat_t` ($).
    pub total_competitive_production_cost: f64,
    /// Total productive dispatch misallocation loss `sum_t (C_t^actual - PC_hat_t)` ($).
    pub total_dispatch_inefficiency: f64,
    /// Per-hour dispatch inefficiency `Delta PC_t` ($).
    pub hourly_inefficiency: Vec<f64>,
}

/// Structure-of-Arrays (SoA) sorted dispatchable stack for cache-local, SIMD-friendly clearing.
#[derive(Debug, Clone, Default)]
struct SortedStack {
    capacity_mw: Vec<f64>,
    derated_mw: Vec<f64>,
    avail_prob: Vec<f64>,
    c1: Vec<f64>,
    c2: Vec<f64>,
}

impl SortedStack {
    fn with_capacity(n: usize) -> Self {
        Self {
            capacity_mw: Vec::with_capacity(n),
            derated_mw: Vec::with_capacity(n),
            avail_prob: Vec::with_capacity(n),
            c1: Vec::with_capacity(n),
            c2: Vec::with_capacity(n),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.c1.len()
    }

    fn clear(&mut self) {
        self.capacity_mw.clear();
        self.derated_mw.clear();
        self.avail_prob.clear();
        self.c1.clear();
        self.c2.clear();
    }
}

/// Precomputed cumulative capacity & cost prefix tables for O(log G) deterministic step-stack clearing.
struct DeterministicStepPrefix {
    cum_cap: Vec<f64>,
    cum_cost: Vec<f64>,
    cap: Vec<f64>,
    c1: Vec<f64>,
    k_avail: f64,
    total_cost: f64,
    c_min: f64,
    c_max: f64,
}

impl DeterministicStepPrefix {
    fn build(stack: &SortedStack, use_derated: bool) -> Self {
        let n = stack.len();
        let mut cum_cap = Vec::with_capacity(n);
        let mut cum_cost = Vec::with_capacity(n);
        let mut cap = Vec::with_capacity(n);
        let mut c1 = Vec::with_capacity(n);
        let mut cap_acc = CompensatedSum::new();
        let mut cost_acc = CompensatedSum::new();

        let src_caps = if use_derated {
            &stack.derated_mw
        } else {
            &stack.capacity_mw
        };

        for i in 0..n {
            let k = src_caps[i];
            if k <= 0.0 {
                continue;
            }
            let c = stack.c1[i];
            cap_acc.add(k);
            cost_acc.add(c * k);
            cap.push(k);
            c1.push(c);
            cum_cap.push(cap_acc.total());
            cum_cost.push(cost_acc.total());
        }

        let c_min = c1.first().copied().unwrap_or(0.0);
        let c_max = c1.last().copied().unwrap_or(0.0);

        Self {
            cum_cap,
            cum_cost,
            cap,
            c1,
            k_avail: cap_acc.total(),
            total_cost: cost_acc.total(),
            c_min,
            c_max,
        }
    }

    #[inline]
    fn cost_at_quantity(&self, target_q: f64) -> f64 {
        if target_q <= 0.0 || self.cum_cap.is_empty() {
            return 0.0;
        }
        if target_q >= self.k_avail {
            return self.total_cost;
        }
        let idx = self
            .cum_cap
            .partition_point(|&v| v < target_q)
            .min(self.cum_cap.len() - 1);
        let prev_cap = if idx == 0 { 0.0 } else { self.cum_cap[idx - 1] };
        let prev_cost = if idx == 0 {
            0.0
        } else {
            self.cum_cost[idx - 1]
        };
        let d = (target_q - prev_cap).clamp(0.0, self.cap[idx]);
        prev_cost + self.c1[idx] * d
    }

    fn clear_hour(
        &self,
        q_res: f64,
        p_obs: f64,
        price_cap: f64,
        tie_convention: StackTieConvention,
        elasticity: Option<f64>,
    ) -> DrawOutcome {
        let m = self.cum_cap.len();
        let any_avail = m > 0;
        let k_avail = self.k_avail;
        let c_max_eff = if any_avail { self.c_max } else { 0.0 };

        let (comp_price, prod_cost, shortage) = if q_res <= 0.0 {
            (if any_avail { self.c_min } else { 0.0 }, 0.0, false)
        } else if !any_avail || q_res > k_avail + 1e-12 * k_avail.max(1.0) {
            let p = if any_avail {
                price_cap.max(self.c_max)
            } else {
                price_cap
            };
            (p, self.total_cost, true)
        } else {
            let tol = 1e-12 * q_res.max(1.0);
            let idx = self
                .cum_cap
                .partition_point(|&v| v + tol < q_res)
                .min(m - 1);
            let prev_cap = if idx == 0 { 0.0 } else { self.cum_cap[idx - 1] };
            let prev_cost = if idx == 0 {
                0.0
            } else {
                self.cum_cost[idx - 1]
            };
            let dispatch = (q_res - prev_cap).clamp(0.0, self.cap[idx]);
            let cost = prev_cost + self.c1[idx] * dispatch;

            let next = self.cum_cap[idx];
            let p_clear = if (next - q_res).abs() <= tol
                && tie_convention != StackTieConvention::LeftLimit
                && idx + 1 < m
            {
                let c_left = self.c1[idx];
                let c_right = self.c1[idx + 1];
                match tie_convention {
                    StackTieConvention::LeftLimit => c_left,
                    StackTieConvention::Midpoint => 0.5 * (c_left + c_right),
                    StackTieConvention::RightLimit => c_right,
                }
            } else {
                self.c1[idx]
            };
            (p_clear, cost, false)
        };

        let inframarginal_rent = comp_price.min(c_max_eff) * q_res - prod_cost;
        let scarcity_rent = (comp_price - c_max_eff).max(0.0) * q_res;

        let (elastic_price, elastic_qty, dwl) = match elasticity {
            None => (None, None, None),
            Some(0.0) => (Some(comp_price), Some(q_res), Some(0.0)),
            Some(eps) => {
                let (ep, eq, d) = self.solve_elastic(q_res, p_obs, price_cap, eps, prod_cost);
                (Some(ep), Some(eq), Some(d))
            }
        };

        DrawOutcome {
            comp_price,
            prod_cost,
            inframarginal_rent,
            scarcity_rent,
            shortage,
            elastic_price,
            elastic_qty,
            dwl,
        }
    }

    fn solve_elastic(
        &self,
        q_res: f64,
        p_obs: f64,
        price_cap: f64,
        eps: f64,
        inelastic_cost: f64,
    ) -> (f64, f64, f64) {
        let m = self.cum_cap.len();
        if q_res <= 0.0 || p_obs <= 0.0 || self.k_avail <= 0.0 || m == 0 {
            return (price_cap, 0.0, 0.0);
        }
        let q_dem = |p: f64| -> f64 {
            if p <= 0.0 {
                f64::INFINITY
            } else {
                q_res * (p / p_obs).powf(eps)
            }
        };
        let p_inv = |q: f64| -> f64 {
            if q <= 0.0 {
                f64::INFINITY
            } else {
                p_obs * (q / q_res).powf(1.0 / eps)
            }
        };

        // Binary search for the first unit where q_dem(c1[j]) <= cum_cap[j].
        let mut lo = 0usize;
        let mut hi = m;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if q_dem(self.c1[mid]) > self.cum_cap[mid] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        let (p_star, q_star) = if lo < m {
            let q_lo = if lo == 0 { 0.0 } else { self.cum_cap[lo - 1] };
            let d_at_c = q_dem(self.c1[lo]);
            if d_at_c < q_lo {
                (p_inv(q_lo), q_lo)
            } else {
                (self.c1[lo], d_at_c)
            }
        } else {
            let p_cap_eff = price_cap.max(self.c_max);
            let d_at_cap = q_dem(p_cap_eff);
            if d_at_cap <= self.k_avail {
                (p_inv(self.k_avail).min(p_cap_eff), self.k_avail)
            } else {
                (p_cap_eff, self.k_avail)
            }
        };

        let dwl = if p_obs > p_star && q_star > q_res {
            let c_qstar = self.cost_at_quantity(q_star);
            let c_q0 = if q_res <= self.k_avail {
                inelastic_cost
            } else {
                self.cost_at_quantity(q_res.min(self.k_avail))
            };
            let gross_u = constant_elasticity_utility_integral(p_obs, q_res, eps, q_res, q_star);
            (gross_u - (c_qstar - c_q0)).max(0.0)
        } else {
            0.0
        };

        (p_star, q_star, dwl)
    }
}

/// Reusable per-thread workspace buffers eliminating heap allocations inside hourly/MC loops.
struct BbwWorkspace {
    avail_caps: Vec<f64>,
    sort_pairs: Vec<(f64, usize)>,
    custom_stack: SortedStack,
    events: Vec<BreakpointEvent>,
    segments: Vec<SupplySegment>,
    tied_step_units: Vec<usize>,
}

impl BbwWorkspace {
    fn new(n_units: usize) -> Self {
        Self {
            avail_caps: vec![0.0_f64; n_units],
            sort_pairs: Vec::with_capacity(n_units),
            custom_stack: SortedStack::with_capacity(n_units),
            events: Vec::with_capacity(n_units * 2),
            segments: Vec::with_capacity(n_units * 2),
            tied_step_units: Vec::with_capacity(n_units),
        }
    }
}

/// Result of clearing a single outage draw at one hour.
#[derive(Debug, Clone, Copy)]
struct DrawOutcome {
    comp_price: f64,
    prod_cost: f64,
    inframarginal_rent: f64,
    scarcity_rent: f64,
    shortage: bool,
    elastic_price: Option<f64>,
    elastic_qty: Option<f64>,
    dwl: Option<f64>,
}

/// Borenstein, Bushnell & Wolak (2002, AER) competitive benchmark estimator.
#[derive(Debug, Clone)]
pub struct BbwEstimator {
    config: BbwConfig,
}

impl BbwEstimator {
    /// Create a validated [`BbwEstimator`].
    pub fn new(config: BbwConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Inspect the active configuration.
    pub fn config(&self) -> &BbwConfig {
        &self.config
    }

    /// Estimate hourly and aggregate competitive benchmarks and BBW markup decompositions.
    pub fn estimate(&self, fleet: &Fleet, hours: &[MarketHour]) -> Result<BbwSummary> {
        fleet.validate()?;
        if hours.is_empty() {
            return Err(PowermktError::EmptyInput {
                context: "BbwEstimator::estimate hours",
            });
        }
        for (idx, h) in hours.iter().enumerate() {
            h.validate(idx)?;
        }

        let disp_refs: Vec<(usize, &GeneratorUnit)> = fleet
            .units
            .iter()
            .enumerate()
            .filter(|(_, u)| !u.is_must_take && u.capacity_mw > 0.0)
            .collect();

        let is_step_stack = disp_refs.iter().all(|(_, u)| u.marginal_cost_slope == 0.0);

        let mut base_stack = SortedStack::with_capacity(disp_refs.len());
        let mut sort_pairs = Vec::with_capacity(disp_refs.len());
        build_sorted_stack_into(&disp_refs, 1.0, None, &mut sort_pairs, &mut base_stack);

        let det_prefix: Option<DeterministicStepPrefix> = if is_step_stack {
            match self.config.outage_mode {
                OutageMode::DeterministicFullCapacity => {
                    Some(DeterministicStepPrefix::build(&base_stack, false))
                }
                OutageMode::DeterministicDerated => {
                    Some(DeterministicStepPrefix::build(&base_stack, true))
                }
                OutageMode::MonteCarloOutages { .. } => None,
            }
        } else {
            None
        };

        let n_threads = resolve_thread_count(self.config.num_threads, hours.len());

        let hourly: Vec<BbwHourResult> = if n_threads <= 1 || hours.len() < 32 {
            let mut ws = BbwWorkspace::new(disp_refs.len());
            hours
                .iter()
                .enumerate()
                .map(|(h_idx, h)| {
                    evaluate_hour(
                        h_idx,
                        h,
                        &disp_refs,
                        &base_stack,
                        det_prefix.as_ref(),
                        is_step_stack,
                        &self.config,
                        &mut ws,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let chunk_size = hours.len().div_ceil(n_threads);
            let mut chunk_results: Vec<Result<Vec<BbwHourResult>>> = Vec::with_capacity(n_threads);
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for (chunk_idx, chunk) in hours.chunks(chunk_size).enumerate() {
                    let offset = chunk_idx * chunk_size;
                    let disp_slice = &disp_refs;
                    let base_ref = &base_stack;
                    let prefix_ref = det_prefix.as_ref();
                    let cfg = &self.config;
                    handles.push(s.spawn(move || {
                        let mut ws = BbwWorkspace::new(disp_slice.len());
                        let mut out = Vec::with_capacity(chunk.len());
                        for (local_i, h) in chunk.iter().enumerate() {
                            out.push(evaluate_hour(
                                offset + local_i,
                                h,
                                disp_slice,
                                base_ref,
                                prefix_ref,
                                is_step_stack,
                                cfg,
                                &mut ws,
                            )?);
                        }
                        Ok(out)
                    }));
                }
                for handle in handles {
                    match handle.join() {
                        Ok(res) => chunk_results.push(res),
                        Err(_) => chunk_results.push(Err(PowermktError::InvalidDomain {
                            message: "BBW worker thread panicked unexpectedly".to_string(),
                        })),
                    }
                }
            });
            let mut all = Vec::with_capacity(hours.len());
            for chunk in chunk_results {
                all.extend(chunk?);
            }
            all
        };

        // Aggregate totals using Neumaier compensated summation.
        let mut sum_q = CompensatedSum::new();
        let mut sum_e = CompensatedSum::new();
        let mut sum_pc = CompensatedSum::new();
        let mut sum_ir = CompensatedSum::new();
        let mut sum_sr = CompensatedSum::new();
        let mut sum_dr = CompensatedSum::new();
        let mut sum_pcomp_q = CompensatedSum::new();
        let mut sum_mc_var = CompensatedSum::new();
        let mut sum_dwl = CompensatedSum::new();
        let mut any_dwl = false;

        for hr in &hourly {
            sum_q.add(hr.residual_demand_mw);
            sum_e.add(hr.observed_expenditure);
            sum_pc.add(hr.production_cost);
            sum_ir.add(hr.inframarginal_rent);
            sum_sr.add(hr.scarcity_rent);
            sum_dr.add(hr.oligopoly_rent);
            sum_pcomp_q.add(hr.competitive_price * hr.residual_demand_mw);
            let rent_se = hr.residual_demand_mw * hr.competitive_price_mc_se;
            sum_mc_var.add(rent_se * rent_se);
            if let Some(dwl) = hr.deadweight_loss {
                any_dwl = true;
                sum_dwl.add(dwl);
            }
        }

        let total_q = sum_q.total();
        let total_e = sum_e.total();
        let total_pc = sum_pc.total();
        let total_ir = sum_ir.total();
        let total_sr = sum_sr.total();
        let total_dr = sum_dr.total();
        let total_pcomp_q = sum_pcomp_q.total();

        let weighted_observed_price = if total_q.abs() > 0.0 {
            total_e / total_q
        } else {
            0.0
        };
        let weighted_competitive_price = if total_q.abs() > 0.0 {
            total_pcomp_q / total_q
        } else {
            0.0
        };
        let weighted_lerner_index = if total_e.abs() > 0.0 {
            total_dr / total_e
        } else {
            0.0
        };
        let oligopoly_rent_mc_se = sum_mc_var.total().max(0.0).sqrt();
        let decomposition_residual = (total_e - (total_pc + total_ir + total_sr + total_dr)).abs();

        let inference = compute_bbw_inference(
            &hourly,
            total_e,
            total_dr,
            weighted_lerner_index,
            &self.config,
        )?;

        let bootstrap = if self.config.bootstrap_replications > 0 {
            Some(run_circular_block_bootstrap(&hourly, &self.config)?)
        } else {
            None
        };

        Ok(BbwSummary {
            num_hours: hourly.len(),
            total_residual_energy_mwh: total_q,
            total_observed_expenditure: total_e,
            total_production_cost: total_pc,
            total_inframarginal_rent: total_ir,
            total_scarcity_rent: total_sr,
            total_oligopoly_rent: total_dr,
            total_deadweight_loss: if any_dwl { Some(sum_dwl.total()) } else { None },
            weighted_observed_price,
            weighted_competitive_price,
            weighted_lerner_index,
            oligopoly_rent_mc_se,
            decomposition_residual,
            inference,
            bootstrap,
            hourly,
        })
    }

    /// Evaluate productive dispatch misallocation loss (BBW 2002, Section III.B) given
    /// observed unit-level hourly generation `observed_unit_dispatch_mw[t][i]` (`T x G`).
    pub fn estimate_productive_inefficiency(
        &self,
        fleet: &Fleet,
        hours: &[MarketHour],
        observed_unit_dispatch_mw: &[Vec<f64>],
    ) -> Result<BbwProductiveInefficiency> {
        let summary = self.estimate(fleet, hours)?;
        if observed_unit_dispatch_mw.len() != hours.len() {
            return Err(PowermktError::DimensionMismatch {
                expected: hours.len(),
                actual: observed_unit_dispatch_mw.len(),
                context: "estimate_productive_inefficiency hours",
            });
        }
        let g = fleet.units.len();
        let mut tot_act = CompensatedSum::new();
        let mut hourly_ineff = Vec::with_capacity(hours.len());

        for (t, (q_row, hr)) in observed_unit_dispatch_mw
            .iter()
            .zip(&summary.hourly)
            .enumerate()
        {
            if q_row.len() != g {
                return Err(PowermktError::DimensionMismatch {
                    expected: g,
                    actual: q_row.len(),
                    context: "estimate_productive_inefficiency unit row",
                });
            }
            let mh = &hours[t];
            let mut c_act = CompensatedSum::new();
            for (i, (&q_it, unit)) in q_row.iter().zip(&fleet.units).enumerate() {
                PowermktError::check_finite(q_it, "observed_unit_dispatch_mw", t * g + i)?;
                if q_it < 0.0 {
                    return Err(PowermktError::InvalidParameter {
                        name: "observed_unit_dispatch_mw",
                        value: q_it,
                        reason: "observed unit dispatch must be non-negative",
                    });
                }
                if !unit.is_must_take && q_it > 0.0 {
                    let c1 = unit.marginal_cost_intercept_at(
                        mh.fuel_price_multiplier,
                        mh.carbon_price_override,
                    );
                    c_act.add(c1 * q_it + 0.5 * unit.marginal_cost_slope * q_it * q_it);
                }
            }
            let act_t = c_act.total();
            tot_act.add(act_t);
            hourly_ineff.push(act_t - hr.production_cost);
        }

        let total_actual = tot_act.total();
        Ok(BbwProductiveInefficiency {
            total_actual_production_cost: total_actual,
            total_competitive_production_cost: summary.total_production_cost,
            total_dispatch_inefficiency: total_actual - summary.total_production_cost,
            hourly_inefficiency: hourly_ineff,
        })
    }
}

fn resolve_thread_count(requested: usize, work_items: usize) -> usize {
    let base = if requested == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        requested
    };
    base.min(work_items.max(1)).max(1)
}

fn build_sorted_stack_into(
    disp_refs: &[(usize, &GeneratorUnit)],
    fuel_multiplier: f64,
    carbon_override: Option<f64>,
    sort_pairs: &mut Vec<(f64, usize)>,
    out: &mut SortedStack,
) {
    sort_pairs.clear();
    for (local_idx, &(_, u)) in disp_refs.iter().enumerate() {
        sort_pairs.push((
            u.marginal_cost_intercept_at(fuel_multiplier, carbon_override),
            local_idx,
        ));
    }
    sort_pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| disp_refs[a.1].0.cmp(&disp_refs[b.1].0))
    });

    out.clear();
    for &(c1_val, local_idx) in sort_pairs.iter() {
        let u = disp_refs[local_idx].1;
        out.capacity_mw.push(u.capacity_mw);
        out.derated_mw.push(u.derated_capacity_mw());
        out.avail_prob.push(1.0 - u.efor);
        out.c1.push(c1_val);
        out.c2.push(u.marginal_cost_slope);
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_hour(
    hour_idx: usize,
    h: &MarketHour,
    disp_refs: &[(usize, &GeneratorUnit)],
    base_stack: &SortedStack,
    det_prefix: Option<&DeterministicStepPrefix>,
    is_step_stack: bool,
    config: &BbwConfig,
    ws: &mut BbwWorkspace,
) -> Result<BbwHourResult> {
    let default_costs =
        (h.fuel_price_multiplier - 1.0).abs() <= 1e-15 && h.carbon_price_override.is_none();

    let q_res = h.residual_demand_mw();
    let p_obs = h.observed_price;
    let price_cap = h.price_cap.unwrap_or(config.default_price_cap);
    let elasticity = h.demand_elasticity.or(config.demand_elasticity);

    // Fast path 1: O(log G) deterministic step-stack clearing via precomputed prefix tables.
    if default_costs {
        if let Some(prefix) = det_prefix {
            let outcome =
                prefix.clear_hour(q_res, p_obs, price_cap, config.tie_convention, elasticity);
            let observed_expenditure = p_obs * q_res;
            let oligopoly_rent = (p_obs - outcome.comp_price) * q_res;
            let lerner_index = if p_obs > 0.0 {
                Some((p_obs - outcome.comp_price) / p_obs)
            } else {
                None
            };
            return Ok(BbwHourResult {
                hour: h.hour,
                residual_demand_mw: q_res,
                observed_price: p_obs,
                competitive_price: outcome.comp_price,
                competitive_price_mc_se: 0.0,
                observed_expenditure,
                production_cost: outcome.prod_cost,
                inframarginal_rent: outcome.inframarginal_rent,
                scarcity_rent: outcome.scarcity_rent,
                oligopoly_rent,
                lerner_index,
                shortage_probability: if outcome.shortage { 1.0 } else { 0.0 },
                elastic_competitive_price: outcome.elastic_price,
                elastic_competitive_quantity_mw: outcome.elastic_qty,
                deadweight_loss: outcome.dwl,
            });
        }
    }

    if !default_costs {
        build_sorted_stack_into(
            disp_refs,
            h.fuel_price_multiplier,
            h.carbon_price_override,
            &mut ws.sort_pairs,
            &mut ws.custom_stack,
        );
    }
    let stack: &SortedStack = if default_costs {
        base_stack
    } else {
        &ws.custom_stack
    };

    let (num_draws, mc_seed) = match config.outage_mode {
        OutageMode::MonteCarloOutages { num_draws, seed } => (num_draws, Some(seed)),
        OutageMode::DeterministicDerated | OutageMode::DeterministicFullCapacity => (1, None),
    };

    let mut price_stats = WelfordStats::new();
    let mut pc_acc = CompensatedSum::new();
    let mut ir_acc = CompensatedSum::new();
    let mut sr_acc = CompensatedSum::new();
    let mut shortage_count = 0usize;
    let mut ep_acc = CompensatedSum::new();
    let mut eq_acc = CompensatedSum::new();
    let mut dwl_acc = CompensatedSum::new();
    let mut has_elastic = false;

    // Fast path 2: Fused single-pass Monte Carlo step-stack clearing (inelastic) with early exit
    // and zero avail_caps writes, preserving the exact PRNG sequence and Neumaier precision.
    if is_step_stack && elasticity.is_none() {
        if let OutageMode::MonteCarloOutages { num_draws, seed } = config.outage_mode {
            let base_stream = (hour_idx as u64).wrapping_mul(num_draws as u64);
            for draw_idx in 0..num_draws {
                let mut rng = Xoshiro256StarStar::from_seed_and_stream(
                    seed,
                    base_stream.wrapping_add(draw_idx as u64),
                );
                let outcome = clear_step_stack_mc_inelastic(
                    stack,
                    &mut rng,
                    q_res,
                    price_cap,
                    config.tie_convention,
                );
                price_stats.push(outcome.comp_price);
                pc_acc.add(outcome.prod_cost);
                ir_acc.add(outcome.inframarginal_rent);
                sr_acc.add(outcome.scarcity_rent);
                if outcome.shortage {
                    shortage_count += 1;
                }
            }

            let inv_s = 1.0 / (num_draws as f64);
            let comp_price = price_stats.mean().unwrap_or(0.0);
            let comp_price_mc_se = if num_draws >= 2 {
                price_stats.std_error().unwrap_or(0.0)
            } else {
                0.0
            };
            let prod_cost = pc_acc.total() * inv_s;
            let inframarginal_rent = ir_acc.total() * inv_s;
            let scarcity_rent = sr_acc.total() * inv_s;
            let observed_expenditure = p_obs * q_res;
            let oligopoly_rent = (p_obs - comp_price) * q_res;
            let lerner_index = if p_obs > 0.0 {
                Some((p_obs - comp_price) / p_obs)
            } else {
                None
            };
            return Ok(BbwHourResult {
                hour: h.hour,
                residual_demand_mw: q_res,
                observed_price: p_obs,
                competitive_price: comp_price,
                competitive_price_mc_se: comp_price_mc_se,
                observed_expenditure,
                production_cost: prod_cost,
                inframarginal_rent,
                scarcity_rent,
                oligopoly_rent,
                lerner_index,
                shortage_probability: (shortage_count as f64) * inv_s,
                elastic_competitive_price: None,
                elastic_competitive_quantity_mw: None,
                deadweight_loss: None,
            });
        }
    }

    let n_stack = stack.len();
    ws.avail_caps.resize(n_stack, 0.0);

    for draw_idx in 0..num_draws {
        match config.outage_mode {
            OutageMode::DeterministicFullCapacity => {
                ws.avail_caps.copy_from_slice(&stack.capacity_mw);
            }
            OutageMode::DeterministicDerated => {
                ws.avail_caps.copy_from_slice(&stack.derated_mw);
            }
            OutageMode::MonteCarloOutages { .. } => {
                let seed = mc_seed.unwrap_or(0);
                let stream_id = (hour_idx as u64)
                    .wrapping_mul(num_draws as u64)
                    .wrapping_add(draw_idx as u64);
                let mut rng = Xoshiro256StarStar::from_seed_and_stream(seed, stream_id);
                for i in 0..n_stack {
                    ws.avail_caps[i] = if rng.bernoulli_fast(stack.avail_prob[i]) {
                        stack.capacity_mw[i]
                    } else {
                        0.0
                    };
                }
            }
        }

        let outcome = if is_step_stack {
            clear_step_stack_draw(
                stack,
                &ws.avail_caps,
                q_res,
                p_obs,
                price_cap,
                config.tie_convention,
                elasticity,
            )
        } else {
            clear_piecewise_linear_draw(
                stack,
                &ws.avail_caps,
                q_res,
                p_obs,
                price_cap,
                config.tie_convention,
                elasticity,
                &mut ws.events,
                &mut ws.segments,
                &mut ws.tied_step_units,
            )
        };

        price_stats.push(outcome.comp_price);
        pc_acc.add(outcome.prod_cost);
        ir_acc.add(outcome.inframarginal_rent);
        sr_acc.add(outcome.scarcity_rent);
        if outcome.shortage {
            shortage_count += 1;
        }
        if let (Some(ep), Some(eq), Some(dwl)) =
            (outcome.elastic_price, outcome.elastic_qty, outcome.dwl)
        {
            has_elastic = true;
            ep_acc.add(ep);
            eq_acc.add(eq);
            dwl_acc.add(dwl);
        }
    }

    let inv_s = 1.0 / (num_draws as f64);
    let comp_price = price_stats.mean().unwrap_or(0.0);
    let comp_price_mc_se = if num_draws >= 2 {
        price_stats.std_error().unwrap_or(0.0)
    } else {
        0.0
    };
    let prod_cost = pc_acc.total() * inv_s;
    let inframarginal_rent = ir_acc.total() * inv_s;
    let scarcity_rent = sr_acc.total() * inv_s;
    let observed_expenditure = p_obs * q_res;
    let oligopoly_rent = (p_obs - comp_price) * q_res;
    let lerner_index = if p_obs > 0.0 {
        Some((p_obs - comp_price) / p_obs)
    } else {
        None
    };

    Ok(BbwHourResult {
        hour: h.hour,
        residual_demand_mw: q_res,
        observed_price: p_obs,
        competitive_price: comp_price,
        competitive_price_mc_se: comp_price_mc_se,
        observed_expenditure,
        production_cost: prod_cost,
        inframarginal_rent,
        scarcity_rent,
        oligopoly_rent,
        lerner_index,
        shortage_probability: (shortage_count as f64) * inv_s,
        elastic_competitive_price: if has_elastic {
            Some(ep_acc.total() * inv_s)
        } else {
            None
        },
        elastic_competitive_quantity_mw: if has_elastic {
            Some(eq_acc.total() * inv_s)
        } else {
            None
        },
        deadweight_loss: if has_elastic {
            Some(dwl_acc.total() * inv_s)
        } else {
            None
        },
    })
}

/// Fused single-pass Monte Carlo clearing for an inelastic constant-MC step stack.
/// Early-exits at the marginal unit without mutating any buffer, matching the exact PRNG draws.
#[inline]
fn clear_step_stack_mc_inelastic(
    stack: &SortedStack,
    rng: &mut Xoshiro256StarStar,
    q_res: f64,
    price_cap: f64,
    tie_convention: StackTieConvention,
) -> DrawOutcome {
    let n = stack.len();
    let probs = &stack.avail_prob;
    let caps = &stack.capacity_mw;
    let c1s = &stack.c1;

    if q_res <= 0.0 {
        let mut comp_price = 0.0_f64;
        for i in 0..n {
            if rng.bernoulli_fast(probs[i]) {
                comp_price = c1s[i];
                break;
            }
        }
        return DrawOutcome {
            comp_price,
            prod_cost: 0.0,
            inframarginal_rent: comp_price * q_res,
            scarcity_rent: 0.0,
            shortage: false,
            elastic_price: None,
            elastic_qty: None,
            dwl: None,
        };
    }

    let tol = 1e-12 * q_res.max(1.0);
    let mut cum = CompensatedSum::new();
    let mut cost = CompensatedSum::new();
    let mut any_avail = false;
    let mut c_max = 0.0_f64;

    for idx in 0..n {
        if !rng.bernoulli_fast(probs[idx]) {
            continue;
        }
        let k = caps[idx];
        let c = c1s[idx];
        any_avail = true;
        c_max = c;

        let prev = cum.total();
        let next = prev + k;
        if next + tol >= q_res {
            let dispatch = (q_res - prev).clamp(0.0, k);
            cost.add(c * dispatch);
            let prod_cost = cost.total();

            let p_clear =
                if (next - q_res).abs() <= tol && tie_convention != StackTieConvention::LeftLimit {
                    let mut next_c = None;
                    for j in (idx + 1)..n {
                        if rng.bernoulli_fast(probs[j]) {
                            next_c = Some(c1s[j]);
                            break;
                        }
                    }
                    if let Some(c_right) = next_c {
                        match tie_convention {
                            StackTieConvention::LeftLimit => c,
                            StackTieConvention::Midpoint => 0.5 * (c + c_right),
                            StackTieConvention::RightLimit => c_right,
                        }
                    } else {
                        c
                    }
                } else {
                    c
                };

            return DrawOutcome {
                comp_price: p_clear,
                prod_cost,
                inframarginal_rent: p_clear * q_res - prod_cost,
                scarcity_rent: 0.0,
                shortage: false,
                elastic_price: None,
                elastic_qty: None,
                dwl: None,
            };
        } else {
            cum.add(k);
            cost.add(c * k);
        }
    }

    // Shortage: all available units dispatched at full capacity.
    let c_max_eff = if any_avail { c_max } else { 0.0 };
    let comp_price = if any_avail {
        price_cap.max(c_max)
    } else {
        price_cap
    };
    let prod_cost = cost.total();
    let inframarginal_rent = comp_price.min(c_max_eff) * q_res - prod_cost;
    let scarcity_rent = (comp_price - c_max_eff).max(0.0) * q_res;

    DrawOutcome {
        comp_price,
        prod_cost,
        inframarginal_rent,
        scarcity_rent,
        shortage: true,
        elastic_price: None,
        elastic_qty: None,
        dwl: None,
    }
}

/// Clear a constant-MC (`c2 == 0`) thermal merit-order stack for a single draw.
fn clear_step_stack_draw(
    stack: &SortedStack,
    avail_caps: &[f64],
    q_res: f64,
    p_obs: f64,
    price_cap: f64,
    tie_convention: StackTieConvention,
    elasticity: Option<f64>,
) -> DrawOutcome {
    let n = stack.len();
    let c1s = &stack.c1;
    let mut k_avail_sum = CompensatedSum::new();
    let mut c_min = f64::INFINITY;
    let mut c_max = 0.0_f64;
    let mut any_avail = false;
    for i in 0..n {
        let k = avail_caps[i];
        if k > 0.0 {
            k_avail_sum.add(k);
            if !any_avail {
                c_min = c1s[i];
                any_avail = true;
            }
            if c1s[i] > c_max {
                c_max = c1s[i];
            }
        }
    }
    let k_avail = k_avail_sum.total();

    let (comp_price, prod_cost, shortage) = if q_res <= 0.0 {
        (if any_avail { c_min } else { 0.0 }, 0.0, false)
    } else if !any_avail || q_res > k_avail + 1e-12 * k_avail.max(1.0) {
        let mut cost = CompensatedSum::new();
        for i in 0..n {
            let k = avail_caps[i];
            if k > 0.0 {
                cost.add(c1s[i] * k);
            }
        }
        let p = if any_avail {
            price_cap.max(c_max)
        } else {
            price_cap
        };
        (p, cost.total(), true)
    } else {
        let mut cum = CompensatedSum::new();
        let mut cost = CompensatedSum::new();
        let mut p_clear = c_max;
        let tol = 1e-12 * q_res.max(1.0);

        for idx in 0..n {
            let k = avail_caps[idx];
            if k <= 0.0 {
                continue;
            }
            let prev = cum.total();
            let next = prev + k;
            if next + tol >= q_res {
                let dispatch = (q_res - prev).clamp(0.0, k);
                cost.add(c1s[idx] * dispatch);

                let at_boundary = (next - q_res).abs() <= tol;
                if at_boundary && tie_convention != StackTieConvention::LeftLimit {
                    if let Some(next_idx) = ((idx + 1)..n).find(|&j| avail_caps[j] > 0.0) {
                        let c_left = c1s[idx];
                        let c_right = c1s[next_idx];
                        p_clear = match tie_convention {
                            StackTieConvention::LeftLimit => c_left,
                            StackTieConvention::Midpoint => 0.5 * (c_left + c_right),
                            StackTieConvention::RightLimit => c_right,
                        };
                    } else {
                        p_clear = c1s[idx];
                    }
                } else {
                    p_clear = c1s[idx];
                }
                break;
            } else {
                cum.add(k);
                cost.add(c1s[idx] * k);
            }
        }
        (p_clear, cost.total(), false)
    };

    let c_max_eff = if any_avail { c_max } else { 0.0 };
    let inframarginal_rent = comp_price.min(c_max_eff) * q_res - prod_cost;
    let scarcity_rent = (comp_price - c_max_eff).max(0.0) * q_res;

    let (elastic_price, elastic_qty, dwl) = match elasticity {
        None => (None, None, None),
        Some(0.0) => (Some(comp_price), Some(q_res), Some(0.0)),
        Some(eps) => {
            let (ep, eq, d) = solve_elastic_step_stack(
                stack, avail_caps, k_avail, c_max_eff, q_res, p_obs, price_cap, eps, prod_cost,
            );
            (Some(ep), Some(eq), Some(d))
        }
    };

    DrawOutcome {
        comp_price,
        prod_cost,
        inframarginal_rent,
        scarcity_rent,
        shortage,
        elastic_price,
        elastic_qty,
        dwl,
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_elastic_step_stack(
    stack: &SortedStack,
    avail_caps: &[f64],
    k_avail: f64,
    c_max: f64,
    q_res: f64,
    p_obs: f64,
    price_cap: f64,
    eps: f64,
    inelastic_cost: f64,
) -> (f64, f64, f64) {
    if q_res <= 0.0 || p_obs <= 0.0 || k_avail <= 0.0 {
        return (price_cap, 0.0, 0.0);
    }

    let q_dem = |p: f64| -> f64 {
        if p <= 0.0 {
            f64::INFINITY
        } else {
            q_res * (p / p_obs).powf(eps)
        }
    };
    let p_inv = |q: f64| -> f64 {
        if q <= 0.0 {
            f64::INFINITY
        } else {
            p_obs * (q / q_res).powf(1.0 / eps)
        }
    };

    let mut cum = 0.0_f64;
    let mut found: Option<(f64, f64)> = None;

    for i in 0..stack.len() {
        let k = avail_caps[i];
        if k <= 0.0 {
            continue;
        }
        let c1 = stack.c1[i];
        let q_lo = cum;
        let q_hi = cum + k;
        let d_at_c = q_dem(c1);
        if d_at_c < q_lo {
            let p_star = p_inv(q_lo);
            found = Some((p_star, q_lo));
            break;
        }
        if d_at_c <= q_hi {
            found = Some((c1, d_at_c));
            break;
        }
        cum = q_hi;
    }

    let (p_star, q_star) = match found {
        Some(pair) => pair,
        None => {
            let p_cap_eff = price_cap.max(c_max);
            let d_at_cap = q_dem(p_cap_eff);
            if d_at_cap <= k_avail {
                (p_inv(k_avail).min(p_cap_eff), k_avail)
            } else {
                (p_cap_eff, k_avail)
            }
        }
    };

    let dwl = if p_obs > p_star && q_star > q_res {
        let c_qstar = step_stack_cost(stack, avail_caps, q_star);
        let c_q0 = if q_res <= k_avail {
            inelastic_cost
        } else {
            step_stack_cost(stack, avail_caps, q_res.min(k_avail))
        };
        let gross_u = constant_elasticity_utility_integral(p_obs, q_res, eps, q_res, q_star);
        (gross_u - (c_qstar - c_q0)).max(0.0)
    } else {
        0.0
    };

    (p_star, q_star, dwl)
}

fn step_stack_cost(stack: &SortedStack, avail_caps: &[f64], target_q: f64) -> f64 {
    let mut rem = target_q.max(0.0);
    let mut cost = CompensatedSum::new();
    for i in 0..stack.len() {
        let k = avail_caps[i];
        if k <= 0.0 || rem <= 0.0 {
            continue;
        }
        let d = rem.min(k);
        cost.add(stack.c1[i] * d);
        rem -= d;
    }
    cost.total()
}

fn constant_elasticity_utility_integral(p_obs: f64, q_res: f64, eps: f64, q0: f64, q1: f64) -> f64 {
    if q1 <= q0 || q0 <= 0.0 {
        return 0.0;
    }
    let exponent = 1.0 + 1.0 / eps;
    if exponent.abs() < 1e-10 {
        p_obs * q_res * (q1 / q0).ln()
    } else {
        let ratio_term = (q1 / q_res).powf(exponent) - (q0 / q_res).powf(exponent);
        p_obs * q_res * ratio_term / exponent
    }
}

/// Breakpoint event for general piecewise-linear supply curves (`c2 >= 0`).
#[derive(Debug, Clone, Copy)]
struct BreakpointEvent {
    price: f64,
    jump_mw: f64,
    delta_slope: f64,
}

#[derive(Debug, Clone, Copy)]
struct SupplySegment {
    p_start: f64,
    q_left: f64,
    q_right: f64,
    slope_after: f64,
}

/// Clear a general piecewise-linear (`c2 >= 0`) marginal-cost stack for a single draw
/// reusing pre-allocated workspace buffers (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn clear_piecewise_linear_draw(
    stack: &SortedStack,
    avail_caps: &[f64],
    q_res: f64,
    p_obs: f64,
    price_cap: f64,
    tie_convention: StackTieConvention,
    elasticity: Option<f64>,
    events: &mut Vec<BreakpointEvent>,
    segments: &mut Vec<SupplySegment>,
    tied_step_units: &mut Vec<usize>,
) -> DrawOutcome {
    events.clear();
    segments.clear();
    let mut k_avail_sum = CompensatedSum::new();
    let mut c_min = f64::INFINITY;
    let mut c_max = 0.0_f64;
    let mut any_avail = false;

    let n = stack.len();
    for i in 0..n {
        let k = avail_caps[i];
        if k <= 0.0 {
            continue;
        }
        let c1 = stack.c1[i];
        let c2 = stack.c2[i];
        any_avail = true;
        k_avail_sum.add(k);
        if c1 < c_min {
            c_min = c1;
        }
        let unit_top = c1 + c2 * k;
        if unit_top > c_max {
            c_max = unit_top;
        }
        if c2 == 0.0 {
            events.push(BreakpointEvent {
                price: c1,
                jump_mw: k,
                delta_slope: 0.0,
            });
        } else {
            let inv_c2 = 1.0 / c2;
            events.push(BreakpointEvent {
                price: c1,
                jump_mw: 0.0,
                delta_slope: inv_c2,
            });
            events.push(BreakpointEvent {
                price: unit_top,
                jump_mw: 0.0,
                delta_slope: -inv_c2,
            });
        }
    }

    let k_avail = k_avail_sum.total();
    events.sort_by(|a, b| a.price.total_cmp(&b.price));

    // Coalesce breakpoints within 1e-13
    let mut cur_q = 0.0_f64;
    let mut cur_slope = 0.0_f64;
    let mut prev_p: Option<f64> = None;

    let mut i = 0;
    while i < events.len() {
        let p = events[i].price;
        if let Some(pp) = prev_p {
            cur_q += cur_slope * (p - pp);
        }
        let q_left = cur_q;
        let mut jump = 0.0;
        let mut ds = 0.0;
        while i < events.len() && (events[i].price - p).abs() <= 1e-13 * (1.0 + p.abs()) {
            jump += events[i].jump_mw;
            ds += events[i].delta_slope;
            i += 1;
        }
        cur_q = q_left + jump;
        cur_slope = (cur_slope + ds).max(0.0);
        segments.push(SupplySegment {
            p_start: p,
            q_left,
            q_right: cur_q,
            slope_after: cur_slope,
        });
        prev_p = Some(p);
    }

    let (comp_price, prod_cost, shortage) = if q_res <= 0.0 {
        (if any_avail { c_min } else { 0.0 }, 0.0, false)
    } else if !any_avail || q_res > k_avail + 1e-12 * k_avail.max(1.0) {
        let mut cost = CompensatedSum::new();
        for idx in 0..n {
            let k = avail_caps[idx];
            if k > 0.0 {
                cost.add(stack.c1[idx] * k + 0.5 * stack.c2[idx] * k * k);
            }
        }
        let p = if any_avail {
            price_cap.max(c_max)
        } else {
            price_cap
        };
        (p, cost.total(), true)
    } else {
        let p_clear = find_price_on_segments(segments, q_res, tie_convention);
        let cost = piecewise_stack_cost(stack, avail_caps, p_clear, q_res, tied_step_units);
        (p_clear, cost, false)
    };

    let c_max_eff = if any_avail { c_max } else { 0.0 };
    let inframarginal_rent = comp_price.min(c_max_eff) * q_res - prod_cost;
    let scarcity_rent = (comp_price - c_max_eff).max(0.0) * q_res;

    let (elastic_price, elastic_qty, dwl) = match elasticity {
        None => (None, None, None),
        Some(0.0) => (Some(comp_price), Some(q_res), Some(0.0)),
        Some(eps) => {
            let (ep, eq, d) = solve_elastic_piecewise(
                stack,
                avail_caps,
                segments,
                k_avail,
                c_max_eff,
                q_res,
                p_obs,
                price_cap,
                eps,
                prod_cost,
                tied_step_units,
            );
            (Some(ep), Some(eq), Some(d))
        }
    };

    DrawOutcome {
        comp_price,
        prod_cost,
        inframarginal_rent,
        scarcity_rent,
        shortage,
        elastic_price,
        elastic_qty,
        dwl,
    }
}

fn find_price_on_segments(
    segments: &[SupplySegment],
    target_q: f64,
    tie_convention: StackTieConvention,
) -> f64 {
    let tol = 1e-12 * target_q.max(1.0);
    for idx in 0..segments.len() {
        let seg = segments[idx];
        if target_q <= seg.q_right + tol {
            // Check horizontal step boundary tie-breaking when slope_after == 0
            if (target_q - seg.q_right).abs() <= tol
                && seg.slope_after <= 1e-15
                && tie_convention != StackTieConvention::LeftLimit
                && idx + 1 < segments.len()
            {
                let p_next = segments[idx + 1].p_start;
                return match tie_convention {
                    StackTieConvention::LeftLimit => seg.p_start,
                    StackTieConvention::Midpoint => 0.5 * (seg.p_start + p_next),
                    StackTieConvention::RightLimit => p_next,
                };
            }
            return seg.p_start;
        }
        if idx + 1 < segments.len() {
            let next = segments[idx + 1];
            if target_q <= next.q_left + tol && seg.slope_after > 0.0 {
                return seg.p_start + (target_q - seg.q_right) / seg.slope_after;
            }
        }
    }
    segments.last().map(|s| s.p_start).unwrap_or(0.0)
}

fn piecewise_stack_cost(
    stack: &SortedStack,
    avail_caps: &[f64],
    price: f64,
    target_q: f64,
    tied_step_units: &mut Vec<usize>,
) -> f64 {
    let tol = 1e-12 * (1.0 + price.abs());
    let mut dispatched = CompensatedSum::new();
    let mut cost = CompensatedSum::new();
    tied_step_units.clear();

    for idx in 0..stack.len() {
        let k = avail_caps[idx];
        if k <= 0.0 {
            continue;
        }
        let c1 = stack.c1[idx];
        let c2 = stack.c2[idx];
        if c2 > 0.0 {
            if price > c1 {
                let q = ((price - c1) / c2).min(k);
                dispatched.add(q);
                cost.add(c1 * q + 0.5 * c2 * q * q);
            }
        } else if price > c1 + tol {
            dispatched.add(k);
            cost.add(c1 * k);
        } else if (price - c1).abs() <= tol {
            tied_step_units.push(idx);
        }
    }

    let mut rem = (target_q - dispatched.total()).max(0.0);
    for &idx in tied_step_units.iter() {
        if rem <= 0.0 {
            break;
        }
        let d = rem.min(avail_caps[idx]);
        cost.add(stack.c1[idx] * d);
        rem -= d;
    }

    cost.total()
}

#[allow(clippy::too_many_arguments)]
fn solve_elastic_piecewise(
    stack: &SortedStack,
    avail_caps: &[f64],
    segments: &[SupplySegment],
    k_avail: f64,
    c_max: f64,
    q_res: f64,
    p_obs: f64,
    price_cap: f64,
    eps: f64,
    inelastic_cost: f64,
    tied_step_units: &mut Vec<usize>,
) -> (f64, f64, f64) {
    if q_res <= 0.0 || p_obs <= 0.0 || k_avail <= 0.0 || segments.is_empty() {
        return (price_cap, 0.0, 0.0);
    }

    let q_dem = |p: f64| -> f64 {
        if p <= 0.0 {
            f64::INFINITY
        } else {
            q_res * (p / p_obs).powf(eps)
        }
    };
    let p_inv = |q: f64| -> f64 {
        if q <= 0.0 {
            f64::INFINITY
        } else {
            p_obs * (q / q_res).powf(1.0 / eps)
        }
    };

    let mut found: Option<(f64, f64)> = None;
    for idx in 0..segments.len() {
        let seg = segments[idx];
        let d_at_p = q_dem(seg.p_start);
        if d_at_p < seg.q_left {
            // Should have been caught on previous interval unless idx == 0 (impossible since q_left == 0)
            let p_star = p_inv(seg.q_left);
            found = Some((p_star, seg.q_left));
            break;
        }
        if d_at_p <= seg.q_right {
            found = Some((seg.p_start, d_at_p));
            break;
        }
        if idx + 1 < segments.len() {
            let next = segments[idx + 1];
            let d_next = q_dem(next.p_start);
            if d_next < next.q_left {
                // Strictly inside (seg.p_start, next.p_start)
                if seg.slope_after <= 1e-15 {
                    let q_star = seg.q_right;
                    let p_star = p_inv(q_star);
                    found = Some((p_star, q_star));
                } else {
                    // Solve S(p) - Q_dem(p) = 0 on [seg.p_start, next.p_start] via bisection
                    let mut lo = seg.p_start;
                    let mut hi = next.p_start;
                    for _ in 0..80 {
                        let mid = 0.5 * (lo + hi);
                        let s_mid = seg.q_right + seg.slope_after * (mid - seg.p_start);
                        let f_mid = s_mid - q_dem(mid);
                        if f_mid.abs() <= 1e-13 * (1.0 + s_mid) || (hi - lo) <= 1e-13 * (1.0 + mid)
                        {
                            lo = mid;
                            hi = mid;
                            break;
                        }
                        if f_mid < 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let p_star = 0.5 * (lo + hi);
                    let q_star = seg.q_right + seg.slope_after * (p_star - seg.p_start);
                    found = Some((p_star, q_star));
                }
                break;
            }
        }
    }

    let (p_star, q_star) = match found {
        Some(pair) => pair,
        None => {
            let p_cap_eff = price_cap.max(c_max);
            let d_at_cap = q_dem(p_cap_eff);
            if d_at_cap <= k_avail {
                (p_inv(k_avail).min(p_cap_eff), k_avail)
            } else {
                (p_cap_eff, k_avail)
            }
        }
    };

    let dwl = if p_obs > p_star && q_star > q_res {
        let c_qstar = piecewise_stack_cost(stack, avail_caps, p_star, q_star, tied_step_units);
        let c_q0 = if q_res <= k_avail {
            inelastic_cost
        } else {
            let p0 = find_price_on_segments(segments, k_avail, StackTieConvention::LeftLimit);
            piecewise_stack_cost(stack, avail_caps, p0, k_avail, tied_step_units)
        };
        let gross_u = constant_elasticity_utility_integral(p_obs, q_res, eps, q_res, q_star);
        (gross_u - (c_qstar - c_q0)).max(0.0)
    } else {
        0.0
    };

    (p_star, q_star, dwl)
}

/// Circular moving-block bootstrap (Politis & Romano 1992; BBW 2002 Section III.C).
///
/// Precomputes exact Neumaier-compensated full-block totals for every circular starting index
/// so each full block in every replication accumulates in `O(1)` time (24x-168x faster).
fn run_circular_block_bootstrap(
    hourly: &[BbwHourResult],
    config: &BbwConfig,
) -> Result<BbwBootstrapSummary> {
    let t_len = hourly.len();
    let b_reps = config.bootstrap_replications;
    let block_len = config.bootstrap_block_hours.min(t_len).max(1);
    let num_blocks = t_len.div_ceil(block_len);
    let full_blocks = t_len / block_len;
    let tail_len = t_len % block_len;

    // Compact arrays for cache-friendly resampling
    let e_vec: Vec<f64> = hourly.iter().map(|h| h.observed_expenditure).collect();
    let dr_vec: Vec<f64> = hourly.iter().map(|h| h.oligopoly_rent).collect();
    let q_vec: Vec<f64> = hourly.iter().map(|h| h.residual_demand_mw).collect();
    let pcq_vec: Vec<f64> = hourly
        .iter()
        .map(|h| h.competitive_price * h.residual_demand_mw)
        .collect();

    // Precompute exact compensated sums for every circular full block of length `block_len`.
    let mut blk_e = vec![0.0_f64; t_len];
    let mut blk_dr = vec![0.0_f64; t_len];
    let mut blk_q = vec![0.0_f64; t_len];
    let mut blk_pcq = vec![0.0_f64; t_len];
    for start in 0..t_len {
        let mut se = CompensatedSum::new();
        let mut sdr = CompensatedSum::new();
        let mut sq = CompensatedSum::new();
        let mut spcq = CompensatedSum::new();
        for offset in 0..block_len {
            let idx = (start + offset) % t_len;
            se.add(e_vec[idx]);
            sdr.add(dr_vec[idx]);
            sq.add(q_vec[idx]);
            spcq.add(pcq_vec[idx]);
        }
        blk_e[start] = se.total();
        blk_dr[start] = sdr.total();
        blk_q[start] = sq.total();
        blk_pcq[start] = spcq.total();
    }

    let n_threads = resolve_thread_count(config.num_threads, b_reps);
    let seed = config.bootstrap_seed;

    let run_range = |start_r: usize, end_r: usize| -> Result<Vec<(f64, f64, f64)>> {
        let mut out = Vec::with_capacity(end_r - start_r);
        for r in start_r..end_r {
            let mut rng = Xoshiro256StarStar::from_seed_and_stream(seed, r as u64);
            let mut sum_e = CompensatedSum::new();
            let mut sum_dr = CompensatedSum::new();
            let mut sum_q = CompensatedSum::new();
            let mut sum_pcq = CompensatedSum::new();

            for _ in 0..full_blocks {
                let start = rng.next_usize_below(t_len)?;
                sum_e.add(blk_e[start]);
                sum_dr.add(blk_dr[start]);
                sum_q.add(blk_q[start]);
                sum_pcq.add(blk_pcq[start]);
            }
            if tail_len > 0 {
                let start = rng.next_usize_below(t_len)?;
                for offset in 0..tail_len {
                    let idx = (start + offset) % t_len;
                    sum_e.add(e_vec[idx]);
                    sum_dr.add(dr_vec[idx]);
                    sum_q.add(q_vec[idx]);
                    sum_pcq.add(pcq_vec[idx]);
                }
            }
            debug_assert_eq!(full_blocks + usize::from(tail_len > 0), num_blocks);

            let tot_e = sum_e.total();
            let tot_dr = sum_dr.total();
            let tot_q = sum_q.total();
            let lerner = if tot_e.abs() > 0.0 {
                tot_dr / tot_e
            } else {
                0.0
            };
            let comp_p = if tot_q.abs() > 0.0 {
                sum_pcq.total() / tot_q
            } else {
                0.0
            };
            out.push((tot_dr, lerner, comp_p));
        }
        Ok(out)
    };

    let reps: Vec<(f64, f64, f64)> = if n_threads <= 1 || b_reps < 64 {
        run_range(0, b_reps)?
    } else {
        let chunk = b_reps.div_ceil(n_threads);
        let mut parts: Vec<Result<Vec<(f64, f64, f64)>>> = Vec::with_capacity(n_threads);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start_r = t * chunk;
                if start_r >= b_reps {
                    break;
                }
                let end_r = (start_r + chunk).min(b_reps);
                let run_fn = &run_range;
                handles.push(s.spawn(move || run_fn(start_r, end_r)));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => parts.push(res),
                    Err(_) => parts.push(Err(PowermktError::InvalidDomain {
                        message: "BBW bootstrap thread panicked unexpectedly".to_string(),
                    })),
                }
            }
        });
        let mut all = Vec::with_capacity(b_reps);
        for part in parts {
            all.extend(part?);
        }
        all
    };

    let mut dr_stats = WelfordStats::new();
    let mut lerner_stats = WelfordStats::new();
    let mut cp_stats = WelfordStats::new();
    let mut dr_sorted = Vec::with_capacity(b_reps);
    let mut lerner_sorted = Vec::with_capacity(b_reps);

    for (dr, l, cp) in reps {
        dr_stats.push(dr);
        lerner_stats.push(l);
        cp_stats.push(cp);
        dr_sorted.push(dr);
        lerner_sorted.push(l);
    }

    dr_sorted.sort_by(f64::total_cmp);
    lerner_sorted.sort_by(f64::total_cmp);

    let alpha = 1.0 - config.confidence_level;
    let lo_q = 0.5 * alpha;
    let hi_q = 1.0 - 0.5 * alpha;

    Ok(BbwBootstrapSummary {
        replications: b_reps,
        block_hours: block_len,
        confidence_level: config.confidence_level,
        oligopoly_rent_se: dr_stats.std_dev_sample().unwrap_or(0.0),
        oligopoly_rent_ci_low: empirical_quantile_sorted(&dr_sorted, lo_q)?,
        oligopoly_rent_ci_high: empirical_quantile_sorted(&dr_sorted, hi_q)?,
        lerner_index_se: lerner_stats.std_dev_sample().unwrap_or(0.0),
        lerner_index_ci_low: empirical_quantile_sorted(&lerner_sorted, lo_q)?,
        lerner_index_ci_high: empirical_quantile_sorted(&lerner_sorted, hi_q)?,
        competitive_price_se: cp_stats.std_dev_sample().unwrap_or(0.0),
    })
}

fn compute_bbw_inference(
    hourly: &[BbwHourResult],
    total_e: f64,
    total_dr: f64,
    weighted_lerner: f64,
    config: &BbwConfig,
) -> Result<BbwInferenceSummary> {
    let t_len = hourly.len();
    if t_len == 0 {
        return Ok(BbwInferenceSummary {
            mean_hourly_oligopoly_rent: 0.0,
            analytic_se_total_rent: 0.0,
            hac_bandwidth: 0,
            hac_se_total_rent: 0.0,
            num_clusters: 0,
            cluster_df: 0,
            cluster_se_total_rent: 0.0,
            lerner_analytic_se: 0.0,
            lerner_hac_se: 0.0,
            lerner_cluster_se: 0.0,
            hac_z_stat: 0.0,
            hac_p_value: 1.0,
            cluster_t_stat: 0.0,
            cluster_p_value: 1.0,
            sign_permutation_p_value: 1.0,
        });
    }

    let mean_dr = total_dr / (t_len as f64);
    if t_len == 1 {
        return Ok(BbwInferenceSummary {
            mean_hourly_oligopoly_rent: mean_dr,
            analytic_se_total_rent: 0.0,
            hac_bandwidth: 0,
            hac_se_total_rent: 0.0,
            num_clusters: 1,
            cluster_df: 0,
            cluster_se_total_rent: 0.0,
            lerner_analytic_se: 0.0,
            lerner_hac_se: 0.0,
            lerner_cluster_se: 0.0,
            hac_z_stat: 0.0,
            hac_p_value: 1.0,
            cluster_t_stat: 0.0,
            cluster_p_value: 1.0,
            sign_permutation_p_value: 1.0,
        });
    }

    let mut y_centered = Vec::with_capacity(t_len);
    let mut u_ratio = Vec::with_capacity(t_len);
    let mut sum_y2 = CompensatedSum::new();
    let mut sum_u2 = CompensatedSum::new();

    for hr in hourly {
        let yc = hr.oligopoly_rent - mean_dr;
        let ut = hr.oligopoly_rent - weighted_lerner * hr.observed_expenditure;
        sum_y2.add(yc * yc);
        sum_u2.add(ut * ut);
        y_centered.push(yc);
        u_ratio.push(ut);
    }

    let dof_scale = (t_len as f64) / ((t_len - 1) as f64);
    let var_iid_tot = (dof_scale * sum_y2.total()).max(0.0);
    let var_iid_u = (dof_scale * sum_u2.total()).max(0.0);
    let analytic_se_total_rent = var_iid_tot.sqrt();
    let inv_abs_e = if total_e.abs() > 0.0 {
        1.0 / total_e.abs()
    } else {
        0.0
    };
    let lerner_analytic_se = var_iid_u.sqrt() * inv_abs_e;

    // Newey-West Bartlett-kernel HAC variance of sum_t Y_t and sum_t u_t via 4x-unrolled dots
    let default_bw = (4.0 * ((t_len as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
    let hac_bw = default_bw.min(t_len - 1);
    let mut cov_y_hac = sum_y2.total();
    let mut cov_u_hac = sum_u2.total();
    for lag in 1..=hac_bw {
        let weight = 1.0 - (lag as f64) / ((hac_bw + 1) as f64);
        let cy = compensated_dot_unrolled_4(&y_centered[lag..], &y_centered[..t_len - lag]);
        let cu = compensated_dot_unrolled_4(&u_ratio[lag..], &u_ratio[..t_len - lag]);
        cov_y_hac += 2.0 * weight * cy;
        cov_u_hac += 2.0 * weight * cu;
    }
    let hac_se_total_rent = (dof_scale * cov_y_hac).max(0.0).sqrt();
    let lerner_hac_se = (dof_scale * cov_u_hac).max(0.0).sqrt() * inv_abs_e;

    // Cluster-robust CR1 standard errors across contiguous time blocks
    let raw_block = config.bootstrap_block_hours.max(1);
    let cl_size = if t_len >= 2 * raw_block { raw_block } else { 1 };
    let m_clusters = t_len.div_ceil(cl_size);
    let cluster_df = m_clusters - 1;
    let cl_scale = (m_clusters as f64) / (cluster_df as f64);

    let mut cl_y_sq = CompensatedSum::new();
    let mut cl_u_sq = CompensatedSum::new();
    let mut raw_block_sums = Vec::with_capacity(m_clusters);

    for (yc_chunk, (u_chunk, hr_chunk)) in y_centered
        .chunks(cl_size)
        .zip(u_ratio.chunks(cl_size).zip(hourly.chunks(cl_size)))
    {
        let gy: f64 = yc_chunk.iter().sum();
        let gu: f64 = u_chunk.iter().sum();
        let g_raw: f64 = hr_chunk.iter().map(|h| h.oligopoly_rent).sum();
        cl_y_sq.add(gy * gy);
        cl_u_sq.add(gu * gu);
        raw_block_sums.push(g_raw);
    }

    let cluster_se_total_rent = (cl_scale * cl_y_sq.total()).max(0.0).sqrt();
    let lerner_cluster_se = (cl_scale * cl_u_sq.total()).max(0.0).sqrt() * inv_abs_e;

    let hac_z_stat = if hac_se_total_rent > 0.0 {
        total_dr / hac_se_total_rent
    } else {
        0.0
    };
    let hac_p_value = if hac_se_total_rent > 0.0 {
        two_sided_z_pvalue(hac_z_stat)
    } else if total_dr == 0.0 {
        1.0
    } else {
        0.0
    };

    let cluster_t_stat = if cluster_se_total_rent > 0.0 {
        total_dr / cluster_se_total_rent
    } else {
        0.0
    };
    let cluster_p_value = if cluster_se_total_rent > 0.0 {
        two_sided_t_pvalue(cluster_t_stat, cluster_df as f64)?
    } else if total_dr == 0.0 {
        1.0
    } else {
        0.0
    };

    let n_perm = 1_000usize;
    let obs_abs = total_dr.abs();
    let tol = 1e-12 * (1.0 + obs_abs);
    let perm_seed = config.bootstrap_seed ^ 0xBB02_2002;
    let n_threads = resolve_thread_count(config.num_threads, n_perm);
    let count_range = |start_p: usize, end_p: usize| -> usize {
        let mut local_exceed = 0usize;
        for p_idx in start_p..end_p {
            let mut rng = Xoshiro256StarStar::from_seed_and_stream(perm_seed, p_idx as u64);
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let (chunks, tail) = raw_block_sums.as_chunks::<4>();
            for c in chunks {
                s0 += rng.rademacher() * c[0];
                s1 += rng.rademacher() * c[1];
                s2 += rng.rademacher() * c[2];
                s3 += rng.rademacher() * c[3];
            }
            let mut rem = 0.0_f64;
            for &bs in tail {
                rem += rng.rademacher() * bs;
            }
            let perm_sum = ((s0 + s1) + (s2 + s3)) + rem;
            if perm_sum.abs() + tol >= obs_abs {
                local_exceed += 1;
            }
        }
        local_exceed
    };

    let exceed: usize = if n_threads <= 1 || m_clusters < 64 {
        count_range(0, n_perm)
    } else {
        let chunk = n_perm.div_ceil(n_threads);
        let mut total = 0usize;
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start_p = t * chunk;
                if start_p >= n_perm {
                    break;
                }
                let end_p = (start_p + chunk).min(n_perm);
                let f_ref = &count_range;
                handles.push(s.spawn(move || f_ref(start_p, end_p)));
            }
            for h in handles {
                if let Ok(c) = h.join() {
                    total += c;
                }
            }
        });
        total
    };
    let sign_permutation_p_value = ((exceed + 1) as f64) / ((n_perm + 1) as f64);

    Ok(BbwInferenceSummary {
        mean_hourly_oligopoly_rent: mean_dr,
        analytic_se_total_rent,
        hac_bandwidth: hac_bw,
        hac_se_total_rent,
        num_clusters: m_clusters,
        cluster_df,
        cluster_se_total_rent,
        lerner_analytic_se,
        lerner_hac_se,
        lerner_cluster_se,
        hac_z_stat,
        hac_p_value,
        cluster_t_stat,
        cluster_p_value,
        sign_permutation_p_value,
    })
}
