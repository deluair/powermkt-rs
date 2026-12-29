//! Pivotal Supplier Index (PSI), Residual Supply Index (RSI), Three-Pivotal-Supplier (TPS),
//! HHI concentration, and Lerner/BMS (2008) structural market-power screens across 8,760 hours.

use std::thread;

use crate::error::{PowermktError, Result};
use crate::linalg::{
    compensated_dot_unrolled_4, compensated_sum_unrolled_4, empirical_quantile_sorted,
    sum_unrolled_4, two_sided_t_pvalue, CompensatedSum, DenseMatrix, OlsFit, WelfordStats,
};
use crate::rng::Xoshiro256StarStar;
use crate::types::{Fleet, MarketHour};

/// Capacity accounting basis used when evaluating structural supply screens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapacityBasis {
    /// Dependable full capacity `K_i` (MW).
    FullCapacity,
    /// EFOR-derated expected available capacity `(1 - EFOR_i) * K_i` (MW).
    EforDerated,
}

/// Regulatory HHI classification tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConcentrationRegime {
    /// Unconcentrated market (`HHI < moderate_threshold`).
    Unconcentrated,
    /// Moderately concentrated market (`moderate_threshold <= HHI < high_threshold`).
    ModeratelyConcentrated,
    /// Highly concentrated market (`HHI >= high_threshold`).
    HighlyConcentrated,
}

/// Configuration for [`PivotalAnalyzer`].
#[derive(Debug, Clone, PartialEq)]
pub struct PivotalConfig {
    /// Capacity basis (full dependable vs EFOR-derated).
    pub capacity_basis: CapacityBasis,
    /// Empirical RSI warning threshold (CAISO standard `1.10`, Sheffrin 2002).
    pub rsi_warning_threshold: f64,
    /// Number of joint suppliers `k` for the `k`-pivotal screen (default `3` for FERC/PJM TPS).
    pub joint_pivotal_k: usize,
    /// Moderate HHI threshold on the 0..10,000 scale (default `1500.0`; 2023 DOJ/FTC option `1800.0`).
    pub hhi_moderate_threshold: f64,
    /// High HHI threshold on the 0..10,000 scale (default `2500.0`).
    pub hhi_high_threshold: f64,
    /// Optional default demand elasticity `epsilon < 0` for theoretical Cournot-Lerner screens.
    pub default_demand_elasticity: Option<f64>,
    /// Whether to include non-strategic fringe firms in capacity totals (default `true`).
    pub include_fringe_in_total_supply: bool,
    /// Number of worker threads (`0` = auto-detect available parallelism).
    pub num_threads: usize,
}

impl Default for PivotalConfig {
    fn default() -> Self {
        Self {
            capacity_basis: CapacityBasis::EforDerated,
            rsi_warning_threshold: 1.10,
            joint_pivotal_k: 3,
            hhi_moderate_threshold: 1_500.0,
            hhi_high_threshold: 2_500.0,
            default_demand_elasticity: None,
            include_fringe_in_total_supply: true,
            num_threads: 0,
        }
    }
}

impl PivotalConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<()> {
        PowermktError::check_finite(self.rsi_warning_threshold, "rsi_warning_threshold", 0)?;
        if self.rsi_warning_threshold <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "rsi_warning_threshold",
                value: self.rsi_warning_threshold,
                reason: "RSI warning threshold must be strictly positive",
            });
        }
        if self.joint_pivotal_k == 0 {
            return Err(PowermktError::InvalidParameter {
                name: "joint_pivotal_k",
                value: 0.0,
                reason: "joint pivotal supplier count k must be >= 1",
            });
        }
        PowermktError::check_finite(self.hhi_moderate_threshold, "hhi_moderate_threshold", 0)?;
        PowermktError::check_finite(self.hhi_high_threshold, "hhi_high_threshold", 0)?;
        if self.hhi_moderate_threshold < 0.0
            || self.hhi_high_threshold < self.hhi_moderate_threshold
            || self.hhi_high_threshold > 10_000.0
        {
            return Err(PowermktError::InvalidDomain {
                message: "HHI thresholds must satisfy 0 <= moderate <= high <= 10000".to_string(),
            });
        }
        if let Some(eps) = self.default_demand_elasticity {
            PowermktError::check_finite(eps, "default_demand_elasticity", 0)?;
            if eps >= 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name: "default_demand_elasticity",
                    value: eps,
                    reason: "demand elasticity for Lerner screen must be strictly negative",
                });
            }
        }
        Ok(())
    }

    fn classify_hhi(&self, hhi: f64) -> ConcentrationRegime {
        if hhi < self.hhi_moderate_threshold {
            ConcentrationRegime::Unconcentrated
        } else if hhi < self.hhi_high_threshold {
            ConcentrationRegime::ModeratelyConcentrated
        } else {
            ConcentrationRegime::HighlyConcentrated
        }
    }
}

/// Hourly market-power screen output for a single hour `t`.
#[derive(Debug, Clone, PartialEq)]
pub struct HourlyScreenResult {
    /// Hour index matching [`MarketHour::hour`].
    pub hour: usize,
    /// Residual dispatchable demand `Q_t^res` (MW).
    pub residual_demand_mw: f64,
    /// Total available dispatchable capacity `K_t^tot` (MW).
    pub total_available_capacity_mw: f64,
    /// Market-wide gross Residual Supply Index `min_f RSI_{f,t}` (`None` if `Q_t^res <= 0`).
    pub market_rsi: Option<f64>,
    /// Market-wide contract-adjusted (net) RSI (`None` if `Q_t^res <= 0`).
    pub market_rsi_net: Option<f64>,
    /// Joint `k`-pivotal RSI excluding the `k` largest suppliers (`None` if `Q_t^res <= 0`).
    pub joint_k_rsi: Option<f64>,
    /// Whether at least one strategic firm is strictly pivotal (`RSI_{f,t} < 1.0`).
    pub is_any_firm_pivotal: bool,
    /// Whether at least one strategic firm is strictly pivotal net of forward contracts (BMS 2008).
    pub is_any_firm_pivotal_net: bool,
    /// Whether the top `k` suppliers are jointly pivotal (`joint_k_rsi < 1.0`, e.g., FERC/PJM TPS).
    pub is_joint_k_pivotal: bool,
    /// ID of the most pivotal (lowest gross RSI) strategic firm, if any.
    pub dominant_firm_id: Option<usize>,
    /// Capacity-based HHI on the `[0, 10_000]` scale.
    pub capacity_hhi: f64,
    /// Contract-adjusted uncontracted capacity HHI on the `[0, 10_000]` scale.
    pub net_capacity_hhi: f64,
    /// Regulatory HHI classification for `capacity_hhi`.
    pub hhi_regime: ConcentrationRegime,
    /// Theoretical Cournot share-weighted Lerner index `HHI_norm / |eps|` (when elasticity is known).
    pub theoretical_cournot_lerner: Option<f64>,
    /// BMS (2008) contract-adjusted theoretical Lerner index (when elasticity is known).
    pub theoretical_bms_lerner: Option<f64>,
}

/// Longitudinal pivotal and RSI statistics for a single firm across all hours.
#[derive(Debug, Clone, PartialEq)]
pub struct FirmPivotalStats {
    /// Firm identifier.
    pub firm_id: usize,
    /// Firm name.
    pub firm_name: String,
    /// Available dispatchable capacity of this firm under the chosen basis (MW).
    pub available_capacity_mw: f64,
    /// Share of total dispatchable capacity `s_f in [0, 1]`.
    pub capacity_share: f64,
    /// Number of hours where this firm is strictly pivotal (`PSI_{f,t} == 1`).
    pub pivotal_hours: usize,
    /// Share of positive-demand hours where this firm is strictly pivotal.
    pub pivotal_share: f64,
    /// Number of hours where this firm is strictly pivotal net of forward contracts.
    pub pivotal_hours_net: usize,
    /// Share of positive-demand hours where this firm is strictly pivotal net of contracts.
    pub pivotal_share_net: f64,
    /// Number of hours where this firm fails the PJM/FERC `k`-pivotal screen (`TPS_{f,t}`).
    pub joint_k_pivotal_hours: usize,
    /// Mean gross RSI across positive-demand hours (`None` if no positive-demand hours).
    pub mean_rsi: Option<f64>,
    /// Minimum gross RSI across positive-demand hours (`None` if no positive-demand hours).
    pub min_rsi: Option<f64>,
    /// Mean contract-adjusted RSI across positive-demand hours.
    pub mean_rsi_net: Option<f64>,
}

/// Empirical quantile summary of a scalar hourly series (Hyndman-Fan Type 7).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantileSummary {
    /// 1st percentile.
    pub p01: f64,
    /// 5th percentile.
    pub p05: f64,
    /// 10th percentile.
    pub p10: f64,
    /// 25th percentile.
    pub p25: f64,
    /// Median (50th percentile).
    pub p50: f64,
    /// 75th percentile.
    pub p75: f64,
    /// 90th percentile.
    pub p90: f64,
    /// 95th percentile.
    pub p95: f64,
    /// 99th percentile.
    pub p99: f64,
}

/// Aggregate multi-hour summary returned by [`PivotalAnalyzer::analyze`].
#[derive(Debug, Clone, PartialEq)]
pub struct MarketScreenSummary {
    /// Total hours processed.
    pub total_hours: usize,
    /// Hours with strictly positive residual demand `Q_t^res > 0`.
    pub positive_demand_hours: usize,
    /// Hours with non-positive residual demand `Q_t^res <= 0`.
    pub non_positive_demand_hours: usize,
    /// Mean market gross RSI across positive-demand hours (`None` if none).
    pub mean_market_rsi: Option<f64>,
    /// Unbiased sample standard deviation (`n - 1` DOF) of market gross RSI.
    pub std_market_rsi: Option<f64>,
    /// Load-weighted mean market gross RSI.
    pub load_weighted_market_rsi: Option<f64>,
    /// Minimum market gross RSI observed.
    pub min_market_rsi: Option<f64>,
    /// Empirical quantiles of market gross RSI.
    pub market_rsi_quantiles: Option<QuantileSummary>,
    /// Fraction of positive-demand hours with `market_rsi < 1.0`.
    pub share_hours_rsi_below_1: f64,
    /// Fraction of positive-demand hours with `market_rsi < rsi_warning_threshold` (e.g., 1.10).
    pub share_hours_rsi_below_warning: f64,
    /// Fraction of positive-demand hours with contract-adjusted `market_rsi_net < 1.0`.
    pub share_hours_net_rsi_below_1: f64,
    /// Fraction of positive-demand hours failing the joint `k`-pivotal screen.
    pub share_hours_joint_k_pivotal: f64,
    /// Static capacity-based HHI on the `[0, 10_000]` scale.
    pub capacity_hhi: f64,
    /// Mean contract-adjusted capacity HHI across hours.
    pub mean_net_capacity_hhi: f64,
    /// Sheffrin (2002) RSI-price regression and pivotal regime permutation diagnostics.
    pub diagnostics: PivotalDiagnostics,
    /// Per-firm longitudinal pivotal and RSI metrics.
    pub firms: Vec<FirmPivotalStats>,
    /// Per-hour market screen records.
    pub hourly: Vec<HourlyScreenResult>,
}

/// Econometric diagnostics linking structural Residual Supply Index (`RSI_t`) to observed
/// wholesale clearing prices (Sheffrin 2002 CAISO screen & randomization regime test).
#[derive(Debug, Clone, PartialEq)]
pub struct PivotalDiagnostics {
    /// OLS slope `beta_1` in `P_t^obs = beta_0 + beta_1 * RSI_t + u_t` (`None` if RSI is constant or `N < 3`).
    pub sheffrin_rsi_slope: Option<f64>,
    /// White HC1 heteroskedasticity-robust standard error of `sheffrin_rsi_slope`.
    pub sheffrin_rsi_hc1_se: Option<f64>,
    /// Newey-West HAC standard error of `sheffrin_rsi_slope`.
    pub sheffrin_rsi_hac_se: Option<f64>,
    /// 24-hour day-cluster-robust CR1 standard error of `sheffrin_rsi_slope`.
    pub sheffrin_rsi_cluster_se: Option<f64>,
    /// Two-sided Newey-West HAC p-value testing `H_0: beta_1 = 0`.
    pub sheffrin_rsi_hac_p_value: Option<f64>,
    /// Regression `R^2` of observed price on `RSI_t`.
    pub sheffrin_r_squared: Option<f64>,
    /// Mean observed price in tight hours (`RSI_t < rsi_warning_threshold`).
    pub mean_price_tight_hours: Option<f64>,
    /// Mean observed price in unconstrained hours (`RSI_t >= rsi_warning_threshold`).
    pub mean_price_unconstrained_hours: Option<f64>,
    /// Difference in mean prices `mean_tight - mean_unconstrained` ($/MWh).
    pub tight_price_premium: Option<f64>,
    /// Welch unequal-variance two-sample t-statistic comparing tight vs unconstrained hours.
    pub welch_t_stat: Option<f64>,
    /// Two-sided Welch-Satterthwaite p-value comparing tight vs unconstrained hours.
    pub welch_p_value: Option<f64>,
    /// Deterministic Fisher-Yates randomization / permutation p-value (1,000 shuffles).
    pub permutation_p_value: Option<f64>,
}

/// Thread-local accumulator for per-firm longitudinal statistics.
#[derive(Debug, Clone)]
struct FirmAccum {
    pivotal_hours: usize,
    pivotal_hours_net: usize,
    joint_k_pivotal_hours: usize,
    rsi_stats: WelfordStats,
    rsi_net_stats: WelfordStats,
}

impl FirmAccum {
    fn new() -> Self {
        Self {
            pivotal_hours: 0,
            pivotal_hours_net: 0,
            joint_k_pivotal_hours: 0,
            rsi_stats: WelfordStats::new(),
            rsi_net_stats: WelfordStats::new(),
        }
    }

    fn merge(&mut self, other: &Self) {
        self.pivotal_hours += other.pivotal_hours;
        self.pivotal_hours_net += other.pivotal_hours_net;
        self.joint_k_pivotal_hours += other.joint_k_pivotal_hours;
        self.rsi_stats.merge(other.rsi_stats);
        self.rsi_net_stats.merge(other.rsi_net_stats);
    }
}

/// Precomputed static capacity summary of the fleet.
struct FleetCapProfile {
    firm_caps: Vec<f64>,
    firm_is_strategic: Vec<bool>,
    default_net_caps: Vec<f64>,
    default_net_capacity_hhi: f64,
    default_bms_contract_dot: f64,
    total_cap: f64,
    capacity_hhi: f64,
    hhi_norm: f64,
    capacity_shares: Vec<f64>,
    /// Top `k` largest included firms sorted descending by capacity: `(firm_id, cap)`.
    ranked_firms: Vec<(usize, f64)>,
    top_k_sum: f64,
    top_k_minus_1_sum: f64,
    top_k_set: Vec<bool>,
    /// Largest strategic (or overall if none strategic) firm ID and capacity for O(1) hourly RSI.
    dominant_firm_id: Option<usize>,
    dominant_rest_cap: f64,
    /// Minimum net residual supply `K_tot - max_f K_f^net` across strategic firms.
    dominant_rest_net_cap: f64,
}

/// Multi-hour PSI, RSI, TPS, HHI, and Lerner structural screen analyzer.
#[derive(Debug, Clone)]
pub struct PivotalAnalyzer {
    config: PivotalConfig,
}

impl PivotalAnalyzer {
    /// Create a validated [`PivotalAnalyzer`].
    pub fn new(config: PivotalConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Inspect the active configuration.
    pub fn config(&self) -> &PivotalConfig {
        &self.config
    }

    /// Compute hourly and aggregate PSI/RSI/TPS/HHI/Lerner screens across all supplied hours.
    pub fn analyze(&self, fleet: &Fleet, hours: &[MarketHour]) -> Result<MarketScreenSummary> {
        fleet.validate()?;
        if hours.is_empty() {
            return Err(PowermktError::EmptyInput {
                context: "PivotalAnalyzer::analyze hours",
            });
        }
        let n_firms = fleet.firms.len();
        for (idx, h) in hours.iter().enumerate() {
            h.validate(idx)?;
            if let Some(ref contracts) = h.firm_contracts_mw {
                if contracts.len() != n_firms {
                    return Err(PowermktError::DimensionMismatch {
                        expected: n_firms,
                        actual: contracts.len(),
                        context: "MarketHour::firm_contracts_mw",
                    });
                }
            }
        }

        let profile = build_capacity_profile(fleet, &self.config);
        let n_threads = if self.config.num_threads == 0 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            self.config.num_threads
        }
        .min(hours.len())
        .max(1);

        let all_default_contracts = hours.iter().all(|h| h.firm_contracts_mw.is_none());

        let (hourly, firm_stats_override): (
            Vec<HourlyScreenResult>,
            Option<Vec<FirmPivotalStats>>,
        ) = if all_default_contracts {
            // Fast O(T + F log T) path: fleet capacities and contracts are static across hours,
            // so hourly market RSI is O(1) per hour and firm pivotal counts reduce to binary searches
            // over the sorted residual-demand vector instead of an O(T * F) nested loop.
            let hourly: Vec<HourlyScreenResult> = if n_threads <= 1 || hours.len() < 512 {
                process_hour_chunk_static(hours, &profile, &self.config)
            } else {
                let chunk_size = hours.len().div_ceil(n_threads);
                let mut results: Vec<Result<Vec<HourlyScreenResult>>> =
                    Vec::with_capacity(n_threads);
                thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for chunk in hours.chunks(chunk_size) {
                        let prof_ref = &profile;
                        let cfg_ref = &self.config;
                        handles.push(
                            s.spawn(move || process_hour_chunk_static(chunk, prof_ref, cfg_ref)),
                        );
                    }
                    for h in handles {
                        match h.join() {
                            Ok(res) => results.push(Ok(res)),
                            Err(_) => results.push(Err(PowermktError::InvalidDomain {
                                message: "PivotalAnalyzer worker thread panicked unexpectedly"
                                    .to_string(),
                            })),
                        }
                    }
                });
                let mut all_hourly = Vec::with_capacity(hours.len());
                for part in results {
                    all_hourly.extend(part?);
                }
                all_hourly
            };

            let mut pos_q = Vec::with_capacity(hours.len());
            let mut sum_inv_q = CompensatedSum::new();
            let mut max_q = 0.0_f64;
            for hr in &hourly {
                let q = hr.residual_demand_mw;
                if q > 0.0 {
                    pos_q.push(q);
                    sum_inv_q.add(1.0 / q);
                    if q > max_q {
                        max_q = q;
                    }
                }
            }
            pos_q.sort_by(f64::total_cmp);
            let n_pos = pos_q.len();
            let pos_denom = if n_pos > 0 { n_pos as f64 } else { 1.0 };
            let mean_inv_q = if n_pos > 0 {
                Some(sum_inv_q.total() / pos_denom)
            } else {
                None
            };

            let firms: Vec<FirmPivotalStats> = fleet
                .firms
                .iter()
                .enumerate()
                .map(|(f_idx, firm)| {
                    let rest_cap = profile.total_cap - profile.firm_caps[f_idx];
                    let rest_net = profile.total_cap - profile.default_net_caps[f_idx];
                    let joint_withheld = if profile.top_k_set[f_idx] {
                        profile.top_k_sum
                    } else {
                        profile.firm_caps[f_idx] + profile.top_k_minus_1_sum
                    };
                    let tps_rest = profile.total_cap - joint_withheld;

                    let piv_h = n_pos - pos_q.partition_point(|&q| q <= rest_cap);
                    let piv_net_h = n_pos - pos_q.partition_point(|&q| q <= rest_net);
                    let tps_h = n_pos - pos_q.partition_point(|&q| q <= tps_rest);

                    FirmPivotalStats {
                        firm_id: firm.id,
                        firm_name: firm.name.clone(),
                        available_capacity_mw: profile.firm_caps[f_idx],
                        capacity_share: profile.capacity_shares[f_idx],
                        pivotal_hours: piv_h,
                        pivotal_share: if n_pos > 0 {
                            (piv_h as f64) / pos_denom
                        } else {
                            0.0
                        },
                        pivotal_hours_net: piv_net_h,
                        pivotal_share_net: if n_pos > 0 {
                            (piv_net_h as f64) / pos_denom
                        } else {
                            0.0
                        },
                        joint_k_pivotal_hours: tps_h,
                        mean_rsi: mean_inv_q.map(|m| rest_cap * m),
                        min_rsi: if n_pos > 0 {
                            Some(rest_cap / max_q)
                        } else {
                            None
                        },
                        mean_rsi_net: mean_inv_q.map(|m| rest_net * m),
                    }
                })
                .collect();

            (hourly, Some(firms))
        } else {
            let (hourly, firm_accums): (Vec<HourlyScreenResult>, Vec<FirmAccum>) = if n_threads <= 1
                || hours.len() < 64
            {
                process_hour_chunk(hours, &profile, &self.config)
            } else {
                let chunk_size = hours.len().div_ceil(n_threads);
                let mut results: Vec<Result<(Vec<HourlyScreenResult>, Vec<FirmAccum>)>> =
                    Vec::with_capacity(n_threads);
                thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for chunk in hours.chunks(chunk_size) {
                        let prof_ref = &profile;
                        let cfg_ref = &self.config;
                        handles.push(s.spawn(move || process_hour_chunk(chunk, prof_ref, cfg_ref)));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(res) => results.push(Ok(res)),
                            Err(_) => results.push(Err(PowermktError::InvalidDomain {
                                message: "PivotalAnalyzer worker thread panicked unexpectedly"
                                    .to_string(),
                            })),
                        }
                    }
                });
                let mut all_hourly = Vec::with_capacity(hours.len());
                let mut merged_firms = vec![FirmAccum::new(); n_firms];
                for part in results {
                    let (h_chunk, f_chunk) = part?;
                    all_hourly.extend(h_chunk);
                    for (dst, src) in merged_firms.iter_mut().zip(&f_chunk) {
                        dst.merge(src);
                    }
                }
                (all_hourly, merged_firms)
            };

            let positive_demand_hours = hourly
                .iter()
                .filter(|hr| hr.residual_demand_mw > 0.0)
                .count();
            let pos_denom = if positive_demand_hours > 0 {
                positive_demand_hours as f64
            } else {
                1.0
            };
            let firms: Vec<FirmPivotalStats> = fleet
                .firms
                .iter()
                .enumerate()
                .map(|(f_idx, firm)| {
                    let acc = &firm_accums[f_idx];
                    FirmPivotalStats {
                        firm_id: firm.id,
                        firm_name: firm.name.clone(),
                        available_capacity_mw: profile.firm_caps[f_idx],
                        capacity_share: profile.capacity_shares[f_idx],
                        pivotal_hours: acc.pivotal_hours,
                        pivotal_share: if positive_demand_hours > 0 {
                            (acc.pivotal_hours as f64) / pos_denom
                        } else {
                            0.0
                        },
                        pivotal_hours_net: acc.pivotal_hours_net,
                        pivotal_share_net: if positive_demand_hours > 0 {
                            (acc.pivotal_hours_net as f64) / pos_denom
                        } else {
                            0.0
                        },
                        joint_k_pivotal_hours: acc.joint_k_pivotal_hours,
                        mean_rsi: acc.rsi_stats.mean(),
                        min_rsi: acc.rsi_stats.min(),
                        mean_rsi_net: acc.rsi_net_stats.mean(),
                    }
                })
                .collect();
            (hourly, Some(firms))
        };

        let mut positive_demand_hours = 0usize;
        let mut non_positive_demand_hours = 0usize;
        let mut rsi_stats = WelfordStats::new();
        let mut rsi_values = Vec::with_capacity(hours.len());
        let mut load_weighted_rsi_num = CompensatedSum::new();
        let mut load_weighted_rsi_den = CompensatedSum::new();
        let mut net_hhi_sum = CompensatedSum::new();
        let mut count_rsi_lt_1 = 0usize;
        let mut count_rsi_lt_warn = 0usize;
        let mut count_net_rsi_lt_1 = 0usize;
        let mut count_joint_k = 0usize;

        for hr in &hourly {
            net_hhi_sum.add(hr.net_capacity_hhi);
            if hr.residual_demand_mw > 0.0 {
                positive_demand_hours += 1;
                if let Some(m_rsi) = hr.market_rsi {
                    rsi_stats.push(m_rsi);
                    rsi_values.push(m_rsi);
                    load_weighted_rsi_num.add(m_rsi * hr.residual_demand_mw);
                    load_weighted_rsi_den.add(hr.residual_demand_mw);
                    if m_rsi < 1.0 {
                        count_rsi_lt_1 += 1;
                    }
                    if m_rsi < self.config.rsi_warning_threshold {
                        count_rsi_lt_warn += 1;
                    }
                }
                if hr.is_any_firm_pivotal_net {
                    count_net_rsi_lt_1 += 1;
                }
                if hr.is_joint_k_pivotal {
                    count_joint_k += 1;
                }
            } else {
                non_positive_demand_hours += 1;
            }
        }

        let market_rsi_quantiles = if rsi_values.is_empty() {
            None
        } else {
            rsi_values.sort_by(f64::total_cmp);
            Some(QuantileSummary {
                p01: empirical_quantile_sorted(&rsi_values, 0.01)?,
                p05: empirical_quantile_sorted(&rsi_values, 0.05)?,
                p10: empirical_quantile_sorted(&rsi_values, 0.10)?,
                p25: empirical_quantile_sorted(&rsi_values, 0.25)?,
                p50: empirical_quantile_sorted(&rsi_values, 0.50)?,
                p75: empirical_quantile_sorted(&rsi_values, 0.75)?,
                p90: empirical_quantile_sorted(&rsi_values, 0.90)?,
                p95: empirical_quantile_sorted(&rsi_values, 0.95)?,
                p99: empirical_quantile_sorted(&rsi_values, 0.99)?,
            })
        };

        let load_weighted_market_rsi = if load_weighted_rsi_den.total() > 0.0 {
            Some(load_weighted_rsi_num.total() / load_weighted_rsi_den.total())
        } else {
            None
        };

        let pos_denom = if positive_demand_hours > 0 {
            positive_demand_hours as f64
        } else {
            1.0
        };

        let firms = firm_stats_override.unwrap_or_default();

        let diagnostics = compute_pivotal_diagnostics(hours, &hourly, &self.config)?;

        Ok(MarketScreenSummary {
            total_hours: hourly.len(),
            positive_demand_hours,
            non_positive_demand_hours,
            mean_market_rsi: rsi_stats.mean(),
            std_market_rsi: rsi_stats.std_dev_sample(),
            load_weighted_market_rsi,
            min_market_rsi: rsi_stats.min(),
            market_rsi_quantiles,
            share_hours_rsi_below_1: if positive_demand_hours > 0 {
                (count_rsi_lt_1 as f64) / pos_denom
            } else {
                0.0
            },
            share_hours_rsi_below_warning: if positive_demand_hours > 0 {
                (count_rsi_lt_warn as f64) / pos_denom
            } else {
                0.0
            },
            share_hours_net_rsi_below_1: if positive_demand_hours > 0 {
                (count_net_rsi_lt_1 as f64) / pos_denom
            } else {
                0.0
            },
            share_hours_joint_k_pivotal: if positive_demand_hours > 0 {
                (count_joint_k as f64) / pos_denom
            } else {
                0.0
            },
            capacity_hhi: profile.capacity_hhi,
            mean_net_capacity_hhi: net_hhi_sum.total() / (hourly.len() as f64),
            diagnostics,
            firms,
            hourly,
        })
    }

    /// Estimate the Sheffrin (2002) empirical markup-on-RSI regression
    /// `markup_t = beta_0 + beta_1 * RSI_t + u_t` with classical, HC1, Newey-West HAC,
    /// and 24-hour calendar-day cluster-robust standard errors.
    pub fn regress_markups_on_rsi(
        &self,
        screens: &MarketScreenSummary,
        hourly_markups: &[f64],
    ) -> Result<OlsFit> {
        if hourly_markups.len() != screens.hourly.len() {
            return Err(PowermktError::DimensionMismatch {
                expected: screens.hourly.len(),
                actual: hourly_markups.len(),
                context: "PivotalAnalyzer::regress_markups_on_rsi",
            });
        }
        let mut x_rows = Vec::with_capacity(screens.positive_demand_hours * 2);
        let mut y_vals = Vec::with_capacity(screens.positive_demand_hours);
        let mut clusters = Vec::with_capacity(screens.positive_demand_hours);

        for (idx, (hr, &mk)) in screens.hourly.iter().zip(hourly_markups).enumerate() {
            PowermktError::check_finite(mk, "hourly_markups", idx)?;
            if let Some(rsi) = hr.market_rsi {
                if rsi.is_finite() {
                    x_rows.push(1.0);
                    x_rows.push(rsi);
                    y_vals.push(mk);
                    clusters.push(hr.hour / 24);
                }
            }
        }
        let n = y_vals.len();
        let x = DenseMatrix::from_row_major(n, 2, x_rows)?;
        let use_clusters = if clusters
            .first()
            .is_some_and(|&first| clusters.iter().any(|&c| c != first))
        {
            Some(clusters.as_slice())
        } else {
            None
        };
        OlsFit::fit(&x, &y_vals, None, use_clusters)
    }
}

fn build_capacity_profile(fleet: &Fleet, config: &PivotalConfig) -> FleetCapProfile {
    let n_firms = fleet.firms.len();
    let mut firm_caps = vec![0.0_f64; n_firms];
    for u in &fleet.units {
        if u.is_must_take {
            continue;
        }
        if !config.include_fringe_in_total_supply && !fleet.firms[u.firm_id].is_strategic {
            continue;
        }
        let cap = match config.capacity_basis {
            CapacityBasis::FullCapacity => u.capacity_mw,
            CapacityBasis::EforDerated => u.derated_capacity_mw(),
        };
        firm_caps[u.firm_id] += cap;
    }

    let firm_is_strategic: Vec<bool> = fleet.firms.iter().map(|f| f.is_strategic).collect();
    let firm_default_contracts: Vec<f64> =
        fleet.firms.iter().map(|f| f.forward_contract_mw).collect();

    let mut tot_acc = CompensatedSum::new();
    for &c in &firm_caps {
        tot_acc.add(c);
    }
    let total_cap = tot_acc.total();

    let mut capacity_shares = vec![0.0_f64; n_firms];
    let mut hhi_norm_acc = CompensatedSum::new();
    if total_cap > 0.0 {
        for i in 0..n_firms {
            let s = firm_caps[i] / total_cap;
            capacity_shares[i] = s;
            hhi_norm_acc.add(s * s);
        }
    }
    let hhi_norm = hhi_norm_acc.total();
    let capacity_hhi = 10_000.0 * hhi_norm;

    // Precompute default contract-adjusted net capacities, net HHI, and BMS share-contract dot product.
    let mut default_net_caps = vec![0.0_f64; n_firms];
    let mut net_tot_acc = CompensatedSum::new();
    for i in 0..n_firms {
        let kn = (firm_caps[i] - firm_default_contracts[i]).max(0.0);
        default_net_caps[i] = kn;
        net_tot_acc.add(kn);
    }
    let net_tot = net_tot_acc.total();
    let mut net_hhi_norm = CompensatedSum::new();
    if net_tot > 0.0 {
        let inv_net = 1.0 / net_tot;
        for &kn in &default_net_caps {
            let sn = kn * inv_net;
            net_hhi_norm.add(sn * sn);
        }
    }
    let default_net_capacity_hhi = 10_000.0 * net_hhi_norm.total();
    let default_bms_contract_dot =
        compensated_dot_unrolled_4(&capacity_shares, &firm_default_contracts);

    // Rank strategic firms (or all firms if none marked strategic) descending by capacity.
    let any_strategic = firm_is_strategic.iter().any(|&s| s);
    let mut ranked_firms: Vec<(usize, f64)> = (0..n_firms)
        .filter(|&f| !any_strategic || firm_is_strategic[f])
        .map(|f| (f, firm_caps[f]))
        .collect();
    ranked_firms.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = config.joint_pivotal_k.min(ranked_firms.len());
    let k_minus_1 = config
        .joint_pivotal_k
        .saturating_sub(1)
        .min(ranked_firms.len());
    let top_k_sum: f64 = ranked_firms.iter().take(k).map(|x| x.1).sum();
    let top_k_minus_1_sum: f64 = ranked_firms.iter().take(k_minus_1).map(|x| x.1).sum();
    let mut top_k_set = vec![false; n_firms];
    for &(fid, _) in ranked_firms.iter().take(k) {
        top_k_set[fid] = true;
    }

    // Precompute the single dominant strategic firm (smallest rest_cap, tie-broken by lowest ID)
    // and minimum net rest capacity across strategic firms for O(1) hourly market RSI evaluation.
    let mut dominant_firm_id: Option<usize> = None;
    let mut dominant_rest_cap = f64::INFINITY;
    let mut dominant_rest_net_cap = f64::INFINITY;
    for f in 0..n_firms {
        if !any_strategic || firm_is_strategic[f] {
            let rest_cap = total_cap - firm_caps[f];
            if rest_cap < dominant_rest_cap {
                dominant_rest_cap = rest_cap;
                dominant_firm_id = Some(f);
            }
            let rest_net = total_cap - default_net_caps[f];
            if rest_net < dominant_rest_net_cap {
                dominant_rest_net_cap = rest_net;
            }
        }
    }

    FleetCapProfile {
        firm_caps,
        firm_is_strategic,
        default_net_caps,
        default_net_capacity_hhi,
        default_bms_contract_dot,
        total_cap,
        capacity_hhi,
        hhi_norm,
        capacity_shares,
        ranked_firms,
        top_k_sum,
        top_k_minus_1_sum,
        top_k_set,
        dominant_firm_id,
        dominant_rest_cap,
        dominant_rest_net_cap,
    }
}

/// Fast O(1)-per-hour screen evaluation when no per-hour contract overrides are present.
fn process_hour_chunk_static(
    hours: &[MarketHour],
    profile: &FleetCapProfile,
    config: &PivotalConfig,
) -> Vec<HourlyScreenResult> {
    let mut out = Vec::with_capacity(hours.len());
    let hhi_regime = config.classify_hhi(profile.capacity_hhi);
    let has_ranked = !profile.ranked_firms.is_empty();
    let joint_k_rest = profile.total_cap - profile.top_k_sum;
    let has_dom = profile.dominant_firm_id.is_some();

    for h in hours {
        let q_res = h.residual_demand_mw();
        if q_res <= 0.0 {
            out.push(HourlyScreenResult {
                hour: h.hour,
                residual_demand_mw: q_res,
                total_available_capacity_mw: profile.total_cap,
                market_rsi: None,
                market_rsi_net: None,
                joint_k_rsi: None,
                is_any_firm_pivotal: false,
                is_any_firm_pivotal_net: false,
                is_joint_k_pivotal: false,
                dominant_firm_id: None,
                capacity_hhi: profile.capacity_hhi,
                net_capacity_hhi: profile.default_net_capacity_hhi,
                hhi_regime,
                theoretical_cournot_lerner: None,
                theoretical_bms_lerner: None,
            });
            continue;
        }

        let market_rsi = if has_dom {
            Some(profile.dominant_rest_cap / q_res)
        } else {
            None
        };
        let market_rsi_net = if has_dom {
            Some(profile.dominant_rest_net_cap / q_res)
        } else {
            None
        };
        let is_any_firm_pivotal = has_dom && profile.dominant_rest_cap < q_res;
        let is_any_firm_pivotal_net = has_dom && profile.dominant_rest_net_cap < q_res;
        let joint_k_rsi = if has_ranked {
            Some(joint_k_rest / q_res)
        } else {
            None
        };
        let is_joint_k_pivotal = has_ranked && joint_k_rest < q_res;

        let eps_opt = h
            .demand_elasticity
            .or(config.default_demand_elasticity)
            .filter(|&e| e < 0.0);

        let (theoretical_cournot_lerner, theoretical_bms_lerner) = match eps_opt {
            Some(eps) => {
                let abs_eps = eps.abs();
                let cournot_l = profile.hhi_norm / abs_eps;
                let bms_l = (profile.hhi_norm - profile.default_bms_contract_dot / q_res) / abs_eps;
                (Some(cournot_l), Some(bms_l))
            }
            None => (None, None),
        };

        out.push(HourlyScreenResult {
            hour: h.hour,
            residual_demand_mw: q_res,
            total_available_capacity_mw: profile.total_cap,
            market_rsi,
            market_rsi_net,
            joint_k_rsi,
            is_any_firm_pivotal,
            is_any_firm_pivotal_net,
            is_joint_k_pivotal,
            dominant_firm_id: profile.dominant_firm_id,
            capacity_hhi: profile.capacity_hhi,
            net_capacity_hhi: profile.default_net_capacity_hhi,
            hhi_regime,
            theoretical_cournot_lerner,
            theoretical_bms_lerner,
        });
    }
    out
}

fn process_hour_chunk(
    hours: &[MarketHour],
    profile: &FleetCapProfile,
    config: &PivotalConfig,
) -> (Vec<HourlyScreenResult>, Vec<FirmAccum>) {
    let n_firms = profile.firm_caps.len();
    let mut out = Vec::with_capacity(hours.len());
    let mut firm_accums = vec![FirmAccum::new(); n_firms];
    let any_strategic = profile.firm_is_strategic.iter().any(|&s| s);
    let hhi_regime = config.classify_hhi(profile.capacity_hhi);

    let mut custom_net_caps = vec![0.0_f64; n_firms];

    for h in hours {
        let q_res = h.residual_demand_mw();
        let (net_caps_slice, net_capacity_hhi): (&[f64], f64) = match &h.firm_contracts_mw {
            None => (
                profile.default_net_caps.as_slice(),
                profile.default_net_capacity_hhi,
            ),
            Some(contracts) => {
                let mut net_tot_acc = CompensatedSum::new();
                for f in 0..n_firms {
                    let kn = (profile.firm_caps[f] - contracts[f]).max(0.0);
                    custom_net_caps[f] = kn;
                    net_tot_acc.add(kn);
                }
                let net_tot = net_tot_acc.total();
                let mut net_hhi_norm = CompensatedSum::new();
                if net_tot > 0.0 {
                    let inv_net = 1.0 / net_tot;
                    for &kn in &custom_net_caps {
                        let sn = kn * inv_net;
                        net_hhi_norm.add(sn * sn);
                    }
                }
                (custom_net_caps.as_slice(), 10_000.0 * net_hhi_norm.total())
            }
        };

        if q_res <= 0.0 {
            out.push(HourlyScreenResult {
                hour: h.hour,
                residual_demand_mw: q_res,
                total_available_capacity_mw: profile.total_cap,
                market_rsi: None,
                market_rsi_net: None,
                joint_k_rsi: None,
                is_any_firm_pivotal: false,
                is_any_firm_pivotal_net: false,
                is_joint_k_pivotal: false,
                dominant_firm_id: None,
                capacity_hhi: profile.capacity_hhi,
                net_capacity_hhi,
                hhi_regime,
                theoretical_cournot_lerner: None,
                theoretical_bms_lerner: None,
            });
            continue;
        }

        let mut min_rsi = f64::INFINITY;
        let mut min_rsi_net = f64::INFINITY;
        let mut dom_firm: Option<usize> = None;
        let mut any_pivotal = false;
        let mut any_pivotal_net = false;

        for f in 0..n_firms {
            let rest_cap = profile.total_cap - profile.firm_caps[f];
            let rsi_f = rest_cap / q_res;
            let rest_net = profile.total_cap - net_caps_slice[f];
            let rsi_net_f = rest_net / q_res;

            let is_piv = rest_cap < q_res;
            let is_piv_net = rest_net < q_res;

            // PJM/FERC k-pivotal test for firm f: firm f + (k-1) largest other suppliers
            let joint_withheld = if profile.top_k_set[f] {
                profile.top_k_sum
            } else {
                profile.firm_caps[f] + profile.top_k_minus_1_sum
            };
            let is_tps_f = (profile.total_cap - joint_withheld) < q_res;

            let acc = &mut firm_accums[f];
            acc.rsi_stats.push(rsi_f);
            acc.rsi_net_stats.push(rsi_net_f);
            if is_piv {
                acc.pivotal_hours += 1;
            }
            if is_piv_net {
                acc.pivotal_hours_net += 1;
            }
            if is_tps_f {
                acc.joint_k_pivotal_hours += 1;
            }

            if !any_strategic || profile.firm_is_strategic[f] {
                if rsi_f < min_rsi {
                    min_rsi = rsi_f;
                    dom_firm = Some(f);
                }
                if rsi_net_f < min_rsi_net {
                    min_rsi_net = rsi_net_f;
                }
                if is_piv {
                    any_pivotal = true;
                }
                if is_piv_net {
                    any_pivotal_net = true;
                }
            }
        }

        let joint_k_rsi = if !profile.ranked_firms.is_empty() {
            Some((profile.total_cap - profile.top_k_sum) / q_res)
        } else {
            None
        };
        let is_joint_k_pivotal =
            !profile.ranked_firms.is_empty() && (profile.total_cap - profile.top_k_sum) < q_res;

        let eps_opt = h
            .demand_elasticity
            .or(config.default_demand_elasticity)
            .filter(|&e| e < 0.0);

        let (theoretical_cournot_lerner, theoretical_bms_lerner) = match eps_opt {
            Some(eps) => {
                let abs_eps = eps.abs();
                let cournot_l = profile.hhi_norm / abs_eps;
                let contract_dot = match &h.firm_contracts_mw {
                    None => profile.default_bms_contract_dot,
                    Some(contracts) => {
                        compensated_dot_unrolled_4(&profile.capacity_shares, contracts)
                    }
                };
                let bms_l = (profile.hhi_norm - contract_dot / q_res) / abs_eps;
                (Some(cournot_l), Some(bms_l))
            }
            None => (None, None),
        };

        out.push(HourlyScreenResult {
            hour: h.hour,
            residual_demand_mw: q_res,
            total_available_capacity_mw: profile.total_cap,
            market_rsi: if min_rsi.is_finite() {
                Some(min_rsi)
            } else {
                None
            },
            market_rsi_net: if min_rsi_net.is_finite() {
                Some(min_rsi_net)
            } else {
                None
            },
            joint_k_rsi,
            is_any_firm_pivotal: any_pivotal,
            is_any_firm_pivotal_net: any_pivotal_net,
            is_joint_k_pivotal,
            dominant_firm_id: dom_firm,
            capacity_hhi: profile.capacity_hhi,
            net_capacity_hhi,
            hhi_regime,
            theoretical_cournot_lerner,
            theoretical_bms_lerner,
        });
    }

    (out, firm_accums)
}

fn compute_pivotal_diagnostics(
    hours: &[MarketHour],
    hourly: &[HourlyScreenResult],
    config: &PivotalConfig,
) -> Result<PivotalDiagnostics> {
    let mut x_rows = Vec::with_capacity(hourly.len() * 2);
    let mut y_vals = Vec::with_capacity(hourly.len());
    let mut clusters = Vec::with_capacity(hourly.len());
    let mut rsi_welford = WelfordStats::new();

    let mut tight_stats = WelfordStats::new();
    let mut uncon_stats = WelfordStats::new();
    let mut prices_base = Vec::with_capacity(hourly.len());
    let mut n_tight = 0usize;

    for (mh, sr) in hours.iter().zip(hourly) {
        if let Some(rsi) = sr.market_rsi {
            if rsi.is_finite() {
                rsi_welford.push(rsi);
                x_rows.push(1.0);
                x_rows.push(rsi);
                y_vals.push(mh.observed_price);
                clusters.push(mh.hour / 24);
                let is_tight = rsi < config.rsi_warning_threshold;
                if is_tight {
                    tight_stats.push(mh.observed_price);
                    n_tight += 1;
                } else {
                    uncon_stats.push(mh.observed_price);
                }
                prices_base.push(mh.observed_price);
            }
        }
    }

    let n_valid = y_vals.len();
    let rsi_has_variance = rsi_welford.variance_sample().is_some_and(|v| v > 1e-20);

    let (
        sheffrin_rsi_slope,
        sheffrin_rsi_hc1_se,
        sheffrin_rsi_hac_se,
        sheffrin_rsi_cluster_se,
        sheffrin_rsi_hac_p_value,
        sheffrin_r_squared,
    ) = if n_valid >= 3 && rsi_has_variance {
        let x_mat = DenseMatrix::from_row_major(n_valid, 2, x_rows)?;
        let use_cl = if clusters
            .first()
            .is_some_and(|&first| clusters.iter().any(|&c| c != first))
        {
            Some(clusters.as_slice())
        } else {
            None
        };
        if let Ok(fit) = OlsFit::fit(&x_mat, &y_vals, None, use_cl) {
            (
                Some(fit.coefficients[1]),
                Some(fit.std_errors_hc1[1]),
                Some(fit.std_errors_hac[1]),
                fit.std_errors_cluster.as_ref().map(|v| v[1]),
                Some(fit.p_values_hac[1]),
                Some(fit.r_squared),
            )
        } else {
            (None, None, None, None, None, None)
        }
    } else {
        (None, None, None, None, None, None)
    };

    let mean_price_tight_hours = tight_stats.mean();
    let mean_price_unconstrained_hours = uncon_stats.mean();
    let tight_price_premium = match (mean_price_tight_hours, mean_price_unconstrained_hours) {
        (Some(mt), Some(mu)) => Some(mt - mu),
        _ => None,
    };

    // Welch two-sample unequal-variance t-test with Welch-Satterthwaite DOF
    let (welch_t_stat, welch_p_value) = if tight_stats.count() >= 2 && uncon_stats.count() >= 2 {
        let n1 = tight_stats.count() as f64;
        let n2 = uncon_stats.count() as f64;
        let v1 = tight_stats.variance_sample().unwrap_or(0.0);
        let v2 = uncon_stats.variance_sample().unwrap_or(0.0);
        let s1_n = v1 / n1;
        let s2_n = v2 / n2;
        let denom_var = s1_n + s2_n;
        let diff = tight_price_premium.unwrap_or(0.0);
        if denom_var > 0.0 {
            let t_val = diff / denom_var.sqrt();
            let df_num = denom_var * denom_var;
            let df_den = (s1_n * s1_n) / (n1 - 1.0) + (s2_n * s2_n) / (n2 - 1.0);
            let df_ws = (df_num / df_den.max(1e-30)).max(1.0);
            let p_val = two_sided_t_pvalue(t_val, df_ws)?;
            (Some(t_val), Some(p_val))
        } else {
            (Some(0.0), Some(if diff == 0.0 { 1.0 } else { 0.0 }))
        }
    } else {
        (None, None)
    };

    // Deterministic parallel partial Fisher-Yates two-sample permutation test (1,000 draws).
    // Sampling only `sample_k = min(n_tight, n_uncon)` elements is mathematically equivalent to
    // a full shuffle while cutting work by >= 2x and scaling across threads via `std::thread::scope`.
    let permutation_p_value = if n_tight >= 1 && n_tight < n_valid {
        let obs_diff = tight_price_premium.unwrap_or(0.0).abs();
        let total_price_sum = compensated_sum_unrolled_4(&prices_base);
        let n_uncon = n_valid - n_tight;
        let sample_k = n_tight.min(n_uncon);
        let sample_is_tight = n_tight <= n_uncon;
        let inv_n_tight = 1.0 / (n_tight as f64);
        let inv_n_uncon = 1.0 / (n_uncon as f64);

        let n_perm = 1_000usize;
        let tol = 1e-12 * (1.0 + obs_diff);
        let perm_seed = 0x5253_495F_2002_CA15_u64;
        let n_threads = if config.num_threads == 0 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            config.num_threads
        }
        .min(n_perm)
        .max(1);

        let use_swap_unwind = sample_k.saturating_mul(8) < n_valid;
        let run_perm_chunk = |start_p: usize, end_p: usize| -> Result<usize> {
            let mut work = prices_base.clone();
            let mut swap_j = if use_swap_unwind {
                vec![0usize; sample_k]
            } else {
                Vec::new()
            };
            let mut local_exceed = 0usize;
            for p_idx in start_p..end_p {
                if !use_swap_unwind {
                    work.copy_from_slice(&prices_base);
                }
                let mut rng = Xoshiro256StarStar::from_seed_and_stream(perm_seed, p_idx as u64);
                // Partial Fisher-Yates selects `sample_k` elements uniformly without replacement into `work[..sample_k]`.
                if use_swap_unwind {
                    for (i, slot) in swap_j.iter_mut().enumerate().take(sample_k) {
                        let j = i + rng.next_usize_below(n_valid - i)?;
                        *slot = j;
                        work.swap(i, j);
                    }
                } else {
                    for i in 0..sample_k {
                        let j = i + rng.next_usize_below(n_valid - i)?;
                        work.swap(i, j);
                    }
                }
                let sample_sum = sum_unrolled_4(&work[..sample_k]);
                if use_swap_unwind {
                    for i in (0..sample_k).rev() {
                        work.swap(i, swap_j[i]);
                    }
                }
                let (sum_tight, sum_uncon) = if sample_is_tight {
                    (sample_sum, total_price_sum - sample_sum)
                } else {
                    (total_price_sum - sample_sum, sample_sum)
                };
                let diff_r = (sum_tight * inv_n_tight - sum_uncon * inv_n_uncon).abs();
                if diff_r + tol >= obs_diff {
                    local_exceed += 1;
                }
            }
            Ok(local_exceed)
        };

        let exceed: usize = if n_threads <= 1 || n_valid < 128 {
            run_perm_chunk(0, n_perm)?
        } else {
            let chunk = n_perm.div_ceil(n_threads);
            let mut parts: Vec<Result<usize>> = Vec::with_capacity(n_threads);
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let start_p = t * chunk;
                    if start_p >= n_perm {
                        break;
                    }
                    let end_p = (start_p + chunk).min(n_perm);
                    let f_ref = &run_perm_chunk;
                    handles.push(s.spawn(move || f_ref(start_p, end_p)));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => parts.push(r),
                        Err(_) => parts.push(Err(PowermktError::InvalidDomain {
                            message: "Pivotal permutation thread panicked unexpectedly".to_string(),
                        })),
                    }
                }
            });
            let mut total = 0usize;
            for p in parts {
                total += p?;
            }
            total
        };
        Some(((exceed + 1) as f64) / ((n_perm + 1) as f64))
    } else {
        None
    };

    Ok(PivotalDiagnostics {
        sheffrin_rsi_slope,
        sheffrin_rsi_hc1_se,
        sheffrin_rsi_hac_se,
        sheffrin_rsi_cluster_se,
        sheffrin_rsi_hac_p_value,
        sheffrin_r_squared,
        mean_price_tight_hours,
        mean_price_unconstrained_hours,
        tight_price_premium,
        welch_t_stat,
        welch_p_value,
        permutation_p_value,
    })
}
