#![forbid(unsafe_code)]
//! Worked PhD Empirical Replication, Monte Carlo Finite-Sample Size & Power Study,
//! and Structural Policy Counterfactuals using pure base Rust (`powermkt-core`).
//!
//! Run with:
//! ```text
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! - Part I-A: Monte Carlo finite-sample size, power, bias, RMSE, and 95% CI coverage
//!   of BBW (2002) load-weighted Lerner inference (naive i.i.d., Newey-West HAC,
//!   24-hour day-cluster CR1, Rademacher block sign-permutation, and circular
//!   moving-block bootstrap) under stationary AR(1) hourly price shocks.
//! - Part I-B: Monte Carlo finite-sample size, power, bias, RMSE, and 95% CI coverage
//!   of Sheffrin (2002) RSI-markup OLS regression (classical OLS, White HC1,
//!   Newey-West HAC, and 24-hour day-cluster CR1) under heteroskedastic AR(1) errors.
//! - Part II: Worked empirical-style policy & research exercise covering:
//!   1. BBW (2002) expenditure decomposition, Jensen's inequality outage sensitivity,
//!      and constant-elasticity Harberger deadweight loss (on real EIA-860/923 Texas
//!      6-utility fleet `benchmarks/data/parity.csv`, with embedded fallback).
//!   2. BMS (2008) forward-contracting mitigation & Sheffrin (2002) structural screens.
//!   3. 3-bus DC-OPF Cournot-Nash policy counterfactuals (Competitive DC-OPF, POOLCO,
//!      Bilateral no-arbitrage, +50% transmission expansion, $50/tCO2 + 40% contracts).
//!   4. Asymmetric SFE welfare bounds (linear analytical, Cournot-max, capacity-cap).
//! - Publication-ready LaTeX tables (`booktabs` + `threeparttable`) printed to stdout.

use std::collections::BTreeMap;
use std::path::Path;
use std::thread;
use std::time::Instant;

use powermkt_core::{
    normal_inv_cdf, read_csv_file, student_t_inv_cdf, BbwConfig, BbwEstimator, BbwSummary,
    CapacityBasis, CompensatedSum, CournotConfig, CournotModel, CournotSolution, CournotSolver,
    CournotSolverMethod, CsvOptions, Firm, Fleet, FuelType, GeneratorUnit, MarketHour,
    MarketScreenSummary, NetworkNode, OutageMode, PivotalAnalyzer, PivotalConfig, PowermktError,
    PrimeMover, Result, SfeBoundaryCondition, SfeConfig, SfeDemandSpec, SfeFirmSpec, SfeSolution,
    SfeSolver, TrajectoryTermination, TransmissionLine, TransmissionNetwork, Xoshiro256StarStar,
};

const MC_REPS: usize = 500;
const BOOT_MC_REPS: usize = 200;
const BOOT_REPS: usize = 200;
const BOOT_BLOCK_HOURS: usize = 24;
const SAMPLE_SIZES: [usize; 4] = [168, 336, 720, 2_160];
const TRUE_LERNERS: [f64; 4] = [0.00, 0.02, 0.05, 0.10];
const TRUE_RSI_SLOPES: [f64; 3] = [0.0, -5.0, -15.0];
const ALPHA: f64 = 0.05;

struct McUnitSpec {
    firm_id: usize,
    id: &'static str,
    cap: f64,
    hr: f64,
    p_fuel: f64,
    vom: f64,
    co2: f64,
    efor: f64,
    fuel_type: FuelType,
    prime_mover: PrimeMover,
}

struct PolicyUnitSpec {
    id: &'static str,
    firm_id: usize,
    node_id: usize,
    cap: f64,
    hr: f64,
    p_fuel: f64,
    vom: f64,
    co2: f64,
    c2: f64,
    fuel_type: FuelType,
    prime_mover: PrimeMover,
}

fn tex(line: &str) {
    println!("{line}");
}

// ============================================================================
// Data Structures for Monte Carlo Aggregation
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct BbwRepOutcome {
    lerner_hat: f64,
    cov_iid: bool,
    cov_hac: bool,
    cov_cluster: bool,
    rej_iid: bool,
    rej_hac: bool,
    rej_cluster: bool,
    rej_perm: bool,
}

#[derive(Debug, Clone)]
struct BbwCellSummary {
    t_len: usize,
    true_lerner: f64,
    bias: f64,
    rmse: f64,
    cov_iid: f64,
    cov_hac: f64,
    cov_cluster: f64,
    rej_iid: f64,
    rej_hac: f64,
    rej_cluster: f64,
    rej_perm: f64,
}

#[derive(Debug, Clone, Copy)]
struct BootRepOutcome {
    lerner_hat: f64,
    cov_iid: bool,
    cov_hac: bool,
    cov_cluster: bool,
    cov_boot: bool,
}

#[derive(Debug, Clone)]
struct BootCellSummary {
    t_len: usize,
    true_lerner: f64,
    bias: f64,
    rmse: f64,
    cov_iid: f64,
    cov_hac: f64,
    cov_cluster: f64,
    cov_boot: f64,
}

#[derive(Debug, Clone, Copy)]
struct SheffrinRepOutcome {
    beta1_hat: f64,
    cov_ols: bool,
    cov_hc1: bool,
    cov_hac: bool,
    cov_cluster: bool,
    rej_ols: bool,
    rej_hc1: bool,
    rej_hac: bool,
    rej_cluster: bool,
}

#[derive(Debug, Clone)]
struct SheffrinCellSummary {
    t_len: usize,
    true_beta1: f64,
    bias: f64,
    rmse: f64,
    cov_ols: f64,
    cov_hc1: f64,
    cov_hac: f64,
    cov_cluster: f64,
    rej_ols: f64,
    rej_hc1: f64,
    rej_hac: f64,
    rej_cluster: f64,
}

struct EmpiricalBbwRow {
    label: String,
    summary: BbwSummary,
}

struct EmpiricalPivotalRow {
    label: String,
    summary: MarketScreenSummary,
}

struct PolicyCournotRow {
    label: String,
    solution: CournotSolution,
}

struct SfePolicyRow {
    label: String,
    solution: SfeSolution,
    clear_prices: [f64; 3],
    clear_lerners: [f64; 3],
}

// ============================================================================
// Synthetic Fleets & Demand Profiles
// ============================================================================

fn build_mc_fleet() -> Fleet {
    let firms = vec![
        Firm {
            id: 0,
            name: "AlphaPower".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        },
        Firm {
            id: 1,
            name: "BetaGen".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        },
        Firm {
            id: 2,
            name: "GammaEnergy".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        },
        Firm {
            id: 3,
            name: "DeltaPeakers".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        },
    ];

    // 12-unit thermal fleet (3 units per firm):
    // Coal baseload (~$38-$42/MWh), CCGT mid-merit (~$45-$55/MWh),
    // Gas CT peakers (~$60-$70/MWh), Oil peakers (~$82-$94/MWh).
    // All marginal costs >= $38/MWh so P_obs = P_comp/(1-L0) + eta_t stays strictly
    // positive under stationary AR(1) noise with sigma_eta = $6/MWh.
    let specs: [McUnitSpec; 12] = [
        McUnitSpec {
            firm_id: 0,
            id: "ALP_COAL_1",
            cap: 600.0,
            hr: 9.6,
            p_fuel: 2.75,
            vom: 4.0,
            co2: 0.90,
            efor: 0.05,
            fuel_type: FuelType::Coal,
            prime_mover: PrimeMover::SteamTurbine,
        },
        McUnitSpec {
            firm_id: 0,
            id: "ALP_CCGT_1",
            cap: 550.0,
            hr: 7.2,
            p_fuel: 4.80,
            vom: 3.0,
            co2: 0.38,
            efor: 0.04,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombinedCycle,
        },
        McUnitSpec {
            firm_id: 0,
            id: "ALP_CT_1",
            cap: 400.0,
            hr: 9.8,
            p_fuel: 5.10,
            vom: 5.5,
            co2: 0.52,
            efor: 0.06,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombustionTurbine,
        },
        McUnitSpec {
            firm_id: 1,
            id: "BET_COAL_1",
            cap: 500.0,
            hr: 10.0,
            p_fuel: 2.80,
            vom: 4.5,
            co2: 0.92,
            efor: 0.05,
            fuel_type: FuelType::Coal,
            prime_mover: PrimeMover::SteamTurbine,
        },
        McUnitSpec {
            firm_id: 1,
            id: "BET_CCGT_1",
            cap: 480.0,
            hr: 7.5,
            p_fuel: 4.95,
            vom: 3.2,
            co2: 0.40,
            efor: 0.03,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombinedCycle,
        },
        McUnitSpec {
            firm_id: 1,
            id: "BET_CT_1",
            cap: 320.0,
            hr: 10.3,
            p_fuel: 5.20,
            vom: 6.0,
            co2: 0.55,
            efor: 0.07,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombustionTurbine,
        },
        McUnitSpec {
            firm_id: 2,
            id: "GAM_COAL_1",
            cap: 420.0,
            hr: 10.4,
            p_fuel: 2.85,
            vom: 4.8,
            co2: 0.95,
            efor: 0.05,
            fuel_type: FuelType::Coal,
            prime_mover: PrimeMover::SteamTurbine,
        },
        McUnitSpec {
            firm_id: 2,
            id: "GAM_CCGT_1",
            cap: 420.0,
            hr: 7.9,
            p_fuel: 5.10,
            vom: 3.5,
            co2: 0.42,
            efor: 0.04,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombinedCycle,
        },
        McUnitSpec {
            firm_id: 2,
            id: "GAM_OIL_1",
            cap: 280.0,
            hr: 10.2,
            p_fuel: 6.80,
            vom: 7.0,
            co2: 0.72,
            efor: 0.08,
            fuel_type: FuelType::Oil,
            prime_mover: PrimeMover::SteamTurbine,
        },
        McUnitSpec {
            firm_id: 3,
            id: "DEL_CCGT_1",
            cap: 360.0,
            hr: 8.3,
            p_fuel: 5.20,
            vom: 3.8,
            co2: 0.44,
            efor: 0.04,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombinedCycle,
        },
        McUnitSpec {
            firm_id: 3,
            id: "DEL_CT_1",
            cap: 300.0,
            hr: 10.8,
            p_fuel: 5.30,
            vom: 6.5,
            co2: 0.58,
            efor: 0.06,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombustionTurbine,
        },
        McUnitSpec {
            firm_id: 3,
            id: "DEL_OIL_1",
            cap: 260.0,
            hr: 11.2,
            p_fuel: 7.00,
            vom: 7.5,
            co2: 0.78,
            efor: 0.08,
            fuel_type: FuelType::Oil,
            prime_mover: PrimeMover::CombustionTurbine,
        },
    ];

    let units = specs
        .into_iter()
        .map(|s| GeneratorUnit {
            id: s.id.to_string(),
            firm_id: s.firm_id,
            node_id: 0,
            capacity_mw: s.cap,
            min_load_mw: 0.0,
            heat_rate_mmbtu_per_mwh: s.hr,
            fuel_price_per_mmbtu: s.p_fuel,
            variable_om_per_mwh: s.vom,
            emission_rate_ton_per_mwh: s.co2,
            emission_price_per_ton: 10.0,
            marginal_cost_slope: 0.0,
            efor: s.efor,
            is_must_take: false,
            fuel_type: s.fuel_type,
            prime_mover: s.prime_mover,
        })
        .collect();

    Fleet { firms, units }
}

/// Deterministic diurnal + weekly residual-demand schedule across `t_len` hours.
/// Keeps load inside `[2250, 4050]` MW on the 4-firm fleet (~4,640 MW derated),
/// producing rich interior merit-order variation and RSI in `[0.78, 1.42]`.
fn build_mc_hours(t_len: usize) -> Vec<MarketHour> {
    let mut hours = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let hod = (t % 24) as f64;
        let dow = ((t / 24) % 7) as f64;
        let diurnal = -480.0 * ((hod - 4.0) * std::f64::consts::TAU / 24.0).cos()
            + 180.0 * ((hod - 15.0) * std::f64::consts::TAU / 12.0).cos();
        let weekend_dip = if dow >= 5.0 { -220.0 } else { 0.0 };
        let seasonal = 210.0 * ((t as f64) * std::f64::consts::TAU / 720.0).sin();
        let residual = (3_150.0 + diurnal + weekend_dip + seasonal).clamp(2_250.0, 4_050.0);
        let must_take = 450.0;
        let gross = residual + must_take;
        hours.push(MarketHour::new(t, gross, must_take, 0.0, 50.0));
    }
    hours
}

/// Embedded deterministic 6-firm, 24-unit Texas-style fleet fallback used only when
/// `benchmarks/data/parity.csv` is absent (e.g., fresh clone without running generate_data.py).
fn build_embedded_empirical_fallback() -> (Fleet, Vec<MarketHour>) {
    let firms = vec![
        Firm {
            id: 0,
            name: "TX_UTIL_A".to_string(),
            is_strategic: true,
            forward_contract_mw: 1_200.0,
        },
        Firm {
            id: 1,
            name: "TX_UTIL_B".to_string(),
            is_strategic: true,
            forward_contract_mw: 950.0,
        },
        Firm {
            id: 2,
            name: "TX_UTIL_C".to_string(),
            is_strategic: true,
            forward_contract_mw: 750.0,
        },
        Firm {
            id: 3,
            name: "TX_UTIL_D".to_string(),
            is_strategic: true,
            forward_contract_mw: 600.0,
        },
        Firm {
            id: 4,
            name: "TX_UTIL_E".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        },
        Firm {
            id: 5,
            name: "TX_FRINGE".to_string(),
            is_strategic: false,
            forward_contract_mw: 0.0,
        },
    ];

    let mut units = Vec::with_capacity(24);
    let firm_caps = [3_600.0, 3_000.0, 2_500.0, 2_200.0, 1_900.0, 1_600.0];
    for (f_id, base_cap) in firm_caps.into_iter().enumerate() {
        let techs = [
            (
                "NUC",
                0.18,
                10.4,
                0.75,
                2.0,
                0.0,
                0.04,
                true,
                FuelType::Nuclear,
                PrimeMover::NuclearSteam,
            ),
            (
                "COAL",
                0.30,
                10.2,
                2.40,
                4.5,
                0.92,
                0.06,
                false,
                FuelType::Coal,
                PrimeMover::SteamTurbine,
            ),
            (
                "CCGT",
                0.32,
                7.6,
                3.50,
                3.0,
                0.40,
                0.04,
                false,
                FuelType::NaturalGas,
                PrimeMover::CombinedCycle,
            ),
            (
                "CT",
                0.20,
                11.4,
                3.50,
                6.0,
                0.58,
                0.08,
                false,
                FuelType::NaturalGas,
                PrimeMover::CombustionTurbine,
            ),
        ];
        for (suffix, share, hr, p_fuel, vom, co2, efor, is_mt, fuel_type, prime_mover) in techs {
            units.push(GeneratorUnit {
                id: format!("TX_F{f_id}_{suffix}"),
                firm_id: f_id,
                node_id: 0,
                capacity_mw: base_cap * share,
                min_load_mw: 0.0,
                heat_rate_mmbtu_per_mwh: hr + 0.18 * (f_id as f64),
                fuel_price_per_mmbtu: p_fuel,
                variable_om_per_mwh: vom,
                emission_rate_ton_per_mwh: co2,
                emission_price_per_ton: 12.0,
                marginal_cost_slope: 0.0,
                efor,
                is_must_take: is_mt,
                fuel_type,
                prime_mover,
            });
        }
    }

    let fleet = Fleet { firms, units };
    let mut base_hours = Vec::with_capacity(168);
    let disp_cap = fleet.dispatchable_capacity_mw();
    let must_take = fleet.total_capacity_mw() - disp_cap;
    for t in 0..168 {
        let hod = (t % 24) as f64;
        let load_frac = 0.62
            + 0.26 * ((hod - 15.0) * std::f64::consts::TAU / 24.0).cos()
            + 0.10 * ((t as f64) * std::f64::consts::TAU / 168.0).sin();
        let residual = disp_cap * load_frac.clamp(0.45, 0.99);
        base_hours.push(MarketHour::new(
            t,
            residual + must_take,
            must_take,
            0.0,
            50.0,
        ));
    }

    let det = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        num_threads: 1,
        ..BbwConfig::default()
    });
    let hours = match det.and_then(|e| e.estimate(&fleet, &base_hours)) {
        Ok(summary) => base_hours
            .into_iter()
            .zip(summary.hourly)
            .map(|(mut h, hr)| {
                let tight = hr.residual_demand_mw / disp_cap;
                let markup = (tight - 0.60).max(0.0) * 55.0 + 3.0;
                h.observed_price = (hr.competitive_price + markup).min(1_000.0);
                h
            })
            .collect(),
        Err(_) => base_hours,
    };

    (fleet, hours)
}

fn parse_unified_csv(path: &Path) -> Result<(Fleet, Vec<MarketHour>)> {
    let table = read_csv_file(path, &CsvOptions::default())?;
    let c_type = table
        .header_index_any(&["record_type", "row_type"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "unified CSV missing `record_type` column".to_string(),
        })?;
    let req_col = |name: &str| -> Result<usize> {
        table
            .header_index_any(&[name])
            .ok_or_else(|| PowermktError::ParseError {
                line: 1,
                column: 1,
                message: format!("unified CSV missing column `{name}`"),
            })
    };
    let c_id = req_col("id")?;
    let c_firm_id = req_col("firm_id")?;
    let c_firm_name = req_col("firm_name")?;
    let c_strat = req_col("is_strategic")?;
    let c_fwd = req_col("forward_contract_mw")?;
    let c_node = req_col("node_id")?;
    let c_cap = req_col("capacity_mw")?;
    let c_min = req_col("min_load_mw")?;
    let c_hr = req_col("heat_rate")?;
    let c_fp = req_col("fuel_price")?;
    let c_vom = req_col("variable_om")?;
    let c_er = req_col("emission_rate")?;
    let c_ep = req_col("emission_price")?;
    let c_c2 = req_col("c2")?;
    let c_efor = req_col("efor")?;
    let c_mt_flag = req_col("is_must_take")?;
    let c_hour = req_col("hour")?;
    let c_gross = req_col("gross_demand_mw")?;
    let c_mt_mw = req_col("must_take_mw")?;
    let c_imp = req_col("net_imports_mw")?;
    let c_obs = req_col("observed_price")?;
    let c_pcap = table.header_index_any(&["price_cap"]);
    let c_eps = table.header_index_any(&["demand_elasticity"]);
    let c_fmult = table.header_index_any(&["fuel_price_multiplier"]);

    fn cell(row: &[String], idx: usize) -> &str {
        row.get(idx).map(String::as_str).unwrap_or("").trim()
    }
    let parse_f64 = |row: &[String], idx: usize, line: usize, name: &str| -> Result<f64> {
        let raw = cell(row, idx);
        raw.parse::<f64>().map_err(|_| PowermktError::ParseError {
            line,
            column: idx + 1,
            message: format!("failed to parse f64 for `{name}` from `{raw}`"),
        })
    };
    let parse_opt_f64 =
        |row: &[String], idx: Option<usize>, line: usize, name: &str| -> Result<Option<f64>> {
            match idx {
                Some(i) if !cell(row, i).is_empty() => Ok(Some(parse_f64(row, i, line, name)?)),
                _ => Ok(None),
            }
        };
    let parse_bool = |row: &[String], idx: usize| -> bool {
        matches!(
            cell(row, idx).to_ascii_lowercase().as_str(),
            "true" | "1" | "yes"
        )
    };

    let mut firms_map: BTreeMap<usize, Firm> = BTreeMap::new();
    let mut units = Vec::new();
    let mut hours = Vec::new();

    for (r_idx, row) in table.rows.iter().enumerate() {
        let line = r_idx + 2;
        match cell(row, c_type) {
            "unit" => {
                let f_id: usize =
                    cell(row, c_firm_id)
                        .parse()
                        .map_err(|_| PowermktError::ParseError {
                            line,
                            column: c_firm_id + 1,
                            message: format!("invalid firm_id `{}`", cell(row, c_firm_id)),
                        })?;
                let f_name = cell(row, c_firm_name).to_string();
                let is_strat = parse_bool(row, c_strat);
                let fwd = parse_f64(row, c_fwd, line, "forward_contract_mw")?;
                firms_map.entry(f_id).or_insert_with(|| Firm {
                    id: f_id,
                    name: f_name,
                    is_strategic: is_strat,
                    forward_contract_mw: fwd,
                });
                let node_id: usize =
                    cell(row, c_node)
                        .parse()
                        .map_err(|_| PowermktError::ParseError {
                            line,
                            column: c_node + 1,
                            message: format!("invalid node_id `{}`", cell(row, c_node)),
                        })?;
                let is_mt = parse_bool(row, c_mt_flag);
                let fuel_price = parse_f64(row, c_fp, line, "fuel_price")?;
                let fuel_type = if is_mt {
                    FuelType::Nuclear
                } else if fuel_price < 2.8 {
                    FuelType::Coal
                } else if fuel_price > 8.0 {
                    FuelType::Oil
                } else {
                    FuelType::NaturalGas
                };
                units.push(GeneratorUnit {
                    id: cell(row, c_id).to_string(),
                    firm_id: f_id,
                    node_id,
                    capacity_mw: parse_f64(row, c_cap, line, "capacity_mw")?,
                    min_load_mw: parse_f64(row, c_min, line, "min_load_mw")?,
                    heat_rate_mmbtu_per_mwh: parse_f64(row, c_hr, line, "heat_rate")?,
                    fuel_price_per_mmbtu: fuel_price,
                    variable_om_per_mwh: parse_f64(row, c_vom, line, "variable_om")?,
                    emission_rate_ton_per_mwh: parse_f64(row, c_er, line, "emission_rate")?,
                    emission_price_per_ton: parse_f64(row, c_ep, line, "emission_price")?,
                    marginal_cost_slope: parse_f64(row, c_c2, line, "c2")?,
                    efor: parse_f64(row, c_efor, line, "efor")?,
                    is_must_take: is_mt,
                    fuel_type,
                    prime_mover: if is_mt {
                        PrimeMover::NuclearSteam
                    } else {
                        PrimeMover::SteamTurbine
                    },
                });
            }
            "hour" => {
                let hour: usize =
                    cell(row, c_hour)
                        .parse()
                        .map_err(|_| PowermktError::ParseError {
                            line,
                            column: c_hour + 1,
                            message: format!("invalid hour `{}`", cell(row, c_hour)),
                        })?;
                let mut mh = MarketHour::new(
                    hour,
                    parse_f64(row, c_gross, line, "gross_demand_mw")?,
                    parse_f64(row, c_mt_mw, line, "must_take_mw")?,
                    parse_f64(row, c_imp, line, "net_imports_mw")?,
                    parse_f64(row, c_obs, line, "observed_price")?,
                );
                mh.price_cap = parse_opt_f64(row, c_pcap, line, "price_cap")?;
                mh.demand_elasticity = parse_opt_f64(row, c_eps, line, "demand_elasticity")?;
                if let Some(fm) = parse_opt_f64(row, c_fmult, line, "fuel_price_multiplier")? {
                    mh.fuel_price_multiplier = fm;
                }
                mh.validate(hours.len())?;
                hours.push(mh);
            }
            "" => {}
            other => {
                return Err(PowermktError::ParseError {
                    line,
                    column: c_type + 1,
                    message: format!("unknown record_type `{other}`"),
                });
            }
        }
    }

    let fleet = Fleet {
        firms: firms_map.into_values().collect(),
        units,
    };
    fleet.validate()?;
    Ok((fleet, hours))
}

fn load_empirical_dataset() -> Result<(Fleet, Vec<MarketHour>, &'static str)> {
    let candidates = [
        "benchmarks/data/parity.csv",
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../benchmarks/data/parity.csv"
        ),
    ];
    for path_str in candidates {
        let path = Path::new(path_str);
        if path.exists() {
            let (fleet, hours) = parse_unified_csv(path)?;
            return Ok((
                fleet,
                hours,
                "Real US EIA Form 860 (2025) / Form 923 Texas 6-utility fleet (parity.csv: 50 units, 6 firms, 168 hrs; synthesized market-clearing series)",
            ));
        }
    }
    let (fleet, hours) = build_embedded_empirical_fallback();
    Ok((
        fleet,
        hours,
        "Embedded deterministic 6-firm, 24-unit Texas-style fallback (parity.csv not found)",
    ))
}

/// Build the canonical 3-bus meshed regional DC network and 6-unit, 3-strategic-firm fleet
/// for structural policy counterfactuals.
///
/// - Bus 0: West Export (low-cost coal + CCGT surplus)
/// - Bus 1: North Load Center (high demand, congested import corridor from Bus 0)
/// - Bus 2: South Coastal Hub (slack bus, intermediate load & gas plants)
fn build_policy_3bus_system(
    line_01_limit_mw: f64,
    carbon_price_per_ton: f64,
    contract_fraction: f64,
) -> (Fleet, TransmissionNetwork) {
    let base_firms = [
        (0, "WestGen", 580.0_f64),
        (1, "NorthPower", 380.0_f64),
        (2, "SouthCoast", 460.0_f64),
    ];
    let firms = base_firms
        .into_iter()
        .map(|(id, name, cap)| Firm {
            id,
            name: name.to_string(),
            is_strategic: true,
            forward_contract_mw: contract_fraction * cap,
        })
        .collect();

    let specs: [PolicyUnitSpec; 6] = [
        PolicyUnitSpec {
            id: "W_COAL_1",
            firm_id: 0,
            node_id: 0,
            cap: 320.0,
            hr: 9.5,
            p_fuel: 2.00,
            vom: 3.0,
            co2: 0.92,
            c2: 0.03,
            fuel_type: FuelType::Coal,
            prime_mover: PrimeMover::SteamTurbine,
        },
        PolicyUnitSpec {
            id: "W_CCGT_1",
            firm_id: 0,
            node_id: 0,
            cap: 260.0,
            hr: 7.2,
            p_fuel: 3.50,
            vom: 2.5,
            co2: 0.38,
            c2: 0.04,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombinedCycle,
        },
        PolicyUnitSpec {
            id: "N_CCGT_1",
            firm_id: 1,
            node_id: 1,
            cap: 220.0,
            hr: 7.8,
            p_fuel: 3.80,
            vom: 3.0,
            co2: 0.42,
            c2: 0.05,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombinedCycle,
        },
        PolicyUnitSpec {
            id: "N_CT_1",
            firm_id: 1,
            node_id: 1,
            cap: 160.0,
            hr: 10.6,
            p_fuel: 4.10,
            vom: 5.5,
            co2: 0.56,
            c2: 0.06,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombustionTurbine,
        },
        PolicyUnitSpec {
            id: "S_COAL_1",
            firm_id: 2,
            node_id: 2,
            cap: 240.0,
            hr: 9.8,
            p_fuel: 2.20,
            vom: 3.2,
            co2: 0.94,
            c2: 0.04,
            fuel_type: FuelType::Coal,
            prime_mover: PrimeMover::SteamTurbine,
        },
        PolicyUnitSpec {
            id: "S_CCGT_1",
            firm_id: 2,
            node_id: 2,
            cap: 220.0,
            hr: 7.5,
            p_fuel: 3.60,
            vom: 2.8,
            co2: 0.40,
            c2: 0.05,
            fuel_type: FuelType::NaturalGas,
            prime_mover: PrimeMover::CombinedCycle,
        },
    ];

    let units = specs
        .into_iter()
        .map(|s| GeneratorUnit {
            id: s.id.to_string(),
            firm_id: s.firm_id,
            node_id: s.node_id,
            capacity_mw: s.cap,
            min_load_mw: 0.0,
            heat_rate_mmbtu_per_mwh: s.hr,
            fuel_price_per_mmbtu: s.p_fuel,
            variable_om_per_mwh: s.vom,
            emission_rate_ton_per_mwh: s.co2,
            emission_price_per_ton: carbon_price_per_ton,
            marginal_cost_slope: s.c2,
            efor: 0.0,
            is_must_take: false,
            fuel_type: s.fuel_type,
            prime_mover: s.prime_mover,
        })
        .collect();

    let network = TransmissionNetwork {
        nodes: vec![
            NetworkNode {
                id: 0,
                name: "WestExport".to_string(),
                demand_intercept: 120.0,
                demand_slope: 0.35,
            },
            NetworkNode {
                id: 1,
                name: "NorthLoad".to_string(),
                demand_intercept: 195.0,
                demand_slope: 0.25,
            },
            NetworkNode {
                id: 2,
                name: "SouthHub".to_string(),
                demand_intercept: 155.0,
                demand_slope: 0.30,
            },
        ],
        lines: vec![
            TransmissionLine {
                id: "L_0_1".to_string(),
                from_node: 0,
                to_node: 1,
                reactance: 0.10,
                flow_limit_mw: line_01_limit_mw,
            },
            TransmissionLine {
                id: "L_0_2".to_string(),
                from_node: 0,
                to_node: 2,
                reactance: 0.20,
                flow_limit_mw: 180.0,
            },
            TransmissionLine {
                id: "L_2_1".to_string(),
                from_node: 2,
                to_node: 1,
                reactance: 0.15,
                flow_limit_mw: 180.0,
            },
        ],
        slack_node: 2,
    };

    (Fleet { firms, units }, network)
}

// ============================================================================
// Part I-A: Monte Carlo BBW (2002) Lerner Inference Study
// ============================================================================

fn run_bbw_monte_carlo(
    fleet: &Fleet,
    base_hours_max: &[MarketHour],
    base_comp_prices: &[f64],
    num_threads: usize,
) -> Result<(Vec<BbwCellSummary>, Vec<BootCellSummary>)> {
    let z_crit = normal_inv_cdf(1.0 - ALPHA / 2.0)?;
    let rho = 0.75_f64;
    let sigma_eta = 6.0_f64;
    let sigma_eps = sigma_eta * (1.0 - rho * rho).sqrt();

    let est = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        bootstrap_replications: 0,
        bootstrap_block_hours: BOOT_BLOCK_HOURS,
        num_threads: 1,
        ..BbwConfig::default()
    })?;

    let mut cells = Vec::with_capacity(SAMPLE_SIZES.len() * TRUE_LERNERS.len());
    for (s_idx, &t_len) in SAMPLE_SIZES.iter().enumerate() {
        let cluster_df = ((t_len - 1) / 24 + 1).saturating_sub(1);
        let t_crit_cluster = student_t_inv_cdf(1.0 - ALPHA / 2.0, cluster_df as f64)?;

        for (l_idx, &true_lerner) in TRUE_LERNERS.iter().enumerate() {
            let cell_seed = 0xBB02_0000_0000_u64 + ((s_idx as u64) << 16) + ((l_idx as u64) << 8);
            let outcomes = parallel_map(MC_REPS, num_threads, |rep| -> Result<BbwRepOutcome> {
                let mut rng = Xoshiro256StarStar::from_seed_and_stream(cell_seed, rep as u64);
                let mut hours = Vec::with_capacity(t_len);
                let mut eta = sigma_eta * rng.standard_normal();
                for t in 0..t_len {
                    if t > 0 {
                        eta = rho * eta + sigma_eps * rng.standard_normal();
                    }
                    let mut h = base_hours_max[t].clone();
                    // Exact population identity: E[sum Delta R_t] / E[sum E_t] = true_lerner
                    h.observed_price = base_comp_prices[t] / (1.0 - true_lerner) + eta;
                    hours.push(h);
                }

                let res = est.estimate(fleet, &hours)?;
                let l_hat = res.weighted_lerner_index;
                let inf = &res.inference;
                let se_iid = inf.lerner_analytic_se;
                let se_hac = inf.lerner_hac_se;
                let se_cl = inf.lerner_cluster_se;

                let cov_iid = (l_hat - true_lerner).abs() <= z_crit * se_iid;
                let cov_hac = (l_hat - true_lerner).abs() <= z_crit * se_hac;
                let cov_cluster = (l_hat - true_lerner).abs() <= t_crit_cluster * se_cl;

                let rej_iid = se_iid > 0.0 && l_hat.abs() > z_crit * se_iid;
                let rej_hac = inf.hac_p_value < ALPHA;
                let rej_cluster = inf.cluster_p_value < ALPHA;
                let rej_perm = inf.sign_permutation_p_value < ALPHA;

                Ok(BbwRepOutcome {
                    lerner_hat: l_hat,
                    cov_iid,
                    cov_hac,
                    cov_cluster,
                    rej_iid,
                    rej_hac,
                    rej_cluster,
                    rej_perm,
                })
            })?;

            let n_f = outcomes.len() as f64;
            let mut sum_err = CompensatedSum::new();
            let mut sum_sq = CompensatedSum::new();
            let (mut c_iid, mut c_hac, mut c_cl) = (0usize, 0usize, 0usize);
            let (mut r_iid, mut r_hac, mut r_cl, mut r_perm) = (0usize, 0usize, 0usize, 0usize);
            for o in &outcomes {
                let err = o.lerner_hat - true_lerner;
                sum_err.add(err);
                sum_sq.add(err * err);
                c_iid += usize::from(o.cov_iid);
                c_hac += usize::from(o.cov_hac);
                c_cl += usize::from(o.cov_cluster);
                r_iid += usize::from(o.rej_iid);
                r_hac += usize::from(o.rej_hac);
                r_cl += usize::from(o.rej_cluster);
                r_perm += usize::from(o.rej_perm);
            }

            cells.push(BbwCellSummary {
                t_len,
                true_lerner,
                bias: sum_err.total() / n_f,
                rmse: (sum_sq.total() / n_f).sqrt(),
                cov_iid: (c_iid as f64) / n_f,
                cov_hac: (c_hac as f64) / n_f,
                cov_cluster: (c_cl as f64) / n_f,
                rej_iid: (r_iid as f64) / n_f,
                rej_hac: (r_hac as f64) / n_f,
                rej_cluster: (r_cl as f64) / n_f,
                rej_perm: (r_perm as f64) / n_f,
            });
        }
    }

    // Focused Circular Moving-Block Bootstrap sub-study: T in {168, 720}, L0 in {0.00, 0.05}.
    let mut boot_cells = Vec::with_capacity(4);
    for (s_idx, &t_len) in [168_usize, 720_usize].iter().enumerate() {
        let cluster_df = ((t_len - 1) / 24 + 1).saturating_sub(1);
        let t_crit_cluster = student_t_inv_cdf(1.0 - ALPHA / 2.0, cluster_df as f64)?;

        for (l_idx, &true_lerner) in [0.00_f64, 0.05_f64].iter().enumerate() {
            let cell_seed = 0xB007_0000_0000_u64 + ((s_idx as u64) << 16) + ((l_idx as u64) << 8);
            let outcomes =
                parallel_map(BOOT_MC_REPS, num_threads, |rep| -> Result<BootRepOutcome> {
                    let mut rng = Xoshiro256StarStar::from_seed_and_stream(cell_seed, rep as u64);
                    let mut hours = Vec::with_capacity(t_len);
                    let mut eta = sigma_eta * rng.standard_normal();
                    for t in 0..t_len {
                        if t > 0 {
                            eta = rho * eta + sigma_eps * rng.standard_normal();
                        }
                        let mut h = base_hours_max[t].clone();
                        h.observed_price = base_comp_prices[t] / (1.0 - true_lerner) + eta;
                        hours.push(h);
                    }

                    let boot_est = BbwEstimator::new(BbwConfig {
                        outage_mode: OutageMode::DeterministicDerated,
                        bootstrap_replications: BOOT_REPS,
                        bootstrap_block_hours: BOOT_BLOCK_HOURS,
                        bootstrap_seed: cell_seed ^ ((rep as u64).wrapping_mul(0x9e37_79b9)),
                        num_threads: 1,
                        ..BbwConfig::default()
                    })?;
                    let res = boot_est.estimate(fleet, &hours)?;
                    let l_hat = res.weighted_lerner_index;
                    let inf = &res.inference;
                    let boot = res.bootstrap.as_ref().ok_or(PowermktError::InvalidDomain {
                        message: "bootstrap summary missing when bootstrap_replications > 0"
                            .to_string(),
                    })?;

                    Ok(BootRepOutcome {
                        lerner_hat: l_hat,
                        cov_iid: (l_hat - true_lerner).abs() <= z_crit * inf.lerner_analytic_se,
                        cov_hac: (l_hat - true_lerner).abs() <= z_crit * inf.lerner_hac_se,
                        cov_cluster: (l_hat - true_lerner).abs()
                            <= t_crit_cluster * inf.lerner_cluster_se,
                        cov_boot: boot.lerner_index_ci_low <= true_lerner
                            && true_lerner <= boot.lerner_index_ci_high,
                    })
                })?;

            let n_f = outcomes.len() as f64;
            let mut sum_err = CompensatedSum::new();
            let mut sum_sq = CompensatedSum::new();
            let (mut c_iid, mut c_hac, mut c_cl, mut c_boot) = (0usize, 0usize, 0usize, 0usize);
            for o in &outcomes {
                let err = o.lerner_hat - true_lerner;
                sum_err.add(err);
                sum_sq.add(err * err);
                c_iid += usize::from(o.cov_iid);
                c_hac += usize::from(o.cov_hac);
                c_cl += usize::from(o.cov_cluster);
                c_boot += usize::from(o.cov_boot);
            }

            boot_cells.push(BootCellSummary {
                t_len,
                true_lerner,
                bias: sum_err.total() / n_f,
                rmse: (sum_sq.total() / n_f).sqrt(),
                cov_iid: (c_iid as f64) / n_f,
                cov_hac: (c_hac as f64) / n_f,
                cov_cluster: (c_cl as f64) / n_f,
                cov_boot: (c_boot as f64) / n_f,
            });
        }
    }

    Ok((cells, boot_cells))
}

// ============================================================================
// Part I-B: Monte Carlo Sheffrin (2002) RSI-Markup Regression Study
// ============================================================================

fn run_sheffrin_monte_carlo(
    fleet: &Fleet,
    base_hours_max: &[MarketHour],
    num_threads: usize,
) -> Result<Vec<SheffrinCellSummary>> {
    let analyzer = PivotalAnalyzer::new(PivotalConfig {
        capacity_basis: CapacityBasis::EforDerated,
        num_threads: 1,
        ..PivotalConfig::default()
    })?;

    let rho = 0.70_f64;
    let sigma_eta = 4.0_f64;
    let sigma_eps = sigma_eta * (1.0 - rho * rho).sqrt();
    let alpha0 = 40.0_f64;

    let mut cells = Vec::with_capacity(SAMPLE_SIZES.len() * TRUE_RSI_SLOPES.len());
    for (s_idx, &t_len) in SAMPLE_SIZES.iter().enumerate() {
        let screen = analyzer.analyze(fleet, &base_hours_max[..t_len])?;
        let rsis: Vec<f64> = screen
            .hourly
            .iter()
            .map(|h| h.market_rsi.unwrap_or(1.0))
            .collect();
        let df_resid = (t_len - 2) as f64;
        let t_crit_resid = student_t_inv_cdf(1.0 - ALPHA / 2.0, df_resid)?;
        let n_clusters = ((t_len - 1) / 24 + 1).max(2);
        let t_crit_cluster = student_t_inv_cdf(1.0 - ALPHA / 2.0, (n_clusters - 1) as f64)?;

        for (b_idx, &true_beta1) in TRUE_RSI_SLOPES.iter().enumerate() {
            let cell_seed = 0x5EFF_0000_0000_u64 + ((s_idx as u64) << 16) + ((b_idx as u64) << 8);
            let outcomes =
                parallel_map(MC_REPS, num_threads, |rep| -> Result<SheffrinRepOutcome> {
                    let mut rng = Xoshiro256StarStar::from_seed_and_stream(cell_seed, rep as u64);
                    let mut markups = Vec::with_capacity(t_len);
                    let mut u = sigma_eta * rng.standard_normal();
                    for (t, &rsi) in rsis.iter().enumerate() {
                        let het_scale = 1.0 + 0.5 / rsi.max(0.25);
                        if t > 0 {
                            u = rho * u + sigma_eps * het_scale * rng.standard_normal();
                        }
                        markups.push(alpha0 + true_beta1 * rsi + u);
                    }

                    let fit = analyzer.regress_markups_on_rsi(&screen, &markups)?;
                    let b1 = fit.coefficients[1];
                    let se_ols = fit.std_errors_ols[1];
                    let se_hc1 = fit.std_errors_hc1[1];
                    let se_hac = fit.std_errors_hac[1];
                    let se_cl = fit.std_errors_cluster.as_ref().map_or(f64::NAN, |v| v[1]);
                    let p_cl = fit.p_values_cluster.as_ref().map_or(1.0, |v| v[1]);

                    Ok(SheffrinRepOutcome {
                        beta1_hat: b1,
                        cov_ols: (b1 - true_beta1).abs() <= t_crit_resid * se_ols,
                        cov_hc1: (b1 - true_beta1).abs() <= t_crit_resid * se_hc1,
                        cov_hac: (b1 - true_beta1).abs() <= t_crit_resid * se_hac,
                        cov_cluster: se_cl.is_finite()
                            && (b1 - true_beta1).abs() <= t_crit_cluster * se_cl,
                        rej_ols: fit.p_values_ols[1] < ALPHA,
                        rej_hc1: fit.p_values_hc1[1] < ALPHA,
                        rej_hac: fit.p_values_hac[1] < ALPHA,
                        rej_cluster: p_cl < ALPHA,
                    })
                })?;

            let n_f = outcomes.len() as f64;
            let mut sum_err = CompensatedSum::new();
            let mut sum_sq = CompensatedSum::new();
            let (mut c_ols, mut c_hc1, mut c_hac, mut c_cl) = (0usize, 0usize, 0usize, 0usize);
            let (mut r_ols, mut r_hc1, mut r_hac, mut r_cl) = (0usize, 0usize, 0usize, 0usize);
            for o in &outcomes {
                let err = o.beta1_hat - true_beta1;
                sum_err.add(err);
                sum_sq.add(err * err);
                c_ols += usize::from(o.cov_ols);
                c_hc1 += usize::from(o.cov_hc1);
                c_hac += usize::from(o.cov_hac);
                c_cl += usize::from(o.cov_cluster);
                r_ols += usize::from(o.rej_ols);
                r_hc1 += usize::from(o.rej_hc1);
                r_hac += usize::from(o.rej_hac);
                r_cl += usize::from(o.rej_cluster);
            }

            cells.push(SheffrinCellSummary {
                t_len,
                true_beta1,
                bias: sum_err.total() / n_f,
                rmse: (sum_sq.total() / n_f).sqrt(),
                cov_ols: (c_ols as f64) / n_f,
                cov_hc1: (c_hc1 as f64) / n_f,
                cov_hac: (c_hac as f64) / n_f,
                cov_cluster: (c_cl as f64) / n_f,
                rej_ols: (r_ols as f64) / n_f,
                rej_hc1: (r_hc1 as f64) / n_f,
                rej_hac: (r_hac as f64) / n_f,
                rej_cluster: (r_cl as f64) / n_f,
            });
        }
    }

    Ok(cells)
}

// ============================================================================
// Part II: Empirical-Style Policy & Structural Research Exercise
// ============================================================================

fn run_empirical_bbw_pillar(fleet: &Fleet, hours: &[MarketHour]) -> Result<Vec<EmpiricalBbwRow>> {
    let configs = [
        (
            "Det. Full Capacity",
            OutageMode::DeterministicFullCapacity,
            None,
            0usize,
        ),
        (
            "Det. EFOR-Derated",
            OutageMode::DeterministicDerated,
            None,
            0usize,
        ),
        (
            "MC Outages (S=100, eps=0.0)",
            OutageMode::MonteCarloOutages {
                num_draws: 100,
                seed: 42,
            },
            None,
            200usize,
        ),
        (
            "MC Outages (S=100, eps=-0.1)",
            OutageMode::MonteCarloOutages {
                num_draws: 100,
                seed: 42,
            },
            Some(-0.1),
            200usize,
        ),
        (
            "MC Outages (S=100, eps=-0.2)",
            OutageMode::MonteCarloOutages {
                num_draws: 100,
                seed: 42,
            },
            Some(-0.2),
            200usize,
        ),
        (
            "MC Outages (S=100, eps=-0.4)",
            OutageMode::MonteCarloOutages {
                num_draws: 100,
                seed: 42,
            },
            Some(-0.4),
            200usize,
        ),
    ];

    let mut rows = Vec::with_capacity(configs.len());
    for (label, outage_mode, elasticity, boot_reps) in configs {
        // Override per-hour `demand_elasticity` from CSV so the elasticity sweep
        // actually tests eps = 0.0 (inelastic), -0.1, -0.2, and -0.4.
        let h_mod: Vec<MarketHour> = hours
            .iter()
            .map(|h| {
                let mut hc = h.clone();
                hc.demand_elasticity = elasticity;
                hc
            })
            .collect();
        let est = BbwEstimator::new(BbwConfig {
            outage_mode,
            demand_elasticity: elasticity,
            bootstrap_replications: boot_reps,
            bootstrap_block_hours: 24,
            bootstrap_seed: 20_261_229,
            num_threads: 0,
            ..BbwConfig::default()
        })?;
        let summary = est.estimate(fleet, &h_mod)?;
        if summary.decomposition_residual >= 1e-6 {
            return Err(PowermktError::InvalidDomain {
                message: format!(
                    "BBW accounting identity failed for `{label}`: residual = {:.3e}",
                    summary.decomposition_residual
                ),
            });
        }
        rows.push(EmpiricalBbwRow {
            label: label.to_string(),
            summary,
        });
    }
    Ok(rows)
}

fn clone_fleet_with_contracts(fleet: &Fleet, mode: u8) -> Fleet {
    let mut out = fleet.clone();
    match mode {
        0 => {
            // No forward contracts
            for f in &mut out.firms {
                f.forward_contract_mw = 0.0;
            }
        }
        1 => {
            // Baseline calibrated contracts unchanged
        }
        _ => {
            // 50% mandatory forward contracting of EFOR-derated dispatchable capacity
            let mut derated = vec![0.0_f64; out.firms.len()];
            for u in &out.units {
                if !u.is_must_take {
                    derated[u.firm_id] += u.derated_capacity_mw();
                }
            }
            for f in &mut out.firms {
                if f.is_strategic {
                    f.forward_contract_mw = 0.50 * derated[f.id];
                } else {
                    f.forward_contract_mw = 0.0;
                }
            }
        }
    }
    out
}

fn run_empirical_pivotal_pillar(
    fleet: &Fleet,
    hours: &[MarketHour],
) -> Result<Vec<EmpiricalPivotalRow>> {
    let analyzer = PivotalAnalyzer::new(PivotalConfig {
        capacity_basis: CapacityBasis::EforDerated,
        default_demand_elasticity: Some(-0.2),
        num_threads: 0,
        ..PivotalConfig::default()
    })?;

    let regimes = [
        ("No Contracts ($q_f^c = 0$)", 0u8),
        ("Baseline Calibrated Contracts", 1u8),
        ("50\\% Forward-Contract Mandate", 2u8),
    ];

    let mut rows = Vec::with_capacity(regimes.len());
    for (label, mode) in regimes {
        let f_mod = clone_fleet_with_contracts(fleet, mode);
        let h_mod: Vec<MarketHour> = hours
            .iter()
            .map(|h| {
                let mut hc = h.clone();
                // Ensure per-hour overrides don't shadow the policy regime counterfactual
                hc.firm_contracts_mw = None;
                hc
            })
            .collect();
        let summary = analyzer.analyze(&f_mod, &h_mod)?;
        rows.push(EmpiricalPivotalRow {
            label: label.to_string(),
            summary,
        });
    }
    Ok(rows)
}

fn run_policy_cournot_pillar() -> Result<([Vec<f64>; 3], Vec<PolicyCournotRow>)> {
    let (_, base_net) = build_policy_3bus_system(150.0, 12.0, 0.0);
    let ptdf = base_net.compute_ptdf()?;
    let ptdf_rows = [
        vec![ptdf.get(0, 0)?, ptdf.get(0, 1)?, ptdf.get(0, 2)?],
        vec![ptdf.get(1, 0)?, ptdf.get(1, 1)?, ptdf.get(1, 2)?],
        vec![ptdf.get(2, 0)?, ptdf.get(2, 1)?, ptdf.get(2, 2)?],
    ];

    let scenarios = [
        (
            "Competitive DC-OPF (First-Best)",
            CournotModel::CompetitiveDcOpf,
            150.0,
            12.0,
            0.0,
        ),
        (
            "POOLCO Cournot (Baseline)",
            CournotModel::PoolcoArbitrage,
            150.0,
            12.0,
            0.0,
        ),
        (
            "Bilateral Cournot (No Arbitrage)",
            CournotModel::BilateralNoArbitrage,
            150.0,
            12.0,
            0.0,
        ),
        (
            "POOLCO + 50\\% Line 0-1 Expansion",
            CournotModel::PoolcoArbitrage,
            225.0,
            12.0,
            0.0,
        ),
        (
            "POOLCO + \\$50 CO$_2$ + 40\\% Contracts",
            CournotModel::PoolcoArbitrage,
            150.0,
            50.0,
            0.40,
        ),
    ];

    let mut rows = Vec::with_capacity(scenarios.len());
    for (label, model, line_01_limit, carbon_price, contract_frac) in scenarios {
        let (fleet, network) = build_policy_3bus_system(line_01_limit, carbon_price, contract_frac);
        let solver = CournotSolver::new(CournotConfig {
            model,
            method: CournotSolverMethod::LcpLemke,
            tolerance: 1e-11,
            max_iterations: 20_000,
            ..CournotConfig::default()
        })?;
        let solution = solver.solve(&fleet, &network)?;
        if !solution.converged || solution.kkt_residual > 1e-10 {
            return Err(PowermktError::InvalidDomain {
                message: format!(
                    "Cournot LCP failed convergence for `{label}`: kkt={:.3e}, converged={}",
                    solution.kkt_residual, solution.converged
                ),
            });
        }
        rows.push(PolicyCournotRow {
            label: label.to_string(),
            solution,
        });
    }

    Ok((ptdf_rows, rows))
}

fn run_sfe_policy_pillar() -> Result<Vec<SfePolicyRow>> {
    // 3-firm asymmetric Green-Newbery (1992) oligopoly (2x cost-slope asymmetry).
    // Demand: D(p, theta) = 1600 - 8*p + theta, theta in [0, 400].
    let base_firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "Incumbent".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 2_500.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "MidTier".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.03,
            capacity_mw: 2_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 2,
            name: "Peaker".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.04,
            capacity_mw: 1_500.0,
            forward_contract_mw: 0.0,
        },
    ];
    let demand = SfeDemandSpec {
        demand_intercept: 1_600.0,
        demand_slope: 8.0,
        fringe_slope: 0.0,
        fringe_intercept: 0.0,
        theta_min: 0.0,
        theta_max: 400.0,
    };
    let solver = SfeSolver::new(SfeConfig::default())?;
    let thetas = [0.0_f64, 200.0_f64, 400.0_f64];

    // Row 1: Exact analytical asymmetric linear fixed point (lowest markup of the three).
    let sol_lin = solver
        .solve(
            &base_firms,
            &demand,
            &SfeBoundaryCondition::LinearAsymmetric {
                price_min: 20.0,
                price_max: 140.0,
                num_grid_points: 121,
            },
        )
        .map_err(|e| PowermktError::InvalidDomain {
            message: format!("SFE LinearAsymmetric failed: {e}"),
        })?;

    // Row 3: Green-Newbery (1992) highest-markup upper envelope integrated backward from Cournot max.
    let sol_cournot = solver
        .solve(
            &base_firms,
            &demand,
            &SfeBoundaryCondition::BackwardFromCournotMax { price_min: 48.0 },
        )
        .map_err(|e| PowermktError::InvalidDomain {
            message: format!("SFE BackwardFromCournotMax failed: {e}"),
        })?;

    // Row 2: Interior Klemperer-Meyer continuum trajectory (90% Cournot-Max + 10% Linear at p_top).
    // Note: in asymmetric markets, arbitrary midpoints like w=0.5 violate S_i'(p) >= 0 (SOC);
    // w=0.90 stays strictly monotone across the entire demand shock support [0, 400] MW.
    let betas = sol_lin
        .linear_slopes
        .as_ref()
        .ok_or(PowermktError::InvalidDomain {
            message: "linear_slopes missing from LinearAsymmetric SFE solution".to_string(),
        })?;
    let top_pt = sol_cournot
        .grid
        .last()
        .ok_or(PowermktError::InvalidDomain {
            message: "empty grid in BackwardFromCournotMax SFE solution".to_string(),
        })?;
    let p_top = top_pt.price;
    let q_mid: Vec<f64> = top_pt
        .quantities
        .iter()
        .zip(betas)
        .map(|(&q_top, &beta)| 0.90 * q_top + 0.10 * beta * (p_top - 20.0))
        .collect();
    let sol_mid = solver
        .solve(
            &base_firms,
            &demand,
            &SfeBoundaryCondition::InitialValue {
                price_start: p_top,
                price_end: 48.0,
                initial_quantities: q_mid,
            },
        )
        .map_err(|e| PowermktError::InvalidDomain {
            message: format!("SFE Interior InitialValue failed: {e}"),
        })?;

    let mut rows = Vec::with_capacity(3);
    for (label, sol) in [
        ("Linear Asymmetric (Exact Fixed Pt.)", sol_lin),
        ("Interior Klemperer-Meyer Continuum", sol_mid),
        (
            "Backward from Cournot Max ($\\bar{\\theta}=400$)",
            sol_cournot,
        ),
    ] {
        if !sol.is_monotone || sol.max_foc_residual >= 1e-9 {
            return Err(PowermktError::InvalidDomain {
                message: format!(
                    "SFE `{label}` failed SOC/FOC check: is_monotone={}, max_foc={:.3e}",
                    sol.is_monotone, sol.max_foc_residual
                ),
            });
        }
        let cleared = solver.clear_at_shocks(&sol, &base_firms, &demand, &thetas, 1)?;
        rows.push(SfePolicyRow {
            label: label.to_string(),
            solution: sol,
            clear_prices: [
                cleared[0].clearing_price,
                cleared[1].clearing_price,
                cleared[2].clearing_price,
            ],
            clear_lerners: [
                cleared[0].weighted_lerner_index,
                cleared[1].weighted_lerner_index,
                cleared[2].weighted_lerner_index,
            ],
        });
    }

    // Verify strict Klemperer-Meyer equilibrium ordering across all three demand shocks.
    for (k, &th) in thetas.iter().enumerate() {
        let p_lin = rows[0].clear_prices[k];
        let p_mid = rows[1].clear_prices[k];
        let p_max = rows[2].clear_prices[k];
        if !(p_lin < p_mid && p_mid < p_max) {
            return Err(PowermktError::InvalidDomain {
                message: format!(
                    "SFE continuum ordering violated at theta={th}: p_lin={p_lin:.4}, p_mid={p_mid:.4}, p_max={p_max:.4}"
                ),
            });
        }
    }

    Ok(rows)
}

// ============================================================================
// Deterministic Thread-Pool Parallel Map Helper
// ============================================================================

fn parallel_map<T, F>(n: usize, num_threads: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    let workers = num_threads.min(n.max(1)).max(1);
    if workers <= 1 || n <= 1 {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(f(i)?);
        }
        return Ok(out);
    }

    let chunk_size = n.div_ceil(workers);
    let mut chunk_results: Vec<std::result::Result<Result<Vec<T>>, ()>> =
        (0..workers).map(|_| Err(())).collect();

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk_size;
            let end = (start + chunk_size).min(n);
            let f_ref = &f;
            handles.push(s.spawn(move || -> Result<Vec<T>> {
                let mut local = Vec::with_capacity(end.saturating_sub(start));
                for i in start..end {
                    local.push(f_ref(i)?);
                }
                Ok(local)
            }));
        }
        for (slot, handle) in chunk_results.iter_mut().zip(handles) {
            *slot = handle.join().map_err(|_| ());
        }
    });

    let mut out = Vec::with_capacity(n);
    for joined in chunk_results {
        let res = joined.map_err(|()| PowermktError::InvalidDomain {
            message: "worker thread panicked during Monte Carlo simulation".to_string(),
        })?;
        out.extend(res?);
    }
    Ok(out)
}

fn termination_label(t: TrajectoryTermination) -> &'static str {
    match t {
        TrajectoryTermination::ReachedTargetPrice => "ReachedTarget",
        TrajectoryTermination::ExactLinearBenchmark => "ExactLinear",
        TrajectoryTermination::HitCompetitiveBoundary => "CompBoundary",
        TrajectoryTermination::ReducedToMonopolyRegime => "MonopolyRegime",
        TrajectoryTermination::AllFirmsZeroOutput => "AllZero",
    }
}

// ============================================================================
// Publication-Ready LaTeX Table Printers
// ============================================================================

fn print_latex_table_1(bbw_cells: &[BbwCellSummary], boot_cells: &[BootCellSummary]) {
    println!();
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    tex(
        r"\caption{Monte Carlo Finite-Sample Size, Power, Bias, RMSE, and 95\% CI Coverage: BBW (2002) Load-Weighted Lerner Index}",
    );
    tex(r"\label{tab:mc-bbw-lerner}");
    tex(r"\small");
    tex(r"\begin{tabular}{rr rr ccc cccc}");
    tex(r"\toprule");
    tex(
        r"& & & & \multicolumn{3}{c}{95\% CI Coverage} & \multicolumn{4}{c}{Rejection Rate ($\alpha = 0.05$)} \\",
    );
    tex(r"\cmidrule(lr){5-7} \cmidrule(lr){8-11}");
    tex(r"$T$ (hrs) & $L_0$ & Bias & RMSE & i.i.d. & HAC & CR1 & i.i.d. & HAC & CR1 & Perm. \\");
    tex(r"\midrule");
    println!(
        r"\multicolumn{{11}}{{l}}{{\textit{{Panel A: Full Size \& Power Grid ($R = {MC_REPS}$, AR(1) $\rho = 0.75$, $\sigma_\eta = \$6$/MWh, 24h Day Clusters)}}}} \\"
    );
    tex(r"\midrule");
    for (idx, c) in bbw_cells.iter().enumerate() {
        if idx > 0 && idx % TRUE_LERNERS.len() == 0 {
            tex(r"\addlinespace[3pt]");
        }
        println!(
            "{:>5} & {:.2} & {:+.4} & {:.4} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            c.t_len,
            c.true_lerner,
            c.bias,
            c.rmse,
            c.cov_iid,
            c.cov_hac,
            c.cov_cluster,
            c.rej_iid,
            c.rej_hac,
            c.rej_cluster,
            c.rej_perm
        );
    }
    tex(r"\midrule");
    println!(
        r"\multicolumn{{11}}{{l}}{{\textit{{Panel B: Circular Moving-Block Bootstrap 95\% Percentile CI ($R = {BOOT_MC_REPS}$, $B = {BOOT_REPS}$, Block $= {BOOT_BLOCK_HOURS}$ hrs)}}}} \\"
    );
    tex(r"\midrule");
    tex(
        r"$T$ (hrs) & $L_0$ & Bias & RMSE & i.i.d. & HAC & CR1 & \multicolumn{4}{c}{Block Bootstrap 95\% CI} \\",
    );
    tex(r"\midrule");
    for b in boot_cells {
        println!(
            "{:>5} & {:.2} & {:+.4} & {:.4} & {:.3} & {:.3} & {:.3} & \\multicolumn{{4}}{{c}}{{{:.3}}} \\\\",
            b.t_len, b.true_lerner, b.bias, b.rmse, b.cov_iid, b.cov_hac, b.cov_cluster, b.cov_boot
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}\footnotesize");
    tex(
        r"\item \textit{Notes:} DGP sets $P_t^{\text{obs}} = P_t^{\text{comp}} / (1 - L_0) + \eta_t$ with stationary AR(1) shocks $\eta_t = 0.75\eta_{t-1} + \varepsilon_t$, $\text{SD}(\eta_t) = \$6$/MWh, over a 4-firm, 12-unit thermal fleet (deterministic EFOR-derated stack). Rejection rate equals empirical size at $L_0 = 0.00$ and empirical power at $L_0 > 0$. Newey-West HAC uses automatic Bartlett bandwidth $L = \lfloor 4(T/100)^{2/9}\rfloor$; CR1 clusters by 24-hour calendar day ($\text{df} = M - 1$); Perm.\ reports the 1,000-draw Rademacher block sign-permutation test.",
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
}

fn print_latex_table_2(sheffrin_cells: &[SheffrinCellSummary]) {
    println!();
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    tex(
        r"\caption{Monte Carlo Finite-Sample Size, Power, Bias, RMSE, and 95\% CI Coverage: Sheffrin (2002) RSI--Markup Regression}",
    );
    tex(r"\label{tab:mc-sheffrin-rsi}");
    tex(r"\small");
    tex(r"\begin{tabular}{rr rr cccc cccc}");
    tex(r"\toprule");
    tex(
        r"& & & & \multicolumn{4}{c}{95\% CI Coverage} & \multicolumn{4}{c}{Rejection Rate ($\alpha = 0.05$)} \\",
    );
    tex(r"\cmidrule(lr){5-8} \cmidrule(lr){9-12}");
    tex(r"$T$ (hrs) & $\beta_1$ & Bias & RMSE & OLS & HC1 & HAC & CR1 & OLS & HC1 & HAC & CR1 \\");
    tex(r"\midrule");
    for (idx, c) in sheffrin_cells.iter().enumerate() {
        if idx > 0 && idx % TRUE_RSI_SLOPES.len() == 0 {
            tex(r"\addlinespace[3pt]");
        }
        println!(
            "{:>5} & {:>5.1} & {:+.4} & {:.4} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            c.t_len,
            c.true_beta1,
            c.bias,
            c.rmse,
            c.cov_ols,
            c.cov_hc1,
            c.cov_hac,
            c.cov_cluster,
            c.rej_ols,
            c.rej_hc1,
            c.rej_hac,
            c.rej_cluster
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}\footnotesize");
    println!(
        r"\item \textit{{Notes:}} $R = {MC_REPS}$ replications per cell. DGP: $\text{{markup}}_t = 40 + \beta_1 \text{{RSI}}_t + u_t$, with heteroskedastic AR(1) disturbances $u_t = 0.70 u_{{t-1}} + \sigma_\varepsilon (1 + 0.5 / \text{{RSI}}_t)\varepsilon_t$ ($\sigma_\eta = 4.0$). Estimated via \texttt{{PivotalAnalyzer::regress\_markups\_on\_rsi}}. Rejection rate equals empirical size at $\beta_1 = 0$ and power at $\beta_1 \in \{{-5, -15\}}$."
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
}

fn print_latex_table_3(
    bbw_rows: &[EmpiricalBbwRow],
    piv_rows: &[EmpiricalPivotalRow],
    provenance: &str,
) {
    println!();
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    tex(
        r"\caption{Empirical BBW (2002) Expenditure Decomposition, Outage-Mode Sensitivity, and BMS (2008) Forward-Contract Screens}",
    );
    tex(r"\label{tab:empirical-bbw-bms}");
    tex(r"\footnotesize");
    tex(r"\begin{tabular}{l rrrrrr rrr}");
    tex(r"\toprule");
    tex(
        r"\multicolumn{10}{l}{\textit{Panel A: BBW (2002) Wholesale Expenditure Decomposition \& Inference (Residual $< 10^{-6}$)}} \\",
    );
    tex(r"\midrule");
    tex(
        r"Specification & $\bar{P}_w^{\text{obs}}$ & $\bar{P}_w^{\text{comp}}$ & PC (\%) & IR (\%) & SR (\%) & $\Delta R$ (\%) & $\bar{L}_w$ & HAC SE & DWL (\$M) \\",
    );
    tex(r"\midrule");
    for row in bbw_rows {
        let s = &row.summary;
        let e = s.total_observed_expenditure.max(1.0);
        let dwl_str = s
            .total_deadweight_loss
            .map_or("--".to_string(), |d| format!("{:.3}", d / 1e6));
        println!(
            "{} & {:.2} & {:.2} & {:.1} & {:.1} & {:.1} & {:.1} & {:.4} & {:.4} & {} \\\\",
            row.label,
            s.weighted_observed_price,
            s.weighted_competitive_price,
            100.0 * s.total_production_cost / e,
            100.0 * s.total_inframarginal_rent / e,
            100.0 * s.total_scarcity_rent / e,
            100.0 * s.total_oligopoly_rent / e,
            s.weighted_lerner_index,
            s.inference.lerner_hac_se,
            dwl_str
        );
    }
    tex(r"\midrule");
    tex(
        r"\multicolumn{10}{l}{\textit{Panel B: BMS (2008) Forward-Contract Mitigation \& Sheffrin (2002) Structural Screens (EFOR-Derated, $\varepsilon = -0.2$)}} \\",
    );
    tex(r"\midrule");
    tex(
        r"Contract Regime & Gross RSI & Net RSI & $<$1.0 (\%) & Net$<$1 (\%) & TPS (\%) & Net HHI & BMS $\bar{L}$ & $\hat{\beta}_1^{\text{RSI}}$ & $p_{\text{perm}}$ \\",
    );
    tex(r"\midrule");
    for row in piv_rows {
        let s = &row.summary;
        let b1 = s
            .diagnostics
            .sheffrin_rsi_slope
            .map_or("--".to_string(), |v| format!("{v:.2}"));
        let pp = s
            .diagnostics
            .permutation_p_value
            .map_or("--".to_string(), |v| format!("{v:.4}"));
        let (mut net_rsi_sum, mut net_rsi_n) = (0.0_f64, 0usize);
        let (mut bms_sum, mut bms_n) = (0.0_f64, 0usize);
        for h in &s.hourly {
            if let Some(nr) = h.market_rsi_net {
                net_rsi_sum += nr;
                net_rsi_n += 1;
            }
            if let Some(bl) = h.theoretical_bms_lerner {
                bms_sum += bl;
                bms_n += 1;
            }
        }
        let mean_net_rsi = if net_rsi_n > 0 {
            net_rsi_sum / (net_rsi_n as f64)
        } else {
            0.0
        };
        let mean_bms_lerner = if bms_n > 0 {
            bms_sum / (bms_n as f64)
        } else {
            0.0
        };
        println!(
            "{} & {:.3} & {:.3} & {:.1} & {:.1} & {:.1} & {:.0} & {:.4} & {} & {} \\\\",
            row.label,
            s.mean_market_rsi.unwrap_or(0.0),
            mean_net_rsi,
            100.0 * s.share_hours_rsi_below_1,
            100.0 * s.share_hours_net_rsi_below_1,
            100.0 * s.share_hours_joint_k_pivotal,
            s.mean_net_capacity_hhi,
            mean_bms_lerner,
            b1,
            pp
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}\footnotesize");
    println!(r"\item \textit{{Source \& Provenance:}} {provenance}.");
    println!(
        r"\item \textit{{Notes:}} PC = competitive production cost, IR = inframarginal Ricardian rent, SR = scarcity rent, $\Delta R$ = oligopoly markup rent, DWL = Harberger deadweight loss under constant elasticity $\varepsilon$. Panel A compares deterministic full/derated stacks against 100-draw Monte Carlo forced outages (Jensen's inequality). Panel B evaluates gross vs.\ contract-adjusted (net) RSI, pivotal shares, FERC/PJM Three-Pivotal-Supplier ($k=3$) failure shares, uncontracted capacity HHI (gross capacity HHI = {:.0}; gross $\text{{RSI}} < 1.10$ share = {:.1}\%), theoretical BMS (2008) Lerner index $(\text{{HHI}}^{{\text{{norm}}}} - \sum_f s_f s_f^c)/|\varepsilon|$, Sheffrin OLS slope $\hat{{\beta}}_1^{{\text{{RSI}}}}$, and 1,000-shuffle Fisher-Yates permutation $p$-values.",
        piv_rows[0].summary.capacity_hhi,
        100.0 * piv_rows[0].summary.share_hours_rsi_below_warning
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
}

fn print_latex_table_4(cournot_rows: &[PolicyCournotRow], sfe_rows: &[SfePolicyRow]) {
    let w_fb = cournot_rows[0].solution.total_welfare;
    println!();
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    tex(
        r"\caption{Structural Policy Counterfactuals: 3-Bus DC-OPF Cournot-Nash and Asymmetric SFE Welfare Bounds}",
    );
    tex(r"\label{tab:policy-cournot-sfe}");
    tex(r"\footnotesize");
    tex(r"\begin{tabular}{l rrrrrrrr}");
    tex(r"\toprule");
    tex(
        r"\multicolumn{9}{l}{\textit{Panel A: 3-Bus DC-OPF Cournot-Nash Counterfactuals (Lemke LCP, KKT Residual $\le 10^{-10}$)}} \\",
    );
    tex(r"\midrule");
    tex(
        r"Policy Scenario & $P_{\text{hub}}$ & $\bar{P}_w$ & $Q$ (MW) & HHI & $\bar{L}_w$ & Cong. (\$k/h) & $\Delta W$ (\$k/h) & KKT \\",
    );
    tex(r"\midrule");
    for row in cournot_rows {
        let s = &row.solution;
        let dw_k = (s.total_welfare - w_fb) / 1e3;
        println!(
            "{} & {:.2} & {:.2} & {:.1} & {:.0} & {:.4} & {:.2} & {:+.2} & {:.1e} \\\\",
            row.label,
            s.hub_price,
            s.load_weighted_price,
            s.total_quantity_mw,
            s.output_hhi,
            s.weighted_lerner_index,
            s.total_congestion_rent / 1e3,
            dw_k,
            s.kkt_residual
        );
    }
    tex(r"\midrule");
    tex(
        r"\multicolumn{9}{l}{\textit{Panel B: 3-Firm Asymmetric Supply Function Equilibrium Bounds (RK45(4) $\text{rtol}=\text{atol}=10^{-12}$)}} \\",
    );
    tex(r"\midrule");
    tex(
        r"Boundary Condition & $P^*(0)$ & $P^*(200)$ & $P^*(400)$ & $L^*(200)$ & $L^*(400)$ & Max FOC & Mono. & Term. \\",
    );
    tex(r"\midrule");
    for row in sfe_rows {
        let s = &row.solution;
        println!(
            "{} & {:.2} & {:.2} & {:.2} & {:.4} & {:.4} & {:.1e} & {} & {} \\\\",
            row.label,
            row.clear_prices[0],
            row.clear_prices[1],
            row.clear_prices[2],
            row.clear_lerners[1],
            row.clear_lerners[2],
            s.max_foc_residual,
            if s.is_monotone { "Yes" } else { "No" },
            termination_label(s.termination)
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}\footnotesize");
    tex(
        r"\item \textit{Notes:} Panel A reports equilibria on a meshed 3-bus DC network (Bus 0 West Export, Bus 1 North Load, Bus 2 South Coastal Slack) solved via \texttt{CournotSolverMethod::LcpLemke}. $\Delta W$ measures private market surplus ($CS + PS + \text{congestion rent}$, excluding carbon-tax fiscal revenue and avoided $\text{CO}_2$ damages) relative to the Competitive DC-OPF first-best benchmark at baseline \$12/tCO$_2$. Panel B compares three boundary selections from the Klemperer-Meyer (1989) continuum for asymmetric quadratic-cost firms ($c_2 = [0.02, 0.03, 0.04]$, $\gamma = 8.0$, $\theta \in [0, 400]$ MW).",
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
}

// ============================================================================
// Main Entry Point
// ============================================================================

fn main() -> Result<()> {
    let t_start = Instant::now();
    let num_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    println!("========================================================================");
    println!("  powermkt-rs: PhD Empirical Replication & Monte Carlo Power Study");
    println!("  Threads: {num_threads} | Zero external deps | IEEE-754 f64 | Deterministic PRNG");
    println!("========================================================================");

    // --- Part I: Monte Carlo Finite-Sample Size & Power ---
    let mc_fleet = build_mc_fleet();
    let max_t = *SAMPLE_SIZES.iter().max().unwrap_or(&2_160);
    let base_hours = build_mc_hours(max_t);
    let base_bbw = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        num_threads: 1,
        ..BbwConfig::default()
    })?
    .estimate(&mc_fleet, &base_hours)?;
    let base_comp_prices: Vec<f64> = base_bbw
        .hourly
        .iter()
        .map(|h| h.competitive_price)
        .collect();
    let min_p = base_comp_prices
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_p = base_comp_prices
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    println!(
        "\n[Part I] MC Fleet: {} firms, {} units, {:.1} MW derated cap | P_comp in [${min_p:.2}, ${max_p:.2}]/MWh",
        mc_fleet.firms.len(),
        mc_fleet.units.len(),
        mc_fleet.units.iter().map(|u| u.derated_capacity_mw()).sum::<f64>()
    );

    let t_mc_bbw = Instant::now();
    let (bbw_cells, boot_cells) =
        run_bbw_monte_carlo(&mc_fleet, &base_hours, &base_comp_prices, num_threads)?;
    println!(
        "  - Part I-A (BBW Lerner MC + Block Bootstrap) done in {:.2}s",
        t_mc_bbw.elapsed().as_secs_f64()
    );

    let t_mc_shef = Instant::now();
    let sheffrin_cells = run_sheffrin_monte_carlo(&mc_fleet, &base_hours, num_threads)?;
    println!(
        "  - Part I-B (Sheffrin RSI-Markup OLS MC) done in {:.2}s",
        t_mc_shef.elapsed().as_secs_f64()
    );

    // --- Part II: Worked Empirical-Style Policy & Research Exercise ---
    let t_emp = Instant::now();
    let (emp_fleet, emp_hours, provenance) = load_empirical_dataset()?;
    println!("\n[Part II] Provenance: {provenance}");
    println!(
        "  - Loaded {} units, {} firms, {} hours ({:.1} MW disp.)",
        emp_fleet.units.len(),
        emp_fleet.firms.len(),
        emp_hours.len(),
        emp_fleet.dispatchable_capacity_mw()
    );

    let bbw_rows = run_empirical_bbw_pillar(&emp_fleet, &emp_hours)?;
    let piv_rows = run_empirical_pivotal_pillar(&emp_fleet, &emp_hours)?;
    let (ptdf_rows, cournot_rows) = run_policy_cournot_pillar()?;
    let sfe_rows = run_sfe_policy_pillar()?;
    println!(
        "  - Part II (BBW, BMS/Sheffrin, 3-Bus DC-OPF Cournot, SFE) done in {:.2}s",
        t_emp.elapsed().as_secs_f64()
    );

    // Print key diagnostic highlights for quick inspection
    println!("\n--- Key Diagnostic Highlights ---");
    let mc0 = &bbw_rows[2].summary;
    let det_der = &bbw_rows[1].summary;
    println!(
        "  BBW Jensen's inequality (P_comp MC - Det.Derated): {:+.4} $/MWh",
        mc0.weighted_competitive_price - det_der.weighted_competitive_price
    );
    println!(
        "  BBW MC(S=100, eps=0.0): Lerner={:.4}, HAC SE={:.4} (p={:.4}), CR1 SE={:.4} (p={:.4}), Perm p={:.4}, Resid={:.2e}, MC SE=${:.2}",
        mc0.weighted_lerner_index,
        mc0.inference.lerner_hac_se,
        mc0.inference.hac_p_value,
        mc0.inference.lerner_cluster_se,
        mc0.inference.cluster_p_value,
        mc0.inference.sign_permutation_p_value,
        mc0.decomposition_residual,
        mc0.oligopoly_rent_mc_se
    );
    if let Some(boot) = &mc0.bootstrap {
        println!(
            "  BBW Block Bootstrap (B={}, block={}h): Lerner 95% CI = [{:.4}, {:.4}], SE={:.4}",
            boot.replications,
            boot.block_hours,
            boot.lerner_index_ci_low,
            boot.lerner_index_ci_high,
            boot.lerner_index_se
        );
    }
    let piv_base = &piv_rows[1].summary;
    println!(
        "  Sheffrin OLS (baseline): beta_1={:?}, HC1 SE={:?}, HAC SE={:?}, CR1 SE={:?}, Welch tight prem={:?}, Welch p={:?}",
        piv_base.diagnostics.sheffrin_rsi_slope,
        piv_base.diagnostics.sheffrin_rsi_hc1_se,
        piv_base.diagnostics.sheffrin_rsi_hac_se,
        piv_base.diagnostics.sheffrin_rsi_cluster_se,
        piv_base.diagnostics.tight_price_premium,
        piv_base.diagnostics.welch_p_value
    );
    println!("  3-Bus DC-OPF PTDF Matrix (slack = Bus 2 SouthHub):");
    for (idx, r) in ptdf_rows.iter().enumerate() {
        println!("    Line {idx}: [{:+.6}, {:+.6}, {:+.6}]", r[0], r[1], r[2]);
    }
    for row in &cournot_rows {
        let l0 = &row.solution.lines[0];
        println!(
            "  Cournot `{}`: W=${:.2}/h, CS=${:.2}/h, PS=${:.2}/h, Cong=${:.2}/h, L01 flow={:.2}/{:.0} MW (congested={})",
            row.label,
            row.solution.total_welfare,
            row.solution.total_consumer_surplus,
            row.solution.total_producer_surplus,
            row.solution.total_congestion_rent,
            l0.flow_mw,
            l0.flow_limit_mw,
            l0.is_congested
        );
    }

    // --- Publication-Ready LaTeX Tables ---
    println!("\n========================================================================");
    println!("  PUBLICATION-READY LATEX TABLES (requires booktabs + threeparttable)");
    println!("========================================================================");
    print_latex_table_1(&bbw_cells, &boot_cells);
    print_latex_table_2(&sheffrin_cells);
    print_latex_table_3(&bbw_rows, &piv_rows, provenance);
    print_latex_table_4(&cournot_rows, &sfe_rows);

    println!(
        "\nCompleted phd_replication in {:.2}s (all sanity checks passed).",
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}
