//! Zero-dependency production command-line interface for `powermkt-rs`.
//!
//! Supports:
//! - `estimate --input <csv> --output <json> [--threads N]`
//! - `parity --input <csv> --output <json>`
//! - `bench --input <csv> --runs 3 --threads <N> --output <json>`
//! - `demo [--threads N]`
//! - Domain subcommands: `bbw`, `pivotal`, `sfe`, `cournot`, `info`, `version`, `help`

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::f64::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use powermkt_core::{
    build_fleet_from_eia_csvs, load_fleet_csv, load_market_hours_csv, parse_csv, read_csv_file,
    BbwConfig, BbwEstimator, BbwSummary, CapacityBasis, CournotConfig, CournotModel,
    CournotSolution, CournotSolver, CournotSolverMethod, CsvOptions, EiaFleetBuildConfig, Firm,
    Fleet, FuelType, GeneratorUnit, JsonValue, MarketHour, MarketScreenSummary, NetworkNode,
    OutageMode, PivotalAnalyzer, PivotalConfig, PowermktError, PrimeMover, SfeBoundaryCondition,
    SfeConfig, SfeDemandSpec, SfeFirmSpec, SfeSolution, SfeSolver, StackTieConvention,
    TransmissionLine, TransmissionNetwork,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!(
        "powermkt {VERSION} — Wholesale Electricity Market Power Analysis (Pure Base Rust)\n\
         \n\
         USAGE:\n\
           powermkt <COMMAND> [OPTIONS]\n\
         \n\
         PRODUCTION COMMANDS:\n\
           estimate    Run full market-power estimation suite on CSV input -> JSON + elapsed_ms\n\
           parity      Run exact deterministic parity suite on parity CSV -> JSON\n\
           bench       Run cold + warm multi-run timing benchmark -> JSON with median_ms\n\
           scaling     Run multi-threaded scaling benchmark (1, 2, 4, 8 threads) -> JSON with speedups\n\
           demo        Run self-contained synthetic market-power demonstration\n\
         \n\
         DOMAIN COMMANDS:\n\
           bbw         Run Borenstein, Bushnell & Wolak (2002) competitive benchmark & markup decomposition\n\
           pivotal     Run PSI, RSI, TPS, HHI & Lerner hourly structural screens\n\
           sfe         Solve Klemperer-Meyer / Green-Newbery asymmetric SFE ODE\n\
           cournot     Solve transmission-constrained Cournot-Nash equilibrium (LCP / IBR)\n\
           info        Print default solver configurations in JSON format\n\
           help        Show this usage message\n\
           version     Print version information\n\
         \n\
         OPTIONS:\n\
           --input <PATH>            Input CSV (auto-detects unified, canonical fleet, EIA-860, or hours)\n\
           --output <PATH>           Write machine-readable JSON output to file\n\
           --threads <N>             Worker thread count (0 = auto-detect available parallelism)\n\
           --thread-list <LIST>      Comma-separated thread counts for `scaling` (default 1,2,4,8)\n\
           --runs <N>                Warm benchmark repetitions for `bench` / `scaling` (default 3)\n\
           --fleet <PATH>            Canonical fleet CSV path\n\
           --hours <PATH>            Canonical hourly market demand & price CSV path\n\
           --eia860 <PATH>           EIA Form 860 Schedule 3 CSV path\n\
           --eia923 <PATH>           EIA Form 923 Generation & Fuel CSV path\n\
           --state <CODE>            Optional 2-letter US state filter for EIA loader\n\
           --max-units <N>           Optional generator cap for EIA loader\n\
           --num-hours <N>           Synthetic horizon when input CSV contains fleet only\n\
           --draws <N>               BBW Monte Carlo outage draws (0 = deterministic derated)\n\
           --seed <U64>              Deterministic PRNG seed\n\
           --bootstrap <N>           Circular block bootstrap replications\n\
           --block-hours <N>         Circular block length in hours (default 24)\n\
           --price-cap <F64>         Administrative price cap / VOLL ($/MWh)\n\
           --elasticity <F64>        Optional negative demand elasticity\n\
           --demand-intercept <F64>  Linear inverse demand intercept a ($/MWh) for cournot\n\
           --demand-slope <F64>      Linear inverse demand slope b (($/MWh)/MW) for cournot\n\
           --model <NAME>            cournot model: single | poolco | bilateral | dcopf\n\
           --method <NAME>           cournot solver: lemke | pgs | ibr"
    );
}

fn find_flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let prefix = format!("{flag}=");
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).map(String::as_str);
        }
        if let Some(rest) = args[i].strip_prefix(&prefix) {
            return Some(rest);
        }
    }
    None
}

fn parse_opt_usize(args: &[String], flag: &str) -> Result<Option<usize>, PowermktError> {
    match find_flag_value(args, flag) {
        Some(v) => v
            .parse::<usize>()
            .map(Some)
            .map_err(|_| PowermktError::InvalidDomain {
                message: format!("invalid integer for `{flag}`: `{v}`"),
            }),
        None => Ok(None),
    }
}

fn parse_opt_u64(args: &[String], flag: &str) -> Result<Option<u64>, PowermktError> {
    match find_flag_value(args, flag) {
        Some(v) => v
            .parse::<u64>()
            .map(Some)
            .map_err(|_| PowermktError::InvalidDomain {
                message: format!("invalid u64 for `{flag}`: `{v}`"),
            }),
        None => Ok(None),
    }
}

fn parse_opt_f64(args: &[String], flag: &str) -> Result<Option<f64>, PowermktError> {
    match find_flag_value(args, flag) {
        Some(v) => {
            let parsed = v.parse::<f64>().map_err(|_| PowermktError::InvalidDomain {
                message: format!("invalid f64 for `{flag}`: `{v}`"),
            })?;
            PowermktError::check_finite(parsed, "cli_flag", 0)?;
            Ok(Some(parsed))
        }
        None => Ok(None),
    }
}

fn resolve_effective_threads(requested: usize) -> usize {
    if requested == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        requested
    }
}

fn emit_json(doc: &JsonValue, output_path: Option<&str>) -> Result<(), PowermktError> {
    let serialized = doc.to_json_string(true);
    if let Some(path_str) = output_path {
        let path = Path::new(path_str);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    PowermktError::from_io(format!("creating dir {}", parent.display()), e)
                })?;
            }
        }
        fs::write(path, format!("{serialized}\n"))
            .map_err(|e| PowermktError::from_io(format!("writing {}", path.display()), e))?;
    }
    println!("{serialized}");
    Ok(())
}

/// Loaded empirical or synthetic market dataset ready for estimation.
struct LoadedDataset {
    fleet: Fleet,
    hours: Vec<MarketHour>,
    input_schema: &'static str,
    hours_source: &'static str,
    cournot_intercept: f64,
    cournot_slope: f64,
}

fn calibrate_cournot_demand(fleet: &Fleet, hours: &[MarketHour]) -> (f64, f64) {
    let disp_cap = fleet.dispatchable_capacity_mw().max(1.0);
    let mut sum_pq = 0.0_f64;
    let mut sum_q = 0.0_f64;
    for h in hours {
        let q = h.residual_demand_mw().max(0.0);
        if q > 0.0 && h.observed_price.is_finite() {
            sum_pq += h.observed_price * q;
            sum_q += q;
        }
    }
    let avg_p = if sum_q > 0.0 {
        (sum_pq / sum_q).clamp(30.0, 250.0)
    } else {
        80.0
    };
    let a = (2.5 * avg_p).max(150.0);
    let b = (a - 0.5 * avg_p).max(20.0) / disp_cap;
    (a, b)
}

/// Generate a deterministic diurnal + seasonal hourly demand & wholesale price series
/// calibrated to the fleet's dispatchable thermal capacity and marginal-cost stack.
fn synthesize_calibrated_hours(fleet: &Fleet, num_hours: usize) -> Vec<MarketHour> {
    let disp_cap = fleet.dispatchable_capacity_mw().max(100.0);
    let must_take_cap: f64 = fleet
        .units
        .iter()
        .filter(|u| u.is_must_take)
        .map(|u| u.capacity_mw)
        .sum();
    let mut mcs: Vec<f64> = fleet
        .units
        .iter()
        .filter(|u| !u.is_must_take && u.capacity_mw > 0.0)
        .map(GeneratorUnit::marginal_cost_intercept)
        .collect();
    mcs.sort_by(f64::total_cmp);
    let base_mc = if mcs.is_empty() {
        30.0
    } else {
        mcs[mcs.len() / 2].max(15.0)
    };
    let peak_mc = mcs
        .last()
        .copied()
        .unwrap_or(base_mc * 2.0)
        .max(base_mc + 10.0);

    let mut hours = Vec::with_capacity(num_hours);
    for h in 0..num_hours {
        let hf = h as f64;
        let diurnal = 0.5 * (1.0 - (TAU * ((hf + 3.0) / 24.0)).cos()); // [0, 1]
        let weekly = 0.04 * (TAU * hf / 168.0).sin();
        let seasonal = 0.05 * (TAU * hf / 8_760.0).sin();
        let load_frac = (0.45 + 0.39 * diurnal + weekly + seasonal).clamp(0.38, 0.88);
        let res_load = disp_cap * load_frac;
        let mt_gen = must_take_cap * (0.75 + 0.15 * (TAU * hf / 24.0).cos());
        let gross = res_load + mt_gen;
        // Observed price reflects thermal stack + convex oligopoly markup during tight peak hours
        let tightness = ((load_frac - 0.52) / 0.36).clamp(0.0, 1.0);
        let obs_price = base_mc * 1.15
            + (peak_mc - base_mc) * (0.30 + 0.70 * tightness * tightness)
            + 45.0 * tightness.powi(2)
            + 4.0 * (TAU * hf / 12.0).sin().abs();
        hours.push(MarketHour::new(h, gross, mt_gen, 0.0, obs_price));
    }
    hours
}

/// Build a canonical 50-unit, 6-firm wholesale electricity fleet for demos and hour-only CSVs.
fn build_synthetic_benchmark_fleet(target_dispatchable_mw: f64) -> Fleet {
    let firm_specs = [
        ("Apex Thermal Power", true, 0.18),
        ("Meridian Generation", true, 0.10),
        ("Caldera Energy", true, 0.06),
        ("Vanguard Utilities", true, 0.04),
        ("Basin IPP Holdings", true, 0.00),
        ("Competitive Fringe Co", false, 0.00),
    ];

    let raw_unit_count = 50usize;
    let base_total_disp = 8_500.0_f64;
    let scale = (target_dispatchable_mw / base_total_disp).max(0.05);

    let mut units = Vec::with_capacity(raw_unit_count);
    let mut firm_disp_cap = [0.0_f64; 6];

    for i in 0..raw_unit_count {
        let firm_id = if i < 12 {
            0
        } else if i < 23 {
            1
        } else if i < 32 {
            2
        } else if i < 39 {
            3
        } else if i < 45 {
            4
        } else {
            5
        };

        let (fuel, pm, hr, fuel_p, vom, er, efor, base_cap, must_take) = match i % 10 {
            0 => (
                FuelType::Nuclear,
                PrimeMover::NuclearSteam,
                10.4,
                0.75,
                2.3,
                0.0,
                0.025,
                320.0,
                true,
            ),
            1 | 2 => (
                FuelType::Coal,
                PrimeMover::SteamTurbine,
                9.8 + 0.35 * ((i / 10) as f64),
                2.35,
                4.2,
                0.93,
                0.070,
                260.0 - 10.0 * ((i / 10) as f64),
                false,
            ),
            3..=6 => (
                FuelType::NaturalGas,
                PrimeMover::CombinedCycle,
                6.9 + 0.28 * ((i % 7) as f64) + 0.15 * ((i / 10) as f64),
                3.60,
                2.5,
                0.38,
                0.045,
                210.0 - 8.0 * ((i % 5) as f64),
                false,
            ),
            7 | 8 => (
                FuelType::NaturalGas,
                PrimeMover::CombustionTurbine,
                10.2 + 0.45 * ((i / 10) as f64),
                3.60,
                4.8,
                0.56,
                0.065,
                125.0,
                false,
            ),
            _ => (
                FuelType::Oil,
                PrimeMover::CombustionTurbine,
                11.4 + 0.30 * ((i / 10) as f64),
                11.50,
                5.5,
                0.82,
                0.085,
                90.0,
                false,
            ),
        };

        let cap = (base_cap * scale).max(5.0);
        if !must_take {
            firm_disp_cap[firm_id] += cap;
        }

        units.push(GeneratorUnit {
            id: format!("U{:03}", i + 1),
            firm_id,
            node_id: 0,
            capacity_mw: cap,
            min_load_mw: 0.0,
            heat_rate_mmbtu_per_mwh: hr,
            fuel_price_per_mmbtu: fuel_p,
            variable_om_per_mwh: vom,
            emission_rate_ton_per_mwh: er,
            emission_price_per_ton: 12.0,
            marginal_cost_slope: 0.0,
            efor,
            is_must_take: must_take,
            fuel_type: fuel,
            prime_mover: pm,
        });
    }

    let firms: Vec<Firm> = firm_specs
        .iter()
        .enumerate()
        .map(|(idx, &(name, is_strat, fc_share))| Firm {
            id: idx,
            name: name.to_string(),
            is_strategic: is_strat,
            forward_contract_mw: firm_disp_cap[idx] * fc_share,
        })
        .collect();

    Fleet { firms, units }
}

fn csv_cell(row: &[String], idx: usize) -> &str {
    row.get(idx).map(String::as_str).unwrap_or("").trim()
}

/// Parse a unified single-file CSV containing `record_type` rows (`unit` and `hour`).
fn load_unified_csv(path: &Path) -> Result<(Fleet, Vec<MarketHour>), PowermktError> {
    let table = read_csv_file(path, &CsvOptions::default())?;
    let c_type = table
        .header_index_any(&["record_type", "row_type"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "unified CSV missing `record_type` column".to_string(),
        })?;

    let cell = csv_cell;
    let parse_f64 =
        |raw: &str, line: usize, col: usize, name: &str| -> Result<f64, PowermktError> {
            let v: f64 =
                raw.trim()
                    .replace(',', "")
                    .parse()
                    .map_err(|_| PowermktError::ParseError {
                        line,
                        column: col + 1,
                        message: format!("invalid f64 for `{name}`: `{raw}`"),
                    })?;
            PowermktError::check_finite(v, "unified_csv_f64", line)
        };
    let parse_bool = |raw: &str, default_v: bool| -> bool {
        match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "y" => true,
            "false" | "0" | "no" | "n" => false,
            _ => default_v,
        }
    };

    let c_id = table.header_index_any(&["id", "unit_id", "generator_id"]);
    let c_firm_id = table.header_index_any(&["firm_id", "utility_id"]);
    let c_firm_name = table.header_index_any(&["firm_name", "utility_name"]);
    let c_is_strat = table.header_index_any(&["is_strategic"]);
    let c_fc = table.header_index_any(&["forward_contract_mw", "contract_mw"]);
    let c_node = table.header_index_any(&["node_id", "bus_id"]);
    let c_cap = table.header_index_any(&["capacity_mw", "capacity"]);
    let c_min = table.header_index_any(&["min_load_mw"]);
    let c_hr = table.header_index_any(&["heat_rate_mmbtu_per_mwh", "heat_rate"]);
    let c_fp = table.header_index_any(&["fuel_price_per_mmbtu", "fuel_price"]);
    let c_vom = table.header_index_any(&["variable_om_per_mwh", "variable_om", "vom"]);
    let c_er = table.header_index_any(&["emission_rate_ton_per_mwh", "emission_rate"]);
    let c_ep = table.header_index_any(&["emission_price_per_ton", "emission_price"]);
    let c_c2 = table.header_index_any(&["marginal_cost_slope", "cost_slope", "c2"]);
    let c_efor = table.header_index_any(&["efor"]);
    let c_mt = table.header_index_any(&["is_must_take", "must_take"]);

    let c_hour = table.header_index_any(&["hour", "t"]);
    let c_gross = table.header_index_any(&["gross_demand_mw", "demand_mw", "load_mw"]);
    let c_h_mt = table.header_index_any(&["must_take_mw"]);
    let c_imp = table.header_index_any(&["net_imports_mw", "imports_mw"]);
    let c_obs_p = table.header_index_any(&["observed_price", "price", "lmp"]);
    let c_pcap = table.header_index_any(&["price_cap"]);
    let c_eps = table.header_index_any(&["demand_elasticity", "elasticity"]);
    let c_fmult = table.header_index_any(&["fuel_price_multiplier"]);
    let c_carb = table.header_index_any(&["carbon_price_override"]);

    struct RawFirm {
        name: String,
        is_strategic: bool,
        forward_contract_mw: f64,
    }
    let mut raw_firms: BTreeMap<String, RawFirm> = BTreeMap::new();
    let mut raw_units: Vec<(String, GeneratorUnit)> = Vec::new();
    let mut hours: Vec<MarketHour> = Vec::new();

    for (row_idx, row) in table.rows.iter().enumerate() {
        let line = row_idx + 2;
        let kind = cell(row, c_type).to_ascii_lowercase();
        match kind.as_str() {
            "unit" | "generator" => {
                let id = c_id.map_or("", |i| cell(row, i)).to_string();
                let fk = c_firm_id.map_or("0", |i| cell(row, i)).to_string();
                let fname = c_firm_name
                    .map(|i| cell(row, i))
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("Firm {fk}"));
                let is_strat = c_is_strat.is_none_or(|i| parse_bool(cell(row, i), true));
                let fc = match c_fc {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "forward_contract_mw")?
                    }
                    _ => 0.0,
                };
                raw_firms.entry(fk.clone()).or_insert(RawFirm {
                    name: fname,
                    is_strategic: is_strat,
                    forward_contract_mw: fc,
                });

                let cap_idx = c_cap.ok_or_else(|| PowermktError::ParseError {
                    line,
                    column: 1,
                    message: "unified CSV missing `capacity_mw` column".to_string(),
                })?;
                let capacity_mw = parse_f64(cell(row, cap_idx), line, cap_idx, "capacity_mw")?;
                let node_id: usize = match c_node {
                    Some(i) if !cell(row, i).is_empty() => {
                        cell(row, i)
                            .parse()
                            .map_err(|_| PowermktError::ParseError {
                                line,
                                column: i + 1,
                                message: format!("invalid node_id `{}`", cell(row, i)),
                            })?
                    }
                    _ => 0,
                };
                let min_load = match c_min {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "min_load_mw")?
                    }
                    _ => 0.0,
                };
                let hr = match c_hr {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "heat_rate")?
                    }
                    _ => 1.0,
                };
                let fp = match c_fp {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "fuel_price")?
                    }
                    _ => 0.0,
                };
                let vom = match c_vom {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "variable_om")?
                    }
                    _ => 0.0,
                };
                let er = match c_er {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "emission_rate")?
                    }
                    _ => 0.0,
                };
                let ep = match c_ep {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "emission_price")?
                    }
                    _ => 0.0,
                };
                let c2 = match c_c2 {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "marginal_cost_slope")?
                    }
                    _ => 0.0,
                };
                let efor = match c_efor {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "efor")?
                    }
                    _ => 0.0,
                };
                let is_mt = c_mt.is_some_and(|i| parse_bool(cell(row, i), false));

                raw_units.push((
                    fk,
                    GeneratorUnit {
                        id,
                        firm_id: 0,
                        node_id,
                        capacity_mw,
                        min_load_mw: min_load.min(capacity_mw),
                        heat_rate_mmbtu_per_mwh: hr,
                        fuel_price_per_mmbtu: fp,
                        variable_om_per_mwh: vom,
                        emission_rate_ton_per_mwh: er,
                        emission_price_per_ton: ep,
                        marginal_cost_slope: c2,
                        efor,
                        is_must_take: is_mt,
                        fuel_type: if is_mt {
                            FuelType::Nuclear
                        } else {
                            FuelType::NaturalGas
                        },
                        prime_mover: PrimeMover::CombinedCycle,
                    },
                ));
            }
            "hour" | "market_hour" => {
                let hour_val: usize = match c_hour {
                    Some(i) if !cell(row, i).is_empty() => {
                        cell(row, i)
                            .parse()
                            .map_err(|_| PowermktError::ParseError {
                                line,
                                column: i + 1,
                                message: format!("invalid hour `{}`", cell(row, i)),
                            })?
                    }
                    _ => hours.len(),
                };
                let g_idx = c_gross.ok_or_else(|| PowermktError::ParseError {
                    line,
                    column: 1,
                    message: "unified CSV missing `gross_demand_mw` column".to_string(),
                })?;
                let p_idx = c_obs_p.ok_or_else(|| PowermktError::ParseError {
                    line,
                    column: 1,
                    message: "unified CSV missing `observed_price` column".to_string(),
                })?;
                let gross = parse_f64(cell(row, g_idx), line, g_idx, "gross_demand_mw")?;
                let obs_p = parse_f64(cell(row, p_idx), line, p_idx, "observed_price")?;
                let mt = match c_h_mt {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "must_take_mw")?
                    }
                    _ => 0.0,
                };
                let imp = match c_imp {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "net_imports_mw")?
                    }
                    _ => 0.0,
                };
                let pcap = match c_pcap {
                    Some(i) if !cell(row, i).is_empty() => {
                        Some(parse_f64(cell(row, i), line, i, "price_cap")?)
                    }
                    _ => None,
                };
                let eps = match c_eps {
                    Some(i) if !cell(row, i).is_empty() => {
                        Some(parse_f64(cell(row, i), line, i, "demand_elasticity")?)
                    }
                    _ => None,
                };
                let fmult = match c_fmult {
                    Some(i) if !cell(row, i).is_empty() => {
                        parse_f64(cell(row, i), line, i, "fuel_price_multiplier")?
                    }
                    _ => 1.0,
                };
                let carb = match c_carb {
                    Some(i) if !cell(row, i).is_empty() => {
                        Some(parse_f64(cell(row, i), line, i, "carbon_price_override")?)
                    }
                    _ => None,
                };
                let mh = MarketHour {
                    hour: hour_val,
                    gross_demand_mw: gross,
                    must_take_mw: mt,
                    net_imports_mw: imp,
                    observed_price: obs_p,
                    price_cap: pcap,
                    demand_elasticity: eps,
                    fuel_price_multiplier: fmult,
                    carbon_price_override: carb,
                    firm_contracts_mw: None,
                };
                mh.validate(hours.len())?;
                hours.push(mh);
            }
            "" => {}
            other => {
                return Err(PowermktError::ParseError {
                    line,
                    column: c_type + 1,
                    message: format!("unknown unified CSV record_type `{other}`"),
                });
            }
        }
    }

    let mut keys: Vec<String> = raw_firms.keys().cloned().collect();
    if keys.iter().all(|k| k.parse::<usize>().is_ok()) {
        keys.sort_by_key(|k| k.parse::<usize>().unwrap_or(0));
    }
    let mut key_to_id = HashMap::with_capacity(keys.len());
    let mut firms = Vec::with_capacity(keys.len());
    for (idx, k) in keys.into_iter().enumerate() {
        key_to_id.insert(k.clone(), idx);
        if let Some(rf) = raw_firms.remove(&k) {
            firms.push(Firm {
                id: idx,
                name: rf.name,
                is_strategic: rf.is_strategic,
                forward_contract_mw: rf.forward_contract_mw,
            });
        }
    }
    let mut units = Vec::with_capacity(raw_units.len());
    for (fk, mut u) in raw_units {
        u.firm_id = *key_to_id.get(&fk).ok_or(PowermktError::UnknownReference {
            entity: "firm",
            id: fk,
        })?;
        units.push(u);
    }
    let fleet = Fleet { firms, units };
    fleet.validate()?;
    Ok((fleet, hours))
}

fn find_companion_hours_path(input_path: &Path) -> Option<PathBuf> {
    let parent = input_path.parent()?;
    let stem = input_path.file_stem()?.to_str()?;
    let candidates = [
        parent.join(format!("{stem}_hours.csv")),
        parent.join(format!("{}_hours.csv", stem.trim_end_matches("_fleet"))),
        parent.join("hours.csv"),
    ];
    candidates
        .into_iter()
        .find(|p| p.exists() && p != input_path)
}

fn find_companion_fleet_path(input_path: &Path) -> Option<PathBuf> {
    let parent = input_path.parent()?;
    let stem = input_path.file_stem()?.to_str()?;
    let candidates = [
        parent.join(format!("{stem}_fleet.csv")),
        parent.join(format!("{}_fleet.csv", stem.trim_end_matches("_hours"))),
        parent.join("fleet.csv"),
    ];
    candidates
        .into_iter()
        .find(|p| p.exists() && p != input_path)
}

fn find_companion_eia923_path(eia860_path: &Path) -> Option<PathBuf> {
    if let Some(parent) = eia860_path.parent() {
        let sib = parent.join("eia_form923_gen_fuel_real.csv");
        if sib.exists() {
            return Some(sib);
        }
    }
    if let Ok(real_dir) = env::var("REAL_DATA_DIR") {
        let cand = Path::new(&real_dir).join("eia_form923_gen_fuel_real.csv");
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

/// Smart loader for `--input <csv>` supporting unified, EIA-860, canonical fleet, and hours CSVs.
fn load_dataset_from_args(
    args: &[String],
    default_small_hours: usize,
) -> Result<LoadedDataset, PowermktError> {
    let explicit_fleet = find_flag_value(args, "--fleet");
    let explicit_hours = find_flag_value(args, "--hours");
    let explicit_eia860 = find_flag_value(args, "--eia860");
    let explicit_eia923 = find_flag_value(args, "--eia923");
    let explicit_input = find_flag_value(args, "--input");
    let req_num_hours = parse_opt_usize(args, "--num-hours")?;

    let (fleet, hours, input_schema, hours_source) = if let Some(input_str) = explicit_input {
        let input_path = Path::new(input_str);
        let raw = fs::read_to_string(input_path)
            .map_err(|e| PowermktError::from_io(format!("reading {}", input_path.display()), e))?;

        let first_two: Vec<&str> = raw.lines().take(2).collect();
        let line0 = first_two.first().copied().unwrap_or("");
        let line1 = first_two.get(1).copied().unwrap_or("");

        let is_eia860 = (line0.contains("Utility ID") && line0.contains("Plant Code"))
            || (line1.contains("Utility ID") && line1.contains("Plant Code"));

        if is_eia860 {
            let mut eia_cfg = EiaFleetBuildConfig::default();
            if let Some(st) = find_flag_value(args, "--state") {
                eia_cfg.state_filter = Some(st.to_string());
            }
            eia_cfg.max_units = parse_opt_usize(args, "--max-units")?;
            let p923 = explicit_eia923
                .map(PathBuf::from)
                .or_else(|| find_companion_eia923_path(input_path));
            let fleet = if let Some(p923_path) = p923 {
                build_fleet_from_eia_csvs(input_path, &p923_path, &eia_cfg)?
            } else {
                // Minimal inline header-only EIA-923 fallback via temp CSV in memory isn't needed;
                // require eia923 or parse via standard fleet loader error if missing.
                return Err(PowermktError::InvalidDomain {
                    message: "EIA Form 860 input detected; pass `--eia923 <PATH>` or place `eia_form923_gen_fuel_real.csv` alongside it".to_string(),
                });
            };
            let (hours, h_src) = if let Some(hp) = explicit_hours {
                (load_market_hours_csv(Path::new(hp))?, "csv_flag")
            } else if let Some(comp) = find_companion_hours_path(input_path) {
                (load_market_hours_csv(&comp)?, "csv_companion")
            } else {
                let nh = req_num_hours.unwrap_or(if fleet.units.len() >= 200 {
                    8_760
                } else {
                    default_small_hours
                });
                (
                    synthesize_calibrated_hours(&fleet, nh),
                    "calibrated_diurnal",
                )
            };
            (fleet, hours, "eia_860_923", h_src)
        } else {
            let header_table = parse_csv(
                line0,
                &CsvOptions {
                    delimiter: b',',
                    skip_leading_lines: 0,
                    has_header: true,
                    normalize_header_newlines: true,
                },
            )?;
            let is_unified = header_table
                .header_index_any(&["record_type", "row_type"])
                .is_some();
            let is_fleet = header_table
                .header_index_any(&["capacity_mw", "capacity"])
                .is_some()
                && header_table
                    .header_index_any(&["firm_id", "utility_id"])
                    .is_some();
            let is_hours = header_table
                .header_index_any(&["gross_demand_mw", "demand_mw", "load_mw"])
                .is_some()
                && header_table
                    .header_index_any(&["observed_price", "price", "lmp"])
                    .is_some();

            if is_unified {
                let (fleet, mut hours) = load_unified_csv(input_path)?;
                let h_src = if let Some(hp) = explicit_hours {
                    hours = load_market_hours_csv(Path::new(hp))?;
                    "csv_flag"
                } else if hours.is_empty() {
                    let nh = req_num_hours.unwrap_or(default_small_hours);
                    hours = synthesize_calibrated_hours(&fleet, nh);
                    "calibrated_diurnal"
                } else {
                    "unified_csv"
                };
                (fleet, hours, "unified_csv", h_src)
            } else if is_fleet {
                let fleet = load_fleet_csv(input_path)?;
                let (hours, h_src) = if let Some(hp) = explicit_hours {
                    (load_market_hours_csv(Path::new(hp))?, "csv_flag")
                } else if let Some(comp) = find_companion_hours_path(input_path) {
                    (load_market_hours_csv(&comp)?, "csv_companion")
                } else {
                    let nh = req_num_hours.unwrap_or(if fleet.units.len() >= 200 {
                        8_760
                    } else {
                        default_small_hours
                    });
                    (
                        synthesize_calibrated_hours(&fleet, nh),
                        "calibrated_diurnal",
                    )
                };
                (fleet, hours, "fleet_csv", h_src)
            } else if is_hours {
                let hours = load_market_hours_csv(input_path)?;
                let peak_load = hours
                    .iter()
                    .map(MarketHour::residual_demand_mw)
                    .fold(0.0_f64, f64::max)
                    .max(500.0);
                let fleet = if let Some(fp) = explicit_fleet {
                    load_fleet_csv(Path::new(fp))?
                } else if let Some(comp) = find_companion_fleet_path(input_path) {
                    load_fleet_csv(&comp)?
                } else {
                    build_synthetic_benchmark_fleet(peak_load * 1.15)
                };
                (fleet, hours, "hours_csv", "input_csv")
            } else {
                return Err(PowermktError::ParseError {
                    line: 1,
                    column: 1,
                    message: format!(
                        "unrecognized CSV schema in `{}` (expected unified `record_type`, canonical fleet, EIA Form 860, or market hours headers)",
                        input_path.display()
                    ),
                });
            }
        }
    } else if explicit_fleet.is_some() || explicit_eia860.is_some() {
        let fleet = load_cli_fleet(args)?;
        let (hours, h_src) = if let Some(hp) = explicit_hours {
            (load_market_hours_csv(Path::new(hp))?, "csv_flag")
        } else {
            let nh = req_num_hours.unwrap_or(if fleet.units.len() >= 200 {
                8_760
            } else {
                default_small_hours
            });
            (
                synthesize_calibrated_hours(&fleet, nh),
                "calibrated_diurnal",
            )
        };
        let schema = if explicit_eia860.is_some() {
            "eia_860_923"
        } else {
            "fleet_csv"
        };
        (fleet, hours, schema, h_src)
    } else {
        return Err(PowermktError::InvalidDomain {
            message:
                "provide `--input <CSV>` (or `--fleet <CSV>` / `--eia860 <CSV> --eia923 <CSV>`)"
                    .to_string(),
        });
    };

    let (default_a, default_b) = calibrate_cournot_demand(&fleet, &hours);
    let cournot_intercept = parse_opt_f64(args, "--demand-intercept")?.unwrap_or(default_a);
    let cournot_slope = parse_opt_f64(args, "--demand-slope")?.unwrap_or(default_b);

    Ok(LoadedDataset {
        fleet,
        hours,
        input_schema,
        hours_source,
        cournot_intercept,
        cournot_slope,
    })
}

fn load_cli_fleet(args: &[String]) -> Result<Fleet, PowermktError> {
    if let Some(fleet_path) = find_flag_value(args, "--fleet") {
        return load_fleet_csv(&PathBuf::from(fleet_path));
    }
    if let (Some(p860), Some(p923)) = (
        find_flag_value(args, "--eia860"),
        find_flag_value(args, "--eia923"),
    ) {
        let mut cfg = EiaFleetBuildConfig::default();
        if let Some(st) = find_flag_value(args, "--state") {
            cfg.state_filter = Some(st.to_string());
        }
        cfg.max_units = parse_opt_usize(args, "--max-units")?;
        return build_fleet_from_eia_csvs(&PathBuf::from(p860), &PathBuf::from(p923), &cfg);
    }
    Err(PowermktError::InvalidDomain {
        message: "provide either `--fleet <PATH>` or both `--eia860 <PATH>` and `--eia923 <PATH>`"
            .to_string(),
    })
}

fn bbw_summary_to_json(summary: &BbwSummary) -> JsonValue {
    let inf = &summary.inference;
    let mut entries = vec![
        (
            "num_hours".to_string(),
            JsonValue::Number(summary.num_hours as f64),
        ),
        (
            "total_residual_energy_mwh".to_string(),
            JsonValue::Number(summary.total_residual_energy_mwh),
        ),
        (
            "total_observed_expenditure".to_string(),
            JsonValue::Number(summary.total_observed_expenditure),
        ),
        (
            "total_production_cost".to_string(),
            JsonValue::Number(summary.total_production_cost),
        ),
        (
            "total_inframarginal_rent".to_string(),
            JsonValue::Number(summary.total_inframarginal_rent),
        ),
        (
            "total_scarcity_rent".to_string(),
            JsonValue::Number(summary.total_scarcity_rent),
        ),
        (
            "total_oligopoly_rent".to_string(),
            JsonValue::Number(summary.total_oligopoly_rent),
        ),
        (
            "weighted_observed_price".to_string(),
            JsonValue::Number(summary.weighted_observed_price),
        ),
        (
            "weighted_competitive_price".to_string(),
            JsonValue::Number(summary.weighted_competitive_price),
        ),
        (
            "weighted_lerner_index".to_string(),
            JsonValue::Number(summary.weighted_lerner_index),
        ),
        (
            "oligopoly_rent_mc_se".to_string(),
            JsonValue::Number(summary.oligopoly_rent_mc_se),
        ),
        (
            "decomposition_residual".to_string(),
            JsonValue::Number(summary.decomposition_residual),
        ),
        (
            "total_deadweight_loss".to_string(),
            summary
                .total_deadweight_loss
                .map_or(JsonValue::Null, JsonValue::Number),
        ),
        (
            "inference".to_string(),
            JsonValue::Object(vec![
                (
                    "mean_hourly_oligopoly_rent".to_string(),
                    JsonValue::Number(inf.mean_hourly_oligopoly_rent),
                ),
                (
                    "analytic_se_total_rent".to_string(),
                    JsonValue::Number(inf.analytic_se_total_rent),
                ),
                (
                    "hac_bandwidth".to_string(),
                    JsonValue::Number(inf.hac_bandwidth as f64),
                ),
                (
                    "hac_se_total_rent".to_string(),
                    JsonValue::Number(inf.hac_se_total_rent),
                ),
                (
                    "num_clusters".to_string(),
                    JsonValue::Number(inf.num_clusters as f64),
                ),
                (
                    "cluster_df".to_string(),
                    JsonValue::Number(inf.cluster_df as f64),
                ),
                (
                    "cluster_se_total_rent".to_string(),
                    JsonValue::Number(inf.cluster_se_total_rent),
                ),
                (
                    "lerner_analytic_se".to_string(),
                    JsonValue::Number(inf.lerner_analytic_se),
                ),
                (
                    "lerner_hac_se".to_string(),
                    JsonValue::Number(inf.lerner_hac_se),
                ),
                (
                    "lerner_cluster_se".to_string(),
                    JsonValue::Number(inf.lerner_cluster_se),
                ),
                ("hac_z_stat".to_string(), JsonValue::Number(inf.hac_z_stat)),
                (
                    "hac_p_value".to_string(),
                    JsonValue::Number(inf.hac_p_value),
                ),
                (
                    "cluster_t_stat".to_string(),
                    JsonValue::Number(inf.cluster_t_stat),
                ),
                (
                    "cluster_p_value".to_string(),
                    JsonValue::Number(inf.cluster_p_value),
                ),
                (
                    "sign_permutation_p_value".to_string(),
                    JsonValue::Number(inf.sign_permutation_p_value),
                ),
            ]),
        ),
    ];

    if let Some(ref bs) = summary.bootstrap {
        entries.push((
            "bootstrap".to_string(),
            JsonValue::Object(vec![
                (
                    "replications".to_string(),
                    JsonValue::Number(bs.replications as f64),
                ),
                (
                    "block_hours".to_string(),
                    JsonValue::Number(bs.block_hours as f64),
                ),
                (
                    "confidence_level".to_string(),
                    JsonValue::Number(bs.confidence_level),
                ),
                (
                    "oligopoly_rent_se".to_string(),
                    JsonValue::Number(bs.oligopoly_rent_se),
                ),
                (
                    "oligopoly_rent_ci_low".to_string(),
                    JsonValue::Number(bs.oligopoly_rent_ci_low),
                ),
                (
                    "oligopoly_rent_ci_high".to_string(),
                    JsonValue::Number(bs.oligopoly_rent_ci_high),
                ),
                (
                    "lerner_index_se".to_string(),
                    JsonValue::Number(bs.lerner_index_se),
                ),
                (
                    "lerner_index_ci_low".to_string(),
                    JsonValue::Number(bs.lerner_index_ci_low),
                ),
                (
                    "lerner_index_ci_high".to_string(),
                    JsonValue::Number(bs.lerner_index_ci_high),
                ),
                (
                    "competitive_price_se".to_string(),
                    JsonValue::Number(bs.competitive_price_se),
                ),
            ]),
        ));
    }

    JsonValue::Object(entries)
}

fn pivotal_summary_to_json(summary: &MarketScreenSummary) -> JsonValue {
    let diag = &summary.diagnostics;
    let opt_num = |v: Option<f64>| v.map_or(JsonValue::Null, JsonValue::Number);

    let quantiles_json = match &summary.market_rsi_quantiles {
        Some(q) => JsonValue::Object(vec![
            ("p01".to_string(), JsonValue::Number(q.p01)),
            ("p05".to_string(), JsonValue::Number(q.p05)),
            ("p10".to_string(), JsonValue::Number(q.p10)),
            ("p25".to_string(), JsonValue::Number(q.p25)),
            ("p50".to_string(), JsonValue::Number(q.p50)),
            ("p75".to_string(), JsonValue::Number(q.p75)),
            ("p90".to_string(), JsonValue::Number(q.p90)),
            ("p95".to_string(), JsonValue::Number(q.p95)),
            ("p99".to_string(), JsonValue::Number(q.p99)),
        ]),
        None => JsonValue::Null,
    };

    JsonValue::Object(vec![
        (
            "total_hours".to_string(),
            JsonValue::Number(summary.total_hours as f64),
        ),
        (
            "positive_demand_hours".to_string(),
            JsonValue::Number(summary.positive_demand_hours as f64),
        ),
        (
            "non_positive_demand_hours".to_string(),
            JsonValue::Number(summary.non_positive_demand_hours as f64),
        ),
        (
            "mean_market_rsi".to_string(),
            opt_num(summary.mean_market_rsi),
        ),
        (
            "std_market_rsi".to_string(),
            opt_num(summary.std_market_rsi),
        ),
        (
            "load_weighted_market_rsi".to_string(),
            opt_num(summary.load_weighted_market_rsi),
        ),
        (
            "min_market_rsi".to_string(),
            opt_num(summary.min_market_rsi),
        ),
        ("market_rsi_quantiles".to_string(), quantiles_json),
        (
            "share_hours_rsi_below_1".to_string(),
            JsonValue::Number(summary.share_hours_rsi_below_1),
        ),
        (
            "share_hours_rsi_below_warning".to_string(),
            JsonValue::Number(summary.share_hours_rsi_below_warning),
        ),
        (
            "share_hours_net_rsi_below_1".to_string(),
            JsonValue::Number(summary.share_hours_net_rsi_below_1),
        ),
        (
            "share_hours_joint_k_pivotal".to_string(),
            JsonValue::Number(summary.share_hours_joint_k_pivotal),
        ),
        (
            "capacity_hhi".to_string(),
            JsonValue::Number(summary.capacity_hhi),
        ),
        (
            "mean_net_capacity_hhi".to_string(),
            JsonValue::Number(summary.mean_net_capacity_hhi),
        ),
        (
            "diagnostics".to_string(),
            JsonValue::Object(vec![
                (
                    "sheffrin_rsi_slope".to_string(),
                    opt_num(diag.sheffrin_rsi_slope),
                ),
                (
                    "sheffrin_rsi_hc1_se".to_string(),
                    opt_num(diag.sheffrin_rsi_hc1_se),
                ),
                (
                    "sheffrin_rsi_hac_se".to_string(),
                    opt_num(diag.sheffrin_rsi_hac_se),
                ),
                (
                    "sheffrin_rsi_cluster_se".to_string(),
                    opt_num(diag.sheffrin_rsi_cluster_se),
                ),
                (
                    "sheffrin_rsi_hac_p_value".to_string(),
                    opt_num(diag.sheffrin_rsi_hac_p_value),
                ),
                (
                    "sheffrin_r_squared".to_string(),
                    opt_num(diag.sheffrin_r_squared),
                ),
                (
                    "mean_price_tight_hours".to_string(),
                    opt_num(diag.mean_price_tight_hours),
                ),
                (
                    "mean_price_unconstrained_hours".to_string(),
                    opt_num(diag.mean_price_unconstrained_hours),
                ),
                (
                    "tight_price_premium".to_string(),
                    opt_num(diag.tight_price_premium),
                ),
                ("welch_t_stat".to_string(), opt_num(diag.welch_t_stat)),
                ("welch_p_value".to_string(), opt_num(diag.welch_p_value)),
                (
                    "permutation_p_value".to_string(),
                    opt_num(diag.permutation_p_value),
                ),
            ]),
        ),
    ])
}

fn cournot_solution_to_json(sol: &CournotSolution) -> JsonValue {
    JsonValue::Object(vec![
        ("hub_price".to_string(), JsonValue::Number(sol.hub_price)),
        (
            "load_weighted_price".to_string(),
            JsonValue::Number(sol.load_weighted_price),
        ),
        (
            "total_quantity_mw".to_string(),
            JsonValue::Number(sol.total_quantity_mw),
        ),
        (
            "total_production_cost".to_string(),
            JsonValue::Number(sol.total_production_cost),
        ),
        (
            "total_consumer_surplus".to_string(),
            JsonValue::Number(sol.total_consumer_surplus),
        ),
        (
            "total_producer_surplus".to_string(),
            JsonValue::Number(sol.total_producer_surplus),
        ),
        (
            "total_congestion_rent".to_string(),
            JsonValue::Number(sol.total_congestion_rent),
        ),
        (
            "total_welfare".to_string(),
            JsonValue::Number(sol.total_welfare),
        ),
        ("output_hhi".to_string(), JsonValue::Number(sol.output_hhi)),
        (
            "weighted_lerner_index".to_string(),
            JsonValue::Number(sol.weighted_lerner_index),
        ),
        (
            "kkt_residual".to_string(),
            JsonValue::Number(sol.kkt_residual),
        ),
        (
            "iterations".to_string(),
            JsonValue::Number(sol.iterations as f64),
        ),
        ("converged".to_string(), JsonValue::Bool(sol.converged)),
    ])
}

struct FullPipelineRun {
    bbw: BbwSummary,
    pivotal: MarketScreenSummary,
    cournot: CournotSolution,
    sfe_linear: SfeSolution,
    sfe_ode: SfeSolution,
    bbw_ms: f64,
    pivotal_ms: f64,
    cournot_ms: f64,
    sfe_ms: f64,
    compute_ms: f64,
}

struct PipelineOptions {
    num_threads: usize,
    draws: usize,
    seed: u64,
    bootstrap_reps: usize,
    block_hours: usize,
    price_cap: f64,
    elasticity: Option<f64>,
}

fn run_full_pipeline(
    ds: &LoadedDataset,
    opts: &PipelineOptions,
) -> Result<FullPipelineRun, PowermktError> {
    let t_all = Instant::now();

    // 1. BBW (2002) Competitive Benchmark & Markup Decomposition
    let t_bbw = Instant::now();
    let outage_mode = if opts.draws == 0 {
        OutageMode::DeterministicDerated
    } else {
        OutageMode::MonteCarloOutages {
            num_draws: opts.draws,
            seed: opts.seed,
        }
    };
    let bbw_cfg = BbwConfig {
        outage_mode,
        tie_convention: StackTieConvention::LeftLimit,
        default_price_cap: opts.price_cap,
        demand_elasticity: opts.elasticity,
        bootstrap_replications: opts.bootstrap_reps,
        bootstrap_block_hours: opts.block_hours,
        bootstrap_seed: opts.seed.wrapping_add(1),
        confidence_level: 0.95,
        num_threads: opts.num_threads,
    };
    let bbw = BbwEstimator::new(bbw_cfg)?.estimate(&ds.fleet, &ds.hours)?;
    let bbw_ms = t_bbw.elapsed().as_secs_f64() * 1_000.0;

    // 2. Pivotal Supplier Index (PSI) & Residual Supply Index (RSI)
    let t_piv = Instant::now();
    let piv_cfg = PivotalConfig {
        capacity_basis: CapacityBasis::EforDerated,
        default_demand_elasticity: opts.elasticity.filter(|&e| e < 0.0).or(Some(-0.2)),
        num_threads: opts.num_threads,
        ..PivotalConfig::default()
    };
    let pivotal = PivotalAnalyzer::new(piv_cfg)?.analyze(&ds.fleet, &ds.hours)?;
    let pivotal_ms = t_piv.elapsed().as_secs_f64() * 1_000.0;

    // 3. Cournot-Nash Oligopoly Equilibrium (uniform IBR across fleet sizes for fair cross-engine benchmarks)
    let t_crn = Instant::now();
    let crn_net =
        TransmissionNetwork::single_node("MarketHub", ds.cournot_intercept, ds.cournot_slope);
    let crn_cfg = CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::IterativeBestResponse,
        tolerance: 1e-9,
        max_iterations: 4_000,
        damping: 0.35,
        exogenous_fringe_mw: 0.0,
    };
    let cournot = CournotSolver::new(crn_cfg)?.solve(&ds.fleet, &crn_net)?;
    let cournot_ms = t_crn.elapsed().as_secs_f64() * 1_000.0;

    // 4. Asymmetric Supply Function Equilibrium (SFE) Linear + RK45(4) ODE
    let t_sfe = Instant::now();
    let sfe_firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "BaseGen".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "MidGen".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.05,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 2,
            name: "PeakGen".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.10,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
    ];
    let sfe_demand = SfeDemandSpec {
        demand_intercept: 2_000.0,
        demand_slope: 8.0,
        fringe_slope: 0.0,
        fringe_intercept: 0.0,
        theta_min: 0.0,
        theta_max: 1_500.0,
    };
    let sfe_solver = SfeSolver::new(SfeConfig::default())?;
    let sfe_linear = sfe_solver.solve(
        &sfe_firms,
        &sfe_demand,
        &SfeBoundaryCondition::LinearAsymmetric {
            price_min: 30.0,
            price_max: 80.0,
            num_grid_points: 21,
        },
    )?;
    let init_q: Vec<f64> = sfe_linear
        .linear_slopes
        .as_ref()
        .map(|bs| bs.iter().map(|&b| b * 10.0).collect())
        .unwrap_or_else(|| vec![0.0; 3]);
    let sfe_ode = sfe_solver.solve(
        &sfe_firms,
        &sfe_demand,
        &SfeBoundaryCondition::InitialValue {
            price_start: 30.0,
            price_end: 80.0,
            initial_quantities: init_q,
        },
    )?;
    let _sfe_cleared = sfe_solver.clear_at_shock(&sfe_linear, &sfe_firms, &sfe_demand, 400.0)?;
    let sfe_ms = t_sfe.elapsed().as_secs_f64() * 1_000.0;
    let compute_ms = t_all.elapsed().as_secs_f64() * 1_000.0;

    Ok(FullPipelineRun {
        bbw,
        pivotal,
        cournot,
        sfe_linear,
        sfe_ode,
        bbw_ms,
        pivotal_ms,
        cournot_ms,
        sfe_ms,
        compute_ms,
    })
}

fn run_estimate(args: &[String]) -> Result<(), PowermktError> {
    let t_total = Instant::now();
    let t_io = Instant::now();
    let ds = load_dataset_from_args(args, 168)?;
    let io_ms = t_io.elapsed().as_secs_f64() * 1_000.0;

    let req_threads = parse_opt_usize(args, "--threads")?.unwrap_or(0);
    let eff_threads = resolve_effective_threads(req_threads);
    let draws = parse_opt_usize(args, "--draws")?.unwrap_or(100);
    let seed = parse_opt_u64(args, "--seed")?.unwrap_or(20_021_201);
    let bootstrap_reps = parse_opt_usize(args, "--bootstrap")?.unwrap_or(200);
    let block_hours = parse_opt_usize(args, "--block-hours")?.unwrap_or(24);
    let price_cap = parse_opt_f64(args, "--price-cap")?.unwrap_or(1_000.0);
    let elasticity = parse_opt_f64(args, "--elasticity")?;
    let output_path = find_flag_value(args, "--output");

    let opts = PipelineOptions {
        num_threads: req_threads,
        draws,
        seed,
        bootstrap_reps,
        block_hours,
        price_cap,
        elasticity,
    };
    let run = run_full_pipeline(&ds, &opts)?;
    let total_elapsed_ms = t_total.elapsed().as_secs_f64() * 1_000.0;

    let sfe_slopes: Vec<JsonValue> = run
        .sfe_linear
        .linear_slopes
        .clone()
        .unwrap_or_default()
        .into_iter()
        .map(JsonValue::Number)
        .collect();

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("estimate".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "input_schema".to_string(),
            JsonValue::String(ds.input_schema.to_string()),
        ),
        (
            "hours_source".to_string(),
            JsonValue::String(ds.hours_source.to_string()),
        ),
        ("threads".to_string(), JsonValue::Number(eff_threads as f64)),
        (
            "num_units".to_string(),
            JsonValue::Number(ds.fleet.units.len() as f64),
        ),
        (
            "num_firms".to_string(),
            JsonValue::Number(ds.fleet.firms.len() as f64),
        ),
        (
            "num_hours".to_string(),
            JsonValue::Number(ds.hours.len() as f64),
        ),
        (
            "elapsed_ms".to_string(),
            JsonValue::Number(total_elapsed_ms),
        ),
        ("io_ms".to_string(), JsonValue::Number(io_ms)),
        ("compute_ms".to_string(), JsonValue::Number(run.compute_ms)),
        (
            "component_ms".to_string(),
            JsonValue::Object(vec![
                ("bbw".to_string(), JsonValue::Number(run.bbw_ms)),
                ("pivotal".to_string(), JsonValue::Number(run.pivotal_ms)),
                ("cournot".to_string(), JsonValue::Number(run.cournot_ms)),
                ("sfe".to_string(), JsonValue::Number(run.sfe_ms)),
            ]),
        ),
        ("bbw".to_string(), bbw_summary_to_json(&run.bbw)),
        ("pivotal".to_string(), pivotal_summary_to_json(&run.pivotal)),
        (
            "cournot".to_string(),
            cournot_solution_to_json(&run.cournot),
        ),
        (
            "sfe".to_string(),
            JsonValue::Object(vec![
                ("linear_slopes".to_string(), JsonValue::Array(sfe_slopes)),
                (
                    "linear_max_foc_residual".to_string(),
                    JsonValue::Number(run.sfe_linear.max_foc_residual),
                ),
                (
                    "ode_accepted_steps".to_string(),
                    JsonValue::Number(run.sfe_ode.accepted_steps as f64),
                ),
                (
                    "ode_max_foc_residual".to_string(),
                    JsonValue::Number(run.sfe_ode.max_foc_residual),
                ),
                (
                    "ode_is_monotone".to_string(),
                    JsonValue::Bool(run.sfe_ode.is_monotone),
                ),
            ]),
        ),
    ]);

    emit_json(&doc, output_path)
}

fn run_parity(args: &[String]) -> Result<(), PowermktError> {
    let t0 = Instant::now();
    let ds = load_dataset_from_args(args, 168)?;
    let req_threads = parse_opt_usize(args, "--threads")?.unwrap_or(0);
    let price_cap = parse_opt_f64(args, "--price-cap")?.unwrap_or(1_000.0);
    let elasticity = parse_opt_f64(args, "--elasticity")?.unwrap_or(-0.2);
    let output_path = find_flag_value(args, "--output");

    // 1. Exact deterministic BBW (Full Capacity & EFOR-Derated) with elastic DWL
    let bbw_full = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicFullCapacity,
        tie_convention: StackTieConvention::LeftLimit,
        default_price_cap: price_cap,
        demand_elasticity: Some(elasticity),
        bootstrap_replications: 0,
        bootstrap_block_hours: 24,
        bootstrap_seed: 20_021_202,
        confidence_level: 0.95,
        num_threads: req_threads,
    })?
    .estimate(&ds.fleet, &ds.hours)?;

    let bbw_derated = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        tie_convention: StackTieConvention::LeftLimit,
        default_price_cap: price_cap,
        demand_elasticity: Some(elasticity),
        bootstrap_replications: 0,
        bootstrap_block_hours: 24,
        bootstrap_seed: 20_021_202,
        confidence_level: 0.95,
        num_threads: req_threads,
    })?
    .estimate(&ds.fleet, &ds.hours)?;

    // 2. Exact Pivotal / RSI / HHI / BMS screens (Full & EFOR-Derated)
    let piv_full = PivotalAnalyzer::new(PivotalConfig {
        capacity_basis: CapacityBasis::FullCapacity,
        default_demand_elasticity: Some(elasticity),
        num_threads: req_threads,
        ..PivotalConfig::default()
    })?
    .analyze(&ds.fleet, &ds.hours)?;

    let piv_derated = PivotalAnalyzer::new(PivotalConfig {
        capacity_basis: CapacityBasis::EforDerated,
        default_demand_elasticity: Some(elasticity),
        num_threads: req_threads,
        ..PivotalConfig::default()
    })?
    .analyze(&ds.fleet, &ds.hours)?;

    // 3. Exact Single-Node Cournot-Nash (IBR + Lemke cross-check when units <= 120)
    let crn_net =
        TransmissionNetwork::single_node("ParityHub", ds.cournot_intercept, ds.cournot_slope);
    let crn_ibr = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::IterativeBestResponse,
        tolerance: 1e-11,
        max_iterations: 10_000,
        damping: 0.35,
        exogenous_fringe_mw: 0.0,
    })?
    .solve(&ds.fleet, &crn_net)?;

    let (
        crn_primary,
        lemke_ibr_price_diff,
        lemke_ibr_max_firm_qty_diff,
        lemke_ibr_max_unit_qty_diff,
    ) = if ds.fleet.units.len() <= 120 {
        let crn_lemke = CournotSolver::new(CournotConfig {
            model: CournotModel::SingleNode,
            method: CournotSolverMethod::LcpLemke,
            tolerance: 1e-11,
            max_iterations: 20_000,
            damping: 1.0,
            exogenous_fringe_mw: 0.0,
        })?
        .solve(&ds.fleet, &crn_net)?;
        let p_diff = (crn_lemke.hub_price - crn_ibr.hub_price).abs();
        let fq_diff = crn_lemke
            .firms
            .iter()
            .zip(&crn_ibr.firms)
            .map(|(a, b)| (a.total_quantity_mw - b.total_quantity_mw).abs())
            .fold(0.0_f64, f64::max);
        let uq_diff = crn_lemke
            .unit_quantities_mw
            .iter()
            .zip(&crn_ibr.unit_quantities_mw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        (crn_lemke, Some(p_diff), Some(fq_diff), Some(uq_diff))
    } else {
        (crn_ibr, None, None, None)
    };

    // 4. Exact 3-bus congested DC-OPF / POOLCO / Bilateral network parity check
    let (poolco_3bus, dcopf_3bus, bilateral_3bus, ptdf_0_1) = solve_canonical_3bus_parity()?;

    // 5. Exact Asymmetric SFE Linear vs RK45(4) ODE + Shock Clearing
    let sfe_firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "F1".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "F2".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.05,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 2,
            name: "F3".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.10,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
    ];
    let sfe_demand = SfeDemandSpec {
        demand_intercept: 2_000.0,
        demand_slope: 8.0,
        fringe_slope: 0.0,
        fringe_intercept: 0.0,
        theta_min: 0.0,
        theta_max: 1_500.0,
    };
    let sfe_solver = SfeSolver::new(SfeConfig::default())?;
    let sfe_linear = sfe_solver.solve(
        &sfe_firms,
        &sfe_demand,
        &SfeBoundaryCondition::LinearAsymmetric {
            price_min: 30.0,
            price_max: 80.0,
            num_grid_points: 11,
        },
    )?;
    let betas = sfe_linear.linear_slopes.clone().unwrap_or_default();
    let q_at_30: Vec<f64> = betas.iter().map(|&b| b * 10.0).collect();
    let sfe_ode = sfe_solver.solve(
        &sfe_firms,
        &sfe_demand,
        &SfeBoundaryCondition::InitialValue {
            price_start: 30.0,
            price_end: 80.0,
            initial_quantities: q_at_30,
        },
    )?;
    let ode_end = sfe_ode.grid.last();
    let mut max_ode_linear_err = 0.0_f64;
    let mut ode_end_q = Vec::new();
    let mut ode_end_slopes = Vec::new();
    if let Some(gp) = ode_end {
        for (i, &b) in betas.iter().enumerate() {
            let exact_q = b * 60.0;
            max_ode_linear_err = max_ode_linear_err
                .max((gp.quantities[i] - exact_q).abs())
                .max((gp.slopes[i] - b).abs());
            ode_end_q.push(JsonValue::Number(gp.quantities[i]));
            ode_end_slopes.push(JsonValue::Number(gp.slopes[i]));
        }
    }
    let cleared = sfe_solver.clear_at_shock(&sfe_linear, &sfe_firms, &sfe_demand, 400.0)?;

    // Include exact hourly vectors when horizon <= 250 hours for elementwise parity checks
    let hourly_comp_prices_full: Vec<JsonValue> = bbw_full
        .hourly
        .iter()
        .take(250)
        .map(|h| JsonValue::Number(h.competitive_price))
        .collect();
    let hourly_rsi_full: Vec<JsonValue> = piv_full
        .hourly
        .iter()
        .take(250)
        .map(|h| h.market_rsi.map_or(JsonValue::Null, JsonValue::Number))
        .collect();
    let firm_cournot_q: Vec<JsonValue> = crn_primary
        .firms
        .iter()
        .map(|f| JsonValue::Number(f.total_quantity_mw))
        .collect();
    let firm_cournot_profits: Vec<JsonValue> = crn_primary
        .firms
        .iter()
        .map(|f| JsonValue::Number(f.profit))
        .collect();
    let firm_pivotal_hours: Vec<JsonValue> = piv_full
        .firms
        .iter()
        .map(|f| JsonValue::Number(f.pivotal_hours as f64))
        .collect();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("parity".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "input_schema".to_string(),
            JsonValue::String(ds.input_schema.to_string()),
        ),
        (
            "hours_source".to_string(),
            JsonValue::String(ds.hours_source.to_string()),
        ),
        (
            "num_units".to_string(),
            JsonValue::Number(ds.fleet.units.len() as f64),
        ),
        (
            "num_firms".to_string(),
            JsonValue::Number(ds.fleet.firms.len() as f64),
        ),
        (
            "num_hours".to_string(),
            JsonValue::Number(ds.hours.len() as f64),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        (
            "demand_calibration".to_string(),
            JsonValue::Object(vec![
                (
                    "cournot_intercept".to_string(),
                    JsonValue::Number(ds.cournot_intercept),
                ),
                (
                    "cournot_slope".to_string(),
                    JsonValue::Number(ds.cournot_slope),
                ),
                ("elasticity".to_string(), JsonValue::Number(elasticity)),
                ("price_cap".to_string(), JsonValue::Number(price_cap)),
            ]),
        ),
        (
            "bbw_full_capacity".to_string(),
            bbw_summary_to_json(&bbw_full),
        ),
        (
            "bbw_efor_derated".to_string(),
            bbw_summary_to_json(&bbw_derated),
        ),
        (
            "hourly_competitive_prices_full".to_string(),
            JsonValue::Array(hourly_comp_prices_full),
        ),
        (
            "pivotal_full_capacity".to_string(),
            pivotal_summary_to_json(&piv_full),
        ),
        (
            "pivotal_efor_derated".to_string(),
            pivotal_summary_to_json(&piv_derated),
        ),
        (
            "hourly_market_rsi_full".to_string(),
            JsonValue::Array(hourly_rsi_full),
        ),
        (
            "firm_pivotal_hours_full".to_string(),
            JsonValue::Array(firm_pivotal_hours),
        ),
        (
            "cournot_single_node".to_string(),
            cournot_solution_to_json(&crn_primary),
        ),
        (
            "cournot_firm_quantities_mw".to_string(),
            JsonValue::Array(firm_cournot_q),
        ),
        (
            "cournot_firm_profits".to_string(),
            JsonValue::Array(firm_cournot_profits),
        ),
        (
            "cournot_lemke_ibr_price_diff".to_string(),
            lemke_ibr_price_diff.map_or(JsonValue::Null, JsonValue::Number),
        ),
        (
            "cournot_lemke_ibr_max_firm_qty_diff".to_string(),
            lemke_ibr_max_firm_qty_diff.map_or(JsonValue::Null, JsonValue::Number),
        ),
        (
            "cournot_lemke_ibr_max_unit_qty_diff".to_string(),
            lemke_ibr_max_unit_qty_diff.map_or(JsonValue::Null, JsonValue::Number),
        ),
        (
            "network_3bus_parity".to_string(),
            JsonValue::Object(vec![
                ("ptdf_line0_bus1".to_string(), JsonValue::Number(ptdf_0_1)),
                ("poolco".to_string(), cournot_solution_to_json(&poolco_3bus)),
                (
                    "competitive_dcopf".to_string(),
                    cournot_solution_to_json(&dcopf_3bus),
                ),
                (
                    "bilateral".to_string(),
                    cournot_solution_to_json(&bilateral_3bus),
                ),
            ]),
        ),
        (
            "sfe_parity".to_string(),
            JsonValue::Object(vec![
                (
                    "linear_slopes".to_string(),
                    JsonValue::Array(betas.into_iter().map(JsonValue::Number).collect()),
                ),
                (
                    "linear_max_foc_residual".to_string(),
                    JsonValue::Number(sfe_linear.max_foc_residual),
                ),
                (
                    "ode_terminal_quantities".to_string(),
                    JsonValue::Array(ode_end_q),
                ),
                (
                    "ode_terminal_slopes".to_string(),
                    JsonValue::Array(ode_end_slopes),
                ),
                (
                    "ode_max_foc_residual".to_string(),
                    JsonValue::Number(sfe_ode.max_foc_residual),
                ),
                (
                    "max_ode_linear_error".to_string(),
                    JsonValue::Number(max_ode_linear_err),
                ),
                (
                    "shock_400_clearing_price".to_string(),
                    JsonValue::Number(cleared.clearing_price),
                ),
                (
                    "shock_400_total_quantity_mw".to_string(),
                    JsonValue::Number(cleared.total_quantity_mw),
                ),
                (
                    "shock_400_weighted_lerner".to_string(),
                    JsonValue::Number(cleared.weighted_lerner_index),
                ),
            ]),
        ),
    ]);

    emit_json(&doc, output_path)
}

fn solve_canonical_3bus_parity(
) -> Result<(CournotSolution, CournotSolution, CournotSolution, f64), PowermktError> {
    let net_tri = TransmissionNetwork {
        nodes: vec![
            NetworkNode {
                id: 0,
                name: "WestHub".to_string(),
                demand_intercept: 100.0,
                demand_slope: 0.5,
            },
            NetworkNode {
                id: 1,
                name: "EastLoad".to_string(),
                demand_intercept: 140.0,
                demand_slope: 0.5,
            },
            NetworkNode {
                id: 2,
                name: "NorthLoad".to_string(),
                demand_intercept: 120.0,
                demand_slope: 0.5,
            },
        ],
        lines: vec![
            TransmissionLine {
                id: "L01".to_string(),
                from_node: 0,
                to_node: 1,
                reactance: 0.1,
                flow_limit_mw: 15.0,
            },
            TransmissionLine {
                id: "L12".to_string(),
                from_node: 1,
                to_node: 2,
                reactance: 0.1,
                flow_limit_mw: 50.0,
            },
            TransmissionLine {
                id: "L02".to_string(),
                from_node: 0,
                to_node: 2,
                reactance: 0.1,
                flow_limit_mw: 50.0,
            },
        ],
        slack_node: 0,
    };
    let ptdf = net_tri.compute_ptdf()?;
    let ptdf_0_1 = ptdf.get(0, 1)?;

    let mk_unit = |id: &str, firm_id: usize, node_id: usize, cap: f64, c1: f64| GeneratorUnit {
        id: id.to_string(),
        firm_id,
        node_id,
        capacity_mw: cap,
        min_load_mw: 0.0,
        heat_rate_mmbtu_per_mwh: 1.0,
        fuel_price_per_mmbtu: c1,
        variable_om_per_mwh: 0.0,
        emission_rate_ton_per_mwh: 0.0,
        emission_price_per_ton: 0.0,
        marginal_cost_slope: 0.05,
        efor: 0.0,
        is_must_take: false,
        fuel_type: FuelType::NaturalGas,
        prime_mover: PrimeMover::CombinedCycle,
    };
    let fleet_tri = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "CheapWest".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "EastGen".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            mk_unit("w1", 0, 0, 200.0, 15.0),
            mk_unit("e1", 1, 1, 200.0, 35.0),
            mk_unit("n1", 1, 2, 150.0, 30.0),
        ],
    };

    let poolco = CournotSolver::new(CournotConfig {
        model: CournotModel::PoolcoArbitrage,
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })?
    .solve(&fleet_tri, &net_tri)?;

    let dcopf = CournotSolver::new(CournotConfig {
        model: CournotModel::CompetitiveDcOpf,
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })?
    .solve(&fleet_tri, &net_tri)?;

    let bilateral = CournotSolver::new(CournotConfig {
        model: CournotModel::BilateralNoArbitrage,
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })?
    .solve(&fleet_tri, &net_tri)?;

    Ok((poolco, dcopf, bilateral, ptdf_0_1))
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let m = s.len();
    if m % 2 == 1 {
        s[m / 2]
    } else {
        0.5 * (s[m / 2 - 1] + s[m / 2])
    }
}

fn run_bench(args: &[String]) -> Result<(), PowermktError> {
    let runs = parse_opt_usize(args, "--runs")?.unwrap_or(3).max(1);
    let req_threads = parse_opt_usize(args, "--threads")?.unwrap_or(0);
    let eff_threads = resolve_effective_threads(req_threads);
    let draws = parse_opt_usize(args, "--draws")?.unwrap_or(100);
    let seed = parse_opt_u64(args, "--seed")?.unwrap_or(20_021_201);
    let bootstrap_reps = parse_opt_usize(args, "--bootstrap")?.unwrap_or(200);
    let block_hours = parse_opt_usize(args, "--block-hours")?.unwrap_or(24);
    let price_cap = parse_opt_f64(args, "--price-cap")?.unwrap_or(1_000.0);
    let elasticity = parse_opt_f64(args, "--elasticity")?;
    let output_path = find_flag_value(args, "--output");

    // 1. Cold end-to-end run (CSV I/O + full pipeline)
    let t_cold = Instant::now();
    let t_io = Instant::now();
    let ds = load_dataset_from_args(args, 168)?;
    let io_ms = t_io.elapsed().as_secs_f64() * 1_000.0;

    let opts = PipelineOptions {
        num_threads: req_threads,
        draws,
        seed,
        bootstrap_reps,
        block_hours,
        price_cap,
        elasticity,
    };
    let cold_run = run_full_pipeline(&ds, &opts)?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1_000.0;

    // 2. Warm repeated compute runs
    let mut warm_ms = Vec::with_capacity(runs);
    let mut bbw_ms_runs = Vec::with_capacity(runs);
    let mut piv_ms_runs = Vec::with_capacity(runs);
    let mut crn_ms_runs = Vec::with_capacity(runs);
    let mut sfe_ms_runs = Vec::with_capacity(runs);
    let mut last_run = cold_run;

    for _ in 0..runs {
        let r = run_full_pipeline(&ds, &opts)?;
        warm_ms.push(r.compute_ms);
        bbw_ms_runs.push(r.bbw_ms);
        piv_ms_runs.push(r.pivotal_ms);
        crn_ms_runs.push(r.cournot_ms);
        sfe_ms_runs.push(r.sfe_ms);
        last_run = r;
    }

    let med_ms = median_f64(&warm_ms);
    let min_ms = warm_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean_ms = warm_ms.iter().sum::<f64>() / (warm_ms.len() as f64);

    // 3. Measure 1-thread vs N-thread scaling on the exact same dataset and options.
    let threads_1_ms = if eff_threads == 1 {
        med_ms
    } else {
        let opts_1t = PipelineOptions {
            num_threads: 1,
            draws,
            seed,
            bootstrap_reps,
            block_hours,
            price_cap,
            elasticity,
        };
        let mut t1_runs = Vec::with_capacity(runs);
        for _ in 0..runs {
            let r = run_full_pipeline(&ds, &opts_1t)?;
            t1_runs.push(r.compute_ms);
        }
        median_f64(&t1_runs)
    };
    let scaling_speedup = if med_ms > 0.0 {
        threads_1_ms / med_ms
    } else {
        0.0
    };
    let mut threads_scaling_entries = vec![("1".to_string(), JsonValue::Number(threads_1_ms))];
    if eff_threads > 1 {
        threads_scaling_entries.push((eff_threads.to_string(), JsonValue::Number(med_ms)));
    }
    threads_scaling_entries.push((
        "threads_n".to_string(),
        JsonValue::Number(eff_threads as f64),
    ));
    threads_scaling_entries.push((
        "speedup_vs_1t".to_string(),
        JsonValue::Number(scaling_speedup),
    ));

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("bench".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "input_schema".to_string(),
            JsonValue::String(ds.input_schema.to_string()),
        ),
        (
            "hours_source".to_string(),
            JsonValue::String(ds.hours_source.to_string()),
        ),
        ("runs".to_string(), JsonValue::Number(runs as f64)),
        ("threads".to_string(), JsonValue::Number(eff_threads as f64)),
        ("draws".to_string(), JsonValue::Number(draws as f64)),
        (
            "bootstrap_replications".to_string(),
            JsonValue::Number(bootstrap_reps as f64),
        ),
        (
            "num_units".to_string(),
            JsonValue::Number(ds.fleet.units.len() as f64),
        ),
        (
            "num_firms".to_string(),
            JsonValue::Number(ds.fleet.firms.len() as f64),
        ),
        (
            "num_hours".to_string(),
            JsonValue::Number(ds.hours.len() as f64),
        ),
        ("io_ms".to_string(), JsonValue::Number(io_ms)),
        ("cold_ms".to_string(), JsonValue::Number(cold_ms)),
        ("median_ms".to_string(), JsonValue::Number(med_ms)),
        ("scale_ms_median".to_string(), JsonValue::Number(med_ms)),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(threads_scaling_entries),
        ),
        ("mean_ms".to_string(), JsonValue::Number(mean_ms)),
        ("min_ms".to_string(), JsonValue::Number(min_ms)),
        ("max_ms".to_string(), JsonValue::Number(max_ms)),
        (
            "warm_runs_ms".to_string(),
            JsonValue::Array(warm_ms.into_iter().map(JsonValue::Number).collect()),
        ),
        (
            "median_component_ms".to_string(),
            JsonValue::Object(vec![
                (
                    "bbw".to_string(),
                    JsonValue::Number(median_f64(&bbw_ms_runs)),
                ),
                (
                    "pivotal".to_string(),
                    JsonValue::Number(median_f64(&piv_ms_runs)),
                ),
                (
                    "cournot".to_string(),
                    JsonValue::Number(median_f64(&crn_ms_runs)),
                ),
                (
                    "sfe".to_string(),
                    JsonValue::Number(median_f64(&sfe_ms_runs)),
                ),
            ]),
        ),
        (
            "key_estimates".to_string(),
            JsonValue::Object(vec![
                (
                    "weighted_observed_price".to_string(),
                    JsonValue::Number(last_run.bbw.weighted_observed_price),
                ),
                (
                    "weighted_competitive_price".to_string(),
                    JsonValue::Number(last_run.bbw.weighted_competitive_price),
                ),
                (
                    "total_oligopoly_rent".to_string(),
                    JsonValue::Number(last_run.bbw.total_oligopoly_rent),
                ),
                (
                    "bbw_weighted_lerner_index".to_string(),
                    JsonValue::Number(last_run.bbw.weighted_lerner_index),
                ),
                (
                    "bbw_decomposition_residual".to_string(),
                    JsonValue::Number(last_run.bbw.decomposition_residual),
                ),
                (
                    "mean_market_rsi".to_string(),
                    last_run
                        .pivotal
                        .mean_market_rsi
                        .map_or(JsonValue::Null, JsonValue::Number),
                ),
                (
                    "share_hours_rsi_below_1".to_string(),
                    JsonValue::Number(last_run.pivotal.share_hours_rsi_below_1),
                ),
                (
                    "capacity_hhi".to_string(),
                    JsonValue::Number(last_run.pivotal.capacity_hhi),
                ),
                (
                    "cournot_hub_price".to_string(),
                    JsonValue::Number(last_run.cournot.hub_price),
                ),
                (
                    "cournot_weighted_lerner_index".to_string(),
                    JsonValue::Number(last_run.cournot.weighted_lerner_index),
                ),
                (
                    "cournot_kkt_residual".to_string(),
                    JsonValue::Number(last_run.cournot.kkt_residual),
                ),
                (
                    "sfe_ode_max_foc_residual".to_string(),
                    JsonValue::Number(last_run.sfe_ode.max_foc_residual),
                ),
            ]),
        ),
    ]);

    emit_json(&doc, output_path)
}

fn parse_thread_list(args: &[String]) -> Result<Vec<usize>, PowermktError> {
    match find_flag_value(args, "--thread-list") {
        None => Ok(vec![1, 2, 4, 8]),
        Some(raw) => {
            let mut out = Vec::new();
            for tok in raw.split(',') {
                let trimmed = tok.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let t = trimmed
                    .parse::<usize>()
                    .map_err(|_| PowermktError::InvalidDomain {
                        message: format!("invalid thread count `{trimmed}` in `--thread-list`"),
                    })?;
                if t == 0 {
                    return Err(PowermktError::InvalidParameter {
                        name: "thread_list",
                        value: 0.0,
                        reason: "scaling thread counts must be >= 1",
                    });
                }
                out.push(t);
            }
            if out.is_empty() {
                return Err(PowermktError::InvalidDomain {
                    message: "`--thread-list` must contain at least one positive integer"
                        .to_string(),
                });
            }
            Ok(out)
        }
    }
}

fn run_scaling(args: &[String]) -> Result<(), PowermktError> {
    let runs = parse_opt_usize(args, "--runs")?.unwrap_or(3).max(1);
    let thread_list = parse_thread_list(args)?;
    let draws = parse_opt_usize(args, "--draws")?.unwrap_or(30);
    let seed = parse_opt_u64(args, "--seed")?.unwrap_or(20_021_201);
    let bootstrap_reps = parse_opt_usize(args, "--bootstrap")?.unwrap_or(200);
    let block_hours = parse_opt_usize(args, "--block-hours")?.unwrap_or(24);
    let price_cap = parse_opt_f64(args, "--price-cap")?.unwrap_or(1_000.0);
    let elasticity = parse_opt_f64(args, "--elasticity")?;
    let output_path = find_flag_value(args, "--output");

    let t_io = Instant::now();
    let ds = load_dataset_from_args(args, 168)?;
    let io_ms = t_io.elapsed().as_secs_f64() * 1_000.0;

    // One untimed warm-up pass so CPU clocks and caches are steady across all thread counts.
    let warmup_opts = PipelineOptions {
        num_threads: thread_list[0],
        draws,
        seed,
        bootstrap_reps,
        block_hours,
        price_cap,
        elasticity,
    };
    let _ = run_full_pipeline(&ds, &warmup_opts)?;

    struct ThreadPoint {
        threads: usize,
        median_ms: f64,
        mean_ms: f64,
        min_ms: f64,
        max_ms: f64,
        bbw_ms: f64,
        pivotal_ms: f64,
        cournot_ms: f64,
        sfe_ms: f64,
        warm_runs_ms: Vec<f64>,
    }

    let mut points = Vec::with_capacity(thread_list.len());
    for &t in &thread_list {
        let opts = PipelineOptions {
            num_threads: t,
            draws,
            seed,
            bootstrap_reps,
            block_hours,
            price_cap,
            elasticity,
        };
        let mut warm_ms = Vec::with_capacity(runs);
        let mut bbw_runs = Vec::with_capacity(runs);
        let mut piv_runs = Vec::with_capacity(runs);
        let mut crn_runs = Vec::with_capacity(runs);
        let mut sfe_runs = Vec::with_capacity(runs);
        for _ in 0..runs {
            let r = run_full_pipeline(&ds, &opts)?;
            warm_ms.push(r.compute_ms);
            bbw_runs.push(r.bbw_ms);
            piv_runs.push(r.pivotal_ms);
            crn_runs.push(r.cournot_ms);
            sfe_runs.push(r.sfe_ms);
        }
        let med_ms = median_f64(&warm_ms);
        let mean_ms = warm_ms.iter().sum::<f64>() / (warm_ms.len() as f64);
        let min_ms = warm_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let max_ms = warm_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        points.push(ThreadPoint {
            threads: t,
            median_ms: med_ms,
            mean_ms,
            min_ms,
            max_ms,
            bbw_ms: median_f64(&bbw_runs),
            pivotal_ms: median_f64(&piv_runs),
            cournot_ms: median_f64(&crn_runs),
            sfe_ms: median_f64(&sfe_runs),
            warm_runs_ms: warm_ms,
        });
    }

    let base_idx = points.iter().position(|p| p.threads == 1).unwrap_or(0);
    let base_ms = points[base_idx].median_ms;
    let base_bbw = points[base_idx].bbw_ms;
    let base_piv = points[base_idx].pivotal_ms;
    let base_crn = points[base_idx].cournot_ms;
    let base_sfe = points[base_idx].sfe_ms;

    let ratio = |num: f64, den: f64| -> f64 {
        if den > 0.0 {
            num / den
        } else {
            0.0
        }
    };

    let mut max_speedup = 0.0_f64;
    let mut best_threads = points[base_idx].threads;
    let mut thread_results_json = Vec::with_capacity(points.len());

    for pt in &points {
        let speedup = ratio(base_ms, pt.median_ms);
        let efficiency = speedup / (pt.threads as f64);
        if speedup > max_speedup {
            max_speedup = speedup;
            best_threads = pt.threads;
        }
        thread_results_json.push(JsonValue::Object(vec![
            ("threads".to_string(), JsonValue::Number(pt.threads as f64)),
            ("median_ms".to_string(), JsonValue::Number(pt.median_ms)),
            ("mean_ms".to_string(), JsonValue::Number(pt.mean_ms)),
            ("min_ms".to_string(), JsonValue::Number(pt.min_ms)),
            ("max_ms".to_string(), JsonValue::Number(pt.max_ms)),
            ("speedup_vs_1t".to_string(), JsonValue::Number(speedup)),
            (
                "parallel_efficiency".to_string(),
                JsonValue::Number(efficiency),
            ),
            (
                "warm_runs_ms".to_string(),
                JsonValue::Array(
                    pt.warm_runs_ms
                        .iter()
                        .copied()
                        .map(JsonValue::Number)
                        .collect(),
                ),
            ),
            (
                "median_component_ms".to_string(),
                JsonValue::Object(vec![
                    ("bbw".to_string(), JsonValue::Number(pt.bbw_ms)),
                    ("pivotal".to_string(), JsonValue::Number(pt.pivotal_ms)),
                    ("cournot".to_string(), JsonValue::Number(pt.cournot_ms)),
                    ("sfe".to_string(), JsonValue::Number(pt.sfe_ms)),
                ]),
            ),
            (
                "component_speedup_vs_1t".to_string(),
                JsonValue::Object(vec![
                    (
                        "bbw".to_string(),
                        JsonValue::Number(ratio(base_bbw, pt.bbw_ms)),
                    ),
                    (
                        "pivotal".to_string(),
                        JsonValue::Number(ratio(base_piv, pt.pivotal_ms)),
                    ),
                    (
                        "cournot".to_string(),
                        JsonValue::Number(ratio(base_crn, pt.cournot_ms)),
                    ),
                    (
                        "sfe".to_string(),
                        JsonValue::Number(ratio(base_sfe, pt.sfe_ms)),
                    ),
                ]),
            ),
        ]));
    }

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("scaling".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "available_parallelism".to_string(),
            JsonValue::Number(resolve_effective_threads(0) as f64),
        ),
        (
            "input_schema".to_string(),
            JsonValue::String(ds.input_schema.to_string()),
        ),
        (
            "hours_source".to_string(),
            JsonValue::String(ds.hours_source.to_string()),
        ),
        ("runs".to_string(), JsonValue::Number(runs as f64)),
        ("draws".to_string(), JsonValue::Number(draws as f64)),
        (
            "bootstrap_replications".to_string(),
            JsonValue::Number(bootstrap_reps as f64),
        ),
        (
            "num_units".to_string(),
            JsonValue::Number(ds.fleet.units.len() as f64),
        ),
        (
            "num_firms".to_string(),
            JsonValue::Number(ds.fleet.firms.len() as f64),
        ),
        (
            "num_hours".to_string(),
            JsonValue::Number(ds.hours.len() as f64),
        ),
        ("io_ms".to_string(), JsonValue::Number(io_ms)),
        (
            "baseline_threads".to_string(),
            JsonValue::Number(points[base_idx].threads as f64),
        ),
        ("baseline_median_ms".to_string(), JsonValue::Number(base_ms)),
        (
            "max_speedup_vs_1t".to_string(),
            JsonValue::Number(max_speedup),
        ),
        (
            "best_threads".to_string(),
            JsonValue::Number(best_threads as f64),
        ),
        (
            "thread_results".to_string(),
            JsonValue::Array(thread_results_json),
        ),
    ]);

    emit_json(&doc, output_path)
}

fn run_demo(args: &[String]) -> Result<(), PowermktError> {
    let t0 = Instant::now();
    let req_threads = parse_opt_usize(args, "--threads")?.unwrap_or(0);
    let eff_threads = resolve_effective_threads(req_threads);

    let fleet = build_synthetic_benchmark_fleet(8_500.0);
    let hours = synthesize_calibrated_hours(&fleet, 168);
    let (a_crn, b_crn) = calibrate_cournot_demand(&fleet, &hours);
    let ds = LoadedDataset {
        fleet,
        hours,
        input_schema: "synthetic_demo",
        hours_source: "calibrated_diurnal",
        cournot_intercept: a_crn,
        cournot_slope: b_crn,
    };

    let opts = PipelineOptions {
        num_threads: req_threads,
        draws: 100,
        seed: 20_021_201,
        bootstrap_reps: 200,
        block_hours: 24,
        price_cap: 1_000.0,
        elasticity: Some(-0.2),
    };
    let run = run_full_pipeline(&ds, &opts)?;
    let (poolco_3, dcopf_3, _, _) = solve_canonical_3bus_parity()?;
    let total_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    println!("========================================================================");
    println!("  powermkt {VERSION} — Wholesale Electricity Market Power Demo");
    println!(
        "  Fleet: {} units ({} firms, {:.1} MW dispatchable) | Horizon: {} hours | Threads: {}",
        ds.fleet.units.len(),
        ds.fleet.firms.len(),
        ds.fleet.dispatchable_capacity_mw(),
        ds.hours.len(),
        eff_threads
    );
    println!("========================================================================\n");

    println!("1. BBW (2002) Competitive Benchmark & Three-Way Markup Decomposition");
    println!("   (100 MC forced-outage draws, 200 circular 24h block bootstraps, eps = -0.2)");
    println!(
        "   Weighted Observed Price    : ${:>10.2} / MWh",
        run.bbw.weighted_observed_price
    );
    println!(
        "   Weighted Competitive Price : ${:>10.2} / MWh",
        run.bbw.weighted_competitive_price
    );
    println!(
        "   Load-Weighted Lerner Index : {:>11.4}  (HAC SE: {:.4})",
        run.bbw.weighted_lerner_index, run.bbw.inference.lerner_hac_se
    );
    println!(
        "   Observed Expenditure       : ${:>14.2}",
        run.bbw.total_observed_expenditure
    );
    println!(
        "     = Production Cost        : ${:>14.2}",
        run.bbw.total_production_cost
    );
    println!(
        "     + Inframarginal Rent     : ${:>14.2}",
        run.bbw.total_inframarginal_rent
    );
    println!(
        "     + Scarcity Rent          : ${:>14.2}",
        run.bbw.total_scarcity_rent
    );
    println!(
        "     + Oligopoly Markup Rent  : ${:>14.2}  (HAC p = {:.3e})",
        run.bbw.total_oligopoly_rent, run.bbw.inference.hac_p_value
    );
    if let Some(ref bs) = run.bbw.bootstrap {
        println!(
            "     95% Block Bootstrap CI   : [${:.2}, ${:.2}]",
            bs.oligopoly_rent_ci_low, bs.oligopoly_rent_ci_high
        );
    }
    if let Some(dwl) = run.bbw.total_deadweight_loss {
        println!("   Elastic Deadweight Loss    : ${:>14.2}", dwl);
    }
    println!(
        "   Accounting Identity Error  : {:.3e}  [{:.2} ms]\n",
        run.bbw.decomposition_residual, run.bbw_ms
    );

    println!("2. Pivotal Supplier (PSI/RSI/TPS/HHI/BMS 2008) Market Screens");
    println!(
        "   Capacity HHI (gross / net) : {:>8.1} / {:>8.1}",
        run.pivotal.capacity_hhi, run.pivotal.mean_net_capacity_hhi
    );
    println!(
        "   Mean / Min Market RSI      : {:>8.4} / {:>8.4}",
        run.pivotal.mean_market_rsi.unwrap_or(0.0),
        run.pivotal.min_market_rsi.unwrap_or(0.0)
    );
    println!(
        "   Hours RSI < 1.0 (pivotal)  : {:>7.2}%  (Net of contracts: {:.2}%)",
        100.0 * run.pivotal.share_hours_rsi_below_1,
        100.0 * run.pivotal.share_hours_net_rsi_below_1
    );
    println!(
        "   Hours RSI < 1.10 (CAISO)   : {:>7.2}%  (Joint 3-pivotal:  {:.2}%)",
        100.0 * run.pivotal.share_hours_rsi_below_warning,
        100.0 * run.pivotal.share_hours_joint_k_pivotal
    );
    if let Some(slope) = run.pivotal.diagnostics.sheffrin_rsi_slope {
        println!(
            "   Sheffrin Price-on-RSI Beta : {:>8.2} $/MWh per RSI unit (R^2 = {:.3})  [{:.2} ms]\n",
            slope,
            run.pivotal.diagnostics.sheffrin_r_squared.unwrap_or(0.0),
            run.pivotal_ms
        );
    } else {
        println!("   [{:.2} ms]\n", run.pivotal_ms);
    }

    println!("3. Klemperer-Meyer (1989) / Green-Newbery (1992) Asymmetric SFE ODE");
    if let Some(ref betas) = run.sfe_linear.linear_slopes {
        println!(
            "   Exact Linear SFE Slopes    : [{:.6}, {:.6}, {:.6}] MW/($/MWh)",
            betas.first().copied().unwrap_or(0.0),
            betas.get(1).copied().unwrap_or(0.0),
            betas.get(2).copied().unwrap_or(0.0)
        );
    }
    println!(
        "   RK45(4) ODE Steps / FOC    : {} accepted steps, max FOC res = {:.3e}, monotone = {}  [{:.2} ms]\n",
        run.sfe_ode.accepted_steps,
        run.sfe_ode.max_foc_residual,
        run.sfe_ode.is_monotone,
        run.sfe_ms
    );

    println!("4. Transmission-Constrained Cournot-Nash Oligopoly Equilibrium");
    println!(
        "   50-Unit Single-Node Cournot: P* = ${:.2}/MWh, Q* = {:.1} MW, HHI = {:.1}, Lerner = {:.4}, KKT = {:.2e}  [{:.2} ms]",
        run.cournot.hub_price,
        run.cournot.total_quantity_mw,
        run.cournot.output_hhi,
        run.cournot.weighted_lerner_index,
        run.cournot.kkt_residual,
        run.cournot_ms
    );
    println!(
        "   3-Bus Congested POOLCO     : LW-Price = ${:.2}/MWh, Welfare = ${:.2}/h, CongRent = ${:.2}/h",
        poolco_3.load_weighted_price, poolco_3.total_welfare, poolco_3.total_congestion_rent
    );
    println!(
        "   3-Bus Competitive DC-OPF   : LW-Price = ${:.2}/MWh, Welfare = ${:.2}/h, CongRent = ${:.2}/h",
        dcopf_3.load_weighted_price, dcopf_3.total_welfare, dcopf_3.total_congestion_rent
    );
    println!("\nTotal end-to-end demo time: {:.2} ms", total_ms);
    Ok(())
}

fn run_bbw(args: &[String]) -> Result<(), PowermktError> {
    let t0 = Instant::now();
    let fleet = load_cli_fleet(args)?;
    let hours_path =
        find_flag_value(args, "--hours").ok_or_else(|| PowermktError::InvalidDomain {
            message: "`bbw` requires `--hours <PATH>`".to_string(),
        })?;
    let hours = load_market_hours_csv(&PathBuf::from(hours_path))?;

    let mut cfg = BbwConfig::default();
    let seed = parse_opt_u64(args, "--seed")?.unwrap_or(20_021_201);
    if let Some(draws) = parse_opt_usize(args, "--draws")? {
        cfg.outage_mode = if draws == 0 {
            OutageMode::DeterministicDerated
        } else {
            OutageMode::MonteCarloOutages {
                num_draws: draws,
                seed,
            }
        };
    }
    if let Some(cap) = parse_opt_f64(args, "--price-cap")? {
        cfg.default_price_cap = cap;
    }
    if let Some(eps) = parse_opt_f64(args, "--elasticity")? {
        cfg.demand_elasticity = Some(eps);
    }
    if let Some(b_reps) = parse_opt_usize(args, "--bootstrap")? {
        cfg.bootstrap_replications = b_reps;
    }
    if let Some(bh) = parse_opt_usize(args, "--block-hours")? {
        cfg.bootstrap_block_hours = bh;
    }
    if let Some(th) = parse_opt_usize(args, "--threads")? {
        cfg.num_threads = th;
    }

    let est = BbwEstimator::new(cfg)?;
    let summary = est.estimate(&fleet, &hours)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let doc = JsonValue::Object(vec![
        ("command".to_string(), JsonValue::String("bbw".to_string())),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        (
            "num_units".to_string(),
            JsonValue::Number(fleet.units.len() as f64),
        ),
        (
            "num_firms".to_string(),
            JsonValue::Number(fleet.firms.len() as f64),
        ),
        ("summary".to_string(), bbw_summary_to_json(&summary)),
    ]);
    emit_json(&doc, find_flag_value(args, "--output"))
}

fn run_pivotal(args: &[String]) -> Result<(), PowermktError> {
    let t0 = Instant::now();
    let fleet = load_cli_fleet(args)?;
    let hours_path =
        find_flag_value(args, "--hours").ok_or_else(|| PowermktError::InvalidDomain {
            message: "`pivotal` requires `--hours <PATH>`".to_string(),
        })?;
    let hours = load_market_hours_csv(&PathBuf::from(hours_path))?;

    let mut cfg = PivotalConfig::default();
    if let Some(basis) = find_flag_value(args, "--basis") {
        cfg.capacity_basis = match basis {
            "full" => CapacityBasis::FullCapacity,
            "derated" => CapacityBasis::EforDerated,
            other => {
                return Err(PowermktError::InvalidDomain {
                    message: format!("unknown `--basis` `{other}` (expected `full` or `derated`)"),
                })
            }
        };
    }
    if let Some(eps) = parse_opt_f64(args, "--elasticity")? {
        cfg.default_demand_elasticity = Some(eps);
    }
    if let Some(th) = parse_opt_usize(args, "--threads")? {
        cfg.num_threads = th;
    }

    let analyzer = PivotalAnalyzer::new(cfg)?;
    let summary = analyzer.analyze(&fleet, &hours)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("pivotal".to_string()),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ("summary".to_string(), pivotal_summary_to_json(&summary)),
    ]);
    emit_json(&doc, find_flag_value(args, "--output"))
}

fn run_sfe(args: &[String]) -> Result<(), PowermktError> {
    let t0 = Instant::now();
    let slopes_str = find_flag_value(args, "--cost-slopes").unwrap_or("0.02,0.04");
    let cost_slopes: Vec<f64> = slopes_str
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .map_err(|_| PowermktError::InvalidDomain {
                    message: format!("invalid cost slope `{s}` in `--cost-slopes`"),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let demand_slope = parse_opt_f64(args, "--demand-slope")?.unwrap_or(10.0);
    let c0 = parse_opt_f64(args, "--cost-intercept")?.unwrap_or(20.0);
    let p_min = parse_opt_f64(args, "--price-min")?.unwrap_or(c0 + 5.0);
    let p_max = parse_opt_f64(args, "--price-max")?.unwrap_or(c0 + 80.0);
    let grid_n = parse_opt_usize(args, "--grid")?.unwrap_or(21);

    let firms: Vec<SfeFirmSpec> = cost_slopes
        .iter()
        .enumerate()
        .map(|(i, &c2)| SfeFirmSpec {
            id: i,
            name: format!("Firm {}", i + 1),
            cost_intercept: c0,
            cost_slope: c2,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        })
        .collect();
    let demand = SfeDemandSpec {
        demand_intercept: 5_000.0,
        demand_slope,
        fringe_slope: 0.0,
        fringe_intercept: 0.0,
        theta_min: 0.0,
        theta_max: 2_000.0,
    };
    let solver = SfeSolver::new(SfeConfig::default())?;
    let sol = solver.solve(
        &firms,
        &demand,
        &SfeBoundaryCondition::LinearAsymmetric {
            price_min: p_min,
            price_max: p_max,
            num_grid_points: grid_n,
        },
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let betas_json = sol
        .linear_slopes
        .unwrap_or_default()
        .into_iter()
        .map(JsonValue::Number)
        .collect();

    let doc = JsonValue::Object(vec![
        ("command".to_string(), JsonValue::String("sfe".to_string())),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ("linear_slopes".to_string(), JsonValue::Array(betas_json)),
        (
            "max_foc_residual".to_string(),
            JsonValue::Number(sol.max_foc_residual),
        ),
        ("is_monotone".to_string(), JsonValue::Bool(sol.is_monotone)),
        (
            "grid_points".to_string(),
            JsonValue::Number(sol.grid.len() as f64),
        ),
    ]);
    emit_json(&doc, find_flag_value(args, "--output"))
}

fn run_cournot(args: &[String]) -> Result<(), PowermktError> {
    let t0 = Instant::now();
    let fleet = load_cli_fleet(args)?;
    let a = parse_opt_f64(args, "--demand-intercept")?.unwrap_or(150.0);
    let b = parse_opt_f64(args, "--demand-slope")?.unwrap_or(0.01);
    let network = TransmissionNetwork::single_node("Hub", a, b);

    let model = match find_flag_value(args, "--model").unwrap_or("single") {
        "single" => CournotModel::SingleNode,
        "poolco" => CournotModel::PoolcoArbitrage,
        "bilateral" => CournotModel::BilateralNoArbitrage,
        "dcopf" | "competitive" => CournotModel::CompetitiveDcOpf,
        other => {
            return Err(PowermktError::InvalidDomain {
                message: format!("unknown `--model` `{other}`"),
            })
        }
    };
    let method = match find_flag_value(args, "--method").unwrap_or("ibr") {
        "lemke" => CournotSolverMethod::LcpLemke,
        "pgs" => CournotSolverMethod::ProjectedGaussSeidel,
        "ibr" => CournotSolverMethod::IterativeBestResponse,
        other => {
            return Err(PowermktError::InvalidDomain {
                message: format!("unknown `--method` `{other}`"),
            })
        }
    };
    let cfg = CournotConfig {
        model,
        method,
        ..CournotConfig::default()
    };

    let solver = CournotSolver::new(cfg)?;
    let sol = solver.solve(&fleet, &network)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("cournot".to_string()),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ("solution".to_string(), cournot_solution_to_json(&sol)),
    ]);
    emit_json(&doc, find_flag_value(args, "--output"))
}

fn print_info_json() -> Result<(), PowermktError> {
    let bbw = BbwConfig::default();
    bbw.validate()?;
    let piv = PivotalConfig::default();
    piv.validate()?;
    let sfe = SfeConfig::default();
    sfe.validate()?;
    let crn = CournotConfig::default();
    crn.validate()?;

    let doc = JsonValue::Object(vec![
        (
            "name".to_string(),
            JsonValue::String("powermkt".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "available_parallelism".to_string(),
            JsonValue::Number(resolve_effective_threads(0) as f64),
        ),
        (
            "bbw_default_price_cap".to_string(),
            JsonValue::Number(bbw.default_price_cap),
        ),
        (
            "pivotal_rsi_warning_threshold".to_string(),
            JsonValue::Number(piv.rsi_warning_threshold),
        ),
        ("sfe_rtol".to_string(), JsonValue::Number(sfe.rtol)),
        (
            "cournot_tolerance".to_string(),
            JsonValue::Number(crn.tolerance),
        ),
    ]);
    println!("{}", doc.to_json_string(true));
    Ok(())
}

fn run(args: &[String]) -> Result<(), PowermktError> {
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");
    match cmd {
        "help" | "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        "version" | "-V" | "--version" => {
            println!("powermkt {VERSION}");
            Ok(())
        }
        "info" => print_info_json(),
        "estimate" => run_estimate(&args[2..]),
        "parity" => run_parity(&args[2..]),
        "bench" => run_bench(&args[2..]),
        "scaling" => run_scaling(&args[2..]),
        "demo" => run_demo(&args[2..]),
        "bbw" => run_bbw(&args[2..]),
        "pivotal" => run_pivotal(&args[2..]),
        "sfe" => run_sfe(&args[2..]),
        "cournot" => run_cournot(&args[2..]),
        other => Err(PowermktError::InvalidDomain {
            message: format!("unknown subcommand `{other}` (run `powermkt --help`)"),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
