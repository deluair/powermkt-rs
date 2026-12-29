//! Zero-dependency RFC-4180 CSV I/O, JSON serialization, and EIA Form 860/923 schema loaders.
//!
//! Specifically supports real US EIA microdata quirks: leading banner title rows
//! (Form EIA-860 Schedule 3) and quoted multi-line column headers (Form EIA-923).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::{PowermktError, Result};
use crate::linalg::empirical_quantile_sorted;
use crate::types::{Firm, Fleet, FuelType, GeneratorUnit, MarketHour, PrimeMover};

/// Parsing options for [`parse_csv`] and [`read_csv_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvOptions {
    /// Single-byte field separator (default `b','`).
    pub delimiter: u8,
    /// Number of raw lines to skip before the header row (e.g., `1` for Form EIA-860 title banner).
    pub skip_leading_lines: usize,
    /// Whether the first non-skipped record contains column headers.
    pub has_header: bool,
    /// Replace embedded newlines in header cells with single spaces (needed for Form EIA-923).
    pub normalize_header_newlines: bool,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self {
            delimiter: b',',
            skip_leading_lines: 0,
            has_header: true,
            normalize_header_newlines: true,
        }
    }
}

/// In-memory parsed CSV table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names (empty if `has_header == false`).
    pub headers: Vec<String>,
    /// Data rows.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Find the 0-based index of a column header by exact name.
    pub fn header_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Find the 0-based index of the first matching column header among case-insensitive aliases.
    pub fn header_index_any(&self, names: &[&str]) -> Option<usize> {
        for &target in names {
            if let Some(pos) = self
                .headers
                .iter()
                .position(|h| h.eq_ignore_ascii_case(target))
            {
                return Some(pos);
            }
        }
        None
    }

    /// Number of data rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` if there are no data rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Parse an RFC-4180 CSV string supporting quoted commas, embedded newlines, and escaped `""`.
pub fn parse_csv(input: &str, options: &CsvOptions) -> Result<CsvTable> {
    let trimmed = input.strip_prefix('\u{feff}').unwrap_or(input);
    let bytes = trimmed.as_bytes();
    let mut pos = 0usize;
    let mut line = 1usize;

    // Skip raw leading lines (outside CSV record logic, e.g., EIA Form 860 banner line).
    let mut skipped = 0usize;
    while skipped < options.skip_leading_lines && pos < bytes.len() {
        if bytes[pos] == b'\n' {
            skipped += 1;
            line += 1;
        }
        pos += 1;
    }

    let mut records: Vec<Vec<String>> = Vec::new();
    let delim = options.delimiter;

    while pos < bytes.len() {
        let mut row: Vec<String> = Vec::new();
        loop {
            if pos < bytes.len() && bytes[pos] == b'"' {
                pos += 1;
                let mut field = String::new();
                let mut closed = false;
                while pos < bytes.len() {
                    let b = bytes[pos];
                    if b == b'"' {
                        if pos + 1 < bytes.len() && bytes[pos + 1] == b'"' {
                            field.push('"');
                            pos += 2;
                        } else {
                            pos += 1;
                            closed = true;
                            break;
                        }
                    } else {
                        if b == b'\n' {
                            line += 1;
                        }
                        let ch_start = pos;
                        if let Some(ch) = trimmed[ch_start..].chars().next() {
                            field.push(ch);
                            pos += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                if !closed {
                    return Err(PowermktError::ParseError {
                        line,
                        column: row.len() + 1,
                        message: "unterminated quoted CSV field".to_string(),
                    });
                }
                row.push(field);

                if pos < bytes.len() && bytes[pos] == delim {
                    pos += 1;
                    continue;
                }
                if pos < bytes.len() && bytes[pos] == b'\r' {
                    pos += 1;
                }
                if pos < bytes.len() && bytes[pos] == b'\n' {
                    pos += 1;
                    line += 1;
                }
                break;
            } else {
                let start = pos;
                while pos < bytes.len()
                    && bytes[pos] != delim
                    && bytes[pos] != b'\n'
                    && bytes[pos] != b'\r'
                {
                    pos += 1;
                }
                row.push(trimmed[start..pos].to_string());
                if pos < bytes.len() && bytes[pos] == delim {
                    pos += 1;
                    continue;
                }
                if pos < bytes.len() && bytes[pos] == b'\r' {
                    pos += 1;
                }
                if pos < bytes.len() && bytes[pos] == b'\n' {
                    pos += 1;
                    line += 1;
                }
                break;
            }
        }
        if !(row.len() == 1 && row[0].is_empty() && pos >= bytes.len()) {
            records.push(row);
        }
    }

    if !options.has_header {
        return Ok(CsvTable {
            headers: Vec::new(),
            rows: records,
        });
    }

    let mut iter = records.into_iter();
    let raw_headers = match iter.next() {
        Some(h) => h,
        None => {
            return Ok(CsvTable {
                headers: Vec::new(),
                rows: Vec::new(),
            })
        }
    };

    let headers = if options.normalize_header_newlines {
        raw_headers
            .into_iter()
            .map(|h| h.replace("\r\n", " ").replace('\n', " ").trim().to_string())
            .collect()
    } else {
        raw_headers
    };

    Ok(CsvTable {
        headers,
        rows: iter.collect(),
    })
}

/// Read and parse a CSV file from disk.
pub fn read_csv_file(path: &Path, options: &CsvOptions) -> Result<CsvTable> {
    let contents = fs::read_to_string(path)
        .map_err(|e| PowermktError::from_io(format!("reading {}", path.display()), e))?;
    parse_csv(&contents, options)
}

/// Format headers and string rows into an RFC-4180 CSV string.
pub fn format_csv(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut out = String::new();
    write_csv_row(&mut out, headers.iter().copied());
    for row in rows {
        write_csv_row(&mut out, row.iter().map(String::as_str));
    }
    out
}

fn write_csv_row<'a>(out: &mut String, fields: impl Iterator<Item = &'a str>) {
    for (idx, field) in fields.enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let needs_quotes = field.contains(',')
            || field.contains('"')
            || field.contains('\n')
            || field.contains('\r');
        if needs_quotes {
            out.push('"');
            for ch in field.chars() {
                if ch == '"' {
                    out.push_str("\"\"");
                } else {
                    out.push(ch);
                }
            }
            out.push('"');
        } else {
            out.push_str(field);
        }
    }
    out.push('\n');
}

/// Minimal zero-dependency JSON value tree for deterministic CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON IEEE-754 floating-point number (non-finite values serialize as `null`).
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Insertion-ordered JSON object.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serialize this JSON value to a compact or pretty-printed RFC-8259 string.
    pub fn to_json_string(&self, pretty: bool) -> String {
        let mut out = String::new();
        self.write_into(&mut out, pretty, 0);
        out
    }

    fn write_into(&self, out: &mut String, pretty: bool, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if x.is_finite() {
                    let clean = if *x == 0.0 { 0.0 } else { *x };
                    let _ = write!(out, "{clean}");
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_json_string(out, s),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    item.write_into(out, pretty, indent + 2);
                }
                if pretty && !items.is_empty() {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    write_json_string(out, k);
                    out.push_str(if pretty { ": " } else { ":" });
                    v.write_into(out, pretty, indent + 2);
                }
                if pretty && !entries.is_empty() {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, spaces: usize) {
    for _ in 0..spaces {
        out.push(' ');
    }
}

fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Configuration for building a [`Fleet`] directly from US EIA Form 860 and Form 923 CSV files.
#[derive(Debug, Clone, PartialEq)]
pub struct EiaFleetBuildConfig {
    /// Optional US state filter (e.g., `Some("TX")` or `Some("CA")`); `None` includes all states.
    pub state_filter: Option<String>,
    /// Maximum number of generators to load (sorted deterministically by plant/generator ID); `None` = all.
    pub max_units: Option<usize>,
    /// Delivered natural gas fuel price ($/MMBtu).
    pub gas_price_per_mmbtu: f64,
    /// Delivered coal fuel price ($/MMBtu).
    pub coal_price_per_mmbtu: f64,
    /// Delivered distillate/residual fuel oil price ($/MMBtu).
    pub oil_price_per_mmbtu: f64,
    /// Delivered nuclear fuel price ($/MMBtu).
    pub nuclear_price_per_mmbtu: f64,
    /// Carbon/emissions allowance price ($/metric ton CO2).
    pub carbon_price_per_ton: f64,
    /// Minimum physical heat rate clamp (MMBtu/MWh) when computing realized EIA-923 heat rates.
    pub min_heat_rate: f64,
    /// Maximum physical heat rate clamp (MMBtu/MWh) when computing realized EIA-923 heat rates.
    pub max_heat_rate: f64,
}

impl Default for EiaFleetBuildConfig {
    fn default() -> Self {
        Self {
            state_filter: None,
            max_units: None,
            gas_price_per_mmbtu: 3.50,
            coal_price_per_mmbtu: 2.40,
            oil_price_per_mmbtu: 14.00,
            nuclear_price_per_mmbtu: 0.75,
            carbon_price_per_ton: 0.0,
            min_heat_rate: 5.0,
            max_heat_rate: 20.0,
        }
    }
}

fn cell(row: &[String], idx: usize) -> &str {
    row.get(idx).map(String::as_str).unwrap_or("").trim()
}

fn parse_f64_field(raw: &str, line: usize, col: usize, field_name: &str) -> Result<f64> {
    let cleaned = raw.trim().replace(',', "");
    let v: f64 = cleaned.parse().map_err(|_| PowermktError::ParseError {
        line,
        column: col + 1,
        message: format!("failed to parse f64 for `{field_name}` from `{raw}`"),
    })?;
    PowermktError::check_finite(v, "csv_f64", line)
}

fn parse_opt_f64(raw: &str) -> Option<f64> {
    let cleaned = raw.trim().replace(',', "");
    if cleaned.is_empty() || cleaned == "." || cleaned.eq_ignore_ascii_case("na") {
        return None;
    }
    cleaned.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_bool_field(raw: &str, default_val: bool) -> bool {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "y" => true,
        "false" | "0" | "no" | "n" => false,
        _ => default_val,
    }
}

fn parse_fuel_label(raw: &str) -> FuelType {
    match raw.trim().to_ascii_lowercase().as_str() {
        "naturalgas" | "natural_gas" | "gas" => FuelType::NaturalGas,
        "coal" => FuelType::Coal,
        "oil" | "petroleum" => FuelType::Oil,
        "nuclear" => FuelType::Nuclear,
        "hydro" => FuelType::Hydro,
        "wind" => FuelType::Wind,
        "solar" => FuelType::Solar,
        "biomass" => FuelType::Biomass,
        "geothermal" => FuelType::Geothermal,
        "storage" => FuelType::Storage,
        _ => FuelType::from_eia_code(raw),
    }
}

fn parse_prime_mover_label(raw: &str) -> PrimeMover {
    match raw.trim().to_ascii_lowercase().as_str() {
        "combinedcycle" | "combined_cycle" | "ccgt" => PrimeMover::CombinedCycle,
        "combustionturbine" | "combustion_turbine" | "gt" => PrimeMover::CombustionTurbine,
        "steamturbine" | "steam_turbine" | "st" => PrimeMover::SteamTurbine,
        "internalcombustion" | "internal_combustion" | "ic" => PrimeMover::InternalCombustion,
        "hydroturbine" | "hydro_turbine" => PrimeMover::HydroTurbine,
        "windturbine" | "wind_turbine" => PrimeMover::WindTurbine,
        "photovoltaic" | "pv" => PrimeMover::Photovoltaic,
        "nuclearsteam" | "nuclear_steam" => PrimeMover::NuclearSteam,
        "batterystorage" | "battery_storage" => PrimeMover::BatteryStorage,
        _ => PrimeMover::from_eia_code(raw),
    }
}

/// Load a normalized canonical fleet CSV into a validated [`Fleet`].
///
/// Required columns: `id`, `firm_id` (or `utility_id`), `capacity_mw`.
/// Optional columns: `firm_name`, `is_strategic`, `forward_contract_mw`, `node_id`,
/// `min_load_mw`, `heat_rate` (`heat_rate_mmbtu_per_mwh`), `fuel_price` (`fuel_price_per_mmbtu`),
/// `variable_om` (`variable_om_per_mwh`), `emission_rate` (`emission_rate_ton_per_mwh`),
/// `emission_price` (`emission_price_per_ton`), `marginal_cost_slope`, `efor`,
/// `is_must_take`, `fuel_type`, `prime_mover`.
pub fn load_fleet_csv(path: &Path) -> Result<Fleet> {
    let table = read_csv_file(path, &CsvOptions::default())?;
    if table.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "load_fleet_csv",
        });
    }

    let c_id = table
        .header_index_any(&["id", "unit_id", "generator_id"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "missing required column `id` in fleet CSV".to_string(),
        })?;
    let c_firm_id = table
        .header_index_any(&["firm_id", "utility_id"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "missing required column `firm_id` in fleet CSV".to_string(),
        })?;
    let c_cap = table
        .header_index_any(&["capacity_mw", "capacity"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "missing required column `capacity_mw` in fleet CSV".to_string(),
        })?;

    let c_firm_name = table.header_index_any(&["firm_name", "utility_name"]);
    let c_is_strat = table.header_index_any(&["is_strategic"]);
    let c_fc = table.header_index_any(&["forward_contract_mw", "contract_mw"]);
    let c_node = table.header_index_any(&["node_id", "bus_id"]);
    let c_min_load = table.header_index_any(&["min_load_mw"]);
    let c_hr = table.header_index_any(&["heat_rate_mmbtu_per_mwh", "heat_rate"]);
    let c_fp = table.header_index_any(&["fuel_price_per_mmbtu", "fuel_price"]);
    let c_vom = table.header_index_any(&["variable_om_per_mwh", "variable_om", "vom"]);
    let c_er = table.header_index_any(&["emission_rate_ton_per_mwh", "emission_rate"]);
    let c_ep = table.header_index_any(&["emission_price_per_ton", "emission_price"]);
    let c_c2 = table.header_index_any(&["marginal_cost_slope", "cost_slope", "c2"]);
    let c_efor = table.header_index_any(&["efor"]);
    let c_mt = table.header_index_any(&["is_must_take", "must_take"]);
    let c_fuel = table.header_index_any(&["fuel_type", "fuel"]);
    let c_pm = table.header_index_any(&["prime_mover"]);

    // Collect firms keyed by raw firm key so arbitrary firm IDs map deterministically to 0..F
    struct RawFirm {
        name: String,
        is_strategic: bool,
        forward_contract_mw: f64,
    }
    let mut raw_firms: BTreeMap<String, RawFirm> = BTreeMap::new();
    let mut raw_units: Vec<(String, GeneratorUnit)> = Vec::with_capacity(table.len());

    for (row_idx, row) in table.rows.iter().enumerate() {
        let line = row_idx + 2;
        let id = cell(row, c_id).to_string();
        if id.is_empty() {
            continue;
        }
        let firm_key = cell(row, c_firm_id).to_string();
        let firm_name = c_firm_name
            .map(|i| cell(row, i))
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("Firm {firm_key}"));
        let is_strategic = c_is_strat.is_none_or(|i| parse_bool_field(cell(row, i), true));
        let forward_contract_mw = match c_fc {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "forward_contract_mw")?
            }
            _ => 0.0,
        };
        raw_firms.entry(firm_key.clone()).or_insert(RawFirm {
            name: firm_name,
            is_strategic,
            forward_contract_mw,
        });

        let capacity_mw = parse_f64_field(cell(row, c_cap), line, c_cap, "capacity_mw")?;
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
        let min_load_mw = match c_min_load {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "min_load_mw")?
            }
            _ => 0.0,
        };
        let heat_rate_mmbtu_per_mwh = match c_hr {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "heat_rate")?
            }
            _ => 0.0,
        };
        let fuel_price_per_mmbtu = match c_fp {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "fuel_price")?
            }
            _ => 0.0,
        };
        let variable_om_per_mwh = match c_vom {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "variable_om")?
            }
            _ => 0.0,
        };
        let emission_rate_ton_per_mwh = match c_er {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "emission_rate")?
            }
            _ => 0.0,
        };
        let emission_price_per_ton = match c_ep {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "emission_price")?
            }
            _ => 0.0,
        };
        let marginal_cost_slope = match c_c2 {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "marginal_cost_slope")?
            }
            _ => 0.0,
        };
        let efor = match c_efor {
            Some(i) if !cell(row, i).is_empty() => parse_f64_field(cell(row, i), line, i, "efor")?,
            _ => 0.0,
        };
        let is_must_take = c_mt.is_some_and(|i| parse_bool_field(cell(row, i), false));
        let fuel_type = c_fuel.map_or(FuelType::NaturalGas, |i| parse_fuel_label(cell(row, i)));
        let prime_mover = c_pm.map_or(PrimeMover::CombinedCycle, |i| {
            parse_prime_mover_label(cell(row, i))
        });

        raw_units.push((
            firm_key,
            GeneratorUnit {
                id,
                firm_id: 0,
                node_id,
                capacity_mw,
                min_load_mw: min_load_mw.min(capacity_mw),
                heat_rate_mmbtu_per_mwh,
                fuel_price_per_mmbtu,
                variable_om_per_mwh,
                emission_rate_ton_per_mwh,
                emission_price_per_ton,
                marginal_cost_slope,
                efor,
                is_must_take,
                fuel_type,
                prime_mover,
            },
        ));
    }

    // Order firms numerically if all keys parse as usize, else lexicographically
    let mut keys: Vec<String> = raw_firms.keys().cloned().collect();
    if keys.iter().all(|k| k.parse::<usize>().is_ok()) {
        keys.sort_by_key(|k| k.parse::<usize>().unwrap_or(0));
    }

    let mut key_to_id: HashMap<String, usize> = HashMap::with_capacity(keys.len());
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
    Ok(fleet)
}

/// Load hourly market demand and price observations from a canonical CSV file.
///
/// Required columns: `hour`, `gross_demand_mw`, `observed_price`.
/// Optional columns: `must_take_mw`, `net_imports_mw`, `price_cap`,
/// `demand_elasticity`, `fuel_price_multiplier`, `carbon_price_override`.
pub fn load_market_hours_csv(path: &Path) -> Result<Vec<MarketHour>> {
    let table = read_csv_file(path, &CsvOptions::default())?;
    if table.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "load_market_hours_csv",
        });
    }

    let c_hour = table.header_index_any(&["hour", "t"]);
    let c_gross = table
        .header_index_any(&["gross_demand_mw", "demand_mw", "load_mw"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "missing required column `gross_demand_mw` in market hours CSV".to_string(),
        })?;
    let c_obs_p = table
        .header_index_any(&["observed_price", "price", "lmp"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "missing required column `observed_price` in market hours CSV".to_string(),
        })?;
    let c_mt = table.header_index_any(&["must_take_mw"]);
    let c_imp = table.header_index_any(&["net_imports_mw", "imports_mw"]);
    let c_cap = table.header_index_any(&["price_cap"]);
    let c_eps = table.header_index_any(&["demand_elasticity", "elasticity"]);
    let c_fmult = table.header_index_any(&["fuel_price_multiplier"]);
    let c_carb = table.header_index_any(&["carbon_price_override"]);

    let mut hours = Vec::with_capacity(table.len());
    for (row_idx, row) in table.rows.iter().enumerate() {
        let line = row_idx + 2;
        if row.iter().all(|s| s.trim().is_empty()) {
            continue;
        }
        let hour: usize = match c_hour {
            Some(i) if !cell(row, i).is_empty() => {
                cell(row, i)
                    .parse()
                    .map_err(|_| PowermktError::ParseError {
                        line,
                        column: i + 1,
                        message: format!("invalid hour `{}`", cell(row, i)),
                    })?
            }
            _ => row_idx,
        };
        let gross_demand_mw =
            parse_f64_field(cell(row, c_gross), line, c_gross, "gross_demand_mw")?;
        let observed_price = parse_f64_field(cell(row, c_obs_p), line, c_obs_p, "observed_price")?;
        let must_take_mw = match c_mt {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "must_take_mw")?
            }
            _ => 0.0,
        };
        let net_imports_mw = match c_imp {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "net_imports_mw")?
            }
            _ => 0.0,
        };
        let price_cap = match c_cap {
            Some(i) if !cell(row, i).is_empty() => {
                Some(parse_f64_field(cell(row, i), line, i, "price_cap")?)
            }
            _ => None,
        };
        let demand_elasticity = match c_eps {
            Some(i) if !cell(row, i).is_empty() => {
                Some(parse_f64_field(cell(row, i), line, i, "demand_elasticity")?)
            }
            _ => None,
        };
        let fuel_price_multiplier = match c_fmult {
            Some(i) if !cell(row, i).is_empty() => {
                parse_f64_field(cell(row, i), line, i, "fuel_price_multiplier")?
            }
            _ => 1.0,
        };
        let carbon_price_override = match c_carb {
            Some(i) if !cell(row, i).is_empty() => Some(parse_f64_field(
                cell(row, i),
                line,
                i,
                "carbon_price_override",
            )?),
            _ => None,
        };

        let mh = MarketHour {
            hour,
            gross_demand_mw,
            must_take_mw,
            net_imports_mw,
            observed_price,
            price_cap,
            demand_elasticity,
            fuel_price_multiplier,
            carbon_price_override,
            firm_contracts_mw: None,
        };
        mh.validate(row_idx)?;
        hours.push(mh);
    }

    if hours.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "load_market_hours_csv",
        });
    }
    Ok(hours)
}

/// Join real US EIA Form 860 (Schedule 3) and Form 923 (Generation & Fuel) CSV files into a [`Fleet`].
///
/// Automatically detects whether Form EIA-860 carries a leading banner line, filters to
/// operable units (`Status == "OP"`), computes realized plant/prime-mover/fuel net heat rates
/// from Form EIA-923 (`Elec Fuel Consumption MMBtu / Net Generation (Megawatthours)`) clamped
/// to `[config.min_heat_rate, config.max_heat_rate]`, and falls back to empirical EIA-923
/// technology medians when plant-level annual generation is zero or unavailable.
pub fn build_fleet_from_eia_csvs(
    eia860_path: &Path,
    eia923_path: &Path,
    config: &EiaFleetBuildConfig,
) -> Result<Fleet> {
    if config.min_heat_rate <= 0.0 || config.max_heat_rate < config.min_heat_rate {
        return Err(PowermktError::InvalidDomain {
            message: "EiaFleetBuildConfig requires 0 < min_heat_rate <= max_heat_rate".to_string(),
        });
    }

    // 1. Parse EIA Form 923 to compute realized plant/prime-mover/fuel heat rates
    let t923 = read_csv_file(
        eia923_path,
        &CsvOptions {
            delimiter: b',',
            skip_leading_lines: 0,
            has_header: true,
            normalize_header_newlines: true,
        },
    )?;

    let c923_plant = t923
        .header_index_any(&["Plant Id", "Plant Code"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "EIA-923 CSV missing `Plant Id` column".to_string(),
        })?;
    let c923_pm = t923
        .header_index_any(&["Reported Prime Mover", "Prime Mover"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "EIA-923 CSV missing `Reported Prime Mover` column".to_string(),
        })?;
    let c923_fuel = t923
        .header_index_any(&["Reported Fuel Type Code", "Energy Source 1"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "EIA-923 CSV missing `Reported Fuel Type Code` column".to_string(),
        })?;
    let c923_mmbtu = t923
        .header_index_any(&[
            "Elec Fuel Consumption MMBtu",
            "Total Fuel Consumption MMBtu",
        ])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "EIA-923 CSV missing `Elec Fuel Consumption MMBtu` column".to_string(),
        })?;
    let c923_mwh = t923
        .header_index_any(&["Net Generation (Megawatthours)"])
        .ok_or_else(|| PowermktError::ParseError {
            line: 1,
            column: 1,
            message: "EIA-923 CSV missing `Net Generation (Megawatthours)` column".to_string(),
        })?;

    // Aggregate (plant_id, pm_code, fuel_code) -> (mmbtu, mwh)
    let mut eia923_agg: HashMap<(String, String, String), (f64, f64)> = HashMap::new();
    for row in &t923.rows {
        let plant = cell(row, c923_plant).to_string();
        let pm = cell(row, c923_pm).to_ascii_uppercase();
        let fuel = cell(row, c923_fuel).to_ascii_uppercase();
        if plant.is_empty() {
            continue;
        }
        let mmbtu = parse_opt_f64(cell(row, c923_mmbtu)).unwrap_or(0.0);
        let mwh = parse_opt_f64(cell(row, c923_mwh)).unwrap_or(0.0);
        let entry = eia923_agg.entry((plant, pm, fuel)).or_insert((0.0, 0.0));
        entry.0 += mmbtu;
        entry.1 += mwh;
    }

    let mut plant_hr: HashMap<(String, String, String), f64> = HashMap::new();
    let mut tech_hrs: HashMap<(PrimeMover, FuelType), Vec<f64>> = HashMap::new();
    let mut fuel_hrs: HashMap<FuelType, Vec<f64>> = HashMap::new();

    for ((plant, pm_code, fuel_code), (mmbtu, mwh)) in eia923_agg {
        if mmbtu > 0.0 && mwh > 0.0 {
            let hr = mmbtu / mwh;
            if hr >= config.min_heat_rate && hr <= config.max_heat_rate {
                let pm_t = PrimeMover::from_eia_code(&pm_code);
                let fuel_t = FuelType::from_eia_code(&fuel_code);
                tech_hrs.entry((pm_t, fuel_t)).or_default().push(hr);
                fuel_hrs.entry(fuel_t).or_default().push(hr);
                plant_hr.insert((plant, pm_code, fuel_code), hr);
            }
        }
    }

    let mut tech_median_hr: HashMap<(PrimeMover, FuelType), f64> = HashMap::new();
    for (k, mut vals) in tech_hrs {
        vals.sort_by(f64::total_cmp);
        if let Ok(med) = empirical_quantile_sorted(&vals, 0.5) {
            tech_median_hr.insert(k, med);
        }
    }
    let mut fuel_median_hr: HashMap<FuelType, f64> = HashMap::new();
    for (k, mut vals) in fuel_hrs {
        vals.sort_by(f64::total_cmp);
        if let Ok(med) = empirical_quantile_sorted(&vals, 0.5) {
            fuel_median_hr.insert(k, med);
        }
    }

    // 2. Parse EIA Form 860 (auto-detect leading title banner line)
    let raw860 = fs::read_to_string(eia860_path)
        .map_err(|e| PowermktError::from_io(format!("reading {}", eia860_path.display()), e))?;
    let first_line = raw860.lines().next().unwrap_or("");
    let skip_lines = if first_line.contains("Utility ID") && first_line.contains("Plant Code") {
        0
    } else {
        1
    };
    let t860 = parse_csv(
        &raw860,
        &CsvOptions {
            delimiter: b',',
            skip_leading_lines: skip_lines,
            has_header: true,
            normalize_header_newlines: true,
        },
    )?;

    let c_uid =
        t860.header_index_any(&["Utility ID"])
            .ok_or_else(|| PowermktError::ParseError {
                line: 1 + skip_lines,
                column: 1,
                message: "EIA-860 CSV missing `Utility ID` column".to_string(),
            })?;
    let c_uname = t860.header_index_any(&["Utility Name"]);
    let c_plant =
        t860.header_index_any(&["Plant Code"])
            .ok_or_else(|| PowermktError::ParseError {
                line: 1 + skip_lines,
                column: 1,
                message: "EIA-860 CSV missing `Plant Code` column".to_string(),
            })?;
    let c_state = t860.header_index_any(&["State"]);
    let c_gen =
        t860.header_index_any(&["Generator ID"])
            .ok_or_else(|| PowermktError::ParseError {
                line: 1 + skip_lines,
                column: 1,
                message: "EIA-860 CSV missing `Generator ID` column".to_string(),
            })?;
    let c_pm = t860.header_index_any(&["Prime Mover"]);
    let c_np = t860.header_index_any(&["Nameplate Capacity (MW)"]);
    let c_sum = t860.header_index_any(&["Summer Capacity (MW)"]);
    let c_min = t860.header_index_any(&["Minimum Load (MW)"]);
    let c_status = t860.header_index_any(&["Status"]);
    let c_fuel = t860.header_index_any(&["Energy Source 1"]);

    let state_filter_upper = config
        .state_filter
        .as_ref()
        .map(|s| s.trim().to_ascii_uppercase());

    struct ParsedRow {
        sort_key: (u64, String, String),
        utility_id: String,
        utility_name: String,
        unit: GeneratorUnit,
    }

    let mut candidates: Vec<ParsedRow> = Vec::new();
    let mut seen_unit_ids: HashMap<String, usize> = HashMap::new();

    for row in &t860.rows {
        if let Some(cs) = c_status {
            let status = cell(row, cs);
            if !status.is_empty() && !status.eq_ignore_ascii_case("OP") {
                continue;
            }
        }
        if let (Some(ref want_st), Some(cst)) = (&state_filter_upper, c_state) {
            if !cell(row, cst).eq_ignore_ascii_case(want_st) {
                continue;
            }
        }

        let cap = c_sum
            .and_then(|i| parse_opt_f64(cell(row, i)))
            .filter(|&v| v > 0.0)
            .or_else(|| {
                c_np.and_then(|i| parse_opt_f64(cell(row, i)))
                    .filter(|&v| v > 0.0)
            });
        let capacity_mw = match cap {
            Some(c) => c,
            None => continue,
        };
        let min_load_mw = c_min
            .and_then(|i| parse_opt_f64(cell(row, i)))
            .unwrap_or(0.0)
            .clamp(0.0, capacity_mw);

        let uid = cell(row, c_uid).to_string();
        if uid.is_empty() {
            continue;
        }
        let uname = c_uname
            .map(|i| cell(row, i))
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("Utility {uid}"));
        let plant = cell(row, c_plant).to_string();
        let gen = cell(row, c_gen).to_string();
        let pm_code = c_pm.map_or("", |i| cell(row, i)).to_ascii_uppercase();
        let fuel_code = c_fuel.map_or("", |i| cell(row, i)).to_ascii_uppercase();

        let fuel_type = FuelType::from_eia_code(&fuel_code);
        let prime_mover = if fuel_type == FuelType::Nuclear {
            PrimeMover::NuclearSteam
        } else {
            PrimeMover::from_eia_code(&pm_code)
        };

        let is_must_take = matches!(
            fuel_type,
            FuelType::Nuclear
                | FuelType::Hydro
                | FuelType::Wind
                | FuelType::Solar
                | FuelType::Geothermal
                | FuelType::Biomass
                | FuelType::Storage
        );

        let heat_rate = if is_must_take && fuel_type != FuelType::Nuclear {
            0.0
        } else {
            plant_hr
                .get(&(plant.clone(), pm_code.clone(), fuel_code.clone()))
                .copied()
                .or_else(|| tech_median_hr.get(&(prime_mover, fuel_type)).copied())
                .or_else(|| fuel_median_hr.get(&fuel_type).copied())
                .unwrap_or_else(|| default_heat_rate(fuel_type, prime_mover))
        };

        let fuel_price = match fuel_type {
            FuelType::NaturalGas => config.gas_price_per_mmbtu,
            FuelType::Coal => config.coal_price_per_mmbtu,
            FuelType::Oil => config.oil_price_per_mmbtu,
            FuelType::Nuclear => config.nuclear_price_per_mmbtu,
            _ => 0.0,
        };

        let (vom, efor, co2_ton_per_mmbtu) = default_tech_params(fuel_type, prime_mover);
        let emission_rate_ton_per_mwh = heat_rate * co2_ton_per_mmbtu;

        let base_id = format!("{plant}_{gen}");
        let count = seen_unit_ids.entry(base_id.clone()).or_insert(0);
        *count += 1;
        let unit_id = if *count == 1 {
            base_id
        } else {
            format!("{plant}_{gen}_{count}")
        };

        let plant_num = plant.parse::<u64>().unwrap_or(u64::MAX);
        candidates.push(ParsedRow {
            sort_key: (plant_num, plant, gen),
            utility_id: uid,
            utility_name: uname,
            unit: GeneratorUnit {
                id: unit_id,
                firm_id: 0,
                node_id: 0,
                capacity_mw,
                min_load_mw,
                heat_rate_mmbtu_per_mwh: heat_rate,
                fuel_price_per_mmbtu: fuel_price,
                variable_om_per_mwh: vom,
                emission_rate_ton_per_mwh,
                emission_price_per_ton: config.carbon_price_per_ton,
                marginal_cost_slope: 0.0,
                efor,
                is_must_take,
                fuel_type,
                prime_mover,
            },
        });
    }

    if candidates.is_empty() {
        return Err(PowermktError::EmptyInput {
            context: "build_fleet_from_eia_csvs (no operable units matched filter)",
        });
    }

    candidates.sort_by(|a, b| a.sort_key.cmp(&b.sort_key));
    if let Some(max_u) = config.max_units {
        candidates.truncate(max_u);
    }

    // Build contiguous Firm table sorted deterministically by numeric Utility ID
    let mut firm_names: BTreeMap<(u64, String), String> = BTreeMap::new();
    for c in &candidates {
        let num = c.utility_id.parse::<u64>().unwrap_or(u64::MAX);
        firm_names
            .entry((num, c.utility_id.clone()))
            .or_insert_with(|| c.utility_name.clone());
    }

    let mut uid_to_firm_id: HashMap<String, usize> = HashMap::with_capacity(firm_names.len());
    let mut firms = Vec::with_capacity(firm_names.len());
    for (idx, ((_, uid), name)) in firm_names.into_iter().enumerate() {
        uid_to_firm_id.insert(uid, idx);
        firms.push(Firm {
            id: idx,
            name,
            is_strategic: true,
            forward_contract_mw: 0.0,
        });
    }

    let mut units = Vec::with_capacity(candidates.len());
    for mut c in candidates {
        c.unit.firm_id =
            *uid_to_firm_id
                .get(&c.utility_id)
                .ok_or(PowermktError::UnknownReference {
                    entity: "utility",
                    id: c.utility_id,
                })?;
        units.push(c.unit);
    }

    let fleet = Fleet { firms, units };
    fleet.validate()?;
    Ok(fleet)
}

fn default_heat_rate(fuel: FuelType, pm: PrimeMover) -> f64 {
    match (fuel, pm) {
        (FuelType::NaturalGas, PrimeMover::CombinedCycle) => 7.4,
        (FuelType::NaturalGas, PrimeMover::CombustionTurbine) => 10.8,
        (FuelType::NaturalGas, PrimeMover::SteamTurbine) => 10.4,
        (FuelType::NaturalGas, PrimeMover::InternalCombustion) => 9.2,
        (FuelType::Coal, _) => 10.5,
        (FuelType::Oil, PrimeMover::CombustionTurbine) => 11.5,
        (FuelType::Oil, _) => 10.8,
        (FuelType::Nuclear, _) => 10.4,
        _ => 0.0,
    }
}

/// Standard EIA/NERC-GADS variable O&M ($/MWh), EFOR, and EPA CO2 intensity (metric ton / MMBtu).
fn default_tech_params(fuel: FuelType, pm: PrimeMover) -> (f64, f64, f64) {
    match (fuel, pm) {
        (FuelType::NaturalGas, PrimeMover::CombinedCycle) => (2.50, 0.045, 0.05306),
        (FuelType::NaturalGas, PrimeMover::CombustionTurbine) => (4.50, 0.065, 0.05306),
        (FuelType::NaturalGas, PrimeMover::SteamTurbine) => (3.50, 0.080, 0.05306),
        (FuelType::NaturalGas, _) => (4.00, 0.060, 0.05306),
        (FuelType::Coal, _) => (4.50, 0.075, 0.09552),
        (FuelType::Oil, _) => (5.50, 0.085, 0.07315),
        (FuelType::Nuclear, _) => (2.30, 0.025, 0.0),
        _ => (0.0, 0.0, 0.0),
    }
}
