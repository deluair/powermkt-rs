//! Core domain types shared across BBW, PSI/RSI, SFE, and Cournot-Nash estimators.

use std::collections::HashSet;
use std::fmt;

use crate::error::{PowermktError, Result};

/// Primary fuel category of a generating unit (mapped from EIA Energy Source codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FuelType {
    /// Natural gas (`NG`).
    NaturalGas,
    /// Bituminous, subbituminous, lignite, or refined coal (`BIT`, `SUB`, `LIG`, `RC`, `WC`).
    Coal,
    /// Distillate, residual, or jet petroleum liquids (`DFO`, `RFO`, `JF`, `KER`, `WO`, `PC`).
    Oil,
    /// Nuclear fission (`NUC`).
    Nuclear,
    /// Conventional hydroelectric or pumped storage (`WAT`).
    Hydro,
    /// Wind (`WND`).
    Wind,
    /// Solar photovoltaic or thermal (`SUN`).
    Solar,
    /// Wood, landfill gas, or municipal biomass (`WDS`, `LFG`, `OBG`, `AB`).
    Biomass,
    /// Geothermal (`GEO`).
    Geothermal,
    /// Battery or flywheel storage (`MWH`).
    Storage,
    /// Unclassified or other fuel source.
    Other,
}

impl FuelType {
    /// Map a standard US EIA Energy Source code to a [`FuelType`].
    pub fn from_eia_code(code: &str) -> Self {
        match code.trim().to_ascii_uppercase().as_str() {
            "NG" | "BFG" | "OG" | "PG" | "SGC" => Self::NaturalGas,
            "BIT" | "SUB" | "LIG" | "RC" | "WC" | "ANT" | "SC" => Self::Coal,
            "DFO" | "RFO" | "JF" | "KER" | "WO" | "PC" | "PET" => Self::Oil,
            "NUC" => Self::Nuclear,
            "WAT" => Self::Hydro,
            "WND" => Self::Wind,
            "SUN" => Self::Solar,
            "WDS" | "WDL" | "LFG" | "OBG" | "OBS" | "OBL" | "AB" | "BLQ" | "MSB" | "SLW" => {
                Self::Biomass
            }
            "GEO" => Self::Geothermal,
            "MWH" => Self::Storage,
            _ => Self::Other,
        }
    }
}

impl fmt::Display for FuelType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::NaturalGas => "NaturalGas",
            Self::Coal => "Coal",
            Self::Oil => "Oil",
            Self::Nuclear => "Nuclear",
            Self::Hydro => "Hydro",
            Self::Wind => "Wind",
            Self::Solar => "Solar",
            Self::Biomass => "Biomass",
            Self::Geothermal => "Geothermal",
            Self::Storage => "Storage",
            Self::Other => "Other",
        };
        f.write_str(label)
    }
}

/// Prime mover technology (mapped from EIA Prime Mover codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrimeMover {
    /// Combined-cycle gas turbine (`CA`, `CS`, `CT` in CC block, `CC`).
    CombinedCycle,
    /// Simple-cycle combustion / gas turbine (`GT`).
    CombustionTurbine,
    /// Conventional steam turbine (`ST`).
    SteamTurbine,
    /// Reciprocating internal combustion engine (`IC`).
    InternalCombustion,
    /// Hydraulic turbine (`HY`, `PS`).
    HydroTurbine,
    /// Wind turbine (`WT`, `WS`).
    WindTurbine,
    /// Solar photovoltaic (`PV`, `CP`).
    Photovoltaic,
    /// Nuclear steam unit.
    NuclearSteam,
    /// Battery energy storage (`BA`, `CE`, `FW`).
    BatteryStorage,
    /// Other prime mover.
    Other,
}

impl PrimeMover {
    /// Map a standard US EIA Prime Mover code to a [`PrimeMover`].
    pub fn from_eia_code(code: &str) -> Self {
        match code.trim().to_ascii_uppercase().as_str() {
            "CA" | "CS" | "CT" | "CC" => Self::CombinedCycle,
            "GT" => Self::CombustionTurbine,
            "ST" => Self::SteamTurbine,
            "IC" => Self::InternalCombustion,
            "HY" | "PS" => Self::HydroTurbine,
            "WT" | "WS" => Self::WindTurbine,
            "PV" | "CP" => Self::Photovoltaic,
            "BA" | "CE" | "FW" => Self::BatteryStorage,
            _ => Self::Other,
        }
    }
}

/// Market participant owning a portfolio of generating units.
#[derive(Debug, Clone, PartialEq)]
pub struct Firm {
    /// Zero-based contiguous firm identifier.
    pub id: usize,
    /// Human-readable utility or IPP name.
    pub name: String,
    /// Whether the firm behaves strategically (`true`) or as a price-taking competitive fringe (`false`).
    pub is_strategic: bool,
    /// Baseline hourly forward contract or native-load obligation `q_f^c >= 0` (MW, BMS 2008).
    pub forward_contract_mw: f64,
}

impl Firm {
    /// Validate firm fields for finiteness and non-negativity.
    pub fn validate(&self) -> Result<()> {
        PowermktError::check_finite(
            self.forward_contract_mw,
            "Firm::forward_contract_mw",
            self.id,
        )?;
        if self.forward_contract_mw < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "forward_contract_mw",
                value: self.forward_contract_mw,
                reason: "forward contract position must be non-negative",
            });
        }
        Ok(())
    }
}

/// Individual electric generating unit in a wholesale electricity market fleet.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorUnit {
    /// Unique generator identifier (e.g., `"plant_gen"`).
    pub id: String,
    /// Owning firm identifier matching [`Firm::id`].
    pub firm_id: usize,
    /// Electrical network bus/node index (`0` for single-node markets).
    pub node_id: usize,
    /// Dependable generation capacity `K_i >= 0` (MW).
    pub capacity_mw: f64,
    /// Minimum stable operating load `K_i^min in [0, K_i]` (MW).
    pub min_load_mw: f64,
    /// Net heat rate `h_i >= 0` (MMBtu / MWh).
    pub heat_rate_mmbtu_per_mwh: f64,
    /// Baseline delivered fuel price `p_i^fuel >= 0` ($ / MMBtu).
    pub fuel_price_per_mmbtu: f64,
    /// Variable O&M cost `VOM_i >= 0` ($ / MWh).
    pub variable_om_per_mwh: f64,
    /// Emissions intensity `e_i >= 0` (metric tons / MWh).
    pub emission_rate_ton_per_mwh: f64,
    /// Emissions allowance price `tau_e >= 0` ($ / metric ton).
    pub emission_price_per_ton: f64,
    /// Quadratic cost slope `c_{2,i} >= 0` ($ / MWh^2; `0.0` for constant-MC thermal steps).
    pub marginal_cost_slope: f64,
    /// Equivalent Forced Outage Rate `phi_i in [0, 1)` (BBW 2002).
    pub efor: f64,
    /// Whether the unit is non-strategic must-take output (nuclear, run-of-river hydro, wind/solar).
    pub is_must_take: bool,
    /// Primary fuel type.
    pub fuel_type: FuelType,
    /// Prime mover technology.
    pub prime_mover: PrimeMover,
}

impl GeneratorUnit {
    /// Validate all numeric parameters and domain bounds on this generator.
    pub fn validate(&self, idx: usize) -> Result<()> {
        let checks = [
            ("capacity_mw", self.capacity_mw),
            ("min_load_mw", self.min_load_mw),
            ("heat_rate_mmbtu_per_mwh", self.heat_rate_mmbtu_per_mwh),
            ("fuel_price_per_mmbtu", self.fuel_price_per_mmbtu),
            ("variable_om_per_mwh", self.variable_om_per_mwh),
            ("emission_rate_ton_per_mwh", self.emission_rate_ton_per_mwh),
            ("emission_price_per_ton", self.emission_price_per_ton),
            ("marginal_cost_slope", self.marginal_cost_slope),
            ("efor", self.efor),
        ];
        for (name, val) in checks {
            PowermktError::check_finite(val, name, idx)?;
        }
        if self.capacity_mw < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "capacity_mw",
                value: self.capacity_mw,
                reason: "generator capacity must be non-negative",
            });
        }
        if self.min_load_mw < 0.0 || self.min_load_mw > self.capacity_mw {
            return Err(PowermktError::InvalidParameter {
                name: "min_load_mw",
                value: self.min_load_mw,
                reason: "minimum load must lie in [0, capacity_mw]",
            });
        }
        if self.heat_rate_mmbtu_per_mwh < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "heat_rate_mmbtu_per_mwh",
                value: self.heat_rate_mmbtu_per_mwh,
                reason: "heat rate must be non-negative",
            });
        }
        if self.fuel_price_per_mmbtu < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "fuel_price_per_mmbtu",
                value: self.fuel_price_per_mmbtu,
                reason: "fuel price must be non-negative",
            });
        }
        if self.variable_om_per_mwh < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "variable_om_per_mwh",
                value: self.variable_om_per_mwh,
                reason: "variable O&M cost must be non-negative",
            });
        }
        if self.emission_rate_ton_per_mwh < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "emission_rate_ton_per_mwh",
                value: self.emission_rate_ton_per_mwh,
                reason: "emission rate must be non-negative",
            });
        }
        if self.emission_price_per_ton < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "emission_price_per_ton",
                value: self.emission_price_per_ton,
                reason: "emission price must be non-negative",
            });
        }
        if self.marginal_cost_slope < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "marginal_cost_slope",
                value: self.marginal_cost_slope,
                reason: "quadratic marginal cost slope must be non-negative",
            });
        }
        if !(0.0..1.0).contains(&self.efor) {
            return Err(PowermktError::InvalidParameter {
                name: "efor",
                value: self.efor,
                reason: "EFOR must lie in [0.0, 1.0)",
            });
        }
        Ok(())
    }

    /// Constant marginal cost intercept `c_{1,i} = h_i * p_fuel + VOM_i + e_i * tau_e` ($/MWh).
    pub fn marginal_cost_intercept(&self) -> f64 {
        self.heat_rate_mmbtu_per_mwh * self.fuel_price_per_mmbtu
            + self.variable_om_per_mwh
            + self.emission_rate_ton_per_mwh * self.emission_price_per_ton
    }

    /// Marginal cost intercept evaluated under an hourly fuel price multiplier and optional carbon price override.
    pub fn marginal_cost_intercept_at(
        &self,
        fuel_multiplier: f64,
        carbon_price_override: Option<f64>,
    ) -> f64 {
        let tau = carbon_price_override.unwrap_or(self.emission_price_per_ton);
        self.heat_rate_mmbtu_per_mwh * (self.fuel_price_per_mmbtu * fuel_multiplier)
            + self.variable_om_per_mwh
            + self.emission_rate_ton_per_mwh * tau
    }

    /// Marginal cost `C'_i(q) = c_{1,i} + c_{2,i} * q` ($/MWh) at output `q_mw`.
    pub fn marginal_cost_at(&self, q_mw: f64) -> f64 {
        self.marginal_cost_intercept() + self.marginal_cost_slope * q_mw
    }

    /// Total variable production cost `C_i(q) = c_{1,i} * q + 0.5 * c_{2,i} * q^2` ($/h).
    pub fn total_cost(&self, q_mw: f64) -> f64 {
        self.marginal_cost_intercept() * q_mw + 0.5 * self.marginal_cost_slope * q_mw * q_mw
    }

    /// Expected available capacity `(1 - EFOR_i) * K_i` (MW).
    pub fn derated_capacity_mw(&self) -> f64 {
        (1.0 - self.efor) * self.capacity_mw
    }
}

/// Complete validated generating fleet and firm ownership table.
#[derive(Debug, Clone, PartialEq)]
pub struct Fleet {
    /// Firms indexed `0..firms.len()`.
    pub firms: Vec<Firm>,
    /// Generating units in the market.
    pub units: Vec<GeneratorUnit>,
}

impl Fleet {
    /// Validate firm indexing, generator parameters, unique IDs, and ownership references.
    pub fn validate(&self) -> Result<()> {
        if self.firms.is_empty() {
            return Err(PowermktError::EmptyInput {
                context: "Fleet::firms",
            });
        }
        if self.units.is_empty() {
            return Err(PowermktError::EmptyInput {
                context: "Fleet::units",
            });
        }
        for (idx, firm) in self.firms.iter().enumerate() {
            if firm.id != idx {
                return Err(PowermktError::InvalidDomain {
                    message: format!(
                        "firm at index {idx} has non-contiguous id {}; expected {idx}",
                        firm.id
                    ),
                });
            }
            firm.validate()?;
        }

        let mut seen_ids = HashSet::with_capacity(self.units.len());
        for (idx, unit) in self.units.iter().enumerate() {
            if !seen_ids.insert(unit.id.as_str()) {
                return Err(PowermktError::DuplicateId {
                    entity: "generator",
                    id: unit.id.clone(),
                });
            }
            if unit.firm_id >= self.firms.len() {
                return Err(PowermktError::UnknownReference {
                    entity: "firm",
                    id: unit.firm_id.to_string(),
                });
            }
            unit.validate(idx)?;
        }
        Ok(())
    }

    /// Sum of dependable nameplate capacity across all units (MW).
    pub fn total_capacity_mw(&self) -> f64 {
        self.units.iter().map(|u| u.capacity_mw).sum()
    }

    /// Sum of dependable capacity across dispatchable (`!is_must_take`) units (MW).
    pub fn dispatchable_capacity_mw(&self) -> f64 {
        self.units
            .iter()
            .filter(|u| !u.is_must_take)
            .map(|u| u.capacity_mw)
            .sum()
    }

    /// Return references to all generators owned by `firm_id`.
    pub fn firm_units(&self, firm_id: usize) -> Vec<&GeneratorUnit> {
        self.units.iter().filter(|u| u.firm_id == firm_id).collect()
    }
}

/// Hourly wholesale market observation (up to 8,760+ hours per year).
#[derive(Debug, Clone, PartialEq)]
pub struct MarketHour {
    /// Zero-based hour index `t`.
    pub hour: usize,
    /// Total system gross load `Q_t^gross` (MW).
    pub gross_demand_mw: f64,
    /// Non-strategic must-take generation `Q_t^mt` (MW).
    pub must_take_mw: f64,
    /// Net external imports `Q_t^imp` (MW; negative for net exports).
    pub net_imports_mw: f64,
    /// Observed wholesale market clearing price `P_t^obs` ($/MWh).
    pub observed_price: f64,
    /// Optional hour-specific administrative price cap / VOLL ($/MWh).
    pub price_cap: Option<f64>,
    /// Optional hour-specific constant price elasticity of demand `epsilon_t <= 0`.
    pub demand_elasticity: Option<f64>,
    /// Multiplicative scaling applied to baseline fuel prices in this hour (default `1.0`).
    pub fuel_price_multiplier: f64,
    /// Optional hour-specific carbon/emissions price override ($/metric ton).
    pub carbon_price_override: Option<f64>,
    /// Optional per-firm forward contract override for this hour (MW, length `F`).
    pub firm_contracts_mw: Option<Vec<f64>>,
}

impl MarketHour {
    /// Construct a standard single-zone hourly observation with default multipliers.
    pub fn new(
        hour: usize,
        gross_demand_mw: f64,
        must_take_mw: f64,
        net_imports_mw: f64,
        observed_price: f64,
    ) -> Self {
        Self {
            hour,
            gross_demand_mw,
            must_take_mw,
            net_imports_mw,
            observed_price,
            price_cap: None,
            demand_elasticity: None,
            fuel_price_multiplier: 1.0,
            carbon_price_override: None,
            firm_contracts_mw: None,
        }
    }

    /// Net residual demand served by the dispatchable fleet `Q_t^res = Q_gross - Q_mt - Q_imp` (MW).
    pub fn residual_demand_mw(&self) -> f64 {
        self.gross_demand_mw - self.must_take_mw - self.net_imports_mw
    }

    /// Validate all numeric fields of this hourly observation.
    pub fn validate(&self, idx: usize) -> Result<()> {
        PowermktError::check_finite(self.gross_demand_mw, "MarketHour::gross_demand_mw", idx)?;
        PowermktError::check_finite(self.must_take_mw, "MarketHour::must_take_mw", idx)?;
        PowermktError::check_finite(self.net_imports_mw, "MarketHour::net_imports_mw", idx)?;
        PowermktError::check_finite(self.observed_price, "MarketHour::observed_price", idx)?;
        PowermktError::check_finite(
            self.fuel_price_multiplier,
            "MarketHour::fuel_price_multiplier",
            idx,
        )?;
        if self.fuel_price_multiplier < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "fuel_price_multiplier",
                value: self.fuel_price_multiplier,
                reason: "fuel price multiplier must be non-negative",
            });
        }
        if let Some(cap) = self.price_cap {
            PowermktError::check_finite(cap, "MarketHour::price_cap", idx)?;
            if cap < 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name: "price_cap",
                    value: cap,
                    reason: "price cap must be non-negative",
                });
            }
        }
        if let Some(eps) = self.demand_elasticity {
            PowermktError::check_finite(eps, "MarketHour::demand_elasticity", idx)?;
            if eps > 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name: "demand_elasticity",
                    value: eps,
                    reason: "own-price demand elasticity must be non-positive",
                });
            }
        }
        if let Some(tau) = self.carbon_price_override {
            PowermktError::check_finite(tau, "MarketHour::carbon_price_override", idx)?;
            if tau < 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name: "carbon_price_override",
                    value: tau,
                    reason: "carbon price override must be non-negative",
                });
            }
        }
        if let Some(contracts) = &self.firm_contracts_mw {
            for (f_idx, &q_c) in contracts.iter().enumerate() {
                PowermktError::check_finite(q_c, "MarketHour::firm_contracts_mw", f_idx)?;
                if q_c < 0.0 {
                    return Err(PowermktError::InvalidParameter {
                        name: "firm_contracts_mw",
                        value: q_c,
                        reason: "forward contract position must be non-negative",
                    });
                }
            }
        }
        Ok(())
    }
}
