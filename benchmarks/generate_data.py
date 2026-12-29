#!/usr/bin/env python3
"""Deterministic generator for powermkt-rs benchmark and parity datasets.

Builds two self-contained unified CSV files in `benchmarks/data/` using REAL
US EIA Form 860 (Schedule 3, operable generators) and Form 923 (Generation
and Fuel Data) microdata from `$REAL_DATA_DIR`:

1. `benchmarks/data/parity.csv`:
   - 50 real operable Texas (TX) generators owned by the top 6 TX utilities,
     with realized EIA-923 plant-level net heat rates (falling back to
     EIA-923 technology medians only where needed).
   - 168 hourly observations (1 full week, 7 x 24h) with calibrated diurnal,
     weekly, and scarcity-peak demand, non-zero net imports, dynamic fuel
     price multipliers, forward contracts (BMS 2008), and one fringe firm
     so every BBW, PSI/RSI, BMS, elastic DWL, and Cournot code path is tested.

2. `benchmarks/data/scale.csv`:
   - 1,500 real operable US generators (largest by dependable capacity among
     units with direct EIA-923 plant/prime-mover/fuel heat rates in
     [5.0, 20.0] MMBtu/MWh).
   - 8,760 hourly observations (full non-leap year) with realistic diurnal,
     weekly, and seasonal load curves and oligopoly/scarcity wholesale prices.

Fixed RNG seed = 42. All CSV rows follow `powermkt`'s unified RFC-4180 schema
(`record_type` = `unit` or `hour`).
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# Fuel, O&M, EFOR, and EPA CO2 intensity parameters matching `powermkt_core::io`.
GAS_PRICE = 3.50
COAL_PRICE = 2.40
OIL_PRICE = 14.00
NUCLEAR_PRICE = 0.75
CARBON_PRICE = 12.00
MIN_HR = 5.0
MAX_HR = 20.0
DEFAULT_PRICE_CAP = 1000.0
DEFAULT_ELASTICITY = -0.2

HEADERS = [
    "record_type",
    "id",
    "firm_id",
    "firm_name",
    "is_strategic",
    "forward_contract_mw",
    "node_id",
    "capacity_mw",
    "min_load_mw",
    "heat_rate",
    "fuel_price",
    "variable_om",
    "emission_rate",
    "emission_price",
    "c2",
    "efor",
    "is_must_take",
    "hour",
    "gross_demand_mw",
    "must_take_mw",
    "net_imports_mw",
    "observed_price",
    "price_cap",
    "demand_elasticity",
    "fuel_price_multiplier",
]


def map_fuel_type(code: str) -> str:
    c = str(code).strip().upper()
    if c in {"NG", "BFG", "OG", "PG", "SGC"}:
        return "NaturalGas"
    if c in {"BIT", "SUB", "LIG", "RC", "WC", "ANT", "SC"}:
        return "Coal"
    if c in {"DFO", "RFO", "JF", "KER", "WO", "PC", "PET"}:
        return "Oil"
    if c == "NUC":
        return "Nuclear"
    if c == "WAT":
        return "Hydro"
    if c == "WND":
        return "Wind"
    if c == "SUN":
        return "Solar"
    if c in {"WDS", "WDL", "LFG", "OBG", "OBS", "OBL", "AB", "BLQ", "MSB", "SLW"}:
        return "Biomass"
    if c == "GEO":
        return "Geothermal"
    if c == "MWH":
        return "Storage"
    return "Other"


def map_prime_mover(code: str, fuel_type: str) -> str:
    if fuel_type == "Nuclear":
        return "NuclearSteam"
    c = str(code).strip().upper()
    if c in {"CA", "CS", "CT", "CC"}:
        return "CombinedCycle"
    if c == "GT":
        return "CombustionTurbine"
    if c == "ST":
        return "SteamTurbine"
    if c == "IC":
        return "InternalCombustion"
    if c in {"HY", "PS"}:
        return "HydroTurbine"
    if c in {"WT", "WS"}:
        return "WindTurbine"
    if c in {"PV", "CP"}:
        return "Photovoltaic"
    if c in {"BA", "CE", "FW"}:
        return "BatteryStorage"
    return "Other"


def default_tech_params(fuel_type: str, pm: str) -> tuple[float, float, float]:
    """Return (variable_om, efor, co2_ton_per_mmbtu)."""
    if fuel_type == "NaturalGas":
        if pm == "CombinedCycle":
            return (2.50, 0.045, 0.05306)
        if pm == "CombustionTurbine":
            return (4.50, 0.065, 0.05306)
        if pm == "SteamTurbine":
            return (3.50, 0.080, 0.05306)
        return (4.00, 0.060, 0.05306)
    if fuel_type == "Coal":
        return (4.50, 0.075, 0.09552)
    if fuel_type == "Oil":
        return (5.50, 0.085, 0.07315)
    if fuel_type == "Nuclear":
        return (2.30, 0.025, 0.0)
    return (0.0, 0.0, 0.0)


def default_heat_rate(fuel_type: str, pm: str) -> float:
    if fuel_type == "NaturalGas":
        if pm == "CombinedCycle":
            return 7.4
        if pm == "CombustionTurbine":
            return 10.8
        if pm == "SteamTurbine":
            return 10.4
        if pm == "InternalCombustion":
            return 9.2
        return 9.5
    if fuel_type == "Coal":
        return 10.5
    if fuel_type == "Oil":
        return 11.5 if pm == "CombustionTurbine" else 10.8
    if fuel_type == "Nuclear":
        return 10.4
    return 0.0


def fmt_num(val: float, digits: int = 6) -> str:
    """Format a float cleanly with fixed max decimals and stripped trailing zeros."""
    s = f"{float(val):.{digits}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in {"", "-0"} else s


def to_num_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def load_real_eia_joined(real_data_dir: Path) -> pd.DataFrame:
    p860 = real_data_dir / "eia_form860_generators_real.csv"
    p923 = real_data_dir / "eia_form923_gen_fuel_real.csv"
    if not p860.exists() or not p923.exists():
        raise FileNotFoundError(
            f"Missing EIA microdata in {real_data_dir}: expected "
            f"{p860.name} and {p923.name}"
        )

    # Detect optional leading title banner row in Form EIA-860.
    with p860.open("r", encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    skiprows = 0 if ("Utility ID" in first_line and "Plant Code" in first_line) else 1
    e860 = pd.read_csv(p860, skiprows=skiprows, low_memory=False)
    e923 = pd.read_csv(p923, low_memory=False)
    e923.columns = [c.replace("\n", " ").strip() for c in e923.columns]

    # Compute realized plant / prime-mover / fuel heat rates from EIA-923.
    e923["plant_str"] = e923["Plant Id"].astype(str).str.strip()
    e923["pm_str"] = e923["Reported Prime Mover"].astype(str).str.strip().str.upper()
    e923["fuel_str"] = (
        e923["Reported Fuel Type Code"].astype(str).str.strip().str.upper()
    )
    e923["mmbtu"] = to_num_series(e923["Elec Fuel Consumption MMBtu"]).fillna(0.0)
    e923["mwh"] = to_num_series(e923["Net Generation (Megawatthours)"]).fillna(0.0)

    agg = e923.groupby(["plant_str", "pm_str", "fuel_str"], as_index=False)[
        ["mmbtu", "mwh"]
    ].sum()
    agg = agg[(agg["mmbtu"] > 0.0) & (agg["mwh"] > 0.0)].copy()
    agg["hr_direct"] = agg["mmbtu"] / agg["mwh"]
    agg = agg[(agg["hr_direct"] >= MIN_HR) & (agg["hr_direct"] <= MAX_HR)].copy()
    agg["fuel_type"] = agg["fuel_str"].map(map_fuel_type)
    agg["prime_mover"] = [
        map_prime_mover(pm, ft) for pm, ft in zip(agg["pm_str"], agg["fuel_type"])
    ]

    tech_medians = (
        agg.groupby(["prime_mover", "fuel_type"])["hr_direct"].median().to_dict()
    )
    fuel_medians = agg.groupby("fuel_type")["hr_direct"].median().to_dict()

    # Filter operable EIA-860 generators with positive dependable capacity.
    status_col = e860["Status"].astype(str).str.strip().str.upper()
    op = e860[status_col == "OP"].copy()
    op["sum_cap"] = to_num_series(op["Summer Capacity (MW)"])
    op["np_cap"] = to_num_series(op["Nameplate Capacity (MW)"])
    op["capacity_mw"] = np.where(op["sum_cap"] > 0.0, op["sum_cap"], op["np_cap"])
    op = op[np.isfinite(op["capacity_mw"]) & (op["capacity_mw"] > 0.0)].copy()

    op["min_load_raw"] = to_num_series(op["Minimum Load (MW)"]).fillna(0.0)
    op["min_load_mw"] = np.clip(op["min_load_raw"], 0.0, op["capacity_mw"])

    op["plant_str"] = op["Plant Code"].astype(str).str.strip()
    op["plant_num"] = pd.to_numeric(op["plant_str"], errors="coerce").fillna(10**12)
    op["gen_str"] = op["Generator ID"].astype(str).str.strip()
    op["uid_str"] = op["Utility ID"].astype(str).str.strip()
    op = op[op["uid_str"] != ""].copy()
    op["uid_num"] = pd.to_numeric(op["uid_str"], errors="coerce").fillna(10**12)
    op["uname"] = op["Utility Name"].astype(str).str.strip()
    op["state_str"] = op["State"].astype(str).str.strip().str.upper()
    op["pm_str"] = op["Prime Mover"].astype(str).str.strip().str.upper()
    op["fuel_str"] = op["Energy Source 1"].astype(str).str.strip().str.upper()

    merged = op.merge(
        agg[["plant_str", "pm_str", "fuel_str", "hr_direct"]],
        on=["plant_str", "pm_str", "fuel_str"],
        how="left",
    )

    must_take_fuels = {
        "Nuclear",
        "Hydro",
        "Wind",
        "Solar",
        "Geothermal",
        "Biomass",
        "Storage",
    }

    fuel_types: list[str] = []
    prime_movers: list[str] = []
    is_must_take_list: list[bool] = []
    heat_rates: list[float] = []
    fuel_prices: list[float] = []
    voms: list[float] = []
    efors: list[float] = []
    emission_rates: list[float] = []
    direct_match: list[bool] = []

    for fuel_code, pm_code, hr_d in zip(
        merged["fuel_str"], merged["pm_str"], merged["hr_direct"]
    ):
        ft = map_fuel_type(fuel_code)
        pm = map_prime_mover(pm_code, ft)
        mt = ft in must_take_fuels
        has_direct = bool(pd.notna(hr_d))

        if mt and ft != "Nuclear":
            hr = 0.0
        elif has_direct:
            hr = float(hr_d)
        elif (pm, ft) in tech_medians:
            hr = float(tech_medians[(pm, ft)])
        elif ft in fuel_medians:
            hr = float(fuel_medians[ft])
        else:
            hr = default_heat_rate(ft, pm)

        if ft == "NaturalGas":
            fp = GAS_PRICE
        elif ft == "Coal":
            fp = COAL_PRICE
        elif ft == "Oil":
            fp = OIL_PRICE
        elif ft == "Nuclear":
            fp = NUCLEAR_PRICE
        else:
            fp = 0.0

        vom, efor, co2_mmbtu = default_tech_params(ft, pm)
        er = hr * co2_mmbtu

        fuel_types.append(ft)
        prime_movers.append(pm)
        is_must_take_list.append(mt)
        heat_rates.append(round(hr, 6))
        fuel_prices.append(round(fp, 6))
        voms.append(round(vom, 6))
        efors.append(round(efor, 6))
        emission_rates.append(round(er, 6))
        direct_match.append(has_direct)

    merged["fuel_type"] = fuel_types
    merged["prime_mover"] = prime_movers
    merged["is_must_take"] = is_must_take_list
    merged["heat_rate"] = heat_rates
    merged["fuel_price"] = fuel_prices
    merged["variable_om"] = voms
    merged["efor"] = efors
    merged["emission_rate"] = emission_rates
    merged["emission_price"] = CARBON_PRICE
    merged["capacity_mw"] = merged["capacity_mw"].round(6)
    merged["min_load_mw"] = np.minimum(
        merged["min_load_mw"].round(6), merged["capacity_mw"]
    )
    merged["c2"] = 0.0
    merged["has_direct_hr"] = direct_match
    return merged


def assign_unique_ids_and_firms(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)

    seen: dict[str, int] = {}
    unit_ids: list[str] = []
    for plant, gen in zip(out["plant_str"], out["gen_str"]):
        base = f"{plant}_{gen}"
        cnt = seen.get(base, 0) + 1
        seen[base] = cnt
        unit_ids.append(base if cnt == 1 else f"{base}_{cnt}")
    out["id"] = unit_ids

    # Contiguous integer firm_id ordered by numeric Utility ID.
    firms = (
        out[["uid_num", "uid_str", "uname"]]
        .drop_duplicates(subset=["uid_str"])
        .sort_values(["uid_num", "uid_str"])
        .reset_index(drop=True)
    )
    uid_to_fid = {uid: idx for idx, uid in enumerate(firms["uid_str"])}
    out["firm_id"] = out["uid_str"].map(uid_to_fid).astype(int)
    # Clean firm names without stray whitespace/newlines.
    out["firm_name"] = (
        out["uname"]
        .replace("", "Unknown Utility")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    out["node_id"] = 0
    return out


def competitive_clearing_price(
    caps: np.ndarray, mcs: np.ndarray, q_res: float, price_cap: float
) -> float:
    order = np.argsort(mcs, kind="mergesort")
    c_sorted = mcs[order]
    k_sorted = caps[order]
    cum = np.cumsum(k_sorted)
    if q_res <= 0.0:
        return float(c_sorted[0]) if len(c_sorted) > 0 else 0.0
    if len(cum) == 0 or q_res > cum[-1] + 1e-12 * max(cum[-1], 1.0):
        return float(max(price_cap, c_sorted[-1] if len(c_sorted) > 0 else 0.0))
    tol = 1e-12 * max(q_res, 1.0)
    idx = int(np.searchsorted(cum + tol, q_res, side="left"))
    idx = min(idx, len(c_sorted) - 1)
    return float(c_sorted[idx])


def build_parity_dataset(joined: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """50 real operable TX units across top 6 TX utilities x 168 hours (1 week)."""
    tx_direct = joined[(joined["state_str"] == "TX") & joined["has_direct_hr"]].copy()
    top_utils = (
        tx_direct.groupby("uid_str")["capacity_mw"]
        .sum()
        .sort_values(ascending=False)
        .head(6)
        .index.tolist()
    )
    pool = tx_direct[tx_direct["uid_str"].isin(top_utils)].copy()
    # Deterministically select 46 largest dispatchable thermal + all nuclear (4 units) = 50 real units.
    nuc = pool[pool["is_must_take"]].sort_values(
        ["capacity_mw", "plant_num", "gen_str"], ascending=[False, True, True]
    )
    therm = pool[~pool["is_must_take"]].sort_values(
        ["capacity_mw", "plant_num", "gen_str"], ascending=[False, True, True]
    )
    n_mt = min(len(nuc), 4)
    sel = pd.concat([nuc.head(n_mt), therm.head(50 - n_mt)], ignore_index=True)
    sel = sel.sort_values(["plant_num", "plant_str", "gen_str"]).reset_index(drop=True)
    units = assign_unique_ids_and_firms(sel)

    # Mark smallest firm by dispatchable capacity as competitive fringe (`is_strategic = false`),
    # and assign realistic BMS (2008) forward contracts to top 3 strategic utilities.
    disp = units[~units["is_must_take"]]
    firm_disp = disp.groupby("firm_id")["capacity_mw"].sum().sort_values(ascending=False)
    fringe_fid = int(firm_disp.index[-1])
    contract_shares: dict[int, float] = {}
    for rank, fid in enumerate(firm_disp.index[:-1]):
        contract_shares[int(fid)] = [0.22, 0.14, 0.08, 0.04, 0.0][min(rank, 4)]

    units["is_strategic"] = units["firm_id"] != fringe_fid
    units["forward_contract_mw"] = [
        round(float(firm_disp.get(fid, 0.0)) * contract_shares.get(fid, 0.0), 6)
        if fid != fringe_fid
        else 0.0
        for fid in units["firm_id"]
    ]

    # Calibrate 168 hourly observations exercising interior, pivotal (RSI < 1.0),
    # CAISO warning (RSI < 1.10), dynamic fuel multiplier, and 2 scarcity hours.
    disp_units = units[~units["is_must_take"]]
    disp_cap = float(disp_units["capacity_mw"].sum())
    mt_cap = float(units[units["is_must_take"]]["capacity_mw"].sum())
    caps = disp_units["capacity_mw"].to_numpy()
    max_firm_cap = float(firm_disp.iloc[0])

    # Target residual demand ranging from 0.42*K (unconstrained) to 1.015*K (scarcity peak).
    n_hours = 168
    hours_rows = []
    for h in range(n_hours):
        diurnal = 0.5 * (1.0 - np.cos(2.0 * np.pi * (h + 3.0) / 24.0))
        weekly = 0.06 * np.sin(2.0 * np.pi * h / 168.0)
        noise = rng.normal(0.0, 0.025)
        load_frac = float(np.clip(0.46 + 0.40 * diurnal + weekly + noise, 0.40, 0.94))
        # Ensure two clean shortage/scarcity hours on peak afternoons (hours 62 and 110).
        if h == 62:
            load_frac = 1.012
        elif h == 110:
            load_frac = 1.006
        # Ensure one hour slightly above pivotal threshold (RSI just below 1.0).
        elif h == 38:
            load_frac = max(load_frac, (disp_cap - max_firm_cap + 120.0) / disp_cap)

        res_load = round(disp_cap * load_frac, 4)
        mt_gen = round(mt_cap * (0.82 + 0.10 * np.cos(2.0 * np.pi * h / 24.0)), 4)
        net_imp = round(float(rng.normal(0.0, 120.0)), 4)
        gross_load = round(res_load + mt_gen + net_imp, 4)
        # Recompute exact residual from rounded CSV entries so prices reflect CSV reality.
        exact_res = gross_load - mt_gen - net_imp

        # Apply modest dynamic fuel price multiplier in ~25% of hours (peak days) to test stack re-sorting.
        fmult = round(1.0 + 0.14 * np.sin(np.pi * (h - 48) / 24.0), 4) if (48 <= h < 72 or 120 <= h < 144) else 1.0
        mc_h = (
            disp_units["heat_rate"].to_numpy() * (disp_units["fuel_price"].to_numpy() * fmult)
            + disp_units["variable_om"].to_numpy()
            + disp_units["emission_rate"].to_numpy() * disp_units["emission_price"].to_numpy()
        )
        p_comp = competitive_clearing_price(caps, mc_h, exact_res, DEFAULT_PRICE_CAP)

        # Observed wholesale price = competitive price + realistic oligopoly markup + noise.
        tightness = float(np.clip((load_frac - 0.50) / 0.46, 0.0, 1.0))
        markup = 3.5 + 32.0 * (tightness**2) + max(0.0, float(rng.normal(2.0, 2.5)))
        obs_p = round(min(DEFAULT_PRICE_CAP, p_comp + markup), 4)
        if exact_res > disp_cap:
            obs_p = DEFAULT_PRICE_CAP

        hours_rows.append(
            {
                "hour": h,
                "gross_demand_mw": gross_load,
                "must_take_mw": mt_gen,
                "net_imports_mw": net_imp,
                "observed_price": obs_p,
                "price_cap": DEFAULT_PRICE_CAP,
                "demand_elasticity": DEFAULT_ELASTICITY,
                "fuel_price_multiplier": fmult,
            }
        )

    return units, pd.DataFrame(hours_rows)


def build_scale_dataset(joined: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1,500 real operable US units (direct EIA-923 heat rates) x 8,760 hours."""
    matched = joined[joined["has_direct_hr"]].copy()
    sel = (
        matched.sort_values(
            ["capacity_mw", "plant_num", "gen_str"], ascending=[False, True, True]
        )
        .head(1500)
        .sort_values(["plant_num", "plant_str", "gen_str"])
        .reset_index(drop=True)
    )
    if len(sel) != 1500:
        raise RuntimeError(f"Expected 1500 matched EIA units, got {len(sel)}")

    units = assign_unique_ids_and_firms(sel)
    disp = units[~units["is_must_take"]]
    firm_disp = disp.groupby("firm_id")["capacity_mw"].sum().sort_values(ascending=False)
    # Assign forward contracts to top 10 largest utilities (BMS 2008).
    contract_shares: dict[int, float] = {}
    for rank, fid in enumerate(firm_disp.head(10).index):
        contract_shares[int(fid)] = max(0.05, 0.25 - 0.02 * rank)

    units["is_strategic"] = True
    units["forward_contract_mw"] = [
        round(float(firm_disp.get(fid, 0.0)) * contract_shares.get(fid, 0.0), 4)
        for fid in units["firm_id"]
    ]

    disp_cap = float(disp["capacity_mw"].sum())
    mt_cap = float(units[units["is_must_take"]]["capacity_mw"].sum())
    mcs = (
        disp["heat_rate"].to_numpy() * disp["fuel_price"].to_numpy()
        + disp["variable_om"].to_numpy()
        + disp["emission_rate"].to_numpy() * disp["emission_price"].to_numpy()
    )
    caps = disp["capacity_mw"].to_numpy()
    order = np.argsort(mcs, kind="mergesort")
    c_sorted = mcs[order]
    cum_sorted = np.cumsum(caps[order])

    # 8,760 hourly observations (non-leap year) with diurnal, weekly, and seasonal cycles.
    # Keep fuel_price_multiplier = 1.0 so BBW uses the static sorted-stack fast path cleanly.
    h = np.arange(8760, dtype=np.float64)
    diurnal = 0.5 * (1.0 - np.cos(2.0 * np.pi * (h + 3.0) / 24.0))
    weekly = 0.045 * np.sin(2.0 * np.pi * h / 168.0)
    seasonal = 0.085 * np.cos(2.0 * np.pi * (h - 4680.0) / 8760.0)  # Summer peak
    noise = rng.normal(0.0, 0.02, size=8760)
    load_frac = np.clip(0.45 + 0.36 * diurnal + weekly + seasonal + noise, 0.35, 0.96)
    res_load = np.round(disp_cap * load_frac, 2)
    mt_gen = np.round(
        mt_cap * (0.80 + 0.08 * np.cos(2.0 * np.pi * h / 24.0) + 0.05 * np.sin(2.0 * np.pi * h / 8760.0)),
        2,
    )
    net_imp = np.zeros(8760, dtype=np.float64)
    gross_load = np.round(res_load + mt_gen, 2)
    exact_res = gross_load - mt_gen

    # Vectorized competitive price for realistic observed price baseline.
    tol = 1e-12 * np.maximum(exact_res, 1.0)
    idx = np.searchsorted(cum_sorted, exact_res - tol, side="left")
    idx = np.clip(idx, 0, len(c_sorted) - 1)
    p_comp = np.where(exact_res > cum_sorted[-1], DEFAULT_PRICE_CAP, c_sorted[idx])

    tightness = np.clip((load_frac - 0.50) / 0.46, 0.0, 1.0)
    markup = 2.5 + 38.0 * (tightness**2) + np.abs(rng.normal(2.0, 3.0, size=8760))
    obs_p = np.round(np.minimum(DEFAULT_PRICE_CAP, p_comp + markup), 2)

    hours = pd.DataFrame(
        {
            "hour": np.arange(8760, dtype=int),
            "gross_demand_mw": gross_load,
            "must_take_mw": mt_gen,
            "net_imports_mw": net_imp,
            "observed_price": obs_p,
            "price_cap": np.full(8760, DEFAULT_PRICE_CAP),
            "demand_elasticity": np.full(8760, DEFAULT_ELASTICITY),
            "fuel_price_multiplier": np.ones(8760),
        }
    )
    return units, hours


def write_unified_csv(path: Path, units: pd.DataFrame, hours: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADERS)

        for row in units.itertuples(index=False):
            writer.writerow(
                [
                    "unit",
                    row.id,
                    int(row.firm_id),
                    row.firm_name,
                    "true" if row.is_strategic else "false",
                    fmt_num(row.forward_contract_mw, 4),
                    int(row.node_id),
                    fmt_num(row.capacity_mw, 4),
                    fmt_num(row.min_load_mw, 4),
                    fmt_num(row.heat_rate, 6),
                    fmt_num(row.fuel_price, 4),
                    fmt_num(row.variable_om, 4),
                    fmt_num(row.emission_rate, 6),
                    fmt_num(row.emission_price, 4),
                    fmt_num(row.c2, 6),
                    fmt_num(row.efor, 4),
                    "true" if row.is_must_take else "false",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )

        for row in hours.itertuples(index=False):
            writer.writerow(
                [
                    "hour",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    int(row.hour),
                    fmt_num(row.gross_demand_mw, 4),
                    fmt_num(row.must_take_mw, 4),
                    fmt_num(row.net_imports_mw, 4),
                    fmt_num(row.observed_price, 4),
                    fmt_num(row.price_cap, 2),
                    fmt_num(row.demand_elasticity, 4),
                    fmt_num(row.fuel_price_multiplier, 4),
                ]
            )


def main() -> None:
    real_dir_env = os.environ.get("REAL_DATA_DIR", "").strip()
    if not real_dir_env:
        print("ERROR: REAL_DATA_DIR environment variable is not set.", file=sys.stderr)
        sys.exit(1)
    real_dir = Path(real_dir_env)
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "benchmarks" / "data"

    rng = np.random.default_rng(SEED)
    joined = load_real_eia_joined(real_dir)

    parity_units, parity_hours = build_parity_dataset(joined, rng)
    scale_units, scale_hours = build_scale_dataset(joined, rng)

    parity_path = out_dir / "parity.csv"
    scale_path = out_dir / "scale.csv"
    write_unified_csv(parity_path, parity_units, parity_hours)
    write_unified_csv(scale_path, scale_units, scale_hours)

    print(
        f"parity.csv: {len(parity_units)} real TX units, {parity_units['firm_id'].nunique()} firms, "
        f"{len(parity_hours)} hours, {parity_units['is_must_take'].sum()} must-take, "
        f"direct_hr={int(parity_units['has_direct_hr'].sum())}/{len(parity_units)}, "
        f"size={parity_path.stat().st_size / 1024:.1f} KB"
    )
    print(
        f"scale.csv : {len(scale_units)} real US units, {scale_units['firm_id'].nunique()} firms, "
        f"{len(scale_hours)} hours, {scale_units['is_must_take'].sum()} must-take, "
        f"direct_hr={int(scale_units['has_direct_hr'].sum())}/{len(scale_units)}, "
        f"size={scale_path.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
