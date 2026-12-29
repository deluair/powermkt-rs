#!/usr/bin/env python3
"""Independent vectorized Python (NumPy/SciPy) oracle and benchmark for powermkt-rs.

Implements from scratch:
1. Borenstein, Bushnell & Wolak (2002, AER) competitive merit-order benchmark
   (full capacity, EFOR-derated, and chunked vectorized Monte Carlo outages),
   three-way markup decomposition, constant-elasticity Harberger DWL,
   Newey-West HAC / CR1 inference, and circular moving-block bootstrap.
2. Pivotal Supplier Index (PSI), Residual Supply Index (RSI), k-pivotal / TPS,
   HHI, BMS (2008) contract-adjusted screens, Sheffrin (2002) OLS regression
   (HC1, HAC, CR1), Welch two-sample t-test, and permutation test.
3. Transmission-constrained Cournot-Nash oligopoly equilibrium:
   - Single-node multi-unit Cournot via vectorized water-filling best-response
   - Multi-node DC-OPF PTDF (`np.linalg.solve`) + independent Lemke pivoting
     for POOLCO arbitrage, Competitive DC-OPF, and Bilateral no-arbitrage.
4. Klemperer-Meyer (1989) / Green-Newbery (1992) asymmetric SFE:
   - Exact closed-form linear SFE via `scipy.optimize.brentq`
   - Coupled Sherman-Morrison ODE via `scipy.integrate.solve_ivp(..., "RK45")`
   - Shock market clearing via `scipy.optimize.brentq`.

Writes benchmark timing + peak RSS JSON to `benchmarks/python_results.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import optimize, stats
from scipy.integrate import solve_ivp


@dataclass
class MarketData:
    unit_ids: list[str]
    firm_ids: np.ndarray  # contiguous 0..F-1, shape (G,)
    firm_names: list[str]
    firm_is_strategic: np.ndarray  # shape (F,), bool
    firm_forward_mw: np.ndarray  # shape (F,), float64
    node_ids: np.ndarray  # shape (G,), int64
    capacity_mw: np.ndarray  # shape (G,), float64
    min_load_mw: np.ndarray  # shape (G,), float64
    heat_rate: np.ndarray  # shape (G,), float64
    fuel_price: np.ndarray  # shape (G,), float64
    variable_om: np.ndarray  # shape (G,), float64
    emission_rate: np.ndarray  # shape (G,), float64
    emission_price: np.ndarray  # shape (G,), float64
    c2: np.ndarray  # shape (G,), float64
    efor: np.ndarray  # shape (G,), float64
    is_must_take: np.ndarray  # shape (G,), bool
    hours: np.ndarray  # shape (T,), int64
    gross_demand_mw: np.ndarray  # shape (T,), float64
    must_take_mw: np.ndarray  # shape (T,), float64
    net_imports_mw: np.ndarray  # shape (T,), float64
    observed_price: np.ndarray  # shape (T,), float64
    price_cap: np.ndarray  # shape (T,), float64
    has_price_cap: np.ndarray  # shape (T,), bool
    demand_elasticity: np.ndarray  # shape (T,), float64
    has_elasticity: np.ndarray  # shape (T,), bool
    fuel_price_multiplier: np.ndarray  # shape (T,), float64

    @property
    def num_units(self) -> int:
        return len(self.unit_ids)

    @property
    def num_firms(self) -> int:
        return len(self.firm_names)

    @property
    def num_hours(self) -> int:
        return len(self.hours)

    @property
    def residual_demand_mw(self) -> np.ndarray:
        return self.gross_demand_mw - self.must_take_mw - self.net_imports_mw

    @property
    def dispatchable_capacity_mw(self) -> float:
        return float(self.capacity_mw[~self.is_must_take].sum())

    def base_c1(self) -> np.ndarray:
        return (
            self.heat_rate * self.fuel_price
            + self.variable_om
            + self.emission_rate * self.emission_price
        )


def _parse_bool(raw: str, default: bool) -> bool:
    s = raw.strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
        return False
    return default


def _parse_float(raw: str, default: float = 0.0) -> float:
    s = raw.strip().replace(",", "")
    return float(s) if s else default


def load_unified_csv(path: Path) -> MarketData:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {path}")
        hdr = {h.strip().lower(): h for h in reader.fieldnames}

        def col(*aliases: str) -> str | None:
            for a in aliases:
                if a.lower() in hdr:
                    return hdr[a.lower()]
            return None

        c_type = col("record_type", "row_type")
        if c_type is None:
            raise ValueError(f"Unified CSV missing record_type column: {path}")

        c_id = col("id", "unit_id", "generator_id")
        c_fid = col("firm_id", "utility_id")
        c_fname = col("firm_name", "utility_name")
        c_strat = col("is_strategic")
        c_fc = col("forward_contract_mw", "contract_mw")
        c_node = col("node_id", "bus_id")
        c_cap = col("capacity_mw", "capacity")
        c_min = col("min_load_mw")
        c_hr = col("heat_rate_mmbtu_per_mwh", "heat_rate")
        c_fp = col("fuel_price_per_mmbtu", "fuel_price")
        c_vom = col("variable_om_per_mwh", "variable_om", "vom")
        c_er = col("emission_rate_ton_per_mwh", "emission_rate")
        c_ep = col("emission_price_per_ton", "emission_price")
        c_c2 = col("marginal_cost_slope", "cost_slope", "c2")
        c_efor = col("efor")
        c_mt = col("is_must_take", "must_take")

        c_hour = col("hour", "t")
        c_gross = col("gross_demand_mw", "demand_mw", "load_mw")
        c_hmt = col("must_take_mw")
        c_imp = col("net_imports_mw", "imports_mw")
        c_obsp = col("observed_price", "price", "lmp")
        c_pcap = col("price_cap")
        c_eps = col("demand_elasticity", "elasticity")
        c_fmult = col("fuel_price_multiplier")

        raw_firms: dict[str, tuple[str, bool, float]] = {}
        unit_ids: list[str] = []
        unit_fkeys: list[str] = []
        node_ids: list[int] = []
        caps: list[float] = []
        min_loads: list[float] = []
        hrs: list[float] = []
        fps: list[float] = []
        voms: list[float] = []
        ers: list[float] = []
        eps_p: list[float] = []
        c2s: list[float] = []
        efors: list[float] = []
        mts: list[bool] = []

        h_idx: list[int] = []
        h_gross: list[float] = []
        h_mt: list[float] = []
        h_imp: list[float] = []
        h_obsp: list[float] = []
        h_pcap: list[float] = []
        h_has_pcap: list[bool] = []
        h_eps: list[float] = []
        h_has_eps: list[bool] = []
        h_fmult: list[float] = []

        for row in reader:
            kind = row[c_type].strip().lower()
            if kind in {"unit", "generator"}:
                uid = row[c_id].strip() if c_id else ""
                fk = row[c_fid].strip() if c_fid else "0"
                if fk not in raw_firms:
                    fname = (
                        row[c_fname].strip()
                        if (c_fname and row[c_fname].strip())
                        else f"Firm {fk}"
                    )
                    is_st = _parse_bool(row[c_strat], True) if c_strat else True
                    fc = _parse_float(row[c_fc], 0.0) if c_fc else 0.0
                    raw_firms[fk] = (fname, is_st, fc)

                cap = _parse_float(row[c_cap]) if c_cap else 0.0
                ml = min(_parse_float(row[c_min], 0.0) if c_min else 0.0, cap)
                unit_ids.append(uid)
                unit_fkeys.append(fk)
                node_ids.append(int(row[c_node].strip()) if (c_node and row[c_node].strip()) else 0)
                caps.append(cap)
                min_loads.append(ml)
                hrs.append(_parse_float(row[c_hr], 1.0) if c_hr else 1.0)
                fps.append(_parse_float(row[c_fp], 0.0) if c_fp else 0.0)
                voms.append(_parse_float(row[c_vom], 0.0) if c_vom else 0.0)
                ers.append(_parse_float(row[c_er], 0.0) if c_er else 0.0)
                eps_p.append(_parse_float(row[c_ep], 0.0) if c_ep else 0.0)
                c2s.append(_parse_float(row[c_c2], 0.0) if c_c2 else 0.0)
                efors.append(_parse_float(row[c_efor], 0.0) if c_efor else 0.0)
                mts.append(_parse_bool(row[c_mt], False) if c_mt else False)
            elif kind in {"hour", "market_hour"}:
                hr_val = int(row[c_hour].strip()) if (c_hour and row[c_hour].strip()) else len(h_idx)
                h_idx.append(hr_val)
                h_gross.append(_parse_float(row[c_gross]) if c_gross else 0.0)
                h_mt.append(_parse_float(row[c_hmt], 0.0) if c_hmt else 0.0)
                h_imp.append(_parse_float(row[c_imp], 0.0) if c_imp else 0.0)
                h_obsp.append(_parse_float(row[c_obsp]) if c_obsp else 0.0)
                if c_pcap and row[c_pcap].strip():
                    h_pcap.append(_parse_float(row[c_pcap]))
                    h_has_pcap.append(True)
                else:
                    h_pcap.append(0.0)
                    h_has_pcap.append(False)
                if c_eps and row[c_eps].strip():
                    h_eps.append(_parse_float(row[c_eps]))
                    h_has_eps.append(True)
                else:
                    h_eps.append(0.0)
                    h_has_eps.append(False)
                h_fmult.append(_parse_float(row[c_fmult], 1.0) if c_fmult else 1.0)

    fkeys = list(raw_firms.keys())
    if all(k.isdigit() for k in fkeys):
        fkeys.sort(key=int)
    else:
        fkeys.sort()
    fk_to_id = {k: i for i, k in enumerate(fkeys)}
    firm_names = [raw_firms[k][0] for k in fkeys]
    firm_is_strategic = np.array([raw_firms[k][1] for k in fkeys], dtype=bool)
    firm_forward_mw = np.array([raw_firms[k][2] for k in fkeys], dtype=np.float64)

    return MarketData(
        unit_ids=unit_ids,
        firm_ids=np.array([fk_to_id[k] for k in unit_fkeys], dtype=np.int64),
        firm_names=firm_names,
        firm_is_strategic=firm_is_strategic,
        firm_forward_mw=firm_forward_mw,
        node_ids=np.array(node_ids, dtype=np.int64),
        capacity_mw=np.array(caps, dtype=np.float64),
        min_load_mw=np.array(min_loads, dtype=np.float64),
        heat_rate=np.array(hrs, dtype=np.float64),
        fuel_price=np.array(fps, dtype=np.float64),
        variable_om=np.array(voms, dtype=np.float64),
        emission_rate=np.array(ers, dtype=np.float64),
        emission_price=np.array(eps_p, dtype=np.float64),
        c2=np.array(c2s, dtype=np.float64),
        efor=np.array(efors, dtype=np.float64),
        is_must_take=np.array(mts, dtype=bool),
        hours=np.array(h_idx, dtype=np.int64),
        gross_demand_mw=np.array(h_gross, dtype=np.float64),
        must_take_mw=np.array(h_mt, dtype=np.float64),
        net_imports_mw=np.array(h_imp, dtype=np.float64),
        observed_price=np.array(h_obsp, dtype=np.float64),
        price_cap=np.array(h_pcap, dtype=np.float64),
        has_price_cap=np.array(h_has_pcap, dtype=bool),
        demand_elasticity=np.array(h_eps, dtype=np.float64),
        has_elasticity=np.array(h_has_eps, dtype=bool),
        fuel_price_multiplier=np.array(h_fmult, dtype=np.float64),
    )


def calibrate_cournot_demand(data: MarketData) -> tuple[float, float]:
    disp_cap = max(data.dispatchable_capacity_mw, 1.0)
    q = np.maximum(data.residual_demand_mw, 0.0)
    mask = (q > 0.0) & np.isfinite(data.observed_price)
    sum_q = float(q[mask].sum())
    if sum_q > 0.0:
        avg_p = float(np.clip(np.dot(data.observed_price[mask], q[mask]) / sum_q, 30.0, 250.0))
    else:
        avg_p = 80.0
    a = max(2.5 * avg_p, 150.0)
    b = max(a - 0.5 * avg_p, 20.0) / disp_cap
    return a, b


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _const_elasticity_utility_integral(
    p_obs: float, q_res: float, eps: float, q0: float, q1: float
) -> float:
    if q1 <= q0 or q0 <= 0.0:
        return 0.0
    exponent = 1.0 + 1.0 / eps
    if abs(exponent) < 1e-10:
        return p_obs * q_res * math.log(q1 / q0)
    return p_obs * q_res * ((q1 / q_res) ** exponent - (q0 / q_res) ** exponent) / exponent


def _clear_step_deterministic_single(
    c_sorted: np.ndarray,
    k_sorted: np.ndarray,
    cum_cap: np.ndarray,
    cum_cost: np.ndarray,
    q_res: float,
    p_obs: float,
    price_cap: float,
    elasticity: float | None,
) -> tuple[float, float, float, float, float | None]:
    m = len(cum_cap)
    k_avail = float(cum_cap[-1]) if m > 0 else 0.0
    total_cost = float(cum_cost[-1]) if m > 0 else 0.0
    c_min = float(c_sorted[0]) if m > 0 else 0.0
    c_max = float(c_sorted[-1]) if m > 0 else 0.0

    if q_res <= 0.0:
        comp_price = c_min if m > 0 else 0.0
        prod_cost = 0.0
    elif m == 0 or q_res > k_avail + 1e-12 * max(k_avail, 1.0):
        comp_price = max(price_cap, c_max) if m > 0 else price_cap
        prod_cost = total_cost
    else:
        tol = 1e-12 * max(q_res, 1.0)
        idx = int(np.searchsorted(cum_cap + tol, q_res, side="left"))
        idx = min(idx, m - 1)
        prev_cap = float(cum_cap[idx - 1]) if idx > 0 else 0.0
        prev_cost = float(cum_cost[idx - 1]) if idx > 0 else 0.0
        dispatch = min(max(q_res - prev_cap, 0.0), float(k_sorted[idx]))
        comp_price = float(c_sorted[idx])
        prod_cost = prev_cost + comp_price * dispatch

    ir = min(comp_price, c_max) * q_res - prod_cost
    sr = max(comp_price - c_max, 0.0) * q_res

    dwl: float | None = None
    if elasticity is not None:
        if elasticity == 0.0 or q_res <= 0.0 or p_obs <= 0.0 or k_avail <= 0.0 or m == 0:
            dwl = 0.0
        else:
            safe_c = np.where(c_sorted > 0.0, c_sorted, 1.0)
            q_dem_c = np.where(c_sorted > 0.0, q_res * (safe_c / p_obs) ** elasticity, np.inf)
            hits = np.flatnonzero(q_dem_c <= cum_cap)
            if hits.size > 0:
                lo = int(hits[0])
                q_lo = float(cum_cap[lo - 1]) if lo > 0 else 0.0
                d_at_c = float(q_dem_c[lo])
                if d_at_c < q_lo:
                    q_star = q_lo
                    p_star = p_obs * (q_lo / q_res) ** (1.0 / elasticity)
                else:
                    p_star = float(c_sorted[lo])
                    q_star = d_at_c
            else:
                p_cap_eff = max(price_cap, c_max)
                d_at_cap = q_res * (p_cap_eff / p_obs) ** elasticity
                if d_at_cap <= k_avail:
                    p_inv_k = p_obs * (k_avail / q_res) ** (1.0 / elasticity)
                    p_star = min(p_inv_k, p_cap_eff)
                    q_star = k_avail
                else:
                    p_star = p_cap_eff
                    q_star = k_avail

            if p_obs > p_star and q_star > q_res:
                def cost_at_q(tq: float) -> float:
                    if tq <= 0.0:
                        return 0.0
                    if tq >= k_avail:
                        return total_cost
                    j = min(int(np.searchsorted(cum_cap, tq, side="left")), m - 1)
                    pc = float(cum_cap[j - 1]) if j > 0 else 0.0
                    pco = float(cum_cost[j - 1]) if j > 0 else 0.0
                    d = min(max(tq - pc, 0.0), float(k_sorted[j]))
                    return pco + float(c_sorted[j]) * d

                c_qstar = cost_at_q(q_star)
                c_q0 = prod_cost if q_res <= k_avail else cost_at_q(min(q_res, k_avail))
                gross_u = _const_elasticity_utility_integral(p_obs, q_res, elasticity, q_res, q_star)
                dwl = max(gross_u - (c_qstar - c_q0), 0.0)
            else:
                dwl = 0.0

    return comp_price, prod_cost, ir, sr, dwl


def _bbw_inference(
    dr: np.ndarray,
    exp: np.ndarray,
    total_e: float,
    total_dr: float,
    weighted_lerner: float,
    block_hours: int = 24,
) -> dict[str, float | int]:
    t_len = len(dr)
    mean_dr = total_dr / t_len
    if t_len == 1:
        return {
            "mean_hourly_oligopoly_rent": mean_dr,
            "analytic_se_total_rent": 0.0,
            "hac_bandwidth": 0,
            "hac_se_total_rent": 0.0,
            "num_clusters": 1,
            "cluster_df": 0,
            "cluster_se_total_rent": 0.0,
            "lerner_analytic_se": 0.0,
            "lerner_hac_se": 0.0,
            "lerner_cluster_se": 0.0,
            "hac_z_stat": 0.0,
            "hac_p_value": 1.0,
            "cluster_t_stat": 0.0,
            "cluster_p_value": 1.0,
        }

    yc = dr - mean_dr
    ut = dr - weighted_lerner * exp
    sum_y2 = float(np.dot(yc, yc))
    sum_u2 = float(np.dot(ut, ut))
    dof_scale = t_len / (t_len - 1)
    analytic_se = math.sqrt(max(dof_scale * sum_y2, 0.0))
    inv_abs_e = 1.0 / abs(total_e) if abs(total_e) > 0.0 else 0.0
    lerner_analytic_se = math.sqrt(max(dof_scale * sum_u2, 0.0)) * inv_abs_e

    hac_bw = min(math.floor(4.0 * ((t_len / 100.0) ** (2.0 / 9.0))), t_len - 1)
    cov_y_hac = sum_y2
    cov_u_hac = sum_u2
    for lag in range(1, hac_bw + 1):
        w = 1.0 - lag / (hac_bw + 1)
        cov_y_hac += 2.0 * w * float(np.dot(yc[lag:], yc[:-lag]))
        cov_u_hac += 2.0 * w * float(np.dot(ut[lag:], ut[:-lag]))
    hac_se = math.sqrt(max(dof_scale * cov_y_hac, 0.0))
    lerner_hac_se = math.sqrt(max(dof_scale * cov_u_hac, 0.0)) * inv_abs_e

    raw_block = max(block_hours, 1)
    cl_size = raw_block if t_len >= 2 * raw_block else 1
    m_clusters = math.ceil(t_len / cl_size)
    cl_df = m_clusters - 1
    cl_scale = m_clusters / cl_df
    cl_y_sq = 0.0
    cl_u_sq = 0.0
    for start in range(0, t_len, cl_size):
        gy = float(yc[start : start + cl_size].sum())
        gu = float(ut[start : start + cl_size].sum())
        cl_y_sq += gy * gy
        cl_u_sq += gu * gu
    cluster_se = math.sqrt(max(cl_scale * cl_y_sq, 0.0))
    lerner_cluster_se = math.sqrt(max(cl_scale * cl_u_sq, 0.0)) * inv_abs_e

    hac_z = total_dr / hac_se if hac_se > 0.0 else 0.0
    hac_p = (
        float(2.0 * stats.norm.sf(abs(hac_z)))
        if hac_se > 0.0
        else (1.0 if total_dr == 0.0 else 0.0)
    )
    cl_t = total_dr / cluster_se if cluster_se > 0.0 else 0.0
    cl_p = (
        float(2.0 * stats.t.sf(abs(cl_t), df=cl_df))
        if cluster_se > 0.0
        else (1.0 if total_dr == 0.0 else 0.0)
    )
    return {
        "mean_hourly_oligopoly_rent": mean_dr,
        "analytic_se_total_rent": analytic_se,
        "hac_bandwidth": hac_bw,
        "hac_se_total_rent": hac_se,
        "num_clusters": m_clusters,
        "cluster_df": cl_df,
        "cluster_se_total_rent": cluster_se,
        "lerner_analytic_se": lerner_analytic_se,
        "lerner_hac_se": lerner_hac_se,
        "lerner_cluster_se": lerner_cluster_se,
        "hac_z_stat": hac_z,
        "hac_p_value": hac_p,
        "cluster_t_stat": cl_t,
        "cluster_p_value": cl_p,
    }


def solve_bbw_deterministic(
    data: MarketData,
    derated: bool,
    default_price_cap: float = 1000.0,
    default_elasticity: float | None = -0.2,
) -> tuple[dict, np.ndarray]:
    disp_mask = (~data.is_must_take) & (data.capacity_mw > 0.0)
    hr_d = data.heat_rate[disp_mask]
    fp_d = data.fuel_price[disp_mask]
    vom_d = data.variable_om[disp_mask]
    er_d = data.emission_rate[disp_mask]
    ep_d = data.emission_price[disp_mask]
    caps_d = (
        (1.0 - data.efor[disp_mask]) * data.capacity_mw[disp_mask]
        if derated
        else data.capacity_mw[disp_mask]
    )
    base_c1 = hr_d * fp_d + vom_d + er_d * ep_d
    base_order = np.argsort(base_c1, kind="mergesort")
    pos_base = base_order[caps_d[base_order] > 0.0]
    c_base = base_c1[pos_base]
    k_base = caps_d[pos_base]
    cum_cap_base = np.cumsum(k_base)
    cum_cost_base = np.cumsum(c_base * k_base)

    q_res_all = data.residual_demand_mw
    p_obs_all = data.observed_price
    t_len = data.num_hours

    comp_prices = np.empty(t_len, dtype=np.float64)
    prod_costs = np.empty(t_len, dtype=np.float64)
    infra_rents = np.empty(t_len, dtype=np.float64)
    scarc_rents = np.empty(t_len, dtype=np.float64)
    dwls = np.empty(t_len, dtype=np.float64)
    any_dwl = False

    # Vectorized fast path for all static-fuel-cost hours.
    static_mask = np.abs(data.fuel_price_multiplier - 1.0) <= 1e-15
    if np.all(static_mask) and np.all(
        np.where(data.has_elasticity, data.demand_elasticity, default_elasticity or 0.0)
        == (default_elasticity if default_elasticity is not None else 0.0)
    ) and np.all(
        np.where(data.has_price_cap, data.price_cap, default_price_cap) == default_price_cap
    ):
        m = len(cum_cap_base)
        k_avail = float(cum_cap_base[-1])
        c_max = float(c_base[-1])
        tot_cost = float(cum_cost_base[-1])
        tol = 1e-12 * np.maximum(q_res_all, 1.0)
        idx = np.clip(np.searchsorted(cum_cap_base, q_res_all - tol, side="left"), 0, m - 1)
        prev_cap = np.where(idx > 0, cum_cap_base[np.maximum(idx - 1, 0)], 0.0)
        prev_cost = np.where(idx > 0, cum_cost_base[np.maximum(idx - 1, 0)], 0.0)
        disp = np.clip(q_res_all - prev_cap, 0.0, k_base[idx])
        comp_prices = c_base[idx].copy()
        prod_costs = prev_cost + comp_prices * disp

        neg_mask = q_res_all <= 0.0
        comp_prices = np.where(neg_mask, c_base[0], comp_prices)
        prod_costs = np.where(neg_mask, 0.0, prod_costs)

        short_mask = q_res_all > k_avail + 1e-12 * max(k_avail, 1.0)
        comp_prices = np.where(short_mask, max(default_price_cap, c_max), comp_prices)
        prod_costs = np.where(short_mask, tot_cost, prod_costs)

        infra_rents = np.minimum(comp_prices, c_max) * q_res_all - prod_costs
        scarc_rents = np.maximum(comp_prices - c_max, 0.0) * q_res_all

        if default_elasticity is not None:
            any_dwl = True
            eps = default_elasticity
            for t in range(t_len):
                _, _, _, _, d = _clear_step_deterministic_single(
                    c_base,
                    k_base,
                    cum_cap_base,
                    cum_cost_base,
                    float(q_res_all[t]),
                    float(p_obs_all[t]),
                    default_price_cap,
                    eps,
                )
                dwls[t] = d if d is not None else 0.0
    else:
        for t in range(t_len):
            fm = float(data.fuel_price_multiplier[t])
            pcap = float(data.price_cap[t]) if data.has_price_cap[t] else default_price_cap
            eps = float(data.demand_elasticity[t]) if data.has_elasticity[t] else default_elasticity
            if abs(fm - 1.0) <= 1e-15:
                cs, ks, cc, cco = c_base, k_base, cum_cap_base, cum_cost_base
            else:
                mc_t = hr_d * (fp_d * fm) + vom_d + er_d * ep_d
                ord_t = np.argsort(mc_t, kind="mergesort")
                pos_t = ord_t[caps_d[ord_t] > 0.0]
                cs = mc_t[pos_t]
                ks = caps_d[pos_t]
                cc = np.cumsum(ks)
                cco = np.cumsum(cs * ks)
            cp, pc, ir, sr, d = _clear_step_deterministic_single(
                cs, ks, cc, cco, float(q_res_all[t]), float(p_obs_all[t]), pcap, eps
            )
            comp_prices[t] = cp
            prod_costs[t] = pc
            infra_rents[t] = ir
            scarc_rents[t] = sr
            if d is not None:
                any_dwl = True
                dwls[t] = d
            else:
                dwls[t] = 0.0

    exp_all = p_obs_all * q_res_all
    dr_all = (p_obs_all - comp_prices) * q_res_all

    total_q = float(q_res_all.sum())
    total_e = float(exp_all.sum())
    total_pc = float(prod_costs.sum())
    total_ir = float(infra_rents.sum())
    total_sr = float(scarc_rents.sum())
    total_dr = float(dr_all.sum())
    w_obs_p = total_e / total_q if abs(total_q) > 0.0 else 0.0
    w_comp_p = float(np.dot(comp_prices, q_res_all)) / total_q if abs(total_q) > 0.0 else 0.0
    w_lerner = total_dr / total_e if abs(total_e) > 0.0 else 0.0
    resid = abs(total_e - (total_pc + total_ir + total_sr + total_dr))

    summary = {
        "num_hours": t_len,
        "total_residual_energy_mwh": total_q,
        "total_observed_expenditure": total_e,
        "total_production_cost": total_pc,
        "total_inframarginal_rent": total_ir,
        "total_scarcity_rent": total_sr,
        "total_oligopoly_rent": total_dr,
        "weighted_observed_price": w_obs_p,
        "weighted_competitive_price": w_comp_p,
        "weighted_lerner_index": w_lerner,
        "oligopoly_rent_mc_se": 0.0,
        "decomposition_residual": resid,
        "total_deadweight_loss": float(dwls.sum()) if any_dwl else None,
        "inference": _bbw_inference(dr_all, exp_all, total_e, total_dr, w_lerner, 24),
    }
    return summary, comp_prices


def solve_bbw_mc_and_bootstrap(
    data: MarketData,
    num_draws: int,
    bootstrap_reps: int,
    block_hours: int,
    seed: int,
    default_price_cap: float = 1000.0,
) -> dict[str, float]:
    """Chunked vectorized NumPy Monte Carlo outage clearing, full decomposition,
    HAC/CR1 + 1,000-draw Rademacher sign-permutation inference, and circular block bootstrap."""
    rng = np.random.default_rng(seed)
    disp_mask = (~data.is_must_take) & (data.capacity_mw > 0.0)
    base_c1 = data.base_c1()[disp_mask]
    caps_d = data.capacity_mw[disp_mask]
    efor_d = data.efor[disp_mask]
    order = np.argsort(base_c1, kind="mergesort")
    c_sorted = base_c1[order]
    k_sorted = caps_d[order]
    avail_p = 1.0 - efor_d[order]
    g_d = len(c_sorted)
    t_len = data.num_hours
    q_res = data.residual_demand_mw
    p_obs = data.observed_price
    pcaps = np.where(data.has_price_cap, data.price_cap, default_price_cap)

    comp_prices_h = np.empty(t_len, dtype=np.float64)
    comp_price_se_h = np.zeros(t_len, dtype=np.float64)
    pc_h = np.empty(t_len, dtype=np.float64)
    ir_h = np.empty(t_len, dtype=np.float64)
    sr_h = np.empty(t_len, dtype=np.float64)
    chunk_draws = max(1, min(num_draws, int(3_000_000 // max(g_d, 1))))

    if np.all(np.abs(data.fuel_price_multiplier - 1.0) <= 1e-15):
        batch_h = max(1, min(t_len, 250_000 // max(chunk_draws * g_d, 1)))
        for h0 in range(0, t_len, batch_h):
            h1 = min(t_len, h0 + batch_h)
            nh = h1 - h0
            q_chunk = q_res[h0:h1]
            pcap_chunk = pcaps[h0:h1]
            p_mean = np.zeros(nh, dtype=np.float64)
            p_m2 = np.zeros(nh, dtype=np.float64)
            p_cnt = 0
            cost_sum = np.zeros(nh, dtype=np.float64)
            ir_sum = np.zeros(nh, dtype=np.float64)
            sr_sum = np.zeros(nh, dtype=np.float64)
            for d0 in range(0, num_draws, chunk_draws):
                d_n = min(num_draws, d0 + chunk_draws) - d0
                n_tot = nh * d_n
                avail = rng.random((n_tot, g_d)) < avail_p[None, :]
                k_mat = np.where(avail, k_sorted[None, :], 0.0)
                cum_k = np.cumsum(k_mat, axis=1)
                q_rep = np.repeat(q_chunk, d_n)
                pcap_rep = np.repeat(pcap_chunk, d_n)
                tol = 1e-12 * np.maximum(q_rep, 1.0)
                k_tot = cum_k[:, -1]
                any_av = k_tot > 0.0
                short = (~any_av) | (q_rep > k_tot + 1e-12 * np.maximum(k_tot, 1.0))

                # Highest/lowest available MC per draw for exact scarcity/negative-demand handling.
                last_av = g_d - 1 - np.argmax(avail[:, ::-1], axis=1)
                c_max_d = np.where(any_av, c_sorted[last_av], 0.0)
                first_av = np.argmax(avail, axis=1)
                c_min_d = np.where(any_av, c_sorted[first_av], 0.0)

                hit = cum_k >= (q_rep - tol)[:, None]
                idx = np.argmax(hit, axis=1)
                row_i = np.arange(n_tot)
                p_draw = c_sorted[idx]
                p_draw = np.where(short, np.where(any_av, np.maximum(pcap_rep, c_max_d), pcap_rep), p_draw)
                p_draw = np.where(q_rep <= 0.0, c_min_d, p_draw)

                prev_k = np.where(idx > 0, cum_k[row_i, np.maximum(idx - 1, 0)], 0.0)
                partial = np.clip(q_rep - prev_k, 0.0, k_mat[row_i, idx])
                ck_cum = np.cumsum(k_mat * c_sorted[None, :], axis=1)
                prev_c = np.where(idx > 0, ck_cum[row_i, np.maximum(idx - 1, 0)], 0.0)
                cost_draw = prev_c + c_sorted[idx] * partial
                cost_draw = np.where(short, ck_cum[:, -1], cost_draw)
                cost_draw = np.where(q_rep <= 0.0, 0.0, cost_draw)

                ir_draw = np.minimum(p_draw, c_max_d) * q_rep - cost_draw
                sr_draw = np.maximum(p_draw - c_max_d, 0.0) * q_rep

                p_mat = p_draw.reshape(nh, d_n)
                # Chan parallel variance merge across chunks (zero catastrophic cancellation).
                c_mean = p_mat.mean(axis=1)
                c_m2 = np.sum((p_mat - c_mean[:, None]) ** 2, axis=1)
                if p_cnt == 0:
                    p_mean = c_mean
                    p_m2 = c_m2
                    p_cnt = d_n
                else:
                    n_new = p_cnt + d_n
                    delta = c_mean - p_mean
                    p_mean = p_mean + delta * (d_n / n_new)
                    p_m2 = p_m2 + c_m2 + (delta * delta) * (p_cnt * d_n / n_new)
                    p_cnt = n_new
                cost_sum += cost_draw.reshape(nh, d_n).sum(axis=1)
                ir_sum += ir_draw.reshape(nh, d_n).sum(axis=1)
                sr_sum += sr_draw.reshape(nh, d_n).sum(axis=1)

            comp_prices_h[h0:h1] = p_mean
            if num_draws >= 2:
                var_p = np.maximum(p_m2 / (num_draws - 1), 0.0)
                comp_price_se_h[h0:h1] = np.sqrt(var_p / num_draws)
            pc_h[h0:h1] = cost_sum / num_draws
            ir_h[h0:h1] = ir_sum / num_draws
            sr_h[h0:h1] = sr_sum / num_draws
    else:
        for h in range(t_len):
            fm = float(data.fuel_price_multiplier[h])
            pcap = float(pcaps[h])
            mc_t = (
                data.heat_rate[disp_mask] * (data.fuel_price[disp_mask] * fm)
                + data.variable_om[disp_mask]
                + data.emission_rate[disp_mask] * data.emission_price[disp_mask]
            )
            ord_t = np.argsort(mc_t, kind="mergesort")
            cs = mc_t[ord_t]
            ks = caps_d[ord_t]
            ap = 1.0 - efor_d[ord_t]
            avail = rng.random((num_draws, g_d)) < ap[None, :]
            k_mat = np.where(avail, ks[None, :], 0.0)
            cum_k = np.cumsum(k_mat, axis=1)
            qr = float(q_res[h])
            tol = 1e-12 * max(qr, 1.0)
            k_tot = cum_k[:, -1]
            any_av = k_tot > 0.0
            short = (~any_av) | (qr > k_tot + 1e-12 * np.maximum(k_tot, 1.0))
            last_av = g_d - 1 - np.argmax(avail[:, ::-1], axis=1)
            c_max_d = np.where(any_av, cs[last_av], 0.0)
            first_av = np.argmax(avail, axis=1)
            c_min_d = np.where(any_av, cs[first_av], 0.0)

            idx = np.argmax(cum_k >= (qr - tol), axis=1)
            p_draw = np.where(short, np.where(any_av, np.maximum(pcap, c_max_d), pcap), cs[idx])
            p_draw = np.where(qr <= 0.0, c_min_d, p_draw)
            comp_prices_h[h] = float(p_draw.mean())
            if num_draws >= 2:
                comp_price_se_h[h] = float(np.std(p_draw, ddof=1) / math.sqrt(num_draws))
            ck_cum = np.cumsum(k_mat * cs[None, :], axis=1)
            row_i = np.arange(num_draws)
            prev_k = np.where(idx > 0, cum_k[row_i, np.maximum(idx - 1, 0)], 0.0)
            prev_c = np.where(idx > 0, ck_cum[row_i, np.maximum(idx - 1, 0)], 0.0)
            c_draw = prev_c + cs[idx] * np.clip(qr - prev_k, 0.0, k_mat[row_i, idx])
            c_draw = np.where(short, ck_cum[:, -1], c_draw)
            c_draw = np.where(qr <= 0.0, 0.0, c_draw)
            pc_h[h] = float(c_draw.mean())
            ir_h[h] = float(np.mean(np.minimum(p_draw, c_max_d) * qr - c_draw))
            sr_h[h] = float(np.mean(np.maximum(p_draw - c_max_d, 0.0) * qr))

    exp_all = p_obs * q_res
    dr_all = (p_obs - comp_prices_h) * q_res
    pcq_all = comp_prices_h * q_res
    total_q = float(q_res.sum())
    total_e = float(exp_all.sum())
    total_dr = float(dr_all.sum())
    w_lerner = total_dr / total_e if abs(total_e) > 0.0 else 0.0

    # Full analytic / Newey-West HAC / CR1 inference + 1,000-draw Rademacher sign-permutation (matches Rust).
    inf = _bbw_inference(dr_all, exp_all, total_e, total_dr, w_lerner, block_hours)
    raw_block = max(block_hours, 1)
    cl_size = raw_block if t_len >= 2 * raw_block else 1
    m_cl = math.ceil(t_len / cl_size)
    raw_blocks = np.array([dr_all[s : s + cl_size].sum() for s in range(0, t_len, cl_size)], dtype=np.float64)
    rng_perm = np.random.default_rng(seed ^ 0xBB022002)
    signs = np.where(rng_perm.integers(0, 2, size=(1000, m_cl)) == 0, 1.0, -1.0)
    perm_sums = np.abs(signs @ raw_blocks)
    obs_abs = abs(total_dr)
    perm_p = float((np.sum(perm_sums + 1e-12 * (1.0 + obs_abs) >= obs_abs) + 1) / 1001.0)

    # Precomputed circular block sums for O(1) per block bootstrap resampling (all 4 series + CIs).
    if bootstrap_reps > 0:
        bl = max(1, min(block_hours, t_len))
        full_b = t_len // bl
        tail_l = t_len % bl
        rng_b = np.random.default_rng(seed + 1)

        def circ_sums(arr: np.ndarray) -> np.ndarray:
            ext = np.concatenate([arr, arr[: bl - 1]]) if bl > 1 else arr
            cs = np.concatenate([[0.0], np.cumsum(ext)])
            return cs[bl : bl + t_len] - cs[:t_len]

        be = circ_sums(exp_all)
        bdr = circ_sums(dr_all)
        bq = circ_sums(q_res)
        bpcq = circ_sums(pcq_all)
        starts = rng_b.integers(0, t_len, size=(bootstrap_reps, full_b))
        se = be[starts].sum(axis=1)
        sdr = bdr[starts].sum(axis=1)
        sq = bq[starts].sum(axis=1)
        spcq = bpcq[starts].sum(axis=1)
        if tail_l > 0:
            t_starts = rng_b.integers(0, t_len, size=bootstrap_reps)
            offsets = (t_starts[:, None] + np.arange(tail_l)[None, :]) % t_len
            se += exp_all[offsets].sum(axis=1)
            sdr += dr_all[offsets].sum(axis=1)
            sq += q_res[offsets].sum(axis=1)
            spcq += pcq_all[offsets].sum(axis=1)
        b_lerner = np.where(np.abs(se) > 0.0, sdr / se, 0.0)
        b_comp_p = np.where(np.abs(sq) > 0.0, spcq / sq, 0.0)
        bs_se = float(np.std(sdr, ddof=1)) if bootstrap_reps > 1 else 0.0
        _ = np.quantile(sdr, [0.025, 0.975])
        _ = np.quantile(b_lerner, [0.025, 0.975])
        _ = float(np.std(b_comp_p, ddof=1)) if bootstrap_reps > 1 else 0.0
    else:
        bs_se = 0.0

    mc_rent_se = float(math.sqrt(np.sum((q_res * comp_price_se_h) ** 2)))
    return {
        "weighted_observed_price": total_e / total_q if abs(total_q) > 0.0 else 0.0,
        "weighted_competitive_price": float(np.dot(comp_prices_h, q_res)) / total_q if abs(total_q) > 0.0 else 0.0,
        "total_oligopoly_rent": total_dr,
        "bbw_weighted_lerner_index": w_lerner,
        "oligopoly_rent_mc_se": mc_rent_se,
        "hac_p_value": float(inf["hac_p_value"]),
        "sign_permutation_p_value": perm_p,
        "bootstrap_rent_se": bs_se,
    }


def _ols_with_robust_se(
    x_vec: np.ndarray,
    y_vec: np.ndarray,
    clusters: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    n = len(y_vec)
    X = np.column_stack([np.ones(n, dtype=np.float64), x_vec])
    k = 2
    df_resid = n - k
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y_vec)
    resid = y_vec - X @ beta
    tss = float(np.sum((y_vec - y_vec.mean()) ** 2))
    rss = float(np.dot(resid, resid))
    r2 = 1.0 - rss / tss if tss > 0.0 else 0.0

    ux = X * resid[:, None]
    gamma0 = ux.T @ ux
    hc1_scale = n / df_resid
    cov_hc1 = XtX_inv @ (hc1_scale * gamma0) @ XtX_inv
    se_hc1 = math.sqrt(max(float(cov_hc1[1, 1]), 0.0))

    bw = min(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))), n - 1)
    meat_hac = gamma0.copy()
    for lag in range(1, bw + 1):
        w = 1.0 - lag / (bw + 1)
        g_l = ux[lag:].T @ ux[:-lag]
        meat_hac += w * (g_l + g_l.T)
    cov_hac = XtX_inv @ (hc1_scale * meat_hac) @ XtX_inv
    se_hac = math.sqrt(max(float(cov_hac[1, 1]), 0.0))
    t_hac = float(beta[1]) / se_hac if se_hac > 0.0 else 0.0
    p_hac = (
        float(2.0 * stats.t.sf(abs(t_hac), df=df_resid))
        if se_hac > 0.0
        else (1.0 if beta[1] == 0.0 else 0.0)
    )

    uniq = np.unique(clusters)
    g_cl = len(uniq)
    if g_cl >= 2:
        cl_map = np.searchsorted(uniq, clusters)
        scores = np.zeros((g_cl, k), dtype=np.float64)
        np.add.at(scores, cl_map, ux)
        cr1_scale = (g_cl / (g_cl - 1)) * ((n - 1) / df_resid)
        meat_cl = cr1_scale * (scores.T @ scores)
        cov_cl = XtX_inv @ meat_cl @ XtX_inv
        se_cl = math.sqrt(max(float(cov_cl[1, 1]), 0.0))
    else:
        se_cl = float("nan")

    return float(beta[1]), se_hc1, se_hac, se_cl, p_hac, r2


def solve_pivotal(
    data: MarketData,
    derated: bool,
    rsi_warning: float = 1.10,
    joint_k: int = 3,
    run_permutation: bool = False,
) -> tuple[dict, np.ndarray, list[int]]:
    n_firms = data.num_firms
    firm_caps = np.zeros(n_firms, dtype=np.float64)
    disp_mask = ~data.is_must_take
    unit_caps = (
        (1.0 - data.efor) * data.capacity_mw if derated else data.capacity_mw
    )
    np.add.at(firm_caps, data.firm_ids[disp_mask], unit_caps[disp_mask])
    tot_cap = float(firm_caps.sum())
    shares = firm_caps / tot_cap if tot_cap > 0.0 else np.zeros(n_firms)
    cap_hhi = float(10_000.0 * np.dot(shares, shares))

    net_caps = np.maximum(firm_caps - data.firm_forward_mw, 0.0)
    net_tot = float(net_caps.sum())
    net_shares = net_caps / net_tot if net_tot > 0.0 else np.zeros(n_firms)
    net_hhi = float(10_000.0 * np.dot(net_shares, net_shares))

    any_strat = bool(np.any(data.firm_is_strategic))
    strat_mask = data.firm_is_strategic if any_strat else np.ones(n_firms, dtype=bool)
    max_strat_cap = float(firm_caps[strat_mask].max())
    max_strat_net_cap = float(net_caps[strat_mask].max())

    strat_caps_sorted = np.sort(firm_caps[strat_mask])[::-1]
    top_k_sum = float(strat_caps_sorted[: min(joint_k, len(strat_caps_sorted))].sum())

    q_res = data.residual_demand_mw
    pos = q_res > 0.0
    n_pos = int(pos.sum())
    n_nonpos = data.num_hours - n_pos

    if n_pos > 0:
        q_pos = q_res[pos]
        market_rsi_pos = (tot_cap - max_strat_cap) / q_pos
        market_rsi_net_pos = (tot_cap - max_strat_net_cap) / q_pos
        joint_k_rsi_pos = (tot_cap - top_k_sum) / q_pos
        mean_rsi = float(market_rsi_pos.mean())
        std_rsi = float(np.std(market_rsi_pos, ddof=1)) if n_pos > 1 else 0.0
        lw_rsi = float(np.dot(market_rsi_pos, q_pos) / q_pos.sum())
        min_rsi = float(market_rsi_pos.min())
        q_vals = np.quantile(
            market_rsi_pos,
            [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
            method="linear",
        )
        quantiles = {
            k: float(v)
            for k, v in zip(
                ["p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99"],
                q_vals,
            )
        }
        sh_lt_1 = float(np.mean(market_rsi_pos < 1.0))
        sh_lt_warn = float(np.mean(market_rsi_pos < rsi_warning))
        sh_net_lt_1 = float(np.mean(market_rsi_net_pos < 1.0))
        sh_joint_k = float(np.mean(joint_k_rsi_pos < 1.0))

        # Per-firm pivotal hours across positive-demand hours.
        firm_piv_hours = [int(np.sum((tot_cap - firm_caps[f]) < q_pos)) for f in range(n_firms)]

        # Diagnostics: Sheffrin OLS + Welch t-test.
        p_pos = data.observed_price[pos]
        cl_pos = data.hours[pos] // 24
        if n_pos >= 3 and np.var(market_rsi_pos, ddof=1) > 1e-20:
            slope, se_hc1, se_hac, se_cl, p_hac, r2 = _ols_with_robust_se(
                market_rsi_pos, p_pos, cl_pos
            )
        else:
            slope = se_hc1 = se_hac = se_cl = p_hac = r2 = None

        tight = market_rsi_pos < rsi_warning
        p_t = p_pos[tight]
        p_u = p_pos[~tight]
        mt = float(p_t.mean()) if p_t.size > 0 else None
        mu = float(p_u.mean()) if p_u.size > 0 else None
        prem = (mt - mu) if (mt is not None and mu is not None) else None
        if p_t.size >= 2 and p_u.size >= 2:
            v1 = float(np.var(p_t, ddof=1)) / p_t.size
            v2 = float(np.var(p_u, ddof=1)) / p_u.size
            denom = v1 + v2
            if denom > 0.0:
                t_val = prem / math.sqrt(denom)
                df_ws = max(
                    1.0,
                    (denom * denom) / ((v1 * v1) / (p_t.size - 1) + (v2 * v2) / (p_u.size - 1)),
                )
                p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_ws))
            else:
                t_val = 0.0
                p_val = 1.0 if prem == 0.0 else 0.0
        else:
            t_val = p_val = None

        perm_p = None
        if run_permutation and 0 < p_t.size < n_pos:
            rng_p = np.random.default_rng(42)
            obs_d = abs(prem or 0.0)
            tot_sum = float(p_pos.sum())
            k_s = p_t.size
            u_s = n_pos - k_s
            exceed = 0
            for _ in range(1000):
                idx = rng_p.choice(n_pos, size=k_s, replace=False)
                st = float(p_pos[idx].sum())
                if abs(st / k_s - (tot_sum - st) / u_s) + 1e-12 * (1.0 + obs_d) >= obs_d:
                    exceed += 1
            perm_p = (exceed + 1) / 1001.0

        diag = {
            "sheffrin_rsi_slope": slope,
            "sheffrin_rsi_hc1_se": se_hc1,
            "sheffrin_rsi_hac_se": se_hac,
            "sheffrin_rsi_cluster_se": None if (se_cl is None or math.isnan(se_cl)) else se_cl,
            "sheffrin_rsi_hac_p_value": p_hac,
            "sheffrin_r_squared": r2,
            "mean_price_tight_hours": mt,
            "mean_price_unconstrained_hours": mu,
            "tight_price_premium": prem,
            "welch_t_stat": t_val,
            "welch_p_value": p_val,
            "permutation_p_value": perm_p,
        }
    else:
        mean_rsi = std_rsi = lw_rsi = min_rsi = quantiles = None
        sh_lt_1 = sh_lt_warn = sh_net_lt_1 = sh_joint_k = 0.0
        firm_piv_hours = [0] * n_firms
        diag = {}

    full_rsi = np.full(data.num_hours, np.nan, dtype=np.float64)
    if n_pos > 0:
        full_rsi[pos] = market_rsi_pos

    summary = {
        "total_hours": data.num_hours,
        "positive_demand_hours": n_pos,
        "non_positive_demand_hours": n_nonpos,
        "mean_market_rsi": mean_rsi,
        "std_market_rsi": std_rsi,
        "load_weighted_market_rsi": lw_rsi,
        "min_market_rsi": min_rsi,
        "market_rsi_quantiles": quantiles,
        "share_hours_rsi_below_1": sh_lt_1,
        "share_hours_rsi_below_warning": sh_lt_warn,
        "share_hours_net_rsi_below_1": sh_net_lt_1,
        "share_hours_joint_k_pivotal": sh_joint_k,
        "capacity_hhi": cap_hhi,
        "mean_net_capacity_hhi": net_hhi,
        "diagnostics": diag,
    }
    return summary, full_rsi, firm_piv_hours


def _build_supply_segs(c1: np.ndarray, c2: np.ndarray, cap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    pos = cap > 0.0
    c1, c2, cap = c1[pos], c2[pos], cap[pos]
    k_tot = float(cap.sum())
    if len(c1) == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty, 0.0
    events: list[tuple[float, float, float]] = []
    for mc, sl, k in zip(c1, c2, cap):
        if sl == 0.0:
            events.append((float(mc), float(k), 0.0))
        else:
            inv = 1.0 / float(sl)
            events.append((float(mc), 0.0, inv))
            events.append((float(mc + sl * k), 0.0, -inv))
    events.sort(key=lambda e: e[0])
    ps, qls, qrs, sls = [], [], [], []
    cur_q = 0.0
    cur_sl = 0.0
    prev_p: float | None = None
    i = 0
    while i < len(events):
        p = events[i][0]
        if prev_p is not None:
            cur_q += cur_sl * (p - prev_p)
        ql = cur_q
        jmp = 0.0
        ds = 0.0
        while i < len(events) and abs(events[i][0] - p) <= 1e-13 * (1.0 + abs(p)):
            jmp += events[i][1]
            ds += events[i][2]
            i += 1
        cur_q = ql + jmp
        cur_sl = max(cur_sl + ds, 0.0)
        ps.append(p)
        qls.append(ql)
        qrs.append(cur_q)
        sls.append(cur_sl)
        prev_p = p
    return (
        np.array(ps, dtype=np.float64),
        np.array(qls, dtype=np.float64),
        np.array(qrs, dtype=np.float64),
        np.array(sls, dtype=np.float64),
        k_tot,
    )


def _waterfill(
    ps: np.ndarray,
    qls: np.ndarray,
    qrs: np.ndarray,
    sls: np.ndarray,
    k_tot: float,
    a_eff: float,
    slope_mr: float,
) -> tuple[float, float]:
    """Return (mu_star, q_star) maximizing a_eff*Q - 0.5*slope_mr*Q^2 - C(Q)."""
    if len(ps) == 0 or a_eff <= 0.0:
        return 0.0, 0.0
    inv = 1.0 / slope_mr
    q_dem = (a_eff - ps) * inv
    for s_idx in range(len(ps)):
        p_k, q_l, q_r, sl_a = ps[s_idx], qls[s_idx], qrs[s_idx], sls[s_idx]
        qd = q_dem[s_idx]
        if qd <= q_l:
            return float(a_eff - slope_mr * q_l), float(q_l)
        if qd <= q_r:
            return float(p_k), float(max(qd, 0.0))
        if s_idx + 1 < len(ps) and q_dem[s_idx + 1] < qls[s_idx + 1]:
            mu = (a_eff * inv + sl_a * p_k - q_r) / (sl_a + inv)
            return float(mu), float(q_r + sl_a * (mu - p_k))
    return float(a_eff - slope_mr * k_tot), float(k_tot)


def solve_cournot_single_node(
    data: MarketData, a: float, b: float, tol: float = 1e-11, max_iter: int = 10_000, damping: float = 0.35
) -> dict:
    """Independent Cournot-Nash solver via exact firm-level water-filling best-response."""
    g = data.num_units
    n_firms = data.num_firms
    c1_all = data.base_c1()
    c2_all = data.c2
    cap_all = data.capacity_mw
    is_strat_u = (~data.is_must_take) & data.firm_is_strategic[data.firm_ids]

    firm_segs = []
    firm_uidx = []
    for f in range(n_firms):
        idx = np.flatnonzero(is_strat_u & (data.firm_ids == f))
        firm_uidx.append(idx)
        firm_segs.append(_build_supply_segs(c1_all[idx], c2_all[idx], cap_all[idx]))

    fringe_idx = np.flatnonzero(~is_strat_u)
    fringe_segs = _build_supply_segs(c1_all[fringe_idx], c2_all[fringe_idx], cap_all[fringe_idx])

    firm_q = np.zeros(n_firms, dtype=np.float64)
    fringe_q = 0.0
    total_q = 0.0
    slope_mr = 2.0 * b
    alpha = min(damping, 1.0)
    oma = 1.0 - alpha
    stop_tol = tol * 0.1 * alpha / (1.0 + b * max(n_firms, 1))

    iters = 0
    while iters < max_iter:
        max_chg = 0.0
        for f in range(n_firms):
            if firm_uidx[f].size == 0:
                continue
            a_eff = a - b * (total_q - firm_q[f] - data.firm_forward_mw[f])
            _, q_br = _waterfill(*firm_segs[f], a_eff, slope_mr)
            new_qf = oma * firm_q[f] + alpha * q_br
            max_chg = max(max_chg, abs(new_qf - firm_q[f]))
            total_q += new_qf - firm_q[f]
            firm_q[f] = new_qf
        if fringe_idx.size > 0:
            a_eff = a - b * (total_q - fringe_q)
            _, q_br = _waterfill(*fringe_segs, a_eff, b)
            new_fr = oma * fringe_q + alpha * q_br
            max_chg = max(max_chg, abs(new_fr - fringe_q))
            total_q += new_fr - fringe_q
            fringe_q = new_fr
        iters += 1
        if max_chg <= stop_tol:
            break

    # Allocate exact unit quantities consistent with equilibrium marginal revenue mu_f.
    q_u = np.zeros(g, dtype=np.float64)
    p_clear = a - b * float(total_q)
    for f in range(n_firms):
        idx = firm_uidx[f]
        if idx.size == 0:
            continue
        a_eff = a - b * (total_q - firm_q[f] - data.firm_forward_mw[f])
        mu_f, q_star = _waterfill(*firm_segs[f], a_eff, slope_mr)
        t_mu = 1e-12 * (1.0 + abs(mu_f))
        alloc = 0.0
        ties = []
        for i in idx:
            if c2_all[i] > 0.0:
                qi = min((mu_f - c1_all[i]) / c2_all[i], cap_all[i]) if mu_f > c1_all[i] else 0.0
                q_u[i] = qi
                alloc += qi
            elif mu_f > c1_all[i] + t_mu:
                q_u[i] = cap_all[i]
                alloc += cap_all[i]
            elif abs(mu_f - c1_all[i]) <= t_mu:
                ties.append(int(i))
        rem = max(q_star - alloc, 0.0)
        for i in ties:
            d = min(rem, cap_all[i])
            q_u[i] = d
            rem -= d
    if fringe_idx.size > 0:
        a_eff = a - b * (total_q - fringe_q)
        mu_fr, q_star = _waterfill(*fringe_segs, a_eff, b)
        t_mu = 1e-12 * (1.0 + abs(mu_fr))
        alloc = 0.0
        ties = []
        for i in fringe_idx:
            if c2_all[i] > 0.0:
                qi = min((mu_fr - c1_all[i]) / c2_all[i], cap_all[i]) if mu_fr > c1_all[i] else 0.0
                q_u[i] = qi
                alloc += qi
            elif mu_fr > c1_all[i] + t_mu:
                q_u[i] = cap_all[i]
                alloc += cap_all[i]
            elif abs(mu_fr - c1_all[i]) <= t_mu:
                ties.append(int(i))
        rem = max(q_star - alloc, 0.0)
        for i in ties:
            d = min(rem, cap_all[i])
            q_u[i] = d
            rem -= d

    q_tot = float(q_u.sum())
    p_clear = a - b * q_tot
    fq_exact = np.zeros(n_firms, dtype=np.float64)
    np.add.at(fq_exact, data.firm_ids, q_u)
    fq_strat = np.zeros(n_firms, dtype=np.float64)
    np.add.at(fq_strat, data.firm_ids[is_strat_u], q_u[is_strat_u])

    mr_u = np.where(
        is_strat_u,
        p_clear - b * (fq_strat[data.firm_ids] - data.firm_forward_mw[data.firm_ids]),
        p_clear,
    )
    mc_u = c1_all + c2_all * q_u
    lam_u = np.maximum(mr_u - mc_u, 0.0)
    kkt = float(
        max(
            np.max(np.abs(np.minimum(q_u, mc_u + lam_u - mr_u))),
            np.max(np.abs(np.minimum(lam_u, cap_all - q_u))),
        )
    )

    f_cost = np.zeros(n_firms, dtype=np.float64)
    f_mcq = np.zeros(n_firms, dtype=np.float64)
    np.add.at(f_cost, data.firm_ids, c1_all * q_u + 0.5 * c2_all * q_u * q_u)
    np.add.at(f_mcq, data.firm_ids, mc_u * q_u)
    f_rev = p_clear * fq_exact
    f_prof = f_rev - f_cost
    f_share = fq_exact / q_tot if q_tot > 0.0 else np.zeros(n_firms)
    w_lerner = 0.0
    for f in range(n_firms):
        if fq_exact[f] > 1e-12 and p_clear > 0.0:
            wmc = f_mcq[f] / fq_exact[f]
            w_lerner += f_share[f] * ((p_clear - wmc) / p_clear)

    cs = 0.5 * b * q_tot * q_tot
    ps = float(f_prof.sum())
    return {
        "hub_price": p_clear,
        "load_weighted_price": p_clear,
        "total_quantity_mw": q_tot,
        "total_production_cost": float(f_cost.sum()),
        "total_consumer_surplus": cs,
        "total_producer_surplus": ps,
        "total_congestion_rent": 0.0,
        "total_welfare": cs + ps,
        "output_hhi": float(10_000.0 * np.dot(f_share, f_share)),
        "weighted_lerner_index": float(w_lerner),
        "kkt_residual": kkt,
        "iterations": iters,
        "converged": kkt <= tol,
        "firm_quantities_mw": fq_exact.tolist(),
        "firm_profits": f_prof.tolist(),
    }


def _solve_lcp_lemke(M: np.ndarray, q: np.ndarray, max_pivots: int = 5000, piv_tol: float = 1e-13) -> tuple[np.ndarray, float, int]:
    """Independent Lemke complementary pivoting solver for monotone LCP(M, q)."""
    n = len(q)
    if np.all(q >= -1e-14):
        z = np.zeros(n, dtype=np.float64)
        res = float(np.max(np.abs(np.minimum(z, q))))
        return z, res, 0

    # Tableau: [I_n | -M | -1_n | q], columns: w=0..n-1, z=n..2n-1, z0=2n, rhs=2n+1
    tab = np.zeros((n, 2 * n + 2), dtype=np.float64)
    tab[:, :n] = np.eye(n)
    tab[:, n : 2 * n] = -M
    tab[:, 2 * n] = -1.0
    tab[:, 2 * n + 1] = q.copy()
    basis = list(range(n))

    leave = int(np.argmin(tab[:, 2 * n + 1]))
    enter = 2 * n

    def pivot(row: int, col: int) -> None:
        tab[row] /= tab[row, col]
        factors = tab[:, col].copy()
        factors[row] = 0.0
        tab[:] -= factors[:, None] * tab[row][None, :]
        basis[row] = col

    def next_comp(var: int) -> int:
        return var + n if var < n else var - n

    dropped = basis[leave]
    pivot(leave, enter)
    pivots = 1
    while pivots < max_pivots:
        if dropped == 2 * n:
            break
        enter = next_comp(dropped)
        col = tab[:, enter]
        cands = np.flatnonzero(col > piv_tol)
        if cands.size == 0:
            raise RuntimeError("Lemke ray termination encountered")
        ratios = tab[cands, 2 * n + 1] / col[cands]
        min_r = float(ratios.min())
        tied = cands[ratios <= min_r + 1e-12 * (1.0 + abs(min_r))]
        # Lexicographic tie-breaking against identity columns.
        if tied.size > 1:
            for c_idx in range(n):
                vals = tab[tied, c_idx] / col[tied]
                mv = float(vals.min())
                tied = tied[vals <= mv + 1e-12 * (1.0 + abs(mv))]
                if tied.size == 1:
                    break
        leave = int(tied[0])
        dropped = basis[leave]
        pivot(leave, enter)
        pivots += 1

    z = np.zeros(n, dtype=np.float64)
    for r_idx, var in enumerate(basis):
        if n <= var < 2 * n:
            z[var - n] = max(0.0, float(tab[r_idx, 2 * n + 1]))
    w = M @ z + q
    res = float(np.max(np.abs(np.minimum(z, w))))
    return z, res, pivots


def solve_canonical_3bus_parity() -> dict:
    a_n = np.array([100.0, 140.0, 120.0])
    b_n = np.array([0.5, 0.5, 0.5])
    lines = [(0, 1, 0.1, 15.0), (1, 2, 0.1, 50.0), (0, 2, 0.1, 50.0)]
    n_bus, l_cnt, slack = 3, 3, 0

    # Compute exact PTDF matrix with np.linalg.solve.
    red = [1, 2]
    B_red = np.zeros((2, 2))
    for fo, to, x, _ in lines:
        bl = 1.0 / x
        if fo != slack:
            B_red[fo - 1, fo - 1] += bl
        if to != slack:
            B_red[to - 1, to - 1] += bl
        if fo != slack and to != slack:
            B_red[fo - 1, to - 1] -= bl
            B_red[to - 1, fo - 1] -= bl
    H = np.zeros((l_cnt, n_bus))
    for rn, bus in enumerate(red):
        e = np.zeros(2)
        e[rn] = 1.0
        delta = np.linalg.solve(B_red, e)
        for li, (fo, to, x, _) in enumerate(lines):
            do = delta[fo - 1] if fo != slack else 0.0
            dd = delta[to - 1] if to != slack else 0.0
            H[li, bus] = (do - dd) / x

    # Units: w1(f0,n0,cap200,c1=15,c2=0.05), e1(f1,n1,cap200,c1=35,c2=0.05), n1(f1,n2,cap150,c1=30,c2=0.05)
    u_firm = np.array([0, 1, 1])
    u_node = np.array([0, 1, 2])
    u_cap = np.array([200.0, 200.0, 150.0])
    u_c1 = np.array([15.0, 35.0, 30.0])
    u_c2 = np.array([0.05, 0.05, 0.05])
    f_lims = np.array([ln[3] for ln in lines])
    g, n_firms = 3, 2

    def solve_poolco_or_dcopf(strategic: bool) -> dict:
        b_agg = 1.0 / float(np.sum(1.0 / b_n))
        a_bar = b_agg * float(np.sum(a_n / b_n))
        h_bar = b_agg * (H @ (1.0 / b_n))
        Ht = H - h_bar[:, None]
        d0 = Ht @ (a_n / b_n)
        Sigma = Ht @ np.diag(1.0 / b_n) @ Ht.T
        W = Ht[:, u_node]

        dim = 2 * g + 2 * l_cnt
        M = np.zeros((dim, dim))
        r = np.zeros(dim)
        M_qq = np.full((g, g), b_agg)
        if strategic:
            for i in range(g):
                for j in range(g):
                    if u_firm[i] == u_firm[j]:
                        M_qq[i, j] += b_agg
        M_qq += np.diag(u_c2)
        M[:g, :g] = M_qq
        M[:g, g : 2 * g] = np.eye(g)
        M[g : 2 * g, :g] = -np.eye(g)
        M[:g, 2 * g : 2 * g + l_cnt] = W.T
        M[:g, 2 * g + l_cnt :] = -W.T
        M[2 * g : 2 * g + l_cnt, :g] = -W
        M[2 * g + l_cnt :, :g] = W
        M[2 * g : 2 * g + l_cnt, 2 * g : 2 * g + l_cnt] = Sigma
        M[2 * g : 2 * g + l_cnt, 2 * g + l_cnt :] = -Sigma
        M[2 * g + l_cnt :, 2 * g : 2 * g + l_cnt] = -Sigma
        M[2 * g + l_cnt :, 2 * g + l_cnt :] = Sigma
        r[:g] = u_c1 - a_bar
        r[g : 2 * g] = u_cap
        r[2 * g : 2 * g + l_cnt] = f_lims + d0
        r[2 * g + l_cnt :] = f_lims - d0

        z, kkt, iters = _solve_lcp_lemke(M, r)
        q_v = z[:g]
        mu_p = z[2 * g : 2 * g + l_cnt]
        mu_m = z[2 * g + l_cnt :]
        omega = H.T @ (mu_p - mu_m)
        p_hub = b_agg * (float(np.sum((a_n + omega) / b_n)) - float(q_v.sum()))
        p_n = p_hub - omega
        d_n = (a_n - p_n) / b_n
        cs = float(0.5 * np.sum(b_n * d_n * d_n))
        cong = float(np.sum((mu_p + mu_m) * f_lims))
        f_q = np.zeros(n_firms)
        f_rev = np.zeros(n_firms)
        f_cost = np.zeros(n_firms)
        f_mcq = np.zeros(n_firms)
        for i in range(g):
            f = u_firm[i]
            f_q[f] += q_v[i]
            f_rev[f] += p_n[u_node[i]] * q_v[i]
            f_cost[f] += u_c1[i] * q_v[i] + 0.5 * u_c2[i] * q_v[i] ** 2
            f_mcq[f] += (u_c1[i] + u_c2[i] * q_v[i]) * q_v[i]
        ps = float(np.sum(f_rev - f_cost))
        q_tot = float(q_v.sum())
        sh = f_q / q_tot
        wl = sum(sh[f] * ((f_rev[f] - f_mcq[f]) / f_rev[f]) for f in range(n_firms) if f_q[f] > 1e-12)
        return {
            "hub_price": p_hub,
            "load_weighted_price": float(np.dot(p_n, d_n) / d_n.sum()),
            "total_quantity_mw": q_tot,
            "total_production_cost": float(f_cost.sum()),
            "total_consumer_surplus": cs,
            "total_producer_surplus": ps,
            "total_congestion_rent": cong,
            "total_welfare": cs + ps + cong,
            "output_hhi": float(10_000.0 * np.dot(sh, sh)),
            "weighted_lerner_index": float(wl),
            "kkt_residual": kkt,
            "iterations": iters,
        }

    def solve_bilateral() -> dict:
        off_s = 0
        off_q = n_firms * n_bus
        off_lam = off_q + g
        off_thp = off_lam + g
        off_thm = off_thp + n_firms
        off_mup = off_thm + n_firms
        off_mum = off_mup + l_cnt
        dim = off_mum + l_cnt
        M = np.zeros((dim, dim))
        r = np.zeros(dim)
        for f in range(n_firms):
            for n in range(n_bus):
                row = off_s + f * n_bus + n
                for gf in range(n_firms):
                    M[row, off_s + gf * n_bus + n] = 2.0 * b_n[n] if gf == f else b_n[n]
                M[row, off_thp + f] = 1.0
                M[row, off_thm + f] = -1.0
                for li in range(l_cnt):
                    M[row, off_mup + li] = -H[li, n]
                    M[row, off_mum + li] = H[li, n]
                r[row] = -a_n[n]
        for i in range(g):
            rq = off_q + i
            rl = off_lam + i
            f = u_firm[i]
            ni = u_node[i]
            M[rq, rq] = u_c2[i]
            M[rq, rl] = 1.0
            M[rq, off_thp + f] = -1.0
            M[rq, off_thm + f] = 1.0
            for li in range(l_cnt):
                M[rq, off_mup + li] = H[li, ni]
                M[rq, off_mum + li] = -H[li, ni]
            r[rq] = u_c1[i]
            M[rl, rq] = -1.0
            r[rl] = u_cap[i]
        for f in range(n_firms):
            rp, rm = off_thp + f, off_thm + f
            for i in range(g):
                if u_firm[i] == f:
                    M[rp, off_q + i] = 1.0
                    M[rm, off_q + i] = -1.0
            for n in range(n_bus):
                M[rp, off_s + f * n_bus + n] = -1.0
                M[rm, off_s + f * n_bus + n] = 1.0
        for li in range(l_cnt):
            rp, rm = off_mup + li, off_mum + li
            for i in range(g):
                M[rp, off_q + i] -= H[li, u_node[i]]
                M[rm, off_q + i] += H[li, u_node[i]]
            for f in range(n_firms):
                for n in range(n_bus):
                    M[rp, off_s + f * n_bus + n] += H[li, n]
                    M[rm, off_s + f * n_bus + n] -= H[li, n]
            r[rp] = f_lims[li]
            r[rm] = f_lims[li]

        z, kkt, iters = _solve_lcp_lemke(M, r)
        s_mat = z[off_s:off_q].reshape(n_firms, n_bus)
        q_v = z[off_q:off_lam]
        mu_p = z[off_mup:off_mum]
        mu_m = z[off_mum:]
        omega = H.T @ (mu_p - mu_m)
        d_n = s_mat.sum(axis=0)
        p_n = a_n - b_n * d_n
        cs = float(0.5 * np.sum(b_n * d_n * d_n))
        cong = float(np.sum((mu_p + mu_m) * f_lims))
        f_q = np.zeros(n_firms)
        f_cost = np.zeros(n_firms)
        f_mcq = np.zeros(n_firms)
        f_wgen = np.zeros(n_firms)
        for i in range(g):
            f = u_firm[i]
            f_q[f] += q_v[i]
            f_cost[f] += u_c1[i] * q_v[i] + 0.5 * u_c2[i] * q_v[i] ** 2
            f_mcq[f] += (u_c1[i] + u_c2[i] * q_v[i]) * q_v[i]
            f_wgen[f] += omega[u_node[i]] * q_v[i]
        net_rev = np.array([float(np.dot(p_n + omega, s_mat[f]) - f_wgen[f]) for f in range(n_firms)])
        ps = float(np.sum(net_rev - f_cost))
        q_tot = float(d_n.sum())
        sh = f_q / q_tot
        wl = sum(sh[f] * ((net_rev[f] - f_mcq[f]) / net_rev[f]) for f in range(n_firms) if f_q[f] > 1e-12)
        return {
            "hub_price": float(p_n[slack]),
            "load_weighted_price": float(np.dot(p_n, d_n) / q_tot),
            "total_quantity_mw": q_tot,
            "total_production_cost": float(f_cost.sum()),
            "total_consumer_surplus": cs,
            "total_producer_surplus": ps,
            "total_congestion_rent": cong,
            "total_welfare": cs + ps + cong,
            "output_hhi": float(10_000.0 * np.dot(sh, sh)),
            "weighted_lerner_index": float(wl),
            "kkt_residual": kkt,
            "iterations": iters,
        }

    return {
        "ptdf_line0_bus1": float(H[0, 1]),
        "poolco": solve_poolco_or_dcopf(True),
        "competitive_dcopf": solve_poolco_or_dcopf(False),
        "bilateral": solve_bilateral(),
    }


def solve_sfe_parity() -> dict:
    """Independent Klemperer-Meyer / Green-Newbery asymmetric SFE via SciPy brentq + RK45."""
    c0 = 20.0
    c2 = np.array([0.02, 0.05, 0.10], dtype=np.float64)
    gamma = 8.0
    demand_intercept = 2000.0

    def betas_of_z(z: float) -> np.ndarray:
        return (2.0 * z) / (2.0 + c2 * z + np.sqrt(4.0 + (c2 * z) ** 2))

    z_hi = gamma + float(np.sum(1.0 / c2))
    z_star = float(optimize.brentq(lambda z: z - gamma - float(betas_of_z(z).sum()), gamma, z_hi, xtol=1e-15, rtol=1e-15))
    betas = betas_of_z(z_star)

    def rhs(p: float, s: np.ndarray) -> np.ndarray:
        m = len(s)
        R = s / (p - c0 - c2 * s)
        return (R.sum() / (m - 1)) - R - gamma / (m - 1)

    p_start, p_end = 30.0, 80.0
    s0 = betas * (p_start - c0)
    ivp = solve_ivp(rhs, (p_start, p_end), s0, method="RK45", rtol=1e-12, atol=1e-12)
    s_end = ivp.y[:, -1]
    slopes_end = rhs(p_end, s_end)

    # Clear at theta = 400.0: sum_i beta_i * (p - c0) = A - gamma * p + theta
    theta = 400.0
    b_sum = float(betas.sum())
    p_clear = (demand_intercept + theta + b_sum * c0) / (gamma + b_sum)
    q_i = betas * (p_clear - c0)
    q_tot = float(q_i.sum())
    mc_i = c0 + c2 * q_i
    w_lerner = float(np.sum((q_i / q_tot) * ((p_clear - mc_i) / p_clear)))

    exact_end = betas * (p_end - c0)
    max_ode_err = float(max(np.max(np.abs(s_end - exact_end)), np.max(np.abs(slopes_end - betas))))

    return {
        "linear_slopes": betas.tolist(),
        "ode_terminal_quantities": s_end.tolist(),
        "ode_terminal_slopes": slopes_end.tolist(),
        "max_ode_linear_error": max_ode_err,
        "shock_400_clearing_price": float(p_clear),
        "shock_400_total_quantity_mw": q_tot,
        "shock_400_weighted_lerner": w_lerner,
    }


def run_parity_oracle(data: MarketData) -> dict:
    t0 = time.perf_counter()
    a, b = calibrate_cournot_demand(data)
    bbw_full, hourly_p_full = solve_bbw_deterministic(data, derated=False)
    bbw_der, _ = solve_bbw_deterministic(data, derated=True)
    piv_full, hourly_rsi_full, firm_piv_full = solve_pivotal(data, derated=False)
    piv_der, _, _ = solve_pivotal(data, derated=True)
    crn = solve_cournot_single_node(data, a, b, tol=1e-11)
    net3 = solve_canonical_3bus_parity()
    sfe = solve_sfe_parity()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "engine": "python_numpy_scipy",
        "num_units": data.num_units,
        "num_firms": data.num_firms,
        "num_hours": data.num_hours,
        "elapsed_ms": elapsed_ms,
        "demand_calibration": {
            "cournot_intercept": a,
            "cournot_slope": b,
            "elasticity": -0.2,
            "price_cap": 1000.0,
        },
        "bbw_full_capacity": bbw_full,
        "bbw_efor_derated": bbw_der,
        "hourly_competitive_prices_full": hourly_p_full[:250].tolist(),
        "pivotal_full_capacity": piv_full,
        "pivotal_efor_derated": piv_der,
        "hourly_market_rsi_full": [None if math.isnan(x) else float(x) for x in hourly_rsi_full[:250]],
        "firm_pivotal_hours_full": firm_piv_full,
        "cournot_single_node": {k: v for k, v in crn.items() if not k.startswith("firm_")},
        "cournot_firm_quantities_mw": crn["firm_quantities_mw"],
        "cournot_firm_profits": crn["firm_profits"],
        "network_3bus_parity": net3,
        "sfe_parity": sfe,
    }


def run_bench_pipeline(
    data: MarketData,
    draws: int,
    bootstrap_reps: int,
    runs: int,
    seed: int = 20_021_201,
) -> dict:
    a, b = calibrate_cournot_demand(data)

    def single_run() -> tuple[float, dict[str, float], dict]:
        t0 = time.perf_counter()
        t_bbw = time.perf_counter()
        bbw_res = solve_bbw_mc_and_bootstrap(
            data, num_draws=draws, bootstrap_reps=bootstrap_reps, block_hours=24, seed=seed
        )
        bbw_ms = (time.perf_counter() - t_bbw) * 1000.0

        t_piv = time.perf_counter()
        piv_res, _, _ = solve_pivotal(data, derated=True, run_permutation=True)
        piv_ms = (time.perf_counter() - t_piv) * 1000.0

        t_crn = time.perf_counter()
        crn_res = solve_cournot_single_node(data, a, b, tol=1e-9, max_iter=4000)
        crn_ms = (time.perf_counter() - t_crn) * 1000.0

        t_sfe = time.perf_counter()
        _ = solve_sfe_parity()
        sfe_ms = (time.perf_counter() - t_sfe) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        comp = {"bbw": bbw_ms, "pivotal": piv_ms, "cournot": crn_ms, "sfe": sfe_ms}
        est = {
            "weighted_observed_price": bbw_res["weighted_observed_price"],
            "weighted_competitive_price": bbw_res["weighted_competitive_price"],
            "total_oligopoly_rent": bbw_res["total_oligopoly_rent"],
            "bbw_weighted_lerner_index": bbw_res["bbw_weighted_lerner_index"],
            "mean_market_rsi": piv_res["mean_market_rsi"],
            "share_hours_rsi_below_1": piv_res["share_hours_rsi_below_1"],
            "capacity_hhi": piv_res["capacity_hhi"],
            "cournot_hub_price": crn_res["hub_price"],
            "cournot_weighted_lerner_index": crn_res["weighted_lerner_index"],
            "cournot_kkt_residual": crn_res["kkt_residual"],
        }
        return total_ms, comp, est

    run_ms = []
    comp_runs = []
    last_est = {}
    for _ in range(runs):
        ms, comp, est = single_run()
        run_ms.append(ms)
        comp_runs.append(comp)
        last_est = est

    return {
        "runs": runs,
        "draws": draws,
        "bootstrap_replications": bootstrap_reps,
        "num_units": data.num_units,
        "num_firms": data.num_firms,
        "num_hours": data.num_hours,
        "median_ms": float(np.median(run_ms)),
        "mean_ms": float(np.mean(run_ms)),
        "min_ms": float(np.min(run_ms)),
        "max_ms": float(np.max(run_ms)),
        "runs_ms": run_ms,
        "median_component_ms": {
            k: float(np.median([c[k] for c in comp_runs])) for k in ["bbw", "pivotal", "cournot", "sfe"]
        },
        "peak_rss_mb": peak_rss_mb(),
        "key_estimates": last_est,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python/NumPy/SciPy oracle and benchmark for powermkt-rs.")
    parser.add_argument("--input", type=Path, default=None, help="Run on a single CSV instead of default parity.csv + scale.csv.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path (default: benchmarks/python_results.json).")
    parser.add_argument("--parity-only", action="store_true", help="Run deterministic parity oracle only (skip MC timing).")
    parser.add_argument("--draws", type=int, default=30, help="BBW Monte Carlo draws for timing benchmark (default: 30).")
    parser.add_argument("--bootstrap", type=int, default=200, help="Circular block bootstrap reps for timing benchmark.")
    parser.add_argument("--runs", type=int, default=3, help="Benchmark repetitions for median timing (default: 3).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_path = args.output or (repo_root / "benchmarks" / "python_results.json")

    if args.input is not None:
        t_io = time.perf_counter()
        data = load_unified_csv(args.input)
        io_ms = (time.perf_counter() - t_io) * 1000.0
        result: dict = {"io_ms": io_ms, "peak_rss_mb": peak_rss_mb()}
        if args.parity_only:
            result["parity"] = run_parity_oracle(data)
        else:
            result["bench"] = run_bench_pipeline(data, args.draws, args.bootstrap, args.runs)
            result["scale_ms_median"] = float(result["bench"]["median_ms"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return

    parity_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    scale_csv = repo_root / "benchmarks" / "data" / "scale.csv"
    if not parity_csv.exists() or not scale_csv.exists():
        raise FileNotFoundError(
            "Missing benchmarks/data/parity.csv or scale.csv; run benchmarks/generate_data.py first."
        )

    t0 = time.perf_counter()
    p_data = load_unified_csv(parity_csv)
    p_io_ms = (time.perf_counter() - t0) * 1000.0
    p_parity = run_parity_oracle(p_data)
    p_bench = run_bench_pipeline(p_data, args.draws, args.bootstrap, runs=args.runs) if not args.parity_only else None

    t1 = time.perf_counter()
    s_data = load_unified_csv(scale_csv)
    s_io_ms = (time.perf_counter() - t1) * 1000.0
    s_parity = run_parity_oracle(s_data)
    s_bench = run_bench_pipeline(s_data, args.draws, args.bootstrap, runs=args.runs) if not args.parity_only else None

    payload = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "peak_rss_mb": peak_rss_mb(),
        "scale_ms_median": float(s_bench["median_ms"]) if s_bench is not None else None,
        "parity_dataset": {
            "path": str(parity_csv),
            "io_ms": p_io_ms,
            "parity": p_parity,
            "bench": p_bench,
        },
        "scale_dataset": {
            "path": str(scale_csv),
            "io_ms": s_io_ms,
            "parity": s_parity,
            "bench": s_bench,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {
        "output": str(out_path),
        "peak_rss_mb": payload["peak_rss_mb"],
        "scale_ms_median": payload["scale_ms_median"],
        "parity_oracle_ms": p_parity["elapsed_ms"],
        "parity_bench_median_ms": p_bench["median_ms"] if p_bench else None,
        "scale_oracle_ms": s_parity["elapsed_ms"],
        "scale_bench_median_ms": s_bench["median_ms"] if s_bench else None,
        "scale_bench_components_ms": s_bench["median_component_ms"] if s_bench else None,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
