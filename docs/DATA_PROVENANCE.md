# Data Provenance: `powermkt-rs`

All benchmark and parity generator fleets in `benchmarks/data/` are constructed from real public US Energy Information Administration (EIA) microdata. Generated CSVs under `benchmarks/data/*.csv` are gitignored and reproduced deterministically via `benchmarks/generate_data.py` (fixed seed = 42).

## Primary Agency Sources

| File (in `$REAL_DATA_DIR`) | Agency & Form | Rows | Columns | Coverage |
|---|---|---|---|---|
| `eia_form860_generators_real.csv` | US EIA Form 860 (2025), Schedule 3 — Generator Data | 14,999 data rows (1 leading title banner skipped) | 73 | Operable (`OP`): 13,386; Standby (`SB`): 980; Out of service (`OS`): 465; `OA`: 168 |
| `eia_form923_gen_fuel_real.csv` | US EIA Form 923, Page 1 — Generation and Fuel Data | 7,875 data rows | 97 | 3,545 unique plants; 1,791 valid `(Plant Id, Prime Mover, Fuel)` heat-rate keys in `[5.0, 20.0]` MMBtu/MWh |

## Processing & Join Logic

1. Filter Form EIA-860 strictly to operable generators (`Status == "OP"`) with positive capacity (`Summer Capacity (MW)` when positive, otherwise `Nameplate Capacity (MW)`).
2. Aggregate Form EIA-923 `Elec Fuel Consumption MMBtu` and `Net Generation (Megawatthours)` by `(Plant Id, Reported Prime Mover, Reported Fuel Type Code)`.
3. Compute realized net heat rate `h = ElecFuelMMBtu / NetGenMWh`, retaining physically valid observations in `[5.0, 20.0]` MMBtu/MWh (2,767 directly matched operable units, including 2,521 dispatchable thermal units).
4. Map EIA energy source codes and prime movers to fuel categories, must-take flags (`Nuclear`, `Hydro`, `Wind`, `Solar`, `Geothermal`, `Biomass`, `Storage`), and standard EIA/NERC-GADS/EPA reference variable O&M ($/MWh), EFOR, and CO2 intensity (metric ton/MMBtu) parameters:
   - Delivered fuel prices: Natural Gas `$3.50/MMBtu`, Coal `$2.40/MMBtu`, Oil `$14.00/MMBtu`, Nuclear `$0.75/MMBtu`.
   - Carbon allowance price: `$12.00/metric ton CO2`.
   - Administrative price cap (VOLL): `$1,000/MWh`; reference demand elasticity: `-0.2`.

## Generated Benchmark & Parity Datasets (`benchmarks/generate_data.py`, seed = 42)

| Output File | Real Fleet Slice | Units | Firms | Must-Take | Total / Dispatchable Cap (MW) | Direct EIA-923 HR | Positive HR (min / med / max) | Hours | File Size |
|---|---|---|---|---|---|---|---|---|---|
| `benchmarks/data/parity.csv` | Top 6 TX utilities (46 largest dispatchable thermal + 4 nuclear) | 50 | 6 (5 strategic, 1 fringe) | 4 | 24,052.50 / 19,072.50 | 50 / 50 | 9.415 / 11.121 / 13.771 | 168 (1 week) | 18.2 KB |
| `benchmarks/data/scale.csv` | Largest 1,500 directly matched operable US units | 1,500 | 324 (all strategic) | 106 | 476,635.31 / 378,254.91 | 1,500 / 1,500 | 5.057 / 10.879 / 18.968 (1,488 positive-HR thermal/nuclear; 12 zero-HR non-nuclear must-take, all-unit median 10.877) | 8,760 (1 year) | 726.4 KB |

### Synthesized Market-Clearing Series (Not Raw Agency Observations)

Because EIA Forms 860 and 923 report plant assets and annual fuel/generation rather than hourly ISO clearing prices, the following columns are deterministically calibrated from each fleet's real capacity and marginal-cost stack (documented transparently; zero mock claims of ISO actuals):
- Hourly `gross_demand_mw`, `must_take_mw`, `net_imports_mw` (diurnal, weekly, and seasonal cycles; `parity.csv` includes 2 scarcity hours and 46 hours with dynamic `fuel_price_multiplier != 1.0`).
- Hourly `observed_price` (competitive clearing price from the real stack plus a tightness-dependent oligopoly markup, capped at `$1,000/MWh`).
- Firm `forward_contract_mw` obligations (BMS 2008 contract-adjustment testing: top 4 strategic TX utilities in `parity.csv`, top 10 largest US utilities in `scale.csv`).

### Canonical 3-Bus Network & Asymmetric SFE Anchors

- `network_3bus_parity` (POOLCO, Competitive DC-OPF, Bilateral no-arbitrage) and `sfe_parity` (3-firm asymmetric linear vs RK45(4) ODE, shock `theta = 400`) use the deterministic textbook test configurations defined identically in `crates/powermkt-cli/src/main.rs` and `benchmarks/bench_python.py`.
