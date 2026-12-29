# PhD Econometrics & Energy Finance Guide: `powermkt-rs`

**Applied Research, Identification, Finite-Sample Inference, and Replication Migration for Wholesale Electricity Market Power**

This guide accompanies [`examples/phd_replication.rs`](../examples/phd_replication.rs) and [`docs/MATH_SPEC.md`](MATH_SPEC.md). It is written for PhD students, applied industrial organization (IO) economists, and energy finance researchers building referee-ready empirical replications, structural policy counterfactuals, and Monte Carlo power studies in pure base Rust (`powermkt-core`, zero external crates).

To reproduce every Monte Carlo cell, diagnostic statistic, and LaTeX table cited below (~0.2 s on a 16-thread host, zero external downloads):

```bash
cargo run --release --example phd_replication
```

---

## 1. Econometric Roadmap: Matching the Estimator to the Research Question

| Research Question | Primary Paper | `powermkt-core` Module | Main Output & Key Diagnostic |
|---|---|---|---|
| How much of observed wholesale expenditure is oligopoly markup vs. production cost, Ricardian rent, and scarcity rent? | Borenstein, Bushnell & Wolak (2002, *AER*) | `bbw::BbwEstimator` | `weighted_lerner_index`, `total_oligopoly_rent`, `decomposition_residual == 0`, `inference.{lerner_hac_se, lerner_cluster_se, sign_permutation_p_value}`, `bootstrap` |
| How often is a single firm or top-3 coalition structurally pivotal, and how much do forward contracts mitigate withholding? | Sheffrin (2002); Bushnell, Mansur & Saravia (2008, *AER*) | `pivotal::PivotalAnalyzer` | `share_hours_rsi_below_1`, `share_hours_net_rsi_below_1`, `share_hours_joint_k_pivotal`, `mean_net_capacity_hhi`, `diagnostics.{sheffrin_rsi_slope, welch_p_value, permutation_p_value}` |
| What is the range of equilibrium markups when strategic generators submit complete bid schedules under demand uncertainty? | Klemperer & Meyer (1989, *Econometrica*); Green & Newbery (1992, *JPE*) | `sfe::SfeSolver` | `linear_slopes`, `clear_at_shocks`, `is_monotone` (SOC), `max_foc_residual <= 1e-10`, `termination` |
| How do transmission congestion, market design (POOLCO vs. Bilateral), line expansion, carbon pricing, and contracting shift nodal LMPs and welfare? | Hobbs (2001); Metzler, Hobbs & Pang (2003); Borenstein, Bushnell & Stoft (2000, *RAND*) | `cournot::CournotSolver` | `hub_price`, `load_weighted_price`, `total_welfare`, `total_congestion_rent`, `weighted_lerner_index`, `kkt_residual <= 1e-10` |

---

## 2. Exact Equations, Identification Assumptions & Common Pitfalls

### 2.1 BBW (2002) Competitive Benchmark, Expenditure Decomposition & Inference

#### Equations

For each dispatchable generator $i \in \mathcal{G}_{\text{disp}}$ in hour $t \in \{0, \dots, T-1\}$, constant marginal cost intercept and optional convex quadratic cost slope are:

$$c_{1,i,t} = h_i \, p_{i,t}^{\text{fuel}} + \text{VOM}_i + e_i \, \tau_{e,t}, \qquad C_{i,t}(q_i) = c_{1,i,t} q_i + \frac{1}{2} c_{2,i} q_i^2.$$

Given residual dispatchable demand $Q_t^{\text{res}} = Q_t^{\text{gross}} - Q_t^{\text{mt}} - Q_t^{\text{imp}}$ and independent forced-outage availability draws $a_{i,t}^{(s)} \sim \text{Bernoulli}(1 - \phi_i)$ ($\tilde{K}_{i,t}^{(s)} = a_{i,t}^{(s)} K_i$, $s = 1, \dots, S$), the competitive counterfactual clears the merit-order supply correspondence $S_{t,s}^{\text{comp}}(p)$ at $Q_t^{\text{res}}$ (or administrative price cap / VOLL $\bar{P}_t$ whenever $Q_t^{\text{res}} > K_t^{(s)}$). Averaging over $S$ draws decomposes observed wholesale expenditure $E_t = P_t^{\text{obs}} Q_t^{\text{res}}$ identically into four terms:

$$E_t = \widehat{\text{PC}}_t + \widehat{\text{IR}}_t + \widehat{\text{SR}}_t + \widehat{\Delta R}_t,$$

where $\widehat{\text{PC}}_t = S^{-1}\sum_s C_{t,s}^{\text{comp}}$, $\widehat{\text{IR}}_t = S^{-1}\sum_s \bigl(\min(P_{t,s}^{\text{comp}}, c_{\max,t}^{(s)}) Q_t^{\text{res}} - C_{t,s}^{\text{comp}}\bigr)$, $\widehat{\text{SR}}_t = S^{-1}\sum_s \max(0, P_{t,s}^{\text{comp}} - c_{\max,t}^{(s)}) Q_t^{\text{res}}$, and $\widehat{\Delta R}_t = (P_t^{\text{obs}} - \hat{P}_t^{\text{comp}}) Q_t^{\text{res}}$. The aggregate load-weighted BBW Lerner index is the ratio estimator:

$$\bar{L}_w = \frac{\sum_{t=0}^{T-1} \widehat{\Delta R}_t}{\sum_{t=0}^{T-1} E_t} = \frac{\bar{P}_w^{\text{obs}} - \bar{P}_w^{\text{comp}}}{\bar{P}_w^{\text{obs}}}.$$

Under constant-elasticity demand $Q_t^{\text{dem}}(P) = Q_t^{\text{res}} (P / P_t^{\text{obs}})^{\varepsilon}$ ($\varepsilon < 0$), Harberger deadweight loss in draw $s$ (when $P_t^{\text{obs}} > P_{t,s}^*(\varepsilon)$ and $Q_{t,s}^*(\varepsilon) > Q_t^{\text{res}}$) is:

$$\text{DWL}_{t,s}(\varepsilon) = \int_{Q_t^{\text{res}}}^{Q_{t,s}^*(\varepsilon)} P_t^{\text{obs}}\left(\frac{q}{Q_t^{\text{res}}}\right)^{1/\varepsilon} dq - \Bigl(C_{t,s}^{\text{comp}}(Q_{t,s}^*(\varepsilon)) - C_{t,s}^{\text{comp}}(Q_t^{\text{res}})\Bigr).$$

For ratio-estimator inference on $\bar{L}_w$, define the exact first-order delta-method influence series $u_t = \widehat{\Delta R}_t - \bar{L}_w E_t$ (so $\sum_t u_t = 0$) and centered hourly rent $y_t = \widehat{\Delta R}_t - \overline{\Delta R}$. `powermkt-core` computes four distinct variance estimators:

1. **Outage Monte Carlo variance** (`oligopoly_rent_mc_se`): $\sqrt{\sum_t (Q_t^{\text{res}})^2 \frac{1}{S(S-1)}\sum_{s=1}^S (P_{t,s}^{\text{comp}} - \hat{P}_t^{\text{comp}})^2}$ (measures simulation error from finite $S$, *not* time-series sampling variance).
2. **Newey-West Bartlett HAC** (`hac_se_total_rent`, `lerner_hac_se`): bandwidth $L = \min\!\bigl(\lfloor 4 (T/100)^{2/9}\rfloor, T - 1\bigr)$, Bartlett weights $w_\ell = 1 - \ell / (L + 1)$, finite-sample scaling $T / (T - 1)$, and $|\sum_t E_t|^{-1}$ delta-method scaling for $\bar{L}_w$.
3. **24-hour day-cluster CR1** (`cluster_se_total_rent`, `lerner_cluster_se`): partitions hours into $M = \lceil T / b \rceil$ contiguous blocks (default $b = 24$ hours), sums $g_m = \sum_{t \in \mathcal{B}_m} u_t$, applies small-cluster scaling $\frac{M}{M - 1}$, and evaluates two-sided $p$-values against Student-$t_{M-1}$.
4. **Rademacher block sign-permutation** (`sign_permutation_p_value`) & **Politis-Romano circular moving-block bootstrap** (`bootstrap`): exact finite-sample randomization test flipping signs of the $M$ block sums $G_m = \sum_{t \in \mathcal{B}_m} \widehat{\Delta R}_t$ across 1,000 draws, plus $B$ circular resamples of length-$b$ blocks yielding percentile confidence intervals.

#### Identification Assumptions

- **A1 (Measured engineering marginal costs):** Unit heat rates $h_i$, delivered spot fuel prices $p_{i,t}^{\text{fuel}}$, variable O&M $\text{VOM}_i$, and allowance prices $\tau_{e,t}$ capture true short-run opportunity cost without omitted bilateral take-or-pay distortions.
- **A2 (Exogenous forced outages):** Outage realizations $a_{i,t}^{(s)}$ are independent of strategic bidding incentives. If strategic firms economically withhold by declaring fake outages during high-demand hours, true competitive supply is larger than observed availability, biasing $\hat{P}_t^{\text{comp}}$ upward and $\bar{L}_w$ *downward* (conservative lower bound on market power).
- **A3 (Static separability across hours):** Minimum up/down times, ramping limits, and thermal start-up costs are omitted from the static merit-order stack. In thermal-dominated peaks, omitted start-up costs bias $\hat{P}_t^{\text{comp}}$ downward during shoulder hours and slightly upward if peaking units run out of merit; Mansur (2008, *REStat*) shows how to bound this effect.
- **A4 (Exogenous must-take & price-taking net imports):** $Q_t^{\text{mt}}$ and $Q_t^{\text{imp}}$ are treated as price-inelastic in the baseline decomposition; if neighboring regions export more in response to domestic exercise of market power, $\widehat{\Delta R}_t$ understates the counterfactual competitive import reduction unless elastic import supply is modeled explicitly (BBW 2002, Section III.A).
- **A5 (Stationary weakly dependent markup errors for inference):** Day-cluster CR1 requires weak dependence across calendar days ($M \ge 7$ days; ideally $M \ge 30$); circular block bootstrap requires block length $b$ long enough to span the diurnal correlation horizon ($b = 24$ h or $168$ h).

#### Pitfalls Demonstrated Live in `examples/phd_replication.rs`

1. **Naive i.i.d. SEs fail catastrophically on hourly power data.** Under stationary AR(1) price shocks ($\rho = 0.75$, $\sigma_\eta = \$6$/MWh), Table 1 Panel A shows naive i.i.d. 95% CIs achieve only **50.8%–57.2% coverage** (empirical size **45.2%–47.4%** at nominal $\alpha = 0.05$) regardless of whether $T = 168$ or $T = 2{,}160$ hours.
2. **Automatic-bandwidth Newey-West HAC still under-covers under strong hourly persistence.** Because $L = \lfloor 4(T/100)^{2/9}\rfloor$ grows slowly ($L = 4$ at $T=168$ up to $L = 7$ at $T=2{,}160$) and Bartlett weights shrink linearly, HAC still exhibits **78.4%–87.6% coverage** (size **14.6%–20.8%**). By contrast, **24-hour day-cluster CR1 ($t_{M-1}$)** achieves **92.2%–96.0% coverage** and **5.8%–6.8% size** across all sample sizes, and **Rademacher block sign-permutation** keeps size at **3.8%–6.6%**.
3. **Raw percentile block bootstrap under-covers when cluster count $M$ is tiny.** In Table 1 Panel B, at $T = 168$ ($M = 7$ day blocks), the unstudentized 24-hour circular block bootstrap achieves **82.0%–82.5% coverage** (rising to **89.5%–90.0%** at $T = 720$, $M = 30$ blocks), whereas CR1 with $t_{M-1}$ critical values achieves **92.0%** at $M = 7$ because $t_{6, 0.975} = 2.447$ widens the interval by 25% over $z_{0.975} = 1.960$ (Cameron, Gelbach & Miller 2008). Use CR1 ($t_{M-1}$) or Rademacher sign-permutation when $M < 30$.
4. **Jensen's inequality and VOLL cap sensitivity in BBW Monte Carlo outages.** In Table 3 Panel A (`parity.csv`, 50 TX units), switching from deterministic EFOR derating to 100-draw Monte Carlo forced outages raises $\bar{P}_w^{\text{comp}}$ by **+$26.42/MWh** (`$73.04` $\to$ `$99.46/MWh`) and scarcity rent share from **31.4% to 64.4%**, flipping $\bar{L}_w$ from **+0.0739** to **-0.2611**! Why? Because `parity.csv`'s synthetic observed prices were calibrated off the *full-capacity* stack (`$64.38/MWh`, $\bar{L}_w = +0.1837$), whereas on a 50-unit fleet near 90%+ load, a single lumpy thermal outage pushes draws past capacity into the `$1,000/MWh` administrative VOLL cap. Always report deterministic full, deterministic derated, and Monte Carlo outage rows side-by-side and match `default_price_cap` to the ISO's actual scarcity-pricing cap (or operating-reserve demand curve ceiling).

---

### 2.2 PSI, RSI, TPS, HHI & BMS (2008) Structural Market Screens

#### Equations

Let $K_{f,t}^{\text{avail}}$ be firm $f$'s available dispatchable capacity (full or EFOR-derated), $K_t^{\text{tot}} = \sum_{f=1}^F K_{f,t}^{\text{avail}}$, and $K_{f,t}^{\text{net}} = \max(0, K_{f,t}^{\text{avail}} - q_{f,t}^c)$ be net uncontracted capacity after forward/retail obligations $q_{f,t}^c \ge 0$:

$$\text{RSI}_{f,t} = \frac{K_t^{\text{tot}} - K_{f,t}^{\text{avail}}}{Q_t^{\text{res}}}, \qquad \text{RSI}_{f,t}^{\text{net}} = \frac{K_t^{\text{tot}} - K_{f,t}^{\text{net}}}{Q_t^{\text{res}}}, \qquad \text{PSI}_{f,t} = \mathbf{1}\!\left[\text{RSI}_{f,t} < 1\right].$$

The FERC/PJM Three-Pivotal-Supplier ($k = 3$) screen tests whether the $k$ largest firms are jointly pivotal ($\text{RSI}_t^{(k)} < 1$). With normalized capacity shares $s_{f,t}$ and forward-contract ratio $s_{f,t}^c = q_{f,t}^c / Q_t^{\text{res}}$, the BMS (2008) theoretical Cournot-Lerner index is:

$$\bar{L}_t^{\text{BMS}} = \frac{\text{HHI}_t^{\text{norm}} - \sum_{f=1}^F s_{f,t} s_{f,t}^c}{|\varepsilon_t|}, \qquad \text{HHI}_t = 10{,}000 \sum_{f=1}^F s_{f,t}^2.$$

Sheffrin (2002) reduced-form diagnostics regress observed wholesale clearing prices (or BBW hourly markups via `PivotalAnalyzer::regress_markups_on_rsi`) on hourly $\text{RSI}_t$:

$$P_t^{\text{obs}} = \beta_0 + \beta_1 \text{RSI}_t + u_t,$$

reporting classical OLS, White HC1, Newey-West HAC, and 24-hour day-cluster CR1 standard errors, alongside a Welch-Satterthwaite unequal-variance $t$-test comparing tight hours ($\text{RSI}_t < 1.10$) against unconstrained hours ($\text{RSI}_t \ge 1.10$) and a 1,000-shuffle Fisher-Yates randomization $p$-value.

#### Identification Assumptions & Pitfalls

- **A1 (Observed contract coverage):** BMS (2008) shows that ignoring retail obligations / bilateral contracts severely overstates withholding incentives. In Table 3 Panel B, gross $\text{RSI} < 1.0$ occurs in **61.9%** of hours (`Mean Gross RSI = 0.946`, `BMS L = 1.1871`), whereas baseline contracts cut net pivotal hours to **49.4%** (`Mean Net RSI = 1.073`, `BMS L = 0.8827`) and a 50% contracting mandate cuts net pivotal hours to **33.9%** (`Mean Net RSI = 1.213`, `BMS L = 0.3630`).
- **A2 (Exogeneity of contracts vs. Allaz-Vila):** Treating $q_{f,t}^c$ as predetermined holds in short-run spot-market estimation (contracts signed months ahead), but long-run merger counterfactuals should recognize that firms re-optimize contract coverage after horizontal consolidation (Allaz & Vila 1993).
- **A3 (HC1 is NOT valid in Sheffrin hourly regressions):** Table 2 proves this decisively under heteroskedastic AR(1) errors ($\rho = 0.70$): **both classical OLS and White HC1 suffer 30.4%–34.4% false-rejection rates** (63.6%–70.4% 95% CI coverage) even at $T = 2{,}160$ hours! Day-cluster CR1 restores exact size (**4.8%–5.6%**) and coverage (**93.6%–96.8%**).
- **A4 (Omitted cost shifters in Sheffrin price regressions):** Because high-demand hours simultaneously lower $\text{RSI}_t$ and move up the convex merit-order cost curve, regressing raw $P_t^{\text{obs}}$ on $\text{RSI}_t$ conflates competitive scarcity slope with strategic withholding. Regressing BBW hourly markups $P_t^{\text{obs}} - \hat{P}_t^{\text{comp}}$ on $\text{RSI}_t$ (`PivotalAnalyzer::regress_markups_on_rsi`) strips out competitive cost variation.

---

### 2.3 Klemperer-Meyer (1989) & Green-Newbery (1992) Asymmetric SFE

#### Equations

For $N \ge 2$ strategic firms with convex quadratic costs $C_i(q_i) = c_{1,i} q_i + \frac{1}{2} c_{2,i} q_i^2$, capacity $K_i$, forward contracts $q_i^c$, active unconstrained set $\mathcal{A}(p) = \{i : 0 < S_i(p) < K_i\}$ of size $m \ge 2$, and effective residual demand slope $\gamma_{\text{eff}}(p) = \gamma + \gamma_f \mathbf{1}[p > c_f] > 0$, define $R_i(p, S_i) = (S_i(p) - q_i^c) / (p - c_{1,i} - c_{2,i} S_i(p))$. Applying the exact Sherman-Morrison inverse of $M_{\mathcal{A}} = \mathbf{1}_m \mathbf{1}_m^\top - I_m$ gives the $O(N)$-per-stage asymmetric SFE ODE:

$$S_i'(p) = \frac{1}{m - 1}\sum_{k \in \mathcal{A}(p)} R_k(p, S_k) - R_i(p, S_i) - \frac{\gamma_{\text{eff}}(p)}{m - 1}, \qquad \forall i \in \mathcal{A}(p),$$

integrated via 7-stage adaptive Dormand-Prince RK45(4) (`rtol = atol = 1e-12`) with exact active-set event localization at $S_i(p) \in \{0, K_i\}$ and cubic Hermite shock clearing. When $c_{1,i} = c_0$, $c_{2,i} > 0$, $q_i^c = 0$, and capacities do not bind, the unique linear fixed point $S_i(p) = \beta_i (p - c_0)$ solves $Z - \gamma - \sum_i \beta_i(Z) = 0$ with cancellation-free slopes $\beta_i(Z) = 2Z / \bigl(2 + c_{2,i} Z + \sqrt{4 + c_{2,i}^2 Z^2}\bigr)$.

#### Identification Assumptions & Pitfalls

- **A1 (Multiplicity under bounded shock support):** When $\theta \in [\underline{\theta}, \bar{\theta}]$ is bounded, a continuum of valid SFEs exists between the linear/competitive lower envelope and the Green-Newbery `BackwardFromCournotMax` upper envelope. Table 4 Panel B illustrates this exact span on a 3-firm asymmetric oligopoly ($c_2 = [0.02, 0.03, 0.04]$, $\gamma = 8.0$, $\theta \in [0, 400]$ MW): at peak shock $\theta = 400$, clearing price ranges from **$47.02/MWh** ($L^* = 0.2488$, Linear Asymmetric) through **$67.84/MWh** ($L^* = 0.4988$, Interior Continuum) to **$87.13/MWh** ($L^* = 0.6248$, Backward from Cournot Max). Policy papers should report **equilibrium bounds**, not a single arbitrary trajectory.
- **A2 (Second-order condition / monotonicity violation):** In asymmetric markets, arbitrary interior initial conditions (e.g., a 50/50 convex combination of linear and Cournot peak outputs) frequently bend backward ($S_i'(p) < 0$), violating the Klemperer-Meyer SOC. Always inspect `sol.is_monotone == true` and `sol.max_foc_residual < 1e-9` before reporting a trajectory.
- **A3 (Competitive boundary singularity):** Backward integration halts cleanly with `TrajectoryTermination::HitCompetitiveBoundary` when $p - C_i'(S_i) \le \epsilon_{\text{sing}}$. Do not extrapolate clearing prices below the lowest grid price in `sol.grid`.

---

### 2.4 Transmission-Constrained Cournot-Nash Equilibrium (DC-OPF LCP)

#### Equations

For a connected DC network with incidence matrix $A$, branch susceptances $B_d = \operatorname{diag}(1/x_\ell)$, and slack-reduced Laplacian $B_{\text{red}} = A_{\text{red}}^\top B_d A_{\text{red}}$, the PTDF matrix is $H_{\cdot, \mathcal{N}\setminus\{r\}} = B_d A_{\text{red}} B_{\text{red}}^{-1}$, $H_{\cdot, r} = \mathbf{0}_L$. Under POOLCO with price-taking spatial arbitrage ($P_n = P_{\text{hub}} - \omega_n$, $\omega_n = \sum_\ell H_{\ell,n}(\mu_\ell^+ - \mu_\ell^-)$), the Metzler, Hobbs & Pang (2003) KKT system reduces to the monotone LCP $\mathbf{w} = M_{\text{poolco}}\mathbf{z} + \mathbf{r}_{\text{poolco}} \ge \mathbf{0}$, $\mathbf{z} \ge \mathbf{0}$, $\mathbf{z}^\top \mathbf{w} = 0$ with $M_{\text{poolco}} + M_{\text{poolco}}^\top \succeq 0$. Every solver verifies the exact natural-map KKT residual:

$$r_{\text{KKT}} = \max_{1 \le k \le n}\bigl|\min(z_k,\, (M\mathbf{z} + \mathbf{r})_k)\bigr|.$$

#### Identification Assumptions & Pitfalls

- **A1 (Lossless linearized DC approximation):** Omits reactive power, voltage constraints, and $I^2 R$ line losses; appropriate for high-voltage inter-zonal market-power studies (Hobbs 2001; Borenstein, Bushnell & Stoft 2000), not sub-transmission engineering dispatch.
- **A2 (Linear nodal demand & Cournot timing):** Cournot predicts strictly higher markups than SFE when demand elasticity is small; calibrate nodal slopes $b_n$ to short-run residual demand elasticity (incorporating elastic competitive fringe) rather than raw retail load elasticity.
- **A3 (Private surplus vs. social welfare under carbon taxes):** In Table 4 Panel A, raising the carbon price from `$12` to `$50/tCO2` alongside a `40%` forward-contract mandate cuts the Cournot Lerner index nearly in half (`0.4230` $\to$ `0.2320`), yet `total_welfare` ($CS + PS + \text{Congestion Rent}$) drops by `-$21.49k/h` relative to the `$12/tCO2` Competitive DC-OPF benchmark. Why? Because `total_welfare` measures **private market surplus** and treats the `$50/tCO2` emission charge as a resource cost rather than a fiscal transfer plus avoided climate externality! For environmental welfare accounting, add back $\tau_e \sum_i e_i q_i$ (tax/auction revenue) and $-\text{SCC}\sum_i e_i q_i$ (climate damages).
- **A4 (Solver scaling):** Use `CournotSolverMethod::LcpLemke` for exact machine-precision ($r_{\text{KKT}} \sim 10^{-14}$) multi-node DC-OPF counterfactuals ($n \le 600$); switch to `CournotSolverMethod::IterativeBestResponse` for large single-node fleets (1,500+ units solve in `< 1.1 ms`).

---

## 3. Diagnostic Interpretation Cheatsheet

Every estimator returns structured diagnostics. Before placing any number in a paper table, verify these checks:

| Estimator & Field | Healthy Target | Red Flag | Economic / Numerical Action |
|---|---|---|---|
| `BbwSummary::decomposition_residual` | `< 1e-9` (`0.00e0` on `parity.csv`) | `> 1e-6` | Stop: check for non-finite inputs or custom wrapper truncation |
| `BbwSummary::oligopoly_rent_mc_se` vs. `inference.cluster_se_total_rent` | `mc_se << cluster_se` | `mc_se` comparable to `cluster_se` | Increase `MonteCarloOutages::num_draws` ($S = 100 \to 500$) so simulation noise does not pollute sampling SE |
| `BbwInferenceSummary::hac_se` vs. `cluster_se` vs. `analytic_se` | `analytic_se < hac_se <= cluster_se` | `analytic_se` reported alone | Always report `lerner_cluster_se` ($t_{M-1}$) and `sign_permutation_p_value` alongside `lerner_hac_se` |
| `BbwSummary::weighted_lerner_index` across outage modes | Smooth upward shift in `P_comp` from Full $\to$ Derated $\to$ MC | Sign flip under MC outages (e.g., `+0.0739` $\to$ `-0.2611`) | Inspect `shortage_probability` & `total_scarcity_rent`; check whether `default_price_cap` exceeds empirical ISO scarcity pricing |
| `MarketScreenSummary::share_hours_rsi_below_1` vs. `share_hours_net_rsi_below_1` | `net <= gross` | Huge gap ignored in narrative | Report both gross and BMS (2008) contract-adjusted screens; verify `forward_contract_mw` sources |
| `PivotalDiagnostics::sheffrin_rsi_slope` & SEs | Negative slope; `cluster_se` > `hc1_se` | Positive slope or tiny `hc1_se` | Use `regress_markups_on_rsi` (markup, not raw price) and report CR1 / HAC SEs |
| `CournotSolution::kkt_residual` & `converged` | `converged == true`, `kkt <= 1e-10` | `kkt > 1e-8` | Tighten `tolerance`, increase `max_iterations`, or switch `ProjectedGaussSeidel` $\to$ `LcpLemke` (moderate $n$) / `IterativeBestResponse` (single node) |
| `SfeSolution::is_monotone` & `max_foc_residual` | `is_monotone == true`, `max_foc <= 1e-9` | `is_monotone == false` | Trajectory violates Klemperer-Meyer SOC; move `InitialValue` closer to `BackwardFromCournotMax` or `LinearAsymmetric` |

### Summary of Exact Verified Results from `examples/phd_replication.rs`

- **Monte Carlo Part I-A (BBW Lerner, $R = 500$, AR(1) $\rho = 0.75$):** Bias $|\text{Bias}| \le 0.0010$; RMSE scales $0.0213$ ($T=168$) $\to$ $0.0063$ ($T=2{,}160$); 95% CI coverage is **50.8%–57.2%** (i.i.d.), **78.4%–87.6%** (HAC), **92.2%–96.0%** (24h CR1); empirical size at $L_0 = 0$ is **45.2%–47.4%** (i.i.d.), **14.6%–20.8%** (HAC), **5.8%–6.8%** (CR1), **3.8%–6.6%** (Rademacher permutation); power reaches **92.4%–92.6%** at $L_0 = 0.02, T = 2{,}160$ and **100.0%** at $L_0 \ge 0.05, T \ge 720$.
- **Monte Carlo Part I-B (Sheffrin RSI-Markup OLS, $R = 500$, heteroskedastic AR(1) $\rho = 0.70$):** 95% CI coverage is **64.4%–70.4%** (OLS), **63.6%–70.4%** (HC1), **88.2%–92.6%** (HAC), **93.6%–96.8%** (24h CR1); empirical size at $\beta_1 = 0$ is **31.4%–34.4%** (OLS), **30.4%–34.2%** (HC1), **8.4%–11.8%** (HAC), **4.8%–5.6%** (CR1).
- **Empirical Part II (`parity.csv` 50 EIA-860/923 TX units, 168 hrs + 3-bus DC-OPF + 3-firm SFE):**
  - BBW Jensen gap `+$26.42/MWh`; Harberger DWL `$0.365M` ($\varepsilon=-0.1$), `$0.688M` ($\varepsilon=-0.2$), `$1.209M` ($\varepsilon=-0.4$).
  - BMS contracting cuts net pivotal hours `61.9%` $\to$ `49.4%` $\to$ `33.9%` and BMS Lerner `1.1871` $\to$ `0.8827` $\to$ `0.3630`.
  - 3-bus DC-OPF: POOLCO Cournot reduces welfare `-$4.00k/h` vs. first-best (`$77.75k/h`); +50% Line 0–1 expansion eliminates congestion (`$0.00/h`) and recovers `+$0.94k/h` (`Delta W = -$3.07k/h`); all 5 LCP KKT residuals `<= 8.5e-14`.
  - Asymmetric SFE: strict continuum ordering `$47.02 < $67.84 < $87.13/MWh` at $\theta = 400$, all monotone with max FOC residual `<= 1.6e-12`.

---

## 4. Migrating Existing Stata, R, and Python Replication Code to `powermkt-rs`

Build the zero-dependency Rust binary once:

```bash
cargo build --release
```

All three language wrappers automatically locate `target/release/powermkt` (or `$POWERMKT_BIN`) and deliver bit-for-bit identical deterministic outputs (`<= 1e-12` relative parity verified across 175 fields in [`docs/AUDIT_REPORT.md`](AUDIT_REPORT.md)) at **5×–140×** faster wall-clock speed and **6.2×** lower peak RAM.

### 4.1 Migrating from Stata (`regress`, `newey`, Mata merit-order loops)

**Before (legacy Stata + Mata workflow — ~26.5 s for 1,500 units × 8,760 hrs, manual HAC/cluster wiring):**

```stata
* Old workflow: manually sort units in Mata per hour/draw, loop 30 outage draws,
* then run separate `newey` and `regress, vce(cluster day)` calls on hourly delta_r.
import delimited "benchmarks/data/parity.csv", clear
* ... 150 lines of Mata merit-order clearing & block bootstrap ...
gen day = floor(hour / 24)
tsset hour
newey delta_r, lag(4)
regress delta_r, vce(cluster day)
```

**After (`wrappers/stata/powermkt.ado` — zero SSC packages, posts `e(b)` / `e(V)` and all scalars to `e()` and `r()`):**

```stata
adopath ++ "wrappers/stata"

* Option A: Direct CSV execution (fastest; avoids loading large fleets into Stata memory)
powermkt estimate using "benchmarks/data/parity.csv", ///
    draws(100) bootstrap(200) blockhours(24) elasticity(-0.2) seed(42)

* Option B: Run directly on the dataset currently in Stata memory
import delimited "benchmarks/data/parity.csv", clear
powermkt bbw, draws(100) bootstrap(200) blockhours(24) elasticity(-0.2)

* Access exact estimates, HAC/CR1 SEs, permutation p-values, and matrices:
display "Weighted Lerner = " %6.4f e(bbw_lerner) ///
        " | HAC SE = " %6.4f e(bbw_lerner_hac_se) ///
        " | CR1 SE = " %6.4f e(bbw_lerner_cluster_se) ///
        " | Perm p = " %6.4f e(bbw_sign_perm_p)

* Structural screens and asymmetric SFE from the same Stata do-file:
powermkt pivotal using "benchmarks/data/parity.csv", basis("derated")
powermkt sfe, costslopes("0.02,0.03,0.04") slope(8.0)
matrix list e(sfe_slopes)
```

> **Stata migration note:** `powermkt` uses `N / (N - k)` for HC1/HAC and `(G / (G - 1)) * ((N - 1) / (N - k))` for CR1 in Sheffrin OLS, matching StataNow 19.5 SE `regress, vce(robust)`, `newey`, and `regress, vce(cluster day)` to `< 1e-11` (verified in `docs/AUDIT_REPORT.md`).

### 4.2 Migrating from R (`data.table`, `sandwich`, `lmtest`, `deSolve`)

**Before (legacy R workflow — ~7.6 s on `scale.csv` for 30 draws, manual `sandwich`/`boot`/`deSolve` glue):**

```r
library(data.table); library(sandwich); library(lmtest); library(deSolve)
# Manual nested hourly outage loop + boot::tsboot() + NeweyWest() + deSolve::ode(method="rk45")
```

**After (`wrappers/r/powermkt.R` — tidy lists & `data.frame` outputs, zero non-base packages beyond `data.table`):**

```r
source("wrappers/r/powermkt.R")

# Full estimation suite directly from CSV or in-memory data.frame / data.table
res <- powermkt_estimate(
  "benchmarks/data/parity.csv",
  draws = 100L, bootstrap = 200L, block_hours = 24L,
  elasticity = -0.2, seed = 42L
)

res$bbw_decomposition   # 4-row data.frame: PC, IR, SR, Oligopoly Rent
res$rsi_quantiles       # 9-row data.frame: p01..p99 (Hyndman-Fan Type 7)
res$bbw                 # 1-row data.frame: Lerner, HAC/CR1 SEs, permutation p-value
res$raw$bbw$inference   # Full raw inference fields (bandwidth, clusters, t/z stats)

# Separate fleet and hours data.frames work seamlessly:
bbw_out <- powermkt_bbw(fleet_df, hours_df, draws = 100L, bootstrap = 200L, elasticity = -0.2)
piv_out <- powermkt_pivotal(fleet_df, hours_df, basis = "derated")
crn_out <- powermkt_cournot(fleet_df, demand_intercept = 150, demand_slope = 0.1,
                            model = "single", method = "lemke")
sfe_out <- powermkt_sfe(cost_slopes = c(0.02, 0.03, 0.04), demand_slope = 8.0)
```

> **R migration note:** `powermkt` implements exact Hyndman-Fan Type 7 quantiles (identical to R's `quantile(..., type = 7)`) and Bessel `n - 1` sample variance (identical to `sd()`), so descriptive tables match legacy R scripts to machine precision.

### 4.3 Migrating from Python (`pandas`, `numpy`, `statsmodels`, `scipy`, `cvxpy`)

**Before (legacy Python workflow — ~3.6 s and 114 MiB peak RSS on `scale.csv`, fragile CVXPY/SciPy solver versions):**

```python
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.integrate import solve_ivp
# Manual NumPy outage broadcast + statsmodels OLS(...).get_robustcov_results("HAC")
# + scipy solve_ivp(method="RK45") + cvxpy QP/LCP reformulation
```

**After (`wrappers/python/powermkt_py.py` — accepts `pandas.DataFrame`, `polars.DataFrame`, dicts, or CSV paths; returns `np.float64` arrays):**

```python
import sys
sys.path.insert(0, "wrappers/python")
import powermkt_py as pm

# Drop-in replacement for full empirical pipeline
res = pm.estimate(
    "benchmarks/data/parity.csv",
    draws=100, bootstrap=200, block_hours=24, elasticity=-0.2, seed=42,
)
print("Lerner:", res["bbw"]["weighted_lerner_index"])
print("4-way decomposition [$]:", res["bbw_decomposition_array"])  # np.ndarray shape (4,)

# Direct DataFrame / NumPy ingestion for individual estimators:
bbw = pm.bbw(fleet_df, hours_df, draws=100, bootstrap=200, elasticity=-0.2)
piv = pm.pivotal(fleet_df, hours_df, basis="derated")
crn = pm.cournot(fleet_df, demand_intercept=150.0, demand_slope=0.1, model="single", method="lemke")
sfe = pm.sfe(cost_slopes=[0.02, 0.03, 0.04], demand_slope=8.0)    # sfe["linear_slopes"] -> np.ndarray
```

### 4.4 Going Native in Rust for High-Throughput Monte Carlo & Counterfactual Grids

When a paper requires **thousands of Monte Carlo replications, nested bootstrap power curves, or 50-scenario transmission/carbon counterfactual sweeps** (like [`examples/phd_replication.rs`](../examples/phd_replication.rs)), link `powermkt-core` directly in Rust:

1. **Zero serialization overhead:** Call `BbwEstimator`, `PivotalAnalyzer`, `CournotSolver`, and `SfeSolver` in memory with `std::thread::scope`.
2. **Thread-invariant deterministic PRNG:** Seed every replication via `Xoshiro256StarStar::from_seed_and_stream(cell_seed, rep as u64)` so 1-thread, 10-thread, and 18-thread runs produce identical digits.
3. **Direct LaTeX generation:** Emit `booktabs` + `threeparttable` tables straight from verified structs—eliminating copy-paste transcription errors between code and manuscript.

---

## 5. Journal Replication Package Checklist

Before archiving your replication package (AEA Data Editor, *Econometrica*, *JPE*, *RAND*, *Journal of Finance*):

1. **Pin exact dataset provenance:** Document raw EIA Form 860 / Form 923 extraction and any calibrated series (follow [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md)).
2. **Audit zero external crates:** Confirm `Cargo.lock` lists only `powermkt-core` and `powermkt-cli` so the replication builds offline years later with zero dependency rot.
3. **Run local verification gates:** Execute `bash scripts/verify.sh` (`fmt`, `clippy -D warnings`, `cargo test --workspace --release`) and `cargo run --release --example phd_replication`.
4. **Verify cross-engine numerical parity:** Run `python3 benchmarks/compare_parity.py --draws 30 --bootstrap 200 --runs 3` if reviewers also request a Python reference check.
5. **Include LaTeX preamble packages:** `\usepackage{booktabs}` and `\usepackage{threeparttable}` compile all four tables printed by `examples/phd_replication.rs` without modification.

---

## 6. Core References

- Allaz, B., & Vila, J.-L. (1993). Cournot Competition, Forward Markets and Efficiency. *Journal of Economic Theory*, 59(1), 1–16.
- Borenstein, S., Bushnell, J. B., & Stoft, S. (2000). The Competitive Effects of Transmission Capacity in a Deregulated Electricity Industry. *RAND Journal of Economics*, 31(2), 294–325.
- Borenstein, S., Bushnell, J. B., & Wolak, F. A. (2002). Measuring Market Inefficiencies in California's Restructured Wholesale Electricity Market. *American Economic Review*, 92(5), 1376–1405.
- Bushnell, J. B., Mansur, E. T., & Saravia, C. (2008). Vertical Arrangements, Market Structure, and Competition: An Analysis of Restructured US Electricity Markets. *American Economic Review*, 98(1), 237–266.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-Based Improvements for Inference with Clustered Errors. *Review of Economics and Statistics*, 90(3), 414–427.
- Green, R. J., & Newbery, D. M. (1992). Competition in the British Electricity Spot Market. *Journal of Political Economy*, 100(5), 929–953.
- Hobbs, B. F. (2001). Linear Complementarity Models of Nash-Cournot Competition in Bilateral and POOLCO Power Markets. *IEEE Transactions on Power Systems*, 16(2), 194–202.
- Klemperer, P. D., & Meyer, M. A. (1989). Supply Function Equilibria in Oligopoly under Uncertainty. *Econometrica*, 57(6), 1243–1277.
- Mansur, E. T. (2008). Measuring Welfare in Restructured Electricity Markets. *Review of Economics and Statistics*, 90(2), 369–386.
- Metzler, C., Hobbs, B. F., & Pang, J.-S. (2003). Nash-Cournot Equilibria in Power Markets on a Linearized DC Network with Arbitrage. *Networks and Spatial Economics*, 3(2), 123–150.
- Politis, D. N., & Romano, J. P. (1992). A Circular Block-Resampling Procedure for Stationary Data. In *Exploring the Limits of Bootstrap*, Wiley, 263–270.
- Sheffrin, A. (2002). Predicting Market Power Using the Residual Supply Index. *FERC Market Monitoring Workshop*, California ISO.
