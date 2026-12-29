# Mathematical Specification: `powermkt-rs`

**Wholesale Electricity Market Power Estimation and Equilibrium Modeling in Pure Base Rust**

---

## 1. Notation, Fleet Model, and Empirical Microdata Mapping

Let a wholesale electricity market consist of:

- **Generating units** $i \in \mathcal{G} = \{1, \dots, G\}$,
- **Market participants (firms)** $f \in \mathcal{F} = \{1, \dots, F\}$, partitioning $\mathcal{G} = \bigsqcup_{f=1}^F \mathcal{U}_f$ where $\mathcal{U}_f \subseteq \mathcal{G}$ is the portfolio owned by firm $f$,
- **Electrical network buses (nodes)** $n \in \mathcal{N} = \{1, \dots, N_{\text{bus}}\}$ with unit-to-node assignment $n(i) \in \mathcal{N}$ and nodal generator sets $\mathcal{G}_n = \{i \in \mathcal{G} : n(i) = n\}$ ($N_{\text{bus}} = 1$ for a single-zone copper-plate market),
- **Directed transmission lines** $\ell \in \mathcal{L} = \{1, \dots, L\}$, each connecting origin bus $o(\ell)$ to destination bus $d(\ell)$ with reactance $x_\ell > 0$ (susceptance $b_\ell = 1/x_\ell$) and symmetric thermal flow limit $\bar{F}_\ell > 0$,
- **Hourly time periods** $t \in \mathcal{T} = \{0, \dots, T-1\}$ (typically $T = 8{,}760$ for a non-leap year or $8{,}784$ for a leap year).

### 1.1 Generator Cost, Capacity, and Availability Representation

Each generating unit $i \in \mathcal{G}$ is parameterized by:

| Symbol | Quantity | Units | Domain |
|---|---|---|---|
| $K_i$ | Dependable capacity (summer/winter or nameplate) | MW | $K_i \ge 0$ |
| $K_i^{\min}$ | Minimum stable generation (must-run floor) | MW | $0 \le K_i^{\min} \le K_i$ |
| $h_i$ | Net heat rate | MMBtu / MWh | $h_i \ge 0$ |
| $p_{i,t}^{\text{fuel}}$ | Delivered fuel price at hour $t$ | \$ / MMBtu | $p_{i,t}^{\text{fuel}} \ge 0$ |
| $\text{VOM}_i$ | Variable operations and maintenance cost | \$ / MWh | $\text{VOM}_i \ge 0$ |
| $e_i$ | Emissions intensity ($\text{CO}_2$, $\text{NO}_x$, or $\text{SO}_2$) | metric ton / MWh | $e_i \ge 0$ |
| $\tau_{e,t}$ | Allowance / carbon price at hour $t$ | \$ / metric ton | $\tau_{e,t} \ge 0$ |
| $c_{2,i}$ | Quadratic cost slope (optional, 0 for constant-MC thermal steps) | \$ / $\text{MWh}^2$ | $c_{2,i} \ge 0$ |
| $\phi_i$ | Equivalent Forced Outage Rate (EFOR) | dimensionless | $\phi_i \in [0, 1)$ |
| $m_i$ | Must-take indicator (nuclear, run-of-river hydro, zero-MC renewables) | $\{0, 1\}$ | Boolean |

The unit's constant marginal cost intercept at hour $t$ is:
$$c_{1,i,t} = h_i \, p_{i,t}^{\text{fuel}} + \text{VOM}_i + e_i \, \tau_{e,t}.$$
For general convex quadratic production costs, total variable cost and marginal cost at output $q_i \in [0, K_i]$ are:
$$C_{i,t}(q_i) = c_{1,i,t} q_i + \frac{1}{2} c_{2,i} q_i^2, \qquad C'_{i,t}(q_i) = c_{1,i,t} + c_{2,i} q_i.$$
Setting $c_{2,i} = 0$ recovers the piecewise-constant step-function marginal cost curve of Borenstein, Bushnell & Wolak (2002).

### 1.2 Vertical Integration and Forward Contract Commitments (Bushnell, Mansur & Saravia 2008)

Following Bushnell, Mansur & Saravia (2008, AER), each strategic firm $f \in \mathcal{F}$ may hold an exogenous hourly forward contract or native-load retail obligation $q_{f,t}^c \ge 0$ (MW) settled at a fixed contract strike price $p_{f,t}^c$. Spot-market profit of firm $f$ is:
$$\pi_{f,t} = P_t \left(\sum_{i \in \mathcal{U}_f} q_{i,t} - q_{f,t}^c\right) + p_{f,t}^c q_{f,t}^c - \sum_{i \in \mathcal{U}_f} C_{i,t}(q_{i,t}).$$
The strike term $p_{f,t}^c q_{f,t}^c$ is independent of spot quantities and drops out of first-order conditions, while $q_{f,t}^c$ reduces the firm's infra-marginal exposure to spot price $P_t$ from $Q_{f,t} = \sum_{i \in \mathcal{U}_f} q_{i,t}$ to its net spot position $Q_{f,t} - q_{f,t}^c$. Setting $q_{f,t}^c = 0$ recovers the uncontracted oligopoly benchmark.

### 1.3 Empirical Mapping to US EIA Form 860 and Form 923

When calibrating from real US Energy Information Administration microdata:
- **EIA Form 860 (Schedule 3, Operable Generators)** provides `Utility ID` (firm $f$), `Plant Code`, `Generator ID`, `Summer Capacity (MW)` / `Nameplate Capacity (MW)` ($K_i$), `Minimum Load (MW)` ($K_i^{\min}$), `Technology`, `Prime Mover`, `Energy Source 1`, and `Status` (filtered to operable status `OP`).
- **EIA Form 923 (Page 1, Generation and Fuel Data)** provides annual plant/prime-mover/fuel `Elec Fuel Consumption MMBtu` and `Net Generation (Megawatthours)`. Realized net heat rate is computed as:
  $$h_{p,\text{pm},\text{fuel}} = \frac{\text{ElecFuelMMBtu}_{p,\text{pm},\text{fuel}}}{\text{NetGenMWh}_{p,\text{pm},\text{fuel}}},$$
  subject to physical thermodynamic validity bounds $h \in [5.0, 20.0]\text{ MMBtu/MWh}$ for fossil steam/turbine/CCGT units, falling back to prime-mover/fuel median heat rates when a unit has zero or missing annual generation.

---

## 2. Borenstein, Bushnell & Wolak (2002, AER) Competitive Benchmark and Markup Decomposition

### 2.1 Residual Demand and Stochastic Unit Availability

In each hour $t \in \mathcal{T}$, let $Q_t^{\text{gross}}$ be total system load, $Q_t^{\text{mt}}$ be non-strategic must-take output (nuclear, hydro, wind, solar), and $Q_t^{\text{imp}}$ be net imports supplied by external price-taking regions (positive for net imports, negative for net exports). Residual demand served by the dispatchable strategic/thermal fleet $\mathcal{G}_{\text{disp}} = \{i \in \mathcal{G} : m_i = 0\}$ is:
$$Q_t^{\text{res}} = Q_t^{\text{gross}} - Q_t^{\text{mt}} - Q_t^{\text{imp}}.$$

Forced outages are crucial in electricity markets because Jensen's inequality on a convex hockey-stick supply curve implies $\mathbb{E}[P^{\text{comp}}(Q, \mathbf{a})] > P^{\text{comp}}(Q, \mathbb{E}[\mathbf{a}])$ near peak load. Following BBW (2002, Section III.A), `powermkt-rs` supports three availability regimes:

1. **Monte Carlo Forced Outages (`MonteCarloOutages`, BBW default)**: For each simulation draw $s \in \{1, \dots, S\}$ (typically $S = 100$) and hour $t$, each unit $i \in \mathcal{G}_{\text{disp}}$ is independently available with probability $1 - \phi_i$:
   $$a_{i,t}^{(s)} \stackrel{\text{ind}}{\sim} \text{Bernoulli}(1 - \phi_i), \qquad \tilde{K}_{i,t}^{(s)} = a_{i,t}^{(s)} K_i.$$
2. **Deterministic EFOR-Derated Capacity (`DeterministicDerated`)**: $S = 1$, $\tilde{K}_{i,t}^{(1)} = (1 - \phi_i) K_i$.
3. **Deterministic Full Capacity (`DeterministicFullCapacity`)**: $S = 1$, $\tilde{K}_{i,t}^{(1)} = K_i$.

### 2.2 Competitive Merit-Order Supply Curve and Clearing Price

#### Case A: Constant-Marginal-Cost Thermal Stack ($c_{2,i} = 0\ \forall i$)

Order dispatchable units in ascending marginal cost order:
$$c_{1,(1),t} \le c_{1,(2),t} \le \dots \le c_{1,(G_d),t},$$
breaking exact ties deterministically by unit index (or unit ID) so that the merit order is permutation-invariant. For draw $s$ at hour $t$, define cumulative available capacity:
$$V_0^{(s)} = 0, \qquad V_k^{(s)} = \sum_{r=1}^k \tilde{K}_{(r),t}^{(s)}, \quad k = 1, \dots, G_d, \qquad K_t^{(s)} = V_{G_d}^{(s)}.$$

The competitive clearing price $P_{t,s}^{\text{comp}}$ and dispatch quantities $q_{(r),t,s}^{\text{comp}}$ are defined across three exhaustive regimes:

1. **Zero or non-positive residual demand ($Q_t^{\text{res}} \le 0$)**:
   $$q_{(r),t,s}^{\text{comp}} = 0\ \forall r, \qquad C_{t,s}^{\text{comp}} = 0, \qquad P_{t,s}^{\text{comp}} = \min_{r : \tilde{K}_{(r),t}^{(s)} > 0} c_{1,(r),t} \quad (\text{or } 0 \text{ if } K_t^{(s)} = 0).$$
2. **Interior clearing ($0 < Q_t^{\text{res}} \le K_t^{(s)}$)**: Let $m^*$ be the unique index satisfying $V_{m^*-1}^{(s)} < Q_t^{\text{res}} \le V_{m^*}^{(s)}$ (which automatically requires $\tilde{K}_{(m^*),t}^{(s)} > 0$). Then:
   $$q_{(r),t,s}^{\text{comp}} = \begin{cases} \tilde{K}_{(r),t}^{(s)}, & r < m^*, \\ Q_t^{\text{res}} - V_{m^*-1}^{(s)}, & r = m^*, \\ 0, & r > m^*, \end{cases}$$
   $$P_{t,s}^{\text{comp}} = c_{1,(m^*),t}, \qquad C_{t,s}^{\text{comp}} = \sum_{r=1}^{m^*} c_{1,(r),t} \, q_{(r),t,s}^{\text{comp}}.$$
   *Boundary note*: At an exact step boundary $Q_t^{\text{res}} = V_{m^*}^{(s)}$, the competitive subdifferential is $[c_{1,(m^*),t}, c_{1,(m^*+1),t}]$; `powermkt-rs` defaults to the left-continuous marginal cost $c_{1,(m^*),t}$ (BBW standard, conservative lower bound on competitive price) and exposes a configurable tie convention (`LeftLimit`, `Midpoint`, `RightLimit`).
3. **Capacity scarcity / shortage ($Q_t^{\text{res}} > K_t^{(s)}$)**: All available units operate at full capacity $q_{(r),t,s}^{\text{comp}} = \tilde{K}_{(r),t}^{(s)}$, total production cost is $C_{t,s}^{\text{comp}} = \sum_{r=1}^{G_d} c_{1,(r),t} \tilde{K}_{(r),t}^{(s)}$, and the market clears at the administrative price cap / Value of Lost Load (VOLL) $\bar{P}_t$:
   $$P_{t,s}^{\text{comp}} = \max\!\left(\bar{P}_t, \max_{r : \tilde{K}_{(r),t}^{(s)} > 0} c_{1,(r),t}\right).$$

#### Case B: General Piecewise-Linear Marginal Cost Stack ($c_{2,i} \ge 0$)

For any price $p \ge 0$, unit $i$'s competitive supply correspondence is:
$$q_i^{\text{comp}}(p) = \begin{cases} 0, & p < c_{1,i,t}, \\ \min\!\left(\tilde{K}_{i,t}^{(s)},\, \frac{p - c_{1,i,t}}{c_{2,i}}\right), & c_{2,i} > 0,\ p \ge c_{1,i,t}, \\ \tilde{K}_{i,t}^{(s)}, & c_{2,i} = 0,\ p > c_{1,i,t}, \\ [0, \tilde{K}_{i,t}^{(s)}], & c_{2,i} = 0,\ p = c_{1,i,t}. \end{cases}$$
Aggregate supply $S_{t,s}^{\text{comp}}(p) = \sum_{i \in \mathcal{G}_{\text{disp}}} q_i^{\text{comp}}(p)$ is monotone non-decreasing and piecewise linear with at most $2 G_d$ breakpoints $\{c_{1,i,t},\, c_{1,i,t} + c_{2,i}\tilde{K}_{i,t}^{(s)}\}$. Sorting the breakpoints in $O(G_d \log G_d)$ locates the unique active segment $[p_k, p_{k+1}]$ containing $Q_t^{\text{res}}$ in $O(G_d)$ and solves $P_{t,s}^{\text{comp}}$ in exact closed form:
$$P_{t,s}^{\text{comp}} = p_k + \frac{Q_t^{\text{res}} - S_{t,s}^{\text{comp}}(p_k^+)}{\sum_{i \in \mathcal{A}_k} c_{2,i}^{-1}}$$
when $\sum_{i \in \mathcal{A}_k} c_{2,i}^{-1} > 0$, or $P_{t,s}^{\text{comp}} = p_k$ on a horizontal step. Total cost is $C_{t,s}^{\text{comp}} = \sum_i \bigl(c_{1,i,t} q_i + \frac{1}{2} c_{2,i} q_i^2\bigr)$.

### 2.3 Three-Way Wholesale Expenditure Decomposition

For each hour $t$, let $P_t^{\text{obs}}$ denote the observed wholesale clearing price and $E_t = P_t^{\text{obs}} Q_t^{\text{res}}$ the observed wholesale expenditure on dispatchable energy. Averaging over the $S$ forced-outage draws yields:
$$\hat{P}_t^{\text{comp}} = \frac{1}{S}\sum_{s=1}^S P_{t,s}^{\text{comp}}, \qquad \widehat{\text{PC}}_t = \frac{1}{S}\sum_{s=1}^S C_{t,s}^{\text{comp}}.$$

Let $c_{\max,t}^{(s)} = \max\{c_{1,i,t} + c_{2,i}\tilde{K}_{i,t}^{(s)} : \tilde{K}_{i,t}^{(s)} > 0\}$ denote the highest marginal cost among available units in draw $s$. Total wholesale expenditure decomposes **identically** into four non-overlapping economic components:
$$E_t = \underbrace{\widehat{\text{PC}}_t}_{\text{Competitive Production Cost}} + \underbrace{\widehat{\text{IR}}_t}_{\text{Inframarginal Ricardian Rent}} + \underbrace{\widehat{\text{SR}}_t}_{\text{Capacity Scarcity Rent}} + \underbrace{\widehat{\Delta R}_t}_{\text{Oligopoly Markup Rent}},$$
where:
$$\widehat{\text{IR}}_t = \frac{1}{S}\sum_{s=1}^S \Bigl(\min\!\bigl(P_{t,s}^{\text{comp}},\, c_{\max,t}^{(s)}\bigr) Q_t^{\text{res}} - C_{t,s}^{\text{comp}}\Bigr),$$
$$\widehat{\text{SR}}_t = \frac{1}{S}\sum_{s=1}^S \max\!\bigl(0,\, P_{t,s}^{\text{comp}} - c_{\max,t}^{(s)}\bigr) Q_t^{\text{res}},$$
$$\widehat{\Delta R}_t = \bigl(P_t^{\text{obs}} - \hat{P}_t^{\text{comp}}\bigr) Q_t^{\text{res}}.$$

Notice that $\widehat{\text{CR}}_t \equiv \widehat{\text{IR}}_t + \widehat{\text{SR}}_t = \hat{P}_t^{\text{comp}} Q_t^{\text{res}} - \widehat{\text{PC}}_t$ is total competitive short-run producer surplus (Ricardian + scarcity rent), and:
$$\widehat{\text{PC}}_t + \widehat{\text{IR}}_t + \widehat{\text{SR}}_t + \widehat{\Delta R}_t = \hat{P}_t^{\text{comp}} Q_t^{\text{res}} + (P_t^{\text{obs}} - \hat{P}_t^{\text{comp}}) Q_t^{\text{res}} = P_t^{\text{obs}} Q_t^{\text{res}} = E_t.$$
When actual unit-level dispatch $q_{i,t}^{\text{obs}}$ is also observed (BBW 2002, Section III.B), productive inefficiency is measured as $\Delta \text{PC}_t = \sum_i C_{i,t}(q_{i,t}^{\text{obs}}) - \widehat{\text{PC}}_t$, separating oligopoly transfers into actual producer surplus gain and dispatch misallocation loss.

### 2.4 Aggregate Load-Weighted Price-Cost Margin (BBW Lerner Index)

Following BBW (2002, Eq. 4), the hourly and aggregate load-weighted price-cost margins are:
$$L_t = \frac{P_t^{\text{obs}} - \hat{P}_t^{\text{comp}}}{P_t^{\text{obs}}} \quad (P_t^{\text{obs}} > 0), \qquad \bar{L}_w = \frac{\sum_{t \in \mathcal{T}} \bigl(P_t^{\text{obs}} - \hat{P}_t^{\text{comp}}\bigr) Q_t^{\text{res}}}{\sum_{t \in \mathcal{T}} P_t^{\text{obs}} Q_t^{\text{res}}} = \frac{\sum_t \widehat{\Delta R}_t}{\sum_t E_t}.$$
Quantity-weighted average observed and competitive prices are:
$$\bar{P}_w^{\text{obs}} = \frac{\sum_t P_t^{\text{obs}} Q_t^{\text{res}}}{\sum_t Q_t^{\text{res}}}, \qquad \bar{P}_w^{\text{comp}} = \frac{\sum_t \hat{P}_t^{\text{comp}} Q_t^{\text{res}}}{\sum_t Q_t^{\text{res}}},$$
satisfying $\bar{L}_w = (\bar{P}_w^{\text{obs}} - \bar{P}_w^{\text{comp}}) / \bar{P}_w^{\text{obs}}$.

### 2.5 Elastic Demand Sensitivity and Deadweight Loss (BBW Section IV.C)

Under constant-elasticity demand anchored at the observed market outcome $(P_t^{\text{obs}}, Q_t^{\text{res}})$ with price elasticity $\varepsilon < 0$:
$$Q_t^{\text{dem}}(P) = Q_t^{\text{res}} \left(\frac{P}{P_t^{\text{obs}}}\right)^{\varepsilon}, \qquad P_t^{\text{inv}}(Q) = P_t^{\text{obs}} \left(\frac{Q}{Q_t^{\text{res}}}\right)^{1/\varepsilon}.$$
For each outage draw $s$, the competitive elastic equilibrium $(P_{t,s}^*(\varepsilon), Q_{t,s}^*(\varepsilon))$ is the unique intersection of the strictly decreasing demand curve $Q_t^{\text{dem}}(P)$ with the non-decreasing supply correspondence $S_{t,s}^{\text{comp}}(P)$ (bracketed on $[c_{\min}, \max(P_t^{\text{obs}}, \bar{P}_t)]$ and solved to tolerance $10^{-12}$ via exact segment scan + Brent/bisection). The associated Harberger deadweight loss (for $P_t^{\text{obs}} > P_{t,s}^*(\varepsilon)$ and $Q_{t,s}^*(\varepsilon) > Q_t^{\text{res}}$) is:
$$\text{DWL}_{t,s}(\varepsilon) = \int_{Q_t^{\text{res}}}^{Q_{t,s}^*(\varepsilon)} P_t^{\text{inv}}(q)\,dq - \Bigl(C_{t,s}^{\text{comp}}\bigl(Q_{t,s}^*(\varepsilon)\bigr) - C_{t,s}^{\text{comp}}\bigl(Q_t^{\text{res}}\bigr)\Bigr),$$
where the consumer gross-utility integral has exact analytical form:
$$\int_{Q_0}^{Q_1} P_t^{\text{inv}}(q)\,dq = \begin{cases} P_t^{\text{obs}} (Q_t^{\text{res}})^{-1/\varepsilon} \dfrac{Q_1^{1 + 1/\varepsilon} - Q_0^{1 + 1/\varepsilon}}{1 + 1/\varepsilon}, & \varepsilon \ne -1, \\[8pt] P_t^{\text{obs}} Q_t^{\text{res}} \ln\!\left(\dfrac{Q_1}{Q_0}\right), & \varepsilon = -1. \end{cases}$$

### 2.6 Monte Carlo Variance and Circular Block Bootstrap Standard Errors

Two sources of statistical uncertainty enter aggregate BBW estimates:

1. **Outage Monte Carlo simulation variance** (for $S \ge 2$, exact Bessel $S - 1$ DOF):
   $$\widehat{\text{Var}}_{\text{MC}}(\hat{P}_t^{\text{comp}}) = \frac{1}{S(S-1)} \sum_{s=1}^S \bigl(P_{t,s}^{\text{comp}} - \hat{P}_t^{\text{comp}}\bigr)^2, \qquad \widehat{\text{Var}}_{\text{MC}}\!\left(\sum_t \widehat{\Delta R}_t\right) = \sum_{t=0}^{T-1} (Q_t^{\text{res}})^2 \, \widehat{\text{Var}}_{\text{MC}}(\hat{P}_t^{\text{comp}}).$$
   (Exact when outage draws are independent across hours; when daily/multi-hour outage persistence is enabled via block-level draws, the covariance within blocks is captured by the block bootstrap.)

2. **Circular Moving-Block Bootstrap** (Politis & Romano 1992; BBW 2002 Section III.C): To account for diurnal and weekly serial correlation in loads and prices across $T$ hours, choose block length $b \in \{1, \dots, T\}$ (default $b = 24$ hours or $168$ hours) and set $k = \lceil T / b \rceil$. For each bootstrap replication $r = 1, \dots, B$:
   - Draw $k$ block starting indices $u_1, \dots, u_k \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}\{0, \dots, T-1\}$.
   - Concatenate circular slices $\{(u_j + d) \bmod T : d = 0, \dots, b-1\}$ and truncate to length $T$, yielding resampled index sequence $\mathcal{I}^{(r)}$.
   - Compute bootstrap totals $E^{(r)} = \sum_{t \in \mathcal{I}^{(r)}} E_t$, $\Delta R^{(r)} = \sum_{t \in \mathcal{I}^{(r)}} \widehat{\Delta R}_t$, and $\bar{L}_w^{(r)} = \Delta R^{(r)} / E^{(r)}$.
   - Compute exact sample bootstrap variance with $(B - 1)$ degrees of freedom:
     $$\widehat{\text{SE}}_{\text{boot}}(\hat{\theta}) = \sqrt{\frac{1}{B - 1} \sum_{r=1}^B \bigl(\hat{\theta}^{(r)} - \bar{\theta}_{\text{boot}}\bigr)^2},$$
     and $(1 - \alpha)$ percentile confidence interval $[\hat{\theta}_{(\alpha/2)}, \hat{\theta}_{(1-\alpha/2)}]$.

### 2.7 Algorithmic Complexity

- Sorting the dispatchable fleet once (when fuel prices are constant across hours): $O(G_d \log G_d)$.
- Monte Carlo stack clearing across $T$ hours and $S$ draws on $P_{\text{cpu}}$ threads via `std::thread::scope`: $O(T \cdot S \cdot G_d / P_{\text{cpu}})$ wall-clock time, $O(G_d + T)$ memory.
- Block bootstrap across $B$ replications: $O(B \cdot T / P_{\text{cpu}})$.

---

## 3. Pivotal Supplier Index (PSI), Residual Supply Index (RSI), and Market Screens

### 3.1 Firm and Market Available Capacities

For each hour $t \in \mathcal{T}$ and firm $f \in \mathcal{F}$, let $K_{f,t}^{\text{avail}} = \sum_{i \in \mathcal{U}_f, m_i = 0} \tilde{K}_{i,t}$ be firm $f$'s available dispatchable capacity (using either dependable capacity $K_i$ or EFOR-derated capacity $(1-\phi_i)K_i$), and let $K_t^{\text{tot}} = \sum_{f=1}^F K_{f,t}^{\text{avail}}$.

Let $q_{f,t}^c \ge 0$ denote firm $f$'s hourly forward contract / retail load obligation (Bushnell, Mansur & Saravia 2008). Firm $f$'s net capacity available for strategic withholding is:
$$K_{f,t}^{\text{net}} = \max\!\bigl(0,\, K_{f,t}^{\text{avail}} - q_{f,t}^c\bigr).$$

### 3.2 Pivotal Supplier Index (PSI) and $k$-Pivotal Supplier Test

- **Gross Firm PSI**: Firm $f$ is pivotal in hour $t$ if the rest of the market cannot meet residual demand without firm $f$'s capacity:
  $$\text{PSI}_{f,t} = \mathbf{1}\!\left[K_t^{\text{tot}} - K_{f,t}^{\text{avail}} < Q_t^{\text{res}}\right].$$
- **Contract-Adjusted (Net) Firm PSI** (Bushnell, Mansur & Saravia 2008):
  $$\text{PSI}_{f,t}^{\text{net}} = \mathbf{1}\!\left[K_t^{\text{tot}} - K_{f,t}^{\text{net}} < Q_t^{\text{res}}\right].$$
- **Market-Level Pivotal Indicator**: $\text{PSI}_t^{\text{mkt}} = \max_{f \in \mathcal{F}} \text{PSI}_{f,t}$.
- **$k$-Pivotal Supplier Index** (including the FERC / PJM **Three-Pivotal-Supplier test**, $k = 3$): Order firms by descending capacity $K_{(1),t}^{\text{avail}} \ge K_{(2),t}^{\text{avail}} \ge \dots \ge K_{(F),t}^{\text{avail}}$. For $1 \le k \le F$:
  $$\text{RSI}_t^{(k)} = \frac{K_t^{\text{tot}} - \sum_{r=1}^k K_{(r),t}^{\text{avail}}}{Q_t^{\text{res}}}, \qquad \text{PSI}_t^{(k)} = \mathbf{1}\!\left[\text{RSI}_t^{(k)} < 1\right].$$
  A supplier $j$ fails the PJM/FERC Three-Pivotal-Supplier (TPS) screen in hour $t$ when the two largest other suppliers plus supplier $j$ are jointly pivotal:
  $$\text{TPS}_{j,t} = \mathbf{1}\!\left[\frac{K_t^{\text{tot}} - K_{j,t}^{\text{avail}} - K_{(1,-j),t}^{\text{avail}} - K_{(2,-j),t}^{\text{avail}}}{Q_t^{\text{res}}} < 1\right].$$

### 3.3 Residual Supply Index (RSI)

Following Sheffrin (2002) and CAISO market monitoring protocols, firm $f$'s hourly Residual Supply Index and the market-wide hourly RSI are:
$$\text{RSI}_{f,t} = \frac{K_t^{\text{tot}} - K_{f,t}^{\text{avail}}}{Q_t^{\text{res}}}, \qquad \text{RSI}_t = \min_{f \in \mathcal{F}} \text{RSI}_{f,t} = \frac{K_t^{\text{tot}} - \max_{f \in \mathcal{F}} K_{f,t}^{\text{avail}}}{Q_t^{\text{res}}}.$$
Contract-adjusted RSI replaces $K_{f,t}^{\text{avail}}$ with $K_{f,t}^{\text{net}}$.

- **Edge case ($Q_t^{\text{res}} \le 0$)**: Residual demand is non-positive, so no dispatchable supplier is pivotal: $\text{PSI}_{f,t} = 0$ and $\text{RSI}_{f,t} = +\infty$ (excluded from finite-mean summary statistics and reported via `non_positive_demand_hours` count).
- **Standard empirical thresholds**: $\text{RSI}_t < 1.0$ denotes a strictly pivotal supplier; $\text{RSI}_t < 1.10$ denotes the CAISO empirical threshold associated with statistically elevated wholesale markups (Sheffrin 2002).

### 3.4 Structural Concentration (HHI) and Lerner Market Screens

- **Herfindahl-Hirschman Index (HHI)**: Given nonnegative firm shares $s_{f,t} = x_{f,t} / \sum_{g=1}^F x_{g,t}$ (evaluated on available capacity $K_{f,t}^{\text{avail}}$, uncontracted capacity $K_{f,t}^{\text{net}}$, or dispatched output $Q_{f,t}$):
  $$\text{HHI}_t = 10{,}000 \sum_{f=1}^F s_{f,t}^2 \in \left[\frac{10{,}000}{F},\, 10{,}000\right], \qquad \text{HHI}_t^{\text{norm}} = \sum_{f=1}^F s_{f,t}^2 \in \left[\frac{1}{F}, 1\right].$$
  Standard regulatory screens: unconcentrated ($< 1{,}500$), moderately concentrated ($[1{,}500, 2{,}500)$), highly concentrated ($\ge 2{,}500$), plus the 2023 DOJ/FTC Merger Guidelines threshold ($1{,}800$).
- **Lerner Index and BMS (2008) Theoretical Markup Screen**:
  In a single-node Cournot oligopoly with demand price elasticity $\varepsilon_t < 0$ and firm forward-contract share $s_{f,t}^c = q_{f,t}^c / Q_t^{\text{res}}$, firm $f$'s interior FOC implies:
  $$L_{f,t}^{\text{Cournot}} = \frac{P_t - \text{MC}_{f,t}}{P_t} = \frac{s_{f,t} - s_{f,t}^c}{|\varepsilon_t|}.$$
  Taking the output-share-weighted average over firms yields the exact contract-adjusted Cournot-Lerner-HHI identity:
  $$\bar{L}_t^{\text{Cournot}} = \sum_{f=1}^F s_{f,t} L_{f,t}^{\text{Cournot}} = \frac{\text{HHI}_t^{\text{norm}} - \sum_{f=1}^F s_{f,t} s_{f,t}^c}{|\varepsilon_t|}.$$
  Without contracts ($s_{f,t}^c = 0$), this reduces to the classical Cowling-Waterson identity $\bar{L}_t = \text{HHI}_t^{\text{norm}} / |\varepsilon_t|$.

### 3.5 Longitudinal Summary Statistics and DOF Corrections

Across $T_{\text{valid}}$ hours with $Q_t^{\text{res}} > 0$:
- Mean and unbiased sample standard deviation computed via Welford's online algorithm with exact $(T_{\text{valid}} - 1)$ Bessel DOF (returning `0.0` for $T_{\text{valid}} \le 1$ or explicit `None` when undefined).
- Empirical quantiles ($p \in \{0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99\}$) via Hyndman-Fan Type 7 linear interpolation on sorted values: index $h = p(n - 1)$, $q_p = x_{\lfloor h \rfloor} + (h - \lfloor h \rfloor)(x_{\lceil h \rceil} - x_{\lfloor h \rfloor})$.
- Complexity: $O(G + T \cdot F \log F / P_{\text{cpu}})$.

---

## 4. Klemperer-Meyer (1989) & Green-Newbery (1992) Asymmetric Supply Function Equilibrium (SFE)

### 4.1 Model Formulation and Coupled ODE Derivation

Consider $N \ge 2$ strategic firms ($i = 1, \dots, N$) competing in smooth, non-decreasing supply schedules $S_i : [p_{\min}, p_{\max}] \to [0, K_i]$ before observing an additive demand shock $\theta \in [\underline{\theta}, \bar{\theta}]$ with strictly positive density on its support. Market demand (net of any price-responsive competitive fringe $S_{\text{fringe}}(p)$) is:
$$D_{\text{net}}(p, \theta) = \tilde{D}(p) - S_{\text{fringe}}(p) + \theta,$$
with strictly positive effective residual-demand slope:
$$\gamma_{\text{eff}}(p) = -\tilde{D}'(p) + S'_{\text{fringe}}(p) > 0.$$
In the canonical linear specification (Green & Newbery 1992), $\tilde{D}(p) = A - \gamma p$ and $S_{\text{fringe}}(p) = \gamma_f (p - c_f)_+$, so $\gamma_{\text{eff}}(p) = \gamma + \gamma_f \mathbf{1}[p > c_f]$.

Each firm $i$ has convex quadratic production cost $C_i(q_i) = c_{1,i} q_i + \frac{1}{2} c_{2,i} q_i^2$ (with $c_{1,i} \ge 0$, $c_{2,i} \ge 0$), capacity limit $K_i > 0$, and optional forward contract $q_i^c \ge 0$ (Green 1999; Newbery 1998). Given rival schedules $\{S_j(p)\}_{j \ne i}$, choosing a supply schedule is equivalent to choosing an optimal market-clearing price $p^*(\theta)$ for every shock realization $\theta$, maximizing:
$$\pi_i(p; \theta) = p\bigl(q_i(p, \theta) - q_i^c\bigr) - c_{1,i} q_i(p, \theta) - \frac{1}{2} c_{2,i} q_i(p, \theta)^2, \qquad q_i(p, \theta) = D_{\text{net}}(p, \theta) - \sum_{j \ne i} S_j(p).$$

For every interior point where $0 < S_i(p) < K_i$, the first-order condition $\partial \pi_i / \partial p = 0$ evaluated along equilibrium $q_i = S_i(p)$ is:
$$S_i(p) - q_i^c + \bigl(p - C_i'(S_i(p))\bigr)\left(-\gamma_{\text{eff}}(p) - \sum_{j \ne i} S_j'(p)\right) = 0,$$
where $C_i'(q_i) = c_{1,i} + c_{2,i} q_i$. Rearranging for $p > C_i'(S_i(p))$ defines firm $i$'s required residual demand slope:
$$R_i(p, S_i) \equiv \frac{S_i(p) - q_i^c}{p - c_{1,i} - c_{2,i} S_i(p)} = \gamma_{\text{eff}}(p) + \sum_{j \ne i} S_j'(p).$$

Let $\mathcal{A}(p) = \{i \in \{1, \dots, N\} : 0 < S_i(p) < K_i\}$ be the active (unconstrained) set of firms at price $p$, with $m = |\mathcal{A}(p)|$. Inactive firms pinned at $S_j(p) = 0$ or $S_j(p) = K_j$ satisfy $S_j'(p) = 0$. Stacking the FOCs for all $i \in \mathcal{A}(p)$ gives the linear system:
$$M_{\mathcal{A}} \, \mathbf{S}'_{\mathcal{A}}(p) = \mathbf{R}_{\mathcal{A}}(p) - \gamma_{\text{eff}}(p) \mathbf{1}_m, \qquad M_{\mathcal{A}} = \mathbf{1}_m \mathbf{1}_m^\top - I_m \in \mathbb{R}^{m \times m}.$$

For $m \ge 2$, $M_{\mathcal{A}}$ is invertible by the Sherman-Morrison formula with exact closed-form inverse:
$$M_{\mathcal{A}}^{-1} = \frac{1}{m - 1}\mathbf{1}_m \mathbf{1}_m^\top - I_m.$$
Multiplying both sides by $M_{\mathcal{A}}^{-1}$ yields the **exact $m$-dimensional asymmetric Klemperer-Meyer / Green-Newbery ODE system**:
$$S_i'(p) = \frac{1}{m - 1}\sum_{k \in \mathcal{A}(p)} R_k(p, S_k) - R_i(p, S_i) - \frac{\gamma_{\text{eff}}(p)}{m - 1}, \qquad \forall i \in \mathcal{A}(p),$$
with $S_j'(p) = 0$ for all $j \notin \mathcal{A}(p)$.

**Special cases verified identically:**
- *Asymmetric duopoly ($m = 2$, Green & Newbery 1992, Section III)*:
  $$S_1'(p) = R_2(p, S_2) - \gamma_{\text{eff}}(p), \qquad S_2'(p) = R_1(p, S_1) - \gamma_{\text{eff}}(p).$$
- *Symmetric $N$-firm oligopoly ($R_k = R\ \forall k$)*:
  $$S'(p) = \frac{R(p, S) - \gamma_{\text{eff}}(p)}{N - 1}.$$
- *Single active firm ($m = 1$, $N - 1$ rivals at capacity cap)*: The remaining active firm acts as a residual monopolist facing slope $\gamma_{\text{eff}}(p)$, with algebraic best-response curve:
  $$S_i(p) = \min\!\left(K_i,\, \frac{\gamma_{\text{eff}}(p)(p - c_{1,i}) + q_i^c}{1 + \gamma_{\text{eff}}(p) c_{2,i}}\right).$$

### 4.2 Exact Closed-Form Asymmetric Linear SFE Benchmark

When $c_{1,i} = c_0$ (common marginal cost intercept), $c_{2,i} > 0$, $\gamma_{\text{eff}}(p) = \gamma > 0$, $q_i^c = 0$, and capacity constraints do not bind, the ODE system admits an **exact linear SFE** $S_i(p) = \beta_i (p - c_0)$ with constant slopes $\beta_i \in (0, c_{2,i}^{-1})$. Substituting into the FOC yields:
$$\beta_i = (1 - c_{2,i}\beta_i)\left(\gamma + B - \beta_i\right), \qquad B = \sum_{j=1}^N \beta_j.$$
Defining the scalar $Z = \gamma + B > \gamma$, each $\beta_i$ satisfies the quadratic equation $c_{2,i}\beta_i^2 - (2 + c_{2,i} Z)\beta_i + Z = 0$. The unique root satisfying $1 - c_{2,i}\beta_i > 0$ has discriminant $(2 + c_{2,i}Z)^2 - 4c_{2,i}Z = 4 + c_{2,i}^2 Z^2$ and cancellation-free IEEE-754 form:
$$\beta_i(Z) = \frac{2 Z}{2 + c_{2,i} Z + \sqrt{4 + c_{2,i}^2 Z^2}}.$$
The equilibrium $Z^*$ solves the scalar fixed-point equation:
$$g(Z) \equiv Z - \gamma - \sum_{i=1}^N \beta_i(Z) = 0.$$
**Existence and uniqueness proof**: For $Z \ge \gamma > 0$,
$$g'(Z) = 1 - \frac{1}{2}\sum_{i=1}^N \left(1 - \frac{c_{2,i}Z}{\sqrt{4 + c_{2,i}^2 Z^2}}\right), \qquad g''(Z) = \sum_{i=1}^N \frac{2 c_{2,i}}{(4 + c_{2,i}^2 Z^2)^{3/2}} > 0.$$
Hence $g$ is strictly convex on $[\gamma, \infty)$, $g(\gamma) = -\sum_i \beta_i(\gamma) < 0$, and $\lim_{Z \to \infty} g(Z) = +\infty$ (since $\lim_{Z \to \infty} \beta_i(Z) = c_{2,i}^{-1}$). Therefore $g(Z) = 0$ possesses a **unique** root $Z^* \in \bigl(\gamma, \gamma + \sum_{i=1}^N c_{2,i}^{-1}\bigr)$, found to $10^{-15}$ precision in $< 15$ safeguarded Newton-Raphson iterations. This exact solution serves as an analytical parity anchor for the general ODE solver.

### 4.3 Boundary Conditions and Equilibrium Selection

When demand shocks have bounded support $[\underline{\theta}, \bar{\theta}]$, Klemperer & Meyer (1989) show a continuum of equilibria exists between the competitive supply curve and a Cournot upper envelope. `powermkt-rs` implements four boundary selections:

1. **`LinearAsymmetric`**: Exact analytical linear SFE via Section 4.2 (for common $c_0$, $c_{2,i} > 0$, unconstrained).
2. **`BackwardFromCournotMax { theta_max }`** *(Green & Newbery 1992 highest-markup SFE)*: Compute the exact static single-node Cournot-Nash equilibrium $(p_C(\bar{\theta}), \mathbf{q}_C(\bar{\theta}))$ at peak shock $\bar{\theta}$ (using Section 5), then integrate the SFE ODE **backward** from $p_{\text{start}} = p_C(\bar{\theta})$ down to $p_{\min}$ (at $\underline{\theta}$ or competitive entry price).
3. **`BackwardFromCapacityCap { price_cap }`** *(Green & Newbery 1992 capacity-constrained SFE)*: Start at $(p_{\text{cap}}, \mathbf{S}(p_{\text{cap}}))$ where all (or constrained) firms hit $K_i$ at $p_{\text{cap}}$ (perturbed by $-\epsilon$ into the active interior using the exact L'Hôpital/asymptotic derivative limit, or matching the Cournot price if below $p_{\text{cap}}$), and integrate backward.
4. **`InitialValue { p_start, initial_quantities, p_end }`**: Direct forward or backward integration from an arbitrary interior state $(p_0, \mathbf{S}_0)$ to trace any member of the Klemperer-Meyer continuum.

### 4.4 Dormand-Prince RK45(4) Adaptive Integrator and Event Detection

The ODE $\mathbf{S}'(p) = \mathbf{f}(p, \mathbf{S})$ is integrated using the explicit 7-stage, 5th-order **Dormand-Prince RK45(4)** method with FSAL (First Same As Last) and 4th-order embedded error estimate:
- Nodes: $c = (0, \tfrac{1}{5}, \tfrac{3}{10}, \tfrac{4}{5}, \tfrac{8}{9}, 1, 1)$.
- 5th-order weights: $b = (\tfrac{35}{384}, 0, \tfrac{500}{1113}, \tfrac{125}{192}, -\tfrac{2187}{6784}, \tfrac{11}{84}, 0)$.
- Error weights $e = b - \hat{b}$: $(\tfrac{71}{57600}, 0, -\tfrac{71}{16695}, \tfrac{71}{1920}, -\tfrac{17253}{339200}, \tfrac{22}{525}, -\tfrac{1}{40})$.
- Scaled RMS error norm across firms:
  $$\text{err} = \sqrt{\frac{1}{N}\sum_{i=1}^N \left(\frac{|h \sum_{j=1}^7 e_j k_{j,i}|}{\text{atol} + \text{rtol}\max(|S_i|, |S_i^{\text{new}}|)}\right)^2}.$$
- Step acceptance when $\text{err} \le 1$, with Hairer-Nørsett-Wanner safety factor $0.9$ and step multiplier clamped to $[0.2, 5.0]$:
  $$h_{\text{new}} = h \cdot \operatorname{clip}\!\left(0.9 \cdot \text{err}^{-1/5},\, 0.2,\, 5.0\right).$$

**Edge cases and event handling**:
- **Capacity hit ($S_i(p) \to K_i$) or shutdown ($S_i(p) \to 0$)**: Located to tolerance $10^{-12}$ via cubic Hermite interpolation / bisection on the accepted step; firm $i$ transitions out of $\mathcal{A}(p)$ and integration restarts cleanly with the reduced active set.
- **Competitive-boundary singularity ($p - C_i'(S_i) \le \epsilon_{\text{sing}}$)**: Halts cleanly with `TrajectoryTermination::HitCompetitiveBoundary` rather than dividing by zero.
- **Second-order condition / monotonicity violation ($S_i'(p) < -\epsilon_{\text{mono}}$)**: Recorded on every grid point and flagged in `SfeSolution::is_monotone` (a supply schedule with strictly negative slope violates the Klemperer-Meyer SOC and is not a valid global SFE).
- **Complexity**: Each RK45 stage evaluates $\mathbf{f}(p, \mathbf{S})$ in $O(N)$ flops (thanks to the closed-form $M_{\mathcal{A}}^{-1}$), so a full trajectory of $M_{\text{steps}}$ steps takes $O(M_{\text{steps}} \cdot N)$ flops.

---

## 5. Transmission-Constrained Cournot-Nash Oligopoly Equilibrium

### 5.1 DC Power Flow Network and Exact PTDF Matrix

For a connected electrical network with $N_{\text{bus}}$ buses and $L$ directed lines $\ell = (o(\ell) \to d(\ell))$ of reactance $x_\ell > 0$ (susceptance $b_\ell = 1/x_\ell$), define:
- **Branch-bus incidence matrix** $A \in \mathbb{R}^{L \times N_{\text{bus}}}$: $A_{\ell, o(\ell)} = +1$, $A_{\ell, d(\ell)} = -1$, and $0$ otherwise.
- **Branch susceptance matrix** $B_d = \operatorname{diag}(b_1, \dots, b_L) \in \mathbb{R}^{L \times L}$.
- **Nodal susceptance (Laplacian) matrix** $B_{\text{bus}} = A^\top B_d A \in \mathbb{R}^{N_{\text{bus}} \times N_{\text{bus}}}$.

Fix reference (slack) bus $r \in \mathcal{N}$ (default $r = 0$) with voltage phase angle $\delta_r = 0$. Deleting row $r$ and column $r$ yields the strictly SPD reduced matrix $B_{\text{red}} \in \mathbb{R}^{(N_{\text{bus}}-1) \times (N_{\text{bus}}-1)}$ and reduced incidence matrix $A_{\text{red}} \in \mathbb{R}^{L \times (N_{\text{bus}}-1)}$. For any balanced net injection vector $\mathbf{y} \in \mathbb{R}^{N_{\text{bus}}}$ ($\sum_n y_n = 0$, $y_n = G_n - D_n$), nodal angles satisfy $B_{\text{red}} \boldsymbol{\delta}_{\text{red}} = \mathbf{y}_{\text{red}}$ and DC line flows are $\mathbf{f} = B_d A_{\text{red}} \boldsymbol{\delta}_{\text{red}} = H \mathbf{y}$, where the **Power Transfer Distribution Factor (PTDF) matrix** $H \in \mathbb{R}^{L \times N_{\text{bus}}}$ has:
$$H_{\cdot, \mathcal{N} \setminus \{r\}} = B_d A_{\text{red}} B_{\text{red}}^{-1}, \qquad H_{\cdot, r} = \mathbf{0}_L.$$
Because $B_{\text{red}}$ is symmetric positive definite for every connected graph, $B_{\text{red}}^{-1}$ is computed via Cholesky or partial-pivoting LU factorization in $O(N_{\text{bus}}^3)$ flops (returning `PowermktError::SingularMatrix` if the network is disconnected).

### 5.2 Single-Node Multi-Unit Cournot-Nash Equilibrium (Exact Monotone LCP)

Let inverse demand be $P(Q) = a - b(Q + Q_{\text{exog}})$ with $a > 0$, $b > 0$, and exogenous net fringe supply $Q_{\text{exog}}$ (possibly 0). Firm $f \in \mathcal{F}$ owns units $i \in \mathcal{U}_f$ with quadratic cost $C_i(q_i) = c_{1,i} q_i + \frac{1}{2} c_{2,i} q_i^2$, capacity $K_i$, and forward contract $q_f^c \ge 0$, maximizing:
$$\pi_f(\mathbf{q}_f; \mathbf{q}_{-f}) = \bigl(a - b(Q + Q_{\text{exog}})\bigr)\bigl(Q_f - q_f^c\bigr) - \sum_{i \in \mathcal{U}_f} \left(c_{1,i} q_i + \frac{1}{2} c_{2,i} q_i^2\right), \qquad Q_f = \sum_{i \in \mathcal{U}_f} q_i.$$
Introducing capacity dual variables $\lambda_i \ge 0$ for $q_i \le K_i$, the necessary and sufficient KKT conditions form a $2G \times 2G$ **Linear Complementarity Problem** $\text{LCP}(M, \mathbf{r})$:
$$\mathbf{w} = M \mathbf{z} + \mathbf{r}, \qquad \mathbf{z} \ge \mathbf{0}, \qquad \mathbf{w} \ge \mathbf{0}, \qquad \mathbf{z}^\top \mathbf{w} = 0,$$
with $\mathbf{z} = (\mathbf{q}^\top, \boldsymbol{\lambda}^\top)^\top \in \mathbb{R}^{2G}$ and block structure:
$$M = \begin{pmatrix} M_{qq} & I_G \\ -I_G & 0 \end{pmatrix}, \qquad \mathbf{r} = \begin{pmatrix} \mathbf{r}_q \\ \mathbf{K} \end{pmatrix},$$
where for unit $i \in \mathcal{U}_f$ and unit $j \in \mathcal{U}_g$:
$$(M_{qq})_{ij} = \begin{cases} 2b + c_{2,i}, & i = j, \\ 2b, & i \ne j,\ f = g, \\ b, & f \ne g, \end{cases} \qquad (r_q)_i = c_{1,i} - a + b Q_{\text{exog}} - b q_f^c.$$

**Positive Semidefiniteness and Uniqueness**: Let $\mathbf{e}_f \in \{0,1\}^G$ be the indicator vector of $\mathcal{U}_f$. Then:
$$M_{qq} = b\,\mathbf{1}_G\mathbf{1}_G^\top + b\sum_{f=1}^F \mathbf{e}_f \mathbf{e}_f^\top + \operatorname{diag}(c_{2,1}, \dots, c_{2,G}) \succeq 0,$$
and the off-diagonal blocks are exact skew-symmetric transposes ($I_G$ and $-I_G$). Hence $M + M^\top \succeq 0$: the LCP is **monotone (PSD)**. Total firm outputs $Q_f$ and clearing price $P^*$ are strictly unique because the firm-level matrix $b(\mathbf{1}_F\mathbf{1}_F^\top + I_F)$ is strictly SPD.

### 5.3 Multi-Node Transmission-Constrained Cournot-Nash: POOLCO with Spatial Arbitrage (Hobbs 2001 / Metzler, Hobbs & Pang 2003)

At each bus $n \in \mathcal{N}$, linear inverse demand is $P_n(D_n) = a_n - b_n D_n$ ($a_n > 0, b_n > 0$), so $D_n(P_n) = (a_n - P_n)/b_n$. A price-taking ISO sets nodal congestion prices $\omega_n = \sum_{\ell=1}^L H_{\ell,n}(\mu_\ell^+ - \mu_\ell^-)$ where $\mu_\ell^+ \ge 0$ and $\mu_\ell^- \ge 0$ are dual variables on the upper ($f_\ell \le \bar{F}_\ell$) and lower ($-f_\ell \le \bar{F}_\ell$) thermal limits. Price-taking spatial arbitrageurs equalize transmission-adjusted prices across nodes:
$$P_n = P_{\text{hub}} - \omega_n \qquad \forall n \in \mathcal{N}.$$

Enforcing global energy balance $\sum_{n=1}^{N_{\text{bus}}} D_n = Q \equiv \sum_{i=1}^G q_i$ determines the hub price in exact closed form:
$$P_{\text{hub}}(Q, \boldsymbol{\omega}) = B_{\text{agg}}\left(\sum_{n=1}^{N_{\text{bus}}} \frac{a_n + \omega_n}{b_n} - Q\right), \qquad B_{\text{agg}} = \left(\sum_{n=1}^{N_{\text{bus}}} \frac{1}{b_n}\right)^{-1}.$$

Define the weighted-mean PTDF vector $\bar{\mathbf{h}} \in \mathbb{R}^L$ and demeaned PTDF matrix $\tilde{H} \in \mathbb{R}^{L \times N_{\text{bus}}}$:
$$\bar{h}_\ell = B_{\text{agg}} \sum_{n=1}^{N_{\text{bus}}} \frac{H_{\ell,n}}{b_n}, \qquad \tilde{H}_{\ell,n} = H_{\ell,n} - \bar{h}_\ell.$$
Let $E_{\text{gen}} \in \{0, 1\}^{N_{\text{bus}} \times G}$ map generators to buses ($(E_{\text{gen}})_{n,i} = 1$ iff $n(i) = n$), and let $W_{\text{gen}} = \tilde{H} E_{\text{gen}} \in \mathbb{R}^{L \times G}$.

Firm $f$ takes $\boldsymbol{\omega}$ as given, receives nodal price $P_{n(i)} = P_{\text{hub}} - \omega_{n(i)}$ for each unit $i \in \mathcal{U}_f$, and settles forward contract $q_f^c$ at $P_{\text{hub}}$. The complete KKT system for strategic producers, capacity limits, arbitrageurs, and the price-taking ISO reduces **exactly** to a $(2G + 2L)$-dimensional LCP in $\mathbf{z} = (\mathbf{q}^\top, \boldsymbol{\lambda}^\top, (\boldsymbol{\mu}^+)^\top, (\boldsymbol{\mu}^-)^\top)^\top$:
$$M_{\text{poolco}} = \begin{pmatrix} M_{qq}^{\text{agg}} & I_G & W_{\text{gen}}^\top & -W_{\text{gen}}^\top \\ -I_G & 0 & 0 & 0 \\ -W_{\text{gen}} & 0 & \Sigma & -\Sigma \\ W_{\text{gen}} & 0 & -\Sigma & \Sigma \end{pmatrix}, \qquad \mathbf{r}_{\text{poolco}} = \begin{pmatrix} \mathbf{r}_q^{\text{agg}} \\ \mathbf{K} \\ \bar{\mathbf{F}} + \mathbf{d}_0 \\ \bar{\mathbf{F}} - \mathbf{d}_0 \end{pmatrix},$$
where:
- $M_{qq}^{\text{agg}} = B_{\text{agg}}\bigl(\mathbf{1}_G\mathbf{1}_G^\top + \sum_{f=1}^F \mathbf{e}_f\mathbf{e}_f^\top\bigr) + \operatorname{diag}(c_{2,1}, \dots, c_{2,G})$,
- $(r_q^{\text{agg}})_i = c_{1,i} - B_{\text{agg}}\bigl(\sum_n a_n / b_n + q_{f(i)}^c\bigr)$,
- $\Sigma = \tilde{H} D_b^{-1} \tilde{H}^\top = H \bigl(D_b^{-1} - B_{\text{agg}} (D_b^{-1}\mathbf{1})(D_b^{-1}\mathbf{1})^\top\bigr) H^\top \in \mathbb{R}^{L \times L}$ with $D_b = \operatorname{diag}(b_1, \dots, b_{N_{\text{bus}}})$,
- $(d_0)_\ell = \sum_{n=1}^{N_{\text{bus}}} \tilde{H}_{\ell,n} \frac{a_n}{b_n} = \sum_{n=1}^{N_{\text{bus}}} H_{\ell,n} \frac{a_n - \bar{a}}{b_n}$ with $\bar{a} = B_{\text{agg}}\sum_n a_n / b_n$.

**Theorem (Monotonicity of POOLCO Cournot LCP — Metzler, Hobbs & Pang 2003)**:
Since $M_{qq}^{\text{agg}} \succeq 0$, $\Sigma = \tilde{H} D_b^{-1} \tilde{H}^\top \succeq 0$ (and hence $\begin{pmatrix}\Sigma & -\Sigma \\ -\Sigma & \Sigma\end{pmatrix} = \begin{pmatrix}I \\ -I\end{pmatrix}\Sigma\begin{pmatrix}I & -I\end{pmatrix} \succeq 0$), and all off-diagonal coupling blocks are exact negative transposes ($I_G$ vs $-I_G$ and $W_{\text{gen}}^\top$ vs $-W_{\text{gen}}$), the symmetrized matrix $M_{\text{poolco}} + M_{\text{poolco}}^\top$ is **positive semidefinite**. Consequently, Lemke's algorithm solves the transmission-constrained Cournot-Nash equilibrium in finite pivots without cycling.

### 5.4 Multi-Node Bilateral Cournot-Nash without Arbitrage (Hobbs 2001, Model 1)

When spatial arbitrage is absent, firm $f$ separately chooses nodal sales $s_{f,n} \ge 0$ and unit generation $q_i \in [0, K_i]$ subject to firm energy balance $\sum_{n=1}^{N_{\text{bus}}} s_{f,n} = \sum_{i \in \mathcal{U}_f} q_i$ (free multiplier $\theta_f \in \mathbb{R}$), paying ISO wheeling charge $\omega_{n(i)} - \omega_n$ per MW transferred from $n(i)$ to $n$:
- $0 \le s_{f,n} \perp \theta_f - a_n + b_n \sum_{g=1}^F s_{g,n} + b_n (s_{f,n} - q_{f,n}^c) - \omega_n \ge 0$,
- $0 \le q_i \perp c_{1,i} + c_{2,i} q_i + \omega_{n(i)} + \lambda_i - \theta_f \ge 0$,
- $0 \le \lambda_i \perp K_i - q_i \ge 0$,
- $\sum_{i \in \mathcal{U}_f} q_i - \sum_{n=1}^{N_{\text{bus}}} s_{f,n} = 0$,
- $0 \le \mu_\ell^+ \perp \bar{F}_\ell - \sum_n H_{\ell,n}(G_n - D_n) \ge 0$,
- $0 \le \mu_\ell^- \perp \bar{F}_\ell + \sum_n H_{\ell,n}(G_n - D_n) \ge 0$.

Splitting each free multiplier $\theta_f = \theta_f^+ - \theta_f^-$ (with $\theta_f^+, \theta_f^- \ge 0$) or eliminating $\theta_f$ directly yields a monotone Mixed Complementarity Problem (MCP) with strictly SPD sales blocks $b_n(\mathbf{1}_F\mathbf{1}_F^\top + I_F)$ at every bus and exact skew-symmetric transmission and balance couplings.

### 5.5 Competitive DC-OPF Benchmark inside `cournot.rs`

Setting the oligopoly markup term $b(Q_f - q_f^c)$ to zero (replacing $2b$ with $b$ on intra-firm entries of $M_{qq}^{\text{agg}}$, i.e., $M_{qq}^{\text{comp}} = B_{\text{agg}}\mathbf{1}_G\mathbf{1}_G^\top + \operatorname{diag}(c_2)$) converts the exact same LCP into the **competitive transmission-constrained DC-OPF equilibrium**, enabling exact apples-to-apples calculation of Cournot market-power rents, nodal LMP markups, congestion distortion, and Harberger deadweight loss.

### 5.6 Solution Algorithms and Stopping Criteria

1. **Lemke's Complementary Pivoting Algorithm (`LcpLemke`)**:
   Augments $\mathbf{w} - M\mathbf{z} - \mathbf{d} z_0 = \mathbf{r}$ with covering vector $\mathbf{d} = \mathbf{1}_n$ ($z_0 \ge 0$). Performs minimum-ratio pivoting with lexicographic tie-breaking (Cottle, Pang & Stone 1992, Section 4.4) until $z_0$ leaves the basis. Guarantees exact termination to machine precision ($\sim 10^{-14}$) for monotone LCPs of moderate size ($n \le 600$). Complexity: $O(n^3)$ typical.
2. **Projected Gauss-Seidel / SOR (`ProjectedGaussSeidel`)**:
   Updates $z_k \leftarrow \max\!\bigl(0,\, (1-\omega) z_k + \omega \bigl(z_k - (M_{kk})^{-1}(r_k + \sum_j M_{kj} z_j)\bigr)\bigr)$ for $M_{kk} > 0$, with projection/extragradient steps for zero-diagonal multiplier rows ($\lambda, \mu^+, \mu^-$). Scales cleanly to large fleets ($G \ge 1{,}500$).
3. **Damped Iterative Best-Response (`IterativeBestResponse`)**:
   For single-node and large-fleet Cournot markets ($G \sim 1{,}500$), each firm $f$ solves its exact convex quadratic best-response subproblem given rival output $Q_{-f}$ in $O(|\mathcal{U}_f| \log |\mathcal{U}_f|)$ via exact water-filling over its unit merit order, followed by damped update $Q_f^{(k+1)} = (1 - \alpha) Q_f^{(k)} + \alpha Q_f^{\text{BR}}(Q_{-f}^{(k)})$. Because total firm outputs follow a contraction / exact potential game, convergence to $\|\Delta \mathbf{Q}\|_\infty < 10^{-12}$ takes $20$–$100$ sweeps regardless of $G$.

**Uniform Verification Criterion**: Every solver computes and reports the exact **natural-map KKT complementarity residual**:
$$r_{\text{KKT}} = \max_{1 \le k \le n} \bigl|\min(z_k,\, (M\mathbf{z} + \mathbf{r})_k)\bigr|,$$
requiring $r_{\text{KKT}} \le \epsilon_{\text{tol}}$ (default $10^{-11}$, providing $\ge 2$ orders of magnitude safety margin over the $10^{-9}$ parity target).

---

## 6. Numerical Stability, IEEE-754 Precision, and Parity Targets

1. **IEEE-754 `f64` everywhere**: All monetary, quantity, heat-rate, matrix, and ODE arithmetic uses double-precision `f64`. Non-finite inputs (`NaN`, `±Inf`) are rejected at API boundaries with `PowermktError::NonFiniteValue`.
2. **Neumaier / Kahan-Babuška compensated summation**: Used for all 8,760-hour sums (expenditures, production costs, oligopoly rents, load-weighted prices, and bootstrap aggregations) to prevent catastrophic rounding drift across $10^4$–$10^6$ summands.
3. **Welford & Chan online variance**: Used for hourly PSI/RSI/HHI/Lerner longitudinal standard deviations and multi-threaded thread-local variance merging with exact $n - 1$ Bessel DOF.
4. **Scaled partial pivoting LU & Cholesky**: Used for DC-OPF susceptance inversion $B_{\text{red}}^{-1}$ and dense linear solves, returning `PowermktError::SingularMatrix` when a pivot falls below $\epsilon_{\text{mach}} \|A\|_\infty$.
5. **Cancellation-free algebraic identities**: Rationalized quadratic roots in linear SFE ($\beta_i(Z)$), log-sum-exp stabilization where needed, and exact finite-difference/analytical residual checks.
6. **Deterministic parallel PRNG**: `Xoshiro256StarStar` seeded via `SplitMix64` stream splitting per hour/draw guarantees bit-for-bit identical Monte Carlo BBW and bootstrap results regardless of CPU thread count under `std::thread::scope`.
7. **Parity Target**: Internal solver tolerances are set to $10^{-12}$ (ODE `rtol`/`atol`, elastic demand bisection, LCP/IBR KKT residual), ensuring $\le 10^{-9}$ maximum absolute/relative discrepancy against independent Python/SciPy/CVXPY reference implementations on competitive clearing prices, BBW rents, PSI/RSI, Lerner indices, SFE trajectories, and Cournot quantities.

---

## 7. Academic References

1. **Borenstein, S., Bushnell, J. B., & Wolak, F. A. (2002).** Measuring Market Inefficiencies in California's Restructured Wholesale Electricity Market. *American Economic Review*, 92(5), 1376–1405.
2. **Bushnell, J. B., Mansur, E. T., & Saravia, C. (2008).** Vertical Arrangements, Market Structure, and Competition: An Analysis of Restructured US Electricity Markets. *American Economic Review*, 98(1), 237–266.
3. **Green, R. J., & Newbery, D. M. (1992).** Competition in the British Electricity Spot Market. *Journal of Political Economy*, 100(5), 929–953.
4. **Klemperer, P. D., & Meyer, M. A. (1989).** Supply Function Equilibria in Oligopoly under Uncertainty. *Econometrica*, 57(6), 1243–1277.
5. **Borenstein, S., Bushnell, J., & Stoft, S. (2000).** The Competitive Effects of Transmission Capacity in a Deregulated Electricity Industry. *RAND Journal of Economics*, 31(2), 294–325.
6. **Hobbs, B. F. (2001).** Linear Complementarity Models of Nash-Cournot Competition in Bilateral and POOLCO Power Markets. *IEEE Transactions on Power Systems*, 16(2), 194–202.
7. **Metzler, C., Hobbs, B. F., & Pang, J.-S. (2003).** Nash-Cournot Equilibria in Power Markets on a Linearized DC Network with Arbitrage: Formulations and Properties. *Networks and Spatial Economics*, 3(2), 123–150.
8. **Baldick, R., Grant, R., & Kahn, E. (2004).** Theory and Application of Linear Supply Function Equilibrium in Electricity Markets. *Journal of Regulatory Economics*, 25(2), 143–167.
9. **Green, R. (1999).** The Electricity Contract Market in England and Wales. *Journal of Industrial Economics*, 47(1), 107–124.
10. **Sheffrin, A. (2002).** Predicting Market Power Using the Residual Supply Index. *FERC Market Monitoring Workshop*, California ISO.
11. **Cottle, R. W., Pang, J.-S., & Stone, R. E. (1992).** *The Linear Complementarity Problem*. Academic Press (reprinted SIAM Classics in Applied Mathematics, 2009).
12. **Dormand, J. R., & Prince, P. J. (1980).** A Family of Embedded Runge-Kutta Formulae. *Journal of Computational and Applied Mathematics*, 6(1), 19–26.
13. **Politis, D. N., & Romano, J. P. (1992).** A Circular Block-Resampling Procedure for Stationary Data. In *Exploring the Limits of Bootstrap*, Wiley, 263–270.
14. **US Energy Information Administration (EIA).** Form EIA-860 (Annual Electric Generator Report, Schedule 3) and Form EIA-923 (Power Plant Operations Report, Generation and Fuel Data).
