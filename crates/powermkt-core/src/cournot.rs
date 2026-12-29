//! Transmission-constrained Cournot-Nash oligopoly equilibrium solver
//! (Hobbs 2001; Metzler, Hobbs & Pang 2003; Bushnell, Mansur & Saravia 2008).
//!
//! Supports:
//! - Linearized DC power flow networks with exact PTDF matrix computation (`B_red^{-1}`),
//! - Single-node multi-unit Cournot-Nash (exact monotone LCP and damped iterative best-response),
//! - Multi-node POOLCO Cournot with spatial arbitrage (exact reduced monotone LCP),
//! - Multi-node bilateral Cournot without arbitrage,
//! - Competitive DC-OPF counterfactual comparison for congestion and deadweight loss analysis.

use std::thread;

use crate::error::{PowermktError, Result};
use crate::linalg::{
    compensated_sum_unrolled_4, dot_unrolled_4, solve_lcp, CholeskyFactorization, CompensatedSum,
    DenseMatrix, LcpConfig, LcpMethod, LcpProblem, LuFactorization,
};
use crate::types::Fleet;

/// Electrical network bus (node) with linear inverse demand `P_n(D_n) = a_n - b_n * D_n`.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkNode {
    /// Zero-based contiguous bus identifier `0..N_bus`.
    pub id: usize,
    /// Human-readable bus or pricing-zone name.
    pub name: String,
    /// Inverse demand intercept `a_n > 0` ($/MWh).
    pub demand_intercept: f64,
    /// Inverse demand slope `b_n > 0` (($/MWh) / MW).
    pub demand_slope: f64,
}

impl NetworkNode {
    /// Validate node demand parameters.
    pub fn validate(&self, expected_id: usize) -> Result<()> {
        if self.id != expected_id {
            return Err(PowermktError::InvalidDomain {
                message: format!(
                    "network node at index {expected_id} has non-contiguous id {}",
                    self.id
                ),
            });
        }
        PowermktError::check_finite(
            self.demand_intercept,
            "NetworkNode::demand_intercept",
            self.id,
        )?;
        PowermktError::check_finite(self.demand_slope, "NetworkNode::demand_slope", self.id)?;
        if self.demand_intercept <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "demand_intercept",
                value: self.demand_intercept,
                reason: "nodal inverse demand intercept must be strictly positive",
            });
        }
        if self.demand_slope <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "demand_slope",
                value: self.demand_slope,
                reason: "nodal inverse demand slope b_n must be strictly positive",
            });
        }
        Ok(())
    }
}

/// Directed transmission corridor connecting `from_node` to `to_node` under DC power flow.
#[derive(Debug, Clone, PartialEq)]
pub struct TransmissionLine {
    /// Unique line identifier.
    pub id: String,
    /// Origin bus index `o(l)`.
    pub from_node: usize,
    /// Destination bus index `d(l)`.
    pub to_node: usize,
    /// Positive line reactance `x_l > 0` (per-unit or ohms; susceptance `b_l = 1 / x_l`).
    pub reactance: f64,
    /// Symmetric thermal flow limit `F_bar_l > 0` (MW).
    pub flow_limit_mw: f64,
}

impl TransmissionLine {
    /// Validate line endpoints, reactance, and thermal capacity.
    pub fn validate(&self, num_nodes: usize, idx: usize) -> Result<()> {
        if self.from_node >= num_nodes {
            return Err(PowermktError::UnknownReference {
                entity: "network_node",
                id: self.from_node.to_string(),
            });
        }
        if self.to_node >= num_nodes {
            return Err(PowermktError::UnknownReference {
                entity: "network_node",
                id: self.to_node.to_string(),
            });
        }
        if self.from_node == self.to_node {
            return Err(PowermktError::InvalidDomain {
                message: format!("transmission line `{}` cannot form a self-loop", self.id),
            });
        }
        PowermktError::check_finite(self.reactance, "TransmissionLine::reactance", idx)?;
        PowermktError::check_finite(self.flow_limit_mw, "TransmissionLine::flow_limit_mw", idx)?;
        if self.reactance <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "reactance",
                value: self.reactance,
                reason: "line reactance must be strictly positive",
            });
        }
        if self.flow_limit_mw <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "flow_limit_mw",
                value: self.flow_limit_mw,
                reason: "thermal flow limit must be strictly positive",
            });
        }
        Ok(())
    }
}

/// Linearized DC transmission network specification.
#[derive(Debug, Clone, PartialEq)]
pub struct TransmissionNetwork {
    /// Buses indexed `0..nodes.len()`.
    pub nodes: Vec<NetworkNode>,
    /// Transmission lines connecting buses.
    pub lines: Vec<TransmissionLine>,
    /// Slack (reference) bus index where voltage angle `delta_r = 0`.
    pub slack_node: usize,
}

impl TransmissionNetwork {
    /// Create a single-node copper-plate network with linear inverse demand `P(Q) = a - b * Q`.
    pub fn single_node(name: impl Into<String>, demand_intercept: f64, demand_slope: f64) -> Self {
        Self {
            nodes: vec![NetworkNode {
                id: 0,
                name: name.into(),
                demand_intercept,
                demand_slope,
            }],
            lines: Vec::new(),
            slack_node: 0,
        }
    }

    /// Validate nodes, lines, and slack bus reference.
    pub fn validate(&self) -> Result<()> {
        if self.nodes.is_empty() {
            return Err(PowermktError::EmptyInput {
                context: "TransmissionNetwork::nodes",
            });
        }
        for (idx, node) in self.nodes.iter().enumerate() {
            node.validate(idx)?;
        }
        if self.slack_node >= self.nodes.len() {
            return Err(PowermktError::UnknownReference {
                entity: "slack_node",
                id: self.slack_node.to_string(),
            });
        }
        for (idx, line) in self.lines.iter().enumerate() {
            line.validate(self.nodes.len(), idx)?;
        }
        Ok(())
    }

    /// Compute the exact `L x N_bus` Power Transfer Distribution Factor (PTDF) matrix `H`
    /// with zero column at `slack_node`.
    pub fn compute_ptdf(&self) -> Result<DenseMatrix> {
        self.validate()?;
        let n_bus = self.nodes.len();
        let n_lines = self.lines.len();
        if n_bus == 1 {
            return Ok(DenseMatrix::zeros(n_lines, n_bus));
        }

        let n_red = n_bus - 1;
        let slack = self.slack_node;
        let mut bus_to_red = vec![None; n_bus];
        let mut red_to_bus = Vec::with_capacity(n_red);
        for (n, slot) in bus_to_red.iter_mut().enumerate() {
            if n != slack {
                *slot = Some(red_to_bus.len());
                red_to_bus.push(n);
            }
        }

        // Assemble reduced nodal susceptance matrix B_red = A_red^T B_d A_red
        let mut b_red = DenseMatrix::zeros(n_red, n_red);
        for line in &self.lines {
            let b_l = 1.0 / line.reactance;
            if let Some(ro) = bus_to_red[line.from_node] {
                b_red.add_at(ro, ro, b_l)?;
            }
            if let Some(rd) = bus_to_red[line.to_node] {
                b_red.add_at(rd, rd, b_l)?;
            }
            if let (Some(ro), Some(rd)) = (bus_to_red[line.from_node], bus_to_red[line.to_node]) {
                b_red.add_at(ro, rd, -b_l)?;
                b_red.add_at(rd, ro, -b_l)?;
            }
        }

        // Factorize B_red (SPD for every connected graph)
        let chol = CholeskyFactorization::factorize(&b_red);
        let lu = match &chol {
            Ok(_) => None,
            Err(_) => Some(LuFactorization::factorize(&b_red)?),
        };

        let mut ptdf = DenseMatrix::zeros(n_lines, n_bus);
        let mut rhs = vec![0.0_f64; n_red];
        let mut y_buf = vec![0.0_f64; n_red];
        let mut delta_red = vec![0.0_f64; n_red];

        for (rn, &bus_n) in red_to_bus.iter().enumerate() {
            rhs[rn] = 1.0;
            match (&chol, &lu) {
                (Ok(c), _) => c.solve_into(&rhs, &mut y_buf, &mut delta_red)?,
                (Err(_), Some(l)) => l.solve_into(&rhs, &mut y_buf, &mut delta_red)?,
                (Err(e), None) => return Err(e.clone()),
            }
            rhs[rn] = 0.0;

            for (l_idx, line) in self.lines.iter().enumerate() {
                let d_o = bus_to_red[line.from_node].map_or(0.0, |r| delta_red[r]);
                let d_d = bus_to_red[line.to_node].map_or(0.0, |r| delta_red[r]);
                let flow = (1.0 / line.reactance) * (d_o - d_d);
                ptdf.set(l_idx, bus_n, flow)?;
            }
        }

        Ok(ptdf)
    }
}

/// Market design formulation for the Cournot-Nash equilibrium.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CournotModel {
    /// Single-node copper-plate multi-unit Cournot-Nash equilibrium (ignores lines).
    SingleNode,
    /// Multi-node POOLCO Cournot with price-taking ISO and spatial arbitrage (Hobbs 2001 Model 2 / Metzler-Hobbs-Pang 2003).
    PoolcoArbitrage,
    /// Multi-node bilateral Cournot without spatial arbitrage (Hobbs 2001 Model 1).
    BilateralNoArbitrage,
    /// Competitive DC-OPF benchmark (sets strategic markup terms to zero for welfare comparison).
    CompetitiveDcOpf,
}

/// Numerical algorithm used to compute the Cournot-Nash equilibrium.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CournotSolverMethod {
    /// Exact Lemke complementary pivoting on the monotone KKT LCP.
    LcpLemke,
    /// Projected Gauss-Seidel / SOR on the KKT LCP.
    ProjectedGaussSeidel,
    /// Damped iterative best-response (water-filling firm QP sweeps; scales to 1,500+ units).
    IterativeBestResponse,
}

/// Configuration for [`CournotSolver`].
#[derive(Debug, Clone, PartialEq)]
pub struct CournotConfig {
    /// Economic market formulation.
    pub model: CournotModel,
    /// Numerical solver algorithm.
    pub method: CournotSolverMethod,
    /// Target infinity-norm natural-map KKT residual (default `1e-11`).
    pub tolerance: f64,
    /// Maximum solver pivots or iterations.
    pub max_iterations: usize,
    /// Damping / relaxation factor `alpha in (0, 1]` for IBR or `omega in (0, 2)` for PGS.
    pub damping: f64,
    /// Optional exogenous constant net fringe supply `Q_exog` (MW) for single-node markets.
    pub exogenous_fringe_mw: f64,
}

impl Default for CournotConfig {
    fn default() -> Self {
        Self {
            model: CournotModel::PoolcoArbitrage,
            method: CournotSolverMethod::LcpLemke,
            tolerance: 1e-11,
            max_iterations: 20_000,
            damping: 0.5,
            exogenous_fringe_mw: 0.0,
        }
    }
}

impl CournotConfig {
    /// Validate numerical solver configuration.
    pub fn validate(&self) -> Result<()> {
        PowermktError::check_finite(self.tolerance, "CournotConfig::tolerance", 0)?;
        PowermktError::check_finite(self.damping, "CournotConfig::damping", 0)?;
        PowermktError::check_finite(
            self.exogenous_fringe_mw,
            "CournotConfig::exogenous_fringe_mw",
            0,
        )?;
        if self.tolerance <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "tolerance",
                value: self.tolerance,
                reason: "KKT convergence tolerance must be strictly positive",
            });
        }
        if self.max_iterations == 0 {
            return Err(PowermktError::InvalidParameter {
                name: "max_iterations",
                value: 0.0,
                reason: "max_iterations must be >= 1",
            });
        }
        if self.damping <= 0.0 || self.damping >= 2.0 {
            return Err(PowermktError::InvalidParameter {
                name: "damping",
                value: self.damping,
                reason: "damping / relaxation parameter must lie in (0, 2)",
            });
        }
        Ok(())
    }
}

/// Equilibrium outcomes at a single electrical bus.
#[derive(Debug, Clone, PartialEq)]
pub struct CournotNodeResult {
    /// Bus identifier.
    pub node_id: usize,
    /// Bus name.
    pub node_name: String,
    /// Locational Marginal Price `P_n` ($/MWh).
    pub price: f64,
    /// Equilibrium demand `D_n` (MW).
    pub demand_mw: f64,
    /// Total local generation `G_n = sum_{i in G_n} q_i` (MW).
    pub generation_mw: f64,
    /// Net injection `y_n = G_n - D_n` (MW).
    pub net_injection_mw: f64,
    /// Nodal congestion adder `omega_n = P_hub - P_n` ($/MWh).
    pub congestion_component: f64,
    /// Gross consumer surplus at this bus ($/h).
    pub consumer_surplus: f64,
}

/// Equilibrium flow and congestion shadow prices on a single transmission line.
#[derive(Debug, Clone, PartialEq)]
pub struct CournotLineResult {
    /// Line identifier.
    pub line_id: String,
    /// Origin bus index.
    pub from_node: usize,
    /// Destination bus index.
    pub to_node: usize,
    /// Equilibrium DC power flow `f_l` (MW; positive from `from_node` to `to_node`).
    pub flow_mw: f64,
    /// Thermal flow limit `F_bar_l` (MW).
    pub flow_limit_mw: f64,
    /// Upper-direction congestion dual `mu_l^+ >= 0` ($/MWh).
    pub dual_upper: f64,
    /// Lower-direction congestion dual `mu_l^- >= 0` ($/MWh).
    pub dual_lower: f64,
    /// Whether the line is thermally congested (`|f_l| >= F_bar_l - tol` or dual > 0).
    pub is_congested: bool,
    /// Merchandising / congestion rent `(mu_l^+ + mu_l^-) * F_bar_l` ($/h).
    pub congestion_rent: f64,
}

/// Equilibrium production, revenue, profit, and market-power screen for a single firm.
#[derive(Debug, Clone, PartialEq)]
pub struct CournotFirmResult {
    /// Firm identifier.
    pub firm_id: usize,
    /// Firm name.
    pub firm_name: String,
    /// Total equilibrium generation `Q_f = sum_{i in U_f} q_i` (MW).
    pub total_quantity_mw: f64,
    /// Output market share `s_f = Q_f / sum_g Q_g`.
    pub output_share: f64,
    /// Forward contract position `q_f^c` (MW).
    pub forward_contract_mw: f64,
    /// Spot market energy revenue `sum_{i in U_f} P_{n(i)} * q_i` ($/h).
    pub revenue: f64,
    /// Total variable production cost `sum_{i in U_f} C_i(q_i)` ($/h).
    pub production_cost: f64,
    /// Short-run operating profit `revenue - production_cost` ($/h).
    pub profit: f64,
    /// Output-weighted marginal cost across dispatched units ($/MWh).
    pub weighted_marginal_cost: f64,
    /// Firm Lerner index `(P_avg_f - MC_avg_f) / P_avg_f` (`None` if `Q_f == 0` or `P <= 0`).
    pub lerner_index: Option<f64>,
}

/// Complete Cournot-Nash (or competitive DC-OPF) equilibrium solution.
#[derive(Debug, Clone, PartialEq)]
pub struct CournotSolution {
    /// Model solved.
    pub model: CournotModel,
    /// Numerical method executed.
    pub method: CournotSolverMethod,
    /// Reference hub price `P_hub` ($/MWh).
    pub hub_price: f64,
    /// Load-weighted average system price ($/MWh).
    pub load_weighted_price: f64,
    /// Total equilibrium generation / demand `Q = sum_i q_i` (MW).
    pub total_quantity_mw: f64,
    /// Total system variable production cost ($/h).
    pub total_production_cost: f64,
    /// Total consumer surplus across all buses ($/h).
    pub total_consumer_surplus: f64,
    /// Total producer surplus (sum of firm profits, $/h).
    pub total_producer_surplus: f64,
    /// Total ISO congestion / merchandising rent ($/h).
    pub total_congestion_rent: f64,
    /// Total social welfare `CS + PS + congestion_rent` ($/h).
    pub total_welfare: f64,
    /// Output-share Herfindahl-Hirschman Index on the `[0, 10_000]` scale.
    pub output_hhi: f64,
    /// Quantity-weighted aggregate Lerner index across all producing firms.
    pub weighted_lerner_index: f64,
    /// Equilibrium generator dispatch vector `q_i` (MW, aligned with `fleet.units`).
    pub unit_quantities_mw: Vec<f64>,
    /// Equilibrium generator capacity shadow prices `lambda_i >= 0` ($/MWh).
    pub unit_capacity_duals: Vec<f64>,
    /// Per-bus prices, demands, and injections.
    pub nodes: Vec<CournotNodeResult>,
    /// Per-line flows and congestion shadow prices.
    pub lines: Vec<CournotLineResult>,
    /// Per-firm equilibrium metrics.
    pub firms: Vec<CournotFirmResult>,
    /// Natural-map KKT complementarity residual `max_k |min(z_k, (Mz + r)_k)|`.
    pub kkt_residual: f64,
    /// Solver pivots or iterations executed.
    pub iterations: usize,
    /// Whether `kkt_residual <= tolerance`.
    pub converged: bool,
}

/// Transmission-constrained Cournot-Nash oligopoly equilibrium solver.
#[derive(Debug, Clone)]
pub struct CournotSolver {
    config: CournotConfig,
}

impl CournotSolver {
    /// Construct a validated [`CournotSolver`].
    pub fn new(config: CournotConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Inspect the active configuration.
    pub fn config(&self) -> &CournotConfig {
        &self.config
    }

    /// Solve for the Cournot-Nash (or competitive DC-OPF) equilibrium on the given fleet and network.
    pub fn solve(&self, fleet: &Fleet, network: &TransmissionNetwork) -> Result<CournotSolution> {
        fleet.validate()?;
        network.validate()?;
        for unit in &fleet.units {
            if unit.node_id >= network.nodes.len() {
                return Err(PowermktError::UnknownReference {
                    entity: "network_node",
                    id: unit.node_id.to_string(),
                });
            }
        }

        match self.config.model {
            CournotModel::SingleNode => self.solve_single_node(fleet, network),
            CournotModel::PoolcoArbitrage => self.solve_poolco_or_dcopf(fleet, network, true),
            CournotModel::CompetitiveDcOpf => self.solve_poolco_or_dcopf(fleet, network, false),
            CournotModel::BilateralNoArbitrage => self.solve_bilateral(fleet, network),
        }
    }

    /// Solve a batch of demand-intercept scaling scenarios across multiple cores via `std::thread::scope`
    /// (`num_threads = 0` uses auto parallelism).
    pub fn solve_demand_scenarios(
        &self,
        fleet: &Fleet,
        base_network: &TransmissionNetwork,
        intercept_multipliers: &[f64],
        num_threads: usize,
    ) -> Result<Vec<CournotSolution>> {
        fleet.validate()?;
        base_network.validate()?;
        for (idx, &mult) in intercept_multipliers.iter().enumerate() {
            PowermktError::check_finite(mult, "intercept_multipliers", idx)?;
            if mult <= 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name: "intercept_multipliers",
                    value: mult,
                    reason: "demand intercept multiplier must be strictly positive",
                });
            }
        }
        if intercept_multipliers.is_empty() {
            return Ok(Vec::new());
        }

        let n_threads = if num_threads == 0 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            num_threads
        }
        .min(intercept_multipliers.len())
        .max(1);

        // Fast path: single-node / line-free IBR batch reuses precomputed firm supply curves
        // and per-thread scratch buffers across every scenario (zero per-scenario rebuilds).
        let use_fast_ibr = self.config.method == CournotSolverMethod::IterativeBestResponse
            && (self.config.model == CournotModel::SingleNode
                || (base_network.lines.is_empty()
                    && matches!(
                        self.config.model,
                        CournotModel::PoolcoArbitrage | CournotModel::CompetitiveDcOpf
                    )));

        if use_fast_ibr {
            let strategic = self.config.model != CournotModel::CompetitiveDcOpf;
            let ctx = PrecomputedIbrContext::build(fleet, strategic);
            let (base_a, base_b) = aggregate_linear_demand(base_network);
            let ptdf = DenseMatrix::zeros(base_network.lines.len(), base_network.nodes.len());
            let zero_mu = vec![0.0_f64; base_network.lines.len()];

            let solve_chunk = |mults: &[f64]| -> Result<Vec<CournotSolution>> {
                let mut net = base_network.clone();
                let mut scratch = IbrScratch::new(fleet.units.len(), fleet.firms.len());
                let mut out = Vec::with_capacity(mults.len());
                for &mult in mults {
                    for (dst, src) in net.nodes.iter_mut().zip(&base_network.nodes) {
                        dst.demand_intercept = src.demand_intercept * mult;
                    }
                    let (q_vec, lambda_vec, residual, iterations) = solve_single_node_ibr_with_ctx(
                        fleet,
                        &ctx,
                        base_a * mult,
                        base_b,
                        &self.config,
                        &mut scratch,
                    );
                    out.push(assemble_poolco_solution(
                        fleet,
                        &net,
                        &ptdf,
                        q_vec,
                        lambda_vec,
                        &zero_mu,
                        &zero_mu,
                        self.config.exogenous_fringe_mw,
                        self.config.model,
                        self.config.method,
                        residual,
                        iterations,
                        self.config.tolerance,
                    )?);
                }
                Ok(out)
            };

            if n_threads <= 1 || intercept_multipliers.len() < 4 {
                return solve_chunk(intercept_multipliers);
            }
            let chunk_size = intercept_multipliers.len().div_ceil(n_threads);
            let mut parts: Vec<Result<Vec<CournotSolution>>> = Vec::with_capacity(n_threads);
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for chunk in intercept_multipliers.chunks(chunk_size) {
                    let f_ref = &solve_chunk;
                    handles.push(s.spawn(move || f_ref(chunk)));
                }
                for h in handles {
                    match h.join() {
                        Ok(res) => parts.push(res),
                        Err(_) => parts.push(Err(PowermktError::InvalidDomain {
                            message: "CournotSolver worker thread panicked unexpectedly"
                                .to_string(),
                        })),
                    }
                }
            });
            let mut all = Vec::with_capacity(intercept_multipliers.len());
            for part in parts {
                all.extend(part?);
            }
            return Ok(all);
        }

        if n_threads <= 1 || intercept_multipliers.len() < 4 {
            let mut net = base_network.clone();
            let mut out = Vec::with_capacity(intercept_multipliers.len());
            for &mult in intercept_multipliers {
                for (dst, src) in net.nodes.iter_mut().zip(&base_network.nodes) {
                    dst.demand_intercept = src.demand_intercept * mult;
                }
                out.push(self.solve(fleet, &net)?);
            }
            return Ok(out);
        }

        let chunk_size = intercept_multipliers.len().div_ceil(n_threads);
        let mut parts: Vec<Result<Vec<CournotSolution>>> = Vec::with_capacity(n_threads);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for chunk in intercept_multipliers.chunks(chunk_size) {
                handles.push(s.spawn(move || {
                    let mut net = base_network.clone();
                    let mut out = Vec::with_capacity(chunk.len());
                    for &mult in chunk {
                        for (dst, src) in net.nodes.iter_mut().zip(&base_network.nodes) {
                            dst.demand_intercept = src.demand_intercept * mult;
                        }
                        out.push(self.solve(fleet, &net)?);
                    }
                    Ok(out)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => parts.push(res),
                    Err(_) => parts.push(Err(PowermktError::InvalidDomain {
                        message: "CournotSolver worker thread panicked unexpectedly".to_string(),
                    })),
                }
            }
        });

        let mut all = Vec::with_capacity(intercept_multipliers.len());
        for part in parts {
            all.extend(part?);
        }
        Ok(all)
    }

    fn solve_single_node(
        &self,
        fleet: &Fleet,
        network: &TransmissionNetwork,
    ) -> Result<CournotSolution> {
        let (a_agg, b_agg) = aggregate_linear_demand(network);
        let g = fleet.units.len();

        let (q_vec, lambda_vec, residual, iterations) = match self.config.method {
            CournotSolverMethod::IterativeBestResponse => {
                solve_single_node_ibr(fleet, a_agg, b_agg, true, &self.config)?
            }
            CournotSolverMethod::LcpLemke | CournotSolverMethod::ProjectedGaussSeidel => {
                let lcp = build_single_node_lcp(
                    fleet,
                    a_agg,
                    b_agg,
                    true,
                    self.config.exogenous_fringe_mw,
                )?;
                let lcp_cfg = LcpConfig {
                    method: match self.config.method {
                        CournotSolverMethod::LcpLemke => LcpMethod::Lemke,
                        CournotSolverMethod::ProjectedGaussSeidel => {
                            LcpMethod::ProjectedGaussSeidel
                        }
                        CournotSolverMethod::IterativeBestResponse => LcpMethod::Lemke,
                    },
                    max_iterations: self.config.max_iterations,
                    tolerance: self.config.tolerance,
                    relaxation: self.config.damping,
                    pivot_tolerance: 1e-13,
                };
                let sol = solve_lcp(&lcp, &lcp_cfg)?;
                (
                    sol.z[..g].to_vec(),
                    sol.z[g..2 * g].to_vec(),
                    sol.residual,
                    sol.iterations,
                )
            }
        };

        let ptdf = DenseMatrix::zeros(network.lines.len(), network.nodes.len());
        let mu_up = vec![0.0; network.lines.len()];
        let mu_dn = vec![0.0; network.lines.len()];

        assemble_poolco_solution(
            fleet,
            network,
            &ptdf,
            q_vec,
            lambda_vec,
            &mu_up,
            &mu_dn,
            self.config.exogenous_fringe_mw,
            self.config.model,
            self.config.method,
            residual,
            iterations,
            self.config.tolerance,
        )
    }

    fn solve_poolco_or_dcopf(
        &self,
        fleet: &Fleet,
        network: &TransmissionNetwork,
        strategic: bool,
    ) -> Result<CournotSolution> {
        let g = fleet.units.len();
        let l_count = network.lines.len();
        let ptdf = network.compute_ptdf()?;

        if l_count == 0 && self.config.method == CournotSolverMethod::IterativeBestResponse {
            let (a_agg, b_agg) = aggregate_linear_demand(network);
            let (q_vec, lambda_vec, residual, iterations) =
                solve_single_node_ibr(fleet, a_agg, b_agg, strategic, &self.config)?;
            return assemble_poolco_solution(
                fleet,
                network,
                &ptdf,
                q_vec,
                lambda_vec,
                &[],
                &[],
                self.config.exogenous_fringe_mw,
                self.config.model,
                self.config.method,
                residual,
                iterations,
                self.config.tolerance,
            );
        }

        let lcp = build_poolco_lcp(
            fleet,
            network,
            &ptdf,
            strategic,
            self.config.exogenous_fringe_mw,
        )?;
        let lcp_method = match self.config.method {
            CournotSolverMethod::LcpLemke => LcpMethod::Lemke,
            CournotSolverMethod::ProjectedGaussSeidel => LcpMethod::ProjectedGaussSeidel,
            CournotSolverMethod::IterativeBestResponse => {
                // Use PGS/extragradient or Lemke fallback on congested multi-node LCP
                if 2 * g + 2 * l_count <= 500 {
                    LcpMethod::Lemke
                } else {
                    LcpMethod::ProjectedGaussSeidel
                }
            }
        };
        let lcp_cfg = LcpConfig {
            method: lcp_method,
            max_iterations: self.config.max_iterations,
            tolerance: self.config.tolerance,
            relaxation: self.config.damping,
            pivot_tolerance: 1e-13,
        };
        let sol = solve_lcp(&lcp, &lcp_cfg)?;

        let q_vec = sol.z[..g].to_vec();
        let lambda_vec = sol.z[g..2 * g].to_vec();
        let mu_up = sol.z[2 * g..2 * g + l_count].to_vec();
        let mu_dn = sol.z[2 * g + l_count..2 * g + 2 * l_count].to_vec();

        assemble_poolco_solution(
            fleet,
            network,
            &ptdf,
            q_vec,
            lambda_vec,
            &mu_up,
            &mu_dn,
            self.config.exogenous_fringe_mw,
            self.config.model,
            self.config.method,
            sol.residual,
            sol.iterations,
            self.config.tolerance,
        )
    }

    fn solve_bilateral(
        &self,
        fleet: &Fleet,
        network: &TransmissionNetwork,
    ) -> Result<CournotSolution> {
        let n_firms = fleet.firms.len();
        let n_bus = network.nodes.len();
        let g = fleet.units.len();
        let l_count = network.lines.len();
        let ptdf = network.compute_ptdf()?;

        // Variable block offsets:
        // s_{f,n}: [0 .. F*N]
        // q_i:     [F*N .. F*N + G]
        // lam_i:   [F*N + G .. F*N + 2G]
        // th_f^+:  [F*N + 2G .. F*N + 2G + F]
        // th_f^-:  [F*N + 2G + F .. F*N + 2G + 2F]
        // mu_l^+:  [F*N + 2G + 2F .. F*N + 2G + 2F + L]
        // mu_l^-:  [F*N + 2G + 2F + L .. F*N + 2G + 2F + 2L]
        let off_s = 0;
        let off_q = n_firms * n_bus;
        let off_lam = off_q + g;
        let off_thp = off_lam + g;
        let off_thm = off_thp + n_firms;
        let off_mup = off_thm + n_firms;
        let off_mum = off_mup + l_count;
        let dim = off_mum + l_count;

        let mut m = DenseMatrix::zeros(dim, dim);
        let mut r = vec![0.0_f64; dim];

        // Demand-weight forward contract allocation across buses
        let total_dem_weight: f64 = network
            .nodes
            .iter()
            .map(|nd| nd.demand_intercept / nd.demand_slope)
            .sum();

        // 1. Sales rows s_{f,n}
        for (f, firm) in fleet.firms.iter().enumerate() {
            let is_strat = firm.is_strategic;
            for (n, node) in network.nodes.iter().enumerate() {
                let row = off_s + f * n_bus + n;
                let bn = node.demand_slope;
                let an = node.demand_intercept;
                for g_firm in 0..n_firms {
                    let col = off_s + g_firm * n_bus + n;
                    let coeff = if g_firm == f && is_strat {
                        2.0 * bn
                    } else {
                        bn
                    };
                    m.set(row, col, coeff)?;
                }
                // + theta_f^+ - theta_f^-
                m.set(row, off_thp + f, 1.0)?;
                m.set(row, off_thm + f, -1.0)?;
                // - omega_n = - sum_l H_{l,n} (mu_l^+ - mu_l^-)
                for l in 0..l_count {
                    let h_ln = ptdf.get(l, n)?;
                    if h_ln != 0.0 {
                        m.set(row, off_mup + l, -h_ln)?;
                        m.set(row, off_mum + l, h_ln)?;
                    }
                }
                let q_fn_c = if is_strat && total_dem_weight > 0.0 {
                    firm.forward_contract_mw * ((an / bn) / total_dem_weight)
                } else {
                    0.0
                };
                r[row] = -an - bn * q_fn_c;
            }
        }

        // 2. Generation rows q_i and capacity rows lam_i
        for (i, unit) in fleet.units.iter().enumerate() {
            let row_q = off_q + i;
            let row_l = off_lam + i;
            let f = unit.firm_id;
            let ni = unit.node_id;

            m.set(row_q, row_q, unit.marginal_cost_slope)?;
            m.set(row_q, row_l, 1.0)?;
            m.set(row_q, off_thp + f, -1.0)?;
            m.set(row_q, off_thm + f, 1.0)?;
            for l in 0..l_count {
                let h_lni = ptdf.get(l, ni)?;
                if h_lni != 0.0 {
                    m.set(row_q, off_mup + l, h_lni)?;
                    m.set(row_q, off_mum + l, -h_lni)?;
                }
            }
            r[row_q] = unit.marginal_cost_intercept();

            // Capacity row: K_i - q_i >= 0
            m.set(row_l, row_q, -1.0)?;
            r[row_l] = unit.capacity_mw;
        }

        // 3. Firm energy balance rows theta_f^+ and theta_f^-
        for f in 0..n_firms {
            let rp = off_thp + f;
            let rm = off_thm + f;
            for (i, unit) in fleet.units.iter().enumerate() {
                if unit.firm_id == f {
                    m.set(rp, off_q + i, 1.0)?;
                    m.set(rm, off_q + i, -1.0)?;
                }
            }
            for n in 0..n_bus {
                let col_s = off_s + f * n_bus + n;
                m.set(rp, col_s, -1.0)?;
                m.set(rm, col_s, 1.0)?;
            }
        }

        // 4. Transmission limit rows mu_l^+ and mu_l^-
        for (l, line) in network.lines.iter().enumerate() {
            let rp = off_mup + l;
            let rm = off_mum + l;
            for (i, unit) in fleet.units.iter().enumerate() {
                let h_lni = ptdf.get(l, unit.node_id)?;
                if h_lni != 0.0 {
                    m.add_at(rp, off_q + i, -h_lni)?;
                    m.add_at(rm, off_q + i, h_lni)?;
                }
            }
            for f in 0..n_firms {
                for n in 0..n_bus {
                    let h_ln = ptdf.get(l, n)?;
                    if h_ln != 0.0 {
                        let col_s = off_s + f * n_bus + n;
                        m.add_at(rp, col_s, h_ln)?;
                        m.add_at(rm, col_s, -h_ln)?;
                    }
                }
            }
            r[rp] = line.flow_limit_mw;
            r[rm] = line.flow_limit_mw;
        }

        let lcp = LcpProblem { m, q: r };
        let lcp_method = match self.config.method {
            CournotSolverMethod::LcpLemke => LcpMethod::Lemke,
            CournotSolverMethod::ProjectedGaussSeidel => LcpMethod::ProjectedGaussSeidel,
            CournotSolverMethod::IterativeBestResponse => {
                if dim <= 500 {
                    LcpMethod::Lemke
                } else {
                    LcpMethod::ProjectedGaussSeidel
                }
            }
        };
        let lcp_cfg = LcpConfig {
            method: lcp_method,
            max_iterations: self.config.max_iterations,
            tolerance: self.config.tolerance,
            relaxation: self.config.damping,
            pivot_tolerance: 1e-13,
        };
        let sol = solve_lcp(&lcp, &lcp_cfg)?;

        let s_vec = &sol.z[off_s..off_q];
        let q_vec = sol.z[off_q..off_lam].to_vec();
        let lam_vec = sol.z[off_lam..off_thp].to_vec();
        let mu_up = &sol.z[off_mup..off_mum];
        let mu_dn = &sol.z[off_mum..dim];

        // Compute nodal congestion prices omega_n = sum_l H_{l,n} (mu_l^+ - mu_l^-)
        let mut omega = vec![0.0_f64; n_bus];
        for (n, omega_n) in omega.iter_mut().enumerate() {
            let mut acc = CompensatedSum::new();
            for l in 0..l_count {
                acc.add(ptdf.get(l, n)? * (mu_up[l] - mu_dn[l]));
            }
            *omega_n = acc.total();
        }

        let mut node_results = Vec::with_capacity(n_bus);
        let mut net_inj = vec![0.0_f64; n_bus];
        let mut total_cs = CompensatedSum::new();
        let mut total_q_acc = CompensatedSum::new();
        let mut lw_price_num = CompensatedSum::new();

        let mut node_gen = vec![0.0_f64; n_bus];
        for (u, &qi) in fleet.units.iter().zip(&q_vec) {
            node_gen[u.node_id] += qi;
        }

        for (n, &g_n) in node_gen.iter().enumerate() {
            let mut d_n = 0.0;
            for f in 0..n_firms {
                d_n += s_vec[f * n_bus + n];
            }
            let p_n = network.nodes[n].demand_intercept - network.nodes[n].demand_slope * d_n;
            let cs_n = 0.5 * network.nodes[n].demand_slope * d_n * d_n;
            net_inj[n] = g_n - d_n;
            total_cs.add(cs_n);
            total_q_acc.add(d_n);
            lw_price_num.add(p_n * d_n);
            node_results.push(CournotNodeResult {
                node_id: n,
                node_name: network.nodes[n].name.clone(),
                price: p_n,
                demand_mw: d_n,
                generation_mw: g_n,
                net_injection_mw: g_n - d_n,
                congestion_component: omega[n],
                consumer_surplus: cs_n,
            });
        }

        let hub_price = node_results
            .get(network.slack_node)
            .map(|nr| nr.price)
            .unwrap_or(0.0);

        let ptdf_slice = ptdf.as_slice();
        let mut line_results = Vec::with_capacity(l_count);
        let mut total_cong_rent = CompensatedSum::new();
        for (l, line) in network.lines.iter().enumerate() {
            let f_mw = dot_unrolled_4(&ptdf_slice[l * n_bus..(l + 1) * n_bus], &net_inj);
            let lim = line.flow_limit_mw;
            let rent = (mu_up[l] + mu_dn[l]) * lim;
            total_cong_rent.add(rent);
            let is_congested = f_mw.abs() >= lim - 1e-6 || mu_up[l] > 1e-9 || mu_dn[l] > 1e-9;
            line_results.push(CournotLineResult {
                line_id: line.id.clone(),
                from_node: line.from_node,
                to_node: line.to_node,
                flow_mw: f_mw,
                flow_limit_mw: lim,
                dual_upper: mu_up[l],
                dual_lower: mu_dn[l],
                is_congested,
                congestion_rent: rent,
            });
        }

        let total_q = total_q_acc.total();
        let mut firm_q = vec![0.0_f64; n_firms];
        let mut firm_cost = vec![0.0_f64; n_firms];
        let mut firm_mcq = vec![0.0_f64; n_firms];
        let mut firm_wgen = vec![0.0_f64; n_firms];
        for (u, &qi) in fleet.units.iter().zip(&q_vec) {
            let f = u.firm_id;
            firm_q[f] += qi;
            firm_cost[f] += u.total_cost(qi);
            firm_mcq[f] += u.marginal_cost_at(qi) * qi;
            firm_wgen[f] += omega[u.node_id] * qi;
        }

        let mut firm_results = Vec::with_capacity(n_firms);
        let mut total_cost = CompensatedSum::new();
        let mut total_ps = CompensatedSum::new();
        let mut hhi_norm = CompensatedSum::new();
        let mut weighted_lerner = CompensatedSum::new();

        for f in 0..n_firms {
            let q_f = firm_q[f];
            let cost_f = firm_cost[f];
            let mc_q_f = firm_mcq[f];
            let wheeling_gen = firm_wgen[f];
            let mut rev_f = 0.0;
            let mut wheeling_sales = 0.0;
            let s_row = &s_vec[f * n_bus..(f + 1) * n_bus];
            for (n, &s_fn) in s_row.iter().enumerate() {
                rev_f += node_results[n].price * s_fn;
                wheeling_sales += omega[n] * s_fn;
            }
            let net_rev = rev_f + wheeling_sales - wheeling_gen;
            let profit_f = net_rev - cost_f;
            let share_f = if total_q > 0.0 { q_f / total_q } else { 0.0 };
            let wmc = if q_f > 1e-12 { mc_q_f / q_f } else { 0.0 };
            let avg_p = if q_f > 1e-12 { net_rev / q_f } else { 0.0 };
            let lerner = if q_f > 1e-12 && avg_p > 0.0 {
                let l_val = (avg_p - wmc) / avg_p;
                weighted_lerner.add(share_f * l_val);
                Some(l_val)
            } else {
                None
            };
            total_cost.add(cost_f);
            total_ps.add(profit_f);
            hhi_norm.add(share_f * share_f);

            firm_results.push(CournotFirmResult {
                firm_id: fleet.firms[f].id,
                firm_name: fleet.firms[f].name.clone(),
                total_quantity_mw: q_f,
                output_share: share_f,
                forward_contract_mw: fleet.firms[f].forward_contract_mw,
                revenue: net_rev,
                production_cost: cost_f,
                profit: profit_f,
                weighted_marginal_cost: wmc,
                lerner_index: lerner,
            });
        }

        let cs_tot = total_cs.total();
        let ps_tot = total_ps.total();
        let cong_tot = total_cong_rent.total();
        let lw_price = if total_q > 0.0 {
            lw_price_num.total() / total_q
        } else {
            hub_price
        };

        Ok(CournotSolution {
            model: self.config.model,
            method: self.config.method,
            hub_price,
            load_weighted_price: lw_price,
            total_quantity_mw: total_q,
            total_production_cost: total_cost.total(),
            total_consumer_surplus: cs_tot,
            total_producer_surplus: ps_tot,
            total_congestion_rent: cong_tot,
            total_welfare: cs_tot + ps_tot + cong_tot,
            output_hhi: 10_000.0 * hhi_norm.total(),
            weighted_lerner_index: weighted_lerner.total(),
            unit_quantities_mw: q_vec,
            unit_capacity_duals: lam_vec,
            nodes: node_results,
            lines: line_results,
            firms: firm_results,
            kkt_residual: sol.residual,
            iterations: sol.iterations,
            converged: sol.residual <= self.config.tolerance,
        })
    }
}

fn aggregate_linear_demand(network: &TransmissionNetwork) -> (f64, f64) {
    let mut inv_b_sum = 0.0;
    let mut a_over_b_sum = 0.0;
    for node in &network.nodes {
        let inv_b = 1.0 / node.demand_slope;
        inv_b_sum += inv_b;
        a_over_b_sum += node.demand_intercept * inv_b;
    }
    let b_agg = 1.0 / inv_b_sum;
    let a_agg = b_agg * a_over_b_sum;
    (a_agg, b_agg)
}

fn is_unit_strategic(fleet: &Fleet, unit_idx: usize, model_strategic: bool) -> bool {
    if !model_strategic {
        return false;
    }
    let u = &fleet.units[unit_idx];
    !u.is_must_take && fleet.firms[u.firm_id].is_strategic
}

fn build_single_node_lcp(
    fleet: &Fleet,
    a: f64,
    b: f64,
    model_strategic: bool,
    q_exog: f64,
) -> Result<LcpProblem> {
    let g = fleet.units.len();
    let dim = 2 * g;
    let mut m = DenseMatrix::zeros(dim, dim);
    let m_buf = m.as_mut_slice();
    let mut r = vec![0.0_f64; dim];
    let strat_flags: Vec<bool> = (0..g)
        .map(|i| is_unit_strategic(fleet, i, model_strategic))
        .collect();

    for i in 0..g {
        let u_i = &fleet.units[i];
        let strat_i = strat_flags[i];
        let row_off = i * dim;
        m_buf[row_off..row_off + g].fill(b);
        if strat_i {
            let fid = u_i.firm_id;
            for (j, u_j) in fleet.units.iter().enumerate() {
                if u_j.firm_id == fid && strat_flags[j] {
                    m_buf[row_off + j] += b;
                }
            }
        }
        m_buf[row_off + i] += u_i.marginal_cost_slope;
        m_buf[row_off + g + i] = 1.0;
        m_buf[(g + i) * dim + i] = -1.0;

        let q_fc = if strat_i {
            fleet.firms[u_i.firm_id].forward_contract_mw
        } else {
            0.0
        };
        r[i] = u_i.marginal_cost_intercept() - a + b * q_exog - b * q_fc;
        r[g + i] = u_i.capacity_mw;
    }

    Ok(LcpProblem { m, q: r })
}

fn build_poolco_lcp(
    fleet: &Fleet,
    network: &TransmissionNetwork,
    ptdf: &DenseMatrix,
    model_strategic: bool,
    q_exog: f64,
) -> Result<LcpProblem> {
    let g = fleet.units.len();
    let l_count = network.lines.len();
    let n_bus = network.nodes.len();

    let (a_bar, b_agg) = aggregate_linear_demand(network);

    let ptdf_slice = ptdf.as_slice();
    let mut h_tilde = DenseMatrix::zeros(l_count, n_bus);
    let ht_slice = h_tilde.as_mut_slice();
    let mut d0 = vec![0.0_f64; l_count];

    for (l, d0_slot) in d0.iter_mut().enumerate() {
        let mut h_bar_l = 0.0;
        for (n, node) in network.nodes.iter().enumerate() {
            h_bar_l += ptdf_slice[l * n_bus + n] / node.demand_slope;
        }
        h_bar_l *= b_agg;

        let mut d0_l = CompensatedSum::new();
        for (n, node) in network.nodes.iter().enumerate() {
            let ht = ptdf_slice[l * n_bus + n] - h_bar_l;
            ht_slice[l * n_bus + n] = ht;
            d0_l.add(ht * (node.demand_intercept / node.demand_slope));
        }
        // Account for slack-bus exogenous net injection `-h_bar_l * q_exog` in DC line flow.
        d0_l.add(h_bar_l * q_exog);
        *d0_slot = d0_l.total();
    }

    // Sigma = H_tilde D_b^{-1} H_tilde^T
    let mut sigma = vec![0.0_f64; l_count * l_count];
    for l1 in 0..l_count {
        for l2 in l1..l_count {
            let mut acc = CompensatedSum::new();
            for (n, node) in network.nodes.iter().enumerate() {
                acc.add(ht_slice[l1 * n_bus + n] * ht_slice[l2 * n_bus + n] / node.demand_slope);
            }
            let val = acc.total();
            sigma[l1 * l_count + l2] = val;
            sigma[l2 * l_count + l1] = val;
        }
    }

    let dim = 2 * g + 2 * l_count;
    let mut m = DenseMatrix::zeros(dim, dim);
    let m_buf = m.as_mut_slice();
    let mut r = vec![0.0_f64; dim];

    let off_lam = g;
    let off_mup = 2 * g;
    let off_mum = 2 * g + l_count;
    let strat_flags: Vec<bool> = (0..g)
        .map(|i| is_unit_strategic(fleet, i, model_strategic))
        .collect();

    for i in 0..g {
        let u_i = &fleet.units[i];
        let strat_i = strat_flags[i];
        let row_off = i * dim;
        m_buf[row_off..row_off + g].fill(b_agg);
        if strat_i {
            let fid = u_i.firm_id;
            for (j, u_j) in fleet.units.iter().enumerate() {
                if u_j.firm_id == fid && strat_flags[j] {
                    m_buf[row_off + j] += b_agg;
                }
            }
        }
        m_buf[row_off + i] += u_i.marginal_cost_slope;
        m_buf[row_off + off_lam + i] = 1.0;
        m_buf[(off_lam + i) * dim + i] = -1.0;

        for l in 0..l_count {
            let w_li = ht_slice[l * n_bus + u_i.node_id];
            if w_li != 0.0 {
                m_buf[row_off + off_mup + l] = w_li;
                m_buf[row_off + off_mum + l] = -w_li;
                m_buf[(off_mup + l) * dim + i] = -w_li;
                m_buf[(off_mum + l) * dim + i] = w_li;
            }
        }

        let q_fc = if strat_i {
            fleet.firms[u_i.firm_id].forward_contract_mw
        } else {
            0.0
        };
        r[i] = u_i.marginal_cost_intercept() - a_bar + b_agg * q_exog - b_agg * q_fc;
        r[off_lam + i] = u_i.capacity_mw;
    }

    for l1 in 0..l_count {
        for l2 in 0..l_count {
            let s_val = sigma[l1 * l_count + l2];
            if s_val != 0.0 {
                m_buf[(off_mup + l1) * dim + (off_mup + l2)] = s_val;
                m_buf[(off_mup + l1) * dim + (off_mum + l2)] = -s_val;
                m_buf[(off_mum + l1) * dim + (off_mup + l2)] = -s_val;
                m_buf[(off_mum + l1) * dim + (off_mum + l2)] = s_val;
            }
        }
        let f_lim = network.lines[l1].flow_limit_mw;
        r[off_mup + l1] = f_lim + d0[l1];
        r[off_mum + l1] = f_lim - d0[l1];
    }

    Ok(LcpProblem { m, q: r })
}

/// Precomputed flat Structure-of-Arrays piecewise-linear supply schedule of a single firm or fringe group
/// for zero-allocation O(log |U_f|) water-filling best-response sweeps.
struct PrecomputedFirmCurve {
    unit_indices: Vec<usize>,
    unit_c1: Vec<f64>,
    unit_c2: Vec<f64>,
    unit_inv_c2: Vec<f64>,
    unit_cap: Vec<f64>,
    segs: Vec<(f64, f64, f64, f64)>,
    k_tot: f64,
}

impl PrecomputedFirmCurve {
    fn build(fleet: &Fleet, unit_indices: &[usize]) -> Self {
        let m_u = unit_indices.len();
        let mut unit_c1 = Vec::with_capacity(m_u);
        let mut unit_c2 = Vec::with_capacity(m_u);
        let mut unit_inv_c2 = Vec::with_capacity(m_u);
        let mut unit_cap = Vec::with_capacity(m_u);
        let mut events: Vec<(f64, f64, f64)> = Vec::with_capacity(m_u * 2);
        let mut k_tot = 0.0;

        for &idx in unit_indices {
            let u = &fleet.units[idx];
            let c1 = u.marginal_cost_intercept();
            let c2 = u.marginal_cost_slope;
            let inv_c2 = if c2 > 0.0 { 1.0 / c2 } else { 0.0 };
            unit_c1.push(c1);
            unit_c2.push(c2);
            unit_inv_c2.push(inv_c2);
            unit_cap.push(u.capacity_mw);

            if u.capacity_mw <= 0.0 {
                continue;
            }
            k_tot += u.capacity_mw;
            if c2 == 0.0 {
                events.push((c1, u.capacity_mw, 0.0));
            } else {
                events.push((c1, 0.0, inv_c2));
                events.push((c1 + c2 * u.capacity_mw, 0.0, -inv_c2));
            }
        }
        events.sort_by(|x, y| x.0.total_cmp(&y.0));

        let mut segs: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(events.len());
        let mut cur_q = 0.0;
        let mut cur_slope = 0.0;
        let mut prev_p: Option<f64> = None;
        let mut i = 0;
        while i < events.len() {
            let p = events[i].0;
            if let Some(pp) = prev_p {
                cur_q += cur_slope * (p - pp);
            }
            let q_left = cur_q;
            let mut jump = 0.0;
            let mut ds = 0.0;
            while i < events.len() && (events[i].0 - p).abs() <= 1e-13 * (1.0 + p.abs()) {
                jump += events[i].1;
                ds += events[i].2;
                i += 1;
            }
            cur_q = q_left + jump;
            cur_slope = (cur_slope + ds).max(0.0);
            segs.push((p, q_left, cur_q, cur_slope));
            prev_p = Some(p);
        }

        Self {
            unit_indices: unit_indices.to_vec(),
            unit_c1,
            unit_c2,
            unit_inv_c2,
            unit_cap,
            segs,
            k_tot,
        }
    }

    #[inline]
    fn waterfill_and_damp(
        &self,
        a_eff: f64,
        slope_mr: f64,
        alpha: f64,
        one_minus_alpha: f64,
        q: &mut [f64],
    ) -> (f64, f64) {
        if self.segs.is_empty() || a_eff <= 0.0 {
            let mut max_du = 0.0_f64;
            for &u_idx in &self.unit_indices {
                let new_qi = one_minus_alpha * q[u_idx];
                let du = (new_qi - q[u_idx]).abs();
                if du > max_du {
                    max_du = du;
                }
                q[u_idx] = new_qi;
            }
            return (0.0, max_du);
        }

        let inv_slope_mr = 1.0 / slope_mr;
        let mut mu_star = a_eff;
        let mut q_star = 0.0;
        let mut found = false;

        // Binary search starting segment when firm portfolio has many steps
        let start_seg = if self.segs.len() > 16 {
            self.segs
                .partition_point(|&(p_k, _, q_right, _)| (a_eff - p_k) * inv_slope_mr > q_right)
                .saturating_sub(1)
        } else {
            0
        };

        for s_idx in start_seg..self.segs.len() {
            let (p_k, q_left, q_right, slope_after) = self.segs[s_idx];
            let q_dem = (a_eff - p_k) * inv_slope_mr;
            if q_dem <= q_left {
                q_star = q_left;
                mu_star = a_eff - slope_mr * q_star;
                found = true;
                break;
            }
            if q_dem <= q_right {
                mu_star = p_k;
                q_star = q_dem.max(0.0);
                found = true;
                break;
            }
            if s_idx + 1 < self.segs.len() {
                let (p_next, q_next_left, _, _) = self.segs[s_idx + 1];
                let q_dem_next = (a_eff - p_next) * inv_slope_mr;
                if q_dem_next < q_next_left {
                    let denom = slope_after + inv_slope_mr;
                    mu_star = (a_eff * inv_slope_mr + slope_after * p_k - q_right) / denom;
                    q_star = q_right + slope_after * (mu_star - p_k);
                    found = true;
                    break;
                }
            }
        }

        if !found {
            q_star = self.k_tot;
            mu_star = a_eff - slope_mr * q_star;
        }

        let tol = 1e-12 * (1.0 + mu_star.abs());
        let mut allocated = 0.0;
        let mut has_ties = false;
        let mut max_du = 0.0_f64;

        for (local_i, &u_idx) in self.unit_indices.iter().enumerate() {
            let c1 = self.unit_c1[local_i];
            let c2 = self.unit_c2[local_i];
            let cap = self.unit_cap[local_i];
            if c2 > 0.0 {
                let br_q = if mu_star > c1 {
                    ((mu_star - c1) * self.unit_inv_c2[local_i]).min(cap)
                } else {
                    0.0
                };
                allocated += br_q;
                let new_qi = one_minus_alpha * q[u_idx] + alpha * br_q;
                let du = (new_qi - q[u_idx]).abs();
                if du > max_du {
                    max_du = du;
                }
                q[u_idx] = new_qi;
            } else if mu_star > c1 + tol {
                allocated += cap;
                let new_qi = one_minus_alpha * q[u_idx] + alpha * cap;
                let du = (new_qi - q[u_idx]).abs();
                if du > max_du {
                    max_du = du;
                }
                q[u_idx] = new_qi;
            } else if (mu_star - c1).abs() <= tol {
                has_ties = true;
            } else {
                let new_qi = one_minus_alpha * q[u_idx];
                let du = (new_qi - q[u_idx]).abs();
                if du > max_du {
                    max_du = du;
                }
                q[u_idx] = new_qi;
            }
        }

        if has_ties {
            let mut rem = (q_star - allocated).max(0.0);
            for (local_i, &u_idx) in self.unit_indices.iter().enumerate() {
                if self.unit_c2[local_i] == 0.0 && (mu_star - self.unit_c1[local_i]).abs() <= tol {
                    let br_q = if rem > 0.0 {
                        let d = rem.min(self.unit_cap[local_i]);
                        rem -= d;
                        d
                    } else {
                        0.0
                    };
                    let new_qi = one_minus_alpha * q[u_idx] + alpha * br_q;
                    let du = (new_qi - q[u_idx]).abs();
                    if du > max_du {
                        max_du = du;
                    }
                    q[u_idx] = new_qi;
                }
            }
        }

        (q_star, max_du)
    }
}

/// Precomputed firm-level piecewise-linear curves and strategic flags reusable across demand scenarios.
struct PrecomputedIbrContext {
    firm_curves: Vec<PrecomputedFirmCurve>,
    fringe_curve: PrecomputedFirmCurve,
    strat_flags: Vec<bool>,
}

impl PrecomputedIbrContext {
    fn build(fleet: &Fleet, model_strategic: bool) -> Self {
        let g = fleet.units.len();
        let n_firms = fleet.firms.len();
        let strat_flags: Vec<bool> = (0..g)
            .map(|i| is_unit_strategic(fleet, i, model_strategic))
            .collect();

        // Build flat CSR firm-to-strategic-unit grouping (zero Vec<Vec<usize>>)
        let mut firm_counts = vec![0usize; n_firms];
        let mut fringe_count = 0usize;
        for i in 0..g {
            if strat_flags[i] {
                firm_counts[fleet.units[i].firm_id] += 1;
            } else {
                fringe_count += 1;
            }
        }
        let mut firm_offsets = vec![0usize; n_firms + 1];
        for f in 0..n_firms {
            firm_offsets[f + 1] = firm_offsets[f] + firm_counts[f];
        }
        let mut firm_cursor = firm_offsets[..n_firms].to_vec();
        let mut firm_units_flat = vec![0usize; firm_offsets[n_firms]];
        let mut fringe_units = Vec::with_capacity(fringe_count);
        for i in 0..g {
            if strat_flags[i] {
                let f = fleet.units[i].firm_id;
                firm_units_flat[firm_cursor[f]] = i;
                firm_cursor[f] += 1;
            } else {
                fringe_units.push(i);
            }
        }

        let firm_curves: Vec<PrecomputedFirmCurve> = (0..n_firms)
            .map(|f| {
                PrecomputedFirmCurve::build(
                    fleet,
                    &firm_units_flat[firm_offsets[f]..firm_offsets[f + 1]],
                )
            })
            .collect();
        let fringe_curve = PrecomputedFirmCurve::build(fleet, &fringe_units);

        Self {
            firm_curves,
            fringe_curve,
            strat_flags,
        }
    }
}

/// Reusable scratch buffers eliminating per-scenario heap allocations in Cournot IBR loops.
struct IbrScratch {
    q: Vec<f64>,
    firm_q: Vec<f64>,
    firm_q_check: Vec<f64>,
    lambdas: Vec<f64>,
}

impl IbrScratch {
    fn new(g: usize, n_firms: usize) -> Self {
        Self {
            q: vec![0.0_f64; g],
            firm_q: vec![0.0_f64; n_firms],
            firm_q_check: vec![0.0_f64; n_firms],
            lambdas: vec![0.0_f64; g],
        }
    }
}

/// Damped Iterative Best-Response via precomputed exact water-filling over each firm's unit merit order.
/// Uses flat CSR firm-to-unit indexing (zero `Vec<Vec<_>>`) and zero per-sweep heap allocations.
fn solve_single_node_ibr(
    fleet: &Fleet,
    a: f64,
    b: f64,
    model_strategic: bool,
    config: &CournotConfig,
) -> Result<(Vec<f64>, Vec<f64>, f64, usize)> {
    let ctx = PrecomputedIbrContext::build(fleet, model_strategic);
    let mut scratch = IbrScratch::new(fleet.units.len(), fleet.firms.len());
    Ok(solve_single_node_ibr_with_ctx(
        fleet,
        &ctx,
        a,
        b,
        config,
        &mut scratch,
    ))
}

fn solve_single_node_ibr_with_ctx(
    fleet: &Fleet,
    ctx: &PrecomputedIbrContext,
    a: f64,
    b: f64,
    config: &CournotConfig,
    scratch: &mut IbrScratch,
) -> (Vec<f64>, Vec<f64>, f64, usize) {
    let g = fleet.units.len();
    let n_firms = fleet.firms.len();

    scratch.q.fill(0.0);
    scratch.firm_q.fill(0.0);
    let mut fringe_q = 0.0_f64;
    let mut total_q = 0.0_f64;

    let alpha = config.damping.min(1.0);
    let one_minus_alpha = 1.0 - alpha;
    let slope_mr = 2.0 * b;
    let mut stop_tol = config.tolerance * 0.1 * alpha / (1.0 + b * (n_firms as f64).max(1.0));
    let mut iterations = 0usize;

    while iterations < config.max_iterations {
        let mut max_change = 0.0_f64;

        for (f, curve) in ctx.firm_curves.iter().enumerate() {
            if curve.unit_indices.is_empty() {
                continue;
            }
            let q_rival = total_q - scratch.firm_q[f];
            let q_fc = fleet.firms[f].forward_contract_mw;
            let a_eff = a - b * (q_rival + config.exogenous_fringe_mw - q_fc);

            let (q_f_br, max_du) =
                curve.waterfill_and_damp(a_eff, slope_mr, alpha, one_minus_alpha, &mut scratch.q);

            let new_firm_q = one_minus_alpha * scratch.firm_q[f] + alpha * q_f_br;
            let diff_f = (new_firm_q - scratch.firm_q[f]).abs().max(max_du);
            if diff_f > max_change {
                max_change = diff_f;
            }
            total_q += new_firm_q - scratch.firm_q[f];
            scratch.firm_q[f] = new_firm_q;
        }

        if !ctx.fringe_curve.unit_indices.is_empty() {
            let q_rival = total_q - fringe_q;
            let a_eff = a - b * (q_rival + config.exogenous_fringe_mw);
            let (q_fr_br, max_du) = ctx.fringe_curve.waterfill_and_damp(
                a_eff,
                b,
                alpha,
                one_minus_alpha,
                &mut scratch.q,
            );
            let new_fr_q = one_minus_alpha * fringe_q + alpha * q_fr_br;
            let diff = (new_fr_q - fringe_q).abs().max(max_du);
            if diff > max_change {
                max_change = diff;
            }
            total_q += new_fr_q - fringe_q;
            fringe_q = new_fr_q;
        }

        iterations += 1;
        if max_change <= stop_tol {
            // Verify exact natural-map KKT residual before declaring convergence.
            let q_tot_chk = compensated_sum_unrolled_4(&scratch.q);
            scratch.firm_q_check.fill(0.0);
            for (i, &qi) in scratch.q.iter().enumerate() {
                if ctx.strat_flags[i] {
                    scratch.firm_q_check[fleet.units[i].firm_id] += qi;
                }
            }
            let p_chk = a - b * (q_tot_chk + config.exogenous_fringe_mw);
            let mut kkt_chk = 0.0_f64;
            for (i, u) in fleet.units.iter().enumerate() {
                let mr_i = if ctx.strat_flags[i] {
                    p_chk
                        - b * (scratch.firm_q_check[u.firm_id]
                            - fleet.firms[u.firm_id].forward_contract_mw)
                } else {
                    p_chk
                };
                let mc_i = u.marginal_cost_at(scratch.q[i]);
                let lam_i = (mr_i - mc_i).max(0.0);
                let r1 = scratch.q[i].min(mc_i + lam_i - mr_i).abs();
                let r2 = lam_i.min(u.capacity_mw - scratch.q[i]).abs();
                kkt_chk = kkt_chk.max(r1).max(r2);
            }
            if kkt_chk <= config.tolerance {
                break;
            }
            stop_tol *= 0.25;
        }
    }

    let q_tot = compensated_sum_unrolled_4(&scratch.q);
    scratch.firm_q_check.fill(0.0);
    for (i, &qi) in scratch.q.iter().enumerate() {
        if ctx.strat_flags[i] {
            scratch.firm_q_check[fleet.units[i].firm_id] += qi;
        }
    }
    let p_clear = a - b * (q_tot + config.exogenous_fringe_mw);

    scratch.lambdas.resize(g, 0.0);
    let mut max_kkt = 0.0_f64;
    for (i, u) in fleet.units.iter().enumerate() {
        let mr_i = if ctx.strat_flags[i] {
            p_clear
                - b * (scratch.firm_q_check[u.firm_id] - fleet.firms[u.firm_id].forward_contract_mw)
        } else {
            p_clear
        };
        let mc_i = u.marginal_cost_at(scratch.q[i]);
        let lam_i = (mr_i - mc_i).max(0.0);
        scratch.lambdas[i] = lam_i;

        let w_qi = mc_i + lam_i - mr_i;
        let w_li = u.capacity_mw - scratch.q[i];
        let r1 = scratch.q[i].min(w_qi).abs();
        let r2 = lam_i.min(w_li).abs();
        if r1 > max_kkt {
            max_kkt = r1;
        }
        if r2 > max_kkt {
            max_kkt = r2;
        }
    }

    (
        scratch.q.clone(),
        scratch.lambdas.clone(),
        max_kkt,
        iterations,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_poolco_solution(
    fleet: &Fleet,
    network: &TransmissionNetwork,
    ptdf: &DenseMatrix,
    q_vec: Vec<f64>,
    lambda_vec: Vec<f64>,
    mu_up: &[f64],
    mu_dn: &[f64],
    q_exog: f64,
    model: CournotModel,
    method: CournotSolverMethod,
    kkt_residual: f64,
    iterations: usize,
    tolerance: f64,
) -> Result<CournotSolution> {
    let n_bus = network.nodes.len();
    let l_count = network.lines.len();
    let n_firms = fleet.firms.len();

    let (_, b_agg) = aggregate_linear_demand(network);
    let total_gen = compensated_sum_unrolled_4(&q_vec);

    let ptdf_slice = ptdf.as_slice();
    let mut omega = vec![0.0_f64; n_bus];
    for (n, omega_n) in omega.iter_mut().enumerate() {
        let mut acc = CompensatedSum::new();
        for l in 0..l_count {
            acc.add(ptdf_slice[l * n_bus + n] * (mu_up[l] - mu_dn[l]));
        }
        *omega_n = acc.total();
    }

    let mut sum_a_plus_omega_over_b = CompensatedSum::new();
    for n in 0..n_bus {
        sum_a_plus_omega_over_b
            .add((network.nodes[n].demand_intercept + omega[n]) / network.nodes[n].demand_slope);
    }
    let hub_price = b_agg * (sum_a_plus_omega_over_b.total() - (total_gen + q_exog));

    let mut node_gen = vec![0.0_f64; n_bus];
    for (u, &qi) in fleet.units.iter().zip(&q_vec) {
        node_gen[u.node_id] += qi;
    }

    let mut node_results = Vec::with_capacity(n_bus);
    let mut net_inj = vec![0.0_f64; n_bus];
    let mut total_cs = CompensatedSum::new();
    let mut lw_price_num = CompensatedSum::new();
    let mut total_demand = CompensatedSum::new();

    for (n, &g_n) in node_gen.iter().enumerate() {
        let p_n = hub_price - omega[n];
        let d_n = (network.nodes[n].demand_intercept - p_n) / network.nodes[n].demand_slope;
        let cs_n = 0.5 * network.nodes[n].demand_slope * d_n * d_n;
        net_inj[n] = g_n - d_n;
        total_cs.add(cs_n);
        total_demand.add(d_n);
        lw_price_num.add(p_n * d_n);
        node_results.push(CournotNodeResult {
            node_id: n,
            node_name: network.nodes[n].name.clone(),
            price: p_n,
            demand_mw: d_n,
            generation_mw: g_n,
            net_injection_mw: g_n - d_n,
            congestion_component: omega[n],
            consumer_surplus: cs_n,
        });
    }

    let mut line_results = Vec::with_capacity(l_count);
    let mut total_cong_rent = CompensatedSum::new();
    for (l, line) in network.lines.iter().enumerate() {
        let f_mw = dot_unrolled_4(&ptdf_slice[l * n_bus..(l + 1) * n_bus], &net_inj);
        let lim = line.flow_limit_mw;
        let du = mu_up.get(l).copied().unwrap_or(0.0);
        let dl = mu_dn.get(l).copied().unwrap_or(0.0);
        let rent = (du + dl) * lim;
        total_cong_rent.add(rent);
        let is_congested = f_mw.abs() >= lim - 1e-6 || du > 1e-9 || dl > 1e-9;
        line_results.push(CournotLineResult {
            line_id: line.id.clone(),
            from_node: line.from_node,
            to_node: line.to_node,
            flow_mw: f_mw,
            flow_limit_mw: lim,
            dual_upper: du,
            dual_lower: dl,
            is_congested,
            congestion_rent: rent,
        });
    }

    let mut firm_q = vec![0.0_f64; n_firms];
    let mut firm_rev = vec![0.0_f64; n_firms];
    let mut firm_cost = vec![0.0_f64; n_firms];
    let mut firm_mcq = vec![0.0_f64; n_firms];
    for (u, &qi) in fleet.units.iter().zip(&q_vec) {
        let f = u.firm_id;
        firm_q[f] += qi;
        firm_rev[f] += node_results[u.node_id].price * qi;
        firm_cost[f] += u.total_cost(qi);
        firm_mcq[f] += u.marginal_cost_at(qi) * qi;
    }

    let mut firm_results = Vec::with_capacity(n_firms);
    let mut total_cost = CompensatedSum::new();
    let mut total_ps = CompensatedSum::new();
    let mut hhi_norm = CompensatedSum::new();
    let mut weighted_lerner = CompensatedSum::new();

    for f in 0..n_firms {
        let q_f = firm_q[f];
        let rev_f = firm_rev[f];
        let cost_f = firm_cost[f];
        let mc_q_f = firm_mcq[f];
        let profit_f = rev_f - cost_f;
        let share_f = if total_gen > 0.0 {
            q_f / total_gen
        } else {
            0.0
        };
        let wmc = if q_f > 1e-12 { mc_q_f / q_f } else { 0.0 };
        let avg_p = if q_f > 1e-12 { rev_f / q_f } else { 0.0 };
        let lerner = if q_f > 1e-12 && avg_p > 0.0 {
            let l_val = (avg_p - wmc) / avg_p;
            weighted_lerner.add(share_f * l_val);
            Some(l_val)
        } else {
            None
        };
        total_cost.add(cost_f);
        total_ps.add(profit_f);
        hhi_norm.add(share_f * share_f);

        firm_results.push(CournotFirmResult {
            firm_id: fleet.firms[f].id,
            firm_name: fleet.firms[f].name.clone(),
            total_quantity_mw: q_f,
            output_share: share_f,
            forward_contract_mw: fleet.firms[f].forward_contract_mw,
            revenue: rev_f,
            production_cost: cost_f,
            profit: profit_f,
            weighted_marginal_cost: wmc,
            lerner_index: lerner,
        });
    }

    let tot_d = total_demand.total();
    let lw_price = if tot_d.abs() > 1e-12 {
        lw_price_num.total() / tot_d
    } else {
        hub_price
    };
    let cs_tot = total_cs.total();
    let ps_tot = total_ps.total();
    let cong_tot = total_cong_rent.total();

    Ok(CournotSolution {
        model,
        method,
        hub_price,
        load_weighted_price: lw_price,
        total_quantity_mw: total_gen,
        total_production_cost: total_cost.total(),
        total_consumer_surplus: cs_tot,
        total_producer_surplus: ps_tot,
        total_congestion_rent: cong_tot,
        total_welfare: cs_tot + ps_tot + cong_tot,
        output_hhi: 10_000.0 * hhi_norm.total(),
        weighted_lerner_index: weighted_lerner.total(),
        unit_quantities_mw: q_vec,
        unit_capacity_duals: lambda_vec,
        nodes: node_results,
        lines: line_results,
        firms: firm_results,
        kkt_residual,
        iterations,
        converged: kkt_residual <= tolerance,
    })
}
