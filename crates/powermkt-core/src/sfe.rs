//! Klemperer & Meyer (1989, Econometrica) and Green & Newbery (1992, JPE)
//! asymmetric Supply Function Equilibrium (SFE) ODE solver.
//!
//! Solves both:
//! 1. The exact closed-form asymmetric linear SFE benchmark (cancellation-free
//!    scalar fixed point for quadratic costs with common intercept), and
//! 2. The general nonlinear asymmetric capacity-constrained coupled SFE ODE
//!    system via adaptive Dormand-Prince RK45(4) with active-set event detection
//!    and monotonicity (SOC) verification.

use std::thread;

use crate::error::{PowermktError, Result};
use crate::linalg::{solve_lcp, sum_unrolled_4, DenseMatrix, LcpConfig, LcpMethod, LcpProblem};

/// Strategic firm specification for the Supply Function Equilibrium model.
#[derive(Debug, Clone, PartialEq)]
pub struct SfeFirmSpec {
    /// Zero-based firm identifier.
    pub id: usize,
    /// Firm display name.
    pub name: String,
    /// Linear marginal cost intercept `c_{1,i} >= 0` ($/MWh).
    pub cost_intercept: f64,
    /// Quadratic cost slope `c_{2,i} >= 0` ($/MWh^2) where `C_i'(q) = c_{1,i} + c_{2,i} * q`.
    pub cost_slope: f64,
    /// Maximum generation capacity `K_i > 0` (MW).
    pub capacity_mw: f64,
    /// Exogenous forward contract commitment `q_i^c >= 0` (MW; Green 1999 / BMS 2008).
    pub forward_contract_mw: f64,
}

impl SfeFirmSpec {
    /// Validate finiteness and domain constraints for this SFE firm.
    pub fn validate(&self, idx: usize) -> Result<()> {
        PowermktError::check_finite(self.cost_intercept, "SfeFirmSpec::cost_intercept", idx)?;
        PowermktError::check_finite(self.cost_slope, "SfeFirmSpec::cost_slope", idx)?;
        PowermktError::check_finite(self.capacity_mw, "SfeFirmSpec::capacity_mw", idx)?;
        PowermktError::check_finite(
            self.forward_contract_mw,
            "SfeFirmSpec::forward_contract_mw",
            idx,
        )?;
        if self.cost_intercept < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "cost_intercept",
                value: self.cost_intercept,
                reason: "cost intercept must be non-negative",
            });
        }
        if self.cost_slope < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "cost_slope",
                value: self.cost_slope,
                reason: "cost slope must be non-negative",
            });
        }
        if self.capacity_mw <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "capacity_mw",
                value: self.capacity_mw,
                reason: "capacity must be strictly positive",
            });
        }
        if self.forward_contract_mw < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "forward_contract_mw",
                value: self.forward_contract_mw,
                reason: "forward contract position must be non-negative",
            });
        }
        Ok(())
    }

    /// Evaluate marginal cost `C_i'(q) = c_{1,i} + c_{2,i} * q`.
    pub fn marginal_cost(&self, q_mw: f64) -> f64 {
        self.cost_intercept + self.cost_slope * q_mw
    }
}

/// Demand and competitive-fringe specification for the SFE model:
/// `D_net(p, theta) = demand_intercept - demand_slope * p - fringe_slope * max(0, p - fringe_intercept) + theta`.
#[derive(Debug, Clone, PartialEq)]
pub struct SfeDemandSpec {
    /// Baseline demand intercept `A > 0` (MW).
    pub demand_intercept: f64,
    /// Negative of demand slope `gamma = -D'(p) > 0` (MW / ($/MWh)).
    pub demand_slope: f64,
    /// Optional competitive fringe linear supply slope `gamma_f >= 0` (MW / ($/MWh)).
    pub fringe_slope: f64,
    /// Competitive fringe entry price `c_f >= 0` ($/MWh).
    pub fringe_intercept: f64,
    /// Lower bound of additive demand shock support `theta_min` (MW).
    pub theta_min: f64,
    /// Upper bound of additive demand shock support `theta_max >= theta_min` (MW).
    pub theta_max: f64,
}

impl SfeDemandSpec {
    /// Validate demand and shock support parameters.
    pub fn validate(&self) -> Result<()> {
        PowermktError::check_finite(self.demand_intercept, "demand_intercept", 0)?;
        PowermktError::check_finite(self.demand_slope, "demand_slope", 0)?;
        PowermktError::check_finite(self.fringe_slope, "fringe_slope", 0)?;
        PowermktError::check_finite(self.fringe_intercept, "fringe_intercept", 0)?;
        PowermktError::check_finite(self.theta_min, "theta_min", 0)?;
        PowermktError::check_finite(self.theta_max, "theta_max", 0)?;
        if self.demand_slope <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "demand_slope",
                value: self.demand_slope,
                reason: "demand slope gamma must be strictly positive",
            });
        }
        if self.fringe_slope < 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "fringe_slope",
                value: self.fringe_slope,
                reason: "fringe supply slope must be non-negative",
            });
        }
        if self.theta_max < self.theta_min {
            return Err(PowermktError::InvalidDomain {
                message: format!(
                    "theta_max ({}) must be >= theta_min ({})",
                    self.theta_max, self.theta_min
                ),
            });
        }
        Ok(())
    }

    /// Effective residual demand slope `gamma_eff(p) = gamma + gamma_f * 1[p > c_f]`.
    pub fn effective_slope(&self, price: f64) -> f64 {
        if self.fringe_slope > 0.0 && price > self.fringe_intercept {
            self.demand_slope + self.fringe_slope
        } else {
            self.demand_slope
        }
    }

    /// Baseline net demand `D_net(p, theta)` (MW).
    pub fn net_demand(&self, price: f64, theta: f64) -> f64 {
        let fringe = if self.fringe_slope > 0.0 && price > self.fringe_intercept {
            self.fringe_slope * (price - self.fringe_intercept)
        } else {
            0.0
        };
        self.demand_intercept - self.demand_slope * price - fringe + theta
    }
}

/// Boundary condition selecting a specific equilibrium from the Klemperer-Meyer continuum.
#[derive(Debug, Clone, PartialEq)]
pub enum SfeBoundaryCondition {
    /// Exact closed-form asymmetric linear SFE (common `c_1`, strictly positive `c_2`, unconstrained).
    LinearAsymmetric {
        /// Minimum price on the output evaluation grid ($/MWh).
        price_min: f64,
        /// Maximum price on the output evaluation grid ($/MWh).
        price_max: f64,
        /// Number of uniformly spaced evaluation points (>= 2).
        num_grid_points: usize,
    },
    /// Highest-markup SFE integrated backward from the static Cournot point at `theta_max` (Green & Newbery 1992).
    BackwardFromCournotMax {
        /// Lower price integration target ($/MWh).
        price_min: f64,
    },
    /// Capacity-constrained SFE integrated backward from `(price_cap, K_1, ..., K_N)`.
    BackwardFromCapacityCap {
        /// Upper price cap where firms reach capacity ($/MWh).
        price_cap: f64,
        /// Lower price integration target ($/MWh).
        price_min: f64,
    },
    /// Direct initial-value trajectory from `(price_start, initial_quantities)` to `price_end`.
    InitialValue {
        /// Starting price ($/MWh).
        price_start: f64,
        /// Ending price ($/MWh; may be `< price_start` for backward integration).
        price_end: f64,
        /// Initial firm quantities `S_i(price_start)` (MW, length `N`).
        initial_quantities: Vec<f64>,
    },
}

/// Configuration for [`SfeSolver`].
#[derive(Debug, Clone, PartialEq)]
pub struct SfeConfig {
    /// Relative tolerance for adaptive Dormand-Prince RK45(4) integration (default `1e-12`).
    pub rtol: f64,
    /// Absolute tolerance for adaptive Dormand-Prince RK45(4) integration (default `1e-12`).
    pub atol: f64,
    /// Initial trial step size in price units ($/MWh).
    pub initial_step: f64,
    /// Minimum allowed step size before reporting step underflow.
    pub min_step: f64,
    /// Maximum allowed step size ($/MWh).
    pub max_step: f64,
    /// Maximum accepted adaptive integration steps.
    pub max_steps: usize,
    /// Minimum price-over-MC margin `p - C_i'(S_i)` before halting at the competitive boundary.
    pub singularity_margin: f64,
    /// Tolerance for second-order condition monotonicity checks (`S_i'(p) >= -monotonicity_tol`).
    pub monotonicity_tol: f64,
}

impl Default for SfeConfig {
    fn default() -> Self {
        Self {
            rtol: 1e-12,
            atol: 1e-12,
            initial_step: 0.25,
            min_step: 1e-12,
            max_step: 5.0,
            max_steps: 50_000,
            singularity_margin: 1e-9,
            monotonicity_tol: 1e-8,
        }
    }
}

impl SfeConfig {
    /// Validate ODE solver tolerances and step bounds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("rtol", self.rtol),
            ("atol", self.atol),
            ("initial_step", self.initial_step),
            ("min_step", self.min_step),
            ("max_step", self.max_step),
            ("singularity_margin", self.singularity_margin),
            ("monotonicity_tol", self.monotonicity_tol),
        ] {
            PowermktError::check_finite(val, name, 0)?;
            if val <= 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name,
                    value: val,
                    reason: "SFE ODE solver parameter must be strictly positive",
                });
            }
        }
        if self.min_step > self.max_step {
            return Err(PowermktError::InvalidDomain {
                message: "min_step must be <= max_step".to_string(),
            });
        }
        if self.max_steps == 0 {
            return Err(PowermktError::InvalidParameter {
                name: "max_steps",
                value: 0.0,
                reason: "max_steps must be >= 1",
            });
        }
        Ok(())
    }
}

/// Reason why an SFE ODE trajectory stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrajectoryTermination {
    /// Reached target end price cleanly.
    ReachedTargetPrice,
    /// Exact analytical linear SFE evaluated on grid.
    ExactLinearBenchmark,
    /// Reached the competitive marginal-cost boundary `p -> C_i'(S_i)`.
    HitCompetitiveBoundary,
    /// Fewer than two firms remained active and the residual monopolist boundary was reached.
    ReducedToMonopolyRegime,
    /// All firm quantities reached zero.
    AllFirmsZeroOutput,
}

/// Single price node along the solved Supply Function Equilibrium trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct SfeGridPoint {
    /// Market clearing price `p` ($/MWh).
    pub price: f64,
    /// Equilibrium firm supply quantities `S_i(p)` (MW, length `N`).
    pub quantities: Vec<f64>,
    /// Equilibrium firm supply slopes `S_i'(p)` (MW / ($/MWh), length `N`).
    pub slopes: Vec<f64>,
    /// Firm marginal costs `C_i'(S_i(p))` ($/MWh, length `N`).
    pub marginal_costs: Vec<f64>,
    /// Firm Lerner markups `(p - C_i'(S_i(p))) / p` (length `N`).
    pub lerner_indices: Vec<f64>,
    /// Implied demand shock `theta(p) = sum_i S_i(p) - D_net(p, 0)` (MW).
    pub implied_theta: f64,
    /// Number of interior unconstrained active firms `m = |A(p)|`.
    pub active_firms: usize,
}

/// Solved asymmetric Supply Function Equilibrium output.
#[derive(Debug, Clone, PartialEq)]
pub struct SfeSolution {
    /// Trajectory points ordered by ascending price `p`.
    pub grid: Vec<SfeGridPoint>,
    /// Exact linear SFE slopes `beta_i` (populated for [`SfeBoundaryCondition::LinearAsymmetric`]).
    pub linear_slopes: Option<Vec<f64>>,
    /// Maximum KKT/FOC ODE residual `max |S_i - q_i^c - (p - MC_i)(gamma_eff + sum_{j!=i} S_j')|` on active points.
    pub max_foc_residual: f64,
    /// Whether all supply schedules satisfy non-decreasing monotonicity (`S_i'(p) >= -monotonicity_tol`).
    pub is_monotone: bool,
    /// Minimum observed derivative `min_{p, i} S_i'(p)`.
    pub min_slope_observed: f64,
    /// Number of accepted ODE integration steps (`0` for analytical linear SFE).
    pub accepted_steps: usize,
    /// Number of rejected trial steps during adaptive step-size control.
    pub rejected_steps: usize,
    /// Trajectory termination status.
    pub termination: TrajectoryTermination,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FirmState {
    Active,
    AtZero,
    AtCapacity,
}

/// Asymmetric Supply Function Equilibrium solver (Klemperer-Meyer 1989 / Green-Newbery 1992).
#[derive(Debug, Clone)]
pub struct SfeSolver {
    config: SfeConfig,
}

impl SfeSolver {
    /// Construct a validated [`SfeSolver`].
    pub fn new(config: SfeConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Inspect the active solver configuration.
    pub fn config(&self) -> &SfeConfig {
        &self.config
    }

    /// Compute exact asymmetric linear SFE slopes `beta_i` for common intercept `c_0`,
    /// strictly positive quadratic cost slopes `c_{2,i} > 0`, and demand slope `gamma > 0`.
    pub fn solve_linear_slopes(&self, cost_slopes: &[f64], demand_slope: f64) -> Result<Vec<f64>> {
        if cost_slopes.len() < 2 {
            return Err(PowermktError::InvalidDomain {
                message: "asymmetric SFE requires at least 2 strategic firms".to_string(),
            });
        }
        PowermktError::check_finite(demand_slope, "demand_slope", 0)?;
        if demand_slope <= 0.0 {
            return Err(PowermktError::InvalidParameter {
                name: "demand_slope",
                value: demand_slope,
                reason: "demand slope must be strictly positive",
            });
        }
        let mut inv_sum = 0.0;
        for (idx, &c2) in cost_slopes.iter().enumerate() {
            PowermktError::check_finite(c2, "cost_slopes", idx)?;
            if c2 <= 0.0 {
                return Err(PowermktError::InvalidParameter {
                    name: "cost_slope",
                    value: c2,
                    reason:
                        "linear SFE requires strictly positive quadratic cost slopes c_{2,i} > 0",
                });
            }
            inv_sum += 1.0 / c2;
        }

        // Solve strictly convex fixed-point equation g(Z) = Z - gamma - sum_i beta_i(Z) = 0
        // on (gamma, gamma + sum_i 1/c_{2,i}) via safeguarded Newton-Raphson.
        let mut lo = demand_slope;
        let mut hi = demand_slope + inv_sum;
        let mut z = 0.5 * (lo + hi);

        for _ in 0..100 {
            let mut sum_beta = 0.0;
            let mut sum_dbeta = 0.0;
            for &c2 in cost_slopes {
                let u = c2 * z;
                let sq = (4.0 + u * u).sqrt();
                let beta = (2.0 * z) / (2.0 + u + sq);
                // Cancellation-free derivative d(beta_i)/dZ = 2 / (sq * (sq + u))
                let dbeta = 2.0 / (sq * (sq + u));
                sum_beta += beta;
                sum_dbeta += dbeta;
            }
            let g = z - demand_slope - sum_beta;
            if g < 0.0 {
                lo = z;
            } else {
                hi = z;
            }
            if g.abs() <= 1e-15 * (1.0 + z) || (hi - lo) <= 1e-15 * (1.0 + z) {
                break;
            }
            let dg = 1.0 - sum_dbeta;
            let newton_cand = if dg.abs() > 1e-14 {
                z - g / dg
            } else {
                0.5 * (lo + hi)
            };
            if newton_cand > lo && newton_cand < hi {
                z = newton_cand;
            } else {
                z = 0.5 * (lo + hi);
            }
        }

        let betas: Vec<f64> = cost_slopes
            .iter()
            .map(|&c2| {
                let u = c2 * z;
                let sq = (4.0 + u * u).sqrt();
                (2.0 * z) / (2.0 + u + sq)
            })
            .collect();

        Ok(betas)
    }

    /// Solve the asymmetric SFE problem under the specified boundary condition.
    pub fn solve(
        &self,
        firms: &[SfeFirmSpec],
        demand: &SfeDemandSpec,
        boundary: &SfeBoundaryCondition,
    ) -> Result<SfeSolution> {
        if firms.len() < 2 {
            return Err(PowermktError::InvalidDomain {
                message: "SFE requires at least 2 strategic firms".to_string(),
            });
        }
        for (idx, firm) in firms.iter().enumerate() {
            firm.validate(idx)?;
        }
        demand.validate()?;

        match boundary {
            SfeBoundaryCondition::LinearAsymmetric {
                price_min,
                price_max,
                num_grid_points,
            } => {
                self.solve_linear_benchmark(firms, demand, *price_min, *price_max, *num_grid_points)
            }
            SfeBoundaryCondition::BackwardFromCournotMax { price_min } => {
                PowermktError::check_finite(*price_min, "price_min", 0)?;
                let (p_cournot, q_cournot) = solve_cournot_peak(firms, demand)?;
                if p_cournot <= *price_min {
                    return Err(PowermktError::InvalidDomain {
                        message: format!(
                            "static Cournot price at theta_max ({p_cournot:.6}) is <= price_min ({price_min:.6})"
                        ),
                    });
                }
                self.integrate_ode(firms, demand, p_cournot, *price_min, &q_cournot, true)
            }
            SfeBoundaryCondition::BackwardFromCapacityCap {
                price_cap,
                price_min,
            } => {
                PowermktError::check_finite(*price_cap, "price_cap", 0)?;
                PowermktError::check_finite(*price_min, "price_min", 0)?;
                if *price_cap <= *price_min {
                    return Err(PowermktError::InvalidDomain {
                        message: format!(
                            "price_cap ({price_cap}) must be strictly greater than price_min ({price_min})"
                        ),
                    });
                }
                let q_start: Vec<f64> = firms.iter().map(|f| f.capacity_mw).collect();
                self.integrate_ode(firms, demand, *price_cap, *price_min, &q_start, true)
            }
            SfeBoundaryCondition::InitialValue {
                price_start,
                price_end,
                initial_quantities,
            } => {
                PowermktError::check_finite(*price_start, "price_start", 0)?;
                PowermktError::check_finite(*price_end, "price_end", 0)?;
                if initial_quantities.len() != firms.len() {
                    return Err(PowermktError::DimensionMismatch {
                        expected: firms.len(),
                        actual: initial_quantities.len(),
                        context: "SfeBoundaryCondition::InitialValue initial_quantities",
                    });
                }
                for (i, &q) in initial_quantities.iter().enumerate() {
                    PowermktError::check_finite(q, "initial_quantities", i)?;
                    if q < 0.0 || q > firms[i].capacity_mw + 1e-12 {
                        return Err(PowermktError::InvalidParameter {
                            name: "initial_quantities",
                            value: q,
                            reason: "initial firm quantity must lie in [0, capacity_mw]",
                        });
                    }
                }
                self.integrate_ode(
                    firms,
                    demand,
                    *price_start,
                    *price_end,
                    initial_quantities,
                    false,
                )
            }
        }
    }

    fn solve_linear_benchmark(
        &self,
        firms: &[SfeFirmSpec],
        demand: &SfeDemandSpec,
        price_min: f64,
        price_max: f64,
        num_grid_points: usize,
    ) -> Result<SfeSolution> {
        PowermktError::check_finite(price_min, "price_min", 0)?;
        PowermktError::check_finite(price_max, "price_max", 0)?;
        if num_grid_points < 2 {
            return Err(PowermktError::InvalidParameter {
                name: "num_grid_points",
                value: num_grid_points as f64,
                reason: "LinearAsymmetric grid requires at least 2 points",
            });
        }
        if price_max <= price_min {
            return Err(PowermktError::InvalidDomain {
                message: format!("price_max ({price_max}) must be > price_min ({price_min})"),
            });
        }
        let c0 = firms[0].cost_intercept;
        for firm in firms.iter().skip(1) {
            if (firm.cost_intercept - c0).abs() > 1e-10 * (1.0 + c0.abs()) {
                return Err(PowermktError::InvalidDomain {
                    message: "LinearAsymmetric SFE requires a common marginal cost intercept c_0 across all firms".to_string(),
                });
            }
        }
        if firms.iter().any(|f| f.forward_contract_mw > 0.0) {
            return Err(PowermktError::InvalidDomain {
                message: "LinearAsymmetric SFE requires zero forward contracts (use ODE boundary for contracts)".to_string(),
            });
        }
        if demand.fringe_slope > 0.0 {
            return Err(PowermktError::InvalidDomain {
                message:
                    "LinearAsymmetric SFE requires zero fringe slope (use ODE boundary for fringe)"
                        .to_string(),
            });
        }
        if price_min < c0 - 1e-12 {
            return Err(PowermktError::InvalidParameter {
                name: "price_min",
                value: price_min,
                reason: "LinearAsymmetric price_min must be >= common cost intercept c_0",
            });
        }

        let c2s: Vec<f64> = firms.iter().map(|f| f.cost_slope).collect();
        let betas = self.solve_linear_slopes(&c2s, demand.demand_slope)?;

        let mut grid = Vec::with_capacity(num_grid_points);
        let mut max_foc_residual = 0.0_f64;
        let mut min_slope = f64::INFINITY;
        for &b in &betas {
            if b < min_slope {
                min_slope = b;
            }
        }

        let states = vec![FirmState::Active; firms.len()];
        let mut quantities_buf = vec![0.0_f64; firms.len()];
        for k in 0..num_grid_points {
            let frac = (k as f64) / ((num_grid_points - 1) as f64);
            let p = price_min + frac * (price_max - price_min);
            let dp = (p - c0).max(0.0);
            for (dst, &b) in quantities_buf.iter_mut().zip(&betas) {
                *dst = b * dp;
            }
            let gp = build_grid_point(firms, demand, p, &quantities_buf, &betas, &states);
            let foc_res = compute_foc_residual(firms, demand, p, &quantities_buf, &betas, &states);
            if foc_res > max_foc_residual {
                max_foc_residual = foc_res;
            }
            grid.push(gp);
        }

        Ok(SfeSolution {
            grid,
            linear_slopes: Some(betas),
            max_foc_residual,
            is_monotone: min_slope >= -self.config.monotonicity_tol,
            min_slope_observed: min_slope,
            accepted_steps: 0,
            rejected_steps: 0,
            termination: TrajectoryTermination::ExactLinearBenchmark,
        })
    }

    fn integrate_ode(
        &self,
        firms: &[SfeFirmSpec],
        demand: &SfeDemandSpec,
        p_start: f64,
        p_end: f64,
        q_start: &[f64],
        from_upper_boundary: bool,
    ) -> Result<SfeSolution> {
        let n = firms.len();
        let dir = if p_end >= p_start { 1.0 } else { -1.0 };

        let mut p = p_start;
        let mut s: Vec<f64> = q_start
            .iter()
            .enumerate()
            .map(|(i, &q)| q.clamp(0.0, firms[i].capacity_mw))
            .collect();

        let mut ws = SfeOdeWorkspace::new(n);

        // Initialize firm active/inactive states
        let mut states = determine_initial_states(
            firms,
            demand,
            p,
            &s,
            dir,
            from_upper_boundary,
            self.config.singularity_margin,
            &mut ws,
        )?;

        let mut grid: Vec<SfeGridPoint> = Vec::new();
        let mut accepted_steps = 0usize;
        let mut rejected_steps = 0usize;
        let mut termination = TrajectoryTermination::ReachedTargetPrice;

        // Evaluate initial point into reusable k1 buffer
        let mut k1 = vec![0.0_f64; n];
        let init_status = evaluate_rhs_into(
            firms,
            demand,
            p,
            &s,
            &states,
            self.config.singularity_margin,
            &mut k1,
            &mut ws.active_indices,
            &mut ws.r_vals,
        );
        match init_status {
            RhsStatus::CompetitiveBoundary => {
                return Err(PowermktError::OdeIntegrationFailed {
                    context: "SfeSolver::integrate_ode initial point",
                    step: 0,
                    position: p,
                    detail: "initial state is on or below the competitive marginal-cost boundary"
                        .to_string(),
                });
            }
            RhsStatus::ZeroActive => k1.fill(0.0),
            RhsStatus::Ok | RhsStatus::MonopolyRegime => {}
        }
        grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));

        if (p_end - p_start).abs() <= 1e-14 {
            return finalize_solution(firms, demand, grid, None, 0, 0, termination, &self.config);
        }

        let mut h = dir * self.config.initial_step.min((p_end - p_start).abs());

        while (p_end - p) * dir > 1e-13 * (1.0 + p_end.abs()) {
            if accepted_steps >= self.config.max_steps {
                return Err(PowermktError::OdeIntegrationFailed {
                    context: "SfeSolver::integrate_ode",
                    step: accepted_steps,
                    position: p,
                    detail: format!(
                        "exceeded max_steps ({}) before reaching target price {p_end}",
                        self.config.max_steps
                    ),
                });
            }

            // Check if any capacity-capped firm wants to become active during backward integration
            if dir < 0.0 {
                update_unbinding_firms(
                    firms,
                    demand,
                    p,
                    &s,
                    &mut states,
                    &mut k1,
                    self.config.singularity_margin,
                    &mut ws,
                );
            }

            let active_count = states.iter().filter(|&&st| st == FirmState::Active).count();
            if active_count == 0 {
                if s.iter().all(|&q| q <= 1e-12) {
                    termination = TrajectoryTermination::AllFirmsZeroOutput;
                    break;
                }
                let mut h_cap = h;
                if (p + h_cap - p_end) * dir > 0.0 {
                    h_cap = p_end - p;
                }
                if dir < 0.0 {
                    let gamma_cur = demand.effective_slope(p);
                    for (i, firm) in firms.iter().enumerate() {
                        if states[i] == FirmState::AtCapacity && gamma_cur > 0.0 {
                            let p_unbind = firm.marginal_cost(s[i])
                                + (s[i] - firm.forward_contract_mw).max(0.0) / gamma_cur;
                            let step_to_unbind = (p_unbind - 1e-13 * (1.0 + p_unbind.abs())) - p;
                            if step_to_unbind < -1e-14 && step_to_unbind > h_cap {
                                h_cap = step_to_unbind;
                            }
                        }
                    }
                }
                if demand.fringe_slope > 0.0
                    && (demand.fringe_intercept - p) * dir > 1e-12
                    && (demand.fringe_intercept - (p + h_cap)) * dir < 0.0
                {
                    h_cap = demand.fringe_intercept - p;
                }
                p += h_cap;
                accepted_steps += 1;
                k1.fill(0.0);
                grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                continue;
            }
            if active_count == 1 {
                if let Some(m_idx) = states.iter().position(|&st| st == FirmState::Active) {
                    let mut h_step = h;
                    if (p + h_step - p_end) * dir > 0.0 {
                        h_step = p_end - p;
                    }
                    if dir < 0.0 {
                        let gamma_cur = demand.effective_slope(p);
                        let mon_slope = gamma_cur / (1.0 + gamma_cur * firms[m_idx].cost_slope);
                        let eff_res_slope = gamma_cur + mon_slope;
                        for (i, firm) in firms.iter().enumerate() {
                            if states[i] == FirmState::AtCapacity && eff_res_slope > 0.0 {
                                let p_unbind = firm.marginal_cost(s[i])
                                    + (s[i] - firm.forward_contract_mw).max(0.0) / eff_res_slope;
                                let step_to_unbind =
                                    (p_unbind - 1e-13 * (1.0 + p_unbind.abs())) - p;
                                if step_to_unbind < -1e-14 && step_to_unbind > h_step {
                                    h_step = step_to_unbind;
                                }
                            }
                        }
                    }
                    if demand.fringe_slope > 0.0
                        && (demand.fringe_intercept - p) * dir > 1e-12
                        && (demand.fringe_intercept - (p + h_step)) * dir < 0.0
                    {
                        h_step = demand.fringe_intercept - p;
                    }
                    let p_next = p + h_step;
                    let gamma_eff = demand.effective_slope(p_next);
                    let f = &firms[m_idx];
                    let q_mon = (gamma_eff * (p_next - f.cost_intercept) + f.forward_contract_mw)
                        / (1.0 + gamma_eff * f.cost_slope);
                    if q_mon <= 0.0 {
                        s[m_idx] = 0.0;
                        states[m_idx] = FirmState::AtZero;
                        p = p_next;
                        k1.fill(0.0);
                        grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                        termination = if s.iter().all(|&q| q <= 1e-12) {
                            TrajectoryTermination::AllFirmsZeroOutput
                        } else {
                            TrajectoryTermination::ReducedToMonopolyRegime
                        };
                        break;
                    } else if q_mon >= f.capacity_mw {
                        s[m_idx] = f.capacity_mw;
                        states[m_idx] = FirmState::AtCapacity;
                        p = p_next;
                        k1.fill(0.0);
                        grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                        accepted_steps += 1;
                        continue;
                    } else {
                        s[m_idx] = q_mon;
                        p = p_next;
                        k1.fill(0.0);
                        k1[m_idx] = gamma_eff / (1.0 + gamma_eff * f.cost_slope);
                        grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                        accepted_steps += 1;
                        if (p_end - p) * dir <= 1e-13 * (1.0 + p_end.abs()) {
                            termination = TrajectoryTermination::ReducedToMonopolyRegime;
                            break;
                        }
                        continue;
                    }
                }
            }

            // Clamp step to not overshoot p_end or fringe kink
            let mut h_try = h;
            let remaining = p_end - p;
            if h_try.abs() > remaining.abs() {
                h_try = remaining;
            }
            if demand.fringe_slope > 0.0 {
                let to_kink = demand.fringe_intercept - p;
                if to_kink * dir > 1e-12 && h_try.abs() > to_kink.abs() {
                    h_try = to_kink;
                }
            }

            match rk45_trial_step(
                firms,
                demand,
                p,
                &s,
                &k1,
                h_try,
                &states,
                &self.config,
                &mut ws,
            ) {
                TrialOutcome::Accepted { p_new, err_norm } => {
                    if let Some(event) = detect_boundary_crossing(
                        firms,
                        &s,
                        &ws.s_new,
                        p_new,
                        &states,
                        self.config.singularity_margin,
                    ) {
                        let (p_ev, hit_comp) = locate_event_bisection(
                            firms,
                            demand,
                            p,
                            &s,
                            &k1,
                            h_try,
                            &states,
                            &self.config,
                            &mut ws,
                        );
                        p = p_ev;
                        s.copy_from_slice(&ws.s_ev);
                        for i in 0..n {
                            if states[i] == FirmState::Active {
                                if s[i] <= 1e-11 {
                                    s[i] = 0.0;
                                    states[i] = FirmState::AtZero;
                                } else if s[i] >= firms[i].capacity_mw - 1e-11 {
                                    s[i] = firms[i].capacity_mw;
                                    states[i] = FirmState::AtCapacity;
                                }
                            }
                        }
                        accepted_steps += 1;
                        if hit_comp || event == CrossingEvent::CompetitiveBoundary {
                            let st = evaluate_rhs_into(
                                firms,
                                demand,
                                p,
                                &s,
                                &states,
                                0.0,
                                &mut ws.k7,
                                &mut ws.active_indices,
                                &mut ws.r_vals,
                            );
                            if matches!(st, RhsStatus::Ok | RhsStatus::MonopolyRegime) {
                                k1.copy_from_slice(&ws.k7);
                            }
                            grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                            termination = TrajectoryTermination::HitCompetitiveBoundary;
                            break;
                        }
                        if s.iter().all(|&q| q <= 1e-11) {
                            k1.fill(0.0);
                            grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                            termination = TrajectoryTermination::AllFirmsZeroOutput;
                            break;
                        }
                        match evaluate_rhs_into(
                            firms,
                            demand,
                            p,
                            &s,
                            &states,
                            self.config.singularity_margin,
                            &mut ws.k7,
                            &mut ws.active_indices,
                            &mut ws.r_vals,
                        ) {
                            RhsStatus::Ok | RhsStatus::MonopolyRegime => {
                                k1.copy_from_slice(&ws.k7);
                                grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                            }
                            RhsStatus::CompetitiveBoundary => {
                                grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                                termination = TrajectoryTermination::HitCompetitiveBoundary;
                                break;
                            }
                            RhsStatus::ZeroActive => {
                                k1.fill(0.0);
                                grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));
                                termination = TrajectoryTermination::AllFirmsZeroOutput;
                                break;
                            }
                        }
                        h = dir
                            * (h_try.abs() * 0.5).clamp(self.config.min_step, self.config.max_step);
                        continue;
                    }

                    p = p_new;
                    s.copy_from_slice(&ws.s_new);
                    k1.copy_from_slice(&ws.k7);
                    accepted_steps += 1;
                    grid.push(build_grid_point(firms, demand, p, &s, &k1, &states));

                    let factor = if err_norm == 0.0 {
                        5.0
                    } else {
                        (0.9 * err_norm.powf(-0.2)).clamp(0.2, 5.0)
                    };
                    let next_mag =
                        (h_try.abs() * factor).clamp(self.config.min_step, self.config.max_step);
                    h = dir * next_mag;
                }
                TrialOutcome::Rejected { err_norm } => {
                    rejected_steps += 1;
                    let factor = if err_norm.is_finite() && err_norm > 0.0 {
                        (0.9 * err_norm.powf(-0.2)).clamp(0.1, 0.5)
                    } else {
                        0.25
                    };
                    let next_mag = h_try.abs() * factor;
                    if next_mag < self.config.min_step {
                        return Err(PowermktError::OdeIntegrationFailed {
                            context: "SfeSolver::integrate_ode",
                            step: accepted_steps,
                            position: p,
                            detail: format!(
                                "step size underflow ({next_mag:.3e} < min_step {:.3e})",
                                self.config.min_step
                            ),
                        });
                    }
                    h = dir * next_mag;
                }
                TrialOutcome::HitSingularity => {
                    rejected_steps += 1;
                    let next_mag = h_try.abs() * 0.5;
                    if next_mag < self.config.min_step {
                        termination = TrajectoryTermination::HitCompetitiveBoundary;
                        break;
                    }
                    h = dir * next_mag;
                }
            }
        }

        finalize_solution(
            firms,
            demand,
            grid,
            None,
            accepted_steps,
            rejected_steps,
            termination,
            &self.config,
        )
    }
}

/// Reusable contiguous workspace buffers for zero-allocation RK45 SFE integration.
struct SfeOdeWorkspace {
    y_tmp: Vec<f64>,
    s_new: Vec<f64>,
    s_ev: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    k5: Vec<f64>,
    k6: Vec<f64>,
    k7: Vec<f64>,
    slopes_tmp: Vec<f64>,
    active_indices: Vec<usize>,
    r_vals: Vec<f64>,
}

impl SfeOdeWorkspace {
    fn new(n: usize) -> Self {
        Self {
            y_tmp: vec![0.0_f64; n],
            s_new: vec![0.0_f64; n],
            s_ev: vec![0.0_f64; n],
            k2: vec![0.0_f64; n],
            k3: vec![0.0_f64; n],
            k4: vec![0.0_f64; n],
            k5: vec![0.0_f64; n],
            k6: vec![0.0_f64; n],
            k7: vec![0.0_f64; n],
            slopes_tmp: vec![0.0_f64; n],
            active_indices: Vec::with_capacity(n),
            r_vals: vec![0.0_f64; n],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RhsStatus {
    Ok,
    MonopolyRegime,
    CompetitiveBoundary,
    ZeroActive,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn evaluate_rhs_into(
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    p: f64,
    s: &[f64],
    states: &[FirmState],
    singularity_margin: f64,
    slopes_out: &mut [f64],
    active_indices: &mut Vec<usize>,
    r_vals: &mut [f64],
) -> RhsStatus {
    active_indices.clear();
    for (i, &st) in states.iter().enumerate() {
        if st == FirmState::Active {
            active_indices.push(i);
        }
    }
    slopes_out.fill(0.0);
    let m = active_indices.len();
    if m == 0 {
        return RhsStatus::ZeroActive;
    }
    let gamma_eff = demand.effective_slope(p);
    if m == 1 {
        let idx = active_indices[0];
        slopes_out[idx] = gamma_eff / (1.0 + gamma_eff * firms[idx].cost_slope);
        return RhsStatus::MonopolyRegime;
    }

    let mut sum_r = 0.0_f64;
    for &i in active_indices.iter() {
        let mc = firms[i].marginal_cost(s[i]);
        let margin = p - mc;
        if margin <= singularity_margin {
            return RhsStatus::CompetitiveBoundary;
        }
        let ri = (s[i] - firms[i].forward_contract_mw) / margin;
        r_vals[i] = ri;
        sum_r += ri;
    }

    let inv_m_minus_1 = 1.0 / ((m - 1) as f64);
    let common = (sum_r - gamma_eff) * inv_m_minus_1;
    for &i in active_indices.iter() {
        slopes_out[i] = common - r_vals[i];
    }
    RhsStatus::Ok
}

#[allow(clippy::too_many_arguments)]
fn determine_initial_states(
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    p: f64,
    s: &[f64],
    dir: f64,
    from_upper_boundary: bool,
    singularity_margin: f64,
    ws: &mut SfeOdeWorkspace,
) -> Result<Vec<FirmState>> {
    let n = firms.len();
    let mut states = vec![FirmState::Active; n];
    for i in 0..n {
        if s[i] <= 1e-12 && dir < 0.0 {
            states[i] = FirmState::AtZero;
        } else if s[i] >= firms[i].capacity_mw - 1e-12 {
            if from_upper_boundary && dir < 0.0 {
                if p - firms[i].marginal_cost(s[i]) > singularity_margin {
                    states[i] = FirmState::Active;
                } else {
                    states[i] = FirmState::AtCapacity;
                }
            } else if dir > 0.0 {
                states[i] = FirmState::AtCapacity;
            }
        }
    }

    if from_upper_boundary && dir < 0.0 {
        while evaluate_rhs_into(
            firms,
            demand,
            p,
            s,
            &states,
            singularity_margin,
            &mut ws.slopes_tmp,
            &mut ws.active_indices,
            &mut ws.r_vals,
        ) == RhsStatus::Ok
        {
            let mut worst: Option<(usize, f64)> = None;
            for i in 0..n {
                if states[i] == FirmState::Active
                    && s[i] >= firms[i].capacity_mw - 1e-12
                    && ws.slopes_tmp[i] < -1e-11
                    && worst.is_none_or(|(_, wv)| ws.slopes_tmp[i] < wv)
                {
                    worst = Some((i, ws.slopes_tmp[i]));
                }
            }
            if let Some((idx, _)) = worst {
                states[idx] = FirmState::AtCapacity;
            } else {
                break;
            }
        }
    }

    Ok(states)
}

/// Check if any firm pinned at `AtCapacity` should unbind into `Active` as price decreases.
#[allow(clippy::too_many_arguments)]
fn update_unbinding_firms(
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    p: f64,
    s: &[f64],
    states: &mut [FirmState],
    k1: &mut [f64],
    singularity_margin: f64,
    ws: &mut SfeOdeWorkspace,
) -> bool {
    let mut changed = false;
    let gamma_eff = demand.effective_slope(p);
    let sum_active_slopes: f64 = k1
        .iter()
        .enumerate()
        .filter(|&(i, _)| states[i] == FirmState::Active)
        .map(|(_, &sl)| sl)
        .sum();
    let eff_residual_slope = gamma_eff + sum_active_slopes;

    for i in 0..firms.len() {
        if states[i] == FirmState::AtCapacity {
            let margin = p - firms[i].marginal_cost(s[i]);
            if margin > singularity_margin {
                let r_i = (s[i] - firms[i].forward_contract_mw) / margin;
                if r_i > eff_residual_slope + 1e-12 {
                    states[i] = FirmState::Active;
                    changed = true;
                }
            }
        }
    }
    if changed {
        let st = evaluate_rhs_into(
            firms,
            demand,
            p,
            s,
            states,
            singularity_margin,
            &mut ws.slopes_tmp,
            &mut ws.active_indices,
            &mut ws.r_vals,
        );
        if matches!(st, RhsStatus::Ok | RhsStatus::MonopolyRegime) {
            k1.copy_from_slice(&ws.slopes_tmp);
        }
    }
    changed
}

#[derive(Debug, Clone, Copy)]
enum TrialOutcome {
    Accepted { p_new: f64, err_norm: f64 },
    Rejected { err_norm: f64 },
    HitSingularity,
}

/// Dormand-Prince RK45(4) FSAL trial step using pre-allocated flat workspace buffers (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn rk45_trial_step(
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    p: f64,
    s: &[f64],
    k1: &[f64],
    h: f64,
    states: &[FirmState],
    config: &SfeConfig,
    ws: &mut SfeOdeWorkspace,
) -> TrialOutcome {
    const C2: f64 = 1.0 / 5.0;
    const C3: f64 = 3.0 / 10.0;
    const C4: f64 = 4.0 / 5.0;
    const C5: f64 = 8.0 / 9.0;

    const A21: f64 = 1.0 / 5.0;
    const A31: f64 = 3.0 / 40.0;
    const A32: f64 = 9.0 / 40.0;
    const A41: f64 = 44.0 / 45.0;
    const A42: f64 = -56.0 / 15.0;
    const A43: f64 = 32.0 / 9.0;
    const A51: f64 = 19_372.0 / 6_561.0;
    const A52: f64 = -25_360.0 / 2_187.0;
    const A53: f64 = 64_448.0 / 6_561.0;
    const A54: f64 = -212.0 / 729.0;
    const A61: f64 = 9_017.0 / 3_168.0;
    const A62: f64 = -355.0 / 33.0;
    const A63: f64 = 46_732.0 / 5_247.0;
    const A64: f64 = 49.0 / 176.0;
    const A65: f64 = -5_103.0 / 18_656.0;

    const B1: f64 = 35.0 / 384.0;
    const B3: f64 = 500.0 / 1_113.0;
    const B4: f64 = 125.0 / 192.0;
    const B5: f64 = -2_187.0 / 6_784.0;
    const B6: f64 = 11.0 / 84.0;

    const E1: f64 = 71.0 / 57_600.0;
    const E3: f64 = -71.0 / 16_695.0;
    const E4: f64 = 71.0 / 1_920.0;
    const E5: f64 = -17_253.0 / 339_200.0;
    const E6: f64 = 22.0 / 525.0;
    const E7: f64 = -1.0 / 40.0;

    let n = firms.len();

    // Stage 2
    for i in 0..n {
        ws.y_tmp[i] = s[i] + h * A21 * k1[i];
    }
    if evaluate_rhs_into(
        firms,
        demand,
        p + C2 * h,
        &ws.y_tmp,
        states,
        config.singularity_margin,
        &mut ws.k2,
        &mut ws.active_indices,
        &mut ws.r_vals,
    ) == RhsStatus::CompetitiveBoundary
    {
        return TrialOutcome::HitSingularity;
    }

    // Stage 3
    for i in 0..n {
        ws.y_tmp[i] = s[i] + h * (A31 * k1[i] + A32 * ws.k2[i]);
    }
    if evaluate_rhs_into(
        firms,
        demand,
        p + C3 * h,
        &ws.y_tmp,
        states,
        config.singularity_margin,
        &mut ws.k3,
        &mut ws.active_indices,
        &mut ws.r_vals,
    ) == RhsStatus::CompetitiveBoundary
    {
        return TrialOutcome::HitSingularity;
    }

    // Stage 4
    for i in 0..n {
        ws.y_tmp[i] = s[i] + h * (A41 * k1[i] + A42 * ws.k2[i] + A43 * ws.k3[i]);
    }
    if evaluate_rhs_into(
        firms,
        demand,
        p + C4 * h,
        &ws.y_tmp,
        states,
        config.singularity_margin,
        &mut ws.k4,
        &mut ws.active_indices,
        &mut ws.r_vals,
    ) == RhsStatus::CompetitiveBoundary
    {
        return TrialOutcome::HitSingularity;
    }

    // Stage 5
    for i in 0..n {
        ws.y_tmp[i] = s[i] + h * (A51 * k1[i] + A52 * ws.k2[i] + A53 * ws.k3[i] + A54 * ws.k4[i]);
    }
    if evaluate_rhs_into(
        firms,
        demand,
        p + C5 * h,
        &ws.y_tmp,
        states,
        config.singularity_margin,
        &mut ws.k5,
        &mut ws.active_indices,
        &mut ws.r_vals,
    ) == RhsStatus::CompetitiveBoundary
    {
        return TrialOutcome::HitSingularity;
    }

    // Stage 6
    for i in 0..n {
        ws.y_tmp[i] = s[i]
            + h * (A61 * k1[i] + A62 * ws.k2[i] + A63 * ws.k3[i] + A64 * ws.k4[i] + A65 * ws.k5[i]);
    }
    let p_new = p + h;
    if evaluate_rhs_into(
        firms,
        demand,
        p_new,
        &ws.y_tmp,
        states,
        config.singularity_margin,
        &mut ws.k6,
        &mut ws.active_indices,
        &mut ws.r_vals,
    ) == RhsStatus::CompetitiveBoundary
    {
        return TrialOutcome::HitSingularity;
    }

    // 5th-order solution into ws.s_new
    for i in 0..n {
        let val =
            s[i] + h * (B1 * k1[i] + B3 * ws.k3[i] + B4 * ws.k4[i] + B5 * ws.k5[i] + B6 * ws.k6[i]);
        if !val.is_finite() {
            return TrialOutcome::Rejected {
                err_norm: f64::INFINITY,
            };
        }
        ws.s_new[i] = val;
    }

    // Stage 7 (FSAL) into ws.k7
    if evaluate_rhs_into(
        firms,
        demand,
        p_new,
        &ws.s_new,
        states,
        config.singularity_margin,
        &mut ws.k7,
        &mut ws.active_indices,
        &mut ws.r_vals,
    ) == RhsStatus::CompetitiveBoundary
    {
        return TrialOutcome::HitSingularity;
    }

    // Scaled RMS error norm
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        let err_i = h
            * (E1 * k1[i]
                + E3 * ws.k3[i]
                + E4 * ws.k4[i]
                + E5 * ws.k5[i]
                + E6 * ws.k6[i]
                + E7 * ws.k7[i]);
        let sc = config.atol + config.rtol * s[i].abs().max(ws.s_new[i].abs());
        let ratio = err_i / sc;
        sum_sq += ratio * ratio;
    }
    let err_norm = (sum_sq / (n as f64)).sqrt();

    if err_norm <= 1.0 {
        TrialOutcome::Accepted { p_new, err_norm }
    } else {
        TrialOutcome::Rejected { err_norm }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrossingEvent {
    BoundCrossed,
    CompetitiveBoundary,
}

fn detect_boundary_crossing(
    firms: &[SfeFirmSpec],
    _s_old: &[f64],
    s_new: &[f64],
    p_new: f64,
    states: &[FirmState],
    singularity_margin: f64,
) -> Option<CrossingEvent> {
    for i in 0..firms.len() {
        if states[i] != FirmState::Active {
            continue;
        }
        if s_new[i] < -1e-12 || s_new[i] > firms[i].capacity_mw + 1e-12 {
            return Some(CrossingEvent::BoundCrossed);
        }
        if p_new - firms[i].marginal_cost(s_new[i]) <= singularity_margin {
            return Some(CrossingEvent::CompetitiveBoundary);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn locate_event_bisection(
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    p: f64,
    s: &[f64],
    k1: &[f64],
    h_full: f64,
    states: &[FirmState],
    config: &SfeConfig,
    ws: &mut SfeOdeWorkspace,
) -> (f64, bool) {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut best_p = p;
    ws.s_ev.copy_from_slice(s);
    let mut hit_comp = false;

    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let h_mid = mid * h_full;
        match rk45_trial_step(firms, demand, p, s, k1, h_mid, states, config, ws) {
            TrialOutcome::Accepted { p_new, .. } => {
                match detect_boundary_crossing(
                    firms,
                    s,
                    &ws.s_new,
                    p_new,
                    states,
                    config.singularity_margin,
                ) {
                    None => {
                        lo = mid;
                        best_p = p_new;
                        ws.s_ev.copy_from_slice(&ws.s_new);
                    }
                    Some(CrossingEvent::BoundCrossed) => {
                        hi = mid;
                    }
                    Some(CrossingEvent::CompetitiveBoundary) => {
                        hi = mid;
                        hit_comp = true;
                    }
                }
            }
            TrialOutcome::HitSingularity => {
                hi = mid;
                hit_comp = true;
            }
            TrialOutcome::Rejected { .. } => {
                hi = mid;
            }
        }
        if (hi - lo) * h_full.abs() <= 1e-12 {
            break;
        }
    }

    if !hit_comp {
        let h_hi = hi * h_full;
        if let TrialOutcome::Accepted { p_new, .. } =
            rk45_trial_step(firms, demand, p, s, k1, h_hi, states, config, ws)
        {
            for (i, &q) in ws.s_new.iter().enumerate() {
                ws.s_ev[i] = q.clamp(0.0, firms[i].capacity_mw);
            }
            return (p_new, false);
        }
    }

    (best_p, hit_comp)
}

fn build_grid_point(
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    price: f64,
    quantities: &[f64],
    slopes: &[f64],
    states: &[FirmState],
) -> SfeGridPoint {
    let n = firms.len();
    let mut marginal_costs = Vec::with_capacity(n);
    let mut lerner_indices = Vec::with_capacity(n);
    let mut q_total = 0.0;
    for i in 0..n {
        let q = quantities[i];
        q_total += q;
        let mc = firms[i].marginal_cost(q);
        marginal_costs.push(mc);
        let lerner = if price > 0.0 {
            (price - mc) / price
        } else {
            0.0
        };
        lerner_indices.push(lerner);
    }
    let implied_theta = q_total - demand.net_demand(price, 0.0);
    let active_firms = states.iter().filter(|&&st| st == FirmState::Active).count();

    SfeGridPoint {
        price,
        quantities: quantities.to_vec(),
        slopes: slopes.to_vec(),
        marginal_costs,
        lerner_indices,
        implied_theta,
        active_firms,
    }
}

fn compute_foc_residual(
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    price: f64,
    quantities: &[f64],
    slopes: &[f64],
    states: &[FirmState],
) -> f64 {
    let gamma_eff = demand.effective_slope(price);
    let sum_slopes: f64 = slopes.iter().sum();
    let mut max_res = 0.0_f64;
    for i in 0..firms.len() {
        if states[i] != FirmState::Active {
            continue;
        }
        let mc = firms[i].marginal_cost(quantities[i]);
        let rival_slopes = sum_slopes - slopes[i];
        let lhs = quantities[i] - firms[i].forward_contract_mw;
        let rhs = (price - mc) * (gamma_eff + rival_slopes);
        let res = (lhs - rhs).abs();
        if res > max_res {
            max_res = res;
        }
    }
    max_res
}

#[allow(clippy::too_many_arguments)]
fn finalize_solution(
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    mut grid: Vec<SfeGridPoint>,
    linear_slopes: Option<Vec<f64>>,
    accepted_steps: usize,
    rejected_steps: usize,
    termination: TrajectoryTermination,
    config: &SfeConfig,
) -> Result<SfeSolution> {
    grid.sort_by(|a, b| a.price.total_cmp(&b.price));

    let mut max_foc_residual = 0.0_f64;
    let mut min_slope_observed = f64::INFINITY;
    let mut states_buf = vec![FirmState::Active; firms.len()];

    for gp in &grid {
        for &sl in &gp.slopes {
            if sl < min_slope_observed {
                min_slope_observed = sl;
            }
        }
        if gp.active_firms >= 2 {
            for (i, &q) in gp.quantities.iter().enumerate() {
                states_buf[i] = if q <= 1e-11 {
                    FirmState::AtZero
                } else if q >= firms[i].capacity_mw - 1e-11 && gp.slopes[i].abs() <= 1e-11 {
                    FirmState::AtCapacity
                } else {
                    FirmState::Active
                };
            }
            let res = compute_foc_residual(
                firms,
                demand,
                gp.price,
                &gp.quantities,
                &gp.slopes,
                &states_buf,
            );
            if res > max_foc_residual {
                max_foc_residual = res;
            }
        }
    }
    if !min_slope_observed.is_finite() {
        min_slope_observed = 0.0;
    }

    Ok(SfeSolution {
        grid,
        linear_slopes,
        max_foc_residual,
        is_monotone: min_slope_observed >= -config.monotonicity_tol,
        min_slope_observed,
        accepted_steps,
        rejected_steps,
        termination,
    })
}

/// Compute the exact static single-node Cournot-Nash equilibrium `(p_C, q_C)` at `theta_max`.
fn solve_cournot_peak(firms: &[SfeFirmSpec], demand: &SfeDemandSpec) -> Result<(f64, Vec<f64>)> {
    let a_no_fringe = (demand.demand_intercept + demand.theta_max) / demand.demand_slope;
    let b_no_fringe = 1.0 / demand.demand_slope;

    let (p1, q1) = solve_single_node_cournot_lcp(firms, a_no_fringe, b_no_fringe)?;
    if demand.fringe_slope == 0.0 || p1 <= demand.fringe_intercept {
        return Ok((p1, q1));
    }

    // Re-solve with competitive fringe active (p > fringe_intercept)
    let gamma_tot = demand.demand_slope + demand.fringe_slope;
    let a_with_fringe = (demand.demand_intercept
        + demand.theta_max
        + demand.fringe_slope * demand.fringe_intercept)
        / gamma_tot;
    let b_with_fringe = 1.0 / gamma_tot;
    let (p2, q2) = solve_single_node_cournot_lcp(firms, a_with_fringe, b_with_fringe)?;
    if p2 >= demand.fringe_intercept {
        Ok((p2, q2))
    } else {
        // Equilibrium lies strictly at the competitive-fringe kink p* = fringe_intercept,
        // where market-clearing strategic output equals Q_kink = D_net(c_f, theta_max).
        // Solve for the unique effective slope b_tilde in [b_with_fringe, b_no_fringe]
        // satisfying sum_i clip((c_f - c_{1,i} + b_tilde * q_i^c) / (c_{2,i} + b_tilde), 0, K_i) = Q_kink.
        let p_kink = demand.fringe_intercept;
        let q_kink =
            (demand.demand_intercept + demand.theta_max - demand.demand_slope * p_kink).max(0.0);
        let eval_q_sum = |b_tilde: f64| -> f64 {
            firms
                .iter()
                .map(|f| {
                    ((p_kink - f.cost_intercept + b_tilde * f.forward_contract_mw)
                        / (f.cost_slope + b_tilde))
                        .clamp(0.0, f.capacity_mw)
                })
                .sum()
        };
        let mut lo = b_with_fringe;
        let mut hi = b_no_fringe;
        let mut f_lo = eval_q_sum(lo) - q_kink;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let f_mid = eval_q_sum(mid) - q_kink;
            if f_mid.abs() <= 1e-12 * (1.0 + q_kink) || (hi - lo) <= 1e-15 * (1.0 + mid) {
                lo = mid;
                hi = mid;
                break;
            }
            if (f_mid > 0.0 && f_lo > 0.0) || (f_mid < 0.0 && f_lo < 0.0) {
                lo = mid;
                f_lo = f_mid;
            } else {
                hi = mid;
            }
        }
        let b_star = 0.5 * (lo + hi);
        let q_kink_vec: Vec<f64> = firms
            .iter()
            .map(|f| {
                ((p_kink - f.cost_intercept + b_star * f.forward_contract_mw)
                    / (f.cost_slope + b_star))
                    .clamp(0.0, f.capacity_mw)
            })
            .collect();
        Ok((p_kink, q_kink_vec))
    }
}

fn solve_single_node_cournot_lcp(firms: &[SfeFirmSpec], a: f64, b: f64) -> Result<(f64, Vec<f64>)> {
    let n = firms.len();
    let dim = 2 * n;
    let mut m = DenseMatrix::zeros(dim, dim);
    let mut r = vec![0.0_f64; dim];

    for i in 0..n {
        for j in 0..n {
            let val = if i == j {
                2.0 * b + firms[i].cost_slope
            } else {
                b
            };
            m.set(i, j, val)?;
        }
        m.set(i, n + i, 1.0)?;
        m.set(n + i, i, -1.0)?;
        r[i] = firms[i].cost_intercept - a - b * firms[i].forward_contract_mw;
        r[n + i] = firms[i].capacity_mw;
    }

    let prob = LcpProblem { m, q: r };
    let cfg = LcpConfig {
        method: LcpMethod::Lemke,
        max_iterations: 10_000,
        tolerance: 1e-12,
        relaxation: 1.0,
        pivot_tolerance: 1e-13,
    };
    let sol = solve_lcp(&prob, &cfg)?;
    let q_vec = sol.z[..n].to_vec();
    let q_tot: f64 = q_vec.iter().sum();
    let price = a - b * q_tot;
    Ok((price, q_vec))
}

/// Market-clearing outcome for a solved SFE schedule evaluated at a specific demand shock `theta`.
#[derive(Debug, Clone, PartialEq)]
pub struct SfeClearingOutcome {
    /// Realized additive demand shock `theta` (MW).
    pub theta: f64,
    /// Equilibrium market-clearing price `p*(theta)` ($/MWh).
    pub clearing_price: f64,
    /// Total strategic generation `sum_i S_i(p*(theta))` (MW).
    pub total_quantity_mw: f64,
    /// Firm-level cleared quantities `S_i(p*(theta))` (MW).
    pub firm_quantities_mw: Vec<f64>,
    /// Firm-level spot operating profits `p * (q_i - q_i^c) - C_i(q_i)` ($/h).
    pub firm_profits: Vec<f64>,
    /// Quantity-weighted Lerner index across active firms.
    pub weighted_lerner_index: f64,
}

impl SfeSolver {
    /// Clear a solved [`SfeSolution`] against a realized demand shock `theta` via
    /// piecewise cubic Hermite interpolation of `S_i(p)` and safeguarded bisection.
    pub fn clear_at_shock(
        &self,
        solution: &SfeSolution,
        firms: &[SfeFirmSpec],
        demand: &SfeDemandSpec,
        theta: f64,
    ) -> Result<SfeClearingOutcome> {
        let mut qs_buf = vec![0.0_f64; firms.len()];
        clear_at_shock_with_buf(solution, firms, demand, theta, &mut qs_buf)
    }

    /// Clear a solved [`SfeSolution`] across multiple demand shocks `thetas` in parallel
    /// via `std::thread::scope` with reusable thread-local buffers (`num_threads = 0` uses auto parallelism).
    pub fn clear_at_shocks(
        &self,
        solution: &SfeSolution,
        firms: &[SfeFirmSpec],
        demand: &SfeDemandSpec,
        thetas: &[f64],
        num_threads: usize,
    ) -> Result<Vec<SfeClearingOutcome>> {
        if thetas.is_empty() {
            return Ok(Vec::new());
        }
        let n_threads = if num_threads == 0 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            num_threads
        }
        .min(thetas.len())
        .max(1);

        if n_threads <= 1 || thetas.len() < 32 {
            let mut qs_buf = vec![0.0_f64; firms.len()];
            let mut out = Vec::with_capacity(thetas.len());
            for &th in thetas {
                out.push(clear_at_shock_with_buf(
                    solution,
                    firms,
                    demand,
                    th,
                    &mut qs_buf,
                )?);
            }
            return Ok(out);
        }

        let chunk_size = thetas.len().div_ceil(n_threads);
        let mut parts: Vec<Result<Vec<SfeClearingOutcome>>> = Vec::with_capacity(n_threads);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for chunk in thetas.chunks(chunk_size) {
                handles.push(s.spawn(move || {
                    let mut qs_buf = vec![0.0_f64; firms.len()];
                    let mut out = Vec::with_capacity(chunk.len());
                    for &th in chunk {
                        out.push(clear_at_shock_with_buf(
                            solution,
                            firms,
                            demand,
                            th,
                            &mut qs_buf,
                        )?);
                    }
                    Ok(out)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => parts.push(res),
                    Err(_) => parts.push(Err(PowermktError::InvalidDomain {
                        message: "SfeSolver worker thread panicked unexpectedly".to_string(),
                    })),
                }
            }
        });

        let mut all = Vec::with_capacity(thetas.len());
        for part in parts {
            all.extend(part?);
        }
        Ok(all)
    }
}

fn clear_at_shock_with_buf(
    solution: &SfeSolution,
    firms: &[SfeFirmSpec],
    demand: &SfeDemandSpec,
    theta: f64,
    qs_buf: &mut [f64],
) -> Result<SfeClearingOutcome> {
    PowermktError::check_finite(theta, "clear_at_shock::theta", 0)?;
    if solution.grid.len() < 2 {
        return Err(PowermktError::InvalidDomain {
            message: "SfeSolution grid requires at least 2 points for shock clearing".to_string(),
        });
    }
    let n = firms.len();
    if qs_buf.len() != n {
        return Err(PowermktError::DimensionMismatch {
            expected: n,
            actual: qs_buf.len(),
            context: "clear_at_shock_with_buf",
        });
    }
    for gp in &solution.grid {
        if gp.quantities.len() != n || gp.slopes.len() != n {
            return Err(PowermktError::DimensionMismatch {
                expected: n,
                actual: gp.quantities.len(),
                context: "SfeSolver::clear_at_shock grid firms",
            });
        }
    }
    let p_lo = solution.grid[0].price;
    let p_hi = solution.grid[solution.grid.len() - 1].price;

    interpolate_sfe_quantities_into(&solution.grid, p_lo, qs_buf);
    let f_lo = sum_unrolled_4(qs_buf) - demand.net_demand(p_lo, theta);
    interpolate_sfe_quantities_into(&solution.grid, p_hi, qs_buf);
    let f_hi = sum_unrolled_4(qs_buf) - demand.net_demand(p_hi, theta);
    if f_lo > 1e-9 || f_hi < -1e-9 {
        return Err(PowermktError::InvalidDomain {
            message: format!(
                "demand shock theta={theta} clears outside solved SFE price range [{p_lo:.4}, {p_hi:.4}]"
            ),
        });
    }

    let mut a = p_lo;
    let mut b = p_hi;
    for _ in 0..80 {
        let mid = 0.5 * (a + b);
        interpolate_sfe_quantities_into(&solution.grid, mid, qs_buf);
        let fm = sum_unrolled_4(qs_buf) - demand.net_demand(mid, theta);
        if fm.abs() <= 1e-12 || (b - a) <= 1e-13 * (1.0 + mid.abs()) {
            a = mid;
            b = mid;
            break;
        }
        if fm < 0.0 {
            a = mid;
        } else {
            b = mid;
        }
    }
    let p_star = 0.5 * (a + b);
    interpolate_sfe_quantities_into(&solution.grid, p_star, qs_buf);
    let q_tot = sum_unrolled_4(qs_buf);

    let mut profits = Vec::with_capacity(n);
    let mut weighted_lerner = 0.0;
    for (&qi, firm) in qs_buf.iter().zip(firms) {
        let cost = firm.cost_intercept * qi + 0.5 * firm.cost_slope * qi * qi;
        profits.push(p_star * (qi - firm.forward_contract_mw) - cost);
        if q_tot > 0.0 && p_star > 0.0 {
            let mc = firm.marginal_cost(qi);
            weighted_lerner += (qi / q_tot) * ((p_star - mc) / p_star);
        }
    }

    Ok(SfeClearingOutcome {
        theta,
        clearing_price: p_star,
        total_quantity_mw: q_tot,
        firm_quantities_mw: qs_buf.to_vec(),
        firm_profits: profits,
        weighted_lerner_index: weighted_lerner,
    })
}

fn interpolate_sfe_quantities_into(grid: &[SfeGridPoint], p: f64, out: &mut [f64]) {
    let n_firms = out.len();
    if p <= grid[0].price {
        out.copy_from_slice(&grid[0].quantities[..n_firms]);
        return;
    }
    let last = &grid[grid.len() - 1];
    if p >= last.price {
        out.copy_from_slice(&last.quantities[..n_firms]);
        return;
    }
    let mut lo = 0usize;
    let mut hi = grid.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if grid[mid].price <= p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let g0 = &grid[lo];
    let g1 = &grid[hi];
    let h = g1.price - g0.price;
    if h <= 1e-15 {
        out.copy_from_slice(&g0.quantities[..n_firms]);
        return;
    }
    let t = ((p - g0.price) / h).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10_h = (t3 - 2.0 * t2 + t) * h;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11_h = (t3 - t2) * h;

    for (i, slot) in out.iter_mut().enumerate() {
        let val = h00 * g0.quantities[i]
            + h10_h * g0.slopes[i]
            + h01 * g1.quantities[i]
            + h11_h * g1.slopes[i];
        *slot = val.max(0.0);
    }
}
