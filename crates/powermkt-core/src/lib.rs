//! # `powermkt-core`
//!
//! Pure base Rust library for wholesale electricity market power estimation and
//! equilibrium analysis with **zero external dependencies** and strict IEEE-754 `f64`
//! numerical discipline.
//!
//! ## Core Methods
//! - [`bbw`]: Borenstein, Bushnell & Wolak (2002, AER) competitive benchmark
//!   marginal-cost stack, Monte Carlo forced-outage simulation, three-way markup
//!   decomposition (production cost, inframarginal/scarcity rents, oligopoly rents),
//!   elastic-demand deadweight loss, and circular moving-block bootstrap standard errors.
//! - [`pivotal`]: Pivotal Supplier Index (PSI), Residual Supply Index (RSI),
//!   joint `k`-pivotal / Three-Pivotal-Supplier (TPS), HHI, and contract-adjusted
//!   Bushnell, Mansur & Saravia (2008, AER) market screens across 8,760 hours.
//! - [`sfe`]: Klemperer & Meyer (1989, Econometrica) and Green & Newbery (1992, JPE)
//!   asymmetric Supply Function Equilibrium (SFE) analytical linear benchmark and
//!   adaptive Dormand-Prince RK45(4) ODE solver.
//! - [`cournot`]: Transmission-constrained Cournot-Nash oligopoly equilibrium
//!   (Hobbs 2001; Metzler, Hobbs & Pang 2003) with linearized DC-OPF PTDF matrices,
//!   exact monotone LCP (Lemke / PGS), and damped iterative best-response.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bbw;
pub mod cournot;
pub mod error;
pub mod io;
pub mod linalg;
pub mod pivotal;
pub mod rng;
pub mod sfe;
pub mod types;

pub use bbw::{
    BbwBootstrapSummary, BbwConfig, BbwEstimator, BbwHourResult, BbwInferenceSummary,
    BbwProductiveInefficiency, BbwSummary, OutageMode, StackTieConvention,
};
pub use cournot::{
    CournotConfig, CournotFirmResult, CournotLineResult, CournotModel, CournotNodeResult,
    CournotSolution, CournotSolver, CournotSolverMethod, NetworkNode, TransmissionLine,
    TransmissionNetwork,
};
pub use error::{PowermktError, Result};
pub use io::{
    build_fleet_from_eia_csvs, format_csv, load_fleet_csv, load_market_hours_csv, parse_csv,
    read_csv_file, CsvOptions, CsvTable, EiaFleetBuildConfig, JsonValue,
};
pub use linalg::{
    axpy_unrolled_4, bfgs_minimize, bivariate_normal_cdf, brent_root, chi2_cdf, chi2_inv_cdf,
    dot_unrolled_4, empirical_quantile_sorted, erf, erfc, f_cdf, f_inv_cdf, ln_gamma, log_sum_exp,
    newton_raphson_system, normal_cdf, normal_inv_cdf, regularized_incomplete_beta,
    regularized_lower_gamma, rk45_integrate, solve_lcp, solve_lp, student_t_cdf, student_t_inv_cdf,
    sum_sq_unrolled_4, sum_unrolled_4, two_sided_t_pvalue, two_sided_z_pvalue, BfgsConfig,
    BfgsSolution, CholeskyFactorization, CompensatedSum, CsrMatrix, DenseMatrix, LcpConfig,
    LcpMethod, LcpProblem, LcpSolution, LpProblem, LpSolution, LuFactorization, OlsFit,
    QrFactorization, Rk45Config, Rk45Solution, Rk45Step, SymmetricEigen, WelfordStats,
};
pub use pivotal::{
    CapacityBasis, ConcentrationRegime, FirmPivotalStats, HourlyScreenResult, MarketScreenSummary,
    PivotalAnalyzer, PivotalConfig, PivotalDiagnostics, QuantileSummary,
};
pub use rng::{SplitMix64, Xoshiro256StarStar};
pub use sfe::{
    SfeBoundaryCondition, SfeClearingOutcome, SfeConfig, SfeDemandSpec, SfeFirmSpec, SfeGridPoint,
    SfeSolution, SfeSolver, TrajectoryTermination,
};
pub use types::{Firm, Fleet, FuelType, GeneratorUnit, MarketHour, PrimeMover};
