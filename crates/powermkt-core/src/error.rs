//! Error types for `powermkt-core`.
//!
//! All library entry points return [`Result<T>`] and never panic via `unwrap()`
//! or `expect()`.

use std::fmt;

/// Result alias using [`PowermktError`].
pub type Result<T> = std::result::Result<T, PowermktError>;

/// Structured error enumeration for all validation, numerical, solver, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum PowermktError {
    /// A required input collection or slice was empty.
    EmptyInput {
        /// Human-readable description of the missing input.
        context: &'static str,
    },
    /// Two arrays, vectors, or matrix dimensions did not match.
    DimensionMismatch {
        /// Expected size.
        expected: usize,
        /// Observed size.
        actual: usize,
        /// Context describing the mismatch.
        context: &'static str,
    },
    /// A scalar parameter violated its mathematical domain.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Offending numeric value.
        value: f64,
        /// Explanation of the required domain.
        reason: &'static str,
    },
    /// A structural or economic domain invariant was violated.
    InvalidDomain {
        /// Detailed explanation of the invariant violation.
        message: String,
    },
    /// A non-finite (`NaN` or `±Inf`) floating-point value was encountered.
    NonFiniteValue {
        /// Field or array name.
        context: &'static str,
        /// Element index (0 for scalar inputs).
        index: usize,
        /// Observed non-finite value.
        value: f64,
    },
    /// Duplicate entity identifier found where uniqueness is required.
    DuplicateId {
        /// Entity kind (e.g., `"firm"`, `"generator"`, `"bus"`).
        entity: &'static str,
        /// Duplicate identifier value.
        id: String,
    },
    /// A cross-reference pointed to an entity that does not exist.
    UnknownReference {
        /// Referenced entity kind.
        entity: &'static str,
        /// Missing identifier value.
        id: String,
    },
    /// An optimization, complementarity, or dispatch problem is infeasible.
    InfeasibleProblem {
        /// Model or solver name.
        context: &'static str,
        /// Reason for infeasibility.
        detail: String,
    },
    /// A linear system or susceptance matrix is singular or rank-deficient.
    SingularMatrix {
        /// Context where factorization failed.
        context: &'static str,
        /// Row/column index of the near-zero pivot.
        pivot_row: usize,
        /// Absolute magnitude of the offending pivot.
        pivot_abs: f64,
    },
    /// An iterative solver failed to achieve the requested tolerance within the iteration budget.
    NonConvergence {
        /// Name of the iterative algorithm.
        algorithm: &'static str,
        /// Number of iterations executed.
        iterations: usize,
        /// Final achieved residual norm.
        residual: f64,
        /// Target convergence tolerance.
        tolerance: f64,
    },
    /// Adaptive ODE integration encountered a singularity, step underflow, or invalid state.
    OdeIntegrationFailed {
        /// Context within the SFE solver.
        context: &'static str,
        /// Step number at failure.
        step: usize,
        /// Independent variable (price) at failure.
        position: f64,
        /// Failure details.
        detail: String,
    },
    /// Available generation capacity was insufficient and no price cap was configured.
    InsufficientCapacity {
        /// Hour index where the shortfall occurred.
        hour: usize,
        /// Residual demand (MW).
        demand_mw: f64,
        /// Total available dispatchable capacity (MW).
        available_mw: f64,
    },
    /// CSV or text parsing failure.
    ParseError {
        /// 1-based line number.
        line: usize,
        /// 1-based column or field index.
        column: usize,
        /// Parse error message.
        message: String,
    },
    /// Filesystem or stream I/O error.
    IoError {
        /// File path or operation description.
        context: String,
        /// Underlying OS error message.
        message: String,
    },
    /// Feature stubbed out in the current architectural scaffold.
    NotImplemented {
        /// Name of the unimplemented algorithm or entry point.
        feature: &'static str,
    },
}

impl PowermktError {
    /// Wrap a [`std::io::Error`] with a human-readable context string.
    pub fn from_io(context: impl Into<String>, err: std::io::Error) -> Self {
        Self::IoError {
            context: context.into(),
            message: err.to_string(),
        }
    }

    /// Validate that a floating-point value is finite, returning [`PowermktError::NonFiniteValue`] otherwise.
    pub fn check_finite(value: f64, context: &'static str, index: usize) -> Result<f64> {
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Self::NonFiniteValue {
                context,
                index,
                value,
            })
        }
    }
}

impl fmt::Display for PowermktError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { context } => write!(f, "empty input: {context}"),
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidParameter {
                name,
                value,
                reason,
            } => write!(f, "invalid parameter `{name}` = {value}: {reason}"),
            Self::InvalidDomain { message } => write!(f, "invalid domain: {message}"),
            Self::NonFiniteValue {
                context,
                index,
                value,
            } => write!(f, "non-finite value in {context}[{index}]: {value}"),
            Self::DuplicateId { entity, id } => write!(f, "duplicate {entity} id `{id}`"),
            Self::UnknownReference { entity, id } => {
                write!(f, "unknown {entity} reference `{id}`")
            }
            Self::InfeasibleProblem { context, detail } => {
                write!(f, "infeasible problem in {context}: {detail}")
            }
            Self::SingularMatrix {
                context,
                pivot_row,
                pivot_abs,
            } => write!(
                f,
                "singular matrix in {context} at pivot {pivot_row} (|pivot| = {pivot_abs:.3e})"
            ),
            Self::NonConvergence {
                algorithm,
                iterations,
                residual,
                tolerance,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual {residual:.3e} > tol {tolerance:.3e})"
            ),
            Self::OdeIntegrationFailed {
                context,
                step,
                position,
                detail,
            } => write!(
                f,
                "ODE integration failed in {context} at step {step} (p = {position:.6}): {detail}"
            ),
            Self::InsufficientCapacity {
                hour,
                demand_mw,
                available_mw,
            } => write!(
                f,
                "insufficient capacity at hour {hour}: demand {demand_mw:.3} MW > available {available_mw:.3} MW"
            ),
            Self::ParseError {
                line,
                column,
                message,
            } => write!(f, "parse error at line {line}, col {column}: {message}"),
            Self::IoError { context, message } => write!(f, "I/O error ({context}): {message}"),
            Self::NotImplemented { feature } => write!(f, "not yet implemented: {feature}"),
        }
    }
}

impl std::error::Error for PowermktError {}
