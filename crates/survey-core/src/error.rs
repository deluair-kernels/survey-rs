//! Error types for `survey-core`.

use std::fmt;

/// Result alias using [`SurveyError`].
pub type Result<T> = std::result::Result<T, SurveyError>;

/// Errors returned by complex survey design, calibration, and estimation routines.
#[derive(Debug, Clone, PartialEq)]
pub enum SurveyError {
    /// Input vectors, matrices, or design columns have mismatched dimensions.
    DimensionMismatch(String),
    /// Dataset or active subpopulation is empty.
    EmptyData(String),
    /// Survey design specification (weights, strata, PSU, FPC, lonely PSU) is invalid.
    InvalidDesign(String),
    /// Model specification, calibration bounds, or options are invalid.
    InvalidSpec(String),
    /// Numerical solver or matrix decomposition encountered singularity or non-finite values.
    NumericalFailure(String),
    /// Iterative optimizer (calibration, IRLS, OLR, Cox PH) failed to converge.
    ConvergenceFailure(String),
    /// JSON or CSV parsing error.
    ParseError(String),
}

impl fmt::Display for SurveyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::EmptyData(msg) => write!(f, "empty data: {msg}"),
            Self::InvalidDesign(msg) => write!(f, "invalid survey design: {msg}"),
            Self::InvalidSpec(msg) => write!(f, "invalid specification: {msg}"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
        }
    }
}

impl std::error::Error for SurveyError {}
