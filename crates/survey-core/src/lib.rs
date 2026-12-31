//! Pure `std` complex multistage survey inference engine (`survey-rs`, Lumley 2004/2010):
//! stratified multistage PSU designs with FPC and lonely-PSU adjustments, exact subpopulation
//! domain variance, streaming replicate-weight engines (BRR, Fay's BRR, JK1, JKn,
//! Rao-Wu-Yue-Beaumont bootstrap), Deville-Särndal calibration (GREG, raking, logit),
//! `post_stratify`, `svymean`, `svytotal`, `svyratio`, `svyquantile` (Woodruff & exact),
//! `svyglm` with Rao-Scott Wald/LRT, `svyolr`, and `svycoxph`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod calibration;
pub mod coxph;
pub mod csv;
pub mod design;
pub mod error;
pub mod estimators;
pub mod glm;
pub mod grouped;
pub use grouped::GroupedMean;
pub mod json;
pub mod math;
pub mod olr;
pub mod replicate;

pub use calibration::{
    calibrate, calibrate_replicates, calibrate_weights, post_stratify, rake, CalibratedDesign,
    CalibrationMethod, CalibrationOptions, RakingMargin,
};
pub use coxph::{svycoxph, CoxTies, SvyCoxphFit, SvyCoxphOptions};
pub use csv::CsvTable;
pub use design::{CalibrationProjection, LonelyPsu, StageSpec, SurveyDesign};
pub use error::{Result, SurveyError};
pub use estimators::{
    svymean, svyquantile, svyratio, svytotal, DesignRef, MeanTotalResult, QuantileEntry,
    QuantileMethod, QuantileResult, RatioResult,
};
pub use glm::{
    reg_term_test, svyglm, GlmFamily, GlmLink, RegTermTestResult, SvyGlmFit, SvyGlmOptions,
};
pub use json::JsonValue;
pub use olr::{svyolr, OlrLink, SvyOlrFit, SvyOlrOptions};
pub use replicate::{ReplicateDesign, ReplicateMethod};

mod qr;
mod robust;
pub use robust::GlmVce;
