//! Zero-dependency CLI (`survey`) for complex multistage survey inference (`survey-rs`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use survey_core::{
    calibrate, calibrate_replicates, post_stratify, rake, reg_term_test, svycoxph, svyglm, svymean,
    svyolr, svyquantile, svyratio, svytotal, CalibrationMethod, CalibrationOptions, CoxTies,
    CsvTable, DesignRef, GlmFamily, GlmLink, GlmVce, JsonValue, LonelyPsu, MeanTotalResult,
    OlrLink, QuantileMethod, RakingMargin, ReplicateDesign, ReplicateMethod, Result, StageSpec,
    SurveyDesign, SurveyError, SvyCoxphOptions, SvyGlmOptions, SvyOlrOptions,
};

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("survey error: {err}");
            ExitCode::from(1)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutFormat {
    Json,
    Csv,
}

fn run_cli() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err(SurveyError::InvalidSpec("missing subcommand".to_string()));
    }
    let cmd = args[1].as_str();
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        print_usage();
        return Ok(());
    }
    if cmd == "version" || cmd == "--version" {
        println!("survey {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let mut input_path: Option<String> = None;
    let mut csv_path: Option<String> = None;
    let mut format = OutFormat::Json;
    let mut threads: Option<usize> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                let p = args.get(i).ok_or_else(|| {
                    SurveyError::InvalidSpec("missing path after --input".to_string())
                })?;
                input_path = Some(p.clone());
            }
            "--csv" => {
                i += 1;
                let p = args.get(i).ok_or_else(|| {
                    SurveyError::InvalidSpec("missing path after --csv".to_string())
                })?;
                csv_path = Some(p.clone());
            }
            "--format" | "-f" => {
                i += 1;
                let f = args.get(i).ok_or_else(|| {
                    SurveyError::InvalidSpec("missing format after --format".to_string())
                })?;
                format = match f.as_str() {
                    "json" => OutFormat::Json,
                    "csv" => OutFormat::Csv,
                    other => {
                        return Err(SurveyError::InvalidSpec(format!(
                            "unknown --format '{other}' (expected json or csv)"
                        )))
                    }
                };
            }
            "--threads" | "-t" => {
                i += 1;
                let t = args.get(i).ok_or_else(|| {
                    SurveyError::InvalidSpec("missing count after --threads".to_string())
                })?;
                let parsed: usize = t.parse().map_err(|_| {
                    SurveyError::InvalidSpec(format!("invalid --threads value '{t}'"))
                })?;
                if parsed == 0 {
                    return Err(SurveyError::InvalidSpec(
                        "--threads must be >= 1".to_string(),
                    ));
                }
                threads = Some(parsed);
            }
            other => {
                return Err(SurveyError::InvalidSpec(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
        i += 1;
    }

    let raw = match input_path {
        Some(p) => fs::read_to_string(&p)
            .map_err(|e| SurveyError::ParseError(format!("cannot read '{p}': {e}")))?,
        None => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| SurveyError::ParseError(format!("failed reading stdin: {e}")))?;
            buf
        }
    };

    let root = JsonValue::parse(&raw)?;
    let obj = root.as_object()?;

    let csv_table = match csv_path {
        Some(p) => {
            let content = fs::read_to_string(&p)
                .map_err(|e| SurveyError::ParseError(format!("cannot read CSV '{p}': {e}")))?;
            Some(CsvTable::parse(&content)?)
        }
        None => match get_opt(obj, "csv") {
            Some(v) => Some(CsvTable::parse(v.as_str()?)?),
            None => None,
        },
    };

    match cmd {
        "mean" => handle_mean_total(obj, csv_table.as_ref(), false, threads, format),
        "total" => handle_mean_total(obj, csv_table.as_ref(), true, threads, format),
        "ratio" => handle_ratio(obj, csv_table.as_ref(), threads, format),
        "quantile" => handle_quantile(obj, csv_table.as_ref(), threads, format),
        "calibrate" => handle_calibrate(obj, csv_table.as_ref(), format),
        "repweights" => handle_repweights(obj, csv_table.as_ref(), format),
        "glm" => handle_glm(obj, csv_table.as_ref(), threads, format),
        "olr" => handle_olr(obj, csv_table.as_ref(), threads, format),
        "coxph" => handle_coxph(obj, csv_table.as_ref(), threads, format),
        other => Err(SurveyError::InvalidSpec(format!(
            "unknown subcommand '{other}'"
        ))),
    }
}

fn print_usage() {
    println!(
        "survey — Complex Multistage Survey Inference Engine\n\
         Usage:\n\
           survey <mean|total|ratio|quantile|calibrate|repweights|glm|olr|coxph> --input req.json [--csv data.csv] [--threads N] [--format json|csv]\n\
           survey version"
    );
}

fn get_opt<'a>(obj: &'a BTreeMap<String, JsonValue>, key: &str) -> Option<&'a JsonValue> {
    obj.get(key).filter(|v| !matches!(v, JsonValue::Null))
}

fn missing(s: &str) -> bool {
    let t = s.trim();
    matches!(t, "" | ".")
        || ["na", "nan", "null", "n/a"]
            .iter()
            .any(|v| t.eq_ignore_ascii_case(v))
}

struct ParsedData {
    observed: Option<Vec<bool>>,
    n: usize,
    num_cols: BTreeMap<String, Vec<f64>>,
    str_cols: BTreeMap<String, Vec<String>>,
}

impl ParsedData {
    fn from_request(obj: &BTreeMap<String, JsonValue>, csv_opt: Option<&CsvTable>) -> Result<Self> {
        let mut num_cols = BTreeMap::new();
        let mut str_cols = BTreeMap::new();
        let mut n = 0usize;

        let omit = get_opt(obj, "na_rm")
            .map(JsonValue::as_bool)
            .transpose()?
            .unwrap_or(false);
        let mut analysis = std::collections::BTreeSet::new();
        if omit {
            let mut add_columns =
                |fields: &BTreeMap<String, JsonValue>, keys: &[&str]| -> Result<()> {
                    for key in keys {
                        if let Some(val) = get_opt(fields, key) {
                            match val {
                                JsonValue::Array(items) => {
                                    for item in items {
                                        analysis.insert(item.as_str()?.to_string());
                                    }
                                }
                                _ => {
                                    analysis.insert(val.as_str()?.to_string());
                                }
                            }
                        }
                    }
                    Ok(())
                };
            add_columns(obj, &["var", "vars", "numerators", "denominators"])?;
            if let Some(m) = get_opt(obj, "model") {
                add_columns(
                    m.as_object()?,
                    &["response", "predictors", "time", "entry", "event"],
                )?;
            }
        }
        let mut observed: Option<Vec<bool>> = None;
        let mut labels = std::collections::BTreeSet::new();
        if let Some(d) = get_opt(obj, "design") {
            let design = d.as_object()?;
            let mut stages = vec![design];
            if let Some(items) = get_opt(design, "stages") {
                for item in items.as_array()? {
                    stages.push(item.as_object()?);
                }
            }
            for stage in stages {
                for key in ["ids_col", "psu_col", "cluster_col", "strata_col"] {
                    if let Some(name) = get_opt(stage, key) {
                        labels.insert(name.as_str()?);
                    }
                }
            }
        }
        if let Some(csv) = csv_opt {
            n = csv.n_rows;
            for (name, col) in &csv.columns {
                if labels.contains(name.as_str()) {
                    str_cols.insert(name.clone(), col.clone());
                }
                if analysis.contains(name) {
                    let mut nums = Vec::with_capacity(n);
                    for (i, item) in col.iter().enumerate() {
                        if missing(item) {
                            observed.get_or_insert_with(|| vec![true; n])[i] = false;
                            nums.push(0.);
                        } else {
                            nums.push(
                                item.trim()
                                    .parse::<f64>()
                                    .ok()
                                    .filter(|x| x.is_finite())
                                    .ok_or_else(|| {
                                        SurveyError::ParseError(format!(
                                            "invalid {name} at row {}",
                                            i + 1
                                        ))
                                    })?,
                            );
                        }
                    }
                    num_cols.insert(name.clone(), nums);
                } else if let Ok(nums) = csv.get_f64_col(name) {
                    num_cols.insert(name.clone(), nums);
                } else {
                    str_cols.insert(name.clone(), col.clone());
                }
            }
        }

        if let Some(data_val) = get_opt(obj, "data") {
            let data_obj = data_val.as_object()?;
            if let Some(cols_val) = get_opt(data_obj, "columns") {
                let cols_obj = cols_val.as_object()?;
                for (name, arr_val) in cols_obj {
                    let arr = arr_val.as_array()?;
                    if n == 0 {
                        n = arr.len();
                    } else if arr.len() != n {
                        return Err(SurveyError::DimensionMismatch(format!(
                            "column '{name}' length {} != n={n}",
                            arr.len()
                        )));
                    }
                    if num_cols.contains_key(name) || str_cols.contains_key(name) {
                        return Err(SurveyError::ParseError(format!("duplicate column {name}")));
                    }
                    if analysis.contains(name) {
                        let mut nums = Vec::with_capacity(n);
                        for (i, v) in arr.iter().enumerate() {
                            if matches!(v, JsonValue::Null)
                                || matches!(v,JsonValue::String(t) if missing(t))
                            {
                                observed.get_or_insert_with(|| vec![true; n])[i] = false;
                                nums.push(0.);
                            } else {
                                nums.push(v.as_f64()?);
                            }
                        }
                        num_cols.insert(name.clone(), nums);
                        continue;
                    }
                    let all_num = arr.iter().all(|v| matches!(v, JsonValue::Number(_)));
                    if all_num {
                        let mut v_num = Vec::with_capacity(arr.len());
                        for item in arr {
                            v_num.push(item.as_f64()?);
                        }
                        num_cols.insert(name.clone(), v_num);
                    } else {
                        let mut v_str = Vec::with_capacity(arr.len());
                        for item in arr {
                            v_str.push(item.as_label()?);
                        }
                        str_cols.insert(name.clone(), v_str);
                    }
                }
            }
        }

        if n == 0 {
            return Err(SurveyError::EmptyData(
                "no data columns provided in JSON or CSV".to_string(),
            ));
        }

        Ok(Self {
            observed,
            n,
            num_cols,
            str_cols,
        })
    }

    fn get_num(&self, name: &str) -> Result<&[f64]> {
        self.num_cols
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| SurveyError::ParseError(format!("missing numeric column '{name}'")))
    }

    fn get_str(&self, name: &str) -> Result<Vec<String>> {
        if let Some(col) = self.str_cols.get(name) {
            if col.iter().any(|v| missing(v)) {
                return Err(SurveyError::ParseError(format!("missing label in {name}")));
            }
            return Ok(col.clone());
        }
        if let Some(nums) = self.num_cols.get(name) {
            return Ok(nums
                .iter()
                .map(|&x| {
                    if (x - x.round()).abs() < 1e-12 && x.abs() < 1e15 {
                        format!("{}", x.round() as i64)
                    } else {
                        format!("{x}")
                    }
                })
                .collect());
        }
        Err(SurveyError::ParseError(format!("missing column '{name}'")))
    }
}

enum BuiltDesign {
    Taylor(SurveyDesign),
    Replicate(ReplicateDesign),
}

fn build_design_from_req(
    obj: &BTreeMap<String, JsonValue>,
    data: &ParsedData,
) -> Result<BuiltDesign> {
    let des_obj = obj
        .get("design")
        .ok_or_else(|| SurveyError::ParseError("missing 'design' object".to_string()))?
        .as_object()?;

    let weights: Vec<f64> = if let Some(w_col) = get_opt(des_obj, "weights_col") {
        data.get_num(w_col.as_str()?)?.to_vec()
    } else if let Some(w_arr) = get_opt(des_obj, "weights") {
        w_arr
            .as_array()?
            .iter()
            .map(|v| v.as_f64())
            .collect::<Result<Vec<f64>>>()?
    } else if let Some(p_col) = get_opt(des_obj, "probs_col") {
        let probs = data.get_num(p_col.as_str()?)?;
        probs
            .iter()
            .map(|&p| {
                if !p.is_finite() || p <= 0.0 || p > 1.0 {
                    Err(SurveyError::InvalidDesign(format!(
                        "invalid probability {p}"
                    )))
                } else {
                    Ok(1.0 / p)
                }
            })
            .collect::<Result<Vec<f64>>>()?
    } else {
        vec![1.0; data.n]
    };

    let nest = get_opt(des_obj, "nest")
        .map(|v| v.as_bool())
        .transpose()?
        .unwrap_or(true);
    let lonely_psu = match get_opt(des_obj, "lonely_psu") {
        Some(v) => LonelyPsu::from_str_name(v.as_str()?)?,
        None => LonelyPsu::Certainty,
    };

    let mut stages: Vec<StageSpec> = Vec::new();
    if let Some(st_val) = get_opt(des_obj, "stages") {
        for s_item in st_val.as_array()? {
            let s_obj = s_item.as_object()?;
            let clusters = match get_opt(s_obj, "cluster_col") {
                Some(v) => Some(data.get_str(v.as_str()?)?),
                None => None,
            };
            let strata = match get_opt(s_obj, "strata_col") {
                Some(v) => Some(data.get_str(v.as_str()?)?),
                None => None,
            };
            let fpc = match get_opt(s_obj, "fpc_col") {
                Some(v) => Some(data.get_num(v.as_str()?)?.to_vec()),
                None => None,
            };
            stages.push(StageSpec {
                clusters,
                strata,
                fpc,
            });
        }
    } else {
        let clusters = match get_opt(des_obj, "ids_col").or_else(|| get_opt(des_obj, "psu_col")) {
            Some(v) => Some(data.get_str(v.as_str()?)?),
            None => None,
        };
        let strata = match get_opt(des_obj, "strata_col") {
            Some(v) => Some(data.get_str(v.as_str()?)?),
            None => None,
        };
        let fpc = match get_opt(des_obj, "fpc_col") {
            Some(v) => Some(data.get_num(v.as_str()?)?.to_vec()),
            None => None,
        };
        stages.push(StageSpec {
            clusters,
            strata,
            fpc,
        });
    }

    let subpop_mask: Option<Vec<bool>> = if let Some(sp_col) = get_opt(obj, "subpop_col") {
        let vals = data.get_num(sp_col.as_str()?)?;
        Some(vals.iter().map(|&v| v != 0.0).collect())
    } else if let Some(sp_arr) = get_opt(obj, "subpop") {
        Some(
            sp_arr
                .as_array()?
                .iter()
                .map(|v| match v {
                    JsonValue::Bool(b) => Ok(*b),
                    JsonValue::Number(x) => Ok(*x != 0.0),
                    _ => Err(SurveyError::ParseError(
                        "subpop values must be boolean or numeric".to_string(),
                    )),
                })
                .collect::<Result<Vec<bool>>>()?,
        )
    } else {
        None
    };

    if weights.len() != data.n || subpop_mask.as_ref().is_some_and(|m| m.len() != data.n) {
        return Err(SurveyError::DimensionMismatch(
            "weights or subpop length differs from data".into(),
        ));
    }
    let subpop_mask = match (&data.observed, subpop_mask) {
        (Some(obs), Some(mut mask)) => {
            for (m, b) in mask.iter_mut().zip(obs) {
                *m &= *b;
            }
            Some(mask)
        }
        (Some(obs), None) => Some(obs.clone()),
        (_, mask) => mask,
    };
    let finish = |mut built: BuiltDesign| -> Result<BuiltDesign> {
        if let Some(cal) = get_opt(obj, "calibration") {
            built = apply_calibration_step(built, data, cal.as_object()?)?;
        }
        match (built, subpop_mask) {
            (BuiltDesign::Taylor(d), Some(m)) => Ok(BuiltDesign::Taylor(d.subpop(m)?)),
            (BuiltDesign::Replicate(d), Some(m)) => Ok(BuiltDesign::Replicate(d.subpop(m)?)),
            (d, None) => Ok(d),
        }
    };
    // Check if explicit replicate weight columns or replicate conversion is requested
    if let Some(rep_cols_names) = get_opt(des_obj, "repweights_cols") {
        let names = rep_cols_names.as_array()?;
        let mut rep_cols = Vec::with_capacity(names.len());
        for nm in names {
            rep_cols.push(data.get_num(nm.as_str()?)?.to_vec());
        }
        let scale = get_opt(des_obj, "scale")
            .map(|v| v.as_f64())
            .transpose()?
            .unwrap_or(1.0 / (rep_cols.len() as f64));
        let rscales = get_opt(des_obj, "rscales")
            .map(|v| {
                v.as_array()?
                    .iter()
                    .map(|x| x.as_f64())
                    .collect::<Result<Vec<f64>>>()
            })
            .transpose()?;
        let mse = get_opt(des_obj, "mse")
            .map(|v| v.as_bool())
            .transpose()?
            .unwrap_or(true);
        let degf = get_opt(des_obj, "degf")
            .map(|v| v.as_f64().map(|x| x.max(1.0) as usize))
            .transpose()?;
        return finish(BuiltDesign::Replicate(ReplicateDesign::from_explicit(
            weights, rep_cols, scale, rscales, mse, degf,
        )?));
    }
    let taylor = SurveyDesign::new(weights, stages, nest, lonely_psu)?;
    if let Some(rep_val) = get_opt(des_obj, "replicate") {
        let rep_obj = rep_val.as_object()?;
        let method = parse_rep_method(rep_obj)?;
        let mse = get_opt(rep_obj, "mse")
            .map(|v| v.as_bool())
            .transpose()?
            .unwrap_or(true);
        return finish(BuiltDesign::Replicate(ReplicateDesign::from_design(
            &taylor, method, mse,
        )?));
    }
    finish(BuiltDesign::Taylor(taylor))
}

fn parse_rep_method(rep_obj: &BTreeMap<String, JsonValue>) -> Result<ReplicateMethod> {
    let kind = rep_obj
        .get("type")
        .ok_or_else(|| SurveyError::InvalidSpec("missing replicate.type".to_string()))?
        .as_str()?
        .to_ascii_lowercase();
    match kind.as_str() {
        "brr" => Ok(ReplicateMethod::Brr),
        "fay" | "fay-brr" | "fay_brr" => {
            let rho = get_opt(rep_obj, "rho")
                .map(|v| v.as_f64())
                .transpose()?
                .unwrap_or(0.5);
            Ok(ReplicateMethod::FayBrr { rho })
        }
        "jk1" => Ok(ReplicateMethod::Jk1),
        "jkn" => Ok(ReplicateMethod::Jkn),
        "bootstrap" | "rw" | "rwyb" => {
            let integer = |key: &str, default: u64| -> Result<u64> {
                let Some(val) = get_opt(rep_obj, key) else {
                    return Ok(default);
                };
                let x = val.as_f64()?;
                if !(0.0..=9007199254740991.).contains(&x) || x.fract() != 0. {
                    return Err(SurveyError::InvalidSpec(format!(
                        "invalid bootstrap integer {key}"
                    )));
                }
                Ok(x as u64)
            };
            let replicates = integer("replicates", 200)? as usize;
            let seed = integer("seed", 20261231)?;
            Ok(ReplicateMethod::Bootstrap { replicates, seed })
        }
        other => Err(SurveyError::InvalidSpec(format!(
            "unknown replicate type '{other}'"
        ))),
    }
}

fn apply_calibration_step(
    design: BuiltDesign,
    data: &ParsedData,
    cal_obj: &BTreeMap<String, JsonValue>,
) -> Result<BuiltDesign> {
    let kind = get_opt(cal_obj, "type")
        .map(|v| Ok(v.as_str()?.to_ascii_lowercase()))
        .transpose()?
        .unwrap_or_else(|| "linear".to_string());

    let opts = CalibrationOptions {
        tol: get_opt(cal_obj, "tol")
            .map(|v| v.as_f64())
            .transpose()?
            .unwrap_or(1e-10),
        max_iter: get_opt(cal_obj, "max_iter")
            .map(|v| v.as_f64().map(|x| x.max(1.0) as usize))
            .transpose()?
            .unwrap_or(200),
    };

    match kind.as_str() {
        "post_stratify" | "poststratify" => {
            let col = cal_obj
                .get("strata_col")
                .ok_or_else(|| {
                    SurveyError::InvalidSpec("missing calibration.strata_col".to_string())
                })?
                .as_str()?;
            let strata = data.get_str(col)?;
            let tot_obj = cal_obj
                .get("population_totals")
                .ok_or_else(|| {
                    SurveyError::InvalidSpec("missing calibration.population_totals".to_string())
                })?
                .as_object()?;
            let mut targets = BTreeMap::new();
            for (k, v) in tot_obj {
                targets.insert(k.clone(), v.as_f64()?);
            }
            let BuiltDesign::Taylor(d) = design else {
                return Err(SurveyError::InvalidSpec(
                    "post-stratification requires Taylor design".into(),
                ));
            };
            Ok(BuiltDesign::Taylor(
                post_stratify(&d, &strata, &targets)?.design,
            ))
        }
        "rake" => {
            let margins_arr = cal_obj
                .get("margins")
                .ok_or_else(|| SurveyError::InvalidSpec("missing calibration.margins".to_string()))?
                .as_array()?;
            let mut margins = Vec::with_capacity(margins_arr.len());
            for m in margins_arr {
                let mo = m.as_object()?;
                let col = mo
                    .get("col")
                    .ok_or_else(|| SurveyError::InvalidSpec("missing margin.col".to_string()))?
                    .as_str()?;
                let labels = data.get_str(col)?;
                let t_obj = mo
                    .get("totals")
                    .ok_or_else(|| SurveyError::InvalidSpec("missing margin.totals".to_string()))?
                    .as_object()?;
                let mut targets = BTreeMap::new();
                for (k, v) in t_obj {
                    targets.insert(k.clone(), v.as_f64()?);
                }
                margins.push(RakingMargin { labels, targets });
            }
            let BuiltDesign::Taylor(d) = design else {
                return Err(SurveyError::InvalidSpec(
                    "IPF requires Taylor design".into(),
                ));
            };
            Ok(BuiltDesign::Taylor(rake(&d, &margins, opts)?.design))
        }
        "linear" | "greg" | "raking" | "logit" => {
            let method = match kind.as_str() {
                "linear" | "greg" => CalibrationMethod::Linear,
                "raking" => CalibrationMethod::Raking,
                "logit" => {
                    let lower = get_opt(cal_obj, "lower")
                        .map(|v| v.as_f64())
                        .transpose()?
                        .unwrap_or(0.2);
                    let upper = get_opt(cal_obj, "upper")
                        .map(|v| v.as_f64())
                        .transpose()?
                        .unwrap_or(5.0);
                    CalibrationMethod::Logit { lower, upper }
                }
                _ => CalibrationMethod::Linear,
            };
            let cols_arr = cal_obj
                .get("cols")
                .ok_or_else(|| SurveyError::InvalidSpec("missing calibration.cols".to_string()))?
                .as_array()?;
            let tot_arr = cal_obj
                .get("totals")
                .ok_or_else(|| SurveyError::InvalidSpec("missing calibration.totals".to_string()))?
                .as_array()?;
            let k = cols_arr.len();
            let mut col_slices = Vec::with_capacity(k);
            for c in cols_arr {
                col_slices.push(data.get_num(c.as_str()?)?);
            }
            let totals = tot_arr
                .iter()
                .map(|v| v.as_f64())
                .collect::<Result<Vec<f64>>>()?;
            let mut x_mat = vec![0.0; data.n * k];
            for i in 0..data.n {
                for j in 0..k {
                    x_mat[i * k + j] = col_slices[j][i];
                }
            }
            match design {
                BuiltDesign::Taylor(d) => Ok(BuiltDesign::Taylor(
                    calibrate(&d, &x_mat, k, &totals, None, method, opts)?.design,
                )),
                BuiltDesign::Replicate(r) => Ok(BuiltDesign::Replicate(calibrate_replicates(
                    &r, &x_mat, k, &totals, None, method, opts,
                )?)),
            }
        }
        other => Err(SurveyError::InvalidSpec(format!(
            "unknown calibration type '{other}'"
        ))),
    }
}

fn handle_mean_total(
    obj: &BTreeMap<String, JsonValue>,
    csv_opt: Option<&CsvTable>,
    is_total: bool,
    threads: Option<usize>,
    format: OutFormat,
) -> Result<()> {
    let data = ParsedData::from_request(obj, csv_opt)?;
    let built = build_design_from_req(obj, &data)?;
    let vars_arr = obj
        .get("vars")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'vars' array".to_string()))?
        .as_array()?;
    let mut names = Vec::with_capacity(vars_arr.len());
    let mut cols = Vec::with_capacity(vars_arr.len());
    for v in vars_arr {
        let nm = v.as_str()?.to_string();
        cols.push(data.get_num(&nm)?);
        names.push(nm);
    }
    let level = get_opt(obj, "level")
        .map(|v| v.as_f64())
        .transpose()?
        .unwrap_or(0.95);

    let res = match &built {
        BuiltDesign::Taylor(d) => {
            if is_total {
                svytotal(DesignRef::Taylor(d), &cols, &names, level)?
            } else {
                svymean(DesignRef::Taylor(d), &cols, &names, level)?
            }
        }
        BuiltDesign::Replicate(r) => {
            if is_total {
                svytotal(DesignRef::Replicate(r, threads), &cols, &names, level)?
            } else {
                svymean(DesignRef::Replicate(r, threads), &cols, &names, level)?
            }
        }
    };
    emit_mean_total(&res, format)
}

fn emit_mean_total(res: &MeanTotalResult, format: OutFormat) -> Result<()> {
    match format {
        OutFormat::Csv => {
            println!("variable,estimate,std_error,ci_low,ci_high,deff,deft,degf");
            for i in 0..res.names.len() {
                let df = res.deff[i].map_or(String::new(), |v| format!("{v:.8}"));
                let dt = res.deft[i].map_or(String::new(), |v| format!("{v:.8}"));
                println!(
                    "{},{},{},{},{},{},{},{}",
                    res.names[i],
                    res.estimates[i],
                    res.std_errors[i],
                    res.ci_low[i],
                    res.ci_high[i],
                    df,
                    dt,
                    res.degf
                );
            }
        }
        OutFormat::Json => {
            let mut m = BTreeMap::new();
            m.insert(
                "names".to_string(),
                JsonValue::Array(
                    res.names
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            );
            m.insert("estimates".to_string(), num_arr(&res.estimates));
            m.insert("std_errors".to_string(), num_arr(&res.std_errors));
            m.insert("vcov".to_string(), num_arr(&res.vcov));
            m.insert("ci_low".to_string(), num_arr(&res.ci_low));
            m.insert("ci_high".to_string(), num_arr(&res.ci_high));
            m.insert(
                "deff".to_string(),
                JsonValue::Array(
                    res.deff
                        .iter()
                        .map(|o| o.map_or(JsonValue::Null, JsonValue::Number))
                        .collect(),
                ),
            );
            m.insert(
                "deft".to_string(),
                JsonValue::Array(
                    res.deft
                        .iter()
                        .map(|o| o.map_or(JsonValue::Null, JsonValue::Number))
                        .collect(),
                ),
            );
            m.insert("degf".to_string(), JsonValue::Number(res.degf as f64));
            m.insert(
                "domain_n".to_string(),
                JsonValue::Number(res.domain_n as f64),
            );
            m.insert(
                "domain_total_weight".to_string(),
                JsonValue::Number(res.domain_total_weight),
            );
            println!("{}", JsonValue::Object(m).to_json_pretty());
        }
    }
    Ok(())
}

fn handle_ratio(
    obj: &BTreeMap<String, JsonValue>,
    csv_opt: Option<&CsvTable>,
    threads: Option<usize>,
    format: OutFormat,
) -> Result<()> {
    let data = ParsedData::from_request(obj, csv_opt)?;
    let built = build_design_from_req(obj, &data)?;
    let num_arr_val = obj
        .get("numerators")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'numerators'".to_string()))?
        .as_array()?;
    let den_arr_val = obj
        .get("denominators")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'denominators'".to_string()))?
        .as_array()?;
    if num_arr_val.len() != den_arr_val.len() || num_arr_val.is_empty() {
        return Err(SurveyError::DimensionMismatch(
            "numerators and denominators must have equal non-zero length".to_string(),
        ));
    }
    let mut nums = Vec::with_capacity(num_arr_val.len());
    let mut dens = Vec::with_capacity(den_arr_val.len());
    let mut names = Vec::with_capacity(num_arr_val.len());
    for (nv, dv) in num_arr_val.iter().zip(den_arr_val.iter()) {
        let ns = nv.as_str()?;
        let ds = dv.as_str()?;
        nums.push(data.get_num(ns)?);
        dens.push(data.get_num(ds)?);
        names.push(format!("{ns}/{ds}"));
    }
    let level = get_opt(obj, "level")
        .map(|v| v.as_f64())
        .transpose()?
        .unwrap_or(0.95);
    let res = match &built {
        BuiltDesign::Taylor(d) => svyratio(DesignRef::Taylor(d), &nums, &dens, &names, level)?,
        BuiltDesign::Replicate(r) => svyratio(
            DesignRef::Replicate(r, threads),
            &nums,
            &dens,
            &names,
            level,
        )?,
    };
    match format {
        OutFormat::Csv => {
            println!("ratio,estimate,std_error,ci_low,ci_high,degf");
            for i in 0..res.names.len() {
                println!(
                    "{},{},{},{},{},{}",
                    res.names[i],
                    res.estimates[i],
                    res.std_errors[i],
                    res.ci_low[i],
                    res.ci_high[i],
                    res.degf
                );
            }
        }
        OutFormat::Json => {
            let mut m = BTreeMap::new();
            m.insert(
                "names".to_string(),
                JsonValue::Array(
                    res.names
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            );
            m.insert("estimates".to_string(), num_arr(&res.estimates));
            m.insert("std_errors".to_string(), num_arr(&res.std_errors));
            m.insert("vcov".to_string(), num_arr(&res.vcov));
            m.insert("ci_low".to_string(), num_arr(&res.ci_low));
            m.insert("ci_high".to_string(), num_arr(&res.ci_high));
            m.insert("degf".to_string(), JsonValue::Number(res.degf as f64));
            println!("{}", JsonValue::Object(m).to_json_pretty());
        }
    }
    Ok(())
}

fn handle_quantile(
    obj: &BTreeMap<String, JsonValue>,
    csv_opt: Option<&CsvTable>,
    threads: Option<usize>,
    format: OutFormat,
) -> Result<()> {
    let data = ParsedData::from_request(obj, csv_opt)?;
    let built = build_design_from_req(obj, &data)?;
    let var_name = obj
        .get("var")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'var'".to_string()))?
        .as_str()?;
    let y = data.get_num(var_name)?;
    let probs = obj
        .get("probs")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'probs' array".to_string()))?
        .as_array()?
        .iter()
        .map(|v| v.as_f64())
        .collect::<Result<Vec<f64>>>()?;
    let method = match get_opt(obj, "method") {
        Some(v) => match v.as_str()?.to_ascii_lowercase().as_str() {
            "woodruff" => QuantileMethod::Woodruff,
            "exact" => QuantileMethod::Exact,
            other => {
                return Err(SurveyError::InvalidSpec(format!(
                    "unknown quantile method '{other}' (expected woodruff or exact)"
                )))
            }
        },
        None => QuantileMethod::Woodruff,
    };
    let level = get_opt(obj, "level")
        .map(|v| v.as_f64())
        .transpose()?
        .unwrap_or(0.95);
    let res = match &built {
        BuiltDesign::Taylor(d) => svyquantile(DesignRef::Taylor(d), y, &probs, method, level)?,
        BuiltDesign::Replicate(r) => {
            svyquantile(DesignRef::Replicate(r, threads), y, &probs, method, level)?
        }
    };
    match format {
        OutFormat::Csv => {
            println!("prob,estimate,std_error,ci_low,ci_high,degf");
            for e in &res.entries {
                println!(
                    "{},{},{},{},{},{}",
                    e.prob, e.estimate, e.std_error, e.ci_low, e.ci_high, res.degf
                );
            }
        }
        OutFormat::Json => {
            let mut m = BTreeMap::new();
            m.insert(
                "method".to_string(),
                JsonValue::String(match res.method {
                    QuantileMethod::Woodruff => "woodruff".to_string(),
                    QuantileMethod::Exact => "exact".to_string(),
                }),
            );
            m.insert("level".to_string(), JsonValue::Number(res.level));
            m.insert("degf".to_string(), JsonValue::Number(res.degf as f64));
            let entries: Vec<JsonValue> = res
                .entries
                .iter()
                .map(|e| {
                    let mut em = BTreeMap::new();
                    em.insert("prob".to_string(), JsonValue::Number(e.prob));
                    em.insert("estimate".to_string(), JsonValue::Number(e.estimate));
                    em.insert("std_error".to_string(), JsonValue::Number(e.std_error));
                    em.insert("ci_low".to_string(), JsonValue::Number(e.ci_low));
                    em.insert("ci_high".to_string(), JsonValue::Number(e.ci_high));
                    JsonValue::Object(em)
                })
                .collect();
            m.insert("entries".to_string(), JsonValue::Array(entries));
            println!("{}", JsonValue::Object(m).to_json_pretty());
        }
    }
    Ok(())
}

fn handle_calibrate(
    obj: &BTreeMap<String, JsonValue>,
    csv_opt: Option<&CsvTable>,
    format: OutFormat,
) -> Result<()> {
    let data = ParsedData::from_request(obj, csv_opt)?;
    let built = build_design_from_req(obj, &data)?;
    let cal_design = match built {
        BuiltDesign::Taylor(d) => d,
        BuiltDesign::Replicate(_) => {
            return Err(SurveyError::InvalidSpec(
                "calibrate subcommand operates on a Taylor SurveyDesign (put calibration inside design pipeline for replicate models)".to_string(),
            ))
        }
    };
    let w = cal_design.weights();
    match format {
        OutFormat::Csv => {
            println!("row,calibrated_weight");
            for (idx, &wt) in w.iter().enumerate() {
                println!("{idx},{wt}");
            }
        }
        OutFormat::Json => {
            let mut m = BTreeMap::new();
            m.insert("n".to_string(), JsonValue::Number(w.len() as f64));
            m.insert("weights".to_string(), num_arr(w));
            let total_w: f64 = w.iter().sum();
            m.insert("total_weight".to_string(), JsonValue::Number(total_w));
            println!("{}", JsonValue::Object(m).to_json_pretty());
        }
    }
    Ok(())
}

fn handle_repweights(
    obj: &BTreeMap<String, JsonValue>,
    csv_opt: Option<&CsvTable>,
    format: OutFormat,
) -> Result<()> {
    let data = ParsedData::from_request(obj, csv_opt)?;
    let built = build_design_from_req(obj, &data)?;
    let rep = match built {
        BuiltDesign::Replicate(r) => r,
        BuiltDesign::Taylor(d) => {
            let rep_obj = obj
                .get("replicate")
                .ok_or_else(|| {
                    SurveyError::InvalidSpec("missing 'replicate' specification".to_string())
                })?
                .as_object()?;
            let method = parse_rep_method(rep_obj)?;
            let mse = get_opt(rep_obj, "mse")
                .map(|v| v.as_bool())
                .transpose()?
                .unwrap_or(true);
            ReplicateDesign::from_design(&d, method, mse)?
        }
    };

    let cols = rep.to_explicit_columns()?;
    match format {
        OutFormat::Csv => {
            let mut hdr = String::from("row,base_weight");
            for r in 0..cols.len() {
                hdr.push_str(&format!(",rep_{r}"));
            }
            println!("{hdr}");
            for i in 0..rep.len() {
                let mut line = format!("{i},{}", rep.weights()[i]);
                for col in &cols {
                    line.push_str(&format!(",{}", col[i]));
                }
                println!("{line}");
            }
        }
        OutFormat::Json => {
            let mut m = BTreeMap::new();
            m.insert("n_obs".to_string(), JsonValue::Number(rep.len() as f64));
            m.insert("n_reps".to_string(), JsonValue::Number(rep.n_reps() as f64));
            m.insert("scale".to_string(), JsonValue::Number(rep.scale()));
            m.insert("rscales".to_string(), num_arr(rep.rscales()));
            m.insert("degf".to_string(), JsonValue::Number(rep.degf() as f64));
            let col_json: Vec<JsonValue> = cols.iter().map(|c| num_arr(c)).collect();
            m.insert("repweights".to_string(), JsonValue::Array(col_json));
            println!("{}", JsonValue::Object(m).to_json_pretty());
        }
    }
    Ok(())
}

fn handle_glm(
    obj: &BTreeMap<String, JsonValue>,
    csv_opt: Option<&CsvTable>,
    threads: Option<usize>,
    format: OutFormat,
) -> Result<()> {
    let data = ParsedData::from_request(obj, csv_opt)?;
    let built = build_design_from_req(obj, &data)?;
    let model = obj
        .get("model")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model' object".to_string()))?
        .as_object()?;

    let y_col = model
        .get("response")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model.response'".to_string()))?
        .as_str()?;
    let y = data.get_num(y_col)?;
    let pred_arr = model
        .get("predictors")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model.predictors'".to_string()))?
        .as_array()?;
    let add_intercept = get_opt(model, "intercept")
        .map(|v| v.as_bool())
        .transpose()?
        .unwrap_or(true);

    let (x_mat, p, coef_names) = build_design_matrix(&data, pred_arr, add_intercept)?;

    let family = match get_opt(model, "family") {
        Some(v) => GlmFamily::from_str_name(v.as_str()?)?,
        None => GlmFamily::Gaussian,
    };
    let link = match get_opt(model, "link") {
        Some(v) => Some(GlmLink::from_str_name(v.as_str()?)?),
        None => None,
    };
    let level = get_opt(model, "level")
        .map(|v| v.as_f64())
        .transpose()?
        .unwrap_or(0.95);
    let kind = get_opt(model, "vce")
        .map(JsonValue::as_str)
        .transpose()?
        .unwrap_or("design")
        .to_ascii_lowercase();
    let vce = match kind.as_str() {
        "design" => GlmVce::Design,
        "hc0" => GlmVce::Hc0,
        "hc1" => GlmVce::Hc1,
        "hc2" => GlmVce::Hc2,
        "hc3" => GlmVce::Hc3,
        "crv1" => GlmVce::Crv1,
        "crv2" => GlmVce::Crv2,
        "crv3" => GlmVce::Crv3,
        "hac" => {
            let lag = get_opt(model, "lags")
                .ok_or_else(|| SurveyError::InvalidSpec("HAC requires model.lags".into()))?
                .as_f64()?;
            if lag < 0. || lag.fract() != 0. {
                return Err(SurveyError::InvalidSpec(
                    "expected nonnegative integer HAC lag".into(),
                ));
            }
            GlmVce::Hac(lag as usize)
        }
        _ => return Err(SurveyError::InvalidSpec(format!("unknown VCE {kind}"))),
    };
    let opts = SvyGlmOptions {
        vce,
        family,
        link,
        level,
        ..SvyGlmOptions::default()
    };

    let fit = match &built {
        BuiltDesign::Taylor(d) => svyglm(
            DesignRef::Taylor(d),
            y,
            &x_mat,
            data.n,
            p,
            &coef_names,
            &opts,
        )?,
        BuiltDesign::Replicate(r) => svyglm(
            DesignRef::Replicate(r, threads),
            y,
            &x_mat,
            data.n,
            p,
            &coef_names,
            &opts,
        )?,
    };

    if !fit.omitted.is_empty() && get_opt(obj, "tests").is_some() {
        return Err(SurveyError::InvalidSpec(format!(
            "remove aliased columns before indexed tests: {:?}",
            fit.omitted
        )));
    }
    let mut tests_out = Vec::new();
    if let Some(tests_val) = get_opt(obj, "tests") {
        for t_item in tests_val.as_array()? {
            let t_obj = t_item.as_object()?;
            let idx_arr = t_obj
                .get("indices")
                .ok_or_else(|| SurveyError::InvalidSpec("test missing 'indices'".to_string()))?
                .as_array()?;
            let indices: Vec<usize> = idx_arr
                .iter()
                .map(|v| v.as_f64().map(|x| x as usize))
                .collect::<Result<Vec<usize>>>()?;
            let use_lrt = get_opt(t_obj, "method")
                .map(|v| Ok(v.as_str()?.eq_ignore_ascii_case("lrt")))
                .transpose()?
                .unwrap_or(false);
            tests_out.push(reg_term_test(&fit, &indices, use_lrt)?);
        }
    }

    match format {
        OutFormat::Csv => {
            println!("term,estimate,std_error,t_value,p_value,ci_low,ci_high");
            for j in 0..fit.coefficients.len() {
                println!(
                    "{},{},{},{},{},{},{}",
                    fit.coef_names[j],
                    fit.coefficients[j],
                    fit.std_errors[j],
                    fit.t_values[j],
                    fit.p_values[j],
                    fit.ci_low[j],
                    fit.ci_high[j]
                );
            }
        }
        OutFormat::Json => {
            let mut m = BTreeMap::new();
            m.insert(
                "family".to_string(),
                JsonValue::String(fit.family.as_str().to_string()),
            );
            m.insert(
                "link".to_string(),
                JsonValue::String(fit.link.as_str().to_string()),
            );
            m.insert(
                "coef_names".to_string(),
                JsonValue::Array(
                    fit.coef_names
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            );
            m.insert(
                "omitted".into(),
                JsonValue::Array(fit.omitted.iter().cloned().map(JsonValue::String).collect()),
            );
            m.insert("vce".into(), JsonValue::String(kind));
            m.insert(
                "rank".into(),
                JsonValue::Number(fit.coefficients.len() as f64),
            );
            m.insert("coefficients".to_string(), num_arr(&fit.coefficients));
            m.insert("std_errors".to_string(), num_arr(&fit.std_errors));
            m.insert("vcov".to_string(), num_arr(&fit.vcov));
            m.insert("t_values".to_string(), num_arr(&fit.t_values));
            m.insert("p_values".to_string(), num_arr(&fit.p_values));
            m.insert("ci_low".to_string(), num_arr(&fit.ci_low));
            m.insert("ci_high".to_string(), num_arr(&fit.ci_high));
            m.insert("dispersion".to_string(), JsonValue::Number(fit.dispersion));
            m.insert("deviance".to_string(), JsonValue::Number(fit.deviance));
            m.insert(
                "null_deviance".to_string(),
                JsonValue::Number(fit.null_deviance),
            );
            m.insert("degf".to_string(), JsonValue::Number(fit.degf as f64));
            m.insert(
                "n_active".to_string(),
                JsonValue::Number(fit.n_active as f64),
            );
            m.insert(
                "iterations".to_string(),
                JsonValue::Number(fit.iterations as f64),
            );
            if !tests_out.is_empty() {
                let t_json: Vec<JsonValue> = tests_out
                    .iter()
                    .map(|t| {
                        let mut tm = BTreeMap::new();
                        tm.insert("method".to_string(), JsonValue::String(t.method.clone()));
                        tm.insert("f_statistic".to_string(), JsonValue::Number(t.f_statistic));
                        tm.insert(
                            "chi2_statistic".to_string(),
                            JsonValue::Number(t.chi2_statistic),
                        );
                        tm.insert("df_num".to_string(), JsonValue::Number(t.df_num));
                        tm.insert("df_den".to_string(), JsonValue::Number(t.df_den as f64));
                        tm.insert("p_value".to_string(), JsonValue::Number(t.p_value));
                        tm.insert(
                            "p_value_chi2".to_string(),
                            JsonValue::Number(t.p_value_chi2),
                        );
                        tm.insert("mean_deff".to_string(), JsonValue::Number(t.mean_deff));
                        tm.insert("eigenvalues".to_string(), num_arr(&t.eigenvalues));
                        JsonValue::Object(tm)
                    })
                    .collect();
                m.insert("tests".to_string(), JsonValue::Array(t_json));
            }
            println!("{}", JsonValue::Object(m).to_json_pretty());
        }
    }
    Ok(())
}

fn handle_olr(
    obj: &BTreeMap<String, JsonValue>,
    csv_opt: Option<&CsvTable>,
    threads: Option<usize>,
    format: OutFormat,
) -> Result<()> {
    let data = ParsedData::from_request(obj, csv_opt)?;
    let built = build_design_from_req(obj, &data)?;
    let model = obj
        .get("model")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model' object".to_string()))?
        .as_object()?;

    let y_col = model
        .get("response")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model.response'".to_string()))?
        .as_str()?;
    let y_raw = data.get_num(y_col)?;
    let mut y_cat = Vec::with_capacity(data.n);
    let mut max_c = 0usize;
    for (i, &v) in y_raw.iter().enumerate() {
        if v < 0.0 || (v - v.round()).abs() > 1e-9 {
            return Err(SurveyError::InvalidSpec(format!(
                "svyolr response at row {i} must be a non-negative integer category, got {v}"
            )));
        }
        let c = v.round() as usize;
        if c > max_c {
            max_c = c;
        }
        y_cat.push(c);
    }
    let n_categories = get_opt(model, "n_categories")
        .map(|v| v.as_f64().map(|x| x as usize))
        .transpose()?
        .unwrap_or(max_c + 1);

    let pred_arr = model
        .get("predictors")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model.predictors'".to_string()))?
        .as_array()?;
    let (x_mat, p, coef_names) = build_design_matrix(&data, pred_arr, false)?;

    let link = match get_opt(model, "link") {
        Some(v) => OlrLink::from_str_name(v.as_str()?)?,
        None => OlrLink::Logistic,
    };
    let level = get_opt(model, "level")
        .map(|v| v.as_f64())
        .transpose()?
        .unwrap_or(0.95);
    let opts = SvyOlrOptions {
        link,
        level,
        ..SvyOlrOptions::default()
    };

    let fit = match &built {
        BuiltDesign::Taylor(d) => svyolr(
            DesignRef::Taylor(d),
            &y_cat,
            n_categories,
            &x_mat,
            data.n,
            p,
            &coef_names,
            &opts,
        )?,
        BuiltDesign::Replicate(r) => svyolr(
            DesignRef::Replicate(r, threads),
            &y_cat,
            n_categories,
            &x_mat,
            data.n,
            p,
            &coef_names,
            &opts,
        )?,
    };

    match format {
        OutFormat::Csv => {
            println!("param,estimate,std_error,t_value,p_value,ci_low,ci_high");
            let mut all_names = fit.coef_names.clone();
            all_names.extend(fit.threshold_names.clone());
            for (j, name) in all_names.iter().enumerate().take(fit.all_params.len()) {
                println!(
                    "{},{},{},{},{},{},{}",
                    name,
                    fit.all_params[j],
                    fit.std_errors[j],
                    fit.t_values[j],
                    fit.p_values[j],
                    fit.ci_low[j],
                    fit.ci_high[j]
                );
            }
        }
        OutFormat::Json => {
            let mut m = BTreeMap::new();
            m.insert(
                "link".to_string(),
                JsonValue::String(fit.link.as_str().to_string()),
            );
            m.insert(
                "coef_names".to_string(),
                JsonValue::Array(
                    fit.coef_names
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            );
            m.insert(
                "threshold_names".to_string(),
                JsonValue::Array(
                    fit.threshold_names
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            );
            m.insert("coefficients".to_string(), num_arr(&fit.coefficients));
            m.insert("thresholds".to_string(), num_arr(&fit.thresholds));
            m.insert("all_params".to_string(), num_arr(&fit.all_params));
            m.insert("std_errors".to_string(), num_arr(&fit.std_errors));
            m.insert("vcov".to_string(), num_arr(&fit.vcov));
            m.insert("t_values".to_string(), num_arr(&fit.t_values));
            m.insert("p_values".to_string(), num_arr(&fit.p_values));
            m.insert(
                "log_likelihood".to_string(),
                JsonValue::Number(fit.log_likelihood),
            );
            m.insert("deviance".to_string(), JsonValue::Number(fit.deviance));
            m.insert("degf".to_string(), JsonValue::Number(fit.degf as f64));
            println!("{}", JsonValue::Object(m).to_json_pretty());
        }
    }
    Ok(())
}

fn handle_coxph(
    obj: &BTreeMap<String, JsonValue>,
    csv_opt: Option<&CsvTable>,
    threads: Option<usize>,
    format: OutFormat,
) -> Result<()> {
    let data = ParsedData::from_request(obj, csv_opt)?;
    let built = build_design_from_req(obj, &data)?;
    let model = obj
        .get("model")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model' object".to_string()))?
        .as_object()?;

    let time_col = model
        .get("time")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model.time'".to_string()))?
        .as_str()?;
    let event_col = model
        .get("event")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model.event'".to_string()))?
        .as_str()?;
    let time = data.get_num(time_col)?;
    let ev_raw = data.get_num(event_col)?;
    if ev_raw.iter().any(|&v| v != 0. && v != 1.) {
        return Err(SurveyError::InvalidSpec("Cox event must be 0 or 1".into()));
    }
    let event: Vec<bool> = ev_raw.iter().map(|&v| v != 0.0).collect();
    let entry: Option<Vec<f64>> = match get_opt(model, "entry") {
        Some(v) => Some(data.get_num(v.as_str()?)?.to_vec()),
        None => None,
    };

    let pred_arr = model
        .get("predictors")
        .ok_or_else(|| SurveyError::InvalidSpec("missing 'model.predictors'".to_string()))?
        .as_array()?;
    let (x_mat, p, coef_names) = build_design_matrix(&data, pred_arr, false)?;

    let ties = match get_opt(model, "ties") {
        Some(v) => CoxTies::from_str_name(v.as_str()?)?,
        None => CoxTies::Efron,
    };
    let level = get_opt(model, "level")
        .map(|v| v.as_f64())
        .transpose()?
        .unwrap_or(0.95);
    let opts = SvyCoxphOptions {
        ties,
        level,
        ..SvyCoxphOptions::default()
    };

    let fit = match &built {
        BuiltDesign::Taylor(d) => svycoxph(
            DesignRef::Taylor(d),
            time,
            &event,
            entry.as_deref(),
            &x_mat,
            data.n,
            p,
            &coef_names,
            &opts,
        )?,
        BuiltDesign::Replicate(r) => svycoxph(
            DesignRef::Replicate(r, threads),
            time,
            &event,
            entry.as_deref(),
            &x_mat,
            data.n,
            p,
            &coef_names,
            &opts,
        )?,
    };

    match format {
        OutFormat::Csv => {
            println!("term,coef,hazard_ratio,std_error,t_value,p_value,ci_low,ci_high");
            for j in 0..fit.coefficients.len() {
                println!(
                    "{},{},{},{},{},{},{},{}",
                    fit.coef_names[j],
                    fit.coefficients[j],
                    fit.hazard_ratios[j],
                    fit.std_errors[j],
                    fit.t_values[j],
                    fit.p_values[j],
                    fit.ci_low[j],
                    fit.ci_high[j]
                );
            }
        }
        OutFormat::Json => {
            let mut m = BTreeMap::new();
            m.insert(
                "ties".to_string(),
                JsonValue::String(fit.ties.as_str().to_string()),
            );
            m.insert(
                "coef_names".to_string(),
                JsonValue::Array(
                    fit.coef_names
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            );
            m.insert("coefficients".to_string(), num_arr(&fit.coefficients));
            m.insert("hazard_ratios".to_string(), num_arr(&fit.hazard_ratios));
            m.insert("std_errors".to_string(), num_arr(&fit.std_errors));
            m.insert("naive_vcov".to_string(), num_arr(&fit.naive_vcov));
            m.insert("vcov".to_string(), num_arr(&fit.vcov));
            m.insert("t_values".to_string(), num_arr(&fit.t_values));
            m.insert("p_values".to_string(), num_arr(&fit.p_values));
            m.insert("ci_low".to_string(), num_arr(&fit.ci_low));
            m.insert("ci_high".to_string(), num_arr(&fit.ci_high));
            m.insert(
                "log_likelihood".to_string(),
                JsonValue::Number(fit.log_likelihood),
            );
            m.insert(
                "null_log_likelihood".to_string(),
                JsonValue::Number(fit.null_log_likelihood),
            );
            m.insert("degf".to_string(), JsonValue::Number(fit.degf as f64));
            m.insert(
                "n_events".to_string(),
                JsonValue::Number(fit.n_events as f64),
            );
            println!("{}", JsonValue::Object(m).to_json_pretty());
        }
    }
    Ok(())
}

fn build_design_matrix(
    data: &ParsedData,
    pred_arr: &[JsonValue],
    add_intercept: bool,
) -> Result<(Vec<f64>, usize, Vec<String>)> {
    let mut cols: Vec<&[f64]> = Vec::with_capacity(pred_arr.len());
    let mut names = Vec::with_capacity(pred_arr.len() + usize::from(add_intercept));
    if add_intercept {
        names.push("(Intercept)".to_string());
    }
    for pv in pred_arr {
        let nm = pv.as_str()?;
        cols.push(data.get_num(nm)?);
        names.push(nm.to_string());
    }
    let p = names.len();
    let mut x_mat = vec![0.0; data.n * p];
    for i in 0..data.n {
        let mut offset = 0usize;
        if add_intercept {
            x_mat[i * p] = 1.0;
            offset = 1;
        }
        for (j, col) in cols.iter().enumerate() {
            x_mat[i * p + offset + j] = col[i];
        }
    }
    Ok((x_mat, p, names))
}

fn num_arr(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Number(v)).collect())
}
