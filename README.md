# survey-rs

Design-based estimates for stratified, clustered samples in Rust. The `survey-core` library and the `survey` command use only the standard library and forbid unsafe Rust.

## Run the examples

From the repository root, build the CLI and estimate the weighted proportion with a recorded high-cholesterol indicator in the 2009–2010 NHANES extract.

```sh
cargo build --release -p survey-cli
target/release/survey mean --csv data/nhanes.csv --format json <<'JSON'
{
  "design": {"weights_col":"WTMEC2YR","psu_col":"SDMVPSU","strata_col":"SDMVSTRA"},
  "vars": ["HI_CHOL"],
  "na_rm": true
}
JSON
```

The estimated share with `HI_CHOL = 1` among respondents with a recorded value is **11.2143%**. The Taylor standard error is **0.5446 percentage points**. The 95% t interval is **10.0598% to 12.3688%**, using 16 design degrees of freedom. The JKn standard error is 0.5450 percentage points. All 31 nested PSUs in 15 strata contribute. The 745 missing outcomes are excluded from the numerator and denominator. This analysis makes no adjustment for item nonresponse beyond the supplied weights.

For a two-stage mean, specify a sampling unit and a population size or fraction at each stage.

```sh
target/release/survey mean --csv data/apiclus2.csv --format json <<'JSON'
{
  "design": {
    "weights_col":"pw",
    "stages":[
      {"cluster_col":"dnum","fpc_col":"fpc1"},
      {"cluster_col":"snum","fpc_col":"fpc2"}
    ]
  },
  "vars":["api00"]
}
JSON
```

For a survey logit with stratified delete-one replication, use the same design columns with a replicate specification.

```sh
target/release/survey glm --csv data/nhanes.csv --threads 4 --format json <<'JSON'
{
  "design": {
    "weights_col":"WTMEC2YR","psu_col":"SDMVPSU","strata_col":"SDMVSTRA",
    "replicate":{"type":"jkn","mse":true}
  },
  "model":{"family":"quasibinomial","response":"HI_CHOL","predictors":["RIAGENDR"]},
  "na_rm":true
}
JSON
```

Requests also accept `--input request.json` and inline `data.columns` arrays. Numeric analysis fields are strict by default. With `na_rm`, blank CSV cells, a period, NA, NaN, N/A, null and JSON null exclude the row from the common analysis domain. Use JSON strings for NaN markers. The mask intersects `subpop_col` or `subpop` and preserves the original design for variance estimation. Supply complete design and calibration columns.

## Empirical results and timings

The [data manifest](data/MANIFEST.md) records the input series, dates and SHA-256 hashes. The school mean uses the two-stage design above. The stress workload stacks all 49 daily industry returns on each of 6,748 dates. Returns are decimals, with unit weights, dates as clusters and years as strata. That SE illustrates the computational workload only. It does not account for serial dependence.

| Data | Rows | Mean | Taylor SE |
|---|---:|---:|---:|
| NHANES HI_CHOL | 7,846 | 0.1121429563 | 0.0054458397 |
| School API score | 126 | 670.8118081181 | 30.0990273768 |
| Industry-day return | 330,652 | 0.0004674416 | 0.0001488933 |

| Data | Engine | Kernel ms | Wall ms | Kernel / Rust | Mean error | SE error |
|---|---|---:|---:|---:|---:|---:|
| NHANES | Rust | 0.001583 | 4.226 | 1.00× | 0.000e+00 | 0.000e+00 |
| NHANES | Clang | 0.002458 | 3.852 | 1.55× | 0.000e+00 | 0.000e+00 |
| NHANES | NumPy | 0.031062 | 44.301 | 19.62× | 5.551e-17 | 7.806e-18 |
| NHANES | R | 2.494097 | 473.293 | 1575.05× | 2.220e-16 | 7.806e-18 |
| NHANES | Stata | 33.500000 | 706.644 | 21155.67× | 2.776e-16 | 7.806e-18 |
| FF49 | Rust | 0.046520 | 26.143 | 1.00× | 0.000e+00 | 0.000e+00 |
| FF49 | Clang | 0.051437 | 40.413 | 1.11× | 0.000e+00 | 0.000e+00 |
| FF49 | NumPy | 0.315792 | 99.032 | 6.79× | 1.193e-18 | 0.000e+00 |
| FF49 | R | 132.035017 | 1387.026 | 2838.21× | 1.621e-17 | 5.421e-20 |
| FF49 | Stata | 143.000000 | 1046.954 | 3073.91× | 3.903e-18 | 1.897e-19 |

The [measurement receipt](benchmarks/results.json) contains ten samples per engine and workload. Each round rotates engine order. The Apple M4 host has 10 CPU cores and 16 GiB of memory. The runs used rustc 1.101.0 with native CPU targeting and fat LTO, Apple Clang 21.0.0 with `-O3 -mcpu=native`, Python 3.12.13 with NumPy 2.6.0, R 4.6.2 with survey 4.5, and StataNow 19.5 SE.

Each engine reads the same sorted CSV for a weighted mean and a with-replacement stratified Taylor SE. The NHANES timing input contains observed responses only. The full CLI analysis independently retains the original design. Kernel times start after loading and design setup. Rust uses `GroupedMean::estimate` and C uses the same blocked reductions and cached weight totals. NumPy performs a dot product and grouped linearization. R times `svymean` and SE extraction. Stata wraps `svy: mean` in timer 1. R and Stata include their estimation command overhead.

Wall times include process startup, input, design construction, computation and exit. They exclude compilation and common CSV preparation. The Rust executable here is the library benchmark driver. The table gives medians and the ratio of each kernel median to Rust's. Errors are the largest absolute differences from the Rust reference across runs. Microsecond timings are sensitive to clock resolution and system load.

Rust had the lowest median kernel time on both inputs in this run. Clang had the lowest NHANES wall time. The FF49 kernel speedup over NumPy fell short of the 10× target. These comparisons apply only to this estimator and these inputs.

## Inference choices

- `SurveyDesign` compiles nested cluster and stratum labels. Taylor recursion uses the stage sampling fraction to scale lower-stage contributions. A missing FPC implies with-replacement sampling at that stage. Singleton policies are certainty (default), remove, adjust and average.
- `mean`, `total`, `ratio` and `quantile` support Taylor or replicate designs. Exact quantile mode scans all distinct thresholds and reports the envelope of accepted points including the estimate. The test uses a t reference distribution. It provides no finite-sample coverage guarantee. Woodruff inversion avoids the full scan.
- BRR and Fay require two PSUs per non-certainty stratum. JK1 discards stratification. Use JKn for stratified designs. The [Rao-Wu-Yue-Beaumont method](https://bschneidr.github.io/svrep/reference/make_rwyb_bootstrap_weights.html) supports nested simple random sampling with stage fractions. PPS designs require externally prepared replicate weights. Explicit weights support per-column scales and supplied degrees of freedom.
- Calibration supports GREG, exponential raking and bounded logit. These methods recalibrate each replicate when requested. Post-stratification and iterative proportional fitting of categorical margins use Taylor designs. Explicit export and recalibration materialize output weight columns.
- `glm` supports Gaussian, binomial, Poisson, quasi-binomial, quasi-Poisson and Gamma families. Column-scaled pivoted QR identifies aliased predictors. JSON reports `rank` and `omitted`. Remove aliases before requesting indexed Wald or working likelihood ratio tests. Working likelihood ratios use a Satterthwaite approximation.
- The default `model.vce` is `design`. Alternatives are `hc0` through `hc3`, `crv1` through `crv3`, and `hac` with integer `model.lags`. These replace survey variance adjustments. Cluster methods use first-stage PSUs. CRV2 and CRV3 adjust leverage on the weighted working scale. CRV3 uses the full-fit center and the (G−1)/G multiplier. HAC uses Bartlett weights in active input order. The alternatives cannot be combined with replicate designs.
- `olr` fits ordered logistic, probit and complementary log-log models. `coxph` handles delayed entry on (entry, exit] intervals, Breslow and Efron ties. These models require full-rank predictors. The CLI uses column lists, with no R formula interpreter or srvyr-style data transformation layer.

## Local verification

Run `./scripts/verify.sh` on macOS with Rust, Clang, uv, R (survey, survival and MASS), a licensed Stata SE executable and a Python environment containing NumPy, SciPy and statsmodels. Set `STATA`, `RSCRIPT` and `SURVEY_PYTHON` to override the local defaults. Verification reruns the five engines, checks receipt arithmetic and README tables, and leaves the committed measurements unchanged. To collect a new receipt run `python benchmarks/run_benchmarks.py` in the scientific environment.

The parity gate uses an absolute tolerance of 1e-10 for the receipt comparisons. It includes R survey estimates, an independent paired-stratum BRR and Fay logit calculation, weighted regression covariance checks, and delayed-entry Cox fits against R survival. The two-stage bootstrap comparison is stochastic. With 16,384 seeded replicates its total SE differed from the Taylor reference by 0.842%. Single-threaded and four-threaded estimates agreed exactly. Existing generated fixtures cover additional model and input edge cases.
