# survey-rs

General-purpose complex multistage survey inference engine (Lumley 2004/2010) in pure `std` Rust (`#![forbid(unsafe_code)]`, zero external crate dependencies).

Designed as a high-speed, zero-dependency replacement for R `survey` / `srvyr`, Stata `svy:`, and SAS `PROC SURVEY*`.

## Capabilities

- **Complex multistage survey designs (`SurveyDesign`)**:
  - Arbitrary nested sampling stages (`stages`: PSU, SSU, etc.) with finite population corrections (`FPC` via population sizes $N_h$ or sampling fractions $f_h$) and recursive Lumley `svyrecvar` Taylor linearization.
  - Lonely-PSU variance policies: `Certainty`, `Remove`, `Adjust`, and `Average`.
  - Exact subpopulation domain estimation (`subpop`) preserving the full survey design, all strata/PSUs, and full design degrees of freedom.
- **Streaming & parallel replicate-weight engines (`ReplicateDesign`)**:
  - `BRR` (Sylvester & Paley Hadamard construction), `Fay-BRR` ($\rho \in [0, 1)$), `JK1` (unstratified delete-1 jackknife), `JKn` (stratified delete-1 jackknife with FPC), and `Bootstrap` (Rao-Wu-Yue-Beaumont rescaled bootstrap with FPC).
  - Compact PSU-multiplier streaming and explicit replicate-weight support, parallelized across replicates via `std::thread::scope` (configurable via `--threads`).
- **Deville-Särndal (1992) calibration & post-stratification**:
  - `Linear` (GREG), `Raking` (exponential Newton-Raphson + multi-margin IPF `rake`), and bounded `Logit` calibration (`l < g_i < u`).
  - `post_stratify` onto known population stratum counts, Taylor calibration residual projections, and parallel replicate-weight recalibration (`calibrate_replicates`).
- **Descriptive & regression estimators**:
  - `svymean`, `svytotal`, `svyratio`, `DEFF` / `DEFT`, and `svyquantile` (`Woodruff` and `Exact` test-inversion CIs).
  - `svyglm` (`Gaussian`, `Binomial`, `Poisson`, `Quasibinomial`, `Quasipoisson`, `Gamma`) with Taylor sandwich & replicate VCEs plus Rao-Scott Wald and Working-LRT tests (`reg_term_test` with Satterthwaite generalized design-effect eigenvalues).
  - `svyolr` (proportional odds / cumulative link ordered `Logistic`, `Probit`, `CLogLog`).
  - `svycoxph` (`Breslow` & `Efron` tie handling, optional delayed entry, and Binder/Lin survey-weighted score-residual Taylor & replicate VCEs).

## Workspace Layout

- `crates/survey-core`: Pure `std` library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/survey-cli`: Zero-dependency `survey` CLI (`mean`, `total`, `ratio`, `quantile`, `calibrate`, `repweights`, `glm`, `olr`, `coxph`, `version`)
- `tests/`: Cross-language parity tests (`test_parity.py`) verifying against R (`stats::glm`, `MASS::polr`, `survival::coxph`) and independent Python/NumPy multistage Taylor `svyrecvar`
- `benchmarks/`: Deterministic multistage survey data generator and parity/scale benchmark runner (`results.json`)
- `scripts/verify.sh`: Local CI gate (zero `.github/workflows`, zero-leakage scan, `fmt`, `clippy -D warnings`, `cargo test --release`, `ruff`, `pytest`, idempotent `--check` benchmark verification)

## CLI Usage

```bash
cargo build --release -p survey-cli
./target/release/survey mean --input request.json --format json
./target/release/survey glm --input request.json --csv data.csv --threads 1 --format json
./target/release/survey olr --input request.json --format json
./target/release/survey coxph --input request.json --format json
```

## Measured Parity & Scale Benchmark

Evaluated on `N = 50,400` observations across `63` strata x `2` PSUs/stratum with `64` Hadamard BRR replicate weights fitting `svyglm(binomial/logit)` on Apple Silicon (`primary_host: "m5"`). Numerical parity is verified on `N = 2,100` against independent Python/NumPy multistage `svyrecvar` + BRR IRLS and R `stats::glm`, `MASS::polr`, and `survival::coxph`:

| Engine | Benchmarked Workload | Threads | Median Time (ms) | Peak RSS (MiB) | Speedup vs Py / R | Max Abs Diff |
|---|---|---:|---:|---:|---:|---:|
| `survey` (`rust_m5`, release) | 64-replicate BRR `svyglm(binomial/logit)` via `std::thread::scope` | 10 | 93.262 | 89.328 | 6.61x / 46.25x | 4.534e-09 |
| `survey` (`rust_m5_1t`, release) | 64-replicate BRR `svyglm(binomial/logit)` (`--threads 1`) | 1 | 494.025 | 62.859 | 1.25x / 8.73x | 4.534e-09 |
| Python (`numpy`) | 64-replicate BRR binomial/logit IRLS in NumPy | 1 | 616.580 | 97.344 | 1.00x / 6.99x | reference |
| R (`stats::glm.fit`) | 64-replicate BRR `glm.fit(binomial)` in R stats | 1 | 4312.976 | 169.797 | 0.14x / 1.00x | reference |

- **Linear Taylor parity (`svymean` vs Python):** `1.599e-14` max absolute difference.
- **Nonlinear GLM/OLR/Cox/BRR parity (Rust vs Python/R):** `4.534e-09` max absolute difference (`7.981e-09` max relative difference).
- **Thread-count disclosure:** `rust_m5` uses `std::thread::scope` across `std::thread::available_parallelism()` (`10` on the measurement host), while `rust_m5_1t` pins `--threads 1` explicitly alongside single-threaded Python/NumPy and R `stats::glm.fit`.

## Local Verification

```bash
./scripts/verify.sh
```
