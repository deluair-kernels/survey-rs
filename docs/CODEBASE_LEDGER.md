# survey-rs codebase ledger

## 2026-12-31 | Design and numerical conventions

- `survey-core` and `survey-cli` use safe standard-library Rust. Survey matrices are row-major. Replicate weights are column-oriented. Taylor subpopulations keep out-of-domain rows with zero influence. Numeric missingness is opt-in via `na_rm`.
- One-stage certainty/remove designs aggregate dense cluster IDs directly. Other designs use recursive stratum and PSU totals. `GroupedMean` is a separate sorted, one-stage, with-replacement kernel. Its plan caches design information only.
- Multistage bootstrap factors use the [svrep construction](https://github.com/bschneidr/svrep/blob/main/R/make_bootstrap_weights.R) for simple random sampling. With prior inclusion probability P and current fraction f the multinomial perturbation is scaled by sqrt((1−f)P/(2−P)). Each replicate gets its own deterministic seed. Earlier bootstrap streams are not bit-compatible.
- CRV2 and CRV3 use a coefficient-space leverage decomposition. Independent verification uses a thin SVD of observation blocks and explicit delete-cluster fits. HAC uses active input order.

## 2026-12-31 | Resolved

- High. The GLM normal equations failed on aliased columns and iteration exhaustion could return a fit. Weighted Householder QR now reports aliases and IRLS reports convergence failures. The original binary test fixture is perfectly separated and now checks rejection.
- High. A missing outcome could reclassify an entire CSV column. Complete cases now intersect the user domain. CSV cluster and stratum labels retain leading zeros. Replicate calibration now operates on every replicate and preserves domains.
- High. Generated bootstrap weights ignored later FPC stages. The new sampler processes each conditional stage. BRR rejects arbitrary splits of unpaired strata. Jackknife storage no longer grows quadratically with the number of PSUs.
- Medium. Exact quantile inversion assumed monotone test acceptance. It now visits every distinct value. Cox risk sets reuse sorted exit blocks and entry order across fits, avoiding repeated scans at each event.
- Medium. The previous timing receipt used generated observations and machine-specific engine labels. The replacement stores sorted-input hashes, host and compiler versions, raw samples, kernel and wall medians, and absolute discrepancies.

## 2026-12-31 | Verification and limits

- [Empirical receipt](../benchmarks/results.json) covers NHANES, the California two-stage API sample, 49 daily industry series and the R survival heart example. Regenerate tables with `benchmarks.run_benchmarks.tables`. Numerical comparisons and bootstrap simulation error are checked separately in `validate`.
- Medium, open. The large NumPy comparison missed the requested 10× kernel threshold. Hardware load can change the relative ordering of Rust and Clang. No speed threshold is enforced by the local numerical gate.
- Medium, open. OLR and Cox require estimable predictor sets. Alternative GLM covariance formulas have empirical reference comparisons for Gaussian identity fits. Nonlinear alternatives use the final working model and have no equivalent reference check here.
- Medium, open. Exact quantile inversion can be expensive with many distinct values. Explicit replicate export and calibrated output require memory proportional to observations times replicates. The generated bootstrap is limited to equal probabilities within each conditional stratum.
- No hosted workflows. Local verification uses `scripts/verify.sh`. The original Rust and cross-language fixtures remain separate from the empirical timing workloads.
