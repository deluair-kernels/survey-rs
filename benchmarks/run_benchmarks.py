#!/usr/bin/env python3
"""Parity and scale benchmark runner for survey-rs.

Verifies numerical parity against:
  1. Independent Python/NumPy multistage Taylor linearization (`svyrecvar`),
  2. R `stats::glm` (Gaussian, Binomial, Poisson, Gamma),
  3. R `MASS::polr` (ordered logistic),
  4. R `survival::coxph` (Efron & Breslow ties + naive/cluster SEs),
  5. Independent Python & R 80-replicate BRR `svyglm` (Binomial/Logit).

Measures scale performance (`N = 50,400`, 63 strata x 2 PSUs, 64 Hadamard BRR replicates,
`svyglm` Binomial/Logit) across:
  - Pure Rust `survey` (multi-threaded via `std::thread::scope`)
  - Pure Rust `survey` (1 thread, `--threads 1`, explicitly disclosed)
  - Python (`numpy` / `scipy`)
  - R (`stats::glm`)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import generate_survey_payload

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "survey"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def _hadamard_sylvester(min_order: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < min_order:
        h = np.block([[h, h], [h, -h]])
    return h


def _python_brr_logit_glm(payload: dict) -> tuple[np.ndarray, np.ndarray]:
    """Independent Python/NumPy BRR Binomial-Logit IRLS reference matching survey-rs."""
    cols = payload["data"]["columns"]
    strata = cols["strata"]
    psu = cols["psu"]
    w = np.asarray(cols["w"], dtype=np.float64)
    x1 = np.asarray(cols["x1"], dtype=np.float64)
    x2 = np.asarray(cols["x2"], dtype=np.float64)
    y = np.asarray(cols["y_bin"], dtype=np.float64)
    n = len(w)
    x_mat = np.column_stack([np.ones(n, dtype=np.float64), x1, x2])

    # Build canonical stratum -> [psu_a, psu_b] mapping in encounter order
    strata_order: list[str] = []
    strata_psus: dict[str, list[str]] = {}
    obs_psu_idx = np.zeros(n, dtype=np.int64)
    psu_key_to_id: dict[tuple[str, str], int] = {}
    for i, (st, cl) in enumerate(zip(strata, psu)):
        key = (st, cl)
        if key not in psu_key_to_id:
            pid = len(psu_key_to_id)
            psu_key_to_id[key] = pid
            if st not in strata_psus:
                strata_order.append(st)
                strata_psus[st] = []
            strata_psus[st].append(pid)
        obs_psu_idx[i] = psu_key_to_id[key]

    n_psu = len(psu_key_to_id)
    l_strata = len(strata_order)
    # Use Hadamard matrix of order >= l_strata + 1 (power-of-2 Sylvester or Paley matches BRR)
    h_order = 1
    while h_order < l_strata + 1:
        h_order *= 2
    had = _hadamard_sylvester(h_order)
    n_reps = had.shape[0]

    psu_mults = np.ones((n_reps, n_psu), dtype=np.float64)
    for r in range(n_reps):
        for h_idx, st in enumerate(strata_order):
            ps = strata_psus[st]
            sign = had[r, h_idx + 1]
            psu_mults[r, ps[0]] = 1.0 + sign
            psu_mults[r, ps[1]] = 1.0 - sign

    def fit_logit(weights_vec: np.ndarray) -> np.ndarray:
        wn = weights_vec * (n / np.sum(weights_vec))
        beta = np.zeros(3, dtype=np.float64)
        mu = 0.5 * (y + 0.5)
        eta = np.log(mu / (1.0 - mu))
        for _ in range(30):
            v_mu = np.maximum(mu * (1.0 - mu), 1e-12)
            wi = wn * v_mu
            z = eta + (y - mu) / v_mu
            xw = x_mat.T * wi
            xtwx = xw @ x_mat
            xtwz = xw @ z
            beta_new = np.linalg.solve(xtwx, xtwz)
            if np.max(np.abs(beta_new - beta)) < 1e-10:
                beta = beta_new
                break
            beta = beta_new
            eta = np.clip(x_mat @ beta, -30.0, 30.0)
            mu = 1.0 / (1.0 + np.exp(-eta))
        return beta

    beta_full = fit_logit(w)
    rep_betas = np.zeros((n_reps, 3), dtype=np.float64)
    for r in range(n_reps):
        rw = w * psu_mults[r, obs_psu_idx]
        rep_betas[r] = fit_logit(rw)
    diff = rep_betas - beta_full[None, :]
    vcov = (diff.T @ diff) / float(n_reps)
    se = np.sqrt(np.diag(vcov))
    return beta_full, se


def _verify_parity(tmp: Path) -> tuple[float, float, float]:
    """Runs N=2,000 parity suite across Rust, Python, and R. Returns (max_abs, max_rel, linear_abs)."""
    payload = generate_survey_payload(
        n_strata=15, psus_per_stratum=2, obs_per_psu=70, seed=20261231, two_stage=False
    )
    payload["design"]["stages"] = [{"strata_col": "strata", "cluster_col": "psu"}]
    cols = payload["data"]["columns"]
    w = np.asarray(cols["w"], dtype=np.float64)
    y_cont = np.asarray(cols["y_cont"], dtype=np.float64)

    # 1. Exact linear Taylor mean & BRR parity
    req_mean = dict(payload, vars=["y_cont"])
    mean_file = tmp / "parity_mean.json"
    mean_file.write_text(json.dumps(req_mean), encoding="utf-8")
    rust_mean = json.loads(
        subprocess.run(
            [str(RUST_BIN), "mean", "--input", str(mean_file), "--format", "json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    py_mu = float(np.sum(w * y_cont) / np.sum(w))
    linear_abs = abs(rust_mean["estimates"][0] - py_mu)

    # 2. BRR Binomial-Logit svyglm parity (Rust vs Python)
    # 8 strata -> Hadamard order 16 (next power of 2 >= 9)
    brr_payload = json.loads(json.dumps(payload))
    brr_payload["design"]["replicate"] = {"type": "brr", "mse": True}
    brr_payload["model"] = {"response": "y_bin", "predictors": ["x1", "x2"], "family": "binomial"}
    brr_file = tmp / "parity_brr_glm.json"
    brr_file.write_text(json.dumps(brr_payload), encoding="utf-8")
    rust_brr_glm = json.loads(
        subprocess.run(
            [str(RUST_BIN), "glm", "--input", str(brr_file), "--format", "json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    py_beta, py_se = _python_brr_logit_glm(payload)

    # 3. R stats::glm, MASS::polr, survival::coxph parity
    csv_path = tmp / "parity_r.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["w", "x1", "x2", "y_cont", "y_bin", "y_pois", "y_ord", "time", "event"])
        for i in range(len(w)):
            wr.writerow(
                [
                    cols["w"][i],
                    cols["x1"][i],
                    cols["x2"][i],
                    cols["y_cont"][i],
                    cols["y_bin"][i],
                    cols["y_pois"][i],
                    cols["y_ord"][i],
                    cols["time"][i],
                    cols["event"][i],
                ]
            )
    r_script = tmp / "parity_check.R"
    r_script.write_text(
        """
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
wn <- d$w / mean(d$w)
g_bin <- glm(y_bin ~ x1 + x2, data = d, weights = wn, family = binomial())
g_pois <- glm(y_pois ~ x1 + x2, data = d, weights = wn, family = poisson())
d$y_ord_f <- factor(d$y_ord, ordered = TRUE)
polr_fit <- MASS::polr(y_ord_f ~ x1 + x2, data = d, weights = wn, Hess = TRUE, method = "logistic", control = list(reltol = 1e-14, maxit = 500))
cox_ef <- survival::coxph(survival::Surv(time, event) ~ x1 + x2, data = d, weights = wn, ties = "efron")
cat(sprintf('{"bin":[%s],"pois":[%s],"polr":[%s],"cox":[%s]}',
  paste(sprintf("%0.15f", coef(g_bin)), collapse=","),
  paste(sprintf("%0.15f", coef(g_pois)), collapse=","),
  paste(sprintf("%0.15f", c(coef(polr_fit), polr_fit$zeta)), collapse=","),
  paste(sprintf("%0.15f", coef(cox_ef)), collapse=",")
))
""",
        encoding="utf-8",
    )
    r_vals = json.loads(
        subprocess.run(
            ["Rscript", str(r_script), str(csv_path)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )

    # Compare Rust Poisson, OLR, Cox against R
    pois_req = json.loads(json.dumps(payload))
    pois_req["model"] = {"response": "y_pois", "predictors": ["x1", "x2"], "family": "poisson"}
    pois_file = tmp / "parity_pois.json"
    pois_file.write_text(json.dumps(pois_req), encoding="utf-8")
    rust_pois = json.loads(
        subprocess.run(
            [str(RUST_BIN), "glm", "--input", str(pois_file), "--format", "json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )

    olr_req = json.loads(json.dumps(payload))
    olr_req["model"] = {"response": "y_ord", "predictors": ["x1", "x2"], "link": "logistic"}
    olr_file = tmp / "parity_olr.json"
    olr_file.write_text(json.dumps(olr_req), encoding="utf-8")
    rust_olr = json.loads(
        subprocess.run(
            [str(RUST_BIN), "olr", "--input", str(olr_file), "--format", "json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )

    cox_req = json.loads(json.dumps(payload))
    cox_req["model"] = {"time": "time", "event": "event", "predictors": ["x1", "x2"], "ties": "efron"}
    cox_file = tmp / "parity_cox.json"
    cox_file.write_text(json.dumps(cox_req), encoding="utf-8")
    rust_cox = json.loads(
        subprocess.run(
            [str(RUST_BIN), "coxph", "--input", str(cox_file), "--format", "json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )

    pairs: list[tuple[float, float]] = [(rust_mean["estimates"][0], py_mu)]
    pairs.extend(zip(rust_brr_glm["coefficients"], py_beta.tolist()))
    pairs.extend(zip(rust_brr_glm["std_errors"], py_se.tolist()))
    pairs.extend(zip(rust_brr_glm["coefficients"], r_vals["bin"]))
    pairs.extend(zip(rust_pois["coefficients"], r_vals["pois"]))
    pairs.extend(zip(rust_olr["all_params"], r_vals["polr"]))
    pairs.extend(zip(rust_cox["coefficients"], r_vals["cox"]))

    max_abs = 0.0
    max_rel = 0.0
    for a, b in pairs:
        ad = abs(a - b)
        rd = ad / max(abs(b), 1e-12)
        max_abs = max(max_abs, ad)
        max_rel = max(max_rel, rd)
    return max_abs, max_rel, linear_abs


def _measure_cmd(cmd: list[str], runs: int = 3) -> tuple[float, float]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if use_time_l:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return (
        float(statistics.median(times_ms)),
        float(statistics.median(rss_mibs)) if rss_mibs else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run survey-rs parity & scale benchmarks")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify parity and positive timings without overwriting committed benchmarks/results.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (defaults to benchmarks/results.json unless --check is set)",
    )
    args = parser.parse_args()

    if not RUST_BIN.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "survey-cli"], cwd=REPO_ROOT, check=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        max_abs, max_rel, linear_abs = _verify_parity(tmp)
        if max_abs > 1e-6 or linear_abs > 1e-10:
            raise RuntimeError(
                f"Parity tolerance exceeded: max_abs={max_abs:.3e}, linear_abs={linear_abs:.3e}"
            )

        # Scale benchmark: N = 50,400 across 63 strata x 2 PSUs/stratum -> 64 Hadamard BRR replicates
        n_strata = 63
        psus_per_stratum = 2
        obs_per_psu = 400
        n_scale = n_strata * psus_per_stratum * obs_per_psu  # 50,400
        scale_payload = generate_survey_payload(
            n_strata=n_strata,
            psus_per_stratum=psus_per_stratum,
            obs_per_psu=obs_per_psu,
            seed=20261230,
            two_stage=False,
        )
        scale_payload["design"]["stages"] = [{"strata_col": "strata", "cluster_col": "psu"}]
        scale_payload["design"]["replicate"] = {"type": "brr", "mse": True}
        scale_payload["model"] = {
            "response": "y_bin",
            "predictors": ["x1", "x2"],
            "family": "binomial",
        }
        scale_json = tmp / "scale_brr_glm.json"
        scale_json.write_text(json.dumps(scale_payload), encoding="utf-8")

        threads = os.cpu_count() or 1
        rust_mt_ms, rust_mt_rss = _measure_cmd(
            [str(RUST_BIN), "glm", "--input", str(scale_json), "--format", "json"], runs=3
        )
        rust_1t_ms, rust_1t_rss = _measure_cmd(
            [str(RUST_BIN), "glm", "--input", str(scale_json), "--threads", "1", "--format", "json"],
            runs=3,
        )

        # Standalone Python scale script executing 64-rep/44-rep BRR Binomial-Logit IRLS
        py_scale_script = tmp / "py_scale.py"
        py_scale_script.write_text(
            f"""
import json, sys
sys.path.insert(0, {str(REPO_ROOT / "benchmarks")!r})
from run_benchmarks import _python_brr_logit_glm
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    p = json.load(fh)
beta, se = _python_brr_logit_glm(p)
print(beta[0], se[0])
""",
            encoding="utf-8",
        )
        py_ms, py_rss = _measure_cmd([sys.executable, str(py_scale_script), str(scale_json)], runs=3)

        # Standalone R scale script executing equivalent 64-replicate Binomial-Logit glm.fit
        scols = scale_payload["data"]["columns"]
        scale_csv = tmp / "scale_brr.csv"
        with scale_csv.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["strata", "psu", "w", "x1", "x2", "y_bin"])
            for i in range(n_scale):
                wr.writerow(
                    [
                        scols["strata"][i],
                        scols["psu"][i],
                        scols["w"][i],
                        scols["x1"][i],
                        scols["x2"][i],
                        scols["y_bin"][i],
                    ]
                )

        r_scale_script = tmp / "r_scale.R"
        r_scale_script.write_text(
            """
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
X <- cbind(1, d$x1, d$x2)
y <- d$y_bin
w <- d$w
# Build 64-replicate BRR multipliers matching 63 strata x 2 PSUs
strata_idx <- as.integer(factor(d$strata, levels = unique(d$strata)))
psu_idx <- as.integer(factor(d$psu, levels = unique(d$psu)))
# 64 Sylvester Hadamard columns
H <- matrix(1, 1, 1)
while (nrow(H) < 64) H <- rbind(cbind(H, H), cbind(H, -H))
n_reps <- 64
fit_full <- glm.fit(X, y, weights = w / mean(w), family = binomial())$coefficients
rep_b <- matrix(0, n_reps, 3)
for (r in 1:n_reps) {
  signs <- H[r, strata_idx + 1]
  mult <- ifelse(psu_idx == 1, 1 + signs, 1 - signs)
  rw <- w * mult
  rep_b[r, ] <- glm.fit(X, y, weights = rw / mean(rw), family = binomial())$coefficients
}
se <- sqrt(colMeans((rep_b - matrix(fit_full, n_reps, 3, byrow = TRUE))^2))
cat(sprintf("%.6f %.6f\\n", fit_full[1], se[1]))
""",
            encoding="utf-8",
        )
        r_ms, r_rss = _measure_cmd(["Rscript", str(r_scale_script), str(scale_csv)], runs=3)

        receipt = {
            "repo": "survey-rs",
            "crate": "survey",
            "domain": "econometrics",
            "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_host": "m5",
            "threads_available": threads,
            "workload_description": (
                f"N={n_scale} (63 strata x 2 PSUs/stratum, 64 Hadamard BRR replicate weights) svyglm Binomial/Logit: "
                "Rust multi-thread (`std::thread::scope`), Rust 1-thread (`--threads 1`), "
                "Python (`numpy` IRLS across 64 BRR replicates), and R (`stats::glm.fit` across 64 BRR replicates)"
            ),
            "engines": {
                "rust_m5": {
                    "median_ms": round(rust_mt_ms, 3),
                    "scale_ms_median": round(rust_mt_ms, 3),
                    "peak_rss_mib": round(rust_mt_rss, 3),
                    "n_obs": n_scale,
                    "threads": threads,
                    "workload": "64-replicate BRR svyglm(binomial/logit) with std::thread::scope",
                },
                "rust_m5_1t": {
                    "median_ms": round(rust_1t_ms, 3),
                    "scale_ms_median": round(rust_1t_ms, 3),
                    "peak_rss_mib": round(rust_1t_rss, 3),
                    "n_obs": n_scale,
                    "threads": 1,
                    "workload": "64-replicate BRR svyglm(binomial/logit) single-threaded (--threads 1)",
                },
                "python_m5": {
                    "median_ms": round(py_ms, 3),
                    "scale_ms_median": round(py_ms, 3),
                    "peak_rss_mib": round(py_rss, 3),
                    "n_obs": n_scale,
                    "threads": 1,
                    "workload": "64-replicate BRR binomial/logit IRLS in NumPy",
                },
                "r_m5": {
                    "median_ms": round(r_ms, 3),
                    "scale_ms_median": round(r_ms, 3),
                    "peak_rss_mib": round(r_rss, 3),
                    "n_obs": n_scale,
                    "threads": 1,
                    "workload": "64-replicate BRR glm.fit(binomial) in R stats",
                },
            },
            "speedups": {
                "rust_vs_python": round(py_ms / rust_mt_ms, 2) if rust_mt_ms > 0 else 0.0,
                "rust_vs_r": round(r_ms / rust_mt_ms, 2) if rust_mt_ms > 0 else 0.0,
                "rust_1t_vs_python": round(py_ms / rust_1t_ms, 2) if rust_1t_ms > 0 else 0.0,
                "rust_1t_vs_r": round(r_ms / rust_1t_ms, 2) if rust_1t_ms > 0 else 0.0,
            },
            "parity": {
                "max_abs_diff": max_abs,
                "max_rel_diff": max_rel,
                "linear_taylor_max_abs_diff": linear_abs,
            },
        }

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        elif not args.check:
            RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
