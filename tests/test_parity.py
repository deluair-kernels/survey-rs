"""Cross-language parity tests for survey-rs against R (stats, MASS, survival) and Python/SciPy."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "survey"
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
from generate_data import generate_survey_payload


def _ensure_rust_bin() -> Path:
    if not RUST_BIN.exists():
        subprocess.run(
            ["cargo", "build", "--release", "-p", "survey-cli"],
            cwd=REPO_ROOT,
            check=True,
        )
    return RUST_BIN


def _run_survey(subcmd: str, payload: dict, extra_args: list[str] | None = None) -> dict:
    bin_path = _ensure_rust_bin()
    args = [str(bin_path), subcmd, "--format", "json"]
    if extra_args:
        args.extend(extra_args)
    proc = subprocess.run(
        args,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _py_svyrecvar_two_stage(
    u: np.ndarray,
    strata: list[str],
    psu: list[str],
    ssu: list[str],
    fpc1: np.ndarray,
    fpc2: np.ndarray,
) -> np.ndarray:
    """Independent Python implementation of Lumley two-stage Taylor variance."""
    p = u.shape[1]
    total_var = np.zeros((p, p), dtype=np.float64)

    strata_map: dict[str, dict[str, list[int]]] = {}
    for i, (st, cl) in enumerate(zip(strata, psu)):
        strata_map.setdefault(st, {}).setdefault(cl, []).append(i)

    for psu_dict in strata_map.values():
        nh = len(psu_dict)
        first_idx = next(iter(next(iter(psu_dict.values()))))
        f1 = float(nh) / float(fpc1[first_idx])
        one_minus_f1 = max(1.0 - f1, 0.0)

        psu_totals = np.array(
            [np.sum(u[idxs], axis=0) for idxs in psu_dict.values()], dtype=np.float64
        )
        if nh >= 2:
            z_bar = np.mean(psu_totals, axis=0)
            diff = psu_totals - z_bar
            v_h = (nh / (nh - 1.0)) * (diff.T @ diff)
            total_var += one_minus_f1 * v_h

        # Stage 2 inside each PSU
        if f1 > 0.0:
            for idxs in psu_dict.values():
                ssu_dict: dict[str, list[int]] = {}
                for obs in idxs:
                    ssu_dict.setdefault(ssu[obs], []).append(obs)
                mh = len(ssu_dict)
                if mh >= 2:
                    f2 = float(mh) / float(fpc2[idxs[0]])
                    ssu_totals = np.array(
                        [np.sum(u[s_idxs], axis=0) for s_idxs in ssu_dict.values()],
                        dtype=np.float64,
                    )
                    s_bar = np.mean(ssu_totals, axis=0)
                    s_diff = ssu_totals - s_bar
                    v_2 = max(1.0 - f2, 0.0) * (mh / (mh - 1.0)) * (s_diff.T @ s_diff)
                    total_var += f1 * v_2
    return total_var


def test_multistage_mean_total_ratio_subpop_parity() -> None:
    payload = generate_survey_payload(n_strata=6, psus_per_stratum=4, obs_per_psu=25, seed=101)
    cols = payload["data"]["columns"]
    w = np.asarray(cols["w"], dtype=np.float64)
    y = np.asarray(cols["y_cont"], dtype=np.float64)
    x_den = np.asarray(cols["x_den"], dtype=np.float64)
    sub = np.asarray(cols["subpop"], dtype=bool)
    fpc1 = np.asarray(cols["fpc1"], dtype=np.float64)
    fpc2 = np.asarray(cols["fpc2"], dtype=np.float64)

    # 1. svymean parity
    req_mean = dict(payload, vars=["y_cont"])
    res_mean = _run_survey("mean", req_mean)
    mu = float(np.sum(w * y) / np.sum(w))
    u_mean = (w * (y - mu) / np.sum(w))[:, None]
    v_mean = _py_svyrecvar_two_stage(u_mean, cols["strata"], cols["psu"], cols["ssu"], fpc1, fpc2)
    assert abs(res_mean["estimates"][0] - mu) < 1e-12
    assert abs(res_mean["std_errors"][0] - np.sqrt(v_mean[0, 0])) < 1e-12

    # 2. svytotal + subpop parity
    req_sub_tot = dict(payload, vars=["y_cont"], subpop=sub.tolist())
    res_sub = _run_survey("total", req_sub_tot)
    tot_sub = float(np.sum(w[sub] * y[sub]))
    u_sub = np.where(sub, w * y, 0.0)[:, None]
    v_sub = _py_svyrecvar_two_stage(u_sub, cols["strata"], cols["psu"], cols["ssu"], fpc1, fpc2)
    assert abs(res_sub["estimates"][0] - tot_sub) < 1e-10
    assert abs(res_sub["std_errors"][0] - np.sqrt(v_sub[0, 0])) < 1e-10

    # 3. svyratio parity
    req_rat = dict(payload, numerators=["y_cont"], denominators=["x_den"])
    res_rat = _run_survey("ratio", req_rat)
    r_hat = float(np.sum(w * y) / np.sum(w * x_den))
    u_rat = (w * (y - r_hat * x_den) / np.sum(w * x_den))[:, None]
    v_rat = _py_svyrecvar_two_stage(u_rat, cols["strata"], cols["psu"], cols["ssu"], fpc1, fpc2)
    assert abs(res_rat["estimates"][0] - r_hat) < 1e-12
    assert abs(res_rat["std_errors"][0] - np.sqrt(v_rat[0, 0])) < 1e-12


def test_r_glm_polr_coxph_parity(tmp_path: Path) -> None:
    payload = generate_survey_payload(
        n_strata=8, psus_per_stratum=4, obs_per_psu=25, seed=202, two_stage=False
    )
    # Remove FPC so single-stage cluster variance matches R survival::coxph(cluster(...)) directly!
    payload["design"]["stages"] = [{"strata_col": "strata", "cluster_col": "psu"}]
    cols = payload["data"]["columns"]
    n = len(cols["w"])

    # Make globally unique PSU IDs for R cluster() comparison
    global_psu = [f"{s}_{p}" for s, p in zip(cols["strata"], cols["psu"])]
    csv_path = tmp_path / "r_data.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["strata", "psu", "w", "x1", "x2", "y_cont", "y_bin", "y_pois", "y_gamma", "y_ord", "time", "event"]
        )
        for i in range(n):
            writer.writerow(
                [
                    cols["strata"][i],
                    global_psu[i],
                    cols["w"][i],
                    cols["x1"][i],
                    cols["x2"][i],
                    cols["y_cont"][i],
                    cols["y_bin"][i],
                    cols["y_pois"][i],
                    cols["y_gamma"][i],
                    cols["y_ord"][i],
                    cols["time"][i],
                    cols["event"][i],
                ]
            )

    r_script = tmp_path / "parity.R"
    r_script.write_text(
        """
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
wn <- d$w / mean(d$w)

g_gaus <- glm(y_cont ~ x1 + x2, data = d, weights = wn, family = gaussian())
g_bin  <- glm(y_bin  ~ x1 + x2, data = d, weights = wn, family = binomial())
g_pois <- glm(y_pois ~ x1 + x2, data = d, weights = wn, family = poisson())
g_gam  <- glm(y_gamma ~ x1 + x2, data = d, weights = wn, family = Gamma())

d$y_ord_f <- factor(d$y_ord, ordered = TRUE)
polr_fit <- MASS::polr(y_ord_f ~ x1 + x2, data = d, weights = wn, Hess = TRUE, method = "logistic", control = list(reltol = 1e-14, maxit = 500))

cox_ef <- survival::coxph(survival::Surv(time, event) ~ x1 + x2, data = d, weights = wn, ties = "efron", cluster = psu)
cox_br <- survival::coxph(survival::Surv(time, event) ~ x1 + x2, data = d, weights = wn, ties = "breslow", cluster = psu)

cat(jsonlite_manual <- sprintf(
  '{"gaus":[%s],"bin":[%s],"pois":[%s],"gam":[%s],"polr_coef":[%s],"polr_zeta":[%s],"polr_ll":%0.15f,"cox_ef":[%s],"cox_ef_naive":[%s],"cox_br":[%s],"cox_ll":%0.15f}',
  paste(sprintf("%0.15f", coef(g_gaus)), collapse=","),
  paste(sprintf("%0.15f", coef(g_bin)), collapse=","),
  paste(sprintf("%0.15f", coef(g_pois)), collapse=","),
  paste(sprintf("%0.15f", coef(g_gam)), collapse=","),
  paste(sprintf("%0.15f", coef(polr_fit)), collapse=","),
  paste(sprintf("%0.15f", polr_fit$zeta), collapse=","),
  as.numeric(logLik(polr_fit)),
  paste(sprintf("%0.15f", coef(cox_ef)), collapse=","),
  paste(sprintf("%0.15f", sqrt(diag(cox_ef$naive.var))), collapse=","),
  paste(sprintf("%0.15f", coef(cox_br)), collapse=","),
  cox_ef$loglik[2]
))
""",
        encoding="utf-8",
    )
    r_out = subprocess.run(
        ["Rscript", str(r_script), str(csv_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    r_vals = json.loads(r_out.stdout)

    # Check GLM families against R stats::glm
    for fam, y_col, r_key in [
        ("gaussian", "y_cont", "gaus"),
        ("binomial", "y_bin", "bin"),
        ("poisson", "y_pois", "pois"),
        ("gamma", "y_gamma", "gam"),
    ]:
        req = dict(
            payload,
            model={"response": y_col, "predictors": ["x1", "x2"], "family": fam},
            tests=[{"indices": [1, 2], "method": "wald"}, {"indices": [1, 2], "method": "lrt"}],
        )
        rust_glm = _run_survey("glm", req)
        diff = np.max(np.abs(np.asarray(rust_glm["coefficients"]) - np.asarray(r_vals[r_key])))
        assert diff < 1e-8, f"GLM {fam} diff={diff}"
        assert len(rust_glm["tests"]) == 2
        assert rust_glm["tests"][1]["mean_deff"] > 0.0

    # Check svyolr against R MASS::polr
    req_olr = dict(
        payload,
        model={"response": "y_ord", "predictors": ["x1", "x2"], "link": "logistic"},
    )
    rust_olr = _run_survey("olr", req_olr)
    olr_c_diff = np.max(np.abs(np.asarray(rust_olr["coefficients"]) - np.asarray(r_vals["polr_coef"])))
    olr_z_diff = np.max(np.abs(np.asarray(rust_olr["thresholds"]) - np.asarray(r_vals["polr_zeta"])))
    assert olr_c_diff < 1e-6, f"svyolr coef diff={olr_c_diff}"
    assert olr_z_diff < 1e-6, f"svyolr zeta diff={olr_z_diff}"
    assert abs(rust_olr["log_likelihood"] - r_vals["polr_ll"]) < 1e-6

    # Check svycoxph (Efron & Breslow) against R survival::coxph
    req_cox_ef = dict(
        payload,
        model={"time": "time", "event": "event", "predictors": ["x1", "x2"], "ties": "efron"},
    )
    rust_cox_ef = _run_survey("coxph", req_cox_ef)
    cox_ef_diff = np.max(np.abs(np.asarray(rust_cox_ef["coefficients"]) - np.asarray(r_vals["cox_ef"])))
    cox_naive_se = np.sqrt(np.diag(np.asarray(rust_cox_ef["naive_vcov"]).reshape(2, 2)))
    cox_naive_diff = np.max(np.abs(cox_naive_se - np.asarray(r_vals["cox_ef_naive"])))
    assert cox_ef_diff < 1e-8, f"svycoxph Efron diff={cox_ef_diff}"
    assert cox_naive_diff < 1e-8, f"svycoxph naive SE diff={cox_naive_diff}"
    assert abs(rust_cox_ef["log_likelihood"] - r_vals["cox_ll"]) < 1e-7

    req_cox_br = dict(
        payload,
        model={"time": "time", "event": "event", "predictors": ["x1", "x2"], "ties": "breslow"},
    )
    rust_cox_br = _run_survey("coxph", req_cox_br)
    cox_br_diff = np.max(np.abs(np.asarray(rust_cox_br["coefficients"]) - np.asarray(r_vals["cox_br"])))
    assert cox_br_diff < 1e-8, f"svycoxph Breslow diff={cox_br_diff}"


def test_calibration_quantile_and_malformed_cli(tmp_path: Path) -> None:
    payload = generate_survey_payload(n_strata=4, psus_per_stratum=2, obs_per_psu=30, seed=303, two_stage=False)
    payload["design"]["stages"] = [{"strata_col": "strata", "cluster_col": "psu"}]

    # Calibration via CLI (logit bounded + quantile Woodruff/Exact)
    req_q_w = dict(
        payload,
        var="y_cont",
        probs=[0.25, 0.5, 0.75],
        method="woodruff",
        calibration={"type": "post_stratify", "strata_col": "cal_grp", "population_totals": {"G1": 2500.0, "G2": 2500.0}},
    )
    req_q_e = dict(req_q_w, method="exact")
    rw = _run_survey("quantile", req_q_w)
    re = _run_survey("quantile", req_q_e)
    for ew, ee in zip(rw["entries"], re["entries"]):
        assert abs(ew["estimate"] - ee["estimate"]) < 1e-12
        assert ew["ci_low"] <= ew["estimate"] <= ew["ci_high"]
        assert ee["ci_low"] <= ee["estimate"] <= ee["ci_high"]

    # CSV CLI test
    csv_file = tmp_path / "sample.csv"
    cols = payload["data"]["columns"]
    with csv_file.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["strata", "psu", "w", "y_cont"])
        for i in range(len(cols["w"])):
            w.writerow([cols["strata"][i], cols["psu"][i], cols["w"][i], cols["y_cont"][i]])
    req_csv = {
        "design": {"weights_col": "w", "strata_col": "strata", "psu_col": "psu"},
        "vars": ["y_cont"],
    }
    res_csv = _run_survey("mean", req_csv, extra_args=["--csv", str(csv_file)])
    assert len(res_csv["estimates"]) == 1 and res_csv["std_errors"][0] > 0.0

    # Malformed request must fail with non-zero exit
    bad = subprocess.run(
        [str(_ensure_rust_bin()), "glm"],
        input="{not valid json",
        text=True,
        capture_output=True,
        check=False,
    )
    assert bad.returncode != 0
