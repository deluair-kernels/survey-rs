#!/usr/bin/env python3
"""Local five-engine receipt for the same sorted CSV and Taylor estimator."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
STATA = os.getenv("STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
R = os.getenv("RSCRIPT", "Rscript")
FLAGS = ["-O3", "-mcpu=native"]
RUNS = 10
ENV = dict(
    os.environ,
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def output(*args):
    return subprocess.check_output(args, text=True, env=ENV).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(case, path):
    with path.open("w", newline="") as f:
        write = csv.writer(f, lineterminator="\n").writerow
        write(["h", "psu", "w", "y"])
        if case == "nhanes":
            with (DATA / "nhanes.csv").open() as src:
                rows = sorted(
                    (int(r["SDMVSTRA"]), int(r["SDMVPSU"]), r["WTMEC2YR"], r["HI_CHOL"])
                    for r in csv.DictReader(src)
                    if r["HI_CHOL"] != "NA"
                )
            for row in rows:
                write(row)
            return len(rows)
        count = 0
        with gzip.open(DATA / "ff49.csv.gz", "rt") as src:
            reader = csv.reader(src)
            next(reader)
            for date, *values in reader:
                for y in values:
                    write([date[:4], date, 1, y])
                    count += 1
        return count


def measure(folder, name, cmd):
    start = time.perf_counter_ns()
    proc = subprocess.run(
        cmd,
        check=False,
        cwd=folder,
        text=True,
        capture_output=True,
        env=ENV,
        timeout=180,
    )
    wall = (time.perf_counter_ns() - start) / 1e6
    version = None
    if name == "Stata":
        path = folder / "stata.txt"
        if not path.exists():
            raise RuntimeError((folder / "bench_stata.log").read_text()[-1000:])
        line, version = path.read_text().splitlines()
        path.unlink()
    else:
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        line = proc.stdout
    kernel, mean, se = map(float, line.split())
    if proc.returncode or not (
        0 < kernel <= wall and math.isfinite(mean) and 0 < se < math.inf
    ):
        raise ValueError((name, line, wall))
    return {"kernel_ms": kernel, "wall_ms": wall, "mean": mean, "se": se}, version


def empirical():
    """Independent checks outside the timed loops on the unmodified NHANES extract."""
    import numpy as np
    import statsmodels
    import statsmodels.api as sm

    subprocess.run(
        ["cargo", "build", "--release", "-p", "survey-cli"], cwd=ROOT, check=True
    )
    design = {"psu_col": "SDMVPSU", "strata_col": "SDMVSTRA", "weights_col": "WTMEC2YR"}
    source = DATA / "nhanes.csv"

    def cli(command, request):
        proc = subprocess.run(
            [
                ROOT / "target/release/survey",
                command,
                "--csv",
                source,
                "--format",
                "json",
            ],
            text=True,
            input=json.dumps({"design": design, "na_rm": True, **request}),
            check=True,
            stdout=subprocess.PIPE,
        )
        return json.loads(proc.stdout)

    result = cli("mean", {"vars": ["HI_CHOL"]})
    jk = cli(
        "mean",
        {"vars": ["HI_CHOL"], "design": {**design, "replicate": {"type": "jkn"}}},
    )
    model = {
        "response": "HI_CHOL",
        "predictors": ["RIAGENDR"],
        "family": "quasibinomial",
    }
    glm = cli("glm", {"model": model})
    rv = np.fromstring(
        output(
            R,
            "-e",
            f"""
suppressPackageStartupMessages(library(survey))
d=read.csv('{source}')
s=svydesign(ids=~SDMVPSU,strata=~SDMVSTRA,weights=~WTMEC2YR,nest=TRUE,data=d)
a=svymean(~HI_CHOL,s,na.rm=TRUE)
j=svymean(~HI_CHOL,as.svrepdesign(s,type='JKn',mse=TRUE),na.rm=TRUE)
g=svyglm(HI_CHOL~RIAGENDR,s,family=quasibinomial(),control=glm.control(epsilon=1e-13))
cat(sprintf('%.17g',c(coef(a),SE(a),SE(j),coef(g),SE(g))))
""",
        ),
        sep=" ",
    )
    actual = [
        result["estimates"][0],
        result["std_errors"][0],
        jk["std_errors"][0],
        *glm["coefficients"],
        *glm["std_errors"],
    ]
    errors = {"survey_mean_jkn_logit": float(np.max(np.abs(rv - actual)))}
    with source.open() as f:
        data = [r for r in csv.DictReader(f) if r["HI_CHOL"] != "NA"]
    y = np.array([float(r["HI_CHOL"]) for r in data])
    w = np.array([float(r["WTMEC2YR"]) for r in data])
    x = sm.add_constant([float(r["RIAGENDR"]) for r in data])
    group = np.array([int(r["SDMVSTRA"]) * 10 + int(r["SDMVPSU"]) for r in data])
    fit = sm.WLS(y, x, weights=w).fit()
    refs = {
        k.lower(): fit.get_robustcov_results(cov_type=k).cov_params()
        for k in ("HC0", "HC1", "HC2", "HC3")
    }
    refs["hac"] = fit.get_robustcov_results(
        cov_type="HAC", maxlags=3, use_correction=False
    ).cov_params()
    refs["crv1"] = fit.get_robustcov_results(
        cov_type="cluster", groups=group
    ).cov_params()
    # Thin SVD of each block of the global Q computes the residual adjustment
    # on observation space independently of the Rust coefficient-space method.
    a = x * np.sqrt(w[:, None])
    q = np.linalg.qr(a)[0]
    pinv = np.linalg.pinv(a)
    refs["crv2"] = np.zeros((2, 2))
    refs["crv3"] = np.zeros((2, 2))
    ids = np.unique(group)
    for g in ids:
        mask = group == g
        u, s, _ = np.linalg.svd(q[mask], full_matrices=False)
        e = fit.wresid[mask]
        adj = e + u @ ((1 / np.sqrt(1 - s * s) - 1) * (u.T @ e))
        v = pinv[:, mask] @ adj
        refs["crv2"] += np.outer(v, v)
        delta = (
            np.linalg.lstsq(a[~mask], (y * np.sqrt(w))[~mask], rcond=None)[0]
            - fit.params
        )
        refs["crv3"] += np.outer(delta, delta) * (len(ids) - 1) / len(ids)
    for kind, ref in refs.items():
        req = {**model, "family": "gaussian", "vce": kind, "lags": 3}
        f = cli("glm", {"model": req})
        errors[kind] = float(np.max(np.abs(ref.ravel() - f["vcov"])))
    alias = cli("glm", {"model": {**model, "predictors": ["RIAGENDR", "RIAGENDR"]}})
    if alias["rank"] != 2 or alias["omitted"] != ["RIAGENDR"]:
        raise ValueError("QR alias diagnostics failed")
    errors["aliased_logit"] = float(np.max(np.abs(rv[3:5] - alias["coefficients"])))
    # Keep strata that truly have paired PSUs. For the binary group predictor,
    # group-specific log odds yield the saturated fit without an IRLS solver.
    from scipy.linalg import hadamard

    pairs = {}
    for row in data:
        pairs.setdefault(row["SDMVSTRA"], {}).setdefault(row["SDMVPSU"], None)
    pairs = {h: list(ids) for h, ids in pairs.items() if len(ids) == 2}
    paired = [r for r in data if r["SDMVSTRA"] in pairs]
    cols = {
        key: [float(row[key]) for row in paired]
        for key in ("WTMEC2YR", "HI_CHOL", "RIAGENDR", "SDMVSTRA", "SDMVPSU")
    }
    symbols = hadamard(1 << len(pairs).bit_length())
    hidx = {h: i for i, h in enumerate(pairs, 1)}
    contrasts = np.array(
        [
            symbols[:, hidx[r["SDMVSTRA"]]]
            * (1 - 2 * pairs[r["SDMVSTRA"]].index(r["SDMVPSU"]))
            for r in paired
        ]
    ).T
    pw = np.array(cols["WTMEC2YR"])
    event = np.array(cols["HI_CHOL"])
    groups = np.array(cols["RIAGENDR"])

    def logit(weights):
        a, b = [
            np.log(
                weights[groups == g]
                @ event[groups == g]
                / (weights[groups == g] @ (1 - event[groups == g]))
            )
            for g in (1, 2)
        ]
        return np.array([2 * a - b, b - a])

    for method, rho in (("brr", 0.0), ("fay", 0.5)):
        req = {
            "design": {**design, "replicate": {"type": method, "rho": rho}},
            "data": {"columns": cols},
            "model": model,
        }
        fit_brr = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/survey",
                    "glm",
                    "--format",
                    "json",
                    "--threads",
                    "4",
                ],
                input=json.dumps(req),
                text=True,
            )
        )
        delta = np.array(
            [logit(pw * (1 + (1 - rho) * s)) - logit(pw) for s in contrasts]
        )
        ref = delta.T @ delta / len(delta) / (1 - rho) ** 2
        errors[method + "_logit"] = float(np.max(np.abs(ref.ravel() - fit_brr["vcov"])))
    print("NHANES parity", errors, flush=True)
    return {
        "statsmodels": statsmodels.__version__,
        "mean": result,
        "jkn_se": jk["std_errors"][0],
        "logit": {k: glm[k] for k in ("coef_names", "coefficients", "std_errors")},
        "max_abs_errors": errors,
    }


def multistage():
    """Check multistage FPC and the sampling distribution of a linear total."""
    source = DATA / "apiclus2.csv"
    rmean, rse, total_se = map(
        float,
        output(
            R,
            "-e",
            f"""
suppressPackageStartupMessages(library(survey))
d=read.csv('{source}')
s=svydesign(ids=~dnum+snum, weights=~pw, fpc=~fpc1+fpc2,data=d,nest=TRUE)
a=svymean(~api00,s)
cat(sprintf("%.17g",c(coef(a),SE(a),SE(svytotal(~api00,s)))))
""",
        ).split(),
    )
    design = {
        "weights_col": "pw",
        "stages": [
            {"cluster_col": "dnum", "fpc_col": "fpc1"},
            {"cluster_col": "snum", "fpc_col": "fpc2"},
        ],
    }

    def api(command, threads):
        return json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/survey",
                    command,
                    "--csv",
                    source,
                    "--threads",
                    str(threads),
                    "--format",
                    "json",
                ],
                text=True,
                input=json.dumps({"design": design, "vars": ["api00"]}),
            )
        )

    mean = api("mean", 1)
    config = {"type": "bootstrap", "seed": 20261231, "replicates": 16384}
    design["replicate"] = config
    boot = api("total", 1)["std_errors"][0]
    if api("total", 4)["std_errors"][0] != boot:
        raise ValueError("bootstrap results depend on thread count")
    return {
        "mean": mean["estimates"][0],
        "se": mean["std_errors"][0],
        "rows": mean["domain_n"],
        "mean_abs_diff": abs(mean["estimates"][0] - rmean),
        "se_abs_diff": abs(mean["std_errors"][0] - rse),
        "bootstrap": config,
        "bootstrap_total_se": boot,
        "r_taylor_total_se": total_se,
        "mc_relative_difference": abs(boot / total_se - 1),
    }


def survival(folder):
    """Compare start-stop regression to R on the Stanford heart data."""
    path = folder / "heart.csv"
    vals = output(
        R,
        "-e",
        f"""
suppressPackageStartupMessages(library(survival))
write.csv(heart,'{path}',row.names=FALSE)
d=read.csv('{path}')
G=length(unique(d$id))
cat(as.character(packageVersion('survival')))
for(t in c('efron','breslow')){{
f=coxph(Surv(start,stop,event)~age+surgery,cluster=id,data=d,ties=t,control=coxph.control(eps=1e-11))
cat(' ',sprintf('%.17g',c(coef(f),sqrt(diag(vcov(f))*G/(G-1)))))
}}
""",
    ).split()
    res = {"survival": vals[0], "heart_sha256": sha(path)}
    for i, ties in enumerate(("efron", "breslow")):
        req = {
            "design": {"psu_col": "id"},
            "model": {
                "entry": "start",
                "time": "stop",
                "event": "event",
                "predictors": ["age", "surgery"],
                "ties": ties,
            },
        }
        fit = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/survey",
                    "coxph",
                    "--csv",
                    path,
                    "--format",
                    "json",
                ],
                input=json.dumps(req),
                text=True,
            )
        )
        actual = fit["coefficients"] + fit["std_errors"]
        res[ties + "_abs_diff"] = max(
            abs(a - float(b))
            for a, b in zip(actual, vals[1 + i * 4 : 5 + i * 4], strict=True)
        )
    return res


def validate(receipt):
    names = {"Rust", "Clang", "R", "Stata", "NumPy"}
    if set(receipt["versions"]) != names or not all(receipt["versions"].values()):
        raise ValueError("missing version")
    if receipt["sha256"] != {p.name: sha(p) for p in DATA.glob("*.csv*")}:
        raise ValueError("input checksum mismatch")
    checks = receipt["nhanes_checks"]
    errors = list(checks["max_abs_errors"].values())
    api = receipt["apiclus2"]
    errors.extend([api["mean_abs_diff"], api["se_abs_diff"]])
    errors.extend(receipt["cox"][t + "_abs_diff"] for t in ("efron", "breslow"))
    mc = abs(api["bootstrap_total_se"] / api["r_taylor_total_se"] - 1)
    if mc != api["mc_relative_difference"] or mc > 0.04:
        raise ValueError("bootstrap total SE outside simulation tolerance")
    for case, n in (("nhanes", 7846), ("ff49", 330652)):
        w = receipt["workloads"][case]
        if w["rows"] != n or set(w["engines"]) != names:
            raise ValueError(case)
        for name, e in w["engines"].items():
            if len(e["samples"]) < 7:
                raise ValueError(name)
            for key in ("kernel_ms", "wall_ms"):
                times = [s[key] for s in e["samples"]]
                if (
                    not all(0 < t < math.inf for t in times)
                    or statistics.median(times) != e[key]
                ):
                    raise ValueError((name, key))
            for key in ("mean", "se"):
                err = max(abs(s[key] - w[key]) for s in e["samples"])
                if err != e[key + "_abs_diff"]:
                    raise ValueError((name, key))
                errors.append(err)
    nh = receipt["workloads"]["nhanes"]
    errors.extend(
        [
            abs(nh["mean"] - checks["mean"]["estimates"][0]),
            abs(nh["se"] - checks["mean"]["std_errors"][0]),
        ]
    )
    if not all(0 <= v <= 1e-10 for v in errors):
        raise ValueError(errors)
    print(
        f"Maximum numerical discrepancy {max(errors):.3e}, bootstrap relative deviation {mc:.3%}"
    )


def tables(receipt):
    lines = ["| Data | Rows | Mean | Taylor SE |", "|---|---:|---:|---:|"]
    for label, w in [
        ("NHANES HI_CHOL", receipt["workloads"]["nhanes"]),
        ("School API score", receipt["apiclus2"]),
        ("Industry-day return", receipt["workloads"]["ff49"]),
    ]:
        lines.append(f"| {label} | {w['rows']:,} | {w['mean']:.10f} | {w['se']:.10f} |")
    lines += [
        "",
        "| Data | Engine | Kernel ms | Wall ms | Kernel / Rust | Mean error | SE error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for case, w in receipt["workloads"].items():
        ref = w["engines"]["Rust"]["kernel_ms"]
        for name, e in w["engines"].items():
            lines.append(
                f"| {case.upper()} | {name} | {e['kernel_ms']:.6f} | {e['wall_ms']:.3f} | {e['kernel_ms'] / ref:.2f}× | {e['mean_abs_diff']:.3e} | {e['se_abs_diff']:.3e} |"
            )
    return "\n".join(lines)


def run(folder):
    import numpy as np

    subprocess.run(
        ["cargo", "build", "--release", "--example", "bench_mean"],
        cwd=ROOT,
        env=dict(ENV, RUSTFLAGS="-C target-cpu=native"),
        check=True,
    )
    subprocess.run(
        ["clang", *FLAGS, HERE / "bench_clang.c", "-o", folder / "clang_mean"],
        check=True,
    )
    shutil.copy(HERE / "bench_stata.do", folder)
    versions = {
        "Rust": output("rustc", "-V"),
        "Clang": output("clang", "--version").splitlines()[0],
        "NumPy": f"Python {platform.python_version()}, NumPy {np.__version__}",
        "R": output(
            R,
            "-e",
            'cat(R.version.string,", survey ",as.character(packageVersion("survey")),sep="")',
        ),
    }
    host = {
        key: output("sysctl", "-n", key)
        for key in ("machdep.cpu.brand_string", "hw.ncpu", "hw.memsize")
    }
    host.update(os=platform.platform(), arch=platform.machine())
    result = {
        "utc": datetime.now(UTC).isoformat(),
        "host": host,
        "versions": versions,
        "flags": {"Clang": FLAGS, "Rust": "--release -C target-cpu=native"},
        "sha256": {p.name: sha(p) for p in DATA.glob("*.csv*")},
        "workloads": {},
        "nhanes_checks": empirical(),
        "apiclus2": multistage(),
        "cox": survival(folder),
    }
    commands = {
        "Rust": [ROOT / "target/release/examples/bench_mean"],
        "Clang": [folder / "clang_mean"],
        "NumPy": [sys.executable, HERE / "bench_numpy.py"],
        "R": [R, HERE / "bench_r.R"],
        "Stata": [STATA, "-b", "do", "bench_stata.do"],
    }
    for case in ("nhanes", "ff49"):
        path = folder / "input.csv"
        count = prepare(case, path)
        engines = {key: {"samples": []} for key in commands}
        for i in range(RUNS):
            names = list(commands)
            for name in names[i % len(names) :] + names[: i % len(names)]:
                sample, ver = measure(folder, name, commands[name])
                if ver:
                    versions[name] = ver
                engines[name]["samples"].append(sample)
            print(case, i + 1, flush=True)
        ref = engines["Rust"]["samples"][0]
        for name, entry in engines.items():
            for key in ("kernel_ms", "wall_ms"):
                entry[key] = statistics.median(r[key] for r in entry["samples"])
            for key in ("mean", "se"):
                entry[key + "_abs_diff"] = max(
                    abs(r[key] - ref[key]) for r in entry["samples"]
                )
            print(name, {k: v for k, v in entry.items() if k != "samples"}, flush=True)
        result["workloads"][case] = {
            "rows": count,
            "input_sha256": sha(path),
            "mean": ref["mean"],
            "se": ref["se"],
            "engines": engines,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        data = run(Path(tmp))
        validate(data)
        if args.check:
            old = json.loads((HERE / "results.json").read_text())
            validate(old)
            if tables(old) not in (ROOT / "README.md").read_text():
                raise ValueError("README benchmark table differs from receipt")
            for case, w in old["workloads"].items():
                new = data["workloads"][case]
                if w["input_sha256"] != new["input_sha256"] or any(
                    abs(w[k] - new[k]) > 1e-10 for k in ("mean", "se")
                ):
                    raise ValueError("workload changed")
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
