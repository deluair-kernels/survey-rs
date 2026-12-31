"""Deterministic synthetic complex multistage survey data generator for survey-rs."""

from __future__ import annotations

import numpy as np


def generate_survey_payload(
    n_strata: int = 10,
    psus_per_stratum: int = 4,
    obs_per_psu: int = 50,
    seed: int = 20261231,
    two_stage: bool = True,
) -> dict:
    """Generates a deterministic stratified multistage survey dataset."""
    rng = np.random.default_rng(seed)
    n_total = n_strata * psus_per_stratum * obs_per_psu

    strata = []
    psu = []
    ssu = []
    fpc1 = []
    fpc2 = []
    weights = []

    stratum_effects = rng.normal(0.0, 0.4, size=n_strata)
    x1 = np.zeros(n_total, dtype=np.float64)
    x2 = np.zeros(n_total, dtype=np.float64)
    domain = np.zeros(n_total, dtype=np.int64)
    cal_grp = []

    idx = 0
    for h in range(n_strata):
        n_pop_psu = float(psus_per_stratum * 5)
        w1 = n_pop_psu / float(psus_per_stratum)
        for c in range(psus_per_stratum):
            psu_eff = rng.normal(0.0, 0.3)
            m_pop_ssu = float(obs_per_psu * 2)
            w2 = m_pop_ssu / float(obs_per_psu) if two_stage else 1.0
            w_base = w1 * w2 * (0.85 + 0.3 * ((h + c) % 3) / 2.0)
            for k in range(obs_per_psu):
                strata.append(f"H{h}")
                psu.append(f"P{c}")
                ssu.append(f"S{k // 5}" if two_stage else f"E{k}")
                fpc1.append(n_pop_psu)
                fpc2.append(float(obs_per_psu // 5 * 2) if two_stage else m_pop_ssu)
                weights.append(w_base * (0.9 + 0.2 * (k % 2)))

                xv1 = stratum_effects[h] + psu_eff + rng.normal(0.0, 0.8)
                xv2 = 1.0 if (idx % 3 == 0) else 0.0
                x1[idx] = xv1
                x2[idx] = xv2
                domain[idx] = 1 if (idx % 4 != 0) else 0
                cal_grp.append("G1" if (h < n_strata // 2) else "G2")
                idx += 1

    # Continuous outcome
    y_cont = 10.0 + 2.2 * x1 - 1.3 * x2 + rng.normal(0.0, 1.5, size=n_total)
    # Positive ratio denominator
    x_den = 5.0 + np.exp(0.3 * x1 + 0.2 * x2) + rng.uniform(0.5, 2.0, size=n_total)
    # Binary outcome (logit)
    lin_bin = -0.3 + 0.85 * x1 - 0.6 * x2
    prob_bin = 1.0 / (1.0 + np.exp(-lin_bin))
    y_bin = (rng.uniform(0.0, 1.0, size=n_total) < prob_bin).astype(np.float64)
    # Count outcome (Poisson)
    rate_pois = np.exp(0.5 + 0.35 * x1 - 0.25 * x2)
    y_pois = rng.poisson(rate_pois).astype(np.float64)
    # Positive skewed Gamma outcome
    y_gamma = np.maximum(0.2, y_pois + rng.exponential(1.5, size=n_total))
    # Ordered 3-category outcome
    lat_ord = 0.9 * x1 - 0.5 * x2 + rng.logistic(0.0, 1.0, size=n_total)
    y_ord = np.where(lat_ord < -0.6, 0, np.where(lat_ord < 0.8, 1, 2)).astype(np.int64)
    # Survival outcome with tied times
    haz = np.exp(0.55 * x1 - 0.4 * x2)
    raw_t = -np.log(np.maximum(rng.uniform(0.0, 1.0, size=n_total), 1e-6)) / (0.15 * haz)
    cens_t = rng.uniform(1.5, 12.0, size=n_total)
    obs_t = np.round(np.maximum(0.2, np.minimum(raw_t, cens_t)), 2)
    ev = (raw_t <= cens_t).astype(np.int64)

    stages = [
        {
            "strata_col": "strata",
            "cluster_col": "psu",
            "fpc_col": "fpc1",
        }
    ]
    if two_stage:
        stages.append(
            {
                "cluster_col": "ssu",
                "fpc_col": "fpc2",
            }
        )

    return {
        "design": {
            "weights_col": "w",
            "stages": stages,
            "nest": True,
            "lonely_psu": "certainty",
        },
        "data": {
            "columns": {
                "strata": strata,
                "psu": psu,
                "ssu": ssu,
                "fpc1": fpc1,
                "fpc2": fpc2,
                "w": weights,
                "x1": x1.tolist(),
                "x2": x2.tolist(),
                "y_cont": y_cont.tolist(),
                "x_den": x_den.tolist(),
                "y_bin": y_bin.tolist(),
                "y_pois": y_pois.tolist(),
                "y_gamma": y_gamma.tolist(),
                "y_ord": y_ord.tolist(),
                "time": obs_t.tolist(),
                "event": ev.tolist(),
                "subpop": domain.tolist(),
                "cal_grp": cal_grp,
            }
        },
    }
