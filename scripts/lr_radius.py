#!/usr/bin/env python3
"""Kolmogorov radius sweep for logistic regression on the real Adult holdout.

The reference pool is the 15,000 real holdout rows that follow a private set
of 2,000. No synthetic scores are added. The membership score is the
true-label log-probability, equal to the negated training NLL at eps=1e-6.
Larger values are stronger membership evidence.

Each training seed draws R=21 independent without-replacement samples of
m0 = floor(0.4 * N0) = 6,000. The same 21 samples are evaluated at every
radius. The threshold is the hypergeometric order statistic at the per-draw
level delta satisfying Pr{Bin(21, delta) >= 11} = 0.05. The value kept for
a seed is the median of the 21 census rates. The draw stream for training
seed s is numpy's default_rng(123 + s). The Adult permutation uses
default_rng(s), the same split as ``reproduce.py logistic``.
"""
from __future__ import annotations

import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from membership_audit.certificate import (  # noqa: E402
    MEDIAN_DELTA_R21,
    audit_tpr,
    empirical_quantile,
    finite_ref_order_stat_census,
)
from membership_audit.fit import fit_logistic, logistic_scores  # noqa: E402
from membership_audit.protocol import SETTINGS, table_split  # noqa: E402

ALPHA = 0.01
RADII = (0.0, 1.0, 2.0, 5.0)
SEEDS = (0, 1, 2)
N_REDRAWS = 21
DRAW_SEED = 123
CAL_FRAC = 0.4


def adult_true_label_logprob(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Member and real-holdout scores for one Adult replicate."""
    from sklearn.compose import ColumnTransformer
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cfg = SETTINGS["logistic"]
    frame = fetch_openml("adult", version=2, as_frame=True, parser="auto").frame
    labels = (frame["class"] == ">50K").astype(int).to_numpy()
    features = frame.drop(columns=["class"])
    private, holdout = table_split(
        len(labels), int(cfg["n_private"]), int(cfg["holdout_size"]), seed
    )
    numeric = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
    private_features = preprocessor.fit_transform(features.iloc[private])
    holdout_features = preprocessor.transform(features.iloc[holdout])
    fitted, member_probability = fit_logistic(private_features, labels[private], seed=seed)
    holdout_probability = fitted.predict_proba(holdout_features)[:, 1]
    scores = logistic_scores(
        member_probability, labels[private], holdout_probability, labels[holdout]
    )
    return scores["member"], scores["nonmember"]


def one_seed(seed: int, delta: float) -> dict[str, float]:
    member, holdout = adult_true_label_logprob(seed)
    n0 = len(holdout)
    m0 = int(np.floor(CAL_FRAC * n0))
    rng = np.random.default_rng(DRAW_SEED + seed)
    plug_in = []
    bounds = {radius: [] for radius in RADII}
    for _ in range(N_REDRAWS):
        reference = holdout[rng.choice(n0, size=m0, replace=False)]
        plug_in.append(audit_tpr(member, empirical_quantile(reference, 1.0 - ALPHA)))
        for radius in RADII:
            result = finite_ref_order_stat_census(
                reference, member, n0, ALPHA, radius * ALPHA, delta
            )
            bounds[radius].append(float(result.u))
    row = {
        "seed": seed,
        "N0": n0,
        "m0": m0,
        "N": len(member),
        "t_hat": float(np.median(plug_in)),
    }
    for radius in RADII:
        row[f"u_{radius:g}"] = float(np.median(bounds[radius]))
    return row


def half_up(value: float, places: int = 3) -> str:
    quantum = Decimal("1").scaleb(-places)
    return format(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP), "f")


def main() -> None:
    delta = float(MEDIAN_DELTA_R21)
    rows = [one_seed(seed, delta) for seed in SEEDS]
    keys = ["t_hat", "u_0", "u_1", "u_2", "u_5"]
    print(f"delta_draw={delta:.6f}  N0={rows[0]['N0']}  m0={rows[0]['m0']}  R={N_REDRAWS}")
    for row in rows:
        cells = "  ".join(f"{key}={row[key]:.6f}" for key in keys)
        print(f"seed {row['seed']}: {cells}")
    print("mean", "  ".join(f"{key}={np.mean([row[key] for row in rows]):.6f}" for key in keys))
    print(
        "std ",
        "  ".join(f"{key}={np.std([row[key] for row in rows], ddof=1):.6f}" for key in keys),
    )
    means = [float(np.mean([row[key] for row in rows])) for key in keys]
    stds = [float(np.std([row[key] for row in rows], ddof=1)) for key in keys]
    print("mean_3dp", "  ".join(half_up(value) for value in means))
    print("std_3dp ", "  ".join(half_up(value) for value in stds))


if __name__ == "__main__":
    main()
