"""Paired bootstrap for the 5% rejection rates and power contrasts."""

import numpy as np
import pandas as pd


SEED = 2600404
REPS = 1_000
BATCH = 50
MODEL_ORDER = ("Null", "Skew", "Mix3", "Mix4", "t5", "Ring", "Six")
EXTRA_PAIRS = {
    ("MMD", "MMDRef"), ("Energy", "EnergyRef"), ("MMDhalf", "MMD"),
    ("MMDdouble", "MMD"), ("SFull", "S8"), ("SFull", "Smooth4"),
    ("SFull", "I4"), ("S4", "Smooth4"), ("S4", "Early"),
}


def _weights(rng, size):
    """Multiplicity of each row in each resample, shared across methods."""
    draws = rng.integers(size, size=(BATCH, size))
    draws += size * np.arange(BATCH)[:, None]
    return np.bincount(draws.ravel(), minlength=BATCH * size).reshape(BATCH, size)


def _cutoffs(cal, rank, rng):
    """Recompute each method's upper order statistic from row multiplicities."""
    size, methods = cal.shape
    order = np.argsort(-cal, axis=0).T.copy()
    cutoffs = np.empty((REPS, methods))
    for start in range(0, REPS, BATCH):
        weights = _weights(rng, size)
        for j, idx in enumerate(order):
            # Usually the leading ranks suffice. Extend if the tail is undersampled.
            counts = np.cumsum(weights[:, idx[:rank + 400]], axis=1)
            if np.any(counts[:, -1] < rank):
                counts = np.cumsum(weights[:, idx], axis=1)
            selected = idx[np.argmax(counts >= rank, axis=1)]
            cutoffs[start:start + BATCH, j] = cal[selected, j]
    return cutoffs


def _rates(data, cutoffs, rng):
    """Return cutoff-only and joint resamples of the rejection rates."""
    size = len(data)
    order = np.argsort(-data, axis=0).T.copy()
    # Strict exceedance keeps ties on the non-rejection side.
    rejected = np.column_stack([
        np.searchsorted(-data[idx, j], -cutoffs[:, j], side="left")
        for j, idx in enumerate(order)
    ])
    joint = np.empty_like(cutoffs)
    for start in range(0, REPS, BATCH):
        batch = slice(start, start + BATCH)
        weights = _weights(rng, size)
        for j, idx in enumerate(order):
            # Count the smaller tail and complement if power is high.
            k = rejected[batch, j]
            complement = k.max() > size - k.min()
            if complement:
                k, idx = size - k, idx[::-1]
            counts = np.zeros((BATCH, k.max() + 1), dtype=int)
            np.cumsum(weights[:, idx[:k.max()]], axis=1, out=counts[:, 1:])
            fraction = counts[np.arange(BATCH), k] / size
            joint[batch, j] = 1 - fraction if complement else fraction
    return rejected / size, joint


def _summary(observed, cutoff_only, joint):
    return dict(
        rate_or_difference=observed.mean(),
        boot_reps=REPS,
        mcse_eval=observed.std(ddof=1) / np.sqrt(len(observed)),
        mcse_cutoff=cutoff_only.std(ddof=1),
        mcse_joint=joint.std(ddof=1),
        p025=np.quantile(joint, 0.025),
        p975=np.quantile(joint, 0.975),
    )


def bootstrap(n, d, model, cal, evaluation):
    """Summarize one design cell with methods in matching DataFrame columns.

    Each row contains scores from a single fitted sample. The calibration
    resamples are shared across models with the same sample size and dimension.
    Evaluation resamples use an independent stream for each model.
    """
    if not cal.columns.equals(evaluation.columns):
        raise ValueError("Calibration and evaluation columns must agree.")
    c, x = cal.to_numpy(), evaluation.to_numpy()
    rank = (len(c) + 1) // 20
    if rank == 0 or (len(c) + 1) % 20:
        raise ValueError("A 5% rank cutoff requires a multiple of 20 minus one draws.")
    observed = x > np.partition(c, -rank, axis=0)[-rank]
    cal_rng = np.random.default_rng([SEED, n, d, 831])
    eval_rng = np.random.default_rng([SEED, n, d, 832, MODEL_ORDER.index(model)])
    fixed, joint = _rates(x, _cutoffs(c, rank, cal_rng), eval_rng)

    cell = dict(n=n, d=d, model=model)
    rates, contrasts = [], []
    for j, first in enumerate(cal.columns):
        values = _summary(observed[:, j], fixed[:, j], joint[:, j])
        rates.append(dict(**cell, method=first, **values))
        for k, other in enumerate(cal.columns):
            if j == k or (other != "S4" and (first, other) not in EXTRA_PAIRS):
                continue
            diff = _summary(
                observed[:, j].astype(float) - observed[:, k],
                fixed[:, j] - fixed[:, k],
                joint[:, j] - joint[:, k],
            )
            contrasts.append(dict(**cell, first=first, minus=other, **diff))
    return pd.DataFrame(rates), pd.DataFrame(contrasts)
