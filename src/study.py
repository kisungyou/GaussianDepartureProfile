"""Statistics and summary tables for the Monte Carlo experiment."""
from concurrent.futures import ThreadPoolExecutor
from math import comb

import numpy as np
import pandas as pd

from .engine import compile_kernel, evaluate


GRID = np.linspace(0.5, 1.5, 11)
CUTOFFS = (4, 6, 8)
BENCHMARKS = ["HZ", "Mardia", "Energy", "MMDhalf", "MMD", "MMDdouble", "EnergyRef", "MMDRef"]


def multiplicity(d, degrees):
    return np.array([comb(d + int(m) - 1, int(m)) for m in degrees], dtype=float)


def full_moments(d):
    # Sum the generating series after removing degrees zero through two.
    def tail(x):
        return np.expm1(-d * np.log1p(-x)) - d*x - 0.5*d*(d+1)*x*x

    r = np.exp(-2 * GRID)
    return tail(r), np.sqrt(2 * tail(r**2))


def standardized(x, d, cutoff, grid=GRID):
    """First six columns of x contain n times the energies for degrees 3–8."""
    if cutoff == "Full":
        mean, sd = full_moments(d)
        return (x[:, 6:17] - mean) / sd
    m = np.arange(3, cutoff + 1)
    nu = multiplicity(d, m)
    # Divide weights by exp(-6t). The common factor cancels.
    w = np.exp(-2 * (m[:, None] - 3) * grid)
    return (x[:, :cutoff - 2] - nu) @ w / np.sqrt(2 * nu @ (w*w))


def scores(x, d):
    vals = {}
    for m in (*CUTOFFS, "Full"):
        z = standardized(x, d, m)
        vals[f"S{m}"] = z.max(axis=1)
        vals[f"I{m}"] = (z*z).mean(axis=1)
    if x.shape[1] == 25:
        vals.update(zip(BENCHMARKS, x[:, 17:].T))
        for m in CUTOFFS:
            vals[f"Smooth{m}"] = x[:, :m-2].sum(axis=1)
        grids = {
            "Fixed05": [0.5], "Fixed10": [1.0], "Fixed15": [1.5],
            "Early": np.linspace(.1, 1.5, 11), "Late": np.linspace(.5, 2.5, 11),
            "Grid5": np.linspace(.5, 1.5, 5), "Grid51": np.linspace(.5, 1.5, 51),
        }
        for key, t in grids.items():
            vals[key] = standardized(x, d, 4, np.asarray(t)).max(axis=1)

        # At cutoff four the only possible interior maximum is at r = exp(-2t)
        # with r = v3*x4 / (v4*x3) and both centered energies positive.
        v3, v4 = multiplicity(d, [3, 4])
        x3, x4 = x[:, 0] - v3, x[:, 1] - v4
        best = np.maximum(vals["Fixed05"], vals["Fixed15"])
        r = np.divide(v3*x4, v4*x3, out=np.zeros_like(x3), where=x3 > 0)
        ok = (x3 > 0) & (r > np.exp(-3.)) & (r < np.exp(-1.))
        best[ok] = (x3[ok] + r[ok]*x4[ok]) / np.sqrt(2*(v3 + v4*r[ok]**2))
        assert np.min(best - vals["S4"]) > -1e-8
        vals["Continuous"] = best
    frame = pd.DataFrame(vals)
    assert np.isfinite(frame.values).all()
    return frame


def limiting(d, seed):
    """Use the same chi-square draws at every scale. The tail starts at 61."""
    rng = np.random.default_rng([seed, d, 730])
    m = np.arange(3, 61)
    nu = multiplicity(d, m)
    w = np.exp(-2 * m[:, None] * GRID)
    parts = []
    for start in range(0, 199_999, 5000):
        e = rng.chisquare(nu, (min(5000, 199_999 - start), len(nu)))
        parts.append(scores(np.column_stack([e[:, :6], e @ w]), d))
    return pd.concat(parts, ignore_index=True)


def critical(cal, alpha=.05):
    """Rank cutoff at an attainable level, using strict exceedance."""
    k = round(alpha * (len(cal) + 1))
    assert 0 < k <= len(cal) and abs(k - alpha * (len(cal) + 1)) < 1e-8
    a = np.asarray(cal)
    return np.partition(a, -k, axis=0)[-k]


def evaluate_cell(draw, model, n, d, count, comparisons, workers):
    """Each block has its own random streams, independent of worker order."""
    def block(start):
        size = min(100, count - start)
        data, energy_ref, mmd_ref = draw(model, n, d, start, size, comparisons)
        return evaluate(data, energy_ref, mmd_ref)

    compile_kernel()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.vstack(list(pool.map(block, range(0, count, 100))))


def paired(flags, n, d, model, alpha):
    """Keep opposite decisions separate to distinguish ties in rejection rates."""
    rows = []
    for baseline in ["S4", "MMDRef", "EnergyRef", "Smooth4"]:
        if baseline not in flags:
            continue
        keys = {"MMDRef": ["MMDhalf", "MMD", "MMDdouble"], "EnergyRef": ["Energy"],
                "Smooth4": ["S6", "S8", "SFull"]}.get(baseline, flags.columns)
        for test in keys:
            if test == baseline:
                continue
            diff = flags[test].to_numpy(dtype=np.int8) - flags[baseline].to_numpy(dtype=np.int8)
            rows.append(dict(n=n, d=d, model=model, alpha=alpha, first=test, minus=baseline,
                             first_only=(diff == 1).sum(), second_only=(diff == -1).sum(),
                             difference=diff.mean(), mcse_cond=diff.std(ddof=1)/np.sqrt(len(diff))))
    return rows


def truncation(x, n, d, model):
    rows = []
    for j in (0, 5, 10):
        t, full = GRID[j], x[:, 6+j]
        for m in CUTOFFS:
            gap = full - x[:, :m-2] @ np.exp(-2*t*np.arange(3, m+1))
            rel = gap / full
            assert rel.min() > -1e-5
            degrees = np.arange(m + 1, 100)
            tail = multiplicity(d, degrees) @ np.exp(-2*t*degrees)
            rows.append(dict(n=n, d=d, model=model, t=t, L=m, reps=len(x),
                             mean_full=full.mean(), mean_gap=gap.mean(), median_gap=np.median(gap),
                             q95_gap=np.quantile(gap, .95), minimum_gap=gap.min(),
                             median_fraction=np.median(rel), q95_fraction=np.quantile(rel, .95),
                             limiting_null_mean_gap=tail,
                             limiting_null_mean_fraction=tail/full_moments(d)[0][j]))
    return rows


def signs(x, n, d, cuts):
    rows = []
    for m in (*CUTOFFS, "Full"):
        z = standardized(x, d, m)
        for kind in ["limit", "refit"]:
            reject = (z*z).mean(1) > cuts[kind, .05][f"I{m}"]
            neg = z.max(1) < 0
            rows.append(dict(n=n, d=d, M=m, calibration=kind, reps=len(z), rejections=reject.sum(),
                             all_negative_rejections=(reject & neg).sum(),
                             all_positive_rejections=(reject & (z.min(1) > 0)).sum(),
                             negative_share_of_rejections=neg[reject].mean(),
                             average_at_lower_scale=z[:, 0].mean(), median_at_lower_scale=np.median(z[:, 0])))
    return rows


def summarize(n, d, model, x, scores_x, cuts):
    """Rejection counts, conditional standard errors and paired tests."""
    rates, contrasts = [], []
    for (kind, alpha), threshold in cuts.items():
        values = scores_x[threshold.index]
        flags = values > threshold
        for test, rate in flags.mean().items():
            rates.append(dict(n=n, d=d, model=model, method=test, calibration=kind,
                              alpha=alpha, reps=len(x), rejected=int(flags[test].sum()),
                              rate=rate, mcse_cond=np.sqrt(rate*(1-rate)/len(x)),
                              ties_at_cutoff=int((values[test] == threshold[test]).sum())))
        if kind == "refit":
            contrasts.extend(paired(flags, n, d, model, alpha))
    return rates, contrasts
