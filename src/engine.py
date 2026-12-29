"""Symmetric whitening and the optional C++17 batch calculation for Tables 1–3."""
import ctypes as ct
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import gamma, hyp1f1


def whiten(x):
    """Fit each sample separately. Input shape is (replicates, n, d)."""
    x = np.asarray(x, dtype=np.float64)
    c = x - x.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(c.transpose(0, 2, 1) @ c / x.shape[1])
    if np.any(values <= 0):
        raise ArithmeticError("Singular sample covariance")
    inv_sqrt = (vectors / np.sqrt(values)[:, None, :]) @ vectors.transpose(0, 2, 1)
    return np.ascontiguousarray(c @ inv_sqrt)


@lru_cache(maxsize=1)
def compile_kernel():
    """Build once in a temporary directory, before spawning worker threads."""
    source = Path(__file__).with_name("kernel.cpp")
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "stats.so"
        args = [os.getenv("CXX", "c++"), "-O3", "-std=c++17", "-fPIC",
                "-shared", str(source), "-o", str(dest)]
        if sys.platform == "darwin":
            args += ["-framework", "Accelerate"]
        subprocess.run(args, check=True)
        lib = ct.CDLL(str(dest))
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.stats.argtypes = [ct.c_int] * 3 + [array] * 4 + [ct.c_int, ct.c_void_p]
    lib.stats.restype = None
    return lib


def evaluate(X, E=None, K=None, grid=None):
    """Return six scaled energies, eleven full ordinates and optional benchmarks.

    E and K are independent standard Gaussian reference samples for the two
    randomized comparisons. Pass both or neither. Other tests integrate the
    Gaussian reference analytically.
    """
    z = whiten(X)
    b, n, d = z.shape
    if not (1 <= d < n <= 5000 and d <= 5 and 0 < n * d * b < 2**31):
        raise ValueError("Expected batches with d <= 5 and d < n <= 5000")
    comparisons = E is not None
    if comparisons != (K is not None):
        raise ValueError("Supply both reference samples or neither")
    if comparisons:
        E, K = (np.ascontiguousarray(a, dtype=np.float64) for a in (E, K))
        if E.shape != z.shape or K.shape != z.shape:
            raise ValueError("Reference and data shapes must match")
    else:
        E = K = z
    if grid is not None:
        grid = np.ascontiguousarray(grid, dtype=np.float64)
        if grid.shape != (11,) or not np.all(grid > 0):
            raise ValueError("Expected eleven positive scales")
    out = np.zeros((b, 25))
    compile_kernel().stats(b, n, d, z, E, K, out, int(comparisons),
                           None if grid is None else grid.ctypes.data)
    if comparisons:
        # Add the noncentral chi means to the within-sample energy term.
        mu = np.sqrt(2) * gamma((d + 1) / 2) / gamma(d / 2)
        norms = np.einsum("ijk,ijk->ij", z, z)
        out[:, 19] += mu * (2 * hyp1f1(-.5, d / 2, -.5 * norms).sum(1) - n * np.sqrt(2))
    if not np.isfinite(out).all() or np.min(out[:, 6:17]) < 0:
        raise ArithmeticError("Invalid simulated statistic")
    return out if comparisons else out[:, :17]
