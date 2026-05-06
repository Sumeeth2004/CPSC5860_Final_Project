"""
utils/sampling.py
-----------------
Correlated process variation sampling and Monte Carlo yield estimation.

The paper (Wang et al. 2022) assumes p(s) = prod_i N(s_i; 0, 1), i.e. Sigma = I.
Our extension replaces this with p(s) = N(0, Sigma) for a general PD matrix Sigma.

Key result (proved in PS4, P5d):
  The MC yield estimator Y_hat = (1/N) sum_i I(x, s_i), s_i ~ N(0, Sigma)
  remains *unbiased* with Var[Y_hat] = Y(1-Y)/N regardless of Sigma.
  This means the freeze-thaw convergence model is unaffected by correlation.
"""

import numpy as np
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Correlated sampler
# ---------------------------------------------------------------------------

class CorrelatedSampler:
    """
    Draws samples from N(0, Sigma) using Cholesky factorisation.

    Parameters
    ----------
    Sigma : (k, k) ndarray
        Positive-definite covariance matrix for process variations.
        Pass np.eye(k) to recover the independent case from the paper.
    seed : int, optional
    """

    def __init__(self, Sigma: np.ndarray, seed: Optional[int] = None):
        self.Sigma = np.array(Sigma, dtype=float)
        self.k = Sigma.shape[0]
        assert self.Sigma.shape == (self.k, self.k), "Sigma must be square"
        # Cholesky: Sigma = L L^T, so s = L z, z ~ N(0,I)  =>  s ~ N(0,Sigma)
        self.L = np.linalg.cholesky(self.Sigma)
        self.rng = np.random.default_rng(seed)

    def sample(self, n: int) -> np.ndarray:
        """Return (n, k) array of samples from N(0, Sigma)."""
        z = self.rng.standard_normal((self.k, n))   # (k, n)
        return (self.L @ z).T                        # (n, k)

    def sample_one(self) -> np.ndarray:
        """Return a single (k,) sample."""
        return self.sample(1)[0]


# ---------------------------------------------------------------------------
# Build structured correlation matrices (for experiments)
# ---------------------------------------------------------------------------

def build_correlation_matrix(k: int, rho: float, structure: str = "compound") -> np.ndarray:
    """
    Construct a k×k correlation matrix with off-diagonal strength rho.

    Parameters
    ----------
    k       : dimension of process space
    rho     : correlation coefficient in [0, 1)
    structure :
        'compound'   – all off-diagonals equal rho  (compound symmetry)
        'ar1'        – AR(1) model: Sigma_ij = rho^|i-j|
        'block'      – two equal-size correlated blocks, zero between blocks
        'spatial'    – exp(-|i-j| / scale) spatial decay

    Returns
    -------
    Sigma : (k, k) ndarray  (positive definite for rho in (-1/(k-1), 1))
    """
    i_idx, j_idx = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")

    if structure == "compound":
        Sigma = rho * np.ones((k, k)) + (1 - rho) * np.eye(k)

    elif structure == "ar1":
        Sigma = rho ** np.abs(i_idx - j_idx).astype(float)

    elif structure == "block":
        half = k // 2
        Sigma = np.eye(k)
        Sigma[:half, :half] = rho * np.ones((half, half)) + (1 - rho) * np.eye(half)
        Sigma[half:, half:] = rho * np.ones((k - half, k - half)) + (1 - rho) * np.eye(k - half)

    elif structure == "spatial":
        scale = k / 4.0
        Sigma = np.exp(-np.abs(i_idx - j_idx).astype(float) / scale)
        Sigma = (1 - rho) * np.eye(k) + rho * Sigma

    else:
        raise ValueError(f"Unknown structure: {structure}")

    # Ensure exact symmetry and numerical PD
    Sigma = (Sigma + Sigma.T) / 2
    Sigma += 1e-8 * np.eye(k)
    return Sigma


# ---------------------------------------------------------------------------
# Monte Carlo yield estimator
# ---------------------------------------------------------------------------

def mc_yield_estimate(
    x: np.ndarray,
    circuit_fn: Callable[[np.ndarray, np.ndarray], bool],
    sampler: CorrelatedSampler,
    n_samples: int,
    batch_size: int = 30,
    return_curve: bool = False,
):
    """
    Estimate yield Y(x) = E[I(x, s)] via Monte Carlo.

    Parameters
    ----------
    x          : design point, shape (d,)
    circuit_fn : callable(x, s) -> bool  (True = circuit passes all specs)
    sampler    : CorrelatedSampler  drawing from N(0, Sigma)
    n_samples  : total number of MC samples
    batch_size : samples per batch (mirrors the paper's batch of 30)
    return_curve : if True, also return the convergence curve g[batch] = running mean

    Returns
    -------
    yield_est : float in [0, 1]
    curve     : list of per-batch running means (only if return_curve=True)
    """
    n_batches = max(1, n_samples // batch_size)
    passes = 0
    total = 0
    curve = []

    for _ in range(n_batches):
        s_batch = sampler.sample(batch_size)         # (batch_size, k)
        for s in s_batch:
            passes += int(circuit_fn(x, s))
            total += 1
        curve.append(passes / total)

    yield_est = passes / total
    if return_curve:
        return yield_est, curve
    return yield_est


def mc_yield_batch(
    x: np.ndarray,
    circuit_fn: Callable[[np.ndarray, np.ndarray], bool],
    sampler: CorrelatedSampler,
    n_samples: int,
) -> tuple[float, float]:
    """
    Fast vectorised yield estimate + standard error.

    Returns (mean, std_error)
    """
    s_batch = sampler.sample(n_samples)          # (N, k)
    results = np.array([circuit_fn(x, s) for s in s_batch], dtype=float)
    mean = results.mean()
    se = np.sqrt(mean * (1 - mean) / n_samples)  # Eq. (5) from the paper
    return mean, se
