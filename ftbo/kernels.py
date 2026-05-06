"""
ftbo/kernels.py
---------------
Custom GP kernel implementations used in the FTBO algorithm.

1. FreezeThawKernel  (Eq. 17 in Wang et al. 2022 / Swersky et al. 2014)
   Used for the CONVERGENCE GP over time steps t.
   k(t_a, t_b) = beta^alpha / (t_a + t_b + beta)^alpha

2. Matern52  (Eq. 7 in Wang et al. 2022)
   Used for the LANDSCAPE GP over the design space.
   k(x_i, x_j) = sigma_f^2 (1 + sqrt(5)r + 5/3 r^2) exp(-sqrt(5)r)
   where r^2 = (x_i - x_j)^T Lambda^{-1} (x_i - x_j)

Both are implemented as numpy functions (not GPy) so they can be used
directly in the hand-rolled GP inference in gp_models.py.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ───────────────────────────────────────────────────────────────────────────
# Freeze-thaw convergence kernel
# ───────────────────────────────────────────────────────────────────────────

@dataclass
class FreezeThawKernel:
    """
    k(t_a, t_b) = beta^alpha / (t_a + t_b + beta)^alpha

    Hyperparameters: alpha > 0, beta > 0.
    Feature: converges to a constant as t_a or t_b -> inf,
    modelling the fact that yield estimates settle to a fixed value.
    """
    alpha: float = 2.0
    beta:  float = 1.0
    noise: float = 1e-3    # sigma_t^2  (statistical noise on yield estimates)

    def __call__(self, ta: np.ndarray, tb: np.ndarray) -> np.ndarray:
        """
        Evaluate kernel on scalar or 1-D arrays.

        Parameters
        ----------
        ta, tb : (n,) or scalar  – time steps (batch numbers, starting at 1)

        Returns
        -------
        K : same shape as broadcast(ta, tb)
        """
        ta = np.asarray(ta, dtype=float)
        tb = np.asarray(tb, dtype=float)
        return self.beta**self.alpha / (ta + tb + self.beta)**self.alpha

    def matrix(self, t: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Build the (T, T) covariance matrix for a single curve with
        time steps t = [1, 2, ..., T].

        Parameters
        ----------
        t         : (T,) array of time steps
        add_noise : if True, add sigma_t^2 * I  (observation noise)
        """
        ta, tb = np.meshgrid(t, t, indexing="ij")
        K = self(ta, tb)
        if add_noise:
            K += self.noise * np.eye(len(t))
        return K

    def cross(self, t: np.ndarray, t_star: np.ndarray) -> np.ndarray:
        """
        Cross-covariance (T, T*) between observed steps t and new steps t_star.
        """
        ta, tb = np.meshgrid(t, t_star, indexing="ij")
        return self(ta, tb)


# ───────────────────────────────────────────────────────────────────────────
# Matérn-5/2 landscape kernel
# ───────────────────────────────────────────────────────────────────────────

@dataclass
class Matern52Kernel:
    """
    k(x_i, x_j) = sigma_f^2 (1 + sqrt(5)r + 5/3 r^2) exp(-sqrt(5)r)

    r^2 = (x_i - x_j)^T diag(1/l^2) (x_i - x_j)

    Hyperparameters:
        sigma_f  : output variance
        length_scales : (d,) vector, one per design dimension
        noise    : sigma_x^2 observation noise
    """
    sigma_f: float = 1.0
    length_scales: np.ndarray = field(default_factory=lambda: np.ones(1))
    noise: float = 1e-4

    def _r(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """
        Compute scaled distance matrix r[i,j] = ||diag(1/l)(x_i - x_j)||.

        Parameters
        ----------
        X1 : (n1, d)
        X2 : (n2, d)

        Returns
        -------
        r  : (n1, n2)
        """
        l = np.asarray(self.length_scales, dtype=float)
        X1s = X1 / l[np.newaxis, :]
        X2s = X2 / l[np.newaxis, :]
        # ||x1 - x2||^2 via broadcasting
        diff_sq = (
            np.sum(X1s**2, axis=1, keepdims=True)
            + np.sum(X2s**2, axis=1)
            - 2 * X1s @ X2s.T
        )
        diff_sq = np.maximum(diff_sq, 0.0)
        return np.sqrt(diff_sq)

    def __call__(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """
        Evaluate kernel matrix K[i,j] = k(x_i, x_j).

        Parameters
        ----------
        X1 : (n1, d)  or (d,) for a single point
        X2 : (n2, d)  or (d,) for a single point

        Returns
        -------
        K  : (n1, n2)
        """
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)
        r = self._r(X1, X2)
        sr5 = np.sqrt(5) * r
        K = self.sigma_f**2 * (1.0 + sr5 + (5.0/3.0) * r**2) * np.exp(-sr5)
        return K

    def matrix(self, X: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Full (n, n) covariance matrix for training set X.

        Parameters
        ----------
        X         : (n, d)
        add_noise : if True, add sigma_x^2 * I
        """
        K = self(X, X)
        if add_noise:
            K += self.noise * np.eye(len(X))
        return K

    def diag(self, X: np.ndarray) -> np.ndarray:
        """Return diagonal k(x_i, x_i) = sigma_f^2 for all x in X."""
        return self.sigma_f**2 * np.ones(len(X))


# ───────────────────────────────────────────────────────────────────────────
# Matern52 with Sigma-weighted (Mahalanobis) distance  [extension for Σ≠I]
# ───────────────────────────────────────────────────────────────────────────

@dataclass
class Matern52SigmaKernel(Matern52Kernel):
    """
    Extended Matérn-5/2 where the distance metric accounts for the
    process variation covariance Sigma.

    r^2 = (x_i - x_j)^T  (Lambda + gamma * Sigma_d)^{-1}  (x_i - x_j)

    where Sigma_d is the "design-space projection" of Sigma  (diagonal of Sigma
    mapped to the design variables via sensitivity matrix S).

    This is the kernel extension proposed in PS4 P5(d):
    "investigate whether incorporating Sigma into the GP kernel via a
     Sigma-weighted distance can recover the speedup."

    Parameters
    ----------
    Sigma_d : (d, d)  – process covariance projected onto design space
    gamma   : float   – weight for the Sigma term (tunable hyperparameter)
    """
    Sigma_d: Optional[np.ndarray] = None
    gamma:   float = 0.1

    def _r(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        l = np.asarray(self.length_scales, dtype=float)
        Lambda_inv = np.diag(1.0 / l**2)

        if self.Sigma_d is not None:
            M = Lambda_inv + self.gamma * np.linalg.inv(
                self.Sigma_d + 1e-8 * np.eye(len(l))
            )
        else:
            M = Lambda_inv

        diff = X1[:, np.newaxis, :] - X2[np.newaxis, :, :]  # (n1, n2, d)
        # r^2[i,j] = diff[i,j] @ M @ diff[i,j]
        r_sq = np.einsum("ijk,kl,ijl->ij", diff, M, diff)
        r_sq = np.maximum(r_sq, 0.0)
        return np.sqrt(r_sq)
