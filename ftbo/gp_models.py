"""
ftbo/gp_models.py
-----------------
Two GP models used by FTBO (Section III-A of Wang et al. 2022).

1. LandscapeGP
   Standard GP over the design space X with Matérn-5/2 kernel.
   Predicts final yield Y(x) from noisy (partially converged) estimates.

2. FreezeThawGP  (the core novelty of the FTBO paper)
   Models each design's yield-analysis CURVE g_i = [g^1_i, ..., g^Ti_i]
   as converging to a latent final yield Y_i.

   Hierarchical model (Eq. 18-23):
       Y  ~ N(m, K_xx)                          (landscape prior)
       g_i | Y_i ~ N(Y_i * 1, K_{t_i t_i})     (convergence prior per design)

   Posterior of final yields given observed curves (Eq. 23):
       mu  = m + C * gamma
       C   = K_xx - K_xx (K_xx + Q^{-1})^{-1} K_xx
       gamma_i = 1^T K_{t_i t_i}^{-1} (g_i - m_i)
       q_i     = 1^T K_{t_i t_i}^{-1} 1

   Posterior for a new design x_a (Eq. 24-25):
       mu(Y(x_a))   = k_xx_a^T K_xx'^{-1} mu
       sigma^2(...) = k(x_a, x_a) - k_xx_a^T (K_xx' + Q^{-1})^{-1} k_xx_a
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from .kernels import FreezeThawKernel, Matern52Kernel, Matern52SigmaKernel
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _safe_chol(A: np.ndarray, jitter: float = 1e-6) -> np.ndarray:
    """Cholesky with automatic jitter for numerical stability."""
    A = (A + A.T) / 2
    for _ in range(5):
        try:
            return np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            A += jitter * np.eye(len(A))
            jitter *= 10
    raise np.linalg.LinAlgError("Matrix not positive definite after jittering.")


# ─────────────────────────────────────────────────────────────────────────────
# 1. LandscapeGP
# ─────────────────────────────────────────────────────────────────────────────

class LandscapeGP:
    """
    Vanilla GP over design space for yield regression.
    Used both as a standalone baseline and inside FreezeThawGP.

    The key difference from standard noisy GP: the observations Y here are
    the *posterior mean* final yields from FreezeThawGP (Eq. 24 in the paper),
    not the raw (noisy) current estimates.  This gives better regression.
    """

    def __init__(self, kernel: Optional[Matern52Kernel] = None, n_design: int = 12):
        if kernel is None:
            self.kernel = Matern52Kernel(
                sigma_f=1.0,
                length_scales=np.ones(n_design) * 5.0,   # 5 μm heuristic
                noise=1e-3,
            )
        else:
            self.kernel = kernel
        self.X_train: Optional[np.ndarray] = None   # (n, d)
        self.Y_train: Optional[np.ndarray] = None   # (n,)
        self._K_inv:  Optional[np.ndarray] = None   # (n, n)
        self._alpha:  Optional[np.ndarray] = None   # K^{-1} Y

    def fit(self, X: np.ndarray, Y: np.ndarray):
        """
        Condition the GP on training data.

        Parameters
        ----------
        X : (n, d) design points
        Y : (n,)   noisy yield observations (current or final estimates)
        """
        self.X_train = np.atleast_2d(X)
        self.Y_train = np.asarray(Y, dtype=float)
        K = self.kernel.matrix(self.X_train, add_noise=True)
        L = _safe_chol(K)
        self._L = L
        self._alpha = cho_solve((L, True), self.Y_train)
        self._K_inv = cho_solve((L, True), np.eye(len(K)))

    def predict(self, X_star: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Posterior mean and variance at test points.

        Returns
        -------
        mu    : (m,)  posterior mean
        sigma2: (m,)  posterior variance (diagonal only)
        """
        if self.X_train is None:
            raise RuntimeError("Call fit() before predict().")
        X_star = np.atleast_2d(X_star)
        k_star = self.kernel(X_star, self.X_train)          # (m, n)
        mu     = k_star @ self._alpha                        # (m,)
        var    = (self.kernel.diag(X_star)
                  - np.sum((k_star @ self._K_inv) * k_star, axis=1))
        sigma2 = np.maximum(var, 1e-10)
        return mu, sigma2


# ─────────────────────────────────────────────────────────────────────────────
# 2. FreezeThawGP
# ─────────────────────────────────────────────────────────────────────────────

class FreezeThawGP:
    """
    Freeze-thaw GP regression model (Section III-A of Wang et al. 2022).

    Maintains:
        designs  : list of (d,) design points  {x_i}
        curves   : list of (T_i,) yield estimate curves  {g_i}
        times    : list of (T_i,) time step arrays  {t_i = [1,..,T_i]}

    After calling fit(), provides:
        posterior_mean_yields()  -> (n,)   mu  from Eq. (23)
        predict_new(x_a)         -> (mu, sigma2) from Eq. (24-25)
        predict_next_batch(i)    -> (mu, sigma2) for one more batch at design i  Eq. (31)
        predict_first_batch(x)   -> (mu, sigma2) for first batch at new design x  Eq. (32)
    """

    def __init__(
        self,
        ft_kernel:  Optional[FreezeThawKernel]  = None,
        landscape_kernel: Optional[Matern52Kernel] = None,
        n_design: int = 12,
    ):
        self.ft_kernel = ft_kernel or FreezeThawKernel(alpha=2.0, beta=1.0, noise=1e-3)
        self.landscape_kernel = landscape_kernel or Matern52Kernel(
            sigma_f=0.3,
            length_scales=np.ones(n_design) * 5.0,
            noise=1e-4,
        )
        # Training data
        self.designs: list[np.ndarray] = []    # x_i
        self.curves:  list[np.ndarray] = []    # g_i
        self.times:   list[np.ndarray] = []    # t_i
        self.means:   list[float]      = []    # m_i = mean(g_i)

        # Cached quantities (computed in fit())
        self._fitted    = False
        self._mu_post   = None   # posterior mean of final yields (n,)
        self._C_post    = None   # posterior covariance of final yields (n, n)
        self._gamma     = None   # (n,)
        self._Q         = None   # diag(q_i)  (n, n)
        self._K_xx_inv  = None   # (n, n)
        self._K_xx      = None   # (n, n)  prior landscape covariance

    # ── Data management ───────────────────────────────────────────────────

    @property
    def n_designs(self) -> int:
        return len(self.designs)

    def add_design(self, x: np.ndarray, g: np.ndarray):
        """
        Add a new design x with its analysis curve g = [g^1, ..., g^T].
        """
        x = np.asarray(x, dtype=float)
        g = np.asarray(g, dtype=float)
        self.designs.append(x)
        self.curves.append(g)
        self.times.append(np.arange(1, len(g) + 1, dtype=float))
        self.means.append(float(np.mean(g)))
        self._fitted = False

    def update_curve(self, idx: int, new_value: float):
        """
        Append one more batch estimate to the curve of design idx.
        """
        self.curves[idx] = np.append(self.curves[idx], new_value)
        T = len(self.curves[idx])
        self.times[idx] = np.arange(1, T + 1, dtype=float)
        self.means[idx] = float(np.mean(self.curves[idx]))
        self._fitted = False

    # ── Fitting (Eq. 22-23) ───────────────────────────────────────────────

    def fit(self):
        """
        Compute posterior of final yields given all observed curves.
        Updates internal cached quantities for use in predict_*.
        """
        n = self.n_designs
        if n == 0:
            return

        X  = np.stack(self.designs)          # (n, d)
        m  = np.array(self.means)            # (n,)  prior mean
        ft = self.ft_kernel

        # ── Build K_tt (block-diagonal) and derived quantities ──
        K_tt_blocks = []
        gamma = np.zeros(n)
        q     = np.zeros(n)

        for i in range(n):
            ti   = self.times[i]
            gi   = self.curves[i]
            Ti   = len(ti)
            Ktti = ft.matrix(ti, add_noise=True)   # (Ti, Ti)  (includes noise)
            L_i  = _safe_chol(Ktti)
            ones_i = np.ones(Ti)
            # gamma_i = 1^T K_{ti}^{-1} (g_i - m_i * 1)
            Kinv_g = cho_solve((L_i, True), gi - m[i] * ones_i)
            gamma[i] = ones_i @ Kinv_g
            # q_i = 1^T K_{ti}^{-1} 1
            q[i] = ones_i @ cho_solve((L_i, True), ones_i)
            K_tt_blocks.append((L_i, Ktti))

        self._gamma = gamma
        Q_diag = q                             # (n,)
        Q_inv  = np.diag(1.0 / np.maximum(Q_diag, 1e-12))   # Q^{-1}

        # ── Landscape prior K_xx ──
        K_xx = self.landscape_kernel.matrix(X, add_noise=False)   # (n, n)
        K_xx = (K_xx + K_xx.T) / 2

        # ── K_xx' = K_xx + Q^{-1}  (noisy landscape covariance, Eq. 23) ──
        K_xx_prime = K_xx + Q_inv
        L_xx       = _safe_chol(K_xx_prime)

        # ── Posterior (Eq. 23) ──
        mu_post = m + K_xx @ cho_solve((L_xx, True), gamma)
        C_post  = K_xx - K_xx @ cho_solve((L_xx, True), K_xx)

        self._mu_post  = mu_post
        self._C_post   = (C_post + C_post.T) / 2
        self._K_xx     = K_xx
        self._K_xx_inv = cho_solve((L_xx, True), np.eye(n))  # (K_xx')^{-1}
        self._Q        = np.diag(Q_diag)
        self._fitted   = True
        self._X_train  = X

    # ── Predictions (Eq. 24-25) ──────────────────────────────────────────

    def predict_new(self, x_a: np.ndarray) -> tuple[float, float]:
        """
        Posterior mean and variance of final yield Y(x_a) for a new design.

        mu(Y(x_a))    = k_xxa^T (K_xx')^{-1} mu          (Eq. 24)
        sigma^2(...)  = k(x_a, x_a) - k_xxa^T (K_xx'+Q^{-1})^{-1} k_xxa  (Eq. 25)
        """
        if not self._fitted:
            self.fit()
        x_a = np.atleast_2d(x_a)
        k_xxa = self.landscape_kernel(x_a, self._X_train).squeeze()   # (n,)
        mu_a  = float(k_xxa @ self._K_xx_inv @ self._mu_post)
        var_a = float(
            self.landscape_kernel.diag(x_a)[0]
            - k_xxa @ self._K_xx_inv @ k_xxa
        )
        return mu_a, max(var_a, 1e-10)

    def predict_next_batch(self, idx: int) -> tuple[float, float]:
        """
        Fantasised yield for design idx after one more batch (Eq. 31).

        Used by Entropy Search to evaluate information gain of thawing design idx.

        Returns (posterior_mean_g^{T+1}, posterior_var_g^{T+1})
        """
        if not self._fitted:
            self.fit()

        ti   = self.times[idx]
        gi   = self.curves[idx]
        T    = len(ti)
        T1   = np.array([T + 1.0])    # new time step
        ft   = self.ft_kernel

        Ktti  = ft.matrix(ti, add_noise=True)    # (T, T)
        k_new = ft.cross(ti, T1).ravel()          # (T,)  cross-cov with new step
        k_nn  = float(ft(T1, T1)) + ft.noise     # scalar  var at new step

        L_i = _safe_chol(Ktti)
        Kinv_g     = cho_solve((L_i, True), gi)
        Kinv_knew  = cho_solve((L_i, True), k_new)

        mu_Yidx, _ = self.predict_new(self.designs[idx])  # final yield estimate

        # Posterior of g^{T+1} | g^{1:T}, Y_i ~ mu_Yidx
        mu_new = float(k_new @ Kinv_g
                       + (1 - k_new @ Kinv_knew) * mu_Yidx)
        # variance (Eq. 31)
        C_ii   = float(self._C_post[idx, idx]) if self._C_post is not None else 0.0
        Omega  = 1.0 - float(k_new @ Kinv_knew)
        var_new = (k_nn
                   - float(k_new @ Kinv_knew)
                   + C_ii * Omega**2)
        return mu_new, max(var_new, 1e-10)

    def predict_first_batch(self, x_new: np.ndarray) -> tuple[float, float]:
        """
        Fantasised first batch g^1_{n+1} at brand-new design x_new (Eq. 32).

        P(g^1_{n+1} | data, x_{n+1}) = N(mu(Y(x_{n+1})),
                                          sigma^2(Y(x_{n+1})) + k(1, 1))
        """
        if not self._fitted:
            self.fit()
        mu_a, var_a = self.predict_new(x_new)
        k11 = float(self.ft_kernel(np.array([1.0]), np.array([1.0]))) + self.ft_kernel.noise
        return mu_a, var_a + k11

    def posterior_mean_yields(self) -> np.ndarray:
        """Return the (n,) posterior mean of final yields for all designs."""
        if not self._fitted:
            self.fit()
        return self._mu_post.copy()

    def current_yield_lower_bounds(self) -> np.ndarray:
        """
        Return Y_MC(x_i) - sigma_Y(x_i) for all designs.
        Used for basket construction (Eq. 26 in the paper).
        """
        lbs = []
        for i in range(self.n_designs):
            g = self.curves[i]
            n_total = len(g) * 30   # approx: each g entry = 30-sample batch mean
            y_mc = float(np.mean(g))
            # Eq. (5): sigma_Y ~ sqrt(Y(1-Y) / N)
            sigma_y = np.sqrt(max(y_mc * (1 - y_mc), 1e-8) / max(n_total, 1))
            lbs.append(y_mc - sigma_y)
        return np.array(lbs)
