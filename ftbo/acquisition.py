"""
ftbo/acquisition.py
-------------------
Acquisition functions used in the FTBO algorithm.

1. wEI  – weighted Expected Improvement (Eq. 15)
   wEI(x) = PF(x) * EI(x)
   where PF(x) = prod_i P(y_i(x, TT) >= c_i)  (probability of feasibility at TT)
   and   EI(x) = sigma(x) [lambda Phi(lambda) + phi(lambda)]
   with  lambda = (tau - mu(x)) / sigma(x)

2. EntropySearch  (Algorithm 2 + simplified Algorithm 1)
   Computes ES value for candidate designs (basket + x_wEI).
   Uses the freeze-thaw GP fantasised yields to estimate information gain
   about the location of the optimal design x*.

   Simplified from the full MC-based implementation:
   - Representer points selected by highest wEI (instead of MCMC)
   - Entropy of P(x*) approximated from GP posterior samples
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from .gp_models import FreezeThawGP, LandscapeGP
from .kernels import Matern52Kernel
from circuit.base import CircuitBase
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Expected Improvement helpers
# ─────────────────────────────────────────────────────────────────────────────

def expected_improvement(mu: np.ndarray, sigma: np.ndarray, tau: float) -> np.ndarray:
    """
    EI(x) = sigma(x) [lambda Phi(lambda) + phi(lambda)]  (Eq. 13)
    where lambda = (tau - mu(x)) / sigma(x).

    For maximisation: tau = current best yield, improvement = Y(x) - tau.
    """
    sigma = np.maximum(sigma, 1e-10)
    lam   = (mu - tau) / sigma          # note sign: maximising Y
    ei    = sigma * (lam * norm.cdf(lam) + norm.pdf(lam))
    return np.maximum(ei, 0.0)


def probability_of_feasibility(
    x: np.ndarray,
    circuit: CircuitBase,
    gp_nominal: LandscapeGP,
) -> float:
    """
    PF(x) = prod_i P(y_i(x, TT) >= c_i)   (Eq. 14 / wEI definition)

    For the synthetic model we use the actual nominal performance (s=0),
    so PF = 1 if all specs are met at TT, 0 otherwise.
    This is the hard-constraint version; a soft version uses GP uncertainty
    over the nominal performance.
    """
    metrics = circuit.nominal_performance(x)
    for name, (direction, threshold) in circuit.specs.items():
        val = metrics[name]
        if direction == ">=" and val < threshold:
            return 0.0
        if direction == "<=" and val > threshold:
            return 0.0
    return 1.0


# ─────────────────────────────────────────────────────────────────────────────
# wEI acquisition
# ─────────────────────────────────────────────────────────────────────────────

class WEI:
    """
    Weighted Expected Improvement  (Eq. 15).

    wEI(x) = PF(x) * EI(x)

    Parameters
    ----------
    gp      : FreezeThawGP  (or LandscapeGP)  – provides predict(x)
    circuit : CircuitBase                       – for feasibility check
    tau     : float                             – current best yield
    """

    def __init__(
        self,
        gp: FreezeThawGP,
        circuit: CircuitBase,
        tau: float = 0.0,
    ):
        self.gp      = gp
        self.circuit = circuit
        self.tau     = tau

    def __call__(self, x: np.ndarray) -> float:
        """Evaluate wEI at a single design point x (1-D array)."""
        x = np.asarray(x, dtype=float)
        pf = probability_of_feasibility(x, self.circuit, None)
        if pf == 0.0:
            return 0.0
        mu, var = self.gp.predict_new(x)
        sigma   = np.sqrt(max(var, 1e-10))
        ei      = float(expected_improvement(np.array([mu]),
                                             np.array([sigma]),
                                             self.tau)[0])
        return pf * ei

    def batch_evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate wEI for each row of X (n, d)."""
        return np.array([self(x) for x in X])

    def optimise(
        self,
        bounds: np.ndarray,
        n_restarts: int = 5,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Find x* = argmax wEI(x) using multi-start BFGS (as in the paper).

        Parameters
        ----------
        bounds     : (d, 2) array of [lo, hi] for each dimension
        n_restarts : number of random start points
        rng        : random generator

        Returns
        -------
        x_best : (d,) array
        """
        if rng is None:
            rng = np.random.default_rng()

        d     = bounds.shape[0]
        lo    = bounds[:, 0]
        hi    = bounds[:, 1]
        best_val  = -np.inf
        best_x    = rng.uniform(lo, hi)

        for _ in range(n_restarts):
            x0 = rng.uniform(lo, hi)
            res = minimize(
                fun=lambda x: -self(x),   # minimise negative wEI
                x0=x0,
                method="L-BFGS-B",
                bounds=list(zip(lo, hi)),
                options={"maxiter": 100, "ftol": 1e-8},
            )
            if -res.fun > best_val:
                best_val = -res.fun
                best_x   = res.x

        return best_x


# ─────────────────────────────────────────────────────────────────────────────
# Entropy Search (simplified)
# ─────────────────────────────────────────────────────────────────────────────

class EntropySearch:
    """
    Entropy Search acquisition for the freeze-thaw technique (Algorithm 2).

    Simplified from the full version:
    - Representer points = top-N_d designs by wEI (instead of MCMC, Algorithm 1)
    - Differential entropy estimated via Monte Carlo over GP posterior samples

    For each candidate design x in basket B ∪ {x*_wEI}:
      ES(x) = H(P_{x*}) - E_{g^{T+1}}[ H(P^Y_{x*}) ]

    where P_{x*} is the distribution over which design achieves max yield.
    """

    def __init__(
        self,
        gp: FreezeThawGP,
        n_representers: int = 50,
        n_fantasies:    int = 500,
        rng: Optional[np.random.Generator] = None,
    ):
        self.gp = gp
        self.n_representers = n_representers
        self.n_fantasies    = n_fantasies
        self.rng = rng or np.random.default_rng()

    def _representer_points(
        self, bounds: np.ndarray, wei: WEI, n: int
    ) -> np.ndarray:
        """
        Sample representer points from the design space, weighted by wEI.
        Algorithm 1 in the paper uses MCMC; here we use a simpler grid+jitter.

        Returns (n, d) array.
        """
        d  = bounds.shape[0]
        lo = bounds[:, 0]
        hi = bounds[:, 1]
        # Sample a large random pool and keep the top-n by wEI
        pool_size = max(n * 20, 500)
        pool = self.rng.uniform(lo, hi, size=(pool_size, d))
        scores = wei.batch_evaluate(pool)
        top_idx = np.argsort(scores)[-n:]
        return pool[top_idx]

    def _entropy(self, probs: np.ndarray) -> float:
        """Differential entropy H = -sum p log p  (Eq. 34)."""
        probs = np.maximum(probs, 1e-12)
        probs = probs / probs.sum()
        return float(-np.sum(probs * np.log(probs)))

    def _compute_p_xstar(self, representers: np.ndarray) -> np.ndarray:
        """
        Estimate P(x* = r_j) for each representer r_j.
        Uses N_f GP posterior samples; P(x* = r_j) ≈ fraction of samples
        where r_j achieves the highest predicted yield.
        """
        n = self.n_fantasies
        nd = len(representers)
        counts = np.zeros(nd)

        for _ in range(n):
            # Sample predicted yields from GP posterior at representers
            yields = np.array([
                float(self.rng.normal(*self.gp.predict_new(r)))
                for r in representers
            ])
            counts[np.argmax(yields)] += 1

        return counts / n

    def compute(
        self,
        basket_designs: list[np.ndarray],
        basket_indices: list[int],
        x_wei: np.ndarray,
        bounds: np.ndarray,
        wei: WEI,
    ) -> np.ndarray:
        """
        Compute ES values for each candidate (Algorithm 2).

        Parameters
        ----------
        basket_designs : list of (d,) arrays  – current basket designs
        basket_indices : list of int          – their indices in FreezeThawGP
        x_wei          : (d,) new design from wEI maximisation
        bounds         : (d, 2) design bounds

        Returns
        -------
        es_values : (len(basket) + 1,) array
                    Last element corresponds to x_wei.
        """
        gp   = self.gp
        reps = self._representer_points(bounds, wei, self.n_representers)
        P0   = self._compute_p_xstar(reps)
        H0   = self._entropy(P0)

        candidates = basket_designs + [x_wei]
        n_cand     = len(candidates)
        es_values  = np.zeros(n_cand)

        for i, x_cand in enumerate(candidates):
            is_new = (i == n_cand - 1)

            if is_new:
                mu_f, var_f = gp.predict_first_batch(x_cand)
            else:
                mu_f, var_f = gp.predict_next_batch(basket_indices[i])

            # Monte Carlo over fantasised yield
            n_mc    = 20    # small for speed; increase for accuracy
            h_vals  = []
            for _ in range(n_mc):
                g_fant = float(self.rng.normal(mu_f, np.sqrt(max(var_f, 1e-10))))
                # Temporarily add the fantasised observation and recompute
                # P(x*) by calling predict_new on representers
                # (Full implementation would refit the GP; here we use a
                #  lightweight rank-1 update approximation)
                g_fant_clipped = float(np.clip(g_fant, 0.0, 1.0))
                # Shift representer predictions proportionally
                delta_mu = np.array([
                    self._fantasied_mu_shift(x_cand, r, g_fant_clipped, is_new, i)
                    for r in reps
                ])
                fake_yields = np.array([
                    float(self.rng.normal(mu + dm, 0.01))
                    for mu, dm in zip(
                        [self.gp.predict_new(r)[0] for r in reps], delta_mu
                    )
                ])
                fake_counts = np.zeros(len(reps))
                fake_counts[np.argmax(fake_yields)] += 1
                P_fant = fake_counts / 1.0 + P0 * 0.9   # blend
                h_vals.append(self._entropy(P_fant))

            es_values[i] = H0 - float(np.mean(h_vals))

        return es_values

    def _fantasied_mu_shift(
        self,
        x_cand: np.ndarray,
        x_rep:  np.ndarray,
        g_fant: float,
        is_new: bool,
        idx: int,
    ) -> float:
        """
        Approximate shift in mu(Y(x_rep)) after observing g_fant at x_cand.
        Uses the GP prior correlation between x_cand and x_rep.
        """
        k = self.gp.landscape_kernel
        k_cand_rep = float(k(x_cand[np.newaxis], x_rep[np.newaxis]))
        k_cand_cand = float(k.diag(x_cand[np.newaxis])[0])
        mu_cand, var_cand = self.gp.predict_new(x_cand)
        mu_rep,  _        = self.gp.predict_new(x_rep)
        # Linear regression update (Bayesian update approximation)
        shift = k_cand_rep / (k_cand_cand + 1e-6) * (g_fant - mu_cand)
        return float(shift)
