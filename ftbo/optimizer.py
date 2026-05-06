"""
ftbo/optimizer.py
-----------------
Main Freeze-Thaw Bayesian Optimisation loop (Fig. 4b / Fig. 8 of Wang et al. 2022).

Algorithm outline
-----------------
Outer loop (over iterations up to max_iter):
  1. Build / rebuild basket B  (top N_B designs by yield lower-bound, Eq. 26)
  2. Fit freeze-thaw GP on all observed (design, curve) pairs
  3. Optimise wEI to find x*_wEI  (new design candidate, Eq. 27)
  4. Compute ES for {x in B} ∪ {x*_wEI}  (Eq. 28 / Algorithm 2)
  5. Select x*_ES = argmax ES
  6. If x*_ES == x*_wEI   → freeze all basket, start fresh analysis at x*_wEI
     Else                  → thaw design x*_ES by adding one more batch
  7. Update dataset and basket

Warm start (optional):
  - Run nominal performance optimisation at TT corner (fast, cheap)
  - Use results to seed the basket  (Section III-C of the paper)

Convergence tracking:
  - Record the best yield found after each simulated batch
  - Record total simulations used  → for speedup comparison

Extension for correlated variations (our contribution):
  - The sampler draws s ~ N(0, Sigma) instead of s ~ N(0, I)
  - All other parts of the algorithm are unchanged
  - When use_sigma_kernel=True, the landscape GP uses the Sigma-weighted kernel
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional
from tqdm import tqdm

from .gp_models   import FreezeThawGP
from .kernels     import Matern52Kernel, Matern52SigmaKernel
from .acquisition import WEI, EntropySearch
from utils.sampling import CorrelatedSampler
from circuit.base   import CircuitBase


# ─────────────────────────────────────────────────────────────────────────────
# Result record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FTBOResult:
    best_yield:    float = 0.0          # final best yield found
    best_design:   Optional[np.ndarray] = None
    sim_history:   list[int]   = field(default_factory=list)   # cumulative sims
    yield_history: list[float] = field(default_factory=list)   # best yield so far
    all_designs:   list[np.ndarray] = field(default_factory=list)
    all_curves:    list[np.ndarray] = field(default_factory=list)
    total_sims:    int = 0

    def add_checkpoint(self, total_sims: int, best_yield: float):
        self.sim_history.append(total_sims)
        self.yield_history.append(best_yield)


# ─────────────────────────────────────────────────────────────────────────────
# FTBO Optimizer
# ─────────────────────────────────────────────────────────────────────────────

class FTBOOptimizer:
    """
    Freeze-Thaw Bayesian Optimisation for yield maximisation.

    Parameters
    ----------
    circuit      : CircuitBase  – the circuit model (synthetic or SPICE)
    sampler      : CorrelatedSampler  – draws process variations from N(0, Sigma)
    batch_size   : int   – simulations per batch (paper uses 30)
    basket_size  : int   – N_B  (paper uses 10)
    max_iter     : int   – total outer-loop iterations
    n_init       : int   – number of random initial designs
    yield_target : float – stop early if best yield >= this threshold
    n_restarts_wei: int  – multi-start restarts for wEI optimisation
    use_sigma_kernel : bool – use Sigma-weighted Matérn  (our extension)
    Sigma        : (k,k) ndarray – process covariance (needed for Sigma-kernel)
    seed         : int   – random seed
    verbose      : bool
    """

    def __init__(
        self,
        circuit:          CircuitBase,
        sampler:          CorrelatedSampler,
        batch_size:       int   = 30,
        basket_size:      int   = 10,
        max_iter:         int   = 200,
        n_init:           int   = 10,
        yield_target:     float = 0.99,
        n_restarts_wei:   int   = 5,
        use_sigma_kernel: bool  = False,
        Sigma:            Optional[np.ndarray] = None,
        seed:             Optional[int] = None,
        verbose:          bool  = True,
        n_workers:        int   = 1,
    ):
        self.circuit          = circuit
        self.sampler          = sampler
        self.batch_size       = batch_size
        self.basket_size      = basket_size
        self.max_iter         = max_iter
        self.n_init           = n_init
        self.yield_target     = yield_target
        self.n_restarts_wei   = n_restarts_wei
        self.use_sigma_kernel = use_sigma_kernel
        self.Sigma            = Sigma
        self.verbose          = verbose
        self.n_workers        = n_workers
        self.rng              = np.random.default_rng(seed)

        d = circuit.n_design
        if use_sigma_kernel and Sigma is not None:
            # Project process covariance to design space (simple diagonal approx)
            Sigma_d = np.diag(np.diag(Sigma)[:d] if len(Sigma) >= d
                              else np.ones(d) * np.mean(np.diag(Sigma)))
            landscape_kernel = Matern52SigmaKernel(
                sigma_f=0.3,
                length_scales=np.ones(d) * 5.0,
                noise=1e-4,
                Sigma_d=Sigma_d,
                gamma=0.1,
            )
        else:
            landscape_kernel = Matern52Kernel(
                sigma_f=0.3,
                length_scales=np.ones(d) * 5.0,
                noise=1e-4,
            )

        self.gp = FreezeThawGP(landscape_kernel=landscape_kernel, n_design=d)

    # ── Batch simulation ──────────────────────────────────────────────────

    def _run_batch(self, x: np.ndarray) -> float:
        """
        Draw batch_size process samples, evaluate circuit, return batch mean yield.
        Uses passes_batch() so NGSpice full-spice mode can parallelise.
        """
        s_batch = self.sampler.sample(self.batch_size)
        results = self.circuit.passes_batch(x, s_batch, n_workers=self.n_workers)
        return sum(results) / self.batch_size

    # ── Warm start  (Section III-C) ───────────────────────────────────────

    def _warm_start(self, n_prior: int = 10) -> list[np.ndarray]:
        """
        Simplified warm start: random search at TT corner (s=0), find designs
        that roughly satisfy specs.  Returns top-n designs.
        """
        bounds  = self.circuit.design_bounds
        pool_size = max(n_prior * 30, 300)
        pool    = np.array([self.circuit.sample_random_design(self.rng)
                            for _ in range(pool_size)])
        scores  = np.array([
            self._score_nominal(x) for x in pool
        ])
        top_idx = np.argsort(scores)[-n_prior:]
        return [pool[i] for i in top_idx]

    def _score_nominal(self, x: np.ndarray) -> float:
        """Score a design by how close its TT-corner performance is to specs."""
        metrics = self.circuit.nominal_performance(x)
        score   = 0.0
        for name, (direction, threshold) in self.circuit.specs.items():
            val = metrics[name]
            if direction == ">=":
                score += min(val / (threshold + 1e-12), 2.0)
            else:
                score += min(threshold / (val + 1e-12), 2.0)
        return score

    # ── Basket management  (Eq. 26) ───────────────────────────────────────

    def _rebuild_basket(self) -> tuple[list[int], list[np.ndarray]]:
        """Return (indices, designs) of top basket_size designs by LB."""
        n = self.gp.n_designs
        if n == 0:
            return [], []
        lbs     = self.gp.current_yield_lower_bounds()   # (n,)
        k       = min(self.basket_size, n)
        top_idx = np.argsort(lbs)[-k:].tolist()
        return top_idx, [self.gp.designs[i] for i in top_idx]

    # ── Main optimisation loop ────────────────────────────────────────────

    def run(self) -> FTBOResult:
        result     = FTBOResult()
        total_sims = 0
        best_yield = 0.0
        best_design: Optional[np.ndarray] = None
        bounds     = self.circuit.design_bounds

        # ── Phase 1: Warm start ──
        if self.verbose:
            print("=== Warm start ===")
        prior_designs = self._warm_start(self.n_init)
        for x in prior_designs:
            g_batch = self._run_batch(x)
            self.gp.add_design(x, np.array([g_batch]))
            total_sims += self.batch_size
            if g_batch > best_yield:
                best_yield  = g_batch
                best_design = x.copy()
            result.add_checkpoint(total_sims, best_yield)

        if self.verbose:
            print(f"  After warm start: best_yield={best_yield:.3f}, "
                  f"sims={total_sims}")

        # ── Phase 2: FTBO iterations ──
        if self.verbose:
            print("=== FTBO iterations ===")

        iterator = range(self.max_iter)
        if self.verbose:
            iterator = tqdm(iterator, desc="FTBO")

        for iteration in iterator:
            # ── Fit GP ──
            self.gp.fit()

            # ── Build basket ──
            basket_idx, basket_designs = self._rebuild_basket()

            # ── Construct acquisition functions ──
            wei_acq = WEI(self.gp, self.circuit, tau=best_yield)
            es_acq  = EntropySearch(
                gp=self.gp,
                n_representers=30,   # reduced for speed
                n_fantasies=100,
                rng=self.rng,
            )

            # ── Step 1: find x*_wEI (Eq. 27) ──
            x_wei = wei_acq.optimise(bounds, n_restarts=self.n_restarts_wei,
                                     rng=self.rng)

            # ── Step 2: compute ES for basket ∪ {x_wei} (Eq. 28) ──
            if len(basket_designs) > 0:
                es_values = es_acq.compute(
                    basket_designs, basket_idx, x_wei, bounds, wei_acq
                )
                best_es_idx = int(np.argmax(es_values))
                if best_es_idx < len(basket_designs):
                    # Thaw an existing design
                    x_es     = basket_designs[best_es_idx]
                    thaw_idx = basket_idx[best_es_idx]
                    g_new    = self._run_batch(x_es)
                    self.gp.update_curve(thaw_idx, g_new)
                    total_sims += self.batch_size
                    cur_yield   = float(np.mean(self.gp.curves[thaw_idx]))
                else:
                    # Freeze all basket, start fresh at x*_wEI
                    g_new = self._run_batch(x_wei)
                    self.gp.add_design(x_wei, np.array([g_new]))
                    total_sims += self.batch_size
                    cur_yield   = g_new
            else:
                # No basket yet — just evaluate x_wei
                g_new = self._run_batch(x_wei)
                self.gp.add_design(x_wei, np.array([g_new]))
                total_sims += self.batch_size
                cur_yield   = g_new

            # ── Update best ──
            if cur_yield > best_yield:
                best_yield  = cur_yield
                best_design = (x_wei if (len(basket_designs) == 0
                               or best_es_idx == len(basket_designs))
                               else basket_designs[best_es_idx]).copy()

            result.add_checkpoint(total_sims, best_yield)

            if self.verbose and hasattr(iterator, "set_postfix"):
                iterator.set_postfix({"best_Y": f"{best_yield:.3f}",
                                      "sims": total_sims})

            # ── Early stopping ──
            if best_yield >= self.yield_target:
                if self.verbose:
                    print(f"\n  Target {self.yield_target} reached at iter {iteration}, "
                          f"sims={total_sims}")
                break

        # ── Finalise ──
        # Verify best design with high-accuracy MC (like the paper's 50k runs)
        if best_design is not None:
            final_yield = self._high_accuracy_yield(best_design, n=1000)
        else:
            final_yield = best_yield

        result.best_yield   = final_yield
        result.best_design  = best_design
        result.total_sims   = total_sims
        result.all_designs  = [d.copy() for d in self.gp.designs]
        result.all_curves   = [c.copy() for c in self.gp.curves]

        if self.verbose:
            print(f"\n=== Done: best_yield={final_yield:.4f}, total_sims={total_sims} ===")

        return result

    def _high_accuracy_yield(self, x: np.ndarray, n: int = 1000) -> float:
        """High-accuracy MC estimate at a given design (paper uses 50k; we use 1k for speed)."""
        s_batch = self.sampler.sample(n)
        results = self.circuit.passes_batch(x, s_batch, n_workers=self.n_workers)
        return float(np.mean(results))
