"""
experiments/run_ftbo_ngspice.py
--------------------------------
FTBO sweep using the NGSpice-backed comparator.
Sweeps rhos=[0.0, 0.3, 0.6, 0.9], 5 repeats per rho.

All (rho × rep) pairs run in parallel across available CPU cores.
Each worker process creates its own NGSpiceComparator (and NGSpice subprocess),
so there is no shared state between workers.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from circuit.ngspice_comparator import NGSpiceComparator
from utils.sampling import CorrelatedSampler, build_correlation_matrix, mc_yield_batch
from ftbo.optimizer import FTBOOptimizer

FIGURE_DIR   = Path(__file__).parent / "figures"
SEED         = 42
SIGMA_VTH    = 10e-3
N_PROCESS    = 12
N_CORES      = 16   # outer parallelism: (rho × rep) tasks
N_WORKERS    = 16   # inner parallelism: NGSpice calls within a batch


def make_sampler(rho, seed=SEED):
    Sigma = build_correlation_matrix(N_PROCESS, rho, "compound") * SIGMA_VTH**2
    return CorrelatedSampler(Sigma, seed=seed), Sigma


def naive_mc_baseline(circuit, sampler, yield_target,
                      n_yield_samples=300, n_max_designs=200,
                      seed=SEED, n_workers=N_WORKERS):
    """Random search baseline — mirrors the synthetic experiment exactly."""
    rng = np.random.default_rng(seed)
    best_yield, total_sims = 0.0, 0
    for _ in range(n_max_designs):
        x       = circuit.sample_random_design(rng)
        s_batch = sampler.sample(n_yield_samples)
        results = circuit.passes_batch(x, s_batch, n_workers=n_workers)
        y_est   = float(np.mean(results))
        total_sims += n_yield_samples
        if y_est > best_yield:
            best_yield = y_est
        if best_yield >= yield_target:
            break
    return best_yield, total_sims


def run_single_rep(args):
    """
    Worker function — one (rho, rep) pair.
    Creates its own circuit and sampler so nothing is shared across processes.
    """
    rho, rep, tgt, max_iter = args
    seed_r = SEED + rep * 100

    circuit  = NGSpiceComparator(mode="transient")
    sampler, Sigma = make_sampler(rho, seed=seed_r)

    opt = FTBOOptimizer(
        circuit=circuit, sampler=sampler, batch_size=300,
        basket_size=5, max_iter=max_iter, n_init=5,
        yield_target=tgt, n_restarts_wei=2,
        seed=seed_r, verbose=False, n_workers=N_WORKERS,
    )
    r = opt.run()
    ftbo_sims, ftbo_yield = r.total_sims, r.best_yield

    # Baseline
    circuit2 = NGSpiceComparator(mode="transient")
    sampler2, _ = make_sampler(rho, seed=seed_r)
    base_yield, base_sims = naive_mc_baseline(
        circuit2, sampler2, tgt, n_yield_samples=300, seed=seed_r)

    print(f"  rho={rho} rep={rep+1}: "
          f"FTBO={ftbo_sims}({ftbo_yield:.3f})  Base={base_sims}({base_yield:.3f})",
          flush=True)

    return rho, rep, ftbo_sims, ftbo_yield, base_sims, base_yield


if __name__ == "__main__":
    rho_values = [round(i / 10, 1) for i in range(10)]
    n_repeats  = 5
    max_iter   = 40

    # ── Per-rho targets ──────────────────────────────────────────────────────
    print("Computing per-rho targets via NGSpice...")
    circuit_ref = NGSpiceComparator(mode="transient")
    x_def       = NGSpiceComparator.default_design()
    targets = {}
    for rho in rho_values:
        _, Sigma = make_sampler(rho)
        circuit_ref.clear_cache()
        y_ref, _ = mc_yield_batch(x_def, circuit_ref.passes,
                                  CorrelatedSampler(Sigma, seed=SEED),
                                  n_samples=300)
        targets[rho] = round(0.92 * y_ref, 3)
        print(f"  rho={rho}: MC yield={y_ref:.3f}  target={targets[rho]:.3f}")

    # ── Build all tasks ──────────────────────────────────────────────────────
    tasks = [
        (rho, rep, targets[rho], max_iter)
        for rho in rho_values
        for rep in range(n_repeats)
    ]  # 4 rhos × 5 reps = 20 tasks; all fit on 16 cores with 1 spare

    # ── Run in parallel ──────────────────────────────────────────────────────
    raw = []  # list of (rho, rep, ftbo_sims, ftbo_yield, base_sims, base_yield)
    print(f"\nRunning {len(tasks)} tasks on up to {N_CORES} cores...")
    with ProcessPoolExecutor(max_workers=N_CORES) as pool:
        futures = {pool.submit(run_single_rep, t): t for t in tasks}
        for fut in as_completed(futures):
            raw.append(fut.result())

    # ── Aggregate per rho ────────────────────────────────────────────────────
    from collections import defaultdict
    by_rho = defaultdict(lambda: {"ftbo_sims": [], "ftbo_yield": [],
                                   "base_sims": [], "base_yield": []})
    for rho, rep, fs, fy, bs, by_ in raw:
        by_rho[rho]["ftbo_sims"].append(fs)
        by_rho[rho]["ftbo_yield"].append(fy)
        by_rho[rho]["base_sims"].append(bs)
        by_rho[rho]["base_yield"].append(by_)

    results = {"rho": [], "target": [], "ftbo_sims": [], "ftbo_yield": [],
               "base_sims": [], "base_yield": [], "speedup": []}

    print("\n── Summary ──")
    for rho in rho_values:
        d = by_rho[rho]
        fs = np.mean(d["ftbo_sims"])
        fy = np.mean(d["ftbo_yield"])
        bs = np.mean(d["base_sims"])
        by_ = np.mean(d["base_yield"])
        sp  = bs / max(fs, 1)
        results["rho"].append(rho)
        results["target"].append(targets[rho])
        results["ftbo_sims"].append(fs)
        results["ftbo_yield"].append(fy)
        results["base_sims"].append(bs)
        results["base_yield"].append(by_)
        results["speedup"].append(sp)
        print(f"  rho={rho}: FTBO={fs:.0f}  Base={bs:.0f}  "
              f"Speedup={sp:.2f}x  Yield(FTBO={fy:.3f}, Base={by_:.3f})")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    rhos = results["rho"]

    ax = axes[0]
    ax.plot(rhos, results["base_sims"],  "ks--", label="Naive baseline", lw=2)
    ax.plot(rhos, results["ftbo_sims"],  "b^-",  label="FTBO (NGSpice)", lw=2)
    ax.set_xlabel("Correlation ρ"); ax.set_ylabel("Simulations to target")
    ax.set_title("Simulation Cost"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(rhos, results["speedup"], "r*-", lw=2, ms=10)
    ax.axhline(1, color="gray", ls="--", alpha=0.5)
    ax.set_xlabel("Correlation ρ"); ax.set_ylabel("Speedup vs baseline")
    ax.set_title("FTBO Speedup"); ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(rhos, results["base_yield"],  "ks--", label="Naive baseline", lw=2)
    ax.plot(rhos, results["ftbo_yield"],  "b^-",  label="FTBO (NGSpice)", lw=2)
    ax.plot(rhos, results["target"],      "r--",  label="Target",         lw=1.5, alpha=0.7)
    ax.set_xlabel("Correlation ρ"); ax.set_ylabel("Best yield found")
    ax.set_title("Yield Quality"); ax.legend(); ax.grid(alpha=0.3)

    fig.suptitle("FTBO with NGSpice-Backed Comparator (5 repeats per ρ)")
    plt.tight_layout()
    out = FIGURE_DIR / "ftbo_ngspice_results.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"\nFigure saved: {out}")
    print("NGSpice FTBO experiments complete.")
