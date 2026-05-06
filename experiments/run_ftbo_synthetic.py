"""
experiments/run_ftbo_synthetic.py
----------------------------------
Main FTBO experiment on the synthetic comparator model.

Sweeps the process variation correlation level rho in {0, 0.3, 0.6, 0.9}
and for each level runs FTBO with:
  (a) Standard Matérn-5/2 kernel  (paper's approach)
  (b) Sigma-weighted Matérn-5/2   (our extension)

Metrics recorded:
  - Total simulations to reach yield_target (speedup proxy)
  - Final yield of returned design
  - Convergence curve (best yield vs cumulative simulations)

Also runs a naive full-MC baseline (no Bayesian opt) for speedup comparison.

Outputs: figures + CSV in experiments/figures/
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from pathlib import Path
from dataclasses import asdict

from circuit.synthetic_comparator import SyntheticComparator
from utils.sampling import CorrelatedSampler, build_correlation_matrix
from ftbo.optimizer import FTBOOptimizer, FTBOResult

FIGURE_DIR = Path(__file__).parent / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

SEED        = 42
SIGMA_VTH   = 10e-3    # 10 mV per transistor (matches the 180-nm model)
N_PROCESS   = 12

# Fraction of analytical yield used as per-ρ target (gives FTBO a reachable goal)
TARGET_FRACTION = 0.92


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_sampler(rho: float, structure: str = "compound", seed: int = SEED
                 ) -> tuple[CorrelatedSampler, np.ndarray]:
    """Build sampler and return (sampler, Sigma)."""
    Sigma_corr = build_correlation_matrix(N_PROCESS, rho, structure=structure)
    Sigma      = Sigma_corr * SIGMA_VTH**2
    return CorrelatedSampler(Sigma, seed=seed), Sigma


def compute_rho_targets(
    rho_values: list,
    circuit: SyntheticComparator = None,
    target_fraction: float = TARGET_FRACTION,
) -> dict:
    """
    For each rho, set target = target_fraction * analytical_yield_of_default_design.

    The default design is a known-good design, so this guarantees FTBO can reach
    the target (it just needs to find a design at least as good as the default).
    Using a per-rho target avoids the ρ=0 case where 0.90 is physically impossible.
    """
    if circuit is None:
        circuit = SyntheticComparator(sigma_vth=SIGMA_VTH)
    x_default = SyntheticComparator.default_design()
    targets = {}
    print("\nPer-ρ yield targets (92% of default-design analytical yield):")
    for rho in rho_values:
        _, Sigma = make_sampler(rho, seed=SEED)
        y_ref    = circuit.analytical_yield(x_default, Sigma)
        targets[rho] = round(target_fraction * y_ref, 3)
        print(f"  ρ={rho}: default-design yield={y_ref:.4f}  →  target={targets[rho]:.3f}")
    return targets


def naive_mc_baseline(
    circuit: SyntheticComparator,
    sampler: CorrelatedSampler,
    yield_target: float = 0.95,
    n_random_designs: int = 200,
    n_yield_samples:  int = 300,
    seed: int = SEED,
) -> tuple[float, int]:
    """
    Baseline: random search + MC yield estimate for each design.
    Returns (best yield found, total simulations used).
    """
    rng = np.random.default_rng(seed)
    best_yield  = 0.0
    total_sims  = 0
    for _ in range(n_random_designs):
        x       = circuit.sample_random_design(rng)
        s_batch = sampler.sample(n_yield_samples)
        y_est   = float(np.mean([circuit.passes(x, s) for s in s_batch]))
        total_sims += n_yield_samples
        if y_est > best_yield:
            best_yield = y_est
        if best_yield >= yield_target:
            break
    return best_yield, total_sims


# ─────────────────────────────────────────────────────────────────────────────
# Single FTBO run
# ─────────────────────────────────────────────────────────────────────────────

def run_ftbo(
    circuit:          SyntheticComparator,
    sampler:          CorrelatedSampler,
    Sigma:            np.ndarray,
    use_sigma_kernel: bool  = False,
    yield_target:     float = 0.95,
    max_iter:         int   = 100,
    seed:             int   = SEED,
    verbose:          bool  = False,
) -> FTBOResult:
    opt = FTBOOptimizer(
        circuit          = circuit,
        sampler          = sampler,
        batch_size       = 30,
        basket_size      = 10,
        max_iter         = max_iter,
        n_init           = 8,
        yield_target     = yield_target,
        n_restarts_wei   = 3,
        use_sigma_kernel = use_sigma_kernel,
        Sigma            = Sigma,
        seed             = seed,
        verbose          = verbose,
    )
    return opt.run()


# ─────────────────────────────────────────────────────────────────────────────
# Sweep over correlation levels
# ─────────────────────────────────────────────────────────────────────────────

def sweep_correlation(
    rho_values:    list         = None,
    n_repeats:     int          = 3,
    yield_targets = None,
    max_iter:      int          = 80,
):
    """
    For each rho, run FTBO (standard + sigma-kernel) and naive baseline.
    Average over n_repeats random seeds.

    yield_targets : dict {rho: target} or single float applied to all rho.
                    If None, auto-computed as TARGET_FRACTION * default-design yield.
    """
    if rho_values is None:
        rho_values = [0.0, 0.3, 0.6, 0.9]

    circuit = SyntheticComparator(sigma_vth=SIGMA_VTH)

    # Resolve per-ρ targets
    if yield_targets is None:
        yield_targets = compute_rho_targets(rho_values, circuit)
    elif isinstance(yield_targets, (int, float)):
        yield_targets = {rho: float(yield_targets) for rho in rho_values}

    results = {
        "rho":              [],
        "yield_target":     [],   # per-rho target used
        "ftbo_sims":        [],   # FTBO standard kernel
        "ftbo_yield":       [],
        "ftbo_sk_sims":     [],   # FTBO Sigma-kernel (our extension)
        "ftbo_sk_yield":    [],
        "baseline_sims":    [],   # naive MC baseline
        "baseline_yield":   [],
        "ftbo_speedup":     [],   # baseline / ftbo
        "ftbo_sk_speedup":  [],
    }

    print("\n" + "="*60)
    print(f"Sweeping correlation ρ ∈ {rho_values}")
    print(f"  {n_repeats} repeats per ρ,  per-rho targets={yield_targets}")
    print("="*60)

    for rho in rho_values:
        yield_target = yield_targets[rho]
        print(f"\n── ρ = {rho}  (target={yield_target:.3f}) ──")
        ftbo_sims_list    = []
        ftbo_yield_list   = []
        ftbo_sk_sims_list = []
        ftbo_sk_yield_list= []
        base_sims_list    = []
        base_yield_list   = []

        for rep in range(n_repeats):
            seed_r = SEED + rep * 100

            sampler, Sigma = make_sampler(rho, seed=seed_r)

            # ── FTBO standard ──
            r_std = run_ftbo(circuit, sampler, Sigma,
                             use_sigma_kernel=False,
                             yield_target=yield_target,
                             max_iter=max_iter, seed=seed_r)
            ftbo_sims_list.append(r_std.total_sims)
            ftbo_yield_list.append(r_std.best_yield)

            # ── FTBO Sigma-kernel ──
            sampler2, _ = make_sampler(rho, seed=seed_r)
            r_sk  = run_ftbo(circuit, sampler2, Sigma,
                             use_sigma_kernel=True,
                             yield_target=yield_target,
                             max_iter=max_iter, seed=seed_r)
            ftbo_sk_sims_list.append(r_sk.total_sims)
            ftbo_sk_yield_list.append(r_sk.best_yield)

            # ── Baseline ──
            sampler3, _ = make_sampler(rho, seed=seed_r)
            by, bs = naive_mc_baseline(circuit, sampler3,
                                       yield_target=yield_target,
                                       seed=seed_r)
            base_sims_list.append(bs)
            base_yield_list.append(by)

            print(f"  rep {rep+1}: FTBO={r_std.total_sims} sims ({r_std.best_yield:.3f}), "
                  f"FTBO+SK={r_sk.total_sims} sims ({r_sk.best_yield:.3f}), "
                  f"Baseline={bs} sims ({by:.3f})")

        results["rho"].append(rho)
        results["yield_target"].append(yield_target)
        results["ftbo_sims"].append(np.mean(ftbo_sims_list))
        results["ftbo_yield"].append(np.mean(ftbo_yield_list))
        results["ftbo_sk_sims"].append(np.mean(ftbo_sk_sims_list))
        results["ftbo_sk_yield"].append(np.mean(ftbo_sk_yield_list))
        results["baseline_sims"].append(np.mean(base_sims_list))
        results["baseline_yield"].append(np.mean(base_yield_list))

        base_mean = np.mean(base_sims_list)
        results["ftbo_speedup"].append(base_mean / max(np.mean(ftbo_sims_list), 1))
        results["ftbo_sk_speedup"].append(base_mean / max(np.mean(ftbo_sk_sims_list), 1))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Single detailed run  (for convergence curve plots)
# ─────────────────────────────────────────────────────────────────────────────

def detailed_run(rho: float = 0.0, yield_target: float = None, max_iter: int = 100):
    """Run one detailed FTBO experiment and return convergence curves."""
    circuit = SyntheticComparator(sigma_vth=SIGMA_VTH)
    sampler, Sigma = make_sampler(rho, seed=SEED)
    if yield_target is None:
        yield_target = compute_rho_targets([rho], circuit)[rho]

    print(f"\nDetailed run: ρ={rho}, target={yield_target:.3f}")
    result = run_ftbo(circuit, sampler, Sigma,
                      use_sigma_kernel=False,
                      yield_target=yield_target,
                      max_iter=max_iter,
                      seed=SEED,
                      verbose=True)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_yield_vs_correlation(
    rho_fine: np.ndarray = None,
    structures: list = None,
):
    """
    Plot analytical yield of the default design vs correlation ρ for several
    process-variation structures.

    This motivates the per-ρ target choice and explains the key physics:
    a differential comparator benefits from correlated noise because the
    differential structure cancels common-mode Vth shifts (J_Voff row sums to ~0).
    """
    if rho_fine is None:
        rho_fine = np.linspace(0.0, 0.95, 20)
    if structures is None:
        structures = [("compound", "Compound (all-pairs ρ)"),
                      ("ar1",      "AR(1) ρ"),
                      ("spatial",  "Spatial ρ")]

    circuit   = SyntheticComparator(sigma_vth=SIGMA_VTH)
    x_default = SyntheticComparator.default_design()

    fig, ax = plt.subplots(figsize=(8, 5))
    colors  = ["steelblue", "darkorange", "seagreen"]

    for (struct, label), color in zip(structures, colors):
        yields = []
        for rho in rho_fine:
            _, Sigma = make_sampler(rho, structure=struct, seed=SEED)
            yields.append(circuit.analytical_yield(x_default, Sigma))
        ax.plot(rho_fine, yields, "-o", color=color, markersize=4,
                linewidth=2, label=label)

    # Mark the per-ρ targets used in the sweep (compound only)
    sweep_rhos = [0.0, 0.3, 0.6, 0.9]
    _, Sigma0 = make_sampler(0.0, seed=SEED)
    targets = compute_rho_targets(sweep_rhos, circuit)
    target_yields = [targets[r] for r in sweep_rhos]
    ax.scatter(sweep_rhos, target_yields, marker="*", s=120, color="red",
               zorder=5, label=f"Sweep targets ({int(TARGET_FRACTION*100)}% of default yield)")

    ax.set_xlabel("Correlation ρ", fontsize=12)
    ax.set_ylabel("Analytical yield  Y(x_default, Σ(ρ))", fontsize=12)
    ax.set_title(
        "Max Achievable Yield vs Process Variation Correlation\n"
        "Default design — differential cancellation raises yield with ρ",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)

    # Annotate the physical insight
    ax.annotate(
        "Differential circuit: Var[Voff] ∝ (1−ρ)\n→ correlated noise partially cancels",
        xy=(0.5, ax.get_ylim()[0] + 0.05),
        fontsize=8,
        color="gray",
        ha="center",
    )

    plt.tight_layout()
    out = FIGURE_DIR / "yield_vs_correlation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Figure saved: {out}")
    return targets


def plot_sweep_results(results: dict):
    rhos         = results["rho"]
    ftbo_sims    = results["ftbo_sims"]
    ftbo_sk_sims = results["ftbo_sk_sims"]
    base_sims    = results["baseline_sims"]
    ftbo_speedup = results["ftbo_speedup"]
    ftbo_sk_sp   = results["ftbo_sk_speedup"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # ── Panel 1: simulations used ──
    ax = axes[0]
    ax.plot(rhos, base_sims,    "ks--", label="Naive MC baseline", linewidth=2)
    ax.plot(rhos, ftbo_sims,    "b^-",  label="FTBO (standard Σ=I kernel)", linewidth=2)
    ax.plot(rhos, ftbo_sk_sims, "r*-",  label="FTBO (Σ-weighted kernel)", linewidth=2)
    ax.set_xlabel("Correlation ρ")
    ax.set_ylabel("Simulations to reach target yield")
    ax.set_title("Simulation Cost vs Correlation")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Panel 2: speedup ──
    ax = axes[1]
    ax.plot(rhos, ftbo_speedup, "b^-",  label="FTBO standard", linewidth=2)
    ax.plot(rhos, ftbo_sk_sp,   "r*-",  label="FTBO Σ-kernel", linewidth=2)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="No speedup")
    ax.set_xlabel("Correlation ρ")
    ax.set_ylabel("Speedup vs naive baseline")
    ax.set_title("FTBO Speedup vs Correlation Level")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Panel 3: final yield quality ──
    ax = axes[2]
    ax.plot(rhos, results["ftbo_yield"],    "b^-",  label="FTBO standard", linewidth=2)
    ax.plot(rhos, results["ftbo_sk_yield"], "r*-",  label="FTBO Σ-kernel", linewidth=2)
    ax.plot(rhos, results["baseline_yield"],"ks--", label="Naive baseline", linewidth=2)
    if "yield_target" in results:
        ax.plot(rhos, results["yield_target"], "g:^", label="Target (per-ρ)", linewidth=1.5, alpha=0.8)
    ax.set_xlabel("Correlation ρ")
    ax.set_ylabel("Best yield found")
    ax.set_title("Yield Quality vs Correlation Level")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    fig.suptitle(
        "FTBO Performance on Synthetic Comparator\n"
        "Under Varying Process Variation Correlation Σ"
    )
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "ftbo_sweep_results.png", dpi=150)
    plt.close(fig)
    print(f"\nFigure saved: {FIGURE_DIR / 'ftbo_sweep_results.png'}")


def plot_convergence_curves(results_by_rho: dict):
    """Plot best-yield-vs-sims convergence curve for each rho."""
    fig, ax = plt.subplots(figsize=(9, 6))
    colors  = plt.cm.plasma(np.linspace(0, 0.85, len(results_by_rho)))

    for (rho, result), color in zip(results_by_rho.items(), colors):
        sims   = result.sim_history
        yields = result.yield_history
        ax.plot(sims, yields, "-", color=color, linewidth=2,
                label=f"ρ={rho}")

    ax.set_xlabel("Cumulative simulations")
    ax.set_ylabel("Best yield found so far")
    ax.set_title("FTBO Convergence Curves Under Correlated Process Variations")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "ftbo_convergence_curves.png", dpi=150)
    plt.close(fig)
    print(f"Figure saved: {FIGURE_DIR / 'ftbo_convergence_curves.png'}")


def save_csv(results: dict):
    path = FIGURE_DIR / "sweep_results.csv"
    keys = list(results.keys())
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for row in zip(*[results[k] for k in keys]):
            writer.writerow([f"{v:.4f}" for v in row])
    print(f"CSV saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rhos", nargs="+", type=float,
                        default=[0.0, 0.3, 0.6, 0.9])
    parser.add_argument("--repeats",      type=int,   default=3)
    parser.add_argument("--max-iter",     type=int,   default=80)
    parser.add_argument("--yield-target", type=float, default=None,
                        help="Fixed target for all ρ (default: auto per-ρ)")
    parser.add_argument("--detail-rho",   type=float, default=None,
                        help="Run one detailed experiment at this rho")
    args = parser.parse_args()

    if args.detail_rho is not None:
        _, Sigma_d = make_sampler(args.detail_rho, seed=SEED)
        circuit_d  = SyntheticComparator(sigma_vth=SIGMA_VTH)
        t = (args.yield_target if args.yield_target is not None
             else compute_rho_targets([args.detail_rho], circuit_d)[args.detail_rho])
        result = detailed_run(rho=args.detail_rho,
                              yield_target=t,
                              max_iter=args.max_iter)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(result.sim_history, result.yield_history, "b-o", markersize=3)
        ax.axhline(t, color="red", linestyle="--", linewidth=1.5, label=f"Target={t:.3f}")
        ax.set_xlabel("Simulations")
        ax.set_ylabel("Best yield")
        ax.set_title(f"FTBO convergence  (ρ={args.detail_rho})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out = FIGURE_DIR / f"convergence_rho{args.detail_rho}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Figure saved: {out}")
    else:
        # Figure 0: yield vs correlation
        print("\nGenerating yield-vs-correlation figure...")
        plot_yield_vs_correlation()

        # Compute per-rho targets for all requested rho values
        targets = compute_rho_targets(args.rhos)

        # Override with fixed target if supplied
        if args.yield_target is not None:
            targets = args.yield_target

        # Full sweep with per-ρ targets
        sweep_res = sweep_correlation(
            rho_values    = args.rhos,
            n_repeats     = args.repeats,
            yield_targets = targets,
            max_iter      = args.max_iter,
        )
        plot_sweep_results(sweep_res)
        save_csv(sweep_res)

        # Convergence curves for each rho (single run, per-ρ target)
        print("\nGenerating convergence curves...")
        circuit = SyntheticComparator(sigma_vth=SIGMA_VTH)
        conv_results = {}
        rho_targets = targets if isinstance(targets, dict) else {r: targets for r in args.rhos}
        for rho in args.rhos:
            sampler, Sigma = make_sampler(rho, seed=SEED)
            r = run_ftbo(circuit, sampler, Sigma,
                         use_sigma_kernel=False,
                         yield_target=rho_targets[rho],
                         max_iter=args.max_iter,
                         seed=SEED, verbose=False)
            conv_results[rho] = r
        plot_convergence_curves(conv_results)

        print("\nAll experiments complete.")
