"""
experiments/validate_mc.py
--------------------------
Validates the key theoretical claim from PS4 P5(d):

    "The Monte Carlo yield estimator Y_hat(x) = (1/N) sum_i I(x, s^(i))
     with s^(i) ~ N(0, Sigma) remains unbiased with variance Y(1-Y)/N
     regardless of Sigma."

Three experiments:
  E1. Bias check: compare MC mean to analytical yield Y(x) for several Sigma
  E2. Variance check: empirical Var[Y_hat] vs theoretical Y(1-Y)/N
  E3. Convergence curves: show freeze-thaw convergence is similar under different Sigma

Outputs: figures saved to experiments/figures/
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from circuit.synthetic_comparator import SyntheticComparator
from utils.sampling import CorrelatedSampler, build_correlation_matrix, mc_yield_estimate

FIGURE_DIR = Path(__file__).parent / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

SEED = 42
RNG  = np.random.default_rng(SEED)


# ─────────────────────────────────────────────────────────────────────────────
# Shared setup
# ─────────────────────────────────────────────────────────────────────────────

def make_circuit_and_design():
    circuit = SyntheticComparator(sigma_vth=10e-3)
    x       = SyntheticComparator.default_design()
    return circuit, x


SIGMA_CONFIGS = {
    "Independent (Σ=I)":            ("compound", 0.0),
    "Low correlation (ρ=0.3)":      ("compound", 0.3),
    "Medium correlation (ρ=0.6)":   ("compound", 0.6),
    "High correlation (ρ=0.9)":     ("compound", 0.9),
    "AR(1) ρ=0.5":                  ("ar1",      0.5),
    "Spatial ρ=0.7":                ("spatial",  0.7),
}


# ─────────────────────────────────────────────────────────────────────────────
# E1: Bias check
# ─────────────────────────────────────────────────────────────────────────────

def experiment_bias(n_repeats: int = 50, n_samples: int = 500):
    """
    For each Sigma config, run n_repeats independent MC yield estimates
    and compare mean to analytical yield.  Should be zero-bias.
    """
    print("\n" + "="*60)
    print("E1: Bias check (mean of MC estimates vs analytical yield)")
    print("="*60)

    circuit, x = make_circuit_and_design()
    results = {}

    for label, (struct, rho) in SIGMA_CONFIGS.items():
        Sigma  = build_correlation_matrix(12, rho, structure=struct)
        Sigma  *= (10e-3)**2    # scale by sigma_vth^2

        sampler    = CorrelatedSampler(Sigma, seed=SEED)
        analytical = circuit.analytical_yield(x, Sigma)

        mc_estimates = []
        for rep in range(n_repeats):
            s_batch = sampler.sample(n_samples)
            est = float(np.mean([circuit.passes(x, s) for s in s_batch]))
            mc_estimates.append(est)

        mc_mean = np.mean(mc_estimates)
        bias    = mc_mean - analytical
        se      = np.std(mc_estimates) / np.sqrt(n_repeats)

        results[label] = {
            "analytical": analytical,
            "mc_mean":    mc_mean,
            "bias":       bias,
            "se":         se,
            "estimates":  mc_estimates,
        }

        print(f"  {label:<35s}  analytical={analytical:.4f}  "
              f"MC_mean={mc_mean:.4f}  bias={bias:+.4f} ± {se:.4f}")

    # ── Plot ──
    fig, ax = plt.subplots(figsize=(10, 5))
    labels  = list(results.keys())
    biases  = [results[l]["bias"] for l in labels]
    ses     = [results[l]["se"]   for l in labels]

    x_pos = np.arange(len(labels))
    bars  = ax.bar(x_pos, biases, yerr=ses, capsize=5, alpha=0.8, color="steelblue")
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Bias (MC mean − analytical yield)")
    ax.set_title(
        "E1: MC Yield Estimator Bias under Correlated Process Variations\n"
        f"(N={n_samples} samples/estimate, {n_repeats} repeats)"
    )
    ax.set_ylim(-0.1, 0.1)
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "e1_bias_check.png", dpi=150)
    plt.close(fig)
    print(f"  Figure saved: {FIGURE_DIR / 'e1_bias_check.png'}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# E2: Variance check
# ─────────────────────────────────────────────────────────────────────────────

def experiment_variance(n_repeats: int = 200, sample_sizes: list = None):
    """
    Verify that Var[Y_hat] = Y(1-Y)/N for all Sigma, at several N.
    """
    if sample_sizes is None:
        sample_sizes = [30, 60, 120, 300, 600, 1200]

    print("\n" + "="*60)
    print("E2: Variance check  Var[Y_hat] vs Y(1-Y)/N")
    print("="*60)

    circuit, x = make_circuit_and_design()
    fig, ax    = plt.subplots(figsize=(8, 6))
    colors     = plt.cm.viridis(np.linspace(0, 1, len(SIGMA_CONFIGS)))

    for (label, (struct, rho)), color in zip(SIGMA_CONFIGS.items(), colors):
        Sigma  = build_correlation_matrix(12, rho, structure=struct)
        Sigma *= (10e-3)**2
        sampler    = CorrelatedSampler(Sigma, seed=SEED)
        analytical = circuit.analytical_yield(x, Sigma)
        theoretical_base = analytical * (1 - analytical)   # Y(1-Y)

        emp_vars = []
        for N in sample_sizes:
            estimates = []
            for _ in range(n_repeats):
                s_batch = sampler.sample(N)
                est = float(np.mean([circuit.passes(x, s) for s in s_batch]))
                estimates.append(est)
            emp_vars.append(np.var(estimates))

        theoretical_vars = [theoretical_base / N for N in sample_sizes]

        ax.plot(sample_sizes, emp_vars,          "o--", color=color,
                label=f"{label} (empirical)")
        ax.plot(sample_sizes, theoretical_vars,  "-",   color=color, alpha=0.5)

    # Reference line
    ax.plot([], [], "k-",  alpha=0.5, label="Theoretical Y(1-Y)/N")
    ax.plot([], [], "ko--", alpha=0.5, label="Empirical variance")
    ax.set_xlabel("N (MC samples per estimate)")
    ax.set_ylabel("Var[Ŷ(x)]")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(
        "E2: Variance of MC Yield Estimator\n"
        "Solid line = theoretical Y(1-Y)/N  |  Dashed = empirical"
    )
    ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "e2_variance_check.png", dpi=150)
    plt.close(fig)
    print(f"  Figure saved: {FIGURE_DIR / 'e2_variance_check.png'}")


# ─────────────────────────────────────────────────────────────────────────────
# E3: Convergence curves
# ─────────────────────────────────────────────────────────────────────────────

def experiment_convergence_curves(n_designs: int = 5, max_batches: int = 40):
    """
    Show that yield estimate curves converge to the true yield regardless of Sigma.
    This validates that the freeze-thaw convergence model is Sigma-independent.
    """
    print("\n" + "="*60)
    print("E3: Yield estimate convergence curves under different Σ")
    print("="*60)

    circuit, x_star = make_circuit_and_design()
    batch_size = 30

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    axes_flat = axes.flatten()

    for ax, (label, (struct, rho)) in zip(axes_flat, SIGMA_CONFIGS.items()):
        Sigma  = build_correlation_matrix(12, rho, structure=struct)
        Sigma *= (10e-3)**2
        sampler    = CorrelatedSampler(Sigma, seed=SEED)
        analytical = circuit.analytical_yield(x_star, Sigma)

        # Run multiple designs to show freeze-thaw curves
        local_rng = np.random.default_rng(SEED)
        designs   = [x_star]
        for _ in range(n_designs - 1):
            designs.append(circuit.sample_random_design(local_rng))

        for x_d in designs:
            Y_true = circuit.analytical_yield(x_d, Sigma)
            curve  = []
            passes = 0
            total  = 0
            for b in range(max_batches):
                s_batch = sampler.sample(batch_size)
                passes += sum(circuit.passes(x_d, s) for s in s_batch)
                total  += batch_size
                curve.append(passes / total)
            batches = np.arange(1, max_batches + 1)
            ax.plot(batches * batch_size, curve, alpha=0.6, linewidth=1)
            ax.axhline(Y_true, linestyle="--", alpha=0.4, linewidth=0.8)

        ax.set_title(label, fontsize=9)
        ax.set_xlabel("Simulations", fontsize=8)
        ax.set_ylabel("Yield estimate", fontsize=8)
        ax.set_ylim(0, 1)

        print(f"  {label}: true Y(x*)={analytical:.4f}")

    fig.suptitle(
        "E3: Yield Estimate Convergence Curves Under Different Σ\n"
        "(Dashed = analytical true yield; each line = one design)"
    )
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "e3_convergence_curves.png", dpi=150)
    plt.close(fig)
    print(f"  Figure saved: {FIGURE_DIR / 'e3_convergence_curves.png'}")


# ─────────────────────────────────────────────────────────────────────────────
# E4: Distribution of Y_hat (should be Gaussian by CLT)
# ─────────────────────────────────────────────────────────────────────────────

def experiment_distribution(n_repeats: int = 500, n_samples: int = 300):
    """
    Show that Y_hat ~ N(Y, Y(1-Y)/N) by CLT, regardless of Sigma.
    """
    print("\n" + "="*60)
    print("E4: Distribution of Y_hat (CLT check)")
    print("="*60)

    from scipy.stats import norm

    circuit, x = make_circuit_and_design()
    configs_subset = dict(list(SIGMA_CONFIGS.items())[:4])   # first 4 configs

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    for ax, (label, (struct, rho)) in zip(axes, configs_subset.items()):
        Sigma  = build_correlation_matrix(12, rho, structure=struct)
        Sigma *= (10e-3)**2
        sampler    = CorrelatedSampler(Sigma, seed=SEED)
        analytical = circuit.analytical_yield(x, Sigma)
        theoretical_std = np.sqrt(analytical * (1 - analytical) / n_samples)

        estimates = []
        for _ in range(n_repeats):
            s_batch = sampler.sample(n_samples)
            est = float(np.mean([circuit.passes(x, s) for s in s_batch]))
            estimates.append(est)

        estimates = np.array(estimates)
        ax.hist(estimates, bins=30, density=True, alpha=0.7, color="steelblue",
                label="MC estimates")
        xs = np.linspace(estimates.min() - 3 * theoretical_std,
                         estimates.max() + 3 * theoretical_std, 200)
        ax.plot(xs, norm.pdf(xs, analytical, theoretical_std), "r-",
                linewidth=2, label=f"N(Y, Y(1-Y)/N)")
        ax.axvline(analytical, color="green", linestyle="--", linewidth=1.5,
                   label=f"True Y={analytical:.3f}")
        ax.set_title(label, fontsize=8)
        ax.set_xlabel("Ŷ(x)")
        ax.legend(fontsize=7)

        emp_mean = estimates.mean()
        emp_std  = estimates.std()
        print(f"  {label}: E[Ŷ]={emp_mean:.4f} (true={analytical:.4f}), "
              f"std={emp_std:.4f} (theory={theoretical_std:.4f})")

    fig.suptitle(
        f"E4: Distribution of MC Yield Estimator (N={n_samples} samples)\n"
        "Should follow N(Y, Y(1-Y)/N) by CLT, regardless of Σ"
    )
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "e4_distribution.png", dpi=150)
    plt.close(fig)
    print(f"  Figure saved: {FIGURE_DIR / 'e4_distribution.png'}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running MC Validation Experiments")
    print("These validate the theoretical claims from PS4 P5(d)")
    print()

    experiment_bias(n_repeats=50, n_samples=300)
    experiment_variance(n_repeats=100)
    experiment_convergence_curves(n_designs=4, max_batches=30)
    experiment_distribution(n_repeats=300, n_samples=300)

    print("\nAll experiments complete. Figures saved to experiments/figures/")
