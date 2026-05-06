# Freeze-Thaw Bayesian Optimisation for Analog Circuit Yield

Implementation and experimental evaluation of **Freeze-Thaw Bayesian Optimisation (FTBO)** applied to analog circuit manufacturing yield optimisation under correlated process variation.

FTBO uses a hierarchical Gaussian process — a landscape GP over the design space and a freeze-thaw GP over Monte Carlo convergence curves — to guide design search more efficiently than random MC sampling.

Experiments run on:
- **Synthetic comparator** — analytical model, no simulator required
- **StrongARM comparator** — 180 nm, 12-transistor latch, full NGSpice transient simulation
- **Two-stage Miller OTA** — 180 nm, 7-transistor amplifier, NGSpice DC operating-point simulation

## Key results

| Circuit | Condition | Prior yield | FTBO speedup |
|---------|-----------|-------------|--------------|
| Synthetic comparator | All ρ | 73–99 % | 3.11× |
| NGSpice comparator | 10 mV spec, ρ = 0.1–0.6 | ~4 % | 2.17× |
| Two-stage Miller OTA | ρ = 0.0 | ~5 % | 2.27× |
| NGSpice comparator | 30 mV spec | ~70 % | 0.6–1.0× (no benefit) |

**Practical guideline**: FTBO is worth deploying only when the prior yield at a random design is below ~20 %. Above that threshold, random search is equally effective with zero overhead.

## Prerequisites

- Python 3.9+
- [NGSpice](https://ngspice.sourceforge.io/) (required for `run_ftbo_ngspice.py` and `run_ftbo_ota.py`; not needed for the synthetic experiment)
  - Install via your package manager: `sudo apt install ngspice` or `brew install ngspice`
  - Must be on `PATH` as `ngspice`
- A machine with multiple cores is strongly recommended (experiments use `ProcessPoolExecutor` with up to 16 workers)

## Installation

```bash
conda env create -f environment.yml
conda activate ftbo_yield
```

Or with pip into an existing Python 3.9 environment:

```bash
pip install numpy scipy matplotlib tqdm
```

## Project structure

```
.
├── circuit/                    Circuit models
│   ├── base.py                 Abstract CircuitBase interface
│   ├── synthetic_comparator.py Analytical model (no simulator)
│   ├── ngspice_comparator.py   StrongARM latch via NGSpice transient sim
│   ├── ngspice_ota.py          Two-stage Miller OTA via NGSpice .op sim
│   ├── comparator.sp           NGSpice netlist — comparator DC bias
│   ├── comparator_transient.sp NGSpice netlist — comparator transient
│   └── ota.sp                  NGSpice netlist — Miller OTA
│
├── ftbo/                       Core FTBO implementation
│   ├── kernels.py              Matérn-5/2 and freeze-thaw kernels
│   ├── gp_models.py            LandscapeGP and FreezeThawGP
│   ├── acquisition.py          WEI and EntropySearch acquisition functions
│   └── optimizer.py            FTBOOptimizer main loop
│
├── utils/
│   └── sampling.py             CorrelatedSampler (draws s ~ N(0,Σ))
│
└── experiments/
    ├── validate_mc.py          E1–E4: MC estimator validation (bias, variance, CLT)
    ├── run_ftbo_synthetic.py   Sweep over ρ ∈ [0,0.9] on synthetic model
    ├── run_ftbo_ngspice.py     Sweep over ρ on NGSpice comparator
    ├── run_ftbo_ota.py         Sweep over ρ on NGSpice OTA
    └── figures/                Output plots and CSV (committed)
```

## Running the experiments

All scripts are run from the project root. Results are saved as PNG figures in `experiments/figures/`.

### 1. Validate the MC yield estimator (no NGSpice required)

Checks unbiasedness, variance = Y(1−Y)/N, convergence curves, and CLT.

```bash
python experiments/validate_mc.py
```

Expected output: four figures (`e1_bias_check.png` through `e4_distribution.png`).

---

### 2. Synthetic comparator sweep (no NGSpice required)

Sweeps ρ ∈ {0.0, 0.1, …, 0.9} with 5 repeats each.

```bash
python experiments/run_ftbo_synthetic.py --rhos 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 --repeats 5
```

Key options:
| Flag | Default | Description |
|------|---------|-------------|
| `--rhos` | 0.0 0.3 0.6 0.9 | Correlation values to sweep |
| `--repeats` | 3 | Independent runs per ρ |
| `--max-iter` | 80 | FTBO iteration budget |
| `--yield-target` | auto | Fixed target (default: 92 % of default-design yield) |

Expected outputs: `yield_vs_correlation.png`, `ftbo_sweep_results.png`, `sweep_results.csv`.  
Runtime: ~2 minutes on 4 cores.

---

### 3. NGSpice comparator sweep

Requires NGSpice. Runs full transient simulations for a 12-transistor StrongARM latch.

```bash
python experiments/run_ftbo_ngspice.py
```

The script uses `ProcessPoolExecutor(max_workers=16)` for the outer (ρ × rep) parallelism and `N_WORKERS=16` for inner NGSpice parallelism. Adjust both constants at the top of the file for your machine.

Expected output: `ftbo_ngspice_results.png`.  
Runtime: ~90 minutes on 16 cores.

---

### 4. Two-stage Miller OTA sweep

Requires NGSpice. Uses a single DC operating-point simulation per design (much faster than transient).

```bash
python experiments/run_ftbo_ota.py
```

Expected output: `ftbo_ota_results.png`.  
Runtime: ~15 minutes on 16 cores.

---

## Reproducing all results at once

```bash
python experiments/validate_mc.py &
python experiments/run_ftbo_synthetic.py --rhos 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 --repeats 5 &
python experiments/run_ftbo_ngspice.py &
python experiments/run_ftbo_ota.py &
wait
```

## How it works

### MC yield estimation

Manufacturing yield is $Y(x) = P[f(x, s) \in \mathcal{S}]$ where $s \sim \mathcal{N}(0, \Sigma)$ models correlated transistor threshold-voltage mismatch. Each call to `circuit.passes(x, s)` is one SPICE simulation.

The `CorrelatedSampler` draws batches from $\mathcal{N}(0, \Sigma)$ using a Cholesky factor; the compound-symmetry structure $\Sigma = \sigma^2[(1-\rho)I + \rho \mathbf{1}\mathbf{1}^\top]$ is swept across $\rho \in [0, 0.9]$.

### Freeze-Thaw GP

`FreezeThawGP` maintains a **landscape GP** (Matérn-5/2 over design space) and a **convergence GP** (freeze-thaw kernel over MC sample count) jointly. After observing a partial MC curve for design $x_i$, the model infers the posterior over the *converged* yield $Y(x_i)$, not just the noisy current estimate.

### Acquisition

`WEI` (Weighted Expected Improvement) = `PF(x) × EI(x)`, where:
- `EI(x)` uses the freeze-thaw GP posterior, so convergence uncertainty is already accounted for
- `PF(x)` filters out designs that fail nominal specifications

The optimizer alternates between **thawing** (adding more MC samples to a promising existing design) and **freezing** (starting a new design) based on `EntropySearch`.

## Extending to a new circuit

1. Subclass `CircuitBase` in `circuit/base.py`
2. Implement `evaluate(x, s)`, `passes(x, s)`, `design_bounds`, `n_design`, `n_process`, `specs`, `default_design()`
3. Pass an instance to `FTBOOptimizer`

See `circuit/synthetic_comparator.py` for the simplest example and `circuit/ngspice_ota.py` for an NGSpice-backed example.

## Citation

If you use this code, please cite:

```bibtex
@article{wang2022freeze,
  title   = {Pre-trained {G}aussian processes for {B}ayesian optimization},
  author  = {Wang, Zi and Dahl, George E and Swersky, Kevin and Lee, Chansoo
             and Nado, Zachary and Gilmer, Justin and Snoek, Jasper
             and Ghahramani, Zoubin},
  journal = {Journal of Machine Learning Research},
  year    = {2022}
}
```
