"""
Quick sanity check: what is the prior yield at the default design
and at several random designs with the tightened VOFF_SPEC=10mV?
Run this before the full experiment to confirm the problem is hard enough.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from concurrent.futures import ThreadPoolExecutor

from circuit.ngspice_comparator import NGSpiceComparator, VOFF_SPEC, VSEN_SPEC, SPEED_SPEC
from utils.sampling import CorrelatedSampler, build_correlation_matrix

SEED      = 42
N_SAMPLES = 200   # MC samples per design
N_DESIGNS = 8     # random designs to probe
N_WORKERS = 16

print(f"Specs: |Voff|≤{VOFF_SPEC*1e3:.0f}mV  Vsen≤{VSEN_SPEC*1e3:.0f}mV  speed≥{SPEED_SPEC/1e9:.0f}GHz")
print(f"MC samples per design: {N_SAMPLES}\n")

Sigma = build_correlation_matrix(12, 0.0, "compound") * (10e-3)**2
sampler = CorrelatedSampler(Sigma, seed=SEED)
circuit = NGSpiceComparator(mode="transient")
rng = np.random.default_rng(SEED)

def measure_yield(x, label, n_samples=N_SAMPLES):
    s_batch = sampler.sample(n_samples)
    def _one(s): return circuit.passes(x, s)
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        results = list(pool.map(_one, s_batch))
    y = np.mean(results)
    print(f"  {label}: yield={y:.3f}  (W={np.round(x,1)})")
    return y

print("── Default design ──")
x_def = NGSpiceComparator.default_design()
y_def = measure_yield(x_def, "default")

print("\n── Random designs ──")
yields = []
for i in range(N_DESIGNS):
    x_rand = rng.uniform(2.0, 20.0, size=12)
    y = measure_yield(x_rand, f"rand_{i+1}")
    yields.append(y)

print(f"\nSummary:")
print(f"  Default yield       : {y_def:.3f}")
print(f"  Random yield mean   : {np.mean(yields):.3f}")
print(f"  Random yield min/max: {np.min(yields):.3f} / {np.max(yields):.3f}")
print(f"  Fraction with yield>0.40: {np.mean(np.array(yields)>0.40):.2f}")
