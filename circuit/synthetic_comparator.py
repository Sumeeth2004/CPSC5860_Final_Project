"""
circuit/synthetic_comparator.py
--------------------------------
Analytical surrogate model for the 180-nm CMOS comparator benchmark
from Wang et al. (2022), Table I / Fig. 9.

Design variables  : 12 transistor widths  W[0..11]  (in μm, range [2, 20])
Process variables : 12 threshold-voltage offsets  dVth[0..11]  (in V)
                    One per transistor (intradie mismatch model).
                    Drawn from N(0, Sigma); the paper uses Sigma = I * sigma_vth^2.

Performance metrics (and specs from the paper, Eq. 35):
    Voff  <= 30 mV     offset voltage
    Vsen  <=  2 mV     sensitivity (min detectable input)
    speed >= 1 GHz     maximum operating frequency

Physics background
------------------
We use a first-order perturbation model around the TT (typical-typical) corner:

    y_i(x, s) = y_i_nom(x)  +  J_i(x) · s

where:
    y_i_nom(x)  is the nominal performance at s=0,  computed from simplified
                MOSFET square-law equations.
    J_i(x)      is the sensitivity (row i of the Jacobian), derived analytically.

This is the standard linear mismatch model used in analogue CAD (e.g. Pelgrom's law).
It is accurate for sigma_vth << (Vgs - Vth) and gives a tractable analytical yield
that we can use as ground-truth for validating the MC estimator.

MOSFET parameters (180-nm TSMC-like values)
-------------------------------------------
    mu_n Cox = 270  uA/V^2
    mu_p Cox = 100  uA/V^2
    Vth_n    = 0.45 V
    Vth_p    = -0.45 V
    L        = 0.18 um  (all transistors)
    sigma_vth = 10 mV   (default process variation std-dev)
    VDD      = 1.8 V
"""

import numpy as np
from scipy.stats import norm
from .base import CircuitBase


# ── Technology parameters (180-nm) ─────────────────────────────────────────
MU_N_COX   = 270e-6   # A/V^2
MU_P_COX   = 100e-6   # A/V^2
VTH_N      = 0.45     # V
VTH_P      = -0.45    # V
L          = 0.18e-6  # m (180 nm)
VDD        = 1.8      # V
SIGMA_VTH  = 10e-3    # V (default 10 mV std-dev per transistor)

# Parasitic capacitance per unit width (simplified)
C_OX_PER_UM = 8e-15   # F/μm  (gate oxide capacitance per unit width)

# Specs (from Wang et al. Table I / Eq. 35)
VOFF_SPEC  =  30e-3   # V   (Voff <= 30 mV)
VSEN_SPEC  =   2e-3   # V   (Vsen <= 2 mV)
SPEED_SPEC =   1e9    # Hz  (speed >= 1 GHz)

# Width bounds [μm]
W_MIN = 2.0
W_MAX = 20.0

# Number of transistors (matches the paper: 12 design vars)
N_TRANSISTORS = 12

# ── Transistor role mapping ─────────────────────────────────────────────────
# Indices follow the comparator topology in Fig. 9 of the paper.
# We use a simplified StrongARM-style comparator topology:
#
#   M0, M1  : input differential pair (NMOS)
#   M2, M3  : cross-coupled latch PMOS
#   M4, M5  : cross-coupled latch NMOS
#   M6, M7  : output inverter pair 1 (PMOS, NMOS)
#   M8, M9  : output inverter pair 2 (PMOS, NMOS)
#   M10     : tail current / reset (NMOS)
#   M11     : clock-gated switch (NMOS)
#
# Process sensitivity structure:
#   Voff  is dominated by input-pair mismatch: M0, M1  and load mismatch: M2, M3
#   Speed is dominated by latch: M4, M5, M2, M3  and input transconductance
#   Vsen  is dominated by effective gain -> input pair and latch

NMOS_IDX = [0, 1, 4, 5, 7, 9, 10, 11]
PMOS_IDX = [2, 3, 6, 8]

def _is_nmos(i: int) -> bool:
    return i in NMOS_IDX


class SyntheticComparator(CircuitBase):
    """
    Analytical surrogate for the 180-nm CMOS comparator benchmark.

    Parameters
    ----------
    sigma_vth : float
        Standard deviation of threshold-voltage mismatch (in V).
        When Sigma = I, each dVth ~ N(0, sigma_vth^2).
        When using a CorrelatedSampler the caller provides pre-scaled samples.
    """

    def __init__(self, sigma_vth: float = SIGMA_VTH):
        self.sigma_vth = sigma_vth
        self._n_design  = N_TRANSISTORS
        self._n_process = N_TRANSISTORS

        # Bounds: all widths in [W_MIN, W_MAX] μm
        self._bounds = np.array([[W_MIN, W_MAX]] * N_TRANSISTORS, dtype=float)

        self._specs = {
            "Voff":  ("<=",  VOFF_SPEC),
            "Vsen":  ("<=",  VSEN_SPEC),
            "speed": (">=",  SPEED_SPEC),
        }

    # ── CircuitBase interface ───────────────────────────────────────────────
    @property
    def n_design(self)  -> int:          return self._n_design
    @property
    def n_process(self) -> int:          return self._n_process
    @property
    def design_bounds(self) -> np.ndarray: return self._bounds
    @property
    def specs(self) -> dict:             return self._specs

    # ── Internal helpers ────────────────────────────────────────────────────

    def _vth(self, i: int) -> float:
        return VTH_N if _is_nmos(i) else VTH_P

    def _mu_cox(self, i: int) -> float:
        return MU_N_COX if _is_nmos(i) else MU_P_COX

    def _overdrive(self, W_um: float, i: int, I_D: float) -> float:
        """
        Overdrive voltage  V_ov = Vgs - Vth  for a transistor in saturation
        carrying current I_D with width W (μm).
        From  I_D = (mu Cox / 2)(W/L) V_ov^2  =>  V_ov = sqrt(2 I_D L / (mu Cox W))
        """
        mu_cox = self._mu_cox(i)
        W = W_um * 1e-6
        V_ov = np.sqrt(np.maximum(2 * I_D * L / (mu_cox * W), 1e-9))
        return V_ov

    def _gm(self, W_um: float, i: int, I_D: float) -> float:
        """gm = 2 I_D / V_ov"""
        V_ov = self._overdrive(W_um, i, I_D)
        return 2 * I_D / V_ov

    # ── Nominal performance at TT corner (s = 0) ───────────────────────────

    def _nominal(self, x: np.ndarray) -> dict:
        """
        Compute nominal performance from simplified transistor equations.

        The comparator topology (simplified StrongARM):
          - Tail current set by M10:  I_tail ≈ mu_n Cox (W10/L) (VDD/2 - Vth_n)^2 / 2
          - Each input branch carries I_tail / 2
          - Input pair gm from M0 (or M1): gm_in = sqrt(2 mu_n Cox (W0/L) I_tail/2)
          - Latch transistors M2-M5 contribute regeneration time constant
          - Speed ≈ gm_in / (2 pi C_total)
          - Voff_nom = 0  (by symmetry at TT corner, no mismatch)
          - Vsen ≈ 1 / (gm_in * tau_regen / C_total)
        """
        W = x * 1e-6  # convert μm -> m

        # Tail current from M10 (NMOS, width W[10])
        V_ov_tail = VDD / 2 - VTH_N            # crude estimate
        V_ov_tail = max(V_ov_tail, 0.05)
        I_tail = 0.5 * MU_N_COX * (W[10] / L) * V_ov_tail**2
        I_branch = I_tail / 2                   # each differential branch

        # Input transconductance (M0/M1 NMOS differential pair)
        gm_in = self._gm(x[0], 0, I_branch)    # use W[0] as representative

        # Latch regeneration: cross-coupled PMOS M2/M3 and NMOS M4/M5
        gm_latch_p = self._gm(x[2], 2, I_branch)
        gm_latch_n = self._gm(x[4], 4, I_branch)
        gm_latch = gm_latch_p + gm_latch_n

        # Total load capacitance (gate caps of latch + routing)
        C_total = (C_OX_PER_UM * (x[2] + x[3] + x[4] + x[5]) + 5e-15)  # F

        # Speed: unity-gain bandwidth of latch ~ gm_latch / (2 pi C_total)
        speed = gm_latch / (2 * np.pi * C_total)

        # Offset at TT corner: zero (symmetric design)
        Voff_nom = 0.0

        # Sensitivity: minimum detectable input via Pelgrom's law for input pair.
        # A_Vth = mismatch coefficient for threshold voltage.
        # Vsen ~ A_Vth / sqrt(W_inp * L_um)  (in μm units)
        # where A_Vth = 2 mV·μm (typical 180-nm TSMC value).
        # Wider input pair → lower Vsen (better sensitivity).
        A_Vth_um = 2e-3   # V·μm
        L_um     = L * 1e6  # convert m -> μm = 0.18
        W_inp_um = x[0]   # input NMOS width in μm
        Vsen_nom = A_Vth_um / np.sqrt(np.maximum(W_inp_um * L_um, 1e-3))

        return {
            "Voff":  Voff_nom,
            "Vsen":  Vsen_nom,
            "speed": speed,
            "_gm_in": gm_in,
            "_gm_latch": gm_latch,
            "_C_total": C_total,
            "_I_branch": I_branch,
        }

    # ── Jacobian of performance w.r.t. process variations s ────────────────

    def _jacobian(self, x: np.ndarray, nom: dict) -> np.ndarray:
        """
        Compute J  where  y(x, s) = y_nom(x) + J(x) @ s.
        J has shape (3, 12):  rows = [Voff, Vsen, speed],  cols = dVth_i.

        Physical derivation (first-order perturbation):
        ------------------------------------------------
        Voff sensitivity:
          dVoff/d(dVth_i) = +1  for input PMOS (M2, M3) via mirror offset
                          = -1  for input NMOS (M0, M1) via differential offset
                          ~ 0   for other transistors (second-order effect)
          Pelgrom coefficient: A_Vth / sqrt(W*L)

        Speed sensitivity:
          dspeed/d(dVth_i) = (dgm_latch/d(dVth_i)) / (2pi C_total)
          gm = sqrt(2 mu Cox (W/L) I_D)  and  I_D depends on Vgs - Vth
          => dgm/d(dVth) ≈ -gm / (2 * V_ov)

        Vsen sensitivity (via gm_in):
          dVsen/d(dVth_i) ~ -dVsen/dgm_in * dgm_in/d(dVth_i)
        """
        W = x * 1e-6
        gm_in     = nom["_gm_in"]
        gm_latch  = nom["_gm_latch"]
        C_total   = nom["_C_total"]
        I_branch  = nom["_I_branch"]

        J = np.zeros((3, N_TRANSISTORS))   # rows: [Voff, Vsen, speed]

        for i in range(N_TRANSISTORS):
            V_ov_i = self._overdrive(x[i], i, I_branch)

            # ── Voff row (index 0) ──────────────────────────────────────
            # Input NMOS pair (M0, M1): direct differential offset
            if i in (0, 1):
                sign = +1 if i == 0 else -1
                J[0, i] = sign * 1.0          # direct Vth mismatch -> offset

            # PMOS load mirror (M2, M3): offset via current mirror error
            elif i in (2, 3):
                # dVoff/dVth_M2 ≈ -(gm_in/gm_load) * 1
                gm_load = self._gm(x[i], i, I_branch)
                J[0, i] = -(gm_in / (gm_load + 1e-12)) * (1 if i == 2 else -1)

            # ── Speed row (index 2) ─────────────────────────────────────
            # Latch transistors M2-M5
            if i in (2, 3, 4, 5):
                # dgm/dVth = gm / (-2 V_ov)   (partial: Vth shifts Vgs-Vth)
                dgm_dVth = -gm_latch / (4 * V_ov_i + 1e-9)  # /4 since 4 latch Ts
                J[2, i] = dgm_dVth / (2 * np.pi * C_total)

            # ── Vsen row (index 1) ──────────────────────────────────────
            # Vsen is set by Pelgrom's law (geometric mismatch), not by
            # threshold voltage shifts.  The process sensitivity is very
            # small (second-order effect through gm_in); we model it as a
            # small contribution from the input pair only.
            if i in (0, 1):
                # Small coupling: Vth shift on input pair slightly shifts Vsen
                # via the effective gain.  Coefficient is ~0.02 mV/mV.
                J[1, i] = 0.02e-3   # 0.02 mV per 1 V Vth shift (negligible)

        return J

    # ── Public evaluate method ──────────────────────────────────────────────

    def evaluate(self, x: np.ndarray, s: np.ndarray) -> dict:
        """
        Evaluate circuit performance at design point x and process sample s.

        y(x, s) = y_nom(x)  +  J(x) @ s

        Parameters
        ----------
        x : (12,) array   widths in μm
        s : (12,) array   Vth offsets in V  (pre-scaled by sigma_vth)

        Returns
        -------
        dict with keys 'Voff', 'Vsen', 'speed'
        """
        x = np.asarray(x, dtype=float)
        s = np.asarray(s, dtype=float)

        # Clamp design to bounds
        x = np.clip(x, W_MIN, W_MAX)

        nom = self._nominal(x)
        J   = self._jacobian(x, nom)

        # Perturbed performances
        delta = J @ s                        # (3,)
        Voff  = nom["Voff"]  + delta[0]
        Vsen  = nom["Vsen"]  + delta[1]
        speed = nom["speed"] + delta[2]

        # Physical constraints (absolute values for Voff; Vsen >= 0)
        Voff  = float(Voff)
        Vsen  = float(np.maximum(Vsen,  0.0))
        speed = float(np.maximum(speed, 0.0))

        return {"Voff": abs(Voff), "Vsen": Vsen, "speed": speed}

    # ── Analytical yield (ground truth for validating MC) ──────────────────

    def analytical_yield(
        self, x: np.ndarray, Sigma: np.ndarray
    ) -> float:
        """
        Compute Y(x) using a high-N MC reference from the linear model
        y = y_nom + J s,  s ~ N(0, Sigma).

        Samples are drawn from the process space (always numerically stable),
        and the same spec checks as passes() are applied.  With N=50_000 samples,
        the standard error is ~sqrt(Y(1-Y)/50000) < 0.003, giving a reliable
        ground truth for MC validation experiments.

        Parameters
        ----------
        x     : (12,) design point
        Sigma : (12, 12) process covariance matrix

        Returns
        -------
        yield_val : float in [0, 1]
        """
        x = np.clip(np.asarray(x, dtype=float), W_MIN, W_MAX)
        Sigma = np.asarray(Sigma, dtype=float)

        nom = self._nominal(x)
        J   = self._jacobian(x, nom)   # (3, 12)
        y_nom = np.array([nom["Voff"], nom["Vsen"], nom["speed"]])

        # Cholesky decomposition of process covariance for sampling
        Sigma_sym = (Sigma + Sigma.T) / 2 + 1e-12 * np.eye(Sigma.shape[0])
        L = np.linalg.cholesky(Sigma_sym)

        # Draw process samples and propagate through linear model
        rng = np.random.default_rng(42)
        z = rng.standard_normal((50_000, self._n_process))
        s_samples = z @ L.T                        # (50000, 12)  s ~ N(0, Sigma)
        delta = s_samples @ J.T                    # (50000, 3)
        y = y_nom[np.newaxis, :] + delta           # (50000, 3)

        # Apply same spec checks as passes() / evaluate()
        voff  = np.abs(y[:, 0])                    # abs offset voltage
        vsen  = np.maximum(y[:, 1], 0.0)           # sensitivity >= 0
        speed = np.maximum(y[:, 2], 0.0)           # speed >= 0
        passes = (
            (voff  <= VOFF_SPEC)  &
            (vsen  <= VSEN_SPEC)  &
            (speed >= SPEED_SPEC)
        )
        return float(np.mean(passes))

    # ── Helper: good nominal design for the paper's benchmark ──────────────
    @staticmethod
    def default_design() -> np.ndarray:
        """Return a 12-element width vector near the paper's optimum region."""
        # Based on Fig. 9 transistor roles and typical sizing guidelines
        return np.array([
            8.0,   # M0 input NMOS  (wider -> Vsen ~ 1.67 mV < 2 mV spec)
            8.0,   # M1 input NMOS (matched pair)
            8.0,   # M2 PMOS latch
            8.0,   # M3 PMOS latch (matched)
            6.0,   # M4 NMOS latch
            6.0,   # M5 NMOS latch (matched)
            4.0,   # M6 output inv PMOS
            4.0,   # M7 output inv NMOS
            4.0,   # M8 output inv PMOS (stage 2)
            4.0,   # M9 output inv NMOS (stage 2)
            10.0,  # M10 tail current
            5.0,   # M11 clock switch
        ])
