"""
circuit/ngspice_comparator.py
------------------------------
NGSpice-backed 180nm StrongARM comparator.

Uses the same CircuitBase interface as SyntheticComparator so the FTBO
optimizer needs zero changes to use it.

Strategy
--------
1. For each unique design point x, run ONE NGSpice .op simulation
   (zero process variation) to extract accurate gm and Id values.
2. Cache those values by design point so all 30 MC samples in a batch
   share the same single SPICE call.
3. Compute performance analytically from the SPICE-calibrated gm values:
     y(x, s) = y_nom(x)  +  J_spice(x) @ s
   where J_spice uses the gm/Id extracted from SPICE instead of the
   square-law approximations in SyntheticComparator.

This gives more accurate transistor behaviour (Level-1 handles body-effect,
lambda, DIBL implicitly; swap for BSIM4 + PDK models later without touching
any other file).
"""

import os
import re
import subprocess
import tempfile
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from .base import CircuitBase

# ── Technology constants (same as SyntheticComparator) ──────────────────────
VDD        = 1.8
L_M        = 0.18e-6
C_OX_PER_UM = 8e-15
VOFF_SPEC  =  10e-3   # tightened: 10 mV (was 30 mV)
VSEN_SPEC  =   2e-3
SPEED_SPEC =   1e9
W_MIN, W_MAX = 2.0, 20.0
N_TR = 12

NMOS_IDX = [0, 1, 4, 5, 7, 9, 10, 11]
PMOS_IDX = [2, 3, 6, 8]

# Pelgrom mismatch coefficient  (2 mV·μm for 180 nm)
A_VTH_UM = 2e-3
L_UM     = L_M * 1e6

_NETLIST_DIR   = Path(__file__).parent
_NETLIST_TPL   = (_NETLIST_DIR / "comparator.sp").read_text()
_TRANSIENT_TPL = (_NETLIST_DIR / "comparator_transient.sp").read_text()

# Regex for .op output:  @m3[gm] = 3.196013e-03
_RE_OP = re.compile(r"@(m\d+)\[(\w+)\]\s*=\s*([-+]?\d+\.?\d*[eE][-+]?\d+)")

# Regex for .meas output:  vsp_res             =  1.011785e-02
_RE_MEAS = re.compile(r"(\w+)\s*=\s*([-+]?\s*\d+\.?\d*[eE][-+]?\d+)")


class NGSpiceComparator(CircuitBase):
    """
    180nm StrongARM comparator evaluated via NGSpice.

    Parameters
    ----------
    sigma_vth   : float   per-transistor Vth std-dev (V), used for Pelgrom Vsen
    ngspice_cmd : str     path or name of the ngspice executable
    """

    def __init__(self, sigma_vth: float = 10e-3, ngspice_cmd: str = "ngspice",
                 mode: str = "cached"):
        """
        Parameters
        ----------
        mode : 'cached'     — one .op per design, 30 MC samples via J@s  (fast)
               'full_op'    — one .op per sample, metrics from corner gm/Id
               'transient'  — two .tran per sample (±Voff_spec), pass/fail from
                              actual latch resolution  (most accurate)
        """
        assert mode in ("cached", "full_op", "transient"), f"Unknown mode: {mode}"
        self.sigma_vth      = sigma_vth
        self._ngspice       = ngspice_cmd
        self.mode           = mode
        self.use_full_spice = (mode == "full_op")   # backward-compat alias
        self._gm_cache: dict[bytes, tuple] = {}   # x.tobytes() -> (gm, id_)

        self._bounds = np.array([[W_MIN, W_MAX]] * N_TR, dtype=float)
        self._specs  = {
            "Voff":  ("<=", VOFF_SPEC),
            "Vsen":  ("<=", VSEN_SPEC),
            "speed": (">=", SPEED_SPEC),
        }

    # ── CircuitBase interface ────────────────────────────────────────────────
    @property
    def n_design(self)    -> int:          return N_TR
    @property
    def n_process(self)   -> int:          return N_TR
    @property
    def design_bounds(self) -> np.ndarray: return self._bounds
    @property
    def specs(self)       -> dict:         return self._specs

    # ── NGSpice interface ────────────────────────────────────────────────────

    def _build_netlist(self, x: np.ndarray, s: np.ndarray) -> str:
        """Substitute widths and dVth values into the template netlist."""
        text = _NETLIST_TPL
        for i, w in enumerate(x):
            text = text.replace(f"{{W{i}}}", f"{w * 1e-6:.4e}")
        for i, dv in enumerate(s):
            text = text.replace(f"{{DV{i}}}", f"{dv:.6e}")
        return text

    def _run_ngspice(self, netlist: str) -> str:
        """Write temp netlist, run ngspice -b, return stdout+stderr."""
        with tempfile.NamedTemporaryFile(
            suffix=".sp", mode="w", delete=False, dir="/tmp"
        ) as f:
            f.write(netlist)
            fname = f.name
        try:
            result = subprocess.run(
                [self._ngspice, "-b", "-q", fname],
                capture_output=True, text=True, timeout=30,
            )
            return result.stdout + result.stderr
        finally:
            os.unlink(fname)

    def _parse_op(self, output: str) -> tuple[dict, dict]:
        """
        Parse NGSpice .op output into {transistor: gm} and {transistor: id} dicts.
        Returns (gm_dict, id_dict) keyed by transistor index (int).
        """
        gm = {}
        id_ = {}
        for m in _RE_OP.finditer(output):
            dev  = m.group(1)          # e.g. "m3"
            param = m.group(2)         # e.g. "gm"
            val   = float(m.group(3))
            idx   = int(dev[1:])       # transistor index
            if param == "gm":
                gm[idx]  = abs(val)    # NGSpice reports PMOS gm as negative
            elif param == "id":
                id_[idx] = val
        return gm, id_

    def _get_nominal_op(self, x: np.ndarray) -> tuple[dict, dict]:
        """
        Return (gm, id_) from SPICE .op at nominal process corner (s=0).
        Results are cached by design point.
        """
        key = x.tobytes()
        if key not in self._gm_cache:
            s_zero  = np.zeros(N_TR)
            netlist = self._build_netlist(x, s_zero)
            output  = self._run_ngspice(netlist)
            gm, id_ = self._parse_op(output)
            if len(gm) < 10:
                raise RuntimeError(
                    f"NGSpice parse failed — only {len(gm)} gm values found.\n"
                    f"NGSpice output:\n{output[:800]}"
                )
            self._gm_cache[key] = (gm, id_)
        return self._gm_cache[key]

    # ── Metric computation from SPICE gm values ──────────────────────────────

    def _nominal_metrics(
        self, x: np.ndarray, gm: dict, id_: dict
    ) -> dict:
        """Compute nominal performance from SPICE-extracted gm / Id."""
        # Speed: latch regeneration bandwidth  gm_latch / (2π C_total)
        gm_latch = sum(gm.get(i, 0.0) for i in (2, 3, 4, 5))
        C_total  = C_OX_PER_UM * sum(x[i] for i in (2, 3, 4, 5)) + 5e-15
        speed    = gm_latch / (2 * np.pi * C_total)

        # Voff: zero at nominal (symmetric design, dVth=0)
        Voff = 0.0

        # Vsen: Pelgrom's law  A_Vth / sqrt(W_inp * L)
        Vsen = A_VTH_UM / np.sqrt(max(x[0] * L_UM, 1e-3))

        return {
            "Voff":       Voff,
            "Vsen":       Vsen,
            "speed":      speed,
            "_gm_latch":  gm_latch,
            "_C_total":   C_total,
            "_gm_in":     gm.get(0, 1e-9),
        }

    def _jacobian(
        self, x: np.ndarray, gm: dict, id_: dict, nom: dict
    ) -> np.ndarray:
        """
        Jacobian J (3 × 12) using SPICE gm/Id instead of square-law.

        J[0, :] — Voff sensitivity (V/V)
        J[1, :] — Vsen sensitivity (V/V)   [negligible, small constant]
        J[2, :] — speed sensitivity (Hz/V)
        """
        J        = np.zeros((3, N_TR))
        gm_in    = nom["_gm_in"]
        gm_latch = nom["_gm_latch"]
        C_total  = nom["_C_total"]

        for i in range(N_TR):
            gm_i  = gm.get(i, 1e-12)
            id_i  = abs(id_.get(i, 1e-12))

            # ── Voff row ────────────────────────────────────────────────────
            if i == 0:
                J[0, i] = +1.0
            elif i == 1:
                J[0, i] = -1.0
            elif i in (2, 3):
                # Current-mirror offset: -(gm_in / gm_load)
                sign = -1 if i == 2 else +1
                J[0, i] = sign * (gm_in / max(gm_i, 1e-12))

            # ── Speed row ──────────────────────────────────────────────────
            # d(speed)/d(dVth_i) = -gm_i² / (2 Id_i) / (2π C_total)
            # Using SPICE-accurate gm and Id for better precision
            if i in (2, 3, 4, 5) and id_i > 1e-12:
                dgm_dVth  = -(gm_i ** 2) / (2 * id_i)
                J[2, i]   = dgm_dVth / (2 * np.pi * C_total)

            # ── Vsen row (small second-order coupling) ───────────────────
            if i in (0, 1):
                J[1, i] = 0.02e-3

        return J

    # ── Full-SPICE per-sample evaluation ─────────────────────────────────────

    def _get_op_at_corner(self, x: np.ndarray, s: np.ndarray) -> tuple[dict, dict]:
        """
        Run NGSpice .op with actual dVth values injected (no caching).
        Used when use_full_spice=True to get gm/Id at the real process corner.
        """
        netlist = self._build_netlist(x, s)
        output  = self._run_ngspice(netlist)
        gm, id_ = self._parse_op(output)
        if len(gm) < 10:
            raise RuntimeError(
                f"NGSpice corner parse failed — only {len(gm)} gm values.\n"
                f"Output:\n{output[:800]}"
            )
        return gm, id_

    def _metrics_from_corner_op(self, x: np.ndarray, gm: dict, id_: dict) -> dict:
        """
        Compute all three metrics directly from corner gm/Id values.

        Speed  — same formula as _nominal_metrics but with corner gm.
        Vsen   — Pelgrom's law (does not depend on operating point).
        Voff   — estimated from current imbalance in input pair + PMOS load:
                 Voff ≈ (ΔId_input + ΔId_load) / gm_in_eff
                 Better than J@s because it captures nonlinear gm(Vth).
        """
        # Speed
        gm_latch = sum(gm.get(i, 0.0) for i in (2, 3, 4, 5))
        C_total  = C_OX_PER_UM * sum(x[i] for i in (2, 3, 4, 5)) + 5e-15
        speed    = gm_latch / (2 * np.pi * C_total)

        # Vsen (Pelgrom, independent of operating point)
        Vsen = A_VTH_UM / np.sqrt(max(x[0] * L_UM, 1e-3))

        # Voff from current imbalance
        i_inp_diff  = id_.get(0, 0.0) - id_.get(1, 0.0)           # M0 - M1
        i_load_diff = abs(id_.get(2, 0.0)) - abs(id_.get(3, 0.0)) # |Id_M2| - |Id_M3|
        gm_in_eff   = max((gm.get(0, 1e-9) + gm.get(1, 1e-9)) / 2, 1e-9)
        Voff        = (i_inp_diff + i_load_diff) / gm_in_eff

        return {
            "Voff":  abs(float(Voff)),
            "Vsen":  float(max(Vsen, 0.0)),
            "speed": float(max(speed, 0.0)),
        }

    # ── Public evaluate method ────────────────────────────────────────────────

    def evaluate(self, x: np.ndarray, s: np.ndarray) -> dict:
        """
        Evaluate comparator at design x under process variation s.

        use_full_spice=False (default, fast):
            One cached NGSpice .op at s=0; performance via y_nom + J@s.

        use_full_spice=True (accurate):
            NGSpice .op with actual dVth values injected; performance computed
            directly from corner gm/Id — captures nonlinear Vth dependence.
        """
        x = np.clip(np.asarray(x, dtype=float), W_MIN, W_MAX)
        s = np.asarray(s, dtype=float)

        if self.use_full_spice:
            gm, id_ = self._get_op_at_corner(x, s)
            return self._metrics_from_corner_op(x, gm, id_)

        gm, id_ = self._get_nominal_op(x)
        nom     = self._nominal_metrics(x, gm, id_)
        J       = self._jacobian(x, gm, id_, nom)

        delta = J @ s
        Voff  = nom["Voff"]  + delta[0]
        Vsen  = nom["Vsen"]  + delta[1]
        speed = nom["speed"] + delta[2]

        return {
            "Voff":  abs(float(Voff)),
            "Vsen":  float(max(Vsen, 0.0)),
            "speed": float(max(speed, 0.0)),
        }

    # ── Transient simulation ──────────────────────────────────────────────────

    def _build_transient_netlist(self, x: np.ndarray, s: np.ndarray,
                                 vdiff: float) -> str:
        """Substitute widths, dVth values, and input differential into the
        transient template."""
        text = _TRANSIENT_TPL
        for i, w in enumerate(x):
            text = text.replace(f"{{W{i}}}", f"{w * 1e-6:.4e}")
        for i, dv in enumerate(s):
            text = text.replace(f"{{DV{i}}}", f"{dv:.6e}")
        text = text.replace("{VINP_DC}", f"{0.9 + vdiff / 2:.6e}")
        text = text.replace("{VINM_DC}", f"{0.9 - vdiff / 2:.6e}")
        return text

    def _parse_transient(self, output: str) -> dict:
        """Parse .meas results from transient output into a float dict."""
        result = {}
        for m in _RE_MEAS.finditer(output):
            name = m.group(1).lower()
            val  = float(m.group(2).replace(" ", ""))
            result[name] = val
        return result

    def _run_single_transient(self, x: np.ndarray, s: np.ndarray,
                               vdiff: float) -> dict:
        """Build, run, and parse one transient simulation."""
        netlist = self._build_transient_netlist(x, s, vdiff)
        output  = self._run_ngspice(netlist)
        return self._parse_transient(output)

    def _passes_transient(self, x: np.ndarray, s: np.ndarray) -> bool:
        """
        Check all three specs using two transient simulations.

        Voff spec  (|Voff| ≤ 10mV):
            Run +VOFF_SPEC differential → expect sp↓ sn↑ (M0 wins).
            Run -VOFF_SPEC differential → expect sp↑ sn↓ (M1 wins).
            If the circuit produces the wrong winner at ±10mV, |Voff| > 10mV.

        Speed spec (≥ 1GHz):
            Check |V(sn) - V(sp)| > VDD/2 at t=600ps (500ps after CLK rise).
            That means the latch resolved within the 500ps half-period of 1GHz.

        Vsen spec  (Pelgrom, depends only on design x, not on s):
            Checked analytically — no extra simulation needed.
        """
        # Vsen: Pelgrom — deterministic function of x only
        Vsen = A_VTH_UM / np.sqrt(max(x[0] * L_UM, 1e-3))
        if Vsen > VSEN_SPEC:
            return False

        # +VOFF_SPEC transient: M0 should win → sp low, sn high
        pos = self._run_single_transient(x, s, VOFF_SPEC)
        vsp_r = pos.get("vsp_res", 0.9)
        vsn_r = pos.get("vsn_res", 0.9)
        if vsn_r - vsp_r < VDD / 2:         # wrong winner → |Voff| > spec
            return False

        # Speed: resolved within 500ps?
        vsp_s = pos.get("vsp_spd", 0.9)
        vsn_s = pos.get("vsn_spd", 0.9)
        if abs(vsn_s - vsp_s) < VDD / 2:    # not resolved yet → too slow
            return False

        # -VOFF_SPEC transient: M1 should win → sp high, sn low
        neg = self._run_single_transient(x, s, -VOFF_SPEC)
        vsp_r = neg.get("vsp_res", 0.9)
        vsn_r = neg.get("vsn_res", 0.9)
        if vsp_r - vsn_r < VDD / 2:         # wrong winner → |Voff| > spec
            return False

        return True

    # ── passes() override for transient mode ─────────────────────────────────

    def passes(self, x: np.ndarray, s: np.ndarray) -> bool:
        x = np.clip(np.asarray(x, dtype=float), W_MIN, W_MAX)
        s = np.asarray(s, dtype=float)
        if self.mode == "transient":
            return self._passes_transient(x, s)
        return super().passes(x, s)

    # ── passes_batch ─────────────────────────────────────────────────────────

    def passes_batch(self, x: np.ndarray, s_batch: np.ndarray,
                     n_workers: int = 16) -> list[bool]:
        """
        Evaluate passes() for all samples in s_batch in parallel.
        Works for all three modes; threading is beneficial for 'full_op'
        and 'transient' where each sample triggers NGSpice subprocess(es).
        Sequential for 'cached' since those calls are fast Python.
        """
        if self.mode == "cached":
            return [self.passes(x, s) for s in s_batch]

        def _one(s):
            return self.passes(x, s)

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            return list(pool.map(_one, s_batch))

    def clear_cache(self):
        """Clear the gm cache (useful when benchmarking SPICE call overhead)."""
        self._gm_cache.clear()

    @staticmethod
    def default_design() -> np.ndarray:
        """Same default design as SyntheticComparator."""
        return np.array([8, 8, 8, 8, 6, 6, 4, 4, 4, 4, 10, 5], dtype=float)
