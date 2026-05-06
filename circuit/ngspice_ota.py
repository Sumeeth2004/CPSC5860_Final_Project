"""
circuit/ngspice_ota.py
-----------------------
NGSpice-backed two-stage Miller OTA (7 transistors, 180nm).

Same CircuitBase interface as NGSpiceComparator.

Mode: 'cached' only — one .op per design at s=0; metrics from J@s.
  Specs (three yield-limiting constraints):
    |Vos|  ≤ VOS_SPEC   (input-referred offset, strongly process-sensitive)
    Av     ≥ AV_SPEC    (DC voltage gain, weakly process-sensitive)
    GBW    ≥ GBW_SPEC   (unity-gain bandwidth, weakly process-sensitive)
"""

import os
import re
import subprocess
import tempfile
import numpy as np
from pathlib import Path

from .base import CircuitBase

# ── Technology / circuit constants ──────────────────────────────────────────
VDD      = 1.8
LAMBDA   = 0.05        # channel-length modulation (same for N and P, Level-1)
CC       = 1e-12       # Miller compensation cap  (1 pF)

VOS_SPEC = 5e-3        # |Vos| ≤ 5 mV
AV_SPEC  = 500.0       # Av  ≥ 500 V/V  (~54 dB)
GBW_SPEC = 500e6       # GBW ≥ 500 MHz (requires W0 > ~15 μm → real design constraint)

W_MIN, W_MAX = 1.0, 20.0
N_TR = 7               # M0..M6

_NETLIST_DIR = Path(__file__).parent
_NETLIST_TPL = (_NETLIST_DIR / "ota.sp").read_text()

_RE_OP = re.compile(r"@(m\d+)\[(\w+)\]\s*=\s*([-+]?\d+\.?\d*[eE][-+]?\d+)")


class NGSpiceOTA(CircuitBase):
    """Two-stage Miller OTA evaluated via NGSpice .op + analytical metrics."""

    def __init__(self, ngspice_cmd: str = "ngspice"):
        self._ngspice   = ngspice_cmd
        self._gm_cache: dict[bytes, tuple] = {}
        self._bounds = np.array([[W_MIN, W_MAX]] * N_TR, dtype=float)
        self._specs  = {
            "Vos": ("<=", VOS_SPEC),
            "Av":  (">=", AV_SPEC),
            "GBW": (">=", GBW_SPEC),
        }

    @property
    def n_design(self)     -> int:          return N_TR
    @property
    def n_process(self)    -> int:          return N_TR
    @property
    def design_bounds(self) -> np.ndarray:  return self._bounds
    @property
    def specs(self)        -> dict:         return self._specs

    # ── NGSpice interface ────────────────────────────────────────────────────

    def _build_netlist(self, x: np.ndarray, s: np.ndarray) -> str:
        text = _NETLIST_TPL
        for i, w in enumerate(x):
            text = text.replace(f"{{W{i}}}", f"{w * 1e-6:.4e}")
        for i, dv in enumerate(s):
            text = text.replace(f"{{DV{i}}}", f"{dv:.6e}")
        return text

    def _run_ngspice(self, netlist: str) -> str:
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
        gm, id_ = {}, {}
        for m in _RE_OP.finditer(output):
            idx = int(m.group(1)[1:])
            val = float(m.group(3))
            if m.group(2) == "gm":
                gm[idx]  = abs(val)
            elif m.group(2) == "id":
                id_[idx] = val
        return gm, id_

    def _get_nominal_op(self, x: np.ndarray) -> tuple[dict, dict]:
        key = x.tobytes()
        if key not in self._gm_cache:
            netlist = self._build_netlist(x, np.zeros(N_TR))
            output  = self._run_ngspice(netlist)
            gm, id_ = self._parse_op(output)
            if len(gm) < 5:
                raise RuntimeError(
                    f"NGSpice OTA parse failed — only {len(gm)} gm values.\n"
                    f"Output:\n{output[:800]}"
                )
            self._gm_cache[key] = (gm, id_)
        return self._gm_cache[key]

    # ── Metric computation ───────────────────────────────────────────────────

    def _nominal_metrics(self, x: np.ndarray, gm: dict, id_: dict) -> dict:
        """Compute Vos, Av, GBW at nominal process corner (s=0)."""
        # ro = 1 / (lambda * |Id|);  clamp denominator to avoid div-by-zero
        def ro(i): return 1.0 / max(LAMBDA * abs(id_.get(i, 1e-12)), 1e-9)

        # First-stage gain:  gm(M0) * (ro(M1) || ro(M3))
        gm0    = gm.get(0, 1e-9)
        ro1ro3 = ro(1) * ro(3) / max(ro(1) + ro(3), 1e-9)
        Av1    = gm0 * ro1ro3

        # Second-stage gain:  gm(M4) * (ro(M4) || ro(M5))
        gm4    = gm.get(4, 1e-9)
        ro4ro5 = ro(4) * ro(5) / max(ro(4) + ro(5), 1e-9)
        Av2    = gm4 * ro4ro5

        Av  = Av1 * Av2
        GBW = gm0 / (2 * np.pi * CC)
        Vos = 0.0   # zero at nominal (balanced design, s=0)

        return {
            "Vos":    Vos,
            "Av":     Av,
            "GBW":    GBW,
            "_gm0":   gm0,
            "_gm2":   gm.get(2, 1e-9),
            "_gm4":   gm4,
            "_Id0":   abs(id_.get(0, 1e-12)),
        }

    def _jacobian(self, x: np.ndarray, gm: dict, id_: dict, nom: dict) -> np.ndarray:
        """
        J (3 × 7):
          row 0 — Vos  (V/V)
          row 1 — Av   (V/V per V)   [second-order, kept small]
          row 2 — GBW  (Hz/V)
        """
        J   = np.zeros((3, N_TR))
        gm0 = nom["_gm0"]
        gm2 = nom["_gm2"]
        Id0 = nom["_Id0"]

        # ── Vos row ─────────────────────────────────────────────────────────
        # Vos ≈ s0 - s1 + (gm2/gm0)*(s2 - s3)
        # Input pair direct mismatch
        J[0, 0] = +1.0
        J[0, 1] = -1.0
        # Mirror-reflected mismatch
        r = gm2 / max(gm0, 1e-12)
        J[0, 2] = -r
        J[0, 3] = +r

        # ── GBW row ─────────────────────────────────────────────────────────
        # GBW = gm0/(2πCc);  d(GBW)/d(dVth0) = -(gm0²/(2Id0)) / (2πCc)
        if Id0 > 1e-12:
            dgm0_dvth = -(gm0 ** 2) / (2 * Id0)
            J[2, 0]   = dgm0_dvth / (2 * np.pi * CC)

        # ── Av row ──────────────────────────────────────────────────────────
        # Second-order; leave near-zero (dominated by Vos and GBW constraints)

        return J

    # ── CircuitBase interface ────────────────────────────────────────────────

    def evaluate(self, x: np.ndarray, s: np.ndarray) -> dict:
        x   = np.clip(np.asarray(x, dtype=float), W_MIN, W_MAX)
        s   = np.asarray(s, dtype=float)
        gm, id_ = self._get_nominal_op(x)
        nom     = self._nominal_metrics(x, gm, id_)
        J       = self._jacobian(x, gm, id_, nom)
        delta   = J @ s
        return {
            "Vos": float(abs(nom["Vos"] + delta[0])),
            "Av":  float(max(nom["Av"]  + delta[1], 0.0)),
            "GBW": float(max(nom["GBW"] + delta[2], 0.0)),
        }

    def clear_cache(self):
        self._gm_cache.clear()

    @staticmethod
    def default_design() -> np.ndarray:
        # W0,W1=16: input pair wide enough for GBW≥500MHz; W6=4: sets tail current
        return np.array([16.0, 16.0, 4.0, 4.0, 2.0, 10.0, 4.0], dtype=float)
