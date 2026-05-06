* 180nm StrongARM Comparator — Transient Simulation
* -------------------------------------------------------
* Parameters substituted by Python:
*   W0..W11   transistor widths in metres
*   DV0..DV11 threshold-voltage offsets in V
*   VINP_DC   positive input DC voltage (0.9 + Vdiff/2)
*   VINM_DC   negative input DC voltage (0.9 - Vdiff/2)
*
* Clock: PULSE 0 -> VDD at t=100ps (tail gates + precharge PMOS).
* Precharge PMOS (Mpc1/Mpc2) hold sp=sn=VDD during reset (CLK=0).
* No stabilising resistors — the latch must resolve freely.
*
* Measurements (read by Python after run):
*   vsp_spd, vsn_spd  — latch nodes at t=0.6ns (500ps after CLK rise)
*                        used to check speed >= 1GHz
*   vsp_res, vsn_res  — latch nodes at t=1.5ns (full resolution)
*                        used to check Voff pass/fail
* -------------------------------------------------------

.model NMOS NMOS level=1 VTO=0.45  KP=270e-6 LAMBDA=0.05 TOX=4e-9 GAMMA=0.5 PHI=0.6
.model PMOS PMOS level=1 VTO=-0.45 KP=100e-6 LAMBDA=0.05 TOX=4e-9 GAMMA=0.5 PHI=0.6

* ── Supplies ─────────────────────────────────────────────
VDD  vdd  0  DC 1.8

* ── Clock: step from 0 to VDD at t=100ps ─────────────────
VCLK clk  0  PULSE(0 1.8 100p 20p 20p 5n 10n)

* ── Inputs: CM=0.9V, differential set by Python ──────────
VINP inp  0  DC {VINP_DC}
VINM inm  0  DC {VINM_DC}

* ── dVth injection for input pair (NMOS) ─────────────────
VDVTH0  inp   gm0  DC {DV0}
VDVTH1  inm   gm1  DC {DV1}

* ── dVth injection for PMOS latch M2, M3 ─────────────────
VDVTH2  gm2   sn   DC {DV2}
VDVTH3  gm3   sp   DC {DV3}

* ── dVth injection for NMOS latch M4, M5 ─────────────────
VDVTH4  sn    gm4  DC {DV4}
VDVTH5  sp    gm5  DC {DV5}

* ── dVth injection for output inverters M6-M9 ────────────
VDVTH6  gm6   sp   DC {DV6}
VDVTH7  sp    gm7  DC {DV7}
VDVTH8  gm8   sn   DC {DV8}
VDVTH9  sn    gm9  DC {DV9}

* ── dVth injection for tail M10, M11 ─────────────────────
* Gate = CLK, so v(gm10) = v(clk) - DV10
* When CLK=VDD: same Vgs as .op netlist
VDVTH10 clk   gm10 DC {DV10}
VDVTH11 clk   gm11 DC {DV11}

* ── Transistors ──────────────────────────────────────────
* Input diff pair
M0  sp    gm0  tail  0    NMOS  W={W0}  L=0.18e-6
M1  sn    gm1  tail  0    NMOS  W={W1}  L=0.18e-6

* PMOS latch (cross-coupled)
M2  sp    gm2  vdd   vdd  PMOS  W={W2}  L=0.18e-6
M3  sn    gm3  vdd   vdd  PMOS  W={W3}  L=0.18e-6

* NMOS latch (cross-coupled)
M4  sp    gm4  0     0    NMOS  W={W4}  L=0.18e-6
M5  sn    gm5  0     0    NMOS  W={W5}  L=0.18e-6

* Output inverters
M6  outp  gm6  vdd   vdd  PMOS  W={W6}  L=0.18e-6
M7  outp  gm7  0     0    NMOS  W={W7}  L=0.18e-6
M8  outm  gm8  vdd   vdd  PMOS  W={W8}  L=0.18e-6
M9  outm  gm9  0     0    NMOS  W={W9}  L=0.18e-6

* Tail current sources: gate = CLK (OFF during reset, ON during evaluation)
M10 tail  gm10  0     0    NMOS  W={W10} L=0.18e-6
M11 tail  gm11  0     0    NMOS  W={W11} L=0.18e-6

* ── Precharge PMOS (fixed, not part of design optimisation) ──
* CLK=0  → Mpc ON  → sp=sn=VDD (reset)
* CLK=VDD → Mpc OFF → latch evaluates freely
Mpc1 sp  clk  vdd  vdd  PMOS  W=4e-6  L=0.18e-6
Mpc2 sn  clk  vdd  vdd  PMOS  W=4e-6  L=0.18e-6

* ── Tail bleed resistor ───────────────────────────────────
* Provides a DC return path during reset so the DC OP converges.
* 1MΩ draws ~0.5μA — negligible vs mA latch currents during evaluation.
Rtail tail 0 1MEG

* ── Solver options ────────────────────────────────────────
.options RELTOL=1e-3 ABSTOL=1e-9 VNTOL=1e-4 ITL4=100 METHOD=gear

* ── Nodeset: hint DC OP towards reset state ──────────────
* With CLK=0: precharge ON → sp=sn=VDD, tail≈0.45V (M0/M1 at threshold)
.nodeset v(sp)=1.8 v(sn)=1.8 v(tail)=0.45 v(outp)=0.9 v(outm)=0.9

* ── Transient: 3ns at 5ps step ───────────────────────────
.tran 5p 3n

.control
run
* Speed check: 500ps after CLK rise (CLK rises at 100ps → sample at 600ps)
meas tran vsp_spd FIND v(sp) AT=6e-10
meas tran vsn_spd FIND v(sn) AT=6e-10
* Resolution check: 2ns after CLK rise (plenty of time for Level-1 models)
meas tran vsp_res FIND v(sp) AT=2.1e-9
meas tran vsn_res FIND v(sn) AT=2.1e-9
quit
.endc

.end
