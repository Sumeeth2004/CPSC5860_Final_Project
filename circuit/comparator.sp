* 180nm StrongARM Comparator — DC Operating Point
* -------------------------------------------------------
* Parameters substituted by Python before each run:
*   W0..W11   transistor widths in metres  (e.g. 8e-6)
*   DV0..DV11 threshold-voltage offsets in V
*
* dVth injection via series voltage sources on each gate.
*   NMOS: V(gate_m) = V(gate_ext) - dVth  → effective Vgs reduced
*   PMOS: V(gate_m) = V(gate_ext) + dVth  → effective |Vgs| reduced
*
* Large stabilising resistors (100MEG) on latch nodes prevent
* numerical runaway while barely affecting the operating point
* (1/gm << 100 MEG, so the resistors draw negligible current).
* -------------------------------------------------------

.model NMOS NMOS level=1 VTO=0.45  KP=270e-6 LAMBDA=0.05 TOX=4e-9 GAMMA=0.5 PHI=0.6
.model PMOS PMOS level=1 VTO=-0.45 KP=100e-6 LAMBDA=0.05 TOX=4e-9 GAMMA=0.5 PHI=0.6

* ── Supplies ─────────────────────────────────────────────
VDD  vdd  0  DC 1.8

* ── Inputs (both at common-mode = 0.9 V) ─────────────────
VINP inp  0  DC 0.9
VINM inm  0  DC 0.9

* ── dVth injection for input pair (NMOS) ─────────────────
VDVTH0  inp   gm0  DC {DV0}
VDVTH1  inm   gm1  DC {DV1}

* ── dVth injection for PMOS latch M2, M3 ─────────────────
* M2 gate driven by sn; PMOS convention: +dVth → Vg rises → |Vgs| falls
VDVTH2  gm2   sn   DC {DV2}
VDVTH3  gm3   sp   DC {DV3}

* ── dVth injection for NMOS latch M4, M5 ─────────────────
* M4 gate driven by sn; NMOS convention: Vg falls by dVth
VDVTH4  sn    gm4  DC {DV4}
VDVTH5  sp    gm5  DC {DV5}

* ── dVth injection for output inverters M6-M9 ────────────
VDVTH6  gm6   sp   DC {DV6}
VDVTH7  sp    gm7  DC {DV7}
VDVTH8  gm8   sn   DC {DV8}
VDVTH9  sn    gm9  DC {DV9}

* ── dVth injection for tail M10, M11 (NMOS) ─────────────
VDVTH10 vdd   gm10 DC {DV10}
VDVTH11 vdd   gm11 DC {DV11}

* ── Transistors ──────────────────────────────────────────
* Input diff pair
M0  sp    gm0  tail  0    NMOS  W={W0}  L=0.18e-6
M1  sn    gm1  tail  0    NMOS  W={W1}  L=0.18e-6

* PMOS latch (cross-coupled: M2 gate <- sn, M3 gate <- sp)
M2  sp    gm2  vdd   vdd  PMOS  W={W2}  L=0.18e-6
M3  sn    gm3  vdd   vdd  PMOS  W={W3}  L=0.18e-6

* NMOS latch (cross-coupled: M4 gate <- sn, M5 gate <- sp)
M4  sp    gm4  0     0    NMOS  W={W4}  L=0.18e-6
M5  sn    gm5  0     0    NMOS  W={W5}  L=0.18e-6

* Output inverters (driven by sp / sn)
M6  outp  gm6  vdd   vdd  PMOS  W={W6}  L=0.18e-6
M7  outp  gm7  0     0    NMOS  W={W7}  L=0.18e-6
M8  outm  gm8  vdd   vdd  PMOS  W={W8}  L=0.18e-6
M9  outm  gm9  0     0    NMOS  W={W9}  L=0.18e-6

* Tail current sources (gate = VDD)
M10 tail  gm10  0     0    NMOS  W={W10} L=0.18e-6
M11 tail  gm11  0     0    NMOS  W={W11} L=0.18e-6

* ── Stabilising resistors on latch nodes ─────────────────
* Prevent runaway while drawing negligible current (100 MOhm >> 1/gm)
Rstab_sp  sp    mid_sp  100MEG
Vmid_sp   mid_sp 0      DC 0.9
Rstab_sn  sn    mid_sn  100MEG
Vmid_sn   mid_sn 0      DC 0.9

* ── DC operating point ───────────────────────────────────
* Suggest balanced starting point to the Newton-Raphson solver
.nodeset v(sp)=0.9 v(sn)=0.9 v(tail)=0.4 v(outp)=0.9 v(outm)=0.9

.op

.control
run
print @m0[gm]  @m1[gm]  @m2[gm]  @m3[gm]
print @m4[gm]  @m5[gm]  @m6[gm]  @m7[gm]
print @m8[gm]  @m9[gm]  @m10[gm] @m11[gm]
print @m0[id]  @m1[id]  @m2[id]  @m3[id]
print @m4[id]  @m5[id]  @m6[id]  @m7[id]
print @m8[id]  @m9[id]  @m10[id] @m11[id]
print v(sp) v(sn) v(tail) v(outp) v(outm)
quit
.endc

.end
