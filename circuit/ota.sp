* Two-stage Miller OTA — 180nm CMOS
* -------------------------------------------------------
* Design variables: W0..W6  transistor widths in metres
* Process variation: DV0..DV6  threshold-voltage offsets in V
*
* Topology:
*   M0 (NMOS): diff pair +  (G=inp, D=nd1,  S=tail)
*   M1 (NMOS): diff pair -  (G=inm, D=vout1, S=tail)
*   M2 (PMOS): diode load   (G=D=nd1,  S=vdd)
*   M3 (PMOS): mirror load  (G=nd1, D=vout1, S=vdd)
*   M4 (NMOS): 2nd-stage CS (G=vout1, D=vout, S=0)
*   M5 (PMOS): output load  (G=bias, S=vdd, D=vout)
*   M6 (NMOS): tail sink    (G=bias, D=tail, S=0) — always ON, no degenerate state
*   Cc: Miller cap (vout1 → vout), 1pF
*
* Both inputs at CM = 0.9V for .op (differential = 0).
* Stabilising resistors on vout1 and vout prevent floating.
* -------------------------------------------------------

.model NMOS NMOS level=1 VTO=0.45  KP=270e-6 LAMBDA=0.05 TOX=4e-9 GAMMA=0.5 PHI=0.6
.model PMOS PMOS level=1 VTO=-0.45 KP=100e-6 LAMBDA=0.05 TOX=4e-9 GAMMA=0.5 PHI=0.6

* ── Supplies ──────────────────────────────────────────────────
VDD   vdd   0     DC 1.8

* ── Bias (shared by M5 output load and M6 tail) ──────────────
Vbias bias  0     DC 0.9

* ── Inputs (both at CM; differential = 0) ─────────────────────
VINP  inp   0     DC 0.9
VINM  inm   0     DC 0.9

* ── dVth injection — NMOS (gate falls by DV) ─────────────────
VDVTH0  inp   gm0  DC {DV0}
VDVTH1  inm   gm1  DC {DV1}
VDVTH4  vout1 gm4  DC {DV4}
VDVTH6  bias  gm6  DC {DV6}

* ── dVth injection — PMOS (gate rises by DV) ─────────────────
VDVTH2  gm2  nd1   DC {DV2}
VDVTH3  gm3  nd1   DC {DV3}
VDVTH5  gm5  bias  DC {DV5}

* ── Transistors ───────────────────────────────────────────────
M0  nd1   gm0  tail  0    NMOS  W={W0}  L=0.18e-6
M1  vout1 gm1  tail  0    NMOS  W={W1}  L=0.18e-6
M2  nd1   gm2  vdd   vdd  PMOS  W={W2}  L=0.18e-6
M3  vout1 gm3  vdd   vdd  PMOS  W={W3}  L=0.18e-6
M4  vout  gm4  0     0    NMOS  W={W4}  L=0.18e-6
M5  vout  gm5  vdd   vdd  PMOS  W={W5}  L=0.18e-6
M6  tail  gm6  0     0    NMOS  W={W6}  L=0.18e-6

* ── Miller compensation ───────────────────────────────────────
Cc  vout1  vout  1p

* ── Stabilising resistors on floating nodes ───────────────────
Rstab1  vout1  mid1  100MEG
Vmid1   mid1   0     DC 0.9
Rstab2  vout   mid2  100MEG
Vmid2   mid2   0     DC 0.9

* ── DC hints ──────────────────────────────────────────────────
.nodeset v(tail)=0.2 v(nd1)=1.1 v(vout1)=1.0 v(vout)=0.9

.op

.control
run
print @m0[gm] @m1[gm] @m2[gm] @m3[gm]
print @m4[gm] @m5[gm] @m6[gm]
print @m0[id] @m1[id] @m2[id] @m3[id]
print @m4[id] @m5[id] @m6[id]
print v(nd1) v(vout1) v(vout) v(tail)
quit
.endc

.end
