"""Day-1 checks for PARAMETERS.md (STUDY_PLAN Day 1, 2026-12-02/03).
Every number printed here is quoted in PARAMETERS.md as [CALC: CODE/tests/day1_parameter_checks.py].
No randomness (no seed needed). Run: python3 day1_parameter_checks.py <path to MSMU-UAV-CO/data>
"""
import sys, csv, math
import numpy as np

# ---------- 1. Thorp absorption, Hou Eq. (12) [f in kHz, result dB/km] ----------
def thorp_db_per_km(f_khz):
    f2 = f_khz ** 2
    return 0.11 * f2 / (1 + f2) + 44 * f2 / (4100 + f2) + 2.75e-4 * f2 + 0.003

print("1) Thorp absorption (Hou Eq.12), dB/km")
for f in (1, 10, 20, 26, 30, 204):
    print(f"   f = {f:>4} kHz : {thorp_db_per_km(f):8.3f}")
print(f"   sanity target 10 kHz ~ 1.19 dB/km -> {thorp_db_per_km(10):.3f} "
      f"({'PASS' if abs(thorp_db_per_km(10) - 1.19) < 0.01 else 'FAIL'})")

# ---------- 2. Wenz-type noise, Hou Eqs. (1)-(5), dB re uPa^2/Hz ----------
def noise_db(f_khz, s=0.5, w=0.0):
    lg = math.log10
    Nt = 17 - 30 * lg(f_khz)
    Ns = 40 + 20 * (s - 0.5) + 26 * lg(f_khz) - 60 * lg(f_khz + 0.03)
    Nw = 50 + 7.5 * math.sqrt(w) + 20 * lg(f_khz) - 40 * lg(f_khz + 0.4)
    Nth = -15 + 20 * lg(f_khz)
    tot = sum(10 ** (x / 10) for x in (Nt, Ns, Nw, Nth))  # Eq.(5) sums linear p.s.d.
    return 10 * lg(tot), (Nt, Ns, Nw, Nth)

print("\n2) Total noise p.s.d. (Hou Eqs.1-5), s = 0.5, w = 0 m/s")
for f in (10, 20, 26, 30):
    tot, parts = noise_db(f)
    print(f"   f = {f:>2} kHz : {tot:6.2f} dB re uPa^2/Hz  (turb {parts[0]:.1f}, ship {parts[1]:.1f}, "
          f"wind {parts[2]:.1f}, thermal {parts[3]:.1f})")

# ---------- 3. Shannon rate, Hou Eq.(15)/(21) and A8 Eqs.(8)-(9), LOS only ----------
# SNR = I_T / I_ref / (A(l,f) N(f) B),  I_T = eta*P_tr/(2*pi*H)  (A8 Eq.8, shallow water),
# I_ref (1 uPa) = 0.67e-18 W/m^2 (A8 p.6).  A(l,f) = l^k * a(f)^l  (Hou Eq.11).
# ASSUMPTION: spreading term with l in metres, absorption term with l in km (Hou does not state units).
def rate_bps(d_m, f_khz, B_hz, P_w, eta, H_m, k=1.5, s=0.5, w=0.0):
    I_T = eta * P_w / (2 * math.pi * H_m)
    SL_db = 10 * math.log10(I_T / 0.67e-18)
    A_db = 10 * k * math.log10(d_m) + thorp_db_per_km(f_khz) * d_m / 1000
    N_db, _ = noise_db(f_khz, s, w)
    snr_db = SL_db - A_db - (N_db + 10 * math.log10(B_hz))
    return B_hz * math.log2(1 + 10 ** (snr_db / 10)), snr_db, SL_db

print("\n3) Shannon rate, Hou Table II link (f 30 kHz, B 10 kHz, P 30 mW, eta 0.2, H1 180 m), LOS only")
for d in (250, 500, 1000, 1500, 2000, 3000):
    R, snr, SL = rate_bps(d, 30, 10e3, 30e-3, 0.2, 180)
    print(f"   d = {d:>4} m : SNR {snr:6.2f} dB, R = {R/1e3:7.2f} kbit/s   (source level {SL:.1f} dB re uPa)")
print("   Same with D8 modem values (f 26 kHz, B 16 kHz); P chosen so SL = 154 dB re uPa (D8 p.12):")
for d in (500, 1000, 2000):
    # invert SL = 154 dB for the same I_T model: P = 10^(154/10)*0.67e-18*2*pi*H/eta, H = 1000 m (D8 depth)
    P = 10 ** (154 / 10) * 0.67e-18 * 2 * math.pi * 1000 / 1.0
    R, snr, SL = rate_bps(d, 26, 16e3, P, 1.0, 1000)
    print(f"   d = {d:>4} m : SNR {snr:6.2f} dB, R = {R/1e3:7.2f} kbit/s")

# ---------- 4. Propulsion power, Hou Eqs.(50),(58),(59): P = 0.5*rho*v^2*Ca*Cd*v/zeta ----------
rho, Ca, Cd, zeta = 1020.0, 0.0314, 0.117, 0.8
knot = 1852 / 3600
print("\n4) Propulsion power (Hou Eqs. 50, 58-59), still water, Hou Table II constants")
for v_kn in (1, 2, 3, 4, 5):
    v = v_kn * knot
    F = 0.5 * rho * v ** 2 * Ca * Cd
    P = F * v / zeta
    print(f"   v = {v_kn} kn ({v:.3f} m/s): drag {F:6.2f} N, electric power {P:7.2f} W, energy per metre {P/v:6.2f} J/m")
for vc in (0.25, 0.5, 0.8):
    P = 0.5 * rho * vc ** 3 * Ca * Cd / zeta
    print(f"   hover against current {vc} m/s (Eqs. 55-56): {P:6.3f} W")
print(f"   D8 Table 3: 42 W at 6 m/s -> {42/6:.2f} J/m (D8 states 7 J/m); Hou drag at 6 m/s -> "
      f"{0.5*rho*6**3*Ca*Cd/zeta:.1f} W")
hugin_kwh, h_lo, h_hi = 67, 65, 76
print(f"   D1/HUGIN 6000: 67 kWh / 76 h = {hugin_kwh*1e3/h_hi:.0f} W ; 67 kWh / 65 h = {hugin_kwh*1e3/h_lo:.0f} W "
      f"(D1 uses 900 W baseline)")

# ---------- 5. Compute energy E = kappa * f^2 * cycles (A1 Eq.2; Hou Eq.51 with sigma = 3) ----------
print("\n5) Compute energy E = kappa f^2 C")
Z, alpha = 2e5, 1750  # Hou midpoints of U[1e5,3e5] bit and U[1500,2000] cycles/bit
for name, kappa, f in (("Hou mu=1.25e-26, f=1 GHz", 1.25e-26, 1e9),
                       ("Hou mu=1.25e-26, f=4 GHz", 1.25e-26, 4e9),
                       ("MSMU kappa=1e-28, f=1 GHz", 1e-28, 1e9),
                       ("MSMU kappa=1e-28, f=4 GHz", 1e-28, 4e9)):
    C = Z * alpha
    print(f"   {name}: C = {C:.3g} cycles, t = {C/f:.3f} s, E = {kappa*f**2*C:.4g} J")

# ---------- 6. Transfer time of task sizes over acoustic links ----------
print("\n6) Upload time of task data over acoustic links (no retransmission, no MAC)")
sizes = {"Hou/A8 1e5 bit": 1e5, "Hou/A8/A14 3e5 bit": 3e5, "A10 200 kB": 200e3 * 8,
         "MSMU min 2.0e6 bit": 2.0e6, "MSMU max 1.1e7 bit": 1.1e7, "A9/DAI 50 Mbit": 50e6}
rates = {"D1 Modem6 6 kbit/s": 6e3, "B8 S2CR18/34 13.9 kbit/s": 13.9e3, "B8 Benthos 15 kbit/s": 15e3}
for sn, sz in sizes.items():
    row = ", ".join(f"{rn.split()[0]} {sz/r:9.1f} s" for rn, r in rates.items())
    print(f"   {sn:<22}: {row}")

# ---------- 7. MSMU-UAV-CO task statistics (from the dataset CSV) ----------
if len(sys.argv) > 1:
    path = sys.argv[1].rstrip("/") + "/subtask_table.csv"
    users = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["scenario_id"], r["user_id"])
            users[key] = (float(r["task_data_size"]), float(r["required_cpu_cycles"]),
                          float(r["local_cpu_freq"]), int(r["arrival_slot"]), int(r["deadline_slot"]))
    a = np.array(list(users.values()))
    cpb = a[:, 1] / a[:, 0]
    dl = a[:, 4] - a[:, 3]
    print(f"\n7) MSMU-UAV-CO subtask_table.csv: {len(a)} users (tasks)")
    for nm, col in (("task_data_size [bit]", a[:, 0]), ("cycles per bit", cpb),
                    ("local_cpu_freq [Hz]", a[:, 2]), ("deadline - arrival [slots of 1 s]", dl)):
        print(f"   {nm:<36} min {col.min():.4g}  median {np.median(col):.4g}  max {col.max():.4g}")

# ---------- 8. Source level for an electrical transmit power, A8 Eq.(8) shallow water ----------
print("\n8) Source level SL = 10 log10(eta*P/(2 pi H) / 0.67e-18)  (A8 Eq.8, p.6)")
for P, eta, H in ((0.03, 0.2, 180), (10, 0.2, 180), (10, 0.2, 200), (1e-3, 0.2, 60)):
    SL = 10 * math.log10(eta * P / (2 * math.pi * H) / 0.67e-18)
    print(f"   P = {P:g} W, eta = {eta}, H = {H} m : SL = {SL:.1f} dB re uPa")
R, snr, _ = rate_bps(1000, 26, 16e3, 10, 0.2, 200)
print(f"   P 10 W, eta 0.2, H 200 m, f 26 kHz, B 16 kHz, d 1000 m: SNR {snr:.1f} dB, Shannon R {R/1e3:.1f} kbit/s")

# ---------- 9. When does offloading save time? ----------
# Offload faster than local  <=>  C/f_loc > Z/R + C/f_srv  <=>  cpb > (1/R) / (1/f_loc - 1/f_srv)
print("\n9) Break-even cycles per bit for offloading to be faster than local (upload only, no queue)")
f_srv = 1.5e9  # A8 MEC-AUV CPU
for f_loc in (60e6, 600e6, 1e9, 4e9):  # 600e6: AquaNode modem DSP (Vasilescu et al., WUWNet 2007, Sec. 3)
    for R in (6e3, 13.9e3):
        if f_loc >= f_srv:
            print(f"   f_loc {f_loc/1e9:g} GHz >= f_srv: offloading never faster"); break
        cpb = (1 / R) / (1 / f_loc - 1 / f_srv)
        print(f"   f_loc {f_loc/1e6:6.0f} MHz, R {R/1e3:5.1f} kbit/s, f_srv 1.5 GHz: cpb > {cpb:,.0f} cycles/bit")

# ---------- 10. Buoy -> LEO link geometry and delay (A13 Eqs.10-11, Table I; A9 Eq.7; A10 Eq.22) ----------
print("\n10) Buoy -> LEO slant range and delay")
Re = 6371e3      # ASSUMPTION: mean Earth radius; not stated numerically in any folder paper
h = 784e3        # A13 Table I
c_light = 3e8    # A13 Table I
for theta_deg in (30, 60, 90):
    th = math.radians(theta_deg)
    phi = math.acos(Re / (Re + h) * math.cos(th)) - th                     # A13 Eq.(11)
    d = math.sqrt(Re**2 + (Re + h)**2 - 2 * Re * (Re + h) * math.cos(phi))  # A13 / A9 Eq.(7)
    print(f"   elevation {theta_deg:>2} deg: slant range {d/1e3:7.1f} km, one-way {d/c_light*1e3:5.2f} ms, "
          f"A10 Eq.22 round trip 2d/c {2*d/c_light*1e3:5.2f} ms")
print("   Upload time of a 3e5-bit task over the buoy->LEO link vs. over one acoustic hop (13.9 kbit/s):")
print(f"   acoustic 13.9 kbit/s: {3e5/13.9e3:.1f} s")
for R in (1e5, 1e6, 1e7):
    print(f"   R_sat = {R/1e6:g} Mbit/s: {3e5/R*1e3:.1f} ms")

# ---------- 11. Propulsion constants: HOU vs Cruz 2019 (MARES) vs Bellingham 2010 (Tethys) ----------
# P_prop = (K/eta) v^3 with K = 0.5 rho Cd A  (HOU Eqs.50,59; Cruz Eq.(3); Bellingham Eq.(1))
print("\n11) Propulsion power P = (K/eta) v^3 + hotel load, three sources")
K_hou, eta_hou = 0.5 * 1020 * 0.0314 * 0.117, 0.8          # HOU Table II
K_cruz, eta_cruz, Ph_cruz = 4.0, 0.15, 15.0                 # Cruz Table I (MARES)
K_teth = 0.5 * 1020 * 0.014                                  # Bellingham: Cd*A = 0.014 m^2; rho from HOU (ASSUMPTION)
print(f"   K/eta: HOU {K_hou/eta_hou:.2f}, Cruz/MARES {K_cruz/eta_cruz:.2f} kg/m; Tethys K = {K_teth:.2f} kg/m (eta not stated)")
for v in (0.5, 0.66, 0.96, 1.5, 2.0):
    print(f"   v = {v:4.2f} m/s: HOU {K_hou/eta_hou*v**3:6.2f} W | Cruz/MARES {K_cruz/eta_cruz*v**3:6.2f} W (+15 W hotel = {K_cruz/eta_cruz*v**3+Ph_cruz:6.2f} W)")
print("   Tethys measured propulsion ~12 W at 0.96 m/s (Bellingham Sec. III.C) -> implied K/eta = "
      f"{12/0.96**3:.2f} kg/m")
u_opt = (Ph_cruz * eta_cruz / (2 * K_cruz)) ** (1/3)        # Cruz Eq.(6)
print(f"   Cruz Eq.(6) optimal speed for MARES: {u_opt:.3f} m/s (paper reports 0.66 m/s)")
# AUV energy per hour at the default speed with the MARES model (Cruz Table I): reporting aid
for v in (0.5, 0.66, 1.5):
    P = Ph_cruz + K_cruz / eta_cruz * v**3
    print(f"   MARES model at {v} m/s: total {P:.2f} W -> {P*3600/1e3:.1f} kJ per hour; "
          f"battery 2.16e6 J lasts {2.16e6/P/3600:.1f} h")

# ---------- 12. Day-1 decisions Q1-Q6, M7, M8 (2026-12-03) ----------
print("\n12) Checks behind the Q1-Q6 / M7 / M8 decisions")
# Q1: spectral efficiency of the S2C R 18/34 (EVO: 13.9 kbit/s in an 18-34 kHz band)
eff = 13.9e3 / 16e3
print(f"   Q1 modem spectral efficiency 13.9 kbit/s / 16 kHz = {eff:.3f} bit/s/Hz")
for B in (2e3, 10e3, 16e3):
    print(f"      cap for B = {B/1e3:>4.0f} kHz: {eff*B/1e3:6.2f} kbit/s")
# M8: SNR from F4/F5 with the datasheet power for each range tier (f 26 kHz, B 16 kHz, eta 0.2, H 200 m)
print("   M8 SNR with datasheet transmit power at the datasheet range (LOS model F4-F5):")
for d, P in ((1000, 2.8), (2000, 8.0), (3500, 35.0)):
    R, snr, SL = rate_bps(d, 26, 16e3, P, 0.2, 200)
    print(f"      d {d} m, P {P} W: SL {SL:.1f} dB, SNR {snr:6.2f} dB, Shannon {R/1e3:6.1f} kbit/s")
snr_min_shannon = 10 * math.log10(2 ** eff - 1)
print(f"      SNR at which Shannon equals the cap (B 16 kHz): {snr_min_shannon:.2f} dB")
# Q2: energy break-even for the node (offloading saves node energy only if kappa f^2 c_b > P_tx / R)
print("   Q2 node energy per bit: local kappa f^2 c_b vs transmit P_tx/R (2.8 W, 13.9 kbit/s)")
e_tx = 2.8 / 13.9e3
for kappa in (1e-28, 1.25e-26):
    for f in (60e6, 216e6, 600e6):
        cb_be = e_tx / (kappa * f**2)
        print(f"      kappa {kappa:g}, f {f/1e6:4.0f} MHz: offloading saves node energy only if c_b > {cb_be:,.0f} cycles/bit")
print("      measured workloads 330-8900 cycles/byte = "
      f"{330/8:.0f}-{8900/8:.0f} cycles/bit (Miettinen & Nurminen, Table 3)")
# Q6: REMUS 100 cross-check (datasheet: 1.5 kWh, ~10 h, 67 km max range)
P_remus = 1.5e3 / 10
v_remus = 67e3 / (10 * 3600)
print(f"   Q6 REMUS 100: 1.5 kWh / 10 h = {P_remus:.0f} W average at {v_remus:.2f} m/s (67 km in 10 h)")
print(f"      MARES model at {v_remus:.2f} m/s: {15 + K_cruz/eta_cruz*v_remus**3:.0f} W; "
      f"HOU model + 15 W: {15 + K_hou/eta_hou*v_remus**3:.0f} W")
# Q3/Q4: MSMU structure in acoustic time; affine size map [2e6, 1.1e7] -> [1e5, 3e5]
dt = 15.0
print(f"   Q3/Q4 slot {dt:.0f} s: MSMU deadline 8 slots = {8*dt:.0f} s, horizon 20 slots = {20*dt:.0f} s")
zmin, zmax = 2.0e6, 1.1e7
def zmap(z): return 1e5 + (z - zmin) * (3e5 - 1e5) / (zmax - zmin)
if len(sys.argv) > 1:
    zs = a[:, 0]
    zu = zmap(zs)
    print(f"      mapped MSMU sizes: min {zu.min():.4g}, median {np.median(zu):.4g}, max {zu.max():.4g} bit")
zbig = 3e5; cb = 3000
t_up = zbig / 13.9e3 + 3500 / 1500
t_loc = zbig * cb / 60e6
t_auv = zbig * cb / 1.5e9
print(f"      largest task (3e5 bit, c_b 3000): upload+prop {t_up:.1f} s, AUV compute {t_auv:.2f} s, "
      f"local at 60 MHz {t_loc:.1f} s -> both inside 120 s")
# Q2 load view: service capacity in tasks/s for a median task (2e5 bit)
Zm = 2e5
print("   Q2 capacity for a 2e5-bit task (tasks/s):")
print(f"      one acoustic link at 13.9 kbit/s (shared by all nodes of a cell): {13.9e3/Zm:.4f}")
for cb in (1000, 3000, 10000):
    for f in (60e6, 216e6):
        print(f"      local node, c_b {cb:>5}, f {f/1e6:4.0f} MHz: {f/(Zm*cb):.4f}")

# ---------- 13. Cycles per bit for underwater image tasks, derived from measured inference ----------
print("\n13) Cycles per bit for underwater image tasks")
# Valdenegro-Toro (arXiv 1709.02153): sonar CNNs, 96x96 images, Raspberry Pi 2, one core (Table 3)
# ASSUMPTIONS: 8-bit grayscale sonar pixels (bit depth not stated); 900 MHz stock clock (Raspberry Pi 2 spec page)
bits = 96 * 96 * 8
f_pi2 = 900e6
for name, t_ms in (("TinyNet-4", 42), ("SmallFireNet-3", 61), ("TinyNet-8", 110),
                   ("Baseline Fire", 600), ("Baseline CNN", 1200)):
    print(f"   {name:<15} {t_ms:>5} ms -> {t_ms/1e3*f_pi2/bits:8,.0f} cycles/bit")
# Liu & Zhang (arXiv 2002.04851): SSD MobileNet v1 on 320x240 8-bit frames, measured 100 cycles/bit (stated)
# YOLO-CAB (Mathematics 14:1927): 8.85 GFLOPs per 640x640 image (24-bit RGB assumed) -> FLOP per bit (not cycles)
print(f"   YOLO-CAB: 8.85e9 FLOP / (640*640*24 bit) = {8.85e9/(640*640*24):.0f} FLOP/bit (FLOP-to-cycle factor unknown)")

# ---------- 14. Source audit checks (2026-12-03) ----------
print("\n14) Source-audit checks")
# Qarabaqi & Stojanovic, IEEE JOE 38(4):701-717, 2013, Fig. 10(i)-(l) and Sec. VI-B: variance of the
# large-scale gain deviation, printed as "sigma^2 = x dB". Read as a variance in dB^2 [INFERENCE].
for name, var in (("PS", 7.0), ("SPACE", 0.5), ("MACE calm", 1.5), ("KAM", 0.6), ("MACE windy (text)", 4.8)):
    print(f"   {name:<18} sigma^2 = {var:4.1f} dB^2 -> sigma = {math.sqrt(var):.2f} dB")
# Francescon et al., UComms 2021 (arXiv 2103.01711) Sec. III-A: measured S2C 18/34 burst throughput
for label, r in (("tank, through DESERT", 1170), ("tank, modem direct", 1340), ("DMACE emulator, direct", 13504)):
    print(f"   S2C 18/34 burst {label:<24}: {r/1e3:6.3f} kbit/s = {r/13.9e3*100:5.1f} % of the 13.9 kbit/s datasheet rate; "
          f"3e5-bit task upload {3e5/r:6.1f} s")
