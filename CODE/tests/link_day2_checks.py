"""Day-2 info checks for the acoustic link model (2026-12-03; §6 added after review #13). No randomness (analytic Gaussian tails).
Run: python3 CODE/tests/link_day2_checks.py   Output: CODE/tests/link_day2_checks_output.txt"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models import acoustic as al
import numpy as np

def outage(margin_db, sigma):
    return 0.5 * math.erfc(margin_db / (sigma * math.sqrt(2))) if sigma > 0 else float(margin_db < 0)

print("1) Worst in-range SNR margin over SNR_min, default config (EVO tiers, 26 kHz, 16 kHz)")
d = np.arange(1, 3501, 1.0)
st = al.link(d)
i = np.argmin(st.snr_db)
print(f"   min SNR {st.snr_db[i]:.2f} dB at d = {d[i]:.0f} m; margin over 10 dB = {st.snr_db[i]-10:.2f} dB")
snr_star = 10*math.log10(2**al.MODEM_EFFICIENCY_BPS_PER_HZ - 1)
print(f"   cap binds for SNR > {snr_star:.2f} dB, so with SNR_min 10 dB every feasible link runs at the cap")
print("\n2) Outage probability P(X > margin), X ~ N(0, sigma^2), worst link (3500 m) and tier edges")
for dd in (1000, 2000, 3500):
    m = al.link(dd).snr_db[0] - 10
    print(f"   d {dd} m (margin {m:.2f} dB): " + ", ".join(
        f"sigma {s}: {outage(m, s):.2e}" for s in (0.71, 2.0, 2.65, 3.0)))
print("\n3) Same with SNR_min 0 dB (sensitivity) and with the measured-goodput cap 1.34 kbit/s")
m0 = al.link(3500, al.LinkConfig(snr_min_db=0)).snr_db[0]
print(f"   3500 m margin over 0 dB = {m0:.2f} dB; outage sigma 3: {outage(m0, 3.0):.2e}")
print("   1.34 kbit/s cap changes the rate, not the SNR, so outage is unchanged")
print("\n4) Fixed 10 W check (PARAMETERS B.1 'fixed 10 W as check')")
for dd in (1000, 2000, 3500):
    s = al.link(dd, al.LinkConfig(fixed_p_tx_w=10.0))
    print(f"   d {dd} m: SNR {s.snr_db[0]:.2f} dB, Shannon {s.shannon_bps[0]/1e3:.1f} kbit/s, rate {s.rate_bps[0]/1e3:.2f} kbit/s")
print("\n5) Bandwidth sweep S4 at 1000 m (EVO tier): Shannon vs cap")
for B in (2e3, 10e3, 16e3):
    s = al.link(1000, al.LinkConfig(bandwidth_hz=B))
    print(f"   B {B/1e3:.0f} kHz: SNR {s.snr_db[0]:.2f} dB, Shannon {s.shannon_bps[0]/1e3:.1f} kbit/s, rate {s.rate_bps[0]/1e3:.2f} kbit/s")

print("\n6) Review #13: which k, s, w fit B1 Fig. 3 (readings: NOTES/figure_readings/B1_fig3_readings.md)")
read = {5: (-90.3, 8.7), 10: (-98.1, 6.3), 50: (-118.3, 2.2), 100: (-127.3, 0.9)}
f = np.linspace(0.05, 30, 59_901)
rows = []
for k in (1.0, 1.5, 2.0):
    for s in (0.0, 0.5, 1.0):
        for w in (0.0, 3.0, 10.0):
            err = []
            for km, (pk, _) in read.items():
                err.append(al.inverse_an_db(km * 1e3, f, k, s, w).max() - pk)
            g = al.inverse_an_db(1e5, f, k, s, w); band = f[g >= -130.0]
            bw = band.max() - band.min() if band.size else 0.0
            rows.append((math.sqrt(np.mean(np.square(err))), k, s, w, max(err, key=abs), bw))
rows.sort()
print("   rms peak error [dB], k, s, w, worst peak error [dB], 100 km width at -130 dB [kHz] (figure 1.65)")
for r in rows[:5]:
    print(f"   {r[0]:6.2f}  k {r[1]}  s {r[2]}  w {r[3]:4.1f}  worst {r[4]:+6.2f}  width {r[5]:.2f}")
d = [r for r in rows if (r[1], r[2], r[3]) == (1.5, 0.5, 0.0)][0]
print(f"   default k 1.5, s 0.5, w 0: rms {d[0]:.2f} dB, worst {d[4]:+.2f} dB, width {d[5]:.2f} kHz")
