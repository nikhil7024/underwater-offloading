"""Default scenario and S/M/L scales for STUDY_PLAN §5 – physical sanity checks (2026-12-03).
Revised 2026-12-03 after REVIEWS/REVIEW_2026-12-03: #15 constants imported from CODE/models; #3 goodput case
corrected; #5 seeds 0-9 below are VALIDATION seeds – every default chosen from this script (lambda, c_b) was
chosen on them, so evaluation runs (S1-S7) must use fresh seeds (proposed: 1000-1019).
Run: python3 scenario_checks.py <path to MSMU-UAV-CO/data>
Every constant cites PARAMETERS.md (row name) or is marked ASSUMPTION. Seeds 0..9 (numpy default_rng).
"""
import sys, csv, math
import numpy as np

# ---------------- constants: imported from CODE/models (review #15: no retyped copies) ----------------
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
from models import acoustic as ac  # noqa: E402
_L = ac.LinkConfig()
F_KHZ, B_HZ = _L.f_khz, _L.bandwidth_hz             # B.1 Carrier frequency, Bandwidth
C_SOUND = _L.c_sound_mps                            # B.1 Speed of sound
Z_NODE, Z_AUV = 180.0, 190.0                        # B.1 Node depth / AUV depth (HOU)
CAP = ac.rate_cap_bps(_L)                           # B.1 Modem rate cap (Q1): 13 900 bit/s
# Review #3 (corrected 2026-12-03): Francescon et al. 2021 (arXiv 2103.01711, §III-A) measured 1340 bit/s
# burst goodput with the S2C 18/34 set to 3246 bit/s, modems a few cm apart -> goodput factor 1340/3246.
# Applying that factor to the 13.9 kbit/s datasheet rate at km range is [INFERENCE] (not measured).
GOODPUT_FACTOR = 1340.0 / 3246.0
CAP_GOODPUT = GOODPUT_FACTOR * CAP                  # [INFERENCE] ~5.74 kbit/s
SNR_MIN = _L.snr_min_db                             # B.1 Link feasibility (M8)
D_MAX = _L.d_max_m                                  # B.1 Link feasibility
p_tx = lambda d: float(ac.p_tx_tier_w(d))           # B.1 Transmit power tiers (EVO)
F_NODE, F_AUV = 60e6, 1.5e9         # B.5 Seabed node CPU, AUV edge server CPU
CB_DEFAULT = 1e4                    # B.4 Cycles per bit (default; sweep 1000, 3000)
DT, T_SLOTS, ARR_SLOTS, D_SLOTS = 15.0, 20, 10, 8   # B.4 Slot length/horizon/arrival, Deadline
DEADLINE = D_SLOTS * DT
ZMIN, ZMAX = 2.0e6, 1.1e7           # B.4 Task data size map (MSMU range -> [1e5, 3e5])
def zmap(z): return 1e5 + (z - ZMIN) * 2e5 / (ZMAX - ZMIN)

NOISE_DB = float(ac.noise_psd_db(F_KHZ, _L.shipping, _L.wind_mps))
def rate(d, cap=CAP):
    """min(Shannon, cap) and SNR from models/acoustic.py (same semantics as before: feasibility counted
    separately from SNR; beyond d_max the rate is 0)."""
    st = ac.link(d, _L)
    return min(float(st.shannon_bps[0]), cap), float(st.snr_db[0])

# ---------------- scenario scales (proposal) ----------------
R_CELL = 1000.0   # ASSUMPTION: cell radius = EVO lowest power tier range (2.8 W at 1 km)
SCALES = {        # nodes and AUVs: MSMU (U,S) pairs for S and M [DATASET]; L = 2 x M [ASSUMPTION]
    'S': dict(nodes=10, auvs=3),
    'M': dict(nodes=20, auvs=5),   # default
    'L': dict(nodes=40, auvs=10),
}
for k, v in SCALES.items():       # area per AUV = pi R^2 [ASSUMPTION: constant AUV density across scales]
    v['side'] = math.sqrt(v['auvs'] * math.pi * R_CELL**2)

def place_auvs(n, side, iters=60):
    """Centroidal Voronoi (Lloyd) positions on a 200x200 grid; deterministic init. ASSUMPTION: fixed hover points."""
    g = np.linspace(0, side, 200); X, Y = np.meshgrid(g, g); P = np.c_[X.ravel(), Y.ravel()]
    rng = np.random.default_rng(12345); C = P[rng.choice(len(P), n, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((P[:, None, :] - C[None]) ** 2).sum(-1), 1)
        C = np.array([P[lab == i].mean(0) for i in range(n)])
    return C

def buoys_needed(auv, side):
    """Fewest buoys (surface, on a centred grid) so every AUV is within D_MAX slant range. ASSUMPTION: buoy at 0 m."""
    for nb in (1, 2, 4):
        bxy = place_auvs(nb, side) if nb > 1 else np.array([[side/2, side/2]])
        dh = np.min(np.linalg.norm(auv[:, None] - bxy[None], axis=2), 1)
        dmax = np.sqrt(dh.max()**2 + Z_AUV**2)
        if dmax <= D_MAX: return nb, dmax, bxy
    return None, dmax, bxy

# ---------------- tasks from MSMU ----------------
def load_msmu(path):
    Z, arr = [], []
    with open(path + '/subtask_table.csv') as fh:
        for r in csv.DictReader(fh):
            if r['subtask_id'] == '0':
                Z.append(float(r['task_data_size'])); arr.append(int(r['arrival_slot']))
    return zmap(np.array(Z)), np.array(arr)

# ---------------- one run: local-only and nearest-AUV offload (FCFS) ----------------
def run(scale, seed, Zpool, lam=0.1, cb=CB_DEFAULT, f_node=F_NODE, cap=CAP, deadline=None):
    """lam: tasks per node per slot in arrival slots 0..9 (Poisson). MSMU default 0.1 = 1 task/node [DATASET]."""
    DEADLINE = deadline if deadline else D_SLOTS * DT
    rng = np.random.default_rng(seed); sc = SCALES[scale]; side = sc['side']
    auv = AUVS[scale]
    nodes = rng.uniform(0, side, (sc['nodes'], 2))          # ASSUMPTION: uniform node placement
    dh = np.linalg.norm(nodes[:, None] - auv[None], axis=2)
    a_idx = dh.argmin(1); d3 = np.sqrt(dh.min(1)**2 + (Z_AUV - Z_NODE)**2)
    tasks = []
    for n in range(sc['nodes']):
        for s in range(ARR_SLOTS):
            for _ in range(rng.poisson(lam)):
                tasks.append((s*DT, n, rng.choice(Zpool)))   # ASSUMPTION: arrival at slot start
    tasks.sort()
    # local only: per-node FCFS CPU
    free = np.zeros(sc['nodes']); ok_loc = 0
    # offload to nearest AUV: per-AUV single half-duplex acoustic channel, FCFS [ASSUMPTION], then AUV CPU
    ch_free = np.zeros(sc['auvs']); cpu_free = np.zeros(sc['auvs']); ok_off = 0; up_t = []; feas = 0
    gfree = np.zeros(sc['nodes']); gch = np.zeros(sc['auvs']); gcpu = np.zeros(sc['auvs']); ok_gr = 0
    for t0, n, Z in tasks:
        st = max(t0, free[n]); free[n] = st + cb*Z/f_node
        ok_loc += free[n] - t0 <= DEADLINE
        R, s = rate(d3[n], cap); feas += s >= SNR_MIN
        a = a_idx[n]; st = max(t0, ch_free[a]); ch_free[a] = st + Z/R
        arr_auv = ch_free[a] + d3[n]/C_SOUND
        st2 = max(arr_auv, cpu_free[a]); cpu_free[a] = st2 + cb*Z/F_AUV
        ok_off += cpu_free[a] - t0 <= DEADLINE; up_t.append(Z/R)
        # greedy: pick the earlier estimated finish (local queue vs this AUV's channel+CPU), own state
        tl = max(t0, gfree[n]) + cb*Z/f_node
        su = max(t0, gch[a]) + Z/R; to = max(su + d3[n]/C_SOUND, gcpu[a]) + cb*Z/F_AUV
        if tl <= to: gfree[n] = tl; fin = tl
        else: gch[a] = su; gcpu[a] = to; fin = to
        ok_gr += fin - t0 <= DEADLINE
    n = max(len(tasks), 1)
    return dict(n=len(tasks), local=ok_loc/n, offload=ok_off/n, greedy=ok_gr/n, snr_ok=feas/n,
                up_mean=np.mean(up_t) if up_t else 0, d_max=d3.max())

if __name__ == '__main__':
    Zpool, arr = load_msmu(sys.argv[1])
    print(f"Task sizes after map: min {Zpool.min():.3g}, median {np.median(Zpool):.3g}, max {Zpool.max():.3g} bit; "
          f"MSMU arrival slots {arr.min()}-{arr.max()} (counts {np.bincount(arr).min()}-{np.bincount(arr).max()} per slot)")
    print(f"Deadline {DEADLINE:.0f} s; noise {NOISE_DB:.2f} dB re uPa^2/Hz; cap {CAP/1e3:.2f} kbit/s")

    print("\n1) Geometry per scale (R_cell 1 km, constant AUV density)")
    AUVS = {}
    for k, v in SCALES.items():
        AUVS[k] = place_auvs(v['auvs'], v['side'])
        nb, dmax, _ = buoys_needed(AUVS[k], v['side'])
        v['buoys'] = nb
        # worst node->nearest-AUV distance over a dense grid (coverage check)
        g = np.linspace(0, v['side'], 150); X, Y = np.meshgrid(g, g); P = np.c_[X.ravel(), Y.ravel()]
        dn = np.min(np.linalg.norm(P[:, None] - AUVS[k][None], axis=2), 1)
        print(f"   {k}: area {v['side']/1e3:.2f} x {v['side']/1e3:.2f} km, {v['nodes']} nodes, {v['auvs']} AUVs, "
              f"{nb} buoy(s); node->AUV horizontal: {np.mean(dn<=1000)*100:.1f}% of area <= 1 km, max {dn.max():.0f} m; "
              f"AUV->buoy max slant {dmax:.0f} m")

    print("\n2) Per-task link budget at representative node->AUV distances (P_tx by EVO tier)")
    print("   d [m]  P_tx[W]  SNR[dB]  rate[kbit/s]  prop[s]  upload 1e5/2e5/3e5 bit [s]  AUV compute 3e5 bit c_b 1e4 [s]")
    for d in (100, 500, 1000, 1500, 2000):
        R, s = rate(d)
        print(f"   {d:5d}  {p_tx(d):6.1f}  {s:7.2f}  {R/1e3:11.2f}  {d/C_SOUND:6.2f}  "
              f"{1e5/R:7.1f} {2e5/R:7.1f} {3e5/R:7.1f}            {3e5*CB_DEFAULT/F_AUV:.2f}")
    print(f"   at the goodput-factor rate {CAP_GOODPUT/1e3:.2f} kbit/s [INFERENCE]: upload 1e5/2e5/3e5 bit = "
          f"{1e5/CAP_GOODPUT:.0f}/{2e5/CAP_GOODPUT:.0f}/{3e5/CAP_GOODPUT:.0f} s vs deadline {DEADLINE:.0f} s")
    print(f"   local compute at 60 MHz, c_b 1e4: 1e5/2e5/3e5 bit = "
          f"{1e5*1e4/F_NODE:.1f}/{2e5*1e4/F_NODE:.1f}/{3e5*1e4/F_NODE:.1f} s")

    seeds = range(10)
    def agg(**kw):
        r = [run(seed=s, Zpool=Zpool, **kw) for s in seeds]
        m = lambda key: np.mean([x[key] for x in r])
        agg.greedy = m('greedy')
        return m('n'), m('local'), m('offload'), m('snr_ok'), m('up_mean')

    print("\n3) Share of tasks meeting the 120 s deadline, 10 seeds (mean), default M, lambda 0.1")
    print("   c_b     f_node   local-only   nearest-AUV offload   (SNR>=10 dB share, mean upload s)")
    for cb in (1000, 3000, 1e4):
        for f in (60e6, 216e6, 600e6):
            n, lo, of, sn, up = agg(scale='M', cb=cb, f_node=f)
            print(f"   {cb:6.0f}  {f/1e6:4.0f} MHz   {lo*100:6.1f} %      {of*100:6.1f} %          ({sn*100:.0f} %, {up:.1f} s)")

    print("\n4) Load sweep (S2), default M, c_b 1e4, 60 MHz")
    for lam in (0.05, 0.1, 0.2, 0.4):
        n, lo, of, sn, up = agg(scale='M', lam=lam)
        print(f"   lambda {lam:4.2f} tasks/node/slot ({n:5.1f} tasks/run): local {lo*100:5.1f} %, offload {of*100:5.1f} %")

    print("\n5) Scale sweep (S3), lambda 0.1, c_b 1e4, 60 MHz")
    for k in SCALES:
        n, lo, of, sn, up = agg(scale=k)
        print(f"   {k}: {n:5.1f} tasks/run, local {lo*100:5.1f} %, offload {of*100:5.1f} %, greedy {agg.greedy*100:5.1f} %, SNR ok {sn*100:.0f} %")

    print(f"\n6) Goodput-factor case (cap {CAP_GOODPUT/1e3:.2f} kbit/s = 1340/3246 x 13.9 kbit/s, [INFERENCE]), default M, c_b 1e4, 60 MHz")
    n, lo, of, sn, up = agg(scale='M', cap=CAP_GOODPUT)
    print(f"   local {lo*100:5.1f} %, offload {of*100:5.1f} %, mean upload {up:.0f} s")

    print("\n7) Choosing the default load: utilisation and deadline success, default M, 60 MHz, 10 seeds")
    print("   rho_loc = lambda*E[c_b Z/f_node]/dt (per node CPU); rho_link = (nodes/AUVs)*lambda*E[Z/R]/dt (per AUV channel)")
    EZ = Zpool.mean()
    for cb in (3000, 1e4):
        for lam in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
            rl = lam*EZ*cb/F_NODE/DT; rk = 4*lam*EZ/CAP/DT
            n, lo, of, sn, up = agg(scale='M', lam=lam, cb=cb)
            print(f"   c_b {cb:5.0f}  lambda {lam:4.2f}: rho_loc {rl:4.2f}, rho_link {rk:4.2f} -> local {lo*100:5.1f} %, offload {of*100:5.1f} %, greedy {agg.greedy*100:5.1f} %")

    print("\n8) Proposed default (M, lambda 1.0, c_b 1e4, 60 MHz, D 120 s) and scales at that load")
    for k in SCALES:
        n, lo, of, sn, up = agg(scale=k, lam=1.0)
        print(f"   {k}: {n:5.1f} tasks/run, local {lo*100:5.1f} %, offload {of*100:5.1f} %, greedy {agg.greedy*100:5.1f} %")
    for cb in (1000, 3000):
        n, lo, of, sn, up = agg(scale="M", lam=1.0, cb=cb)
        print(f"   M, c_b {cb}: local {lo*100:5.1f} %, offload {of*100:5.1f} %, greedy {agg.greedy*100:5.1f} %")
    n, lo, of, sn, up = agg(scale="M", lam=1.0, cap=CAP_GOODPUT)
    print(f"   M, goodput-factor cap {CAP_GOODPUT/1e3:.2f} kbit/s [INFERENCE]: local {lo*100:5.1f} %, offload {of*100:5.1f} %, greedy {agg.greedy*100:5.1f} %")

    print("\n9) Separating the policies: higher load and the deadline sweep (M, c_b 1e4, 60 MHz)")
    for D in (60.0, 120.0, 180.0):
        for lam in (0.4, 0.6, 0.8, 1.0, 1.2):
            n, lo, of, sn, up = agg(scale='M', lam=lam, deadline=D)
            print(f"   D {D:3.0f} s, lambda {lam:3.1f}: local {lo*100:5.1f} %, offload {of*100:5.1f} %, greedy {agg.greedy*100:5.1f} %")
