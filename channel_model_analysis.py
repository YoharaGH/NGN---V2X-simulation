"""channel_model_analysis.py - 5.9 GHz channel model: replace the fixed loss probability with a 5.9 GHz channel model."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
import channel as ch
from vehicle import Params
from safety import SafetyModel, gap_cruising
from comms import NRV2XLink, SimpleLink

N = 5000
rng = np.random.default_rng(2)
p = Params()
sm = SafetyModel(p)
gap_fn = lambda t: gap_cruising(t, p)
base = ch.ChannelParams()

# --- link budget at the scenario distance ---
d0 = p.gap0
snr0 = ch.sinr_db(d0, base, 0.0, 1.0)
print(f"Noise floor: {ch.noise_dbm(base):.1f} dBm | mean SINR at {d0:.0f} m: {snr0:.1f} dB "
      f"(threshold {base.sinr_threshold_db} dB) -> link margin ~{snr0 - base.sinr_threshold_db:.0f} dB")

# --- Fig 1: PDR vs distance for several blockage levels ---
dist = np.arange(10, 1501, 10)
pdr = {b: ch.pdr_vs_distance(dist, replace(base, blockage_db=b), rng) for b in (0, 15, 30)}
for b, v in pdr.items():
    r = dist[np.argmax(v < 0.9)] if (v < 0.9).any() else dist[-1]
    print(f"Blockage {b:2d} dB: PDR drops below 90% at ~{r} m")

# --- Fig 2: safety vs interference level (placeholder for Step 5's real interferers) ---
interf = np.arange(-100, -29, 2.5)
res = {}
for b in (0, 20, 40):
    coll, gap = [], []
    for I in interf:
        link = NRV2XLink(replace(base, blockage_db=b, interference_dbm=I))
        r = sm.evaluate(link.first_arrival(N, rng, gap_fn))
        coll.append(r["collision_rate"] * 100); gap.append(r["mean_min_gap"])
    res[b] = (np.array(coll), np.array(gap))
    tip = interf[np.argmax(np.array(coll) > 5)] if (np.array(coll) > 5).any() else None
    print(f"Blockage {b:2d} dB: collision rate exceeds 5% once interference > "
          f"{tip if tip is not None else 'n/a'} dBm")

ideal = sm.evaluate(SimpleLink(0.0, 0.0).first_arrival(N, rng, gap_fn))
print(f"\nIdeal link: {ideal['collision_rate']:.0%} collisions | sensor-only baseline: 100%")

# --- plots (light pastel) ---
bg = "#fdfbf7"
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=bg)
for a in ax: a.set_facecolor(bg); a.grid(alpha=.3)
cols = {0: "#8fd1a8", 15: "#7fb3e6", 30: "#f6b6c4"}
for b, v in pdr.items():
    ax[0].plot(dist, v * 100, color=cols[b], lw=2.5, label=f"blockage {b} dB")
ax[0].axvline(d0, color="gray", ls="--", lw=1, label=f"scenario gap ({d0:.0f} m)")
ax[0].set(title="Packet delivery ratio vs distance", xlabel="Distance [m]", ylabel="PDR [%]")
ax[0].legend()
cc = {0: "#8fd1a8", 20: "#7fb3e6", 40: "#f6b6c4"}
for b, (coll, gap) in res.items():
    ax[1].plot(interf, coll, color=cc[b], lw=2.5, label=f"blockage {b} dB")
    ax[2].plot(interf, gap, color=cc[b], lw=2.5, label=f"blockage {b} dB")
ax[1].axhline(100, color="gray", ls="--", lw=1, label="sensor-only baseline")
ax[1].set(title="Collision rate vs interference", xlabel="Interference power [dBm]", ylabel="Collision rate [%]")
ax[2].set(title="Mean minimum gap vs interference", xlabel="Interference power [dBm]", ylabel="Gap [m]")
ax[1].legend(); ax[2].legend()
plt.tight_layout(); plt.savefig("channel_model_results.png", dpi=150)
print("Saved channel_model_results.png")