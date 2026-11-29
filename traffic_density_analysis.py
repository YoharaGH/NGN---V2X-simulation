"""traffic_density_analysis.py - how traffic density (interference) degrades the link and safety."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
import channel as ch
from vehicle import Params
from safety import SafetyModel, gap_cruising
from comms import NRV2XDenseLink, TrafficParams

N = 3000
rng = np.random.default_rng(3)
p = Params()
sm = SafetyModel(p)
gap_fn = lambda t: gap_cruising(t, p)
base = ch.ChannelParams()
d0 = p.gap0

def link(density, blockage=0.0, pool=100):
    return NRV2XDenseLink(replace(base, blockage_db=blockage),
                          TrafficParams(density_per_km=density, resource_pool=pool))

# --- 1) PDR vs distance for three traffic densities (no blockage) ---
dist = np.arange(10, 601, 10)
densities_fig1 = (20, 100, 300)
pdr_dist = {rho: np.array([link(rho).pdr(d, 4000, rng) for d in dist]) for rho in densities_fig1}

# --- 2/3) PDR at the scenario gap, and safety, vs density for three blockage levels ---
densities = np.array([10, 25, 50, 100, 150, 200, 300, 400, 600])
blockages = (0, 10, 20)
pdr_den = {b: [] for b in blockages}; coll = {b: [] for b in blockages}; gap = {b: [] for b in blockages}
for b in blockages:
    for rho in densities:
        L = link(rho, b)
        pdr_den[b].append(L.pdr(d0, 6000, rng) * 100)
        r = sm.evaluate(L.first_arrival(N, rng, gap_fn))
        coll[b].append(r["collision_rate"] * 100); gap[b].append(r["mean_min_gap"])

print(f"Per-packet delivery ratio at the {d0:.0f} m scenario gap:")
print("density [veh/km] | " + " | ".join(f"blockage {b:2d} dB" for b in blockages))
for i, rho in enumerate(densities):
    print(f"{rho:16d} | " + " | ".join(f"{pdr_den[b][i]:11.1f} %" for b in blockages))
print("\nCooperative-braking collision rate (sensor-only baseline = 100%):")
for i, rho in enumerate(densities):
    print(f"{rho:16d} | " + " | ".join(f"{coll[b][i]:11.1f} %" for b in blockages))

bg = "#fdfbf7"
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=bg)
for a in ax: a.set_facecolor(bg); a.grid(alpha=.3)
c1 = {20: "#8fd1a8", 100: "#7fb3e6", 300: "#f6b6c4"}
for rho, v in pdr_dist.items():
    ax[0].plot(dist, v * 100, color=c1[rho], lw=2.5, label=f"{rho} veh/km")
ax[0].axvline(d0, color="gray", ls="--", lw=1, label=f"scenario gap ({d0:.0f} m)")
ax[0].set(title="PDR vs distance (no blockage)", xlabel="Distance [m]", ylabel="PDR [%]"); ax[0].legend()
c2 = {0: "#8fd1a8", 10: "#7fb3e6", 20: "#f6b6c4"}
for b in blockages:
    ax[1].plot(densities, pdr_den[b], color=c2[b], lw=2.5, marker="o", label=f"blockage {b} dB")
    ax[2].plot(densities, coll[b], color=c2[b], lw=2.5, marker="o", label=f"blockage {b} dB")
ax[1].set(title=f"PDR at {d0:.0f} m vs traffic density", xlabel="Density [vehicles/km]", ylabel="PDR [%]")
ax[2].set(title="Collision rate vs traffic density", xlabel="Density [vehicles/km]", ylabel="Collision rate [%]")
ax[2].axhline(100, color="gray", ls="--", lw=1, label="sensor-only baseline")
ax[1].legend(); ax[2].legend()
plt.tight_layout(); plt.savefig("traffic_density_results.png", dpi=150)
print("\nSaved traffic_density_results.png")