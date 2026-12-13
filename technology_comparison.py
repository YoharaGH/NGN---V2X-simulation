"""
technology_comparison.py - illustrative comparison: 802.11p (DSRC), NR-V2X sidelink, VLC and an
NR-V2X + VLC hybrid, for clear line of sight and for a truck blocking the path.

IMPORTANT: abstracted, parameter-driven models (see technologies.py). The ordering of the
technologies depends on the assumed parameters - treat the results as illustrative.
Known asymmetries you must be ready to explain:
  * The DSRC collapse at high density comes from the assumed CBR -> MAC-loss curve.
  * NR-V2X looks robust partly because of the assumed 70% sensing efficiency.
  * The DSRC model has no interference term, so its PDR-vs-distance curve is optimistic, while
    the NR-V2X curve includes interference from other vehicles.
What the comparison does show is the MECHANISM: carrier-sense contention saturates as the
channel fills, scheduled/sensed resource allocation degrades more gracefully, and VLC only helps
when there is line of sight at short range.
"""
import csv
from pathlib import Path
from dataclasses import replace
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import channel as ch
from vehicle import Params
from safety import SafetyModel, gap_cruising
from comms import NRV2XDenseLink, TrafficParams
from technologies import DSRCLink, VLCLink, VLCParams, CombinedLink

N = 3000
rng = np.random.default_rng(6)
p = Params()
sm = SafetyModel(p)
gap_fn = lambda t: gap_cruising(t, p)
d0 = p.gap0
base = ch.ChannelParams()
SENSING = 0.7        # NR-V2X Mode 2 with sensing: assumed 70% of resource clashes avoided
densities = np.array([10, 25, 50, 100, 150, 200, 300, 400, 600])


def make_links(density, radio_block_db, vlc_los):
    cp = replace(base, blockage_db=radio_block_db)
    tr = TrafficParams(density_per_km=density, sensing_efficiency=SENSING)
    nr = NRV2XDenseLink(cp, tr)
    vlc = VLCLink(replace(VLCParams(), p_los=vlc_los))
    return {"802.11p (DSRC)": DSRCLink(density, cp), "NR-V2X sidelink": nr,
            "VLC only": vlc, "Hybrid NR-V2X + VLC": CombinedLink(nr, vlc)}


scenarios = {"Clear line of sight": (0.0, 0.9), "Truck in the way": (10.0, 0.05)}
rows, coll = [], {s: {} for s in scenarios}
for s, (blk, los) in scenarios.items():
    for rho in densities:
        for name, link in make_links(rho, blk, los).items():
            r = sm.evaluate(link.first_arrival(N, rng, gap_fn))
            pdr = link.pdr(d0, 8000, rng)
            coll[s].setdefault(name, []).append(r["collision_rate"] * 100)
            rows.append([s, int(rho), name, round(pdr * 100, 1), round(r["collision_rate"] * 100, 1),
                         round(r["mean_min_gap"], 2), round(r["mean_reaction_delay"], 3)])

Path("results").mkdir(exist_ok=True)
with open("results/technology_comparison.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "density_veh_per_km", "technology", "pdr_at_gap_pct",
                "collision_rate_pct", "mean_min_gap_m", "mean_reaction_delay_s"])
    w.writerows(rows)

print(f"Collision rate [%] at the {d0:.0f} m scenario gap (sensor-only baseline = 100%):")
for s in scenarios:
    print(f"\n{s}:")
    names = list(coll[s])
    print("density |" + "|".join(n[:19].rjust(20) for n in names))
    for i, rho in enumerate(densities):
        print(f"{rho:7d} |" + "|".join(f"{coll[s][n][i]:20.1f}" for n in names))
print("\nDSRC channel busy ratio by density: " + ", ".join(
    f"{int(r)} veh/km -> {DSRCLink(r).cbr():.2f}" for r in (50, 150, 300, 600)))
print("Saved results/technology_comparison.csv")
print("NOTE: illustrative, assumption-driven comparison - see the docstring for known asymmetries.")

# ---- plots ----
bg = "#fdfbf7"
cols = {"802.11p (DSRC)": "#f6b6c4", "NR-V2X sidelink": "#7fb3e6",
        "VLC only": "#f9d97a", "Hybrid NR-V2X + VLC": "#8fd1a8"}
fig, ax = plt.subplots(2, 2, figsize=(13, 9), facecolor=bg)
for a in ax.ravel(): a.set_facecolor(bg); a.grid(alpha=.3)
dist = np.arange(5, 601, 5)
links100 = make_links(100, 0.0, 0.9)
for name, link in links100.items():
    ax[0, 0].plot(dist, [link.pdr(d, 3000, rng) * 100 for d in dist], color=cols[name], lw=2.5, label=name)
ax[0, 0].axvline(d0, color="gray", ls="--", lw=1)
ax[0, 0].set(title="PDR vs distance (100 veh/km, clear LOS)", xlabel="Distance [m]", ylabel="PDR [%]",
             xlim=(0, 600)); ax[0, 0].legend(fontsize=8)
lat = {n: [] for n in ("802.11p (DSRC)", "NR-V2X sidelink", "VLC only")}
for rho in densities:
    for n in lat:
        lat[n].append(np.mean(make_links(rho, 0.0, 0.9)[n].latency_samples(20000, rng)) * 1000)
for n, v in lat.items(): ax[0, 1].plot(densities, v, color=cols[n], lw=2.5, marker="o", label=n)
ax[0, 1].set(title="Mean delivery delay vs traffic density", xlabel="Density [vehicles/km]", ylabel="Delay [ms]")
ax[0, 1].legend(fontsize=8)
for a, s in zip((ax[1, 0], ax[1, 1]), scenarios):
    for n, v in coll[s].items(): a.plot(densities, v, color=cols[n], lw=2.5, marker="o", label=n)
    a.axhline(100, color="gray", ls="--", lw=1)
    a.set(title=f"Collision rate vs density - {s.lower()}", xlabel="Density [vehicles/km]",
          ylabel="Collision rate [%]")
    a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("technology_comparison.png", dpi=150)
print("Saved technology_comparison.png")