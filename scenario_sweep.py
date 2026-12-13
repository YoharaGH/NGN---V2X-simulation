"""scenario_sweep.py - robustness across initial gap and speed, plus the full metric set.

Compares independent braking, cooperative braking over an ideal link, and cooperative braking
over NR-V2X (100 veh/km; clear line of sight and with a 10 dB blockage) for several speeds.

BASELINE SENSITIVITY: with the default 1.5 s time-to-collision trigger the sensor-only car is too
late to stop even for a stationary obstacle (it needs about 1.7-2.5 s at 60-100 km/h), so it
collides at every gap. The extra curve "Independent (earlier sensor, TTC 2.5 s)" shows a fairer
baseline - always report V2V benefit against a baseline you can defend.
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

N = 3000
rng = np.random.default_rng(8)
base_p = Params()
base_c = ch.ChannelParams()
speeds_kmh = (60, 90, 100)
gaps = np.arange(10, 61, 5)
traffic = TrafficParams(density_per_km=100, sensing_efficiency=0.7)

ALT = "Independent (earlier sensor, TTC 2.5 s)"
curves = {s: {"Independent (sensor only)": [], ALT: [], "Cooperative, ideal link": [],
              "Cooperative, NR-V2X (clear LOS)": [], "Cooperative, NR-V2X (10 dB blockage)": []}
          for s in speeds_kmh}
rows = []
for s in speeds_kmh:
    for g in gaps:
        p = replace(base_p, v0=s / 3.6, gap0=float(g))
        sm = SafetyModel(p)
        sm_alt = SafetyModel(replace(p, ttc_threshold=2.5))
        gap_fn = lambda t, p=p: gap_cruising(t, p)
        cases = {
            "Independent (sensor only)": np.full(N, np.inf),
            ALT: np.full(N, np.inf),
            "Cooperative, ideal link": np.zeros(N),
            "Cooperative, NR-V2X (clear LOS)":
                NRV2XDenseLink(base_c, traffic).first_arrival(N, rng, gap_fn),
            "Cooperative, NR-V2X (10 dB blockage)":
                NRV2XDenseLink(replace(base_c, blockage_db=10.0), traffic).first_arrival(N, rng, gap_fn)}
        for name, arr in cases.items():
            r = (sm_alt if name == ALT else sm).evaluate(arr)
            curves[s][name].append(r["collision_rate"] * 100)
            rows.append([s, g, name, round(r["collision_rate"] * 100, 1), round(r["mean_min_gap"], 2),
                         round(r["mean_reaction_delay"], 3), round(r["mean_min_ttc"], 2)])

Path("results").mkdir(exist_ok=True)
with open("results/scenario_sweep.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["speed_kmh", "gap_m", "case", "collision_rate_pct", "mean_min_gap_m",
                "mean_reaction_delay_s", "mean_min_ttc_s"])
    w.writerows(rows)

# --- full metric table for the default scenario ---
p = base_p
sm = SafetyModel(p)
gap_fn = lambda t: gap_cruising(t, p)
print(f"Full metric set at the default scenario ({p.v0*3.6:.0f} km/h, gap {p.gap0:.0f} m):")
print(f"{'case':40s} | collisions | min gap | reaction delay | min TTC")
for name, arr in {"Independent (sensor only)": np.full(N, np.inf),
                  "Cooperative, ideal link": np.zeros(N),
                  "Cooperative, NR-V2X (clear LOS)": NRV2XDenseLink(base_c, traffic).first_arrival(N, rng, gap_fn),
                  "Cooperative, NR-V2X (10 dB blockage)":
                      NRV2XDenseLink(replace(base_c, blockage_db=10.0), traffic).first_arrival(N, rng, gap_fn)}.items():
    r = sm.evaluate(arr)
    print(f"{name:40s} | {r['collision_rate']:9.1%} | {r['mean_min_gap']:5.1f} m | "
          f"{r['mean_reaction_delay']*1000:9.0f} ms   | {r['mean_min_ttc']:4.2f} s")

print("\nShortest initial gap with 0% collisions for each case (resolution 5 m):")
for s in speeds_kmh:
    out = []
    for name, v in curves[s].items():
        ok = [g for g, c in zip(gaps, v) if c < 1.0]
        short = {"Independent (sensor only)": "sensor only", ALT: "earlier sensor"}.get(
            name, name.split(',')[-1].strip())
        out.append(f"{short}: "
                   f"{('>=' + str(min(ok)) + ' m') if ok else 'none <= 60 m'}")
    print(f"  {s:3d} km/h -> " + " | ".join(out))
print("Saved results/scenario_sweep.csv")

bg = "#fdfbf7"
cols = ["#f6b6c4", "#f9d97a", "#8fd1a8", "#7fb3e6", "#c7a6e8"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=bg, sharey=True)
for a, s in zip(ax, speeds_kmh):
    a.set_facecolor(bg); a.grid(alpha=.3)
    for (name, v), c in zip(curves[s].items(), cols):
        a.plot(gaps, v, color=c, lw=2.5, marker="o", ms=4, label=name)
    a.set(title=f"{s} km/h", xlabel="Initial gap [m]")
ax[0].set_ylabel("Collision rate [%]"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("scenario_sweep.png", dpi=150)
print("Saved scenario_sweep.png")