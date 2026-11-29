"""
safety_envelope.py - KEY RESULT: turn communication metrics into a safety requirement.

Question: for a given latency, what is the MINIMUM packet delivery ratio (PDR) the link must
deliver so that cooperative braking keeps the collision rate below a target?

With i.i.d. loss and 10 Hz repeats there is a closed form:
    m   = number of packets that can still arrive in time = floor((t_crit - latency)/0.1) + 1
    P(collision) = loss ** m      ->      loss_max = target ** (1/m)      ->      PDR_min = 1 - loss_max
where t_crit is the latest warning arrival that still avoids a crash (from safety.py).
The real NR-V2X link (channel + traffic) is then placed on top of this envelope.
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
import channel as ch
from vehicle import Params
from safety import SafetyModel, gap_cruising
from comms import SimpleLink, NRV2XDenseLink, TrafficParams, PERIOD

N = 5000
rng = np.random.default_rng(4)
p = Params()
sm = SafetyModel(p)
gap_fn = lambda t: gap_cruising(t, p)
t_crit = sm.max_tolerable_arrival()
print(f"Latest warning arrival that still avoids a collision: {t_crit*1000:.0f} ms\n")

def min_pdr(latency, target):
    """Minimum per-packet delivery ratio for collision probability <= target."""
    if latency > t_crit:
        return np.nan                      # even a perfect link is too late
    m = int(np.floor((t_crit - latency) / PERIOD)) + 1
    return 1.0 - target ** (1.0 / m)

# --- verify the closed form against Monte Carlo ---
lat_chk, loss_chk = 0.15, 0.6
m = int(np.floor((t_crit - lat_chk) / PERIOD)) + 1
mc = sm.evaluate(SimpleLink(lat_chk, loss_chk).first_arrival(N * 4, rng, gap_fn))["collision_rate"]
print(f"Check: latency {lat_chk*1000:.0f} ms, loss {loss_chk:.0%} -> formula {loss_chk**m:.3%} | Monte Carlo {mc:.3%}\n")

latencies = np.linspace(0, 0.52, 105)
targets = {0.05: "#7fb3e6", 0.01: "#8fd1a8", 0.001: "#c7a6e8"}
print("Minimum PDR required (target collision rate):")
for L in (0.01, 0.1, 0.25, 0.4, 0.5):
    print(f"  latency {L*1000:3.0f} ms: " + ", ".join(
        f"{min_pdr(L, t)*100:5.1f}% (<= {t:.1%})" for t in targets))

# --- real link operating points ---
scen = [("Light traffic, clear LOS", 50, 0), ("Dense traffic, clear LOS", 300, 0),
        ("Dense traffic, truck blockage (10 dB)", 300, 10), ("Dense traffic, heavy blockage (20 dB)", 300, 20)]
rows = []
print("\nReal NR-V2X link at the scenario gap:")
for name, rho, b in scen:
    L = NRV2XDenseLink(replace(ch.ChannelParams(), blockage_db=b), TrafficParams(density_per_km=rho))
    pdr = L.pdr(p.gap0, 20000, rng)
    coll = sm.evaluate(L.first_arrival(N, rng, gap_fn))["collision_rate"]
    need = min_pdr(0.011, 0.01)
    rows.append((name, pdr, coll, need))
    print(f"  {name:40s} PDR {pdr*100:5.1f}% | needed for <=1%: {need*100:4.1f}% | "
          f"collision rate {coll:6.2%}  ({'OK' if pdr >= need else 'NOT enough'})")

# --- plot ---
bg = "#fdfbf7"
fig, ax = plt.subplots(1, 2, figsize=(14, 5), facecolor=bg, gridspec_kw={"width_ratios": [1.15, 1]})
for a in ax: a.set_facecolor(bg); a.grid(alpha=.3)
for t, col in targets.items():
    y = np.array([min_pdr(L, t) for L in latencies]) * 100
    ax[0].plot(latencies * 1000, y, color=col, lw=2.5, label=f"collision rate <= {t:.1%}")
ax[0].fill_between(latencies * 1000, [min_pdr(L, 0.01) * 100 for L in latencies], 100,
                   color="#8fd1a8", alpha=.18)
mk = ["o", "s", "^", "D"]; mc_ = ["#8fd1a8", "#f9d97a", "#f6b6c4", "#e58a9d"]
for (name, pdr, coll, need), m_, c_ in zip(rows, mk, mc_):
    ax[0].scatter([11], [pdr * 100], marker=m_, s=90, color=c_, edgecolor="#555", zorder=5, label=name)
ax[0].set(title="Safety envelope: minimum PDR vs latency", xlabel="Warning latency [ms]",
          ylabel="Required packet delivery ratio [%]", ylim=(0, 100))
ax[0].legend(fontsize=8, loc="lower right")
labels = ["Sensor-only\n(baseline)", "Ideal V2V"] + [r[0].replace(", ", "\n").replace(" (", "\n(") for r in rows]
vals = [100, 0] + [r[2] * 100 for r in rows]
cols = ["#f6b6c4", "#8fd1a8"] + mc_
ax[1].bar(range(len(vals)), vals, color=cols, edgecolor="#777")
ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels(labels, fontsize=7)
for i, v in enumerate(vals): ax[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
ax[1].set(title="Collision rate by scenario", ylabel="Collision rate [%]", ylim=(0, 115))
plt.tight_layout(); plt.savefig("safety_envelope.png", dpi=150)
print("\nSaved safety_envelope.png")