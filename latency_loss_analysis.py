"""latency_loss_analysis.py - Latency and packet-loss tolerance: how much latency and packet loss can cooperative braking tolerate?"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from vehicle import Params, run_scenario
from safety import SafetyModel, gap_cruising
from comms import SimpleLink

N = 5000
rng = np.random.default_rng(1)
p = Params()
sm = SafetyModel(p)
gap_fn = lambda t: gap_cruising(t, p)

# ---- cross-check against the time-stepped simulator (Steps 1-2) ----
ref = run_scenario(p, cooperative=True, v2v_arrival_time=0.0)[0]
fast = sm.min_gap(np.array([p.v2v_processing_delay + p.actuation_delay]))[0]
print(f"Validation: time-stepped min gap {ref['min_gap_m']} m | fast model {fast:.2f} m")
print(f"Sensor-only brake starts at {sm.t_sensor_brake:.2f} s  (baseline collision)")
print(f"Latest warning arrival that still avoids a collision: "
      f"{sm.max_tolerable_arrival()*1000:.0f} ms after Car A starts braking\n")

latencies = np.arange(0, 0.61, 0.05)
losses = np.arange(0, 0.91, 0.1)
coll = np.zeros((len(losses), len(latencies)))
gapm = np.zeros_like(coll)
for i, L in enumerate(losses):
    for j, lat in enumerate(latencies):
        arr = SimpleLink(lat, L).first_arrival(N, rng, gap_fn)
        r = sm.evaluate(arr)
        coll[i, j], gapm[i, j] = r["collision_rate"], r["mean_min_gap"]

print("Collision rate at 20 ms latency vs packet loss:")
for L in (0, 0.2, 0.4, 0.6, 0.8, 0.9):
    arr = SimpleLink(0.02, L).first_arrival(N, rng, gap_fn)
    print(f"  loss {L:.0%}: {sm.evaluate(arr)['collision_rate']:.1%}")

# ---- plots (light pastel) ----
bg = "#fdfbf7"
cmap = LinearSegmentedColormap.from_list("pastel", ["#bfe8cf", "#fff3c4", "#f6b6c4"])
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=bg)
for a in ax: a.set_facecolor(bg)
cols = ["#8fd1a8", "#7fb3e6", "#c7a6e8", "#f6b6c4"]
for c, L in zip(cols, (0.0, 0.3, 0.6, 0.9)):
    i = int(round(L * 10))
    ax[0].plot(latencies * 1000, coll[i] * 100, color=c, lw=2.5, label=f"loss {L:.0%}")
ax[0].axhline(100, color="gray", ls="--", lw=1, label="sensor-only baseline")
ax[0].set(title="Collision rate vs latency", xlabel="Latency [ms]", ylabel="Collision rate [%]")
ax[0].legend(); ax[0].grid(alpha=.3)
for k, (data, title, lab) in enumerate([(coll * 100, "Collision rate [%]", "%"),
                                        (gapm, "Mean minimum gap [m]", "m")], start=1):
    im = ax[k].imshow(data, origin="lower", aspect="auto", cmap=cmap if k == 1 else cmap.reversed(),
                      extent=[-25, 625, -5, 95])
    ax[k].set(title=title, xlabel="Latency [ms]", ylabel="Packet loss [%]")
    fig.colorbar(im, ax=ax[k], label=lab)
plt.tight_layout(); plt.savefig("latency_loss_results.png", dpi=150)
print("\nSaved latency_loss_results.png")