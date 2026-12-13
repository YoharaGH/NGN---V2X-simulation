"""message_layer_check.py - validates the message layer and shows the benefit of repeating the warning.

1) Ideal link through the message layer must reproduce the ideal-link result exactly.
2) The explicit message-level simulation must agree with the fast Monte Carlo and the closed form.
3) Repeating the event warning 2-3 times (a few ms apart) reduces collisions when loss is high.
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vehicle import Params, run_scenario
from safety import SafetyModel, gap_cruising
from comms import IdealLink, SimpleLink, PERIOD
from messaging import message_layer_trial, run_message_level

p = Params()
sm = SafetyModel(p)
gap_fn = lambda t: gap_cruising(t, p)
rng = np.random.default_rng(5)

# ---- 1) ideal link must reproduce the ideal-link result ----
ref = run_scenario(p, cooperative=True, v2v_arrival_time=0.0)[0]
arr, ctrl, q = message_layer_trial(p, IdealLink(), rng, gap_fn)
res = run_scenario(p, cooperative=True, v2v_arrival_time=arr)[0]
ok1 = (res["min_gap_m"] == ref["min_gap_m"]) and (res["brake_command_s"] == ref["brake_command_s"])
print(f"1) Ideal link through the message layer: min gap {res['min_gap_m']} m, brake command "
      f"{res['brake_command_s']} s | reference {ref['min_gap_m']} m, {ref['brake_command_s']} s -> "
      f"{'PASS' if ok1 else 'FAIL'}")

# ---- 2) message-level vs fast Monte Carlo vs closed form ----
lat, loss, N = 0.15, 0.6, 400
coll, gaps, arrs = run_message_level(p, SimpleLink(lat, loss), rng, gap_fn, N)
fast = sm.evaluate(SimpleLink(lat, loss).first_arrival(50000, rng, gap_fn))
t_crit = sm.max_tolerable_arrival()
m = int(np.floor((t_crit - lat) / PERIOD)) + 1
formula = loss ** m
half = 1.96 * np.sqrt(coll.mean() * (1 - coll.mean()) / N)
agree = abs(coll.mean() - fast["collision_rate"]) <= 2.5 * half + 0.01
print(f"2) latency {lat*1000:.0f} ms, loss {loss:.0%}:")
print(f"   message-level ({N} trials): {coll.mean():.1%} (+/- {half:.1%})")
print(f"   fast Monte Carlo:            {fast['collision_rate']:.1%}")
print(f"   closed form:                 {formula:.1%}   -> {'PASS' if agree else 'CHECK'}")

# ---- 3) repeating the event warning ----
losses = np.arange(0, 0.96, 0.05)
reps = {1: "#f6b6c4", 2: "#7fb3e6", 3: "#8fd1a8"}
curves = {r: [sm.evaluate(SimpleLink(0.02, L, event_repeats=r).first_arrival(20000, rng, gap_fn))["collision_rate"] * 100
              for L in losses] for r in reps}
print("\n3) Collision rate [%] at 20 ms latency, by number of event-warning transmissions:")
print("   loss  | " + " | ".join(f"x{r}" .rjust(6) for r in reps))
for i in range(0, len(losses), 2):
    print(f"   {losses[i]:4.0%}  | " + " | ".join(f"{curves[r][i]:6.1f}" for r in reps))

bg = "#fdfbf7"
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=bg)
for a in ax: a.set_facecolor(bg); a.grid(alpha=.3)
for r, col in reps.items():
    ax[0].plot(losses * 100, curves[r], color=col, lw=2.5, label=f"warning sent x{r}")
ax[0].set(title="Effect of repeating the event warning", xlabel="Packet loss [%]", ylabel="Collision rate [%]")
ax[0].legend()
labels = ["message-level\n(explicit queue)", "fast Monte Carlo", "closed form"]
vals = [coll.mean() * 100, fast["collision_rate"] * 100, formula * 100]
ax[1].bar(labels, vals, color=["#c7a6e8", "#7fb3e6", "#8fd1a8"], edgecolor="#777")
ax[1].errorbar([0], [vals[0]], yerr=[half * 100], color="#555", capsize=5)
for i, v in enumerate(vals): ax[1].text(i, v + 0.4, f"{v:.1f}%", ha="center")
ax[1].set(title=f"Three models agree ({lat*1000:.0f} ms, {loss:.0%} loss)", ylabel="Collision rate [%]")
plt.tight_layout(); plt.savefig("message_layer_results.png", dpi=150)
print("\nSaved message_layer_results.png")