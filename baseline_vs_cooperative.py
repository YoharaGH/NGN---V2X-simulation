"""baseline_vs_cooperative.py - sensor-only braking vs cooperative braking over an ideal link."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vehicle import Params, run_scenario

p = Params()
res_ind, ser_ind = run_scenario(p, cooperative=False)
res_coop, ser_coop = run_scenario(p, cooperative=True)

print(f"Scenario: v0={p.v0} m/s, gap0={p.gap0} m, A decel={p.a_decel_A}, B decel={p.a_decel_B}\n")
for r in (res_ind, res_coop):
    print(f"{r['mode']:12s} | collision: {str(r['collision']):5s} | "
          f"min gap: {r['min_gap_m']:6.2f} m | B brake command at: {r['brake_command_s']} s")

# ---- plots (light pastel palette) ----
PASTEL_BLUE, PASTEL_PINK, PASTEL_GREEN = "#7fb3e6", "#f08fa8", "#8fd1a8"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="#fdfbf7")
for ax in axes:
    ax.set_facecolor("#fdfbf7"); ax.grid(alpha=0.3)

axes[0].plot(ser_ind["t"], ser_ind["gap"], color=PASTEL_PINK, lw=2.5, label="Independent (sensor only)")
axes[0].plot(ser_coop["t"], ser_coop["gap"], color=PASTEL_GREEN, lw=2.5, label="Cooperative (V2V)")
axes[0].axhline(0, color="gray", ls="--", lw=1)
axes[0].set(title="Gap between cars", xlabel="Time [s]", ylabel="Gap [m]")
axes[0].legend()

axes[1].plot(ser_ind["t"], ser_ind["vA"], color=PASTEL_BLUE, lw=2.5, label="Car A speed")
axes[1].plot(ser_ind["t"], ser_ind["vB"], color=PASTEL_PINK, lw=2.5, label="Car B (independent)")
axes[1].plot(ser_coop["t"], ser_coop["vB"], color=PASTEL_GREEN, lw=2.5, label="Car B (cooperative)")
axes[1].set(title="Speeds", xlabel="Time [s]", ylabel="Speed [m/s]")
axes[1].legend()

plt.tight_layout()
plt.savefig("baseline_vs_cooperative.png", dpi=150)
print("\nSaved plot: baseline_vs_cooperative.png")