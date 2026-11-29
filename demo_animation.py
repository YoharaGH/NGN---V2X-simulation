"""
demo_animation.py - interactive demo for the evaluation day.

Two roads run side by side: sensor-only driving (left) and cooperative V2V driving (right).
Car A brakes at t = 0; Car B reacts. Use the sliders to set the warning latency and packet-loss
probability, then press "Run" (each press draws a new random packet-loss outcome).

  python demo_animation.py                      -> opens the interactive window
  python demo_animation.py --save demo.gif      -> renders a GIF (no window needed)
  python demo_animation.py --save demo.gif --latency 0.3 --loss 0.5
"""
import argparse
import numpy as np
import matplotlib
from vehicle import Params, run_scenario
from comms import SimpleLink
from safety import gap_cruising

CAR_LEN = 4.5
BG, ROAD = "#fdfbf7", "#e9e4da"
BLUE, PINK, GREEN, YELLOW = "#7fb3e6", "#f08fa8", "#8fd1a8", "#f9d97a"


def build_series(p, arrival, cooperative, stride=40):
    """Run the time-stepped simulation and return positions every `stride` ms."""
    res, s = run_scenario(p, cooperative=cooperative, v2v_arrival_time=arrival)
    t = np.array(s["t"]); gap = np.array(s["gap"]); vA = np.array(s["vA"]); vB = np.array(s["vB"])
    xB = np.concatenate([[0], np.cumsum(vB[:-1] * p.dt)])
    xA = xB + gap
    idx = np.arange(0, len(t), stride)
    if idx[-1] != len(t) - 1:
        idx = np.append(idx, len(t) - 1)
    brakingA = np.append(np.diff(vA) < -1e-9, False)
    brakingB = np.append(np.diff(vB) < -1e-9, False)
    return dict(t=t[idx], xA=xA[idx], xB=xB[idx], gap=gap[idx], vA=vA[idx], vB=vB[idx],
                bA=brakingA[idx], bB=brakingB[idx], collision=res["collision"],
                min_gap=res["min_gap_m"], arrival=arrival if cooperative else None)


def sample_arrival(p, latency, loss, rng):
    gap_fn = lambda t: gap_cruising(t, p)
    return float(SimpleLink(latency, loss).first_arrival(1, rng, gap_fn)[0])


def draw_panel(ax, s, k, title):
    from matplotlib.patches import Rectangle
    ax.clear(); ax.set_facecolor(ROAD)
    k = min(k, len(s["t"]) - 1)
    xA, xB = s["xA"][k], s["xB"][k]
    ax.set_xlim(xB - 20, xB + 75); ax.set_ylim(-3, 5)
    ax.add_patch(Rectangle((xB - 20, -1.2), 95, 3.6, color="#cfc9bd", zorder=0))
    ax.add_patch(Rectangle((xB - CAR_LEN, 0), CAR_LEN, 1.8, color=BLUE, zorder=3))      # Car B
    ax.add_patch(Rectangle((xA, 0), CAR_LEN, 1.8, color=PINK, zorder=3))               # Car A
    if s["bB"][k]: ax.add_patch(Rectangle((xB - CAR_LEN, 0.2), 0.5, 1.4, color="#e0455f", zorder=4))
    if s["bA"][k]: ax.add_patch(Rectangle((xA + CAR_LEN - 0.5, 0.2), 0.5, 1.4, color="#e0455f", zorder=4))
    ax.text(xB - CAR_LEN / 2, 2.2, "B", ha="center", fontsize=11, weight="bold")
    ax.text(xA + CAR_LEN / 2, 2.2, "A", ha="center", fontsize=11, weight="bold")
    warned = s["arrival"] is not None and s["t"][k] >= s["arrival"]
    if s["arrival"] is not None and np.isfinite(s["arrival"]):
        ax.text(xB + 35, 3.8, ("V2V warning RECEIVED" if warned else "waiting for V2V warning..."),
                ha="center", color=("#2f8f5b" if warned else "#777"), fontsize=9)
    elif s["arrival"] is None and "Sensor" not in title:
        ax.text(xB + 35, 3.8, "V2V warning LOST", ha="center", color="#c0392b", fontsize=9)
    ax.text(xB - 19, -2.6, f"t = {s['t'][k]:.2f} s   gap = {max(s['gap'][k], 0):.1f} m   "
            f"v_B = {s['vB'][k]*3.6:.0f} km/h", fontsize=8)
    if k == len(s["t"]) - 1:
        if s["collision"]:
            ax.text(xB + 35, 1.0, "COLLISION", ha="center", color="#c0392b", fontsize=16, weight="bold", zorder=6)
        else:
            ax.text(xB + 35, 1.0, f"SAFE  (min gap {s['min_gap']:.1f} m)", ha="center",
                    color="#2f8f5b", fontsize=13, weight="bold", zorder=6)
    ax.set_title(title, fontsize=11); ax.set_yticks([]); ax.set_xlabel("Position along road [m]")


def prepare(p, latency, loss, rng):
    arrival = sample_arrival(p, latency, loss, rng)
    ind = build_series(p, None, cooperative=False)
    coop = build_series(p, arrival, cooperative=True)
    return ind, coop, arrival


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="save a GIF instead of opening a window")
    ap.add_argument("--latency", type=float, default=0.02, help="warning latency [s]")
    ap.add_argument("--loss", type=float, default=0.0, help="packet loss probability 0-1")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.widgets import Slider, Button

    p, rng = Params(), np.random.default_rng(a.seed)
    state = {}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=BG)
    plt.subplots_adjust(bottom=0.27, top=0.84, wspace=0.12)

    def reset(latency, loss):
        ind, coop, arrival = prepare(p, latency, loss, rng)
        n = max(len(ind["t"]), len(coop["t"])) + 25      # hold the final frame briefly
        state.update(ind=ind, coop=coop, n=n)
        fig.suptitle(f"Emergency braking at {p.v0*3.6:.0f} km/h, gap {p.gap0:.0f} m  |  "
                     f"latency {latency*1000:.0f} ms, loss {loss:.0%}", fontsize=12)

    def frame(k):
        draw_panel(axL, state["ind"], k, "Sensor-only driving (no V2V)")
        draw_panel(axR, state["coop"], k, "Cooperative driving (V2V warning)")

    reset(a.latency, a.loss)
    anim = FuncAnimation(fig, frame, frames=lambda: iter(range(state["n"])), interval=40,
                         repeat=False, cache_frame_data=False)

    if a.save:
        anim.save(a.save, writer=PillowWriter(fps=25), dpi=80)
        print(f"Saved {a.save}")
        return

    sl_lat = Slider(fig.add_axes([0.15, 0.13, 0.55, 0.03]), "Latency [ms]", 0, 600, valinit=a.latency * 1000, color=BLUE)
    sl_loss = Slider(fig.add_axes([0.15, 0.07, 0.55, 0.03]), "Packet loss [%]", 0, 100, valinit=a.loss * 100, color=PINK)
    btn = Button(fig.add_axes([0.78, 0.07, 0.12, 0.09]), "Run", color=GREEN)

    def run(_):
        nonlocal anim
        anim.event_source.stop()
        reset(sl_lat.val / 1000, sl_loss.val / 100)
        anim = FuncAnimation(fig, frame, frames=lambda: iter(range(state["n"])), interval=40,
                             repeat=False, cache_frame_data=False)
        fig.canvas.draw_idle()
    btn.on_clicked(run)
    plt.show()


if __name__ == "__main__":
    main()