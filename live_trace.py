"""
live_trace.py - run ONE braking event with the project's real code and record everything that happens.

This is the bridge between the Python simulation and the 3D viewer / console. It does not contain a
second copy of the model: it calls
    vehicle.run_scenario        (kinematics + Car B decision logic)
    messaging.message_layer_trial (Car A's 10 Hz messages, delivery queue, link-health timeout)
    comms.* / technologies.*    (the V2V link: simple, NR-V2X channel, traffic density, 802.11p, VLC, hybrid)
and collects what they report through their `observer` hooks.

Use it three ways:
    python live_trace.py                          # run once, print a live, paced console log
    python live_trace.py --link dense --density 150 --seed 4 --pace 0.5
    python live_server.py                         # browser 3D viewer driven by run_trace() (see that file)
"""
import argparse
import json
import sys
import time

import numpy as np

import channel as ch
from comms import NRV2XDenseLink, NRV2XLink, SimpleLink, TrafficParams
from messaging import message_layer_trial
from safety import gap_cruising
from technologies import CombinedLink, DSRCLink, VLCLink, VLCParams
from vehicle import Params, run_scenario

LINKS = {
    "simple":  "Simple link (fixed latency + random loss)",
    "channel": "NR-V2X sidelink (5.9 GHz channel)",
    "dense":   "NR-V2X + traffic density (interference)",
    "dsrc":    "IEEE 802.11p / DSRC",
    "vlc":     "VLC (visible light) only",
    "hybrid":  "Hybrid NR-V2X + VLC",
}

DEFAULT_CFG = dict(
    v0_kmh=90, gap0=25, aDecelA=8, aDecelB=7,
    ttcThreshold=1.5, sensorDelayMs=300, v2vProcMs=50, actuationMs=200,
    timeoutMs=300, repeats=1, repeatSpacingMs=5, seed=10,
    link="channel",
    latencyMs=20, lossPct=0,                                   # simple link
    blockageDb=12, interfDbm=-70, extraDelayMs=0,              # NR-V2X channel (interfDbm <= -100 = off)
    density=100, sensingPct=0,                                 # traffic density (veh/km), sensing efficiency
    vlcLosPct=90,                                              # VLC line-of-sight probability
)


# --------------------------------------------------------------------------------------------- build
def make_params(cfg):
    return Params(v0=cfg["v0_kmh"] / 3.6, gap0=cfg["gap0"], a_decel_A=cfg["aDecelA"], a_decel_B=cfg["aDecelB"],
                  ttc_threshold=cfg["ttcThreshold"], sensor_delay=cfg["sensorDelayMs"] / 1000,
                  v2v_processing_delay=cfg["v2vProcMs"] / 1000, actuation_delay=cfg["actuationMs"] / 1000)


def make_link(cfg):
    rep, spc = int(cfg["repeats"]), cfg["repeatSpacingMs"] / 1000
    extra = cfg["extraDelayMs"] / 1000
    interf = -np.inf if cfg["interfDbm"] <= -100 else float(cfg["interfDbm"])
    cp = ch.ChannelParams(blockage_db=float(cfg["blockageDb"]), interference_dbm=interf)
    lat = (0.002 + extra, 0.020 + extra)
    kind = cfg["link"]
    if kind == "simple":
        return SimpleLink(cfg["latencyMs"] / 1000, cfg["lossPct"] / 100, rep, spc)
    if kind == "channel":
        return NRV2XLink(cp, lat, rep, spc)
    if kind == "dense":
        tr = TrafficParams(density_per_km=float(cfg["density"]), sensing_efficiency=cfg["sensingPct"] / 100)
        return NRV2XDenseLink(cp, tr, lat, rep, spc)
    if kind == "dsrc":
        return DSRCLink(float(cfg["density"]), cp, None, rep, spc)
    if kind == "vlc":
        return VLCLink(VLCParams(p_los=cfg["vlcLosPct"] / 100), rep, spc)
    if kind == "hybrid":
        return CombinedLink(NRV2XLink(cp, lat, rep, spc), VLCLink(VLCParams(p_los=cfg["vlcLosPct"] / 100), rep, spc))
    raise ValueError(f"unknown link '{kind}'")


# ------------------------------------------------------------------------------- describe a packet
def _fmt_radio(i, ok):
    nf_mw = 10 ** (i["noise_dbm"] / 10) + i["interf_mw"]
    nf_dbm = 10 * np.log10(nf_mw)
    rows = [["distance", f"{i['d']:.1f} m"],
            ["path loss (Tx 23 dBm, 5.9 GHz)", f"- {i['pl']:.1f} dB"],
            ["blockage", f"- {i['blockage']:.1f} dB"],
            ["shadowing + fast fading", f"{i['shadow'] + i['fade_db']:+.1f} dB"],
            ["received power", f"{i['prx']:.1f} dBm"],
            ["noise + interference", f"{nf_dbm:.1f} dBm"],
            [f"SINR (threshold {i['thr']:.0f} dB)", f"{i['sinr']:.1f} dB"]]
    why = f"SINR {i['sinr']:.1f} dB < {i['thr']:.0f} dB threshold (Prx {i['prx']:.1f} dBm, noise+interf {nf_dbm:.1f} dBm)"
    return rows, why


def describe(info, ok):
    """Turn a link's last_info into (rows for the link-budget card, reason text)."""
    m = info.get("model") if info else None
    if m == "simple":
        return ([["loss probability", f"{info['loss'] * 100:.0f} %"], ["random draw", f"{info['draw']:.3f}"]],
                f"random loss: draw {info['draw']:.3f} < {info['loss'] * 100:.0f} %")
    if m in ("nrv2x", "dsrc"):
        rows, why = _fmt_radio(info, ok)
        if m == "dsrc":
            rows += [["channel busy ratio", f"{info['cbr']:.2f}"],
                     ["MAC loss prob / draw", f"{info['mac_loss'] * 100:.0f} % / {info['mac_draw']:.3f}"]]
            if info["sinr"] >= info["thr"] and info["mac_draw"] < info["mac_loss"]:
                why = f"MAC collision/congestion (CBR {info['cbr']:.2f}, loss prob {info['mac_loss'] * 100:.0f} %, draw {info['mac_draw']:.3f})"
        return rows, why
    if m == "vlc":
        rows = [["distance", f"{info['d']:.1f} m"], ["line of sight (p / draw)", f"{info['p_los']:.2f} / {info['los_draw']:.3f}"],
                ["range prob / draw", f"{info['p_range']:.2f} / {info['range_draw']:.3f}"]]
        why = ("no optical line of sight" if info["los_draw"] >= info["p_los"]
               else f"out of optical range (p {info['p_range']:.2f}, draw {info['range_draw']:.3f})")
        return rows, why
    if m == "hybrid":
        rows, whys = [], []
        for sub, sub_ok in info["parts"]:
            r, w = describe(sub, sub_ok)
            name = {"nrv2x": "NR-V2X", "vlc": "VLC", "dsrc": "802.11p"}.get(sub.get("model"), "link")
            rows.append([name, "delivered" if sub_ok else "lost"])
            if not sub_ok:
                whys.append(f"{name}: {w}")
        return rows, " | ".join(whys)
    return [], "link model reported no details"


# ------------------------------------------------------------------------------------- the trace
def run_trace(cfg_in=None):
    cfg = dict(DEFAULT_CFG); cfg.update(cfg_in or {})
    t_wall = time.perf_counter()
    p, link = make_params(cfg), make_link(cfg)
    rng = np.random.default_rng(int(cfg["seed"]))
    vis_rng = np.random.default_rng(int(cfg["seed"]) + 1_000_003)     # animation-only randomness
    events, msgs = [], {}
    # Distance used for each message's path loss. Until the first warning arrives this is the project's own
    # gap_cruising(t) (exactly what the Monte Carlo uses). Messages sent AFTER the warning cannot change the
    # outcome, so for them the viewer uses Car B's real gap from the cooperative run (more faithful to what you see).
    after = {"t": None, "gap": None}

    def gap_fn(ts):
        if after["t"] is not None and ts > after["t"]:
            k = min(int(round(ts / p.dt)), len(after["gap"]) - 1)
            return after["gap"][k]
        return gap_cruising(ts, p)

    def ev(t, lane, typ, text):
        events.append({"t": round(float(t), 4), "lane": lane, "type": typ, "text": text})

    ev(0, "both", "brakeA", f"Car A brakes hard ({p.a_decel_A:g} m/s2) at {cfg['v0_kmh']} km/h, gap {p.gap0:g} m - "
                            f"link: {LINKS[cfg['link']]}, seed {cfg['seed']}")

    # ---- message layer (cooperative lane) --------------------------------------------------------
    def msg_obs(kind, t, **k):
        if kind == "send":
            i = k["index"]; info = k["info"]; ok = k["ok"]
            rows, why = describe(info, ok)
            event = i < link.event_repeats
            burst = float(0.35 + 0.4 * vis_rng.random()) if not ok else 1.0
            flight = k["delay"] if ok else 0.012          # a lost packet gets a nominal flight for the animation only
            m = {"id": i + 1, "kind": "event" if event else "periodic", "tSent": round(t, 4), "ok": bool(ok),
                 "latency": round(flight, 5), "tDeliver": round(t + flight, 5) if ok else None, "burstFrac": burst,
                 "d": round(k["distance"], 2), "rows": rows, "reason": None if ok else why, "model": (info or {}).get("model")}
            m["tFate"] = round(m["tDeliver"] if ok else t + burst * max(flight, 0.004), 5)
            msgs[i] = m
            tag = "EVENT warning" if event else "periodic"
            ev(t, "coop", "send", f"Car A sends msg #{i + 1} ({tag}) - gap {k['distance']:.1f} m")
            if not ok:
                ev(m["tFate"], "coop", "lost", f"msg #{i + 1} LOST in the air - {why}")
        elif kind == "deliver":
            i = k["index"]; m = msgs[i]
            if k["first"]:
                after["t"], after["gap"] = t, run_scenario(p, cooperative=True, v2v_arrival_time=t)[1]["gap"]
                ev(t, "coop", "warn", f"msg #{i + 1} delivered after {m['latency'] * 1000:.0f} ms - first warning received, Car B starts reacting")
            else:
                ev(t, "coop", "rx", f"msg #{i + 1} delivered after {m['latency'] * 1000:.0f} ms (already warned)")
        elif kind == "fallback":
            ev(t, "coop", "warn", f"Link health: nothing received for {cfg['timeoutMs']} ms - Car B relies on its own sensor (fallback)")

    arrival, ctrl, queue = message_layer_trial(p, link, rng, gap_fn, k=45, t_end=4.0, observer=msg_obs,
                                               stop_on_warning=False, timeout=cfg["timeoutMs"] / 1000)

    # ---- vehicle lanes ---------------------------------------------------------------------------
    def veh_obs(lane):
        def f(kind, t, **k):
            if kind == "sensor":
                ev(t, lane, "sensor", f"Sensor: time-to-collision {k['ttc']:.2f} s < {p.ttc_threshold:g} s - perception timer starts ({cfg['sensorDelayMs']} ms)")
            elif kind == "command":
                src = "V2V warning" if k["source"] == "v2v" else "own sensor"
                ev(t, lane, "cmd", f"Car B decides to brake (trigger: {src}) - {cfg['actuationMs']} ms brake lag starts")
            elif kind == "brake":
                ev(t, lane, "brake", f"Car B brakes engage at {k['speed'] * 3.6:.0f} km/h")
            elif kind == "contact":
                ev(t, lane, "bad", f"Contact: Car B reaches Car A at {k['speed'] * 3.6:.0f} km/h")
            elif kind == "stopped":
                ev(t, lane, "info", "Both cars stopped")
        return f

    # the project's message trial only looks 2.5 s ahead; a warning later than that never counts for the vehicle
    if arrival > 2.5:
        arrival = float("inf")
    res_ind, ser_ind = run_scenario(p, cooperative=False, observer=veh_obs("ind"))
    res_coop, ser_coop = run_scenario(p, cooperative=True, v2v_arrival_time=arrival, observer=veh_obs("coop"))

    # ---- assemble ---------------------------------------------------------------------------------
    end = {"ind": res_ind["end_s"], "coop": res_coop["end_s"]}
    keep = lambda e: e["t"] <= end["coop"] + 1e-9 if e["lane"] in ("coop", "both") else e["t"] <= end["ind"] + 1e-9
    events = [e for e in events if keep(e)]
    events.sort(key=lambda e: e["t"])                                   # stable: keeps same-time order
    for n, e in enumerate(events):
        e["id"] = n
    messages = [msgs[i] for i in sorted(msgs) if msgs[i]["tSent"] <= end["coop"] + 1e-9]

    def lane(res, ser, coop):
        r4 = lambda a: [round(float(x), 4) for x in a]
        out = {"xA": r4(ser["xA"]), "xB": r4(ser["xB"]), "vA": r4(ser["vA"]), "vB": r4(ser["vB"]),
               "collision": bool(res["collision"]), "minGap": res["min_gap_m"], "cmdTime": res["brake_command_s"],
               "cmdSource": {"v2v": "V2V", "sensor": "SENSOR"}.get(res["command_source"]),
               "sensorSeen": res["sensor_seen_s"], "brakeStart": res["brake_start_s"], "endT": res["end_s"]}
        if coop:
            out["warningTime"] = None if arrival == float("inf") else float(arrival)
            out["fallbackTime"] = None if ctrl.fallback_time is None else float(ctrl.fallback_time)
        return out

    sent = [m for m in messages]
    return {
        "cfg": cfg, "dt": p.dt, "carLen": 4.5,
        "linkName": LINKS[cfg["link"]],
        "params": {"v0": p.v0, "gap0": p.gap0, "a_decel_A": p.a_decel_A, "a_decel_B": p.a_decel_B,
                   "ttc_threshold": p.ttc_threshold, "sensor_delay": p.sensor_delay,
                   "v2v_processing_delay": p.v2v_processing_delay, "actuation_delay": p.actuation_delay},
        "ind": lane(res_ind, ser_ind, False), "coop": lane(res_coop, ser_coop, True),
        "messages": messages, "events": events,
        "summary": {"independent": {k: res_ind[k] for k in ("collision", "min_gap_m", "brake_command_s")},
                    "cooperative": {k: res_coop[k] for k in ("collision", "min_gap_m", "brake_command_s")},
                    "sent": len(sent), "delivered": sum(1 for m in sent if m["ok"] and m["tFate"] <= end["coop"]),
                    "lost": sum(1 for m in sent if not m["ok"] and m["tFate"] <= end["coop"]),
                    "first_warning_s": None if arrival == float("inf") else float(arrival)},
        "computeMs": round((time.perf_counter() - t_wall) * 1000, 1),
    }


# --------------------------------------------------------------------------------------- console
TAG = {"both": "CAR A", "ind": "IND  ", "coop": "V2V  "}


def format_line(e):
    return f"[{e['t']:7.3f} s] {TAG[e['lane']]} {e['text']}"


def print_header(tr):
    c, p = tr["cfg"], tr["params"]
    print("=" * 78)
    print(f" V2V emergency braking - live run   (project code: vehicle.py + messaging.py + {c['link']} link)")
    print(f" speed {c['v0_kmh']} km/h | gap {p['gap0']:g} m | Car A {p['a_decel_A']:g} m/s2 | seed {c['seed']} | python compute {tr['computeMs']} ms")
    print(f" link: {tr['linkName']}")
    print("=" * 78, flush=True)


def print_summary(tr):
    s = tr["summary"]
    f = lambda r: ("COLLISION" if r["collision"] else "safe") + f", min gap {r['min_gap_m']} m, brake command {r['brake_command_s']} s"
    print("-" * 78)
    print(f" sensor only : {f(s['independent'])}")
    print(f" with V2V    : {f(s['cooperative'])}")
    print(f" messages    : {s['sent']} sent, {s['delivered']} delivered, {s['lost']} lost | first warning at {('%.3f s' % s['first_warning_s']) if s['first_warning_s'] is not None else 'never'}")
    print("-" * 78, flush=True)


def play_console(tr, pace=1.0, out=sys.stdout):
    """Print the event log; pace = seconds of wall-clock per simulated second (0 = instant)."""
    print_header(tr)
    t0 = time.perf_counter()
    for e in tr["events"]:
        if pace > 0:
            wait = e["t"] * pace - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
        print(format_line(e), file=out, flush=True)
    print_summary(tr)


def main():
    ap = argparse.ArgumentParser(description="Run one V2V braking event and print a live console log.")
    ap.add_argument("--link", choices=list(LINKS), default=DEFAULT_CFG["link"])
    ap.add_argument("--seed", type=int, default=DEFAULT_CFG["seed"])
    ap.add_argument("--blockage", type=float, dest="blockageDb", help="blockage in dB (channel/dense/dsrc/hybrid)")
    ap.add_argument("--interf", type=float, dest="interfDbm", help="constant interference in dBm (-100 = off)")
    ap.add_argument("--latency", type=float, dest="latencyMs", help="simple link latency [ms]")
    ap.add_argument("--loss", type=float, dest="lossPct", help="simple link loss [%%]")
    ap.add_argument("--density", type=float, help="vehicles per km (dense / dsrc)")
    ap.add_argument("--speed", type=float, dest="v0_kmh")
    ap.add_argument("--gap", type=float, dest="gap0")
    ap.add_argument("--pace", type=float, default=1.0, help="wall seconds per simulated second (0 = instant)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="any other viewer setting, e.g. repeats=3")
    a = ap.parse_args()
    cfg = {k: v for k, v in vars(a).items() if v is not None and k not in ("pace", "set")}
    for kv in a.set:
        k, v = kv.split("=", 1); cfg[k] = float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v
    play_console(run_trace(cfg), a.pace)


if __name__ == "__main__":
    main()