"""
vehicle.py - Step 1 & 2: two-car emergency braking model (no radio yet).

Car A (lead) brakes hard at t = 0.
Car B (follower) must react.

Independent mode : B reacts only when its OWN sensor sees a dangerous
                   time-to-collision (TTC), plus a sensor/actuation delay.
Cooperative mode : B also reacts to A's V2V warning (perfect link in Step 2:
                   zero latency, zero packet loss), plus a short actuation delay.
"""
from dataclasses import dataclass


@dataclass
class Params:
    # --- scenario ---
    v0: float = 25.0          # initial speed of both cars [m/s] (25 m/s = 90 km/h)
    gap0: float = 25.0        # initial bumper-to-bumper gap [m]
    a_decel_A: float = 8.0    # Car A braking deceleration [m/s^2] (hard braking)
    a_decel_B: float = 7.0    # Car B braking deceleration [m/s^2]

    # --- Car B's own sensor (radar/camera) ---
    ttc_threshold: float = 1.5     # brake when time-to-collision falls below this [s]
    sensor_delay: float = 0.30     # perception + processing delay [s]

    # --- V2V reaction ---
    v2v_processing_delay: float = 0.05   # time to process a received warning [s]

    # --- shared ---
    actuation_delay: float = 0.20  # brake hydraulics/electronics lag [s]
    dt: float = 0.001              # simulation time step [s]
    t_max: float = 15.0            # safety cut-off [s]


def run_scenario(p: Params, cooperative: bool, v2v_arrival_time: float = 0.0):
    """Simulate one emergency-braking event. Returns (result dict, time-series dict)."""
    t = 0.0
    xA, vA = p.gap0, p.v0        # Car A position of its REAR bumper, speed
    xB, vB = 0.0, p.v0           # Car B position of its FRONT bumper, speed

    A_braking = True             # Car A brakes from t = 0
    B_brake_command_time = None  # when B DECIDES to brake
    B_braking = False
    sensor_seen_time = None      # when B's sensor first saw TTC below threshold

    # Step 2: perfect link -> warning arrives at t = 0 (default).
    # Step 3/4: pass the time the warning actually arrives (None/inf = never).
    if not cooperative or v2v_arrival_time is None or v2v_arrival_time == float("inf"):
        v2v_arrival_time = None

    ts, gaps, vAs, vBs = [], [], [], []
    min_gap = p.gap0
    collided = False

    while t < p.t_max:
        gap = xA - xB
        min_gap = min(min_gap, gap)
        ts.append(t); gaps.append(gap); vAs.append(vA); vBs.append(vB)

        if gap <= 0:
            collided = True
            break
        if vA <= 0 and vB <= 0:
            break

        # ---------- Car B decision logic ----------
        if B_brake_command_time is None:
            # (1) own sensor: time-to-collision
            closing = vB - vA
            ttc = gap / closing if closing > 0 else float("inf")
            sensor_trigger = ttc < p.ttc_threshold
            # sensor path pays perception delay: we model it by waiting
            # sensor_delay after the TTC condition first becomes true
            if sensor_trigger:
                if sensor_seen_time is None:
                    sensor_seen_time = t
                if t - sensor_seen_time >= p.sensor_delay:
                    B_brake_command_time = t
            # (2) V2V warning (cooperative only)
            if cooperative and v2v_arrival_time is not None:
                if t >= v2v_arrival_time + p.v2v_processing_delay:
                    B_brake_command_time = t

        if B_brake_command_time is not None and not B_braking:
            if t >= B_brake_command_time + p.actuation_delay:
                B_braking = True

        # ---------- physics update ----------
        if A_braking and vA > 0:
            vA = max(0.0, vA - p.a_decel_A * p.dt)
        if B_braking and vB > 0:
            vB = max(0.0, vB - p.a_decel_B * p.dt)
        xA += vA * p.dt
        xB += vB * p.dt
        t += p.dt

    result = {
        "mode": "cooperative" if cooperative else "independent",
        "collision": collided,
        "min_gap_m": round(max(min_gap, 0.0), 2),
        "brake_command_s": None if B_brake_command_time is None else round(B_brake_command_time, 3),
    }
    series = {"t": ts, "gap": gaps, "vA": vAs, "vB": vBs}
    return result, series