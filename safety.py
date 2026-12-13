"""
safety.py - fast, vectorised safety evaluation used by the Monte Carlo analyses.

Key idea: Car B's outcome depends ONLY on when it starts braking.
  brake_start = min( V2V warning arrival + processing + actuation ,
                     own-sensor brake time )          <- fallback
So we build tables  min_gap(brake_start)  and  min_ttc(brake_start)  once (closed-form
kinematics) and look up thousands of random trials instantly. Validated against vehicle.py.
"""
import numpy as np
from vehicle import Params, run_scenario

TTC_CAP = 10.0   # s - used when the cars never close in on each other


def gap_cruising(t, p: Params):
    """Gap at time t if Car B were still cruising at v0 (Car A braking)."""
    t = np.asarray(t, dtype=float)
    tA = p.v0 / p.a_decel_A
    dA = np.where(t < tA, p.v0 * t - 0.5 * p.a_decel_A * t ** 2,
                  p.v0 ** 2 / (2 * p.a_decel_A))
    return p.gap0 + dA - p.v0 * t


class SafetyModel:
    def __init__(self, p: Params, n_table=1500, dt=0.005):
        self.p = p
        cmd = run_scenario(p, cooperative=False)[0]["brake_command_s"]
        self.t_sensor_brake = np.inf if cmd is None else cmd + p.actuation_delay
        t_hi = 8.0 if np.isinf(self.t_sensor_brake) else self.t_sensor_brake
        self.tb_grid = np.linspace(0.0, t_hi, n_table)
        self.mg_table, self.ttc_table = self._tables(self.tb_grid, dt)

    def _tables(self, tb_all, dt, chunk=400):
        p = self.p
        t = np.arange(0.0, p.t_max, dt)[None, :]
        tA = p.v0 / p.a_decel_A
        dA = np.where(t < tA, p.v0 * t - 0.5 * p.a_decel_A * t ** 2, p.v0 ** 2 / (2 * p.a_decel_A))
        vA = np.maximum(p.v0 - p.a_decel_A * t, 0.0)
        mg, ttc = [], []
        for i in range(0, len(tb_all), chunk):
            tb = tb_all[i:i + chunk][:, None]
            tau_c = np.minimum(np.clip(t - tb, 0, None), p.v0 / p.a_decel_B)
            dB = p.v0 * np.minimum(t, tb) + p.v0 * tau_c - 0.5 * p.a_decel_B * tau_c ** 2
            vB = p.v0 - p.a_decel_B * tau_c
            gap = p.gap0 + dA - dB
            closing = vB - vA
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = np.where((closing > 1e-9) & (gap > 0), gap / closing, np.inf)
            mg.append(gap.min(axis=1))
            ttc.append(np.minimum(tt.min(axis=1), TTC_CAP))
        return np.concatenate(mg), np.concatenate(ttc)

    def min_gap(self, brake_start):
        return np.interp(brake_start, self.tb_grid, self.mg_table)

    def min_ttc(self, brake_start):
        return np.interp(brake_start, self.tb_grid, self.ttc_table)

    def brake_start(self, arrival_times):
        p = self.p
        return np.minimum(np.asarray(arrival_times) + p.v2v_processing_delay + p.actuation_delay,
                          self.t_sensor_brake)

    def evaluate(self, arrival_times):
        """arrival_times: time each trial's warning reached Car B (inf = never)."""
        tb = self.brake_start(arrival_times)
        mg = self.min_gap(tb)
        collided = mg <= 0
        tb_f = np.where(np.isfinite(tb), tb, self.tb_grid[-1])
        return {"collision_rate": collided.mean(),
                "mean_min_gap": np.clip(mg, 0, None).mean(),
                "mean_reaction_delay": tb_f.mean(),        # A brakes at 0 -> B's brake-onset time
                "p95_reaction_delay": np.percentile(tb_f, 95),
                "mean_min_ttc": self.min_ttc(tb).mean()}

    def max_tolerable_arrival(self):
        """Latest warning arrival time that still avoids a collision."""
        p = self.p
        tb_crit = np.interp(0.0, self.mg_table[::-1], self.tb_grid[::-1])
        return tb_crit - p.v2v_processing_delay - p.actuation_delay

    def required_pdr(self, latency, target, period=0.1):
        """
        Minimum per-packet delivery ratio so that P(collision) <= target, assuming independent
        losses and a repeat every `period` s. m = packets that can still arrive in time, so
        P(collision) = loss**m  ->  loss_max = target**(1/m)  ->  PDR_min = 1 - loss_max.
        """
        t_crit = self.max_tolerable_arrival()
        if latency > t_crit:
            return float("nan")            # even a perfect link is too late
        m = int(np.floor((t_crit - latency) / period)) + 1
        return 1.0 - target ** (1.0 / m)