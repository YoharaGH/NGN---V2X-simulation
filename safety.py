"""
safety.py - fast, vectorised safety evaluation for Monte Carlo (Steps 3-4).

Key idea: Car B's outcome depends ONLY on when it starts braking.
  brake_start = min( V2V warning arrival + processing + actuation ,
                     own-sensor brake time )          <- fallback
So we build a table  min_gap(brake_start)  once (closed-form kinematics) and
look up thousands of random trials instantly. Validated against vehicle.py.
"""
import numpy as np
from vehicle import Params, run_scenario


def gap_cruising(t, p: Params):
    """Gap at time t if Car B were still cruising at v0 (Car A braking)."""
    t = np.asarray(t, dtype=float)
    tA = p.v0 / p.a_decel_A
    dA = np.where(t < tA, p.v0 * t - 0.5 * p.a_decel_A * t ** 2,
                  p.v0 ** 2 / (2 * p.a_decel_A))
    return p.gap0 + dA - p.v0 * t


class SafetyModel:
    def __init__(self, p: Params, n_table=2000, dt=0.005):
        self.p = p
        cmd = run_scenario(p, cooperative=False)[0]["brake_command_s"]
        self.t_sensor_brake = np.inf if cmd is None else cmd + p.actuation_delay
        t_hi = 8.0 if np.isinf(self.t_sensor_brake) else self.t_sensor_brake
        self.tb_grid = np.linspace(0.0, t_hi, n_table)
        self.mg_table = self._min_gap(self.tb_grid, dt)

    def _min_gap(self, tb, dt):
        p = self.p
        t = np.arange(0.0, p.t_max, dt)[None, :]
        tb = tb[:, None]
        tau_c = np.minimum(np.clip(t - tb, 0, None), p.v0 / p.a_decel_B)
        dB = p.v0 * np.minimum(t, tb) + p.v0 * tau_c - 0.5 * p.a_decel_B * tau_c ** 2
        tA = p.v0 / p.a_decel_A
        dA = np.where(t < tA, p.v0 * t - 0.5 * p.a_decel_A * t ** 2,
                      p.v0 ** 2 / (2 * p.a_decel_A))
        return (p.gap0 + dA - dB).min(axis=1)

    def min_gap(self, brake_start):
        return np.interp(brake_start, self.tb_grid, self.mg_table)

    def evaluate(self, arrival_times):
        """arrival_times: time each trial's warning reached Car B (inf = never)."""
        p = self.p
        tb = np.minimum(arrival_times + p.v2v_processing_delay + p.actuation_delay,
                        self.t_sensor_brake)
        mg = self.min_gap(tb)
        collided = mg <= 0
        return {"collision_rate": collided.mean(),
                "mean_min_gap": np.clip(mg, 0, None).mean()}

    def max_tolerable_arrival(self):
        """Latest warning arrival time that still avoids a collision."""
        p = self.p
        tb_crit = np.interp(0.0, self.mg_table[::-1], self.tb_grid[::-1])
        return tb_crit - p.v2v_processing_delay - p.actuation_delay