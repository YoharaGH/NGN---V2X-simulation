"""
comms.py - V2V links. Car A sends a message every 100 ms (10 Hz). The first one,
at t = 0, is the event-triggered emergency-braking warning; later ones are the
periodic broadcasts that still carry the 'braking' flag, so a lost packet is
recovered by the next one (+100 ms).

Every link returns, per Monte Carlo trial, the time the FIRST packet reached Car B.
"""
import numpy as np
from dataclasses import dataclass
import channel as ch

PERIOD = 0.1   # s (10 Hz)


def send_times(k=30):
    return PERIOD * np.arange(k)


class IdealLink:                         # Step 2
    def first_arrival(self, n, rng, gap_fn):
        return np.zeros(n)


class SimpleLink:                        # Step 3: fixed latency + random loss
    def __init__(self, latency=0.02, loss=0.0):
        self.latency, self.loss = latency, loss

    def first_arrival(self, n, rng, gap_fn, k=30):
        ts = send_times(k)
        ok = rng.random((n, k)) >= self.loss
        return np.where(ok, ts[None, :] + self.latency, np.inf).min(axis=1)


class NRV2XLink:                         # Step 4: channel-model-driven reception
    def __init__(self, params: ch.ChannelParams = None, latency_range=(0.002, 0.020)):
        self.c = params or ch.ChannelParams()
        self.latency_range = latency_range   # resource selection + 1 ms slot (assumed)

    def first_arrival(self, n, rng, gap_fn, k=30):
        c, ts = self.c, send_times(k)
        d = np.maximum(gap_fn(ts), 1.0)                      # distance when each packet is sent
        shadow = rng.normal(0, c.shadow_sigma_db, (n, 1))    # slow: one draw per event
        fading = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, (n, k))  # fast: per packet
        ok = ch.received(d[None, :], c, shadow, fading)
        lat = rng.uniform(*self.latency_range, (n, k))
        return np.where(ok, ts[None, :] + lat, np.inf).min(axis=1)


@dataclass
class TrafficParams:
    density_per_km: float = 50.0   # vehicles per km (all lanes, both directions)
    resource_pool: int = 100       # radio resources a packet can pick per 100 ms period
    half_length_m: float = 1000.0  # interferers are placed within +/- this distance
    d_min_m: float = 2.0           # closest possible interferer
    k_max: int = 15                # cap on simultaneous interferers (speed/memory)


class NRV2XDenseLink(NRV2XLink):         # Traffic density: interference from other vehicles
    """
    Simplified sidelink Mode 2: every vehicle sends at 10 Hz and picks one of
    `resource_pool` resources. Another vehicle hits the SAME resource as Car A's
    packet with probability 1/resource_pool, so the number of colliding
    interferers is Poisson( vehicles_in_range / resource_pool ). Their power adds
    to the noise at Car B. (No sensing/reselection - a deliberate simplification.)
    """
    def __init__(self, params: ch.ChannelParams = None, traffic: TrafficParams = None,
                 latency_range=(0.002, 0.020)):
        super().__init__(params, latency_range)
        self.t = traffic or TrafficParams()

    def interference_mw(self, rng, shape):
        c, tr = self.c, self.t
        n_veh = tr.density_per_km * 2 * tr.half_length_m / 1000.0
        K = np.minimum(rng.poisson(n_veh / tr.resource_pool, shape), tr.k_max)
        full = tuple(shape) + (tr.k_max,)
        dist = rng.uniform(tr.d_min_m, tr.half_length_m, full)
        fade = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, full)
        shadow = rng.normal(0, c.shadow_sigma_db, full)
        p_dbm = (c.tx_power_dbm + c.tx_gain_dbi + c.rx_gain_dbi
                 - ch.path_loss_db(dist, c) + shadow)
        p_mw = 10 ** (p_dbm / 10) * fade
        mask = np.arange(tr.k_max) < K[..., None]
        return (p_mw * mask).sum(axis=-1)

    def pdr(self, distance, n, rng):
        """Packet delivery ratio at one distance (shadowing drawn per packet)."""
        c = self.c
        shadow = rng.normal(0, c.shadow_sigma_db, n)
        fading = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, n)
        return ch.received(distance, c, shadow, fading, self.interference_mw(rng, (n,))).mean()

    def first_arrival(self, n, rng, gap_fn, k=30):
        c, ts = self.c, send_times(k)
        d = np.maximum(gap_fn(ts), 1.0)
        shadow = rng.normal(0, c.shadow_sigma_db, (n, 1))
        fading = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, (n, k))
        ok = ch.received(d[None, :], c, shadow, fading, self.interference_mw(rng, (n, k)))
        lat = rng.uniform(*self.latency_range, (n, k))
        return np.where(ok, ts[None, :] + lat, np.inf).min(axis=1)