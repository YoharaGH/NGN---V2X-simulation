"""comms.py - V2V links (ideal, simple latency/loss, channel-driven, traffic-driven).

Car A sends a message every 100 ms (10 Hz). The first one, at t = 0, is the event-triggered
emergency-braking warning (optionally repeated `event_repeats` times, `repeat_spacing` apart);
the later periodic messages still carry the 'braking' flag, so a lost packet is recovered by
the next one (+100 ms).

Every link offers the same interface:
    first_arrival(n, rng, gap_fn)  -> per Monte Carlo trial, time the FIRST packet reached Car B
    packet_ok(distance, n, rng)    -> per-packet success flags (used by the message layer)
    latency_samples(n, rng)        -> per-packet delivery delay [s]
    pdr(distance, n, rng)          -> packet delivery ratio at one distance
"""
import numpy as np
from dataclasses import dataclass
import channel as ch

PERIOD = 0.1   # s (10 Hz)


def send_times(k=30, repeats=1, spacing=0.005):
    """Event warning at t = 0 (sent `repeats` times, `spacing` s apart) + periodic every PERIOD."""
    event = spacing * np.arange(repeats)
    periodic = PERIOD * np.arange(1, k)
    return np.concatenate([event, periodic])


def _radio_info(model, d, c, shadow_db, fading_gain, interf_mw, sinr):
    """Link-budget numbers of one packet (same maths as channel.sinr_db) for viewers/consoles."""
    fade_db = 10 * np.log10(max(float(fading_gain), 1e-12))
    pl = float(ch.path_loss_db(d, c))
    prx = c.tx_power_dbm + c.tx_gain_dbi + c.rx_gain_dbi - pl - c.blockage_db + float(shadow_db) + fade_db
    return {"model": model, "d": float(d), "pl": pl, "blockage": c.blockage_db, "shadow": float(shadow_db),
            "fade_db": fade_db, "prx": prx, "noise_dbm": float(ch.noise_dbm(c)),
            "interf_mw": float(interf_mw), "sinr": float(sinr), "thr": c.sinr_threshold_db}


class BaseLink:
    event_repeats = 1
    repeat_spacing = 0.005
    last_info = None     # details of the most recent packet_ok(n=1) call, for viewers/consoles

    def times(self, k=30):
        return send_times(k, self.event_repeats, self.repeat_spacing)

    def packet_ok(self, distance, n, rng):
        raise NotImplementedError

    def latency_samples(self, n, rng):
        raise NotImplementedError

    def pdr(self, distance, n, rng):
        return self.packet_ok(distance, n, rng).mean()


class IdealLink(BaseLink):               # no delay, no loss
    def first_arrival(self, n, rng, gap_fn, k=30):
        return np.zeros(n)

    def packet_ok(self, distance, n, rng):
        self.last_info = {"model": "ideal"}
        return np.ones(n, dtype=bool)

    def latency_samples(self, n, rng):
        return np.zeros(n)


class SimpleLink(BaseLink):              # fixed latency + independent random loss
    def __init__(self, latency=0.02, loss=0.0, event_repeats=1, repeat_spacing=0.005):
        self.latency, self.loss = latency, loss
        self.event_repeats, self.repeat_spacing = event_repeats, repeat_spacing

    def first_arrival(self, n, rng, gap_fn, k=30):
        ts = self.times(k)
        ok = rng.random((n, len(ts))) >= self.loss
        return np.where(ok, ts[None, :] + self.latency, np.inf).min(axis=1)

    def packet_ok(self, distance, n, rng):
        draw = rng.random(n)
        self.last_info = {"model": "simple", "loss": self.loss, "draw": float(draw[0])}
        return draw >= self.loss

    def latency_samples(self, n, rng):
        return np.full(n, self.latency)


class NRV2XLink(BaseLink):               # reception decided by the channel model
    def __init__(self, params: ch.ChannelParams = None, latency_range=(0.002, 0.020),
                 event_repeats=1, repeat_spacing=0.005):
        self.c = params or ch.ChannelParams()
        self.latency_range = latency_range   # resource selection + 1 ms slot (assumed)
        self.event_repeats, self.repeat_spacing = event_repeats, repeat_spacing

    def _interf(self, rng, shape):
        return 0.0                           # noise only; the dense link adds interferers

    def packet_ok(self, distance, n, rng):
        c = self.c
        shadow = rng.normal(0, c.shadow_sigma_db, n)
        fading = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, n)
        interf = self._interf(rng, (n,))
        sinr = ch.sinr_db(distance, c, shadow, fading, interf)
        self.last_info = _radio_info("nrv2x", distance, c, shadow[0], fading[0], np.atleast_1d(interf)[0],
                                     np.atleast_1d(sinr)[0])
        return sinr >= c.sinr_threshold_db

    def latency_samples(self, n, rng):
        return rng.uniform(*self.latency_range, n)

    def first_arrival(self, n, rng, gap_fn, k=30):
        c, ts = self.c, self.times(k)
        K = len(ts)
        d = np.maximum(gap_fn(ts), 1.0)                      # distance when each packet is sent
        shadow = rng.normal(0, c.shadow_sigma_db, (n, 1))    # slow: one draw per event
        fading = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, (n, K))  # fast: per packet
        ok = ch.received(d[None, :], c, shadow, fading, self._interf(rng, (n, K)))
        lat = rng.uniform(*self.latency_range, (n, K))
        return np.where(ok, ts[None, :] + lat, np.inf).min(axis=1)


@dataclass
class TrafficParams:
    density_per_km: float = 50.0   # vehicles per km (all lanes, both directions)
    resource_pool: int = 100       # radio resources a packet can pick per 100 ms period
    sensing_efficiency: float = 0.0  # share of resource clashes avoided by sensing (0 = random pick)
    half_length_m: float = 1000.0  # interferers are placed within +/- this distance
    d_min_m: float = 2.0           # closest possible interferer
    k_max: int = 15                # cap on simultaneous interferers (speed/memory)


class NRV2XDenseLink(NRV2XLink):         # adds interference from other vehicles
    """
    Simplified sidelink Mode 2: every vehicle sends at 10 Hz and picks one of
    `resource_pool` resources. Another vehicle hits the SAME resource as Car A's
    packet with probability 1/resource_pool, so the number of colliding
    interferers is Poisson( vehicles_in_range / resource_pool * (1 - sensing_efficiency) ).
    Their power adds to the noise at Car B. With sensing_efficiency = 0 vehicles pick
    resources at random (a pessimistic bound); a value > 0 mimics sensing-based selection.
    """
    def __init__(self, params: ch.ChannelParams = None, traffic: TrafficParams = None,
                 latency_range=(0.002, 0.020), event_repeats=1, repeat_spacing=0.005):
        super().__init__(params, latency_range, event_repeats, repeat_spacing)
        self.t = traffic or TrafficParams()

    def interference_mw(self, rng, shape):
        c, tr = self.c, self.t
        n_veh = tr.density_per_km * 2 * tr.half_length_m / 1000.0
        lam = n_veh / tr.resource_pool * (1.0 - tr.sensing_efficiency)
        K = np.minimum(rng.poisson(lam, shape), tr.k_max)
        full = tuple(shape) + (tr.k_max,)
        dist = rng.uniform(tr.d_min_m, tr.half_length_m, full)
        fade = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, full)
        shadow = rng.normal(0, c.shadow_sigma_db, full)
        p_dbm = (c.tx_power_dbm + c.tx_gain_dbi + c.rx_gain_dbi
                 - ch.path_loss_db(dist, c) + shadow)
        p_mw = 10 ** (p_dbm / 10) * fade
        mask = np.arange(tr.k_max) < K[..., None]
        return (p_mw * mask).sum(axis=-1)

    _interf = interference_mw