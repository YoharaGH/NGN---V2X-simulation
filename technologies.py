"""
technologies.py - abstracted comparison links: IEEE 802.11p (DSRC), VLC, and combined (hybrid) links.

These are deliberately SIMPLE, parameter-driven models, not full PHY/MAC simulators:
  * DSRCLink  : same radio channel as NR-V2X but a different decoding threshold, plus a MAC whose
                losses and delay grow with the channel busy ratio (CBR) set by traffic density.
  * VLCLink   : optical link - needs line of sight, works only over a short range, very low latency.
  * CombinedLink : a hybrid that uses several links in parallel; Car B uses whichever delivers first.
Every number is an ASSUMPTION - report the technology comparison as illustrative, and check the
parameters against the literature (e.g. arXiv 1903.08391 for 802.11bd vs NR-V2X).
"""
import numpy as np
from dataclasses import dataclass, replace
import channel as ch
from comms import BaseLink, _radio_info


@dataclass
class DSRCParams:
    airtime_s: float = 0.0005        # packet airtime, ~300 B at 6 Mb/s incl. preamble [s]
    slot_s: float = 13e-6            # 802.11p slot time [s]
    cw: int = 15                     # contention window size [slots]
    cs_range_m: float = 500.0        # carrier-sense range: vehicles inside it share the channel
    rate_hz: float = 10.0            # messages per second per vehicle
    sinr_threshold_db: float = 9.0   # decoding threshold (assumed ~4 dB worse than NR-V2X)
    mac_knee_cbr: float = 0.65       # channel busy ratio where MAC losses start to rise
    mac_width: float = 0.08          # steepness of that rise (smaller = sharper)
    mac_max_loss: float = 0.9        # MAC loss at full congestion


@dataclass
class VLCParams:
    p_los: float = 0.9               # probability Car B has a clear optical line of sight
    range_half_m: float = 40.0       # distance where the delivery ratio (given LOS) is 50% [m]
    roll_off_m: float = 6.0          # width of the range cut-off [m]
    latency_s: float = 0.001         # delivery delay [s]


class DSRCLink(BaseLink):
    def __init__(self, density_per_km=50.0, channel: ch.ChannelParams = None,
                 dsrc: DSRCParams = None, event_repeats=1, repeat_spacing=0.005):
        self.density = density_per_km
        self.c = channel or ch.ChannelParams()
        self.d = dsrc or DSRCParams()
        self.event_repeats, self.repeat_spacing = event_repeats, repeat_spacing

    def cbr(self):
        d = self.d
        nodes = self.density * 2 * d.cs_range_m / 1000.0
        return float(min(0.98, nodes * d.rate_hz * d.airtime_s))

    def mac_loss(self):
        d = self.d
        return d.mac_max_loss / (1.0 + np.exp(-(self.cbr() - d.mac_knee_cbr) / d.mac_width))

    def latency_samples(self, n, rng):
        d, cbr = self.d, self.cbr()
        backoff = rng.integers(0, d.cw + 1, n) * d.slot_s
        wait = rng.exponential(cbr * d.airtime_s / (1 - cbr), n) if cbr > 0 else 0.0
        return backoff + wait + d.airtime_s

    def _channel_ok(self, distance, shape, rng):
        c = replace(self.c, sinr_threshold_db=self.d.sinr_threshold_db)
        shadow = rng.normal(0, c.shadow_sigma_db, shape)
        fading = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, shape)
        sinr = ch.sinr_db(distance, c, shadow, fading)
        if shape == (1,):
            self.last_info = _radio_info("dsrc", distance, c, shadow[0], fading[0], 0.0, sinr[0])
        return sinr >= c.sinr_threshold_db

    def packet_ok(self, distance, n, rng):
        radio = self._channel_ok(distance, (n,), rng)
        draw = rng.random(n)
        if n == 1:
            self.last_info.update({"cbr": self.cbr(), "mac_loss": float(self.mac_loss()),
                                   "mac_draw": float(draw[0])})
        return radio & (draw >= self.mac_loss())

    def first_arrival(self, n, rng, gap_fn, k=30):
        ts = self.times(k)
        K = len(ts)
        dist = np.maximum(gap_fn(ts), 1.0)[None, :]
        shadow = rng.normal(0, self.c.shadow_sigma_db, (n, 1))        # slow, per event
        c = replace(self.c, sinr_threshold_db=self.d.sinr_threshold_db)
        fading = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, (n, K))
        ok = ch.received(dist, c, shadow, fading) & (rng.random((n, K)) >= self.mac_loss())
        lat = np.stack([self.latency_samples(n, rng) for _ in range(K)], axis=1)
        return np.where(ok, ts[None, :] + lat, np.inf).min(axis=1)


class VLCLink(BaseLink):
    def __init__(self, vlc: VLCParams = None, event_repeats=1, repeat_spacing=0.005):
        self.v = vlc or VLCParams()
        self.event_repeats, self.repeat_spacing = event_repeats, repeat_spacing

    def range_prob(self, distance):
        v = self.v
        return 1.0 / (1.0 + np.exp((np.asarray(distance, float) - v.range_half_m) / v.roll_off_m))

    def latency_samples(self, n, rng):
        return np.full(n, self.v.latency_s)

    def packet_ok(self, distance, n, rng):
        d_los, d_rng = rng.random(n), rng.random(n)
        p_rng = self.range_prob(distance)
        if n == 1:
            self.last_info = {"model": "vlc", "d": float(distance), "p_los": self.v.p_los,
                              "los_draw": float(d_los[0]), "p_range": float(p_rng),
                              "range_draw": float(d_rng[0])}
        return (d_los < self.v.p_los) & (d_rng < p_rng)

    def first_arrival(self, n, rng, gap_fn, k=30):
        ts = self.times(k)
        dist = np.maximum(gap_fn(ts), 1.0)
        los = rng.random((n, 1)) < self.v.p_los                       # LOS persists during the event
        ok = los & (rng.random((n, len(ts))) < self.range_prob(dist)[None, :])
        return np.where(ok, ts[None, :] + self.v.latency_s, np.inf).min(axis=1)


class CombinedLink(BaseLink):
    """Hybrid: several links used in parallel; the warning counts when the first one delivers it."""
    def __init__(self, *links):
        self.links = links
        self.event_repeats, self.repeat_spacing = links[0].event_repeats, links[0].repeat_spacing

    def first_arrival(self, n, rng, gap_fn, k=30):
        return np.min([l.first_arrival(n, rng, gap_fn, k) for l in self.links], axis=0)

    def packet_ok(self, distance, n, rng):
        oks = [l.packet_ok(distance, n, rng) for l in self.links]
        self.last_info = {"model": "hybrid", "parts": [(l.last_info, bool(np.atleast_1d(o)[0]))
                                                       for l, o in zip(self.links, oks)]}
        return np.any(oks, axis=0)

    def latency_samples(self, n, rng):
        return np.min([l.latency_samples(n, rng) for l in self.links], axis=0)