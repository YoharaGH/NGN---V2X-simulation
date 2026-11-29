"""
comms.py - V2V links. Car A sends a message every 100 ms (10 Hz). The first one,
at t = 0, is the event-triggered emergency-braking warning; later ones are the
periodic broadcasts that still carry the 'braking' flag, so a lost packet is
recovered by the next one (+100 ms).

Every link returns, per Monte Carlo trial, the time the FIRST packet reached Car B.
"""
import numpy as np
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