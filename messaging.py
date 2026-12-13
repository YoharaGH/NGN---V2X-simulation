"""
messaging.py - message-level V2V layer: Message, DeliveryQueue and Car B's V2V controller.

This is the explicit, easy-to-explain version of what the fast Monte Carlo does implicitly:
  * Car A builds a Message (id, time, position, speed, acceleration, brake flag) and transmits it.
  * The DeliveryQueue drops it with the link's loss probability, or stamps t_deliver = t_sent + latency.
  * Car B only sees messages whose t_deliver <= now.
  * V2VController uses the first valid braking message; if no message at all arrives for
    `timeout` seconds it declares the link lost and Car B relies on its own sensor (fallback).
"""
from dataclasses import dataclass
import numpy as np
from comms import BaseLink
from vehicle import Params, run_scenario


@dataclass
class Message:
    sender_id: int
    t_sent: float
    x: float            # sender position [m]
    v: float            # sender speed [m/s]
    a: float            # sender acceleration [m/s^2]
    brake_event: bool   # True = emergency-braking warning


class DeliveryQueue:
    def __init__(self, link: BaseLink, rng):
        self.link, self.rng = link, rng
        self._q = []                      # list of (t_deliver, Message)
        self.n_sent = self.n_lost = 0

    def transmit(self, msg: Message, distance: float):
        """Send one message. Returns (delivered?, delay) - the delay is None for a lost packet."""
        self.n_sent += 1
        if not self.link.packet_ok(distance, 1, self.rng)[0]:
            self.n_lost += 1              # packet lost
            return False, None
        delay = float(self.link.latency_samples(1, self.rng)[0])
        self._q.append((msg.t_sent + delay, msg))
        return True, delay

    def receive(self, t_now: float):
        ready = [m for (t, m) in self._q if t <= t_now]
        self._q = [(t, m) for (t, m) in self._q if t > t_now]
        return ready


class V2VController:
    """Car B's V2V logic with a link-health timeout."""
    def __init__(self, timeout=0.3):
        self.timeout = timeout
        self.last_rx = 0.0                # treat t = 0 as 'link was fine'
        self.warning_time = None          # first time a braking message was received
        self.fallback_time = None         # first time the link was declared lost

    def update(self, t_now, messages):
        for m in messages:
            self.last_rx = t_now
            if m.brake_event and self.warning_time is None:
                self.warning_time = t_now
        if (self.fallback_time is None and self.warning_time is None
                and t_now - self.last_rx > self.timeout):
            self.fallback_time = t_now    # link lost -> rely on own sensor


def message_layer_trial(p: Params, link: BaseLink, rng, gap_fn, k=30, dt=0.001, t_end=2.5,
                        observer=None, stop_on_warning=True, timeout=0.3):
    """Simulate the message exchange for one braking event; return the warning arrival time.

    observer (optional) is called as observer(kind, t, **info) so a viewer/console can follow live
    (it never changes the simulation or the random draws):
      'send'     - Car A transmitted a message   [index=, msg=, ok=, delay=, info=link.last_info]
      'deliver'  - a message reached Car B       [index=, msg=, first=True for the first warning]
      'fallback' - link declared lost, Car B relies on its sensor
    stop_on_warning=False keeps the periodic messages going after the first warning (for viewers).
    """
    emit = observer or (lambda *a, **kw: None)
    queue, ctrl = DeliveryQueue(link, rng), V2VController(timeout)
    sends = list(link.times(k))
    si, t = 0, 0.0
    sent_idx = {}
    while t <= t_end and (ctrl.warning_time is None or not stop_on_warning):
        while si < len(sends) and sends[si] <= t + 1e-12:
            ts = sends[si]
            vA = max(0.0, p.v0 - p.a_decel_A * ts)
            msg = Message(0, ts, p.gap0 + p.v0 * ts - 0.5 * p.a_decel_A * ts ** 2, vA,
                          -p.a_decel_A, True)
            dist = max(float(gap_fn(ts)), 1.0)
            ok, delay = queue.transmit(msg, dist)
            sent_idx[id(msg)] = si
            emit("send", ts, index=si, msg=msg, ok=ok, delay=delay, distance=dist,
                 info=getattr(link, "last_info", None))
            si += 1
        had_warning, had_fallback = ctrl.warning_time, ctrl.fallback_time
        got = queue.receive(t)
        ctrl.update(t, got)
        for m in got:
            emit("deliver", t, index=sent_idx.get(id(m)), msg=m,
                 first=(had_warning is None and ctrl.warning_time == t and m.brake_event))
        if had_fallback is None and ctrl.fallback_time is not None:
            emit("fallback", t)
        t += dt
    arrival = ctrl.warning_time if ctrl.warning_time is not None else float("inf")
    return arrival, ctrl, queue


def run_message_level(p: Params, link: BaseLink, rng, gap_fn, n_trials=300):
    """Message layer + time-stepped vehicle simulation, repeated n_trials times."""
    collisions, gaps, arrivals = [], [], []
    for _ in range(n_trials):
        arrival, ctrl, _ = message_layer_trial(p, link, rng, gap_fn)
        res, _ = run_scenario(p, cooperative=True, v2v_arrival_time=arrival)
        collisions.append(res["collision"]); gaps.append(res["min_gap_m"]); arrivals.append(arrival)
    return np.array(collisions), np.array(gaps), np.array(arrivals)