"""
channel.py - Step 4: simplified 5.9 GHz V2V sidelink channel.

Received power = Tx power + antenna gains - path loss - blockage + shadowing + fast fading
SINR           = Rx power / (noise + interference)
A packet is decoded if SINR >= threshold.

Path loss uses the LOS form commonly quoted for highway V2V in 3GPP TR 37.885:
    PL = 32.4 + 20 log10(d) + 20 log10(fc_GHz)      [dB]
(simplified - no breakpoint distance; check TR 37.885 before citing exact values).
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class ChannelParams:
    fc_ghz: float = 5.9
    tx_power_dbm: float = 23.0
    tx_gain_dbi: float = 0.0
    rx_gain_dbi: float = 0.0
    bandwidth_hz: float = 10e6
    noise_figure_db: float = 9.0
    shadow_sigma_db: float = 3.0     # log-normal shadowing std dev
    nakagami_m: float = 3.0          # fast-fading severity (m=1 -> Rayleigh)
    sinr_threshold_db: float = 5.0   # minimum SINR to decode a packet
    blockage_db: float = 0.0         # extra loss, e.g. a truck between the cars
    interference_dbm: float = -np.inf  # constant interference (replaced in Step 5)


def noise_dbm(c: ChannelParams) -> float:
    return -174.0 + 10 * np.log10(c.bandwidth_hz) + c.noise_figure_db


def path_loss_db(d, c: ChannelParams):
    d = np.maximum(d, 1.0)
    return 32.4 + 20 * np.log10(d) + 20 * np.log10(c.fc_ghz)


def sinr_db(d, c: ChannelParams, shadow_db, fading_gain, interf_mw=0.0):
    """d [m]; shadow_db [dB]; fading_gain = linear power gain (mean 1);
    interf_mw = extra interference power per packet [mW] (from other vehicles)."""
    prx_dbm = (c.tx_power_dbm + c.tx_gain_dbi + c.rx_gain_dbi
               - path_loss_db(d, c) - c.blockage_db + shadow_db
               + 10 * np.log10(np.maximum(fading_gain, 1e-12)))
    denom_mw = 10 ** (noise_dbm(c) / 10) + 10 ** (c.interference_dbm / 10) + interf_mw
    return prx_dbm - 10 * np.log10(denom_mw)


def received(d, c: ChannelParams, shadow_db, fading_gain, interf_mw=0.0):
    return sinr_db(d, c, shadow_db, fading_gain, interf_mw) >= c.sinr_threshold_db


def pdr_vs_distance(distances, c: ChannelParams, rng, n=4000):
    """Monte Carlo packet delivery ratio at each distance."""
    out = []
    for d in distances:
        shadow = rng.normal(0, c.shadow_sigma_db, n)
        fading = rng.gamma(c.nakagami_m, 1 / c.nakagami_m, n)
        out.append(received(d, c, shadow, fading).mean())
    return np.array(out)