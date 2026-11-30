"""Phase 10 tasks: system + reference + control interval, built by name.

    halo-se-l1   Sun-Earth L1 northern halo, Az = 120,000 km (SOHO-like:
                 Ay ~ 665,000 km, period ~178 days), control once a day
    point-em-l1  hold the Earth-Moon L1 point, control every 6 hours
    point-em-l2  hold the Earth-Moon L2 point, control every 6 hours

Earth-Moon: L1/L2 deviations e-fold in 1.5 / 2.0 days (vs. 23 days at the
Sun-Earth L1), so the controller acts four times a day, and the thrust limit
of the RL agents is raised to 3e-5 m/s^2 (the Sun-Earth value is 1e-6); the
acquisition scenario starts 100 km off (1000 km at the Sun-Earth L1), since a
1000 km offset is 1.7 % of the L1-Moon distance.
"""

import functools
from dataclasses import dataclass

from .halo import HaloReference, halo_orbit
from .spatial import EARTH_MOON, SUN_EARTH, PointReference

HALO_AZ_KM = 120_000.0


@dataclass
class Task:
    name: str
    system: object
    reference: object
    dt_days: float
    u_max_mps2: float
    substep: float = 2e-3
    acquisition_km: float = 1000.0      # start offset of the acquisition scenario

    @property
    def periodic(self):
        return self.reference.period is not None


@functools.lru_cache(maxsize=None)
def _halo():
    S = SUN_EARTH
    s0, T = halo_orbit(S.mu, HALO_AZ_KM * S.KM)
    n = round(T * S.time_days)                       # ~1 day per control interval
    return HaloReference(S, s0, T, n, name="halo-se-l1")


def make_task(name):
    if name == "halo-se-l1":
        ref = _halo()
        return Task(name, SUN_EARTH, ref, ref.h * SUN_EARTH.time_days, 1e-6)
    if name in ("point-em-l1", "point-em-l2"):
        point = name[-2:].upper()
        # RK4 substep: ~0.06 days in the Earth-Moon time unit
        return Task(name, EARTH_MOON, PointReference(EARTH_MOON, point), 0.25, 3e-5,
                    substep=0.014, acquisition_km=100.0)
    raise ValueError(f"unknown task {name!r}")


TASKS = ("halo-se-l1", "point-em-l1", "point-em-l2")
