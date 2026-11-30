"""Phase 10: spatial (3-D) station keeping for any CR3BP system and reference.

Phases 1-9 fly a *planar* spacecraft at the Sun-Earth L1 point itself, with
units fixed to the Sun-Earth system (`control.station_keeping`). Phase 10 asks
three questions that need more than that:

1. Real L1 missions do not hold the point, they fly a *halo orbit* around it
   (SOHO, ACE, ...). Is the RL-vs-classical result the same there?
2. How does the comparison change with the navigation error, and with a
   proper (extended) Kalman filter in front of the classical controller?
3. Does it carry over to the Earth-Moon system (L1 and L2), where a Turkish
   lunar programme would operate?

This module is the shared simulator for all three. It is a straight 3-D
generalisation of `StationKeepingSim` - same zero-order-hold thrust, same
error model, same fuel accounting - with two additions:

* a `System` (mass ratio and the length and time units), so the same code runs
  in the Sun-Earth and the Earth-Moon problem;
* a *reference* the spacecraft must follow: a fixed point (`PointReference`)
  or a periodic orbit (`halo.HaloReference`).

The planar phase 1-9 code is untouched; tests check that this simulator,
restricted to the plane, reproduces it.

State: [x, y, z, vx, vy, vz] in the rotating frame (nondimensional). The
controller sees the noisy state *relative to the reference* and the reference
phase ``s`` (time since the reference's epoch, modulo its period). For the
Sun-Earth problem the phase-7 mismatch (Earth's eccentricity, SRP) and the
phase-9 Moon are available in 3-D through `perturbations` (pulsating
coordinates, see that module): then ``s`` is true-anomaly advance and the
reference is the CR3BP orbit in pulsating coordinates, exactly what a
controller designed in the CR3BP would follow.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from .constants import AU_KM, MU_SUN_EARTH, TIME_UNIT_DAYS
from .lagrange import lagrange_points
from .perturbations import (EARTH_MOON_AU, MOON_RATE, Q_MOON, mean_from_true, radius,
                            true_from_mean)

# ---------------------------------------------------------------- systems
#: Earth and Moon GM, km^3/s^2 (IAU 2009 / DE430; GM_moon from the IAU mass ratio).
GM_EARTH_KM3S2 = 398_600.4418
GM_MOON_KM3S2 = GM_EARTH_KM3S2 / 81.30057
EARTH_MOON_KM = 384_400.0


@dataclass(frozen=True)
class System:
    """A circular restricted three-body system and its units."""
    name: str
    mu: float
    length_km: float          # distance between the primaries
    time_days: float          # one nondimensional time unit

    @property
    def KM(self):
        return 1.0 / self.length_km

    @property
    def MPS(self):
        return self.time_days * 86_400.0 / (self.length_km * 1000.0)

    @property
    def MPS2(self):
        return (self.time_days * 86_400.0) ** 2 / (self.length_km * 1000.0)

    def point(self, name):
        return lagrange_points(self.mu)[name]


SUN_EARTH = System("Sun-Earth", MU_SUN_EARTH, AU_KM, TIME_UNIT_DAYS)
EARTH_MOON = System(
    "Earth-Moon", GM_MOON_KM3S2 / (GM_EARTH_KM3S2 + GM_MOON_KM3S2), EARTH_MOON_KM,
    math.sqrt(EARTH_MOON_KM ** 3 / (GM_EARTH_KM3S2 + GM_MOON_KM3S2)) / 86_400.0)
SYSTEMS = {"sun-earth": SUN_EARTH, "earth-moon": EARTH_MOON}


# ---------------------------------------------------------------- references
class PointReference:
    """Hold a fixed point (a Lagrange point). Period = None."""

    def __init__(self, system, point="L1"):
        self.system, self.name = system, point
        self.x0 = np.r_[system.point(point), 0.0, 0.0, 0.0]
        self.period = None

    def state(self, s):
        return self.x0

    def phase(self, s):
        return 0.0


# ---------------------------------------------------------------- errors
@dataclass
class NoiseModel3D:
    """1-sigma errors, same meaning and defaults as `NoiseModel` (phase 3)."""
    pos_km: float = 1.0
    vel_mps: float = 0.001
    thrust_mag_frac: float = 0.02
    thrust_angle_deg: float = 1.0
    disturbance_mps2: float = 1e-9

    @classmethod
    def none(cls):
        return cls(0.0, 0.0, 0.0, 0.0, 0.0)

    def nav_scaled(self, factor):
        """Navigation errors (position and velocity) times `factor`, the rest unchanged."""
        return replace(self, pos_km=self.pos_km * factor, vel_mps=self.vel_mps * factor)


# ---------------------------------------------------------------- dynamics kernels
def rk4_cr3bp3(s, mu, ux, uy, uz, h, n):
    """n RK4 steps of the spatial CR3BP with constant control, on plain floats."""
    x, y, z, vx, vy, vz = s
    m1 = 1.0 - mu
    sq = math.sqrt

    def acc(x, y, z, vx, vy):
        dx1, dx2 = x + mu, x - m1
        yz = y * y + z * z
        r1 = sq(dx1 * dx1 + yz)
        r2 = sq(dx2 * dx2 + yz)
        k1 = m1 / (r1 * r1 * r1)
        k2 = mu / (r2 * r2 * r2)
        k = k1 + k2
        return (2.0 * vy + x - k1 * dx1 - k2 * dx2 + ux,
                -2.0 * vx + y - k * y + uy,
                -k * z + uz)

    h2, h6 = h / 2.0, h / 6.0
    for _ in range(n):
        a1 = acc(x, y, z, vx, vy)
        v2 = (vx + h2 * a1[0], vy + h2 * a1[1], vz + h2 * a1[2])
        a2 = acc(x + h2 * vx, y + h2 * vy, z + h2 * vz, v2[0], v2[1])
        v3 = (vx + h2 * a2[0], vy + h2 * a2[1], vz + h2 * a2[2])
        a3 = acc(x + h2 * v2[0], y + h2 * v2[1], z + h2 * v2[2], v3[0], v3[1])
        v4 = (vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
        a4 = acc(x + h * v3[0], y + h * v3[1], z + h * v3[2], v4[0], v4[1])
        x += h6 * (vx + 2.0 * v2[0] + 2.0 * v3[0] + v4[0])
        y += h6 * (vy + 2.0 * v2[1] + 2.0 * v3[1] + v4[1])
        z += h6 * (vz + 2.0 * v2[2] + 2.0 * v3[2] + v4[2])
        vx += h6 * (a1[0] + 2.0 * a2[0] + 2.0 * a3[0] + a4[0])
        vy += h6 * (a1[1] + 2.0 * a2[1] + 2.0 * a3[1] + a4[1])
        vz += h6 * (a1[2] + 2.0 * a2[2] + 2.0 * a3[2] + a4[2])
    return x, y, z, vx, vy, vz


def moon_tidal_accel3(X, Y, Z, mu, theta):
    """3-D version of `perturbations.moon_tidal_accel` (coplanar Moon, Z = 0 plane)."""
    c, s = math.cos(theta), math.sin(theta)
    ex, ey = -Q_MOON * EARTH_MOON_AU * c, -Q_MOON * EARTH_MOON_AU * s
    mx, my = (1.0 - Q_MOON) * EARTH_MOON_AU * c, (1.0 - Q_MOON) * EARTH_MOON_AU * s
    dex, dey, dmx, dmy = X - ex, Y - ey, X - mx, Y - my
    z2 = Z * Z
    re3 = (dex * dex + dey * dey + z2) ** 1.5
    rm3 = (dmx * dmx + dmy * dmy + z2) ** 1.5
    rb3 = (X * X + Y * Y + z2) ** 1.5
    qe, qm = 1.0 - Q_MOON, Q_MOON
    return (mu * (-qe * dex / re3 - qm * dmx / rm3 + X / rb3),
            mu * (-qe * dey / re3 - qm * dmy / rm3 + Y / rb3),
            mu * (-qe * Z / re3 - qm * Z / rm3 + Z / rb3))


def er3bp_accel3(f, x, y, z, vx, vy, mu, e, a0, ux, uy, uz, moon=0.0, theta=0.0):
    """Spatial ER3BP + SRP (+ Moon) in pulsating coordinates (' = d/df).

    The spatial pulsating equations (Szebehely 1967, ch. 10) are
        x'' - 2y' = w dOmega/dx,  y'' + 2x' = w dOmega/dy,  z'' = w dOmega/dz - z
    with w = 1 / (1 + e cos f) and Omega the CR3BP potential; physical
    accelerations are scaled by g(f) as in the planar module. With e = 0 this
    is the spatial CR3BP; with z = 0 it is `perturbations.er3bp_accel`.
    """
    c = 1.0 + e * math.cos(f)
    w = 1.0 / c
    g = (1.0 - e * e) ** 2 * w * w * w
    m1 = 1.0 - mu
    dx1, dx2 = x + mu, x - m1
    yz = y * y + z * z
    r1 = math.sqrt(dx1 * dx1 + yz)
    r2 = math.sqrt(dx2 * dx2 + yz)
    k1 = (m1 - a0) / (r1 * r1 * r1)
    k2 = mu / (r2 * r2 * r2)
    if moon:
        r = (1.0 - e * e) * w
        mx, my, mz = moon_tidal_accel3(r * dx2, r * y, r * z, mu, theta)
        ux, uy, uz = ux + moon * mx, uy + moon * my, uz + moon * mz
    k = k1 + k2
    return (2.0 * vy + w * (x - k1 * dx1 - k2 * dx2) + g * ux,
            -2.0 * vx + w * (y - k * y) + g * uy,
            w * (z - k * z) - z + g * uz)


def rk4_er3bp3(s, mu, e, a0, ux, uy, uz, f_start, f_end, n, moon=0.0, theta_start=0.0):
    """n RK4 steps in true anomaly, constant physical control (see `rk4_er3bp`)."""
    x, y, z, vx, vy, vz = s
    h = (f_end - f_start) / n
    h2, h6 = h / 2.0, h / 6.0
    m_start = mean_from_true(f_start, e)

    def theta(fx):
        if not moon:
            return 0.0
        dm = mean_from_true(fx, e) - m_start
        dm -= 2.0 * math.pi * round(dm / (2.0 * math.pi))
        return theta_start + MOON_RATE * dm

    def acc(f, x, y, z, vx, vy, th):
        return er3bp_accel3(f, x, y, z, vx, vy, mu, e, a0, ux, uy, uz, moon, th)

    f = f_start
    for _ in range(n):
        th, th2, th4 = theta(f), theta(f + h2), theta(f + h)
        a1 = acc(f, x, y, z, vx, vy, th)
        v2 = (vx + h2 * a1[0], vy + h2 * a1[1], vz + h2 * a1[2])
        a2 = acc(f + h2, x + h2 * vx, y + h2 * vy, z + h2 * vz, v2[0], v2[1], th2)
        v3 = (vx + h2 * a2[0], vy + h2 * a2[1], vz + h2 * a2[2])
        a3 = acc(f + h2, x + h2 * v2[0], y + h2 * v2[1], z + h2 * v2[2], v3[0], v3[1], th2)
        v4 = (vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
        a4 = acc(f + h, x + h * v3[0], y + h * v3[1], z + h * v3[2], v4[0], v4[1], th4)
        x += h6 * (vx + 2.0 * v2[0] + 2.0 * v3[0] + v4[0])
        y += h6 * (vy + 2.0 * v2[1] + 2.0 * v3[1] + v4[1])
        z += h6 * (vz + 2.0 * v2[2] + 2.0 * v3[2] + v4[2])
        vx += h6 * (a1[0] + 2.0 * a2[0] + 2.0 * a3[0] + a4[0])
        vy += h6 * (a1[1] + 2.0 * a2[1] + 2.0 * a3[1] + a4[1])
        vz += h6 * (a1[2] + 2.0 * a2[2] + 2.0 * a3[2] + a4[2])
        f += h
    return x, y, z, vx, vy, vz


def _perp_rotate(u, angle, rng):
    """Rotate vector u by `angle` about a random axis perpendicular to it."""
    n = np.linalg.norm(u)
    a = rng.normal(size=3)
    a -= a.dot(u) / (n * n) * u
    na = np.linalg.norm(a)
    if na == 0.0:
        return u
    a /= na
    return u * math.cos(angle) + np.cross(a, u) * math.sin(angle)


# ---------------------------------------------------------------- simulator
class SpatialSim:
    """3-D spacecraft following a reference, with periodic thrust commands.

    Parameters
    ----------
    system : System
    reference : PointReference or HaloReference
    dt_days : float
        Control interval (physical time).
    substep : float
        Largest RK4 step inside an interval, nondimensional.
    noise : NoiseModel3D
    r_fail_km : float
        Lost when farther than this from the reference.
    perturbation : perturbations.Perturbation, optional
        Sun-Earth only: eccentricity, SRP and the Moon, unknown to the controllers.
    """

    def __init__(self, system=SUN_EARTH, reference=None, dt_days=1.0, substep=2e-3,
                 noise=None, r_fail_km=10_000.0, seed=None, perturbation=None):
        self.system = system
        self.mu = system.mu
        self.ref = PointReference(system) if reference is None else reference
        self.dt = dt_days / system.time_days
        self.n_sub = max(1, math.ceil(self.dt / substep))
        self.h = self.dt / self.n_sub
        self.substep = substep
        self.noise = NoiseModel3D() if noise is None else noise
        self.r_fail = r_fail_km * system.KM
        self.rng = np.random.default_rng(seed)
        if perturbation is not None and not perturbation.is_null and system is not SUN_EARTH:
            raise ValueError("perturbations are only defined for the Sun-Earth system")
        self.perturbation = None if perturbation is None or perturbation.is_null else perturbation
        self.reset()

    # ---------------------------------------------------------- state
    def reset(self, offset_km=(0.0, 0.0, 0.0), vel_mps=(0.0, 0.0, 0.0), phase=0.0):
        """Start on the reference at phase ``phase`` (nondimensional time; ignored
        for a point) plus an offset. Returns the first observation."""
        S = self.system
        self.s0 = float(phase)
        self.s = self.s0
        self.state = (self.ref.state(self.s) + np.r_[np.asarray(offset_km, float) * S.KM,
                                                     np.asarray(vel_mps, float) * S.MPS])
        self.t = 0.0
        self.dv = 0.0
        p = self.perturbation
        if p is None:
            self._f, self._M0, self._r = 0.0, 0.0, 1.0
        else:
            self._f = p.f0
            self._M0 = mean_from_true(p.f0, p.e)
            self._r = radius(p.f0, p.e)
        return self.observe()

    @property
    def phase(self):
        """Reference phase seen by the controller, in [0, period) (0 for a point)."""
        return self.ref.phase(self.s)

    @property
    def rel_state(self):
        return self.state - self.ref.state(self.s)

    @property
    def distance_km(self):
        return float(np.linalg.norm(self.rel_state[:3]) * self._r / self.system.KM)

    @property
    def failed(self):
        return np.linalg.norm(self.rel_state[:3]) * self._r > self.r_fail

    def observe(self):
        n, S = self.noise, self.system
        err = np.r_[self.rng.normal(0.0, n.pos_km * S.KM, 3),
                    self.rng.normal(0.0, n.vel_mps * S.MPS, 3)]
        return self.rel_state + err

    # ---------------------------------------------------------- dynamics
    def _execute(self, u_cmd):
        u = np.asarray(u_cmd, dtype=float)
        mag = float(np.linalg.norm(u))
        if mag == 0.0:
            return u
        n = self.noise
        u = _perp_rotate(u, math.radians(abs(self.rng.normal(0.0, n.thrust_angle_deg))),
                         self.rng)
        return u * max(0.0, 1.0 + self.rng.normal(0.0, n.thrust_mag_frac))

    def step(self, u_cmd):
        """Hold the commanded acceleration (3-vector) for one interval.
        Returns (observation, failed)."""
        u = self._execute(u_cmd)
        d = self.rng.normal(0.0, self.noise.disturbance_mps2 * self.system.MPS2, 3)
        ux, uy, uz = (float(u[i] + d[i]) for i in range(3))
        s = tuple(float(v) for v in self.state)
        p = self.perturbation
        if p is None:
            self.state = np.array(rk4_cr3bp3(s, self.mu, ux, uy, uz, self.h, self.n_sub))
            self.s += self.dt
        else:
            f_end = true_from_mean(self._M0 + self.t + self.dt, p.e)
            n = max(1, math.ceil((f_end - self._f) / self.substep))
            self.state = np.array(rk4_er3bp3(s, self.mu, p.e, p.a0, ux, uy, uz, self._f,
                                             f_end, n, p.moon,
                                             p.moon_phase0 + MOON_RATE * self.t))
            self.s += f_end - self._f
            self._f = f_end
            self._r = radius(f_end, p.e)
        self.t += self.dt
        self.dv += float(np.linalg.norm(u)) * self.dt
        return self.observe(), self.failed


def run_episode3(sim, controller, days=365, offset_km=(0.0, 0.0, 0.0),
                 vel_mps=(0.0, 0.0, 0.0), phase=0.0, log=False):
    """Fly one episode. ``controller(obs, phase) -> u`` (3-vector, nondimensional),
    or None for an uncontrolled run. Returns summary metrics (and the trace if log)."""
    obs = sim.reset(offset_km, vel_mps, phase)
    if hasattr(controller, "reset"):
        controller.reset()
    S = sim.system
    n = int(round(days / (sim.dt * S.time_days)))
    dist = [sim.distance_km]
    trace = [sim.rel_state[:3] / S.KM] if log else None
    survived = True
    for _ in range(n):
        u = np.zeros(3) if controller is None else controller(obs, sim.phase)
        obs, failed = sim.step(u)
        dist.append(sim.distance_km)
        if log:
            trace.append(sim.rel_state[:3] / S.KM)
        if failed:
            survived = False
            break
    dist = np.array(dist)
    days_flown = sim.t * S.time_days
    out = {"survived": survived, "days_survived": days_flown, "dv_mps": sim.dv / S.MPS,
           "mean_dist_km": float(dist.mean()), "rms_dist_km": float(np.sqrt(np.mean(dist ** 2))),
           "max_dist_km": float(dist.max()), "final_dist_km": float(dist[-1])}
    if log:
        out["dist_km"] = dist
        out["pos_km"] = np.array(trace)
    return out
