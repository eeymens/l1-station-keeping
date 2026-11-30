"""Phase 10: halo orbits about L1/L2 and their periodic linearisation.

Real Sun-Earth L1 missions (ISEE-3, SOHO, ACE, ...) fly a halo or Lissajous
orbit around L1 rather than holding the point. A halo orbit is a periodic
solution of the spatial CR3BP; it is found in two steps:

1. Richardson's (1980) third-order analytical approximation gives an initial
   state for a requested out-of-plane amplitude Az.
2. Differential correction (single shooting with the state transition
   matrix, e.g. Howell 1984) makes it periodic in the full nonlinear CR3BP:
   start on the x-z plane (y = 0) with velocity only along y, and adjust x0
   and vy0 until the next crossing of y = 0 is perpendicular (vx = vz = 0).
   The orbit is symmetric about the x-z plane, so that half orbit doubles to
   a full period.

A small secant iteration on z0 hits the requested Az = max |z| exactly.

Linearisation along the orbit. With the orbit split into N control intervals
of length h = T / N, the deviation dynamics with a zero-order-hold thrust are
the *periodic* discrete system

    dx[k+1] = Phi_k dx[k] + Gamma_k u[k],      Phi_{k+N} = Phi_k,

where Phi_k is the state transition matrix over interval k and Gamma_k the
response to a constant unit acceleration held over it. The product
M = Phi_{N-1} ... Phi_0 is the monodromy matrix; its eigenvalues (Floquet
multipliers) come in reciprocal pairs: one large unstable/stable pair and
two pairs on (or near) the unit circle. The unstable multiplier fixes how fast
an uncontrolled spacecraft leaves the orbit.
"""

import math

import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import rhs
from .lagrange import lagrange_points, potential_hessian


# ---------------------------------------------------------------- variational equations
def _var_rhs(t, Y, mu, u):
    """State (6), STM (36) and the ZOH input response (18), stacked."""
    s = Y[:6]
    Phi = Y[6:42].reshape(6, 6)
    G = Y[42:60].reshape(6, 3)
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    A[3:, :3] = potential_hessian(s[0], s[1], s[2], mu)
    A[3, 4], A[4, 3] = 2.0, -2.0
    B = np.zeros((6, 3))
    B[3:, :] = np.eye(3)
    return np.concatenate([rhs(t, s, mu, u), (A @ Phi).ravel(), (A @ G + B).ravel()])


def propagate_stm(s0, mu, t, u=None, rtol=1e-12, atol=1e-14):
    """(state(t), Phi(t), Gamma(t)) from s0 with constant control u (default 0)."""
    u = np.zeros(3) if u is None else np.asarray(u, float)
    Y0 = np.concatenate([s0, np.eye(6).ravel(), np.zeros(18)])
    sol = solve_ivp(_var_rhs, (0.0, t), Y0, method="DOP853", rtol=rtol, atol=atol,
                    args=(mu, u))
    Y = sol.y[:, -1]
    return Y[:6], Y[6:42].reshape(6, 6), Y[42:60].reshape(6, 3)


# ---------------------------------------------------------------- Richardson
def _gamma(mu, point):
    x = lagrange_points(mu)[point][0]
    return abs(1.0 - mu - x)


def _cn(mu, gamma, n, point):
    if point == "L1":
        return (mu + (-1) ** n * (1 - mu) * gamma ** (n + 1) / (1 - gamma) ** (n + 1)) / gamma ** 3
    return ((-1) ** n * mu + (-1) ** n * (1 - mu) * gamma ** (n + 1)
            / (1 + gamma) ** (n + 1)) / gamma ** 3


def richardson(mu, az, point="L1", northern=True):
    """Third-order initial state (on y = 0, tau = 0) and period estimate.

    az: out-of-plane amplitude in nondimensional length units. Coefficients from
    Richardson (1980), in the notation of Koon et al. (2011).
    """
    g = _gamma(mu, point)
    c2, c3, c4 = (_cn(mu, g, n, point) for n in (2, 3, 4))
    lam = math.sqrt(((2 - c2) + math.sqrt((c2 - 2) ** 2 + 4 * (c2 - 1) * (1 + 2 * c2))) / 2)
    k = 2 * lam / (lam ** 2 + 1 - c2)
    d1 = 3 * lam ** 2 / k * (k * (6 * lam ** 2 - 1) - 2 * lam)
    d2 = 8 * lam ** 2 / k * (k * (11 * lam ** 2 - 1) - 2 * lam)
    a21 = 3 * c3 * (k ** 2 - 2) / (4 * (1 + 2 * c2))
    a22 = 3 * c3 / (4 * (1 + 2 * c2))
    a23 = -3 * c3 * lam / (4 * k * d1) * (3 * k ** 3 * lam - 6 * k * (k - lam) + 4)
    a24 = -3 * c3 * lam / (4 * k * d1) * (2 + 3 * k * lam)
    b21 = -3 * c3 * lam / (2 * d1) * (3 * k * lam - 4)
    b22 = 3 * c3 * lam / d1
    d21 = -c3 / (2 * lam ** 2)
    a31 = (-9 * lam / (4 * d2) * (4 * c3 * (k * a23 - b21) + k * c4 * (4 + k ** 2))
           + (9 * lam ** 2 + 1 - c2) / (2 * d2) * (3 * c3 * (2 * a23 - k * b21)
                                                   + c4 * (2 + 3 * k ** 2)))
    a32 = -1 / d2 * (9 * lam / 4 * (4 * c3 * (k * a24 - b22) + k * c4)
                     + 1.5 * (9 * lam ** 2 + 1 - c2) * (c3 * (k * b22 + d21 - 2 * a24) - c4))
    b31 = 3 / (8 * d2) * (8 * lam * (3 * c3 * (k * b21 - 2 * a23) - c4 * (2 + 3 * k ** 2))
                          + (9 * lam ** 2 + 1 + 2 * c2) * (4 * c3 * (k * a23 - b21)
                                                           + k * c4 * (4 + k ** 2)))
    b32 = 1 / d2 * (9 * lam * (c3 * (k * b22 + d21 - 2 * a24) - c4)
                    + 3 / 8 * (9 * lam ** 2 + 1 + 2 * c2) * (4 * c3 * (k * a24 - b22) + k * c4))
    d31 = 3 / (64 * lam ** 2) * (4 * c3 * a24 + c4)
    d32 = 3 / (64 * lam ** 2) * (4 * c3 * (a23 - d21) + c4 * (4 + k ** 2))
    den = 2 * lam * (lam * (1 + k ** 2) - 2 * k)
    s1 = (1.5 * c3 * (2 * a21 * (k ** 2 - 2) - a23 * (k ** 2 + 2) - 2 * k * b21)
          - 3 / 8 * c4 * (3 * k ** 4 - 8 * k ** 2 + 8)) / den
    s2 = (1.5 * c3 * (2 * a22 * (k ** 2 - 2) + a24 * (k ** 2 + 2) + 2 * k * b22 + 5 * d21)
          + 3 / 8 * c4 * (12 - k ** 2)) / den
    a1 = -1.5 * c3 * (2 * a21 + a23 + 5 * d21) - 3 / 8 * c4 * (12 - k ** 2)
    a2 = 1.5 * c3 * (a24 - 2 * a22) + 9 / 8 * c4
    l1 = a1 + 2 * lam ** 2 * s1
    l2 = a2 + 2 * lam ** 2 * s2
    delta = lam ** 2 - c2
    Az = az / g
    Ax = math.sqrt((-delta - l2 * Az ** 2) / l1)
    om = 1 + s1 * Ax ** 2 + s2 * Az ** 2
    dn = 1.0 if northern else -1.0
    x = a21 * Ax ** 2 + a22 * Az ** 2 - Ax + (a23 * Ax ** 2 - a24 * Az ** 2) + (
        a31 * Ax ** 3 - a32 * Ax * Az ** 2)
    z = dn * Az + dn * d21 * Ax * Az * (1 - 3) + dn * (d32 * Az * Ax ** 2 - d31 * Az ** 3)
    vy = lam * om * (k * Ax + 2 * (b21 * Ax ** 2 - b22 * Az ** 2)
                     + 3 * (b31 * Ax ** 3 - b32 * Ax * Az ** 2))
    # Richardson's local frame: origin at the libration point, lengths in units
    # of gamma, x along the rotating x axis, time scaled by lam * om
    xl = lagrange_points(mu)[point][0]
    s0 = np.array([xl + g * x, 0.0, g * z, 0.0, g * vy, 0.0])
    period = 2 * math.pi / (lam * om)
    return s0, period


# ---------------------------------------------------------------- differential correction
def _half_period(s0, mu, t_guess):
    """Integrate with the STM to the next y = 0 crossing after ~t_guess / 4."""
    def ev(t, Y, mu, u):
        return Y[1]
    ev.terminal, ev.direction = True, 0
    Y0 = np.concatenate([s0, np.eye(6).ravel(), np.zeros(18)])
    # skip the start crossing: integrate a quarter period first
    sol1 = solve_ivp(_var_rhs, (0.0, 0.25 * t_guess), Y0, method="DOP853", rtol=1e-12,
                     atol=1e-14, args=(mu, np.zeros(3)))
    sol2 = solve_ivp(_var_rhs, (sol1.t[-1], 2.0 * t_guess), sol1.y[:, -1], method="DOP853",
                     rtol=1e-12, atol=1e-14, events=ev, args=(mu, np.zeros(3)))
    if not sol2.t_events[0].size:
        raise RuntimeError("no y = 0 crossing found")
    t = float(sol2.t_events[0][0])
    Y = sol2.y_events[0][0]
    return t, Y[:6], Y[6:42].reshape(6, 6)


def correct_halo(s0, mu, period_guess, tol=1e-12, max_iter=50):
    """Fix z0, adjust (x0, vy0) until vx = vz = 0 at the half-period crossing."""
    s0 = np.array(s0, float)
    for _ in range(max_iter):
        th, sh, Phi = _half_period(s0, mu, period_guess)
        f = np.array([sh[3], sh[5]])
        if np.abs(f).max() < tol:
            return s0, 2.0 * th
        acc = rhs(0.0, sh, mu)
        # d(vx, vz)/d(x0, vy0) along the crossing (y_dot correction for the moving time)
        J = (np.array([[Phi[3, 0], Phi[3, 4]], [Phi[5, 0], Phi[5, 4]]])
             - np.outer([acc[3], acc[5]], [Phi[1, 0], Phi[1, 4]]) / sh[4])
        dx = np.linalg.solve(J, -f)
        s0[0] += dx[0]
        s0[4] += dx[1]
        period_guess = 2.0 * th
    raise RuntimeError("halo differential correction did not converge")


def halo_orbit(mu, az, point="L1", northern=True, az_tol=1e-6):
    """Periodic halo with max |z| = az (nondimensional). Returns (s0, period)."""
    s0, T = richardson(mu, az, point, northern)
    s0, T = correct_halo(s0, mu, T)

    def zmax(s, T):
        t = np.linspace(0.0, T, 2001)
        y = solve_ivp(lambda t, s: rhs(t, s, mu), (0.0, T), s, method="DOP853", rtol=1e-12,
                      atol=1e-14, t_eval=t).y
        return np.abs(y[2]).max()

    # secant on z0 so that max|z| matches the request
    z_a, m_a = s0[2], zmax(s0, T)
    if abs(m_a - az) / az < az_tol:
        return s0, T
    z_b = z_a * az / m_a
    for _ in range(30):
        sb = s0.copy()
        sb[2] = z_b
        sb, Tb = correct_halo(sb, mu, T)
        m_b = zmax(sb, Tb)
        if abs(m_b - az) / az < az_tol:
            return sb, Tb
        z_a, m_a, z_b = z_b, m_b, z_b + (az - m_b) * (z_b - z_a) / (m_b - m_a)
        s0, T = sb, Tb
    raise RuntimeError("could not match the requested Az")


# ---------------------------------------------------------------- reference
class HaloReference:
    """A periodic reference orbit, its dense samples and its discrete linearisation.

    ``n_steps`` control intervals per period (h = period / n_steps). The
    reference state at any phase s comes from a dense DOP853 solution over one
    period (accurate to ~1e-12); `phase(s)` = s mod period.
    """

    def __init__(self, system, s0, period, n_steps, name="halo"):
        self.system, self.name = system, name
        self.s0, self.period, self.N = np.asarray(s0, float), float(period), int(n_steps)
        self.h = self.period / self.N
        mu = system.mu
        sol = solve_ivp(lambda t, s: rhs(t, s, mu), (0.0, self.period), self.s0,
                        method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
        self._sol = sol.sol
        self.closure = float(np.abs(sol.y[:, -1] - self.s0).max())
        self._phi = self._gam = None

    def phase(self, s):
        return float(s % self.period)

    def state(self, s):
        return self._sol(s % self.period)

    def index(self, s):
        """Control-interval index of phase s (nearest grid point)."""
        return int(round((s % self.period) / self.h)) % self.N

    def linearisation(self):
        """(Phi[N,6,6], Gamma[N,6,3]) along the orbit, computed once."""
        if self._phi is None:
            P, G = [], []
            mu = self.system.mu
            for k in range(self.N):
                _, Phi, Gam = propagate_stm(self.state(k * self.h), mu, self.h)
                P.append(Phi)
                G.append(Gam)
            self._phi, self._gam = np.array(P), np.array(G)
        return self._phi, self._gam

    def monodromy(self):
        P, _ = self.linearisation()
        M = np.eye(6)
        for Phi in P:
            M = Phi @ M
        return M

    def floquet(self):
        """Floquet multipliers (sorted by modulus) and the unstable e-folding time [days]."""
        lam = np.linalg.eigvals(self.monodromy())
        lam = lam[np.argsort(-np.abs(lam))]
        efold = self.period * self.system.time_days / math.log(abs(lam[0]))
        return lam, efold

    def extent_km(self):
        t = np.linspace(0.0, self.period, 4001)
        y = self._sol(t)
        L = self.system.length_km
        return {a: float((y[i].max() - y[i].min()) / 2 * L) for i, a in enumerate("xyz")}
