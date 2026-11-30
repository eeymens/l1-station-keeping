"""Phase 10: classical controllers for a (periodic) reference in 3-D.

All of them work on the discrete linearisation of the deviation dynamics,

    dx[k+1] = Phi_k dx[k] + Gamma_k u[k],

periodic in k with N intervals per period (`halo.HaloReference`), or constant
(N = 1) for a fixed point (`point_model`). They are called as
``controller(obs, phase) -> u`` by `spatial.run_episode3`.

PeriodicLQR
    The infinite-horizon LQR of a periodic system has periodic gains K_k,
    obtained by iterating the Riccati recursion backwards over many periods
    until it repeats (Bittanti et al. 1991). Bryson scaling as in phase 3.
    For a point it is the ordinary 3-D LQR.

FloquetController
    The classical "Floquet mode" approach to halo station keeping (Simo et
    al. 1987; Gomez et al. 1998; Howell & Keeter 1995): of the six Floquet
    modes only one is unstable, so only that one needs fuel. The unstable
    coordinate c_k = w_k' dx[k] (w_k the left Floquet vector at phase k) obeys
    c[k+1] = sigma c[k] + g_k' u[k] with sigma = lambda_u^(1/N); the controller
    applies the smallest thrust that sets c[k+1] = gamma c[k], and only when
    |c| exceeds a dead band. The centre modes (neighbouring quasi-periodic
    orbits) are left free, which is why the method is cheap - and why the
    spacecraft wanders away from the nominal orbit.

ExtendedKalmanFilter
    Estimates the deviation from the noisy navigation data: nonlinear CR3BP
    prediction of the estimated absolute state (with the commanded thrust),
    covariance propagated with the reference's Phi_k, optionally three
    random-walk acceleration states (an unknown constant force such as SRP).
    Wrapped around either controller (``LQG`` = EKF + PeriodicLQR,
    ``FloquetEKF`` = EKF + FloquetController).

Thrust is unlimited for the classical controllers, as in phases 3-9.
"""

import math

import numpy as np
from scipy.linalg import solve_discrete_are

from ..lagrange import linearize
from ..spatial import rk4_cr3bp3
from .lqr import discretize

B3 = np.vstack([np.zeros((3, 3)), np.eye(3)])


class LinearModel:
    """Phi[N], Gamma[N], step h and the phase -> index map of a reference."""

    def __init__(self, Phi, Gamma, h, index):
        self.Phi, self.Gamma, self.h, self._index = np.asarray(Phi), np.asarray(Gamma), h, index
        self.N = len(self.Phi)

    def index(self, phase):
        return self._index(phase)


def point_model(system, point, dt):
    """Constant linear model (N = 1) of the spatial dynamics about a Lagrange point."""
    A = linearize(system.point(point), system.mu, spatial=True)
    Ad, Bd = discretize(A, B3, dt)
    return LinearModel([Ad], [Bd], dt, lambda s: 0)


def halo_model(ref):
    Phi, Gam = ref.linearisation()
    return LinearModel(Phi, Gam, ref.h, ref.index)


def _scales(system, r_ref_km, v_ref_mps, u_ref_mps2):
    Tx = np.diag([r_ref_km * system.KM] * 3 + [v_ref_mps * system.MPS] * 3)
    Tu = np.eye(3) * u_ref_mps2 * system.MPS2
    return Tx, Tu


class PeriodicLQR:
    """u_k = -K_k dx with periodic LQR gains (Bryson weights, scaled solve)."""

    def __init__(self, model, system, rho=1.0, r_ref_km=1000.0, v_ref_mps=1.0,
                 u_ref_mps2=1e-6, tol=1e-11, max_periods=20000):
        self.model, self.system = model, system
        Tx, Tu = _scales(system, r_ref_km, v_ref_mps, u_ref_mps2)
        Txi, Tui = np.linalg.inv(Tx), np.linalg.inv(Tu)
        F = [Txi @ P @ Tx for P in model.Phi]       # scaled: x = Tx xs, u = Tu us
        G = [Txi @ G @ Tu for G in model.Gamma]
        Q, R = np.eye(6), rho * np.eye(3)
        N = model.N
        if N == 1:                                   # a point: the ordinary DARE
            P = solve_discrete_are(F[0], G[0], Q, R)
            K = np.linalg.solve(R + G[0].T @ P @ G[0], G[0].T @ P @ F[0])
            self.iterations = 0
            self.K = np.array([Tu @ K @ Txi])
            self.closed_loop = self._monodromy_cl(model)
            return
        P = np.eye(6)
        Ks = [None] * N
        for it in range(max_periods):
            P_start = P
            for k in reversed(range(N)):
                S = R + G[k].T @ P @ G[k]
                K = np.linalg.solve(S, G[k].T @ P @ F[k])
                P = Q + F[k].T @ P @ (F[k] - G[k] @ K)
                P = 0.5 * (P + P.T)
                Ks[k] = K
            if np.abs(P - P_start).max() <= tol * np.abs(P).max():
                break
        else:
            raise RuntimeError("periodic Riccati iteration did not converge")
        self.iterations = it + 1
        self.K = np.array([Tu @ K @ Txi for K in Ks])       # back to physical units
        self.closed_loop = self._monodromy_cl(model)

    def _monodromy_cl(self, m):
        M = np.eye(6)
        for k in range(m.N):
            M = (m.Phi[k] - m.Gamma[k] @ self.K[k]) @ M
        return np.abs(np.linalg.eigvals(M)).max()

    def gain(self, phase):
        return self.K[self.model.index(phase)]

    def __call__(self, obs, phase):
        return -self.gain(phase) @ obs


class FloquetController:
    """Cancel the unstable Floquet mode only (dead band in km of that mode)."""

    def __init__(self, model, system, gamma=0.0, deadband_km=0.0):
        self.model, self.system = model, system
        self.gamma, self.deadband = float(gamma), deadband_km * system.KM
        M = np.eye(6)
        for P in model.Phi:
            M = P @ M
        lam, V = np.linalg.eig(M)
        i = int(np.argmax(np.abs(lam)))
        self.lambda_u = float(lam[i].real)
        lamT, W = np.linalg.eig(M.T)
        j = int(np.argmin(np.abs(lamT - lam[i])))
        e0 = V[:, i].real
        e0 /= np.linalg.norm(e0[:3])                 # unit position norm
        w0 = W[:, j].real
        w0 /= w0 @ e0                                # w0' e0 = 1: c is "length along e"
        N = model.N
        self.sigma = self.lambda_u ** (1.0 / N)
        w = [w0]
        for k in range(N - 1):                       # w_{k+1}' = sigma w_k' Phi_k^-1
            w.append(self.sigma * np.linalg.solve(model.Phi[k].T, w[-1]))
        self.w = np.array(w)
        self.closure = float(np.abs(self.sigma * np.linalg.solve(model.Phi[N - 1].T, w[-1])
                                    - w0).max() / np.abs(w0).max())
        self.g = np.array([model.Gamma[k].T @ self.w[(k + 1) % N] for k in range(N)])

    def coordinate(self, x, k):
        return float(self.w[k] @ x)

    def __call__(self, obs, phase):
        k = self.model.index(phase)
        c = self.coordinate(obs, k)
        if abs(c) <= self.deadband:
            return np.zeros(3)
        g = self.g[k]
        return (self.gamma - self.sigma) * c * g / (g @ g)


class ExtendedKalmanFilter:
    """EKF on the deviation from the reference (see module docstring).

    q_scale multiplies the assumed unmodelled acceleration (the navigation
    noise model's ``disturbance_mps2``); bias_walk_mps2 > 0 adds three
    random-walk acceleration states with that step per interval.
    """

    def __init__(self, model, system, reference, noise, q_scale=1.0, bias_walk_mps2=0.0,
                 substep=2e-3):
        self.m, self.S, self.ref = model, system, reference
        self.nb = 3 if bias_walk_mps2 > 0 else 0
        n = 6 + self.nb
        KM, MPS, MPS2 = system.KM, system.MPS, system.MPS2
        # work in scaled units: km, mm/s, 1e-9 m/s^2
        self.D = np.diag([KM] * 3 + [1e-3 * MPS] * 3 + [1e-9 * MPS2] * self.nb)
        self.Di = np.linalg.inv(self.D)
        sa = q_scale * noise.disturbance_mps2 * MPS2
        self.qa = sa
        self.thr_frac = math.hypot(noise.thrust_mag_frac, math.radians(noise.thrust_angle_deg))
        self.qb = bias_walk_mps2 * MPS2
        self.R = np.diag([noise.pos_km ** 2] * 3 + [(noise.vel_mps * 1e3) ** 2] * 3)
        self.R = self.R + 1e-12 * np.eye(6)
        self.H = np.hstack([np.eye(6), np.zeros((6, self.nb))])
        self.n_sub_h = substep
        self.reset()

    def reset(self):
        n = 6 + self.nb
        self.x = None                     # scaled estimate (deviation [+ bias])
        self.P = np.diag([1e2] * 3 + [1e2] * 3 + [1e2] * self.nb)[:n, :n]
        self.u_prev = np.zeros(3)
        self.phase_prev = None

    def _F(self, k):
        Phi, Gam = self.m.Phi[k], self.m.Gamma[k]
        if not self.nb:
            return Phi, Gam
        F = np.block([[Phi, Gam], [np.zeros((3, 6)), np.eye(3)]])
        return F, np.vstack([Gam, np.zeros((3, 3))])

    def _predict(self, phase):
        S, ref = self.S, self.ref
        k = self.m.index(self.phase_prev)
        x = self.D @ self.x
        dx = x[:6]
        d = x[6:9] if self.nb else np.zeros(3)
        ds = (phase - self.phase_prev) % ref.period if ref.period else self.m.h
        absolute = ref.state(self.phase_prev) + dx
        u = self.u_prev + d
        n = max(1, math.ceil(ds / self.n_sub_h))
        absolute = np.array(rk4_cr3bp3(tuple(absolute), S.mu, *(float(v) for v in u), ds / n, n))
        dx_new = absolute - ref.state(phase)
        x_new = np.r_[dx_new, d] if self.nb else dx_new
        F, Gu = self._F(k)
        Fs = self.Di @ F @ self.D
        Gs = self.Di[:6 + self.nb, :6 + self.nb] @ Gu
        sa2 = self.qa ** 2 + (self.thr_frac * np.linalg.norm(self.u_prev)) ** 2
        Q = (Gu @ Gu.T) * sa2
        if self.nb:
            Q[6:, 6:] += np.eye(3) * self.qb ** 2
        Qs = self.Di @ Q @ self.Di
        self.x = self.Di @ x_new
        self.P = Fs @ self.P @ Fs.T + Qs

    def update(self, obs, phase):
        y = self.Di[:6, :6] @ obs
        if self.x is None:
            self.x = np.r_[y, np.zeros(self.nb)]
            self.P = np.diag([self.R[i, i] for i in range(6)] + [1e2] * self.nb)
        else:
            self._predict(phase)
            H = self.H
            Sm = H @ self.P @ H.T + self.R
            K = np.linalg.solve(Sm, H @ self.P).T
            self.x = self.x + K @ (y - H @ self.x)
            IKH = np.eye(len(self.x)) - K @ H
            self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T       # Joseph form
        self.phase_prev = phase
        return (self.D @ self.x)[:6]

    @property
    def bias(self):
        return (self.D @ self.x)[6:9] if self.nb and self.x is not None else np.zeros(3)


class Filtered:
    """A controller flown on the EKF estimate instead of the raw navigation data.

    cancel_bias (needs an EKF with bias states): also thrust against the
    estimated constant force, u = u_inner - d_hat ("Bias-LQG"), the 3-D
    counterpart of phase 7's Bias-LQR holding exactly on the reference.
    """

    def __init__(self, inner, ekf, cancel_bias=False):
        if cancel_bias and not ekf.nb:
            raise ValueError("cancel_bias needs bias_walk_mps2 > 0")
        self.inner, self.ekf, self.cancel_bias = inner, ekf, cancel_bias

    def reset(self):
        self.ekf.reset()
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def __call__(self, obs, phase):
        x_hat = self.ekf.update(obs, phase)
        u = np.asarray(self.inner(x_hat, phase), float)
        if self.cancel_bias:
            u = u - self.ekf.bias
        self.ekf.u_prev = u
        return u
