"""Quadrotor model, scenario generator and closed-loop simulator.

State  x = [px, py, vx, vy, phi, theta]   (m, m/s, rad)
Input  u = [phi_cmd, theta_cmd]           (rad)
The vehicle flies at constant altitude with zero yaw, so the problem is 2-D.
"""
from dataclasses import dataclass, field, replace
import math
import numpy as np

G = 9.81


@dataclass(frozen=True)
class QuadParams:
    drag: float = 0.25          # linear drag / mass [1/s]
    k_phi: float = 1.0          # attitude-loop gain
    k_theta: float = 1.0
    tau_phi: float = 0.15       # attitude-loop time constant [s]
    tau_theta: float = 0.15
    u_max: float = np.deg2rad(20.0)
    v_max: float = 3.0
    radius: float = 0.25        # quadrotor radius [m]


@dataclass(frozen=True)
class SimConfig:
    dt_ctrl: float = 0.05
    substeps: int = 5
    t_max: float = 15.0
    goal_pos_tol: float = 0.15
    goal_vel_tol: float = 0.20
    hold: float = 0.5           # must stay inside the goal set this long [s]


@dataclass(frozen=True)
class Condition:
    """Plant/sensor perturbation; the controllers never see these values."""
    name: str = "nominal"
    wind: float = 0.0           # constant wind acceleration magnitude [m/s^2]
    gust: float = 0.0           # std of Ornstein-Uhlenbeck gust [m/s^2]
    pos_noise: float = 0.0      # own-position noise std [m]
    vel_noise: float = 0.0
    att_noise: float = 0.0
    obs_noise: float = 0.0      # obstacle-centre noise std [m]
    tau_scale: float = 1.0
    k_scale: float = 1.0
    drag_scale: float = 1.0


def _f(x, u0, u1, p, w0, w1):
    _, _, vx, vy, phi, th = x
    return (vx, vy, G * math.tan(th) - p.drag * vx + w0,
            -G * math.tan(phi) / math.cos(th) - p.drag * vy + w1,
            (p.k_phi * u0 - phi) / p.tau_phi, (p.k_theta * u1 - th) / p.tau_theta)


def dynamics(x, u, p: QuadParams, w=(0.0, 0.0)):
    return np.array(_f(x, u[0], u[1], p, w[0], w[1]))


def rk4(x, u, h, p, w=(0.0, 0.0)):
    """One RK4 step on plain floats (much faster than NumPy for 6 states)."""
    x = [float(a) for a in x]
    a = (float(u[0]), float(u[1]), p, float(w[0]), float(w[1]))
    k1 = _f(x, *a)
    k2 = _f([xi + h / 2 * k for xi, k in zip(x, k1)], *a)
    k3 = _f([xi + h / 2 * k for xi, k in zip(x, k2)], *a)
    k4 = _f([xi + h * k for xi, k in zip(x, k3)], *a)
    return np.array([xi + h / 6 * (p1 + 2 * p2 + 2 * p3 + p4)
                     for xi, p1, p2, p3, p4 in zip(x, k1, k2, k3, k4)])


# ---------------------------------------------------------------- scenarios
def make_scenario(rng, n_obs, r_range=(0.3, 0.7), min_gap=1.1):
    """Random map in a 10 m x 8 m arena. obstacles: (M, 3) array [x, y, r].

    min_gap is the free space between obstacle surfaces, so every gap is wide
    enough for the vehicle (diameter 0.5 m). Rejection sampling; the first
    obstacle is put near the start-goal line so that avoidance is needed.
    """
    while True:
        start = np.array([rng.uniform(0.0, 1.0), rng.uniform(1.0, 7.0)])
        goal = np.array([rng.uniform(9.0, 10.0), rng.uniform(1.0, 7.0)])
        obs, tries = [], 0
        while len(obs) < n_obs and tries < 2000:
            tries += 1
            r = rng.uniform(*r_range)
            if not obs:
                c = start + rng.uniform(0.35, 0.65) * (goal - start)
                c = c + rng.uniform(-0.4, 0.4, 2)
            else:
                c = np.array([rng.uniform(1.5, 8.5), rng.uniform(0.0, 8.0)])
            if min(np.linalg.norm(c - start), np.linalg.norm(c - goal)) < r + 0.9:
                continue
            if any(np.hypot(*(c - o[:2])) < r + o[2] + min_gap for o in obs):
                continue
            obs.append([c[0], c[1], r])
        if len(obs) == n_obs:
            return dict(x0=np.r_[start, np.zeros(4)], goal=goal,
                        obstacles=np.array(obs).reshape(-1, 3))


def make_test_set(seed, n, m_low, m_high):
    rng = np.random.default_rng(seed)
    return [make_scenario(rng, int(rng.integers(m_low, m_high + 1))) for _ in range(n)]


# ---------------------------------------------------------------- closed loop
def clearance(pos, obstacles, p: QuadParams):
    if len(obstacles) == 0:
        return np.inf
    return float(np.min(np.hypot(*(obstacles[:, :2] - pos).T) - obstacles[:, 2] - p.radius))


def simulate(controller, scen, params=QuadParams(), cfg=SimConfig(), cond=Condition(),
             seed=0, stop_on_collision=True, beta=0.0, expert=None,
             label_every=1):
    """Run one episode. Returns a dict with trajectory and outcome.

    beta/expert are only used by DAgger: with probability beta (per labelled
    step) the expert's action is applied instead of the policy's.
    """
    import time
    rng = np.random.default_rng(seed)
    plant = replace(params, tau_phi=params.tau_phi * cond.tau_scale,
                    tau_theta=params.tau_theta * cond.tau_scale,
                    k_phi=params.k_phi * cond.k_scale, k_theta=params.k_theta * cond.k_scale,
                    drag=params.drag * cond.drag_scale)
    ang = rng.uniform(0, 2 * np.pi)
    wind = cond.wind * np.array([np.cos(ang), np.sin(ang)])
    gust = np.zeros(2)
    obstacles, goal = scen["obstacles"], scen["goal"]
    x = scen["x0"].copy()
    controller.reset()
    if expert is not None:
        expert.reset()
    h = cfg.dt_ctrl / cfg.substeps
    X, U, T, E, XM = [x.copy()], [], [], [], []
    held, outcome, dmin = 0.0, "timeout", clearance(x[:2], obstacles, params)
    noise = np.r_[[cond.pos_noise] * 2, [cond.vel_noise] * 2, [cond.att_noise] * 2]
    for i in range(int(round(cfg.t_max / cfg.dt_ctrl))):
        xm = x + noise * rng.standard_normal(6)
        om = obstacles.copy()
        if cond.obs_noise > 0:
            om[:, :2] += cond.obs_noise * rng.standard_normal(om[:, :2].shape)
        t0 = time.perf_counter()
        u = controller(xm, goal, om)
        T.append(time.perf_counter() - t0)
        if expert is not None and i % label_every == 0:
            ue = expert(xm, goal, om)
            E.append(ue); XM.append(xm.copy())
            if rng.random() < beta:
                u = ue
        u = np.clip(u, -params.u_max, params.u_max)
        if cond.gust > 0:       # OU process, 0.5 s correlation time
            a = np.exp(-cfg.dt_ctrl / 0.5)
            gust = a * gust + cond.gust * np.sqrt(1 - a * a) * rng.standard_normal(2)
        sub = []
        for _ in range(cfg.substeps):
            x = rk4(x, u, h, plant, wind + gust)
            sub.append(x[:2])
        if len(obstacles):       # clearance at every integration sub-step
            gap = np.hypot(np.subtract.outer([q[0] for q in sub], obstacles[:, 0]),
                           np.subtract.outer([q[1] for q in sub], obstacles[:, 1]))
            dmin = min(dmin, float((gap - obstacles[:, 2]).min()) - params.radius)
        X.append(x.copy()); U.append(u.copy())
        if dmin < 0 and stop_on_collision:
            outcome = "collision"
            break
        inside = (np.linalg.norm(x[:2] - goal) < cfg.goal_pos_tol
                  and np.linalg.norm(x[2:4]) < cfg.goal_vel_tol)
        held = held + cfg.dt_ctrl if inside else 0.0
        if held >= cfg.hold - 1e-9:
            outcome = "success"
            break
    X, U = np.array(X), np.array(U)
    path = float(np.sum(np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)))
    direct = float(np.linalg.norm(goal - scen["x0"][:2]))
    return dict(X=X, U=U, solve_time=np.array(T), expert=np.array(E), xm=np.array(XM), outcome=outcome,
                time=len(U) * cfg.dt_ctrl, path=path, path_ratio=path / direct,
                min_clearance=dmin, final_error=float(np.linalg.norm(X[-1, :2] - goal)),
                effort=float(np.sum(U ** 2) * cfg.dt_ctrl),
                smooth=float(np.mean(np.abs(np.diff(U, axis=0)))) if len(U) > 1 else 0.0)
