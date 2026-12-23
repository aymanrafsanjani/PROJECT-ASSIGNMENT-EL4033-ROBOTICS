"""Classical controllers: NMPC (distance constraints), NMPC with discrete-time
control barrier functions (NMPC-DCBF) and an artificial potential field (APF).
"""
from dataclasses import dataclass
import casadi as ca
import numpy as np
from scipy.linalg import solve_continuous_are
from quad import G, QuadParams

M_MAX = 12            # obstacle slots in the NLP; unused slots are parked far away
FAR = np.array([100.0, 100.0, 0.1])


@dataclass(frozen=True)
class NMPCConfig:
    N: int = 20
    dt: float = 0.1
    q_pos: float = 1.0
    q_vel: float = 0.1
    q_att: float = 0.5
    r_u: float = 2.0
    r_du: float = 2.0
    margin: float = 0.20        # extra clearance in the constraint [m]
    rho1: float = 200.0         # linear slack penalty
    rho2: float = 200.0         # quadratic slack penalty
    gamma: float = 1.0          # 1 = plain distance constraint, <1 = DCBF
    solver: str = "fatrop"
    jit: bool = False           # compile the model functions with gcc (Linux)


def linear_model(p: QuadParams):
    """Hover linearisation, order [px,py,vx,vy,phi,theta]."""
    A = np.zeros((6, 6)); B = np.zeros((6, 2))
    A[0, 2] = A[1, 3] = 1
    A[2, 2] = A[3, 3] = -p.drag
    A[2, 5], A[3, 4] = G, -G
    A[4, 4], A[5, 5] = -1 / p.tau_phi, -1 / p.tau_theta
    B[4, 0], B[5, 1] = p.k_phi / p.tau_phi, p.k_theta / p.tau_theta
    return A, B


class NMPC:
    def __init__(self, params=QuadParams(), cfg=NMPCConfig()):
        self.p, self.c = params, cfg
        self._build()
        self.reset()

    # -- model -------------------------------------------------------------
    def _f(self, x, u):
        p = self.p
        return ca.vertcat(x[2], x[3],
                          G * ca.tan(x[5]) - p.drag * x[2],
                          -G * ca.tan(x[4]) / ca.cos(x[5]) - p.drag * x[3],
                          (p.k_phi * u[0] - x[4]) / p.tau_phi,
                          (p.k_theta * u[1] - x[5]) / p.tau_theta)

    def _build(self):
        c, p, N = self.c, self.p, self.c.N
        Q = np.diag([c.q_pos] * 2 + [c.q_vel] * 2 + [c.q_att] * 2)
        A, B = linear_model(p)
        # LQR cost-to-go of the hover linearisation as terminal weight,
        # scaled by 1/dt because the stage cost below is a plain sum.
        self.P = solve_continuous_are(A, B, Q, np.eye(2) * c.r_u) / c.dt
        x, u = ca.SX.sym("x", 6), ca.SX.sym("u", 2)
        h = c.dt
        k1 = self._f(x, u); k2 = self._f(x + h / 2 * k1, u)
        k3 = self._f(x + h / 2 * k2, u); k4 = self._f(x + h * k3, u)
        F = ca.Function("F", [x, u], [x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])

        # Augmented state z = [x, u_prev]; stage input v = [u, slack].
        par = ca.SX.sym("par", 6 + 2 + 2 + 3 * M_MAX)
        x0, up0, goal = par[:6], par[6:8], par[8:10]
        O = ca.reshape(par[10:], 3, M_MAX)
        ref = ca.vertcat(goal, ca.DM.zeros(4))

        def barrier(xk):        # squared-distance barrier h_j(x), one per slot
            out = []
            for j in range(M_MAX):
                d = O[2, j] + p.radius + c.margin
                out.append((xk[0] - O[0, j]) ** 2 + (xk[1] - O[1, j]) ** 2 - d ** 2)
            return ca.vertcat(*out)

        w, g, lbw, ubw, lbg, ubg, eq = [], [], [], [], [], [], []
        J, inf = 0, np.inf
        Z = [ca.SX.sym(f"z{k}", 8) for k in range(N + 1)]
        V = [ca.SX.sym(f"v{k}", 3) for k in range(N)]
        nx, nu, ng = [], [], []
        for k in range(N + 1):
            xk, upk = Z[k][:6], Z[k][6:]
            w.append(Z[k]); nx.append(8)
            if k == 0:
                lbw += [-inf] * 8; ubw += [inf] * 8
            else:
                lbw += [-inf] * 8; ubw += [inf] * 8
            if k < N:
                uk, sk = V[k][:2], V[k][2]
                w.append(V[k]); nu.append(3)
                lbw += [-p.u_max, -p.u_max, 0]; ubw += [p.u_max, p.u_max, inf]
                xn = F(xk, uk)
                g.append(Z[k + 1] - ca.vertcat(xn, uk))
                lbg += [0] * 8; ubg += [0] * 8; eq += [True] * 8
                e = xk - ref
                J += e.T @ Q @ e + c.r_u * uk.T @ uk + c.r_du * ca.sumsqr(uk - upk)
                J += c.rho1 * sk + c.rho2 * sk ** 2
            else:
                nu.append(0)
                e = xk - ref
                J += e.T @ self.P @ e
            n = 0
            if k == 0:
                g.append(Z[0] - ca.vertcat(x0, up0))
                lbg += [0] * 8; ubg += [0] * 8; eq += [True] * 8; n += 8
            if k < N:
                # h(x_{k+1}) >= (1-gamma) h(x_k) - s_k ; gamma=1 is h(x_{k+1})>=-s_k
                # The speed limit shares the slack, so the NLP is always feasible.
                g.append(barrier(xn) - (1 - c.gamma) * barrier(xk) + sk)
                g.append(p.v_max ** 2 - ca.sumsqr(xn[2:4]) + sk)
                n_in = M_MAX + 1
                lbg += [0] * n_in; ubg += [inf] * n_in; eq += [False] * n_in
                n += n_in
            ng.append(n)
        nlp = dict(x=ca.vertcat(*w), f=J, g=ca.vertcat(*g), p=par)
        self.N_w = nlp["x"].shape[0]
        if c.solver == "fatrop":
            opts = dict(structure_detection="manual", nx=nx, nu=nu, ng=ng, N=N,
                        equality=eq, print_time=False, expand=True,
                        fatrop=dict(print_level=0, max_iter=100, tol=1e-4, mu_init=1e-1))
        else:
            opts = dict(print_time=False, expand=True, equality=eq,
                        ipopt=dict(print_level=0, sb="yes", max_iter=150, tol=1e-4,
                                   warm_start_init_point="yes", mu_init=1e-2))
        if c.jit:
            opts.update(jit=True, compiler="shell",
                        jit_options=dict(compiler="gcc", flags=["-O2", "-march=native"]))
        self.solver = ca.nlpsol("nmpc", c.solver, nlp, opts)
        self.F = F
        self.b = dict(lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)

    # -- online ------------------------------------------------------------
    def reset(self):
        self.guess = None
        self.fails = 0
        self.iters = []

    def _pack(self, X, UP, U, S):
        parts = []
        for k in range(self.c.N):
            parts += [X[k], UP[k], U[k], [S[k]]]
        parts += [X[-1], UP[-1]]
        return np.concatenate(parts)

    def _initial(self, x):
        U = np.zeros((self.c.N, 2)) if self.guess is None else self.guess
        X = [np.asarray(x, float)]
        for k in range(self.c.N):
            X.append(np.asarray(self.F(X[-1], U[k])).ravel())
        return self._pack(np.array(X), np.vstack([self.u0, U]), U, np.full(self.c.N, 1e-2))

    def __call__(self, x, goal, obstacles):
        # The first input change is measured from the current attitude, which
        # makes the law a function of the measured state only.
        self.u0 = np.asarray(x[4:6], float)
        O = np.tile(FAR, (M_MAX, 1))
        if len(obstacles):
            near = np.argsort(np.hypot(*(obstacles[:, :2] - x[:2]).T) - obstacles[:, 2])[:M_MAX]
            O[:len(near)] = obstacles[near]
        par = np.concatenate([x, self.u0, goal, O.ravel()])
        sol = self.solver(x0=self._initial(x), p=par, **self.b)
        st = self.solver.stats()
        self.iters.append(st["iter_count"])
        w = np.asarray(sol["x"]).ravel()
        self.ok = bool(st["success"]) and np.all(np.isfinite(w))
        if self.ok:
            U = np.array([w[11 * k + 8:11 * k + 10] for k in range(self.c.N)])
            self.X_pred = np.array([w[11 * k:11 * k + 6] for k in range(self.c.N + 1)])
        else:                    # fall back to the shifted previous plan
            self.fails += 1
            U = np.zeros((self.c.N, 2)) if self.guess is None else np.vstack(
                [self.guess[1:], np.zeros(2)])
        self.guess = U           # control period is half a stage: reuse unshifted
        return np.clip(U[0], -self.p.u_max, self.p.u_max)


class APF:
    """Khatib-style potential field giving a desired acceleration."""

    def __init__(self, params=QuadParams(), kp=1.2, kd=1.9, eta=1.2, d0=1.2):
        self.p, self.kp, self.kd, self.eta, self.d0 = params, kp, kd, eta, d0

    def reset(self):
        pass

    def __call__(self, x, goal, obstacles):
        e = goal - x[:2]
        n = np.linalg.norm(e)
        v_des = e * min(self.kp / self.kd, 2.0 / max(n, 1e-6))
        a = self.kd * (v_des - x[2:4])
        for ox, oy, r in obstacles:
            d_vec = x[:2] - np.array([ox, oy])
            c = np.linalg.norm(d_vec)
            d = max(c - r - self.p.radius, 0.05)
            if d < self.d0:
                a = a + self.eta * (1 / d - 1 / self.d0) / d ** 2 * d_vec / c
        return np.clip(np.array([-np.arctan(a[1] / G), np.arctan(a[0] / G)]),
                       -self.p.u_max, self.p.u_max)
