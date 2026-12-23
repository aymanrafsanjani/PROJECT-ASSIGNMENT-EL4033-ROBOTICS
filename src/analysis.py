"""Numerical companion of the mathematical analysis -> results/analysis.json"""
import json, time
import numpy as np
import torch
from scipy.optimize import least_squares
from classical import APF, NMPC, NMPCConfig
from evaluate import RES, load_policy, maps, trap_scenario
from learned import P, SafetyFilter, features
from quad import Condition, make_scenario, rk4, simulate

DT = 0.05


def jac(f, x, eps=1e-4):
    return np.array([(f(x + eps * e) - f(x - eps * e)) / (2 * eps) for e in np.eye(len(x))]).T


def fresh(ctrl):
    def u(x, goal, obs):
        ctrl.reset()
        return ctrl(x, goal, obs)
    return u


def closed_loop(u_fun, goal, obs, xe):
    """Gain K = du/dx and spectral radius of the sampled closed loop at xe."""
    def step(x):
        u = u_fun(x, goal, obs)
        for _ in range(5):
            x = rk4(x, u, DT / 5, P)
        return x
    return jac(lambda x: u_fun(x, goal, obs), xe), max(abs(np.linalg.eigvals(jac(step, xe))))


def local_analysis(u_fun, scens):
    """Rest point (v = 0, attitude = 0, u = 0), stability and predicted wind offset."""
    off, rad, stiff = [], [], []
    for sc in scens:
        g, o = sc["goal"], sc["obstacles"]
        def res(p):
            return u_fun(np.r_[g + p, np.zeros(4)], g, o) * 50
        best = least_squares(res, np.zeros(2), diff_step=1e-3)
        e = best.x
        if np.abs(best.fun).max() > 1e-2:
            continue
        K, r = closed_loop(u_fun, g, o, np.r_[g + e, np.zeros(4)])
        off.append(np.linalg.norm(e)); rad.append(r)
        # steady state under wind w along x: e = (w/g)(1 - dth/dtheta)/(-dth/dpx)
        stiff.append((1 - K[1, 5]) / (-K[1, 0]) / 9.81)
    return dict(n=len(off), offset_mean=float(np.mean(off)), offset_max=float(np.max(off)),
                rho_mean=float(np.mean(rad)), rho_max=float(np.max(rad)),
                wind_gain=float(np.mean(stiff)))


def timing(ctrl, m, n_ep=8):
    rng, T = np.random.default_rng(5), []
    for i in range(n_ep):
        T.append(simulate(ctrl, make_scenario(rng, m), seed=i, stop_on_collision=False)["solve_time"])
    T = np.concatenate(T) * 1e3
    return [float(np.median(T)), float(np.percentile(T, 99))]


def rate(ctrl, scens, cond=Condition()):
    R = [simulate(ctrl, s, cond=cond, seed=i) for i, s in enumerate(scens)]
    return (float(np.mean([r["outcome"] == "success" for r in R])),
            float(np.mean([r["outcome"] == "collision" for r in R])), R)


def main():
    torch.set_num_threads(1)
    std = maps("std")
    pols = [load_policy("dagger", "ds_max", s) for s in range(3)]
    out = {}

    out["local"] = {"NMPC": local_analysis(fresh(NMPC(cfg=NMPCConfig(gamma=0.3))), std[:40])}
    for s, (pi, _) in enumerate(pols):
        out["local"][f"DS{s}"] = local_analysis(pi, std[:40])
    print(out["local"], flush=True)

    # wind sweep: steady offset, constant wind only
    out["wind"] = {}
    far = [dict(s, x0=np.r_[s["goal"] - [0.5, 0], np.zeros(4)]) for s in std[:20]]
    for w in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        c = Condition(wind=w)
        row = {}
        for name, ctrls in (("NMPC", [NMPC()]), ("DS", [p for p, _ in pols])):
            row[name] = float(np.mean([r["final_error"] for k in ctrls for r in rate_long(k, far, c)]))
        out["wind"][w] = row
    print(out["wind"], flush=True)

    # Lipschitz constants with respect to obstacle features
    lips = []
    for pi, net in pols:
        sn = lambda seq: float(np.prod([np.linalg.norm(W, 2) for W, _ in seq]))
        g_all = []
        for sc in std[:100]:
            r = simulate(pi, sc)
            for x in r["X"][::10]:
                s, o = features(x, sc["goal"], sc["obstacles"])
                o = torch.tensor(o[None], dtype=torch.float32, requires_grad=True)
                y = net(torch.tensor(s[None], dtype=torch.float32), o,
                        torch.ones(1, o.shape[1], dtype=torch.bool))
                G2 = [torch.autograd.grad(y[0, i], o, retain_graph=True)[0].reshape(-1) for i in (0, 1)]
                g_all.append(float(torch.linalg.matrix_norm(torch.stack(G2), 2)))
        lips.append(dict(L_phi=sn(pi.phi), L_rho=sn(pi.rho), local_median=float(np.median(g_all)),
                         local_max=float(np.max(g_all))))
    out["lipschitz"] = lips

    # permutation test
    rng, d = np.random.default_rng(0), 0.0
    for sc in std[:100]:
        o = sc["obstacles"]
        for pi, _ in pols:
            d = max(d, np.abs(pi(sc["x0"], sc["goal"], o)
                              - pi(sc["x0"], sc["goal"], o[rng.permutation(len(o))])).max())
    out["permutation_max_diff_rad"] = float(d)

    # closed-loop imitation error: teacher queried on states visited by the student
    out["imitation"] = {}
    for mode in ("bc", "dagger"):
        e = []
        for s in range(3):
            pi = load_policy(mode, "ds_max", s)[0]
            t = NMPC(cfg=NMPCConfig(gamma=0.3))
            for i, sc in enumerate(std[:50]):
                r = simulate(pi, sc, expert=t, seed=i)
                e.append((r["U"][:len(r["expert"])] - r["expert"]) ** 2)
        out["imitation"][mode] = float(np.rad2deg(np.sqrt(np.concatenate(e).mean())))
    print(out["lipschitz"], out["imitation"], flush=True)

    # computation time against obstacle count
    ctr = {"NMPC": NMPC(), "NMPC (IPOPT)": NMPC(cfg=NMPCConfig(solver="ipopt")),
           "DS": pols[0][0], "DS+CBF": SafetyFilter(pols[0][0]), "APF": APF()}
    out["timing"] = {k: {m: timing(c, m) for m in (1, 2, 4, 6, 8, 10, 12)} for k, c in ctr.items()}
    print(out["timing"], flush=True)

    # NMPC horizon
    rng = np.random.default_rng(44)
    traps = [trap_scenario(rng) for _ in range(30)]
    out["horizon"] = {}
    for N in (3, 5, 7, 10, 15, 20, 30, 40, 50):
        c = NMPC(cfg=NMPCConfig(N=N))
        a, col, R = rate(c, std[:100])
        b, _, _ = rate(c, traps)
        ms = np.concatenate([r["solve_time"] for r in R]) * 1e3
        out["horizon"][N] = dict(success=a, collision=col, trap=b, ms=float(np.median(ms)),
                                 time=float(np.mean([r["time"] for r in R if r["outcome"] == "success"] or [np.nan])))
        print(N, out["horizon"][N], flush=True)
    (RES / "analysis.json").write_text(json.dumps(out, indent=1))


def rate_long(ctrl, scens, cond):
    from quad import SimConfig
    return [simulate(ctrl, s, cond=cond, seed=i, cfg=SimConfig(t_max=8.0, hold=99.0))
            for i, s in enumerate(scens)]


if __name__ == "__main__":
    main()
