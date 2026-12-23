"""Closed-loop evaluation of every controller on identical maps.

  python src/evaluate.py          # all conditions -> results/episodes.csv
"""
import csv, json, pathlib, sys
from multiprocessing import Pool
import numpy as np
import torch
from classical import APF, NMPC, NMPCConfig
from learned import NumpyPolicy, SafetyFilter, make_net
from quad import Condition, make_scenario, make_test_set, simulate

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
N_MAPS = 300


def trap_scenario(rng):
    """Seven overlapping discs form a concave arc that opens toward the start."""
    start, goal = np.array([0.5, 4.0]), np.array([9.5, 4.0 + rng.uniform(-0.3, 0.3)])
    c, R = np.array([4.5 + rng.uniform(-0.5, 0.5), 4.0 + rng.uniform(-0.3, 0.3)]), 1.6
    ang = np.linspace(-1.2, 1.2, 7)
    obs = np.c_[c[0] + R * np.cos(ang), c[1] + R * np.sin(ang), np.full(7, 0.4)]
    return dict(x0=np.r_[start, np.zeros(4)], goal=goal, obstacles=obs)


NOISE = dict(pos_noise=0.03, vel_noise=0.05, att_noise=0.01, obs_noise=0.05)
CONDITIONS = {
    "nominal": (Condition("nominal"), "std"),
    "dense": (Condition("dense"), "dense"),
    "noise": (Condition("noise", **NOISE), "std"),
    "wind": (Condition("wind", wind=0.3, gust=0.3), "std"),
    "mismatch": (Condition("mismatch", tau_scale=1.6, k_scale=0.85, drag_scale=1.5), "std"),
    "combined": (Condition("combined", wind=0.6, gust=0.6, tau_scale=1.6, k_scale=0.85,
                           drag_scale=1.5, **NOISE), "dense"),
    "trap": (Condition("trap"), "trap"),
}


def maps(kind):
    if kind == "std":
        return make_test_set(42, N_MAPS, 3, 8)
    if kind == "dense":
        return make_test_set(43, N_MAPS, 9, 12)
    rng = np.random.default_rng(44)
    return [trap_scenario(rng) for _ in range(100)]


def load_policy(mode, kind, seed):
    net = make_net(kind)
    net.load_state_dict(torch.load(ROOT / "models" / f"{mode}_{kind}_s{seed}.pt"))
    return NumpyPolicy(net), net


LEARNED = {"DS-DAgger": ("dagger", "ds_max"), "DS-sum": ("dagger", "ds_sum"),
           "MLP": ("dagger", "mlp"), "DS-BC": ("bc", "ds_max"), "DS+CBF": ("dagger", "ds_max")}


def make_controller(name, seed=0):
    if name == "APF":
        return APF(kp=1.8, eta=1.2, d0=1.5)     # best of a 36-point grid on validation maps
    if name == "NMPC":
        return NMPC()
    if name == "NMPC-DCBF":
        return NMPC(cfg=NMPCConfig(gamma=0.3))
    pi = load_policy(*LEARNED[name], seed)[0]
    return SafetyFilter(pi) if name == "DS+CBF" else pi


KEYS = ["time", "path_ratio", "min_clearance", "final_error", "effort", "smooth"]


def job(a):
    name, seed, cname = a
    torch.set_num_threads(1)
    ctrl = make_controller(name, seed)
    cond, kind = CONDITIONS[cname]
    rows = []
    for i, sc in enumerate(maps(kind)):
        r = simulate(ctrl, sc, cond=cond, seed=i)
        rows.append([name, seed, cname, i, len(sc["obstacles"]), r["outcome"]]
                    + [round(r[k], 5) for k in KEYS]
                    + [round(float(np.mean(r["solve_time"])) * 1e3, 5), getattr(ctrl, "fails", 0)])
    return rows


def main():
    RES.mkdir(exist_ok=True)
    jobs = [(n, 0, c) for n in ("APF", "NMPC", "NMPC-DCBF") for c in CONDITIONS]
    jobs += [(n, s, c) for n in LEARNED for s in (0, 1, 2) for c in CONDITIONS]
    with Pool(2) as p, open(RES / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "condition", "map", "n_obs", "outcome"] + KEYS
                   + ["ms", "solver_fails"])
        for rows in p.imap(job, jobs):
            w.writerows(rows)
            ok = np.mean([r[5] == "success" for r in rows])
            print(rows[0][:3], f"success {ok:.3f}", flush=True)


if __name__ == "__main__":
    main()
