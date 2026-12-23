"""Generate expert data and train policies.

  python src/train.py data                     # expert demonstrations
  python src/train.py dagger --kind ds_max --seed 0
  python src/train.py bc     --kind ds_max --seed 0
kinds: ds_max, ds_sum, mlp
"""
import argparse, json, pathlib, shutil, sys, time
from multiprocessing import Pool
import numpy as np
import torch
from classical import NMPC, NMPCConfig
from learned import Dataset, NumpyPolicy, fit, make_net, rmse_deg
from quad import make_scenario, make_test_set, simulate

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
N_BC, N_INIT, N_ITER, N_PER = 1400, 400, 6, 300   # episodes
LABEL_EVERY = 2     # DAgger queries the expert every 2nd control step
JIT = sys.platform == "linux" and shutil.which("gcc") is not None
SEED_TRAIN, SEED_VAL, SEED_DAGGER = 10_000, 500_000, 1_000_000


def scen_from_seed(seed):
    rng = np.random.default_rng(seed)
    sc = make_scenario(rng, int(rng.integers(3, 9)))
    sc["x0"][2:4] = rng.uniform(-1, 1, 2)            # random initial velocity
    return sc


def teacher():
    """The expert is NMPC-DCBF: it reacts earlier and leaves more clearance than
    plain NMPC, so small imitation errors do not immediately cause a collision."""
    return NMPC(cfg=NMPCConfig(gamma=0.3, jit=JIT))


def demo(seed):
    global _exp
    if "_exp" not in globals():
        _exp = teacher()
    sc = scen_from_seed(seed)
    r = simulate(_exp, sc)
    n = len(r["U"])
    return r["X"][:n], sc["goal"], sc["obstacles"], r["U"], r["outcome"], _exp.fails


def make_data():
    DATA.mkdir(exist_ok=True)
    for name, s0, n in [("train", SEED_TRAIN, N_BC), ("val", SEED_VAL, 200)]:
        with Pool(2) as p:
            out = p.map(demo, range(s0, s0 + n), chunksize=20)
        ds = Dataset(); ends = []
        for x, g, o, u, oc, _ in out:
            ds.add(x, g, o, u); ends.append(len(ds))
        x, g, O, K, u = ds.arrays()
        np.savez_compressed(DATA / f"{name}.npz", x=x.astype("f4"), g=g.astype("f4"),
                            O=O.astype("f4"), K=K, u=u.astype("f4"), ends=ends)
        print(name, len(ds), "samples; outcomes",
              {k: sum(r[4] == k for r in out) for k in ("success", "collision", "timeout")},
              "solver failures", sum(r[5] for r in out))


def load(name, episodes=None):
    z = np.load(DATA / f"{name}.npz")
    n = z["ends"][episodes - 1] if episodes else len(z["x"])
    ds = Dataset()
    ds.parts.append(tuple(z[k][:n].astype(float) if k != "K" else z[k][:n] for k in "xgOKu"))
    return ds


def success(net, scens):
    pol = NumpyPolicy(net)
    out = [simulate(pol, s)["outcome"] for s in scens]
    return [out.count(k) / len(out) for k in ("success", "collision", "timeout")]


def train(mode, kind, seed):
    torch.set_num_threads(1); torch.manual_seed(seed)
    MODELS.mkdir(exist_ok=True)
    net, val = make_net(kind), load("val").tensors()
    vs = make_test_set(777, 100, 3, 8)
    log, t0 = [], time.time()

    def record(it, ds, loss):
        log.append(dict(iter=it, samples=len(ds), loss=float(np.mean(loss[-200:])),
                        val_rmse_deg=rmse_deg(net, val), val=success(net, vs),
                        wall=time.time() - t0))
        print(mode, kind, seed, log[-1], flush=True)

    if mode == "bc":
        ds = load("train", N_BC)
        record(0, ds, fit(net, ds.tensors(), 16000, seed=seed))
    else:
        ds, exp = load("train", N_INIT), teacher()
        record(0, ds, fit(net, ds.tensors(), 4000, seed=seed))
        rng = np.random.default_rng(seed)
        for it in range(1, N_ITER + 1):
            pol, beta = NumpyPolicy(net), 0.5 ** it
            for e in range(N_PER):
                sc = scen_from_seed(SEED_DAGGER * (seed + 1) + it * 10_000 + e)
                r = simulate(pol, sc, expert=exp, beta=beta, label_every=LABEL_EVERY,
                             seed=int(rng.integers(1 << 31)))
                ds.add(r["xm"], sc["goal"], sc["obstacles"], r["expert"])
            last = it == N_ITER
            record(it, ds, fit(net, ds.tensors(), 12000 if last else 2500,
                               lr=1e-3 if last else 7e-4, seed=seed + it))
    name = f"{mode}_{kind}_s{seed}"
    torch.save(net.state_dict(), MODELS / f"{name}.pt")
    (MODELS / f"{name}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["data", "bc", "dagger"])
    a.add_argument("--kind", default="ds_max", choices=["ds_max", "ds_sum", "mlp"])
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    make_data() if a.mode == "data" else train(a.mode, a.kind, a.seed)
