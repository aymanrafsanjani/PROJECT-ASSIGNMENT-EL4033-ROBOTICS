"""Figures for the report and slides -> results/figures/, plus summary.json and table.tex"""
import csv, json
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from classical import NMPC, NMPCConfig
from evaluate import CONDITIONS, RES, ROOT, load_policy, maps
from learned import P, SafetyFilter
from quad import simulate

FIG = RES / "figures"
BLUE, ORANGE, AQUA, YELL, VIOLET, INK, GREY = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#191919", "#666666")
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.linewidth": .6, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.labelcolor": INK, "legend.frameon": False,
                     "grid.color": "#e6e6e6", "grid.linewidth": .5, "pdf.fonttype": 42})
METHODS = ["APF", "NMPC", "NMPC-DCBF", "DS-BC", "MLP", "DS-sum", "DS-DAgger", "DS+CBF"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=.02, dpi=300)
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h


def summary():
    E = defaultdict(list)
    with open(RES / "episodes.csv") as f:
        for r in csv.DictReader(f):
            E[r["method"], r["condition"], int(r["seed"])].append(r)
    S = {}
    for m in METHODS:
        for c in CONDITIONS:
            rows = [E[m, c, s] for s in range(3) if (m, c, s) in E]
            frac = lambda k: [100 * np.mean([r["outcome"] == k for r in R]) for R in rows]
            suc = frac("success")
            ok = [r for R in rows for r in R if r["outcome"] == "success"]
            val = lambda k, R=ok: float(np.mean([float(r[k]) for r in R])) if R else None
            std = lambda k, R=ok: float(np.std([float(r[k]) for r in R])) if R else None
            S.setdefault(m, {})[c] = dict(
                seeds=len(rows), n=len(rows[0]), success=float(np.mean(suc)), success_sd=float(np.std(suc, ddof=1)) if len(suc) > 1 else 0,
                ci=[100 * float(v) for v in wilson(suc[0] / 100 * len(rows[0]), len(rows[0]))] if len(rows) == 1 else None,
                collision=float(np.mean(frac("collision"))), timeout=float(np.mean(frac("timeout"))),
                collision_sd=float(np.std(frac("collision"), ddof=1)) if len(rows) > 1 else 0,
                time=val("time"), time_sd=std("time"), path=val("path_ratio"), path_sd=std("path_ratio"),
                clearance=val("min_clearance"), clearance_sd=std("min_clearance"),
                clearance_p5=float(np.percentile([float(r["min_clearance"]) for r in ok], 5)) if ok else None,
                effort=val("effort"), effort_sd=std("effort"), smooth=val("smooth"),
                fails=sum(int(r["solver_fails"]) for R in rows for r in R))
    # paired comparison on maps solved by both
    for a, b in (("DS-DAgger", "NMPC"), ("DS-DAgger", "NMPC-DCBF")):
        d = defaultdict(list)
        for s in range(3):
            for ra, rb in zip(E[a, "nominal", s], E[b, "nominal", 0]):
                if ra["outcome"] == rb["outcome"] == "success":
                    for k in ("time", "path_ratio"):
                        d[k].append(float(ra[k]) / float(rb[k]) - 1)
        S.setdefault("paired", {})[f"{a} vs {b}"] = {k: 100 * float(np.mean(v)) for k, v in d.items()}
    (RES / "summary.json").write_text(json.dumps(S, indent=1))
    return S


def draw_map(ax, sc, title):
    for x, y, r in sc["obstacles"]:
        ax.add_patch(plt.Circle((x, y), r, color="#d9d9d6", lw=0))
    ax.plot(*sc["x0"][:2], "o", ms=5, mfc="white", mec=INK, mew=1, zorder=5)
    ax.plot(*sc["goal"], "*", ms=9, color=INK, zorder=5)
    ax.set(xlim=(-.4, 10.6), ylim=(-.4, 8.4), aspect="equal", xticks=[0, 5, 10], yticks=[0, 4, 8])
    ax.set_title(title, fontsize=8, loc="left")


def trajectories():
    ctr = [("NMPC", NMPC(), BLUE, "-"), ("Deep Sets (BC)", load_policy("bc", "ds_max", 0)[0], VIOLET, ":"),
           ("Deep Sets (DAgger)", load_policy("dagger", "ds_max", 0)[0], ORANGE, "--")]
    std, dense, trap = maps("std"), maps("dense"), maps("trap")
    m8 = [s for s in std if len(s["obstacles"]) == 8]
    pick = [(m8[0], "(a) Nominal, 8 obstacles", "nominal"), (m8[3], "(b) Wind and gusts", "wind"),
            (next(s for s in dense if len(s["obstacles"]) == 12), "(c) Dense, 12 obstacles", "dense"),
            (trap[0], "(d) Concave trap", "trap")]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.75), sharey=True)
    for ax, (sc, t, c) in zip(axs, pick):
        draw_map(ax, sc, t)
        for name, k, col, ls in ctr:
            r = simulate(k, sc, cond=CONDITIONS[c][0], seed=1)
            ax.plot(r["X"][:, 0], r["X"][:, 1], ls, color=col, lw=1.4, label=name)
            if r["outcome"] == "collision":
                ax.plot(*r["X"][-1, :2], "x", color=col, ms=6, mew=1.6, zorder=6)
        ax.set_xlabel("$p_x$ [m]", labelpad=1)
    axs[0].set_ylabel("$p_y$ [m]")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.12))
    fig.subplots_adjust(wspace=.08)
    save(fig, "trajectories")


def learning():
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ends = {}
    for kind, lab, col, mk in (("ds_max", "Deep Sets, max", ORANGE, "o"), ("ds_sum", "Deep Sets, sum", AQUA, "s"),
                               ("mlp", "Flat MLP", BLUE, "^")):
        L = [json.loads((ROOT / "models" / f"dagger_{kind}_s{s}.json").read_text()) for s in range(3)]
        n = np.mean([[r["samples"] for r in l] for l in L], 0) / 1e3
        y = 100 * np.array([[r["val"][0] for r in l] for l in L])
        ax.fill_between(n, y.min(0), y.max(0), color=col, alpha=.15, lw=0)
        ax.plot(n, y.mean(0), "-" + mk, color=col, lw=1.5, ms=4, label=lab)
    B = [json.loads((ROOT / "models" / f"bc_ds_max_s{s}.json").read_text())[0] for s in range(3)]
    ax.plot([b["samples"] / 1e3 for b in B], [100 * b["val"][0] for b in B], "D", color=VIOLET, ms=4,
            ls="none", label="Deep Sets, BC only")
    ax.set(xlabel="Expert labels [thousands]", ylabel="Validation success [%]", ylim=(-3, 103))
    ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, 1.32), ncol=2)
    save(fig, "learning")


def sweeps():
    A = json.loads((RES / "analysis.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.75))
    a = ax[0]
    for k, col, mk in (("NMPC (IPOPT)", VIOLET, "v"), ("NMPC", BLUE, "o"), ("DS+CBF", AQUA, "s"), ("DS", ORANGE, "^")):
        T = A["timing"][k]; M = [int(m) for m in T]
        a.plot(M, [T[str(m)][0] for m in M], "-" + mk, color=col, lw=1.4, ms=3.5,
               label={"NMPC": "NMPC (FATROP)", "DS": "Deep Sets"}.get(k, k))
    a.axhline(50, color=GREY, lw=.8, ls="--"); a.text(12, 56, "control period", ha="right", fontsize=7, color=GREY)
    a.set(yscale="log", xlabel="Number of obstacles $M$", ylabel="Median time per step [ms]", ylim=(.02, 150))
    a.legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.33), columnspacing=.8, handlelength=1.6)
    a.set_title("(a)", loc="left", fontsize=8, x=-.2)
    b, W = ax[1], A["wind"]; w = [float(k) for k in W]
    for k, col, mk, key in (("NMPC", BLUE, "o", ["NMPC"]), ("DS", ORANGE, "^", ["DS0", "DS1", "DS2"])):
        b.plot(w, [100 * W[str(v)][k] for v in w], mk, color=col, ms=4, label={"DS": "Deep Sets"}.get(k, k))
        g = np.mean([A["local"][q]["wind_gain"] for q in key]); o = np.mean([W["0.0"][k]])
        b.plot(w, [100 * (g * v) for v in w], "-", color=col, lw=1)
    b.axhline(15, color=GREY, lw=.8, ls="--"); b.text(0, 16, "goal tolerance", fontsize=7, color=GREY, va="bottom")
    b.set(xlabel="Constant wind [m/s$^2$]", ylabel="Steady-state error [cm]")
    b.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=2); b.set_title("(b)", loc="left", fontsize=8, x=-.2)
    c, H = ax[2], A["horizon"]; T = [int(k) * .1 for k in H]
    c.plot(T, [100 * v["success"] for v in H.values()], "-o", color=BLUE, lw=1.4, ms=4, label="Nominal maps")
    c.plot(T, [100 * v["trap"] for v in H.values()], "--s", color=VIOLET, lw=1.4, ms=4, label="Concave trap")
    c.set(xlabel="NMPC horizon $N\\Delta t$ [s]", ylabel="Success [%]", ylim=(-4, 104))
    c.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=2); c.set_title("(c)", loc="left", fontsize=8, x=-.2)
    for q in ax:
        q.grid(axis="y"); q.set_axisbelow(True)
    fig.subplots_adjust(wspace=.38)
    save(fig, "sweeps")


def table(S):
    pm = lambda r, k: (f"{r[k]:.1f}" + (f"$\\,\\pm\\,${r[k + '_sd']:.1f}" if r["seeds"] > 1 else ""))
    L = []
    for m in METHODS:
        if m == "DS-BC":
            L.append("\\midrule")
        L.append(" & ".join([m.replace("DS-DAgger", "\\textbf{DS-DAgger}").replace("NMPC-", "NMPC-")]
                            + [pm(S[m][c], "success") for c in CONDITIONS]) + r" \\")
    (RES / "table_success.tex").write_text("\n".join(L) + "\n")
    L = []
    for m in METHODS:
        r = S[m]["nominal"]
        if m == "DS-BC":
            L.append("\\midrule")
        f = lambda k, d: f"{r[k]:.{d}f}$\\,\\pm\\,${r[k + '_sd']:.{d}f}"
        L.append(" & ".join([m, f"{r['collision']:.1f}", f("time", 2), f("path", 3), f("clearance", 2),
                             f("effort", 3)]) + r" \\")
    (RES / "table_quality.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    table(summary()); learning(); trajectories(); sweeps()
    # copies next to the LaTeX source, so report/ can be compiled on its own
    import shutil
    (ROOT / "report" / "figures").mkdir(parents=True, exist_ok=True)
    for f in FIG.glob("*.pdf"):
        shutil.copy(f, ROOT / "report" / "figures")
    for f in RES.glob("table_*.tex"):
        shutil.copy(f, ROOT / "report")
