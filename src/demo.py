"""Animate NMPC and Deep Sets side by side on one test map."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from evaluate import CONDITIONS, make_controller, maps
from quad import QuadParams, simulate


def animate(kind, idx, cond, out, methods=("NMPC", "DS-DAgger"), fps=20, dpi=110):
    sc = maps(kind)[idx]
    labels = {"DS-DAgger": "Deep Sets", "DS-BC": "Deep Sets, BC only", "DS+CBF": "Deep Sets + CBF filter"}
    colors = {"NMPC": "#257de0", "DS-DAgger": "#f47230", "DS-BC": "#6a4ce2", "DS+CBF": "#00b894"}
    runs = [simulate(make_controller(m), sc, cond=CONDITIONS[cond][0], seed=1) for m in methods]
    n = max(len(r["X"]) for r in runs) + fps
    fig, axs = plt.subplots(1, len(methods), figsize=(6.4 * len(methods), 5.4), squeeze=False)
    art = []
    for ax, m, r in zip(axs[0], methods, runs):
        for x, y, rad in sc["obstacles"]:
            ax.add_patch(plt.Circle((x, y), rad, color="#cfcfca", lw=0))
        ax.plot(*sc["goal"], "*", ms=18, color="#191919")
        ax.plot(*sc["x0"][:2], "o", ms=8, mfc="white", mec="#191919")
        ax.set(xlim=(-.5, 10.5), ylim=(-.5, 8.5), aspect="equal", xlabel="x [m]", ylabel="y [m]")
        ax.set_title(labels.get(m, m), fontsize=15, loc="left")
        line, = ax.plot([], [], "-", color=colors[m], lw=2.5)
        body = plt.Circle(sc["x0"][:2], QuadParams().radius, color=colors[m], alpha=.9)
        ax.add_patch(body)
        art.append((line, body, ax.text(10.3, 8.0, "", ha="right", fontsize=12), r))

    def frame(i):
        for line, body, txt, r in art:
            k = min(i, len(r["X"]) - 1)
            line.set_data(r["X"][:k + 1, 0], r["X"][:k + 1, 1])
            body.center = r["X"][k, :2]
            end = "  " + r["outcome"] if k == len(r["X"]) - 1 else ""
            txt.set_text(f"{k * 0.05:4.1f} s{end}")
        return []

    fig.tight_layout()
    FuncAnimation(fig, frame, frames=n, blit=False).save(out, fps=fps, dpi=dpi)
    plt.close(fig)
    print(out, [(m, r["outcome"], round(r["time"], 2)) for m, r in zip(methods, runs)])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--map", type=int, default=0)
    a.add_argument("--condition", default="nominal", choices=list(CONDITIONS))
    a.add_argument("--out", default="demo.gif")
    a = a.parse_args()
    animate(CONDITIONS[a.condition][1], a.map, a.condition, a.out)
