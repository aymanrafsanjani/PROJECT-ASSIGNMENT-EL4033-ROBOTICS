# Quadrotor goal reaching with static obstacle avoidance in 2D environments

EL4033 Robotics project (2026-2027/I). A quadrotor flying at constant altitude must
reach a goal without touching circular static obstacles. Two approaches are
compared on identical maps, sensors and metrics:

- **Classical:** nonlinear model predictive control (NMPC), plus a variant with
  discrete-time control barrier functions (NMPC-DCBF).
- **Deep learning:** a Deep Sets policy that imitates the NMPC-DCBF expert with
  DAgger, plus a variant with a CBF safety filter (DS+CBF).

Baselines and ablations: artificial potential field (APF), behaviour cloning
(DS-BC), sum pooling (DS-sum) and a flat MLP of the same size.

![Trajectories](results/figures/trajectories.png)

- Report: `report/report.pdf`
- Video: <!-- TODO: YouTube link -->

## 1. Environment

Python 3.10 or newer on Linux, Windows or macOS. No GPU is needed. All solvers
(FATROP, IPOPT) ship inside the CasADi wheel.

```bash
git clone https://github.com/aymanrafsanjani/PROJECT-ASSIGNMENT-EL4033-ROBOTICS.git
cd PROJECT-ASSIGNMENT-EL4033-ROBOTICS
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If the FATROP plugin is missing on your platform, set
`solver: str = "ipopt"` in `NMPCConfig` (`src/classical.py`). It solves the same
problem more slowly.

## 2. Quick start

The trained models are in `models/`, so this works right after installation:

```bash
python src/demo.py                       # NMPC and Deep Sets on one map -> demo.gif
python src/demo.py --map 7 --condition wind
```

## 3. Reproduce the results

Run from the repository root:

| Step | Command | Output |
|---|---|---|
| 1. Expert data | `python src/train.py data` | `data/train.npz`, `data/val.npz` |
| 2. Training | `sh src/run_training.sh` (Linux/macOS) | `models/*.pt`, `models/*.json` |
| 3. Evaluation | `python src/evaluate.py` | `results/episodes.csv` |
| 4. Analysis | `python src/analysis.py` | `results/analysis.json` |
| 5. Figures, tables | `python src/figures.py` | `results/figures/`, `results/*.tex` |

On Windows, train one model at a time instead of step 2, for each `--kind` in
`ds_max`, `ds_sum`, `mlp` and each `--seed` in `0 1 2`:

```bash
python src/train.py dagger --kind ds_max --seed 0
python src/train.py bc --kind ds_max --seed 0
```

Steps 3 to 5 can be run without steps 1 and 2 because the trained models are
included. Everything is seeded. Computation times depend on the machine.

## 4. Configuration

| What | Where |
|---|---|
| Vehicle parameters, input and speed limits | `QuadParams` in `src/quad.py` |
| Simulation step, episode length, goal tolerance | `SimConfig` in `src/quad.py` |
| NMPC horizon, weights, margin, DCBF gamma, solver | `NMPCConfig` in `src/classical.py` |
| Network size and pooling | `DeepSets`, `FlatMLP` in `src/learned.py` |
| Data set size, DAgger iterations | constants at the top of `src/train.py` |
| Test conditions (wind, noise, mismatch) | `CONDITIONS` in `src/evaluate.py` |

## 5. Code structure

```
src/
  quad.py        model, random maps, closed-loop simulator, metrics
  classical.py   NMPC / NMPC-DCBF (CasADi), APF baseline
  learned.py     Deep Sets, flat MLP, training loop, CBF safety filter
  train.py       expert data, behaviour cloning, DAgger
  evaluate.py    test sets, conditions, batch evaluation
  analysis.py    stability, wind offset, Lipschitz, timing, horizon sweep
  figures.py     figures and tables of the report
  demo.py        animated comparison on one map
data/            expert data set (compressed)
models/          trained weights (.pt) and training logs (.json)
results/         per-episode results, summaries and figures
videos/          short animations of single episodes
report/          IEEE report (LaTeX source and PDF)
```

Data flow: `quad.make_scenario` creates a map, a controller is any object with
`reset()` and `__call__(x, goal, obstacles) -> [phi_cmd, theta_cmd]`, and
`quad.simulate` runs the episode and returns the trajectory and metrics. To test
your own controller, write a class with these two methods and pass it to
`simulate`.

## 6. Conventions

- State `[px, py, vx, vy, phi, theta]`, input `[phi_cmd, theta_cmd]`, SI units, radians.
- Obstacles are rows `[x, y, radius]`.
- Training, validation and test maps come from separate random seeds.

## 7. Build the report

```bash
cd report && latexmk -pdf report.tex
```

The folder is self-contained, so it can also be uploaded to Overleaf as a project.
