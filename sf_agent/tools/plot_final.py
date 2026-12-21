"""Figures for the final run: the 3 final configs against the older models.

  python tools/plot_final.py --eval figures/eval_all_models.csv --logs runs_final runs_small -o figures

--eval  concatenated eval_summary.csv files of tools/eval_all.py --all-opponents (same rounds for every model)
--logs  folders with <run>/seed*/progress.csv, for the learning curves
Writes final_learning_curves.png, final_overall.png, win_rate_per_opponent_final.png, final_heatmap.png.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TRAIN = ["chunli", "zangief", "honda", "guile", "vega", "bison", "ken", "ryu", "sagat"]
HELD = ["dhalsim", "blanka", "balrog"]
NAMES = {"chunli": "Chun-Li", "hard_guile": "Guile (hard)"}
LABEL = {"final_prio_fast": "Final + prio + higher LR", "final_prio": "Final + prio", "final": "Final (new inputs)",
         "ppo_mlp": "PPO-MLP (start model)", "ppo_mlp_20M_lw": "PPO-MLP 20M, loss-weighted", "ppo_mlp_vel": "PPO-MLP + velocity",
         "ppo_mlp_curriculum": "PPO-MLP curriculum", "lstm": "LSTM", "lstm_aux": "LSTM + threat head", "ppo_cnn": "CNN (pixels)", "random": "Random moves"}
NEW = ["final_prio_fast", "final_prio", "final"]
COLOR = {"final_prio_fast": "#257de0", "final_prio": "#f47230", "final": "#00b894", "ppo_mlp": "#8c8c8c",
         "ppo_mlp_20M_lw": "#191919"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 12})


def read_eval(path):
    d = defaultdict(dict)                     # d[run][seed, set] = win rate
    with open(path) as fh:
        for r in csv.DictReader(fh):
            d[r["run"]][r["seed"], r["set"]] = int(r["won"]) / int(r["rounds"])
    return d


def per_seed(ev, run, sets):
    """Mean over `sets` (each opponent counts the same), one value per seed."""
    seeds = sorted({s for s, _ in ev[run]})
    return np.array([np.mean([ev[run][s, o] for o in sets]) for s in seeds])


def curve(path):
    """Rolling win rate averaged over the 9 opponents (independent of how often each one is sampled)."""
    xs, ys = [], []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            v = [float(x) for k, x in r.items() if k.startswith("opp/") and x]
            if len(v) == 9 and r.get("time/total_timesteps"):
                xs.append(float(r["time/total_timesteps"]) / 1e6)
                ys.append(np.mean(v))
    return np.array(xs), np.array(ys)


def learning_curves(logs, out):
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    for run in NEW + ["ppo_mlp_20M_lw"]:
        paths = [p for d in logs for p in sorted(glob.glob(os.path.join(d, run, "seed*", "progress.csv")))]
        cs = [c for c in map(curve, paths) if len(c[0])]
        if not cs:
            continue
        grid = np.linspace(max(c[0][0] for c in cs), min(c[0][-1] for c in cs), 200)
        w = 25
        ys = np.stack([np.interp(grid, x, np.convolve(np.pad(y, (w - 1, 0), mode="edge"), np.ones(w) / w, "valid"))
                       for x, y in cs])
        ax.fill_between(grid, ys.min(0), ys.max(0), color=COLOR[run], alpha=0.12, lw=0)
        tag = f"{len(cs)} seeds" if len(cs) > 1 else "1 seed, from scratch"
        ax.plot(grid, ys.mean(0), color=COLOR[run], lw=2, label=f"{LABEL[run]} ({tag})")
    ax.set(xlabel="environment steps in this run (millions)", ylabel="training win rate, mean of 9 opponents",
           xlim=(0, 20.2), ylim=(0, 1), title="Learning curves (line = mean of seeds, band = min to max)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "final_learning_curves.png"))


def overall(ev, out):
    runs = sorted((r for r in LABEL if r in ev), key=lambda r: per_seed(ev, r, TRAIN).mean())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.44 * len(runs) + 1.5), dpi=200, sharey=True)
    for ax, sets, title in [(axes[0], TRAIN, "9 training opponents"), (axes[1], HELD, "3 opponents never seen in training")]:
        for i, r in enumerate(runs):
            v = per_seed(ev, r, sets)
            ax.barh(i, v.mean(), height=0.6, color="#257de0" if r in NEW else "#bdbdbd")
            if len(v) > 1:
                ax.scatter(v, np.full(len(v), i), s=16, color=INK, edgecolor="white", lw=0.8, zorder=3)
            ax.text(max(v.max(), v.mean()) + 0.02, i, f"{v.mean():.2f}", va="center", fontsize=9)
        ax.set(xlim=(0, 1.08), xlabel="round win rate", title=title)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    n = {r: len(per_seed(ev, r, TRAIN)) for r in runs}
    axes[0].set_yticks(range(len(runs)), [f"{LABEL[r]} ({n[r]} seed{'s' if n[r] > 1 else ''})" for r in runs])
    fig.text(0.995, 0.005, "blue = new models, gray = older models, dots = single seeds", ha="right", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(out, "final_overall.png"))


def opponents(ev, out):
    runs = NEW + ["ppo_mlp"]
    rate = {(r, o): per_seed(ev, r, [o]) for r in runs for o in TRAIN + HELD + ["hard_guile"]}
    order = sorted(TRAIN + HELD, key=lambda o: -rate[runs[0], o].mean()) + ["hard_guile"]
    fig, ax = plt.subplots(figsize=(10, 8.6), dpi=200)
    h = 0.2
    for j, r in enumerate(runs):
        y = np.arange(len(order)) + (j - 1.5) * h
        ax.barh(y, [rate[r, o].mean() for o in order], height=h * 0.86, color=COLOR[r],
                label=f"{LABEL[r]} ({len(rate[r, order[0]])} seed{'s' if len(rate[r, order[0]]) > 1 else ''})")
        for yy, o in zip(y, order):
            v = rate[r, o]
            if len(v) > 1:
                ax.scatter(v, np.full(len(v), yy), s=7, color=INK, edgecolor="white", lw=0.4, zorder=3)
            if r in (runs[0], "ppo_mlp"):
                ax.text(v.max() + 0.012, yy, f"{v.mean():.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(order)), [NAMES.get(o, o.capitalize()) + ("*" if o in HELD else "") for o in order])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.07), xlabel="round win rate (100 rounds per seed, dots = single seeds)",
           title="Win rate per CPU opponent (* = held out from training)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=9, ncols=2, loc="upper center", bbox_to_anchor=(0.45, -0.07))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "win_rate_per_opponent_final.png"))


def heatmap(ev, out):
    runs = sorted((r for r in LABEL if r in ev), key=lambda r: -per_seed(ev, r, TRAIN).mean())
    cols = TRAIN + HELD + ["hard_guile"]
    m = np.array([[per_seed(ev, r, [o]).mean() for o in cols] for r in runs])
    fig, ax = plt.subplots(figsize=(11, 0.46 * len(runs) + 1.6), dpi=200)
    ax.imshow(m, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if m[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(cols)), [NAMES.get(o, o.capitalize()).replace(" ", "\n") + ("*" if o in HELD else "") for o in cols])
    ax.set_yticks(range(len(runs)), [LABEL[r] for r in runs])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for x in (len(TRAIN) - 0.5, len(TRAIN) + len(HELD) - 0.5):
        ax.axvline(x, color="white", lw=5)
    ax.axhline(sum(r in NEW for r in runs) - 0.5, color="white", lw=5)
    ax.set_title("Round win rate, all models x all opponents (* = held out from training)", pad=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "final_heatmap.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="figures/eval_all_models.csv")
    ap.add_argument("--logs", nargs="+", default=["runs_final", "runs_small"])
    ap.add_argument("-o", "--out", default="figures")
    args = ap.parse_args()
    ev = read_eval(args.eval)
    learning_curves(args.logs, args.out)
    overall(ev, args.out)
    opponents(ev, args.out)
    heatmap(ev, args.out)
    for r in sorted((r for r in LABEL if r in ev), key=lambda r: -per_seed(ev, r, TRAIN).mean()):
        a, b = per_seed(ev, r, TRAIN), per_seed(ev, r, HELD)
        print(f"{r:20s} train {a.mean():.3f} {np.round(a, 3)}  held-out {b.mean():.3f} {np.round(b, 3)}")


if __name__ == "__main__":
    main()
