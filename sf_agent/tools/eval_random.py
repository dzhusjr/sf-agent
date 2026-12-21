"""Random baseline: uniform over the 26 actions, same environment and protocol as tools/eval_all.py --all-opponents.

  python tools/eval_random.py --rounds 100 --seeds 3 --workers 14 -o figures/eval_random.csv      # needs the ROM
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
ALL = ["ryu", "honda", "chunli", "zangief", "guile", "ken", "vega", "sagat", "bison", "blanka", "dhalsim", "balrog"]


class RandomAgent:
    def __init__(self, n_actions, seed):
        import numpy as np
        self.n, self.rng = n_actions, np.random.default_rng(seed)

    def predict(self, obs, deterministic=False):
        return self.rng.integers(self.n, size=1), None


def one(job):
    name, seed, rounds = job
    os.chdir(ROOT)
    from sf.agent import play_rounds
    from sf.config import load_config
    from sf.envs import make_vec_env
    from sf.envs.common import wilson_ci
    cfg = load_config("configs/final_prio.yaml")
    cfg["env"]["retro"]["state_paths"] = [f"states/{name if name == 'hard_guile' else 'ryu_vs_' + name}.state"]
    venv = make_vec_env(cfg["env"], 1, start_rank=seed)
    r = play_rounds(RandomAgent(venv.action_space.n, [seed, sum(map(ord, name))]), venv, rounds, False, False)
    venv.close()
    lo, hi = wilson_ci(r["won"], r["rounds"])
    return {"run": "random", "seed": f"seed{seed}", "set": name, "won": r["won"], "rounds": r["rounds"],
            "win_rate": round(r["win_rate"], 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("-o", "--out", default="figures/eval_random.csv")
    args = ap.parse_args()
    jobs = [(n, s, args.rounds) for s in range(args.seeds) for n in ALL + ["hard_guile"]]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = []
        for r in ex.map(one, jobs):
            rows.append(r)
            print(r["seed"], r["set"], r["won"], "/", r["rounds"], flush=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mean = lambda names: sum(r["win_rate"] for r in rows if r["set"] in names) / sum(r["set"] in names for r in rows)
    for n in ALL + ["hard_guile"]:
        print(f"{n:11s} {mean([n]):.3f}")
    print(f"training opponents {mean(ALL[:9]):.3f}   held-out {mean(ALL[9:]):.3f}")


if __name__ == "__main__":
    main()
