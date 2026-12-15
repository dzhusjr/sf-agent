from __future__ import annotations

import os
import time
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .agent import play_rounds
from .envs.common import wilson_ci


class WinRateEval(BaseCallback):
    """Every `every` env steps: play `rounds` rounds with the policy on a
    separate env, log eval/win_rate (+95% Wilson CI) and keep the best model."""

    def __init__(self, eval_env, every: int, rounds: int, recurrent: bool, save_dir: str,
                 deterministic: bool = False):
        super().__init__()
        self.deterministic = deterministic
        self.eval_env, self.every, self.rounds = eval_env, every, rounds
        self.recurrent, self.save_dir = recurrent, save_dir
        self.best = -1.0
        self._next = every

    def _on_training_start(self) -> None:
        self._next = (self.num_timesteps // self.every + 1) * self.every

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        self._next += self.every
        r = play_rounds(self.model, self.eval_env, self.rounds, self.recurrent, self.deterministic)
        lo, hi = wilson_ci(r["won"], r["rounds"])
        self.logger.record("time/total_timesteps", self.num_timesteps)
        self.logger.record("eval/win_rate", r["win_rate"])
        self.logger.record("eval/win_rate_ci_low", lo)
        self.logger.record("eval/win_rate_ci_high", hi)
        self.logger.record("eval/mean_hp_diff", r["mean_hp_diff"])
        counts = np.asarray(r["action_counts"], float)
        p = counts / max(counts.sum(), 1)
        # low entropy of the action distribution = the agent spams one move
        self.logger.record("eval/action_entropy", float(-(p[p > 0] * np.log(p[p > 0])).sum()))
        self.logger.record("eval/top_action_share", float(p.max()))
        self.logger.dump(self.num_timesteps)
        if r["win_rate"] > self.best:
            self.best = r["win_rate"]
            self.model.save(os.path.join(self.save_dir, "best_model"))
        return True


class RoundStatsLogger(BaseCallback):
    """Logs training-time round win rate (all opponents, per rollout) and, for multi-opponent
    training, a rolling win rate per start state as opp/<state_name>."""

    def __init__(self, window: int = 100):
        super().__init__()
        self.won = self.lost = 0
        self.window = window
        self.per_state: dict[str, deque] = {}

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if info.get("round_done"):
                w = bool(info.get("round_won"))
                self.won += int(w)
                self.lost += int(not w)
                name = info.get("state_name")
                if name:
                    self.per_state.setdefault(name, deque(maxlen=self.window)).append(int(w))
        return True

    def _on_rollout_end(self) -> None:
        n = self.won + self.lost
        if n:
            self.logger.record("rollout/round_win_rate", self.won / n)
        for name, d in self.per_state.items():
            if d:
                self.logger.record(f"opp/{name}", sum(d) / len(d))
        if self.per_state:      # every opponent counts the same, whatever the sampling does
            self.logger.record("rollout/opp_mean_win_rate",
                               float(np.mean([sum(d) / len(d) for d in self.per_state.values()])))
        self.won = self.lost = 0


class PrioritizedOpponents(BaseCallback):
    """Fight the opponents you lose to more often: p_i = floor / n + (1 - floor) * loss_i / sum(loss),
    with loss_i = 1 - rolling win rate against opponent i. All opponents stay in the pool.
    Compare runs with rollout/opp_mean_win_rate or eval/win_rate: rollout/round_win_rate is biased
    towards hard opponents here."""

    def __init__(self, names: list[str], floor: float = 0.5, window: int = 100, min_rounds: int = 20):
        super().__init__()
        self.floor, self.min_rounds = floor, min_rounds
        self.recent = {n: deque(maxlen=window) for n in names}

    def probabilities(self) -> dict[str, float]:
        # opponents with too few rounds count as "always lost", so they get sampled
        loss = {n: 1.0 - sum(d) / len(d) if len(d) >= self.min_rounds else 1.0 for n, d in self.recent.items()}
        total, n = sum(loss.values()), len(loss)
        return {k: self.floor / n + (1 - self.floor) * (v / total if total > 0 else 1 / n) for k, v in loss.items()}

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if info.get("round_done") and info.get("state_name") in self.recent:
                self.recent[info["state_name"]].append(int(bool(info.get("round_won"))))
        return True

    def _on_rollout_end(self) -> None:
        p = self.probabilities()
        self.training_env.env_method("set_weights", p)
        for name, v in p.items():
            self.logger.record(f"sampling/{name}", v)


class TimeLimit(BaseCallback):
    """Stops training cleanly after `hours`, so model.zip is written before Slurm kills the job."""

    def __init__(self, hours: float):
        super().__init__()
        self.seconds = hours * 3600

    def _on_training_start(self) -> None:
        self._t0 = time.time()

    def _on_step(self) -> bool:
        if time.time() - self._t0 < self.seconds:
            return True
        print(f"time limit reached at {self.num_timesteps} steps, stopping")
        return False


class Curriculum(BaseCallback):
    """Opponent curriculum: start with the first `start` states of env.retro.state_paths and add the
    next one whenever the rolling win rate over the last `window` rounds reaches `threshold`.
    All active opponents stay in the pool (no forgetting). Logs curriculum/active."""

    def __init__(self, n_states: int, start: int = 1, threshold: float = 0.5, window: int = 100):
        super().__init__()
        self.n, self.active = n_states, start
        self.threshold, self.window = threshold, window
        self.recent: deque = deque(maxlen=window)

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_active", self.active)

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if info.get("round_done"):
                self.recent.append(int(bool(info.get("round_won"))))
        return True

    def _on_rollout_end(self) -> None:
        if self.active < self.n and len(self.recent) == self.window and sum(self.recent) / self.window >= self.threshold:
            self.active += 1
            self.recent.clear()
            self.training_env.env_method("set_active", self.active)
        self.logger.record("curriculum/active", self.active)
