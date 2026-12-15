"""End-to-end smoke tests (no ROM, no account, no Docker). ~2-3 min on a laptop CPU.

  python -m pytest -q tests/
"""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SMALL = ["train.total_timesteps=2048", "train.n_steps=128", "train.batch_size=256",
         "train.n_envs=2", "eval.every=1024", "eval.rounds=2", "train.checkpoint_every=1024"]


def run(args, tmp):
    cmd = [sys.executable, "train.py", "-c", "configs/smoke.yaml", "--set", f"out_dir={tmp}", *SMALL, *args]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)


@pytest.mark.parametrize("algo,extra", [
    ("ppo", ["env.frame_stack=4"]),
    ("recurrent_ppo", []),
    ("aux_recurrent_ppo", []),
    ("recurrent_ppo", ["env.use_frame=true"]),
    ("ppo", ["env.use_frame=true", "env.use_state=false", "env.action_history=0", "env.frame_stack=4"]),
])
def test_train(tmp_path, algo, extra):
    run([f"algo={algo}", f"run_name={algo}", *extra], str(tmp_path))
    d = tmp_path / algo / "seed0"
    assert (d / "model.zip").exists() and (d / "vecnormalize.pkl").exists()
    assert (d / "progress.csv").read_text().count("\n") > 2


def test_resume_and_eval(tmp_path):
    run(["algo=aux_recurrent_ppo", "run_name=r"], str(tmp_path))
    d = tmp_path / "r" / "seed0"
    ckpt = d / "checkpoints" / "rl_model_1024_steps.zip"
    assert ckpt.exists()
    run(["algo=aux_recurrent_ppo", "run_name=r", f"train.resume={ckpt}", "train.total_timesteps=1024"], str(tmp_path))
    subprocess.run([sys.executable, "eval.py", str(d), "--rounds", "3"], cwd=ROOT, check=True, capture_output=True)
    assert (d / "eval_default.json").exists()


def test_threat_labels():
    from sf.algos.aux_recurrent_ppo import threat_labels
    hit = np.array([[0], [0], [1], [0], [0], [0]], np.float32)
    done = np.zeros_like(hit)
    y, m = threat_labels(hit, done, k=2)
    assert y[:, 0].tolist() == [0, 1, 1, 0, 0, 0]
    assert m[:, 0].tolist() == [1, 1, 1, 1, 1, 0]   # last step: window runs past the rollout


def _fake_retro_env(**info):
    """SF2RetroEnv without emulator: enough to test the feature code."""
    from sf.envs.retro_backend import SF2RetroEnv
    e = SF2RetroEnv.__new__(SF2RetroEnv)
    e.info = {"health": 176, "enemy_health": 88, "agent_x": 205, "enemy_x": 316, "agent_y": 192, "enemy_y": 192,
              "agent_status": 0x200, "enemy_status": 0x20A, "agent_proj": 0, "enemy_proj": 0, **info}
    e.t, e.max_round_steps, e._prev_extra = 0, 1500, None
    return e


def test_state_extra():
    from sf.envs.retro_backend import EXTRA_DIM, N_STATUS
    s = _fake_retro_env(enemy_proj=0x101, enemy_proj_x=269)._state_extra()
    assert s.shape == (EXTRA_DIM,)
    assert s[15] == 1 and np.isclose(s[16], 64 / 256)       # fireball 64 px in front of the agent
    assert s[17] == 1 and s[17 + N_STATUS + 5] == 1         # agent stands, opponent attacks
    # mirrored situation (stage range 50..460): same features apart from the facing sign
    m = _fake_retro_env(agent_x=510 - 205, enemy_x=510 - 316, enemy_proj=0x101, enemy_proj_x=510 - 269)._state_extra()
    assert m[3] == -s[3] and np.allclose(np.delete(m, 3), np.delete(s, 3))


def test_prioritized_opponents():
    from sf.callbacks import PrioritizedOpponents
    p = PrioritizedOpponents(["easy", "hard"], floor=0.5)
    p.recent["easy"].extend([1] * 50)
    p.recent["hard"].extend([0] * 50)
    w = p.probabilities()
    assert np.isclose(w["easy"], 0.25) and np.isclose(w["hard"], 0.75)
    p.recent["hard"].extend([1] * 100)                       # nothing lost any more -> uniform
    assert np.isclose(p.probabilities()["hard"], 0.5)


def test_warm_start_keeps_the_policy():
    """A basic policy extended with extra inputs must act exactly like the original."""
    import torch
    from sf.warmstart import expand_input
    old = torch.randn(5, 2 * 6 + 2 * 3)                      # 2 stacked frames, 6 action inputs, 3 state values
    new = expand_input(old, n_stack=2, act_dim=6, old_dim=3, new_dim=7)
    a, s, extra = torch.randn(12), torch.randn(2, 3), torch.randn(2, 4)
    x_old = torch.cat([a, s.reshape(-1)])
    x_new = torch.cat([a, torch.cat([s, extra], 1).reshape(-1)])
    assert torch.allclose(old @ x_old, new @ x_new, atol=1e-5)
