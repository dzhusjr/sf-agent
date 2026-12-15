"""Start training from an already trained PPO-MLP, even if the new environment has extra state features.

The weights of the new inputs start at zero, so at step 0 the network acts exactly like the old one and
then learns to use the new information. Optimizer and learning-rate schedule start fresh.

Export a trained run once (the .npz is small and can be committed, unlike model.zip):
  python -m sf.warmstart runs/ppo_mlp/seed0 init/ppo_mlp_seed0.npz
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import torch as th

FIRST_LAYERS = ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight")


def expand_input(old: th.Tensor, n_stack: int, act_dim: int, old_dim: int, new_dim: int) -> th.Tensor:
    """First-layer weights for a wider "state". Input layout: n_stack * act_dim action inputs, then
    n_stack frames of state values (the old values come first within each frame)."""
    n_act = n_stack * act_dim
    assert old.shape[1] == n_act + n_stack * old_dim, (old.shape, n_stack, act_dim, old_dim)
    new = th.zeros(old.shape[0], n_act + n_stack * new_dim)
    new[:, :n_act] = old[:, :n_act]
    for f in range(n_stack):
        new[:, n_act + f * new_dim: n_act + f * new_dim + old_dim] = old[:, n_act + f * old_dim: n_act + (f + 1) * old_dim]
    return new


def warm_start(model, path: str) -> None:
    data = np.load(path)
    n_stack, old_dim = int(data["n_stack"]), int(data["state_dim"])
    space = model.observation_space
    assert list(space.spaces) == ["actions", "state"], "warm start supports RAM-only PPO-MLP"
    act_dim, new_dim = space["actions"].shape[0] // n_stack, space["state"].shape[0] // n_stack
    sd = {k[3:]: th.as_tensor(data[k]) for k in data.files if k.startswith("sd/")}
    for k in FIRST_LAYERS:
        sd[k] = expand_input(sd[k], n_stack, act_dim, old_dim, new_dim)
    model.policy.load_state_dict(sd)          # strict: fails loudly if the architecture differs
    venv = model.get_env()
    if hasattr(venv, "ret_rms"):              # same reward scale, so the old value function stays valid
        venv.ret_rms.mean, venv.ret_rms.var, venv.ret_rms.count = (float(v) for v in data["ret_rms"])
    print(f"warm start from {path}: state {old_dim} -> {new_dim} values per frame")


def export(run_dir: str, out: str) -> None:
    from .agent import load_model
    from .config import load_config
    cfg = load_config(os.path.join(run_dir, "config.yaml"))
    model = load_model(os.path.join(run_dir, "model.zip"), cfg["algo"])
    with open(os.path.join(run_dir, "vecnormalize.pkl"), "rb") as f:
        rms = pickle.load(f).ret_rms
    n_stack = cfg["env"]["frame_stack"]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, n_stack=n_stack, state_dim=model.observation_space["state"].shape[0] // n_stack,
                        ret_rms=np.array([rms.mean, rms.var, rms.count], float),
                        **{f"sd/{k}": v.cpu().numpy() for k, v in model.policy.state_dict().items()})
    print("->", out)


if __name__ == "__main__":
    export(*sys.argv[1:3])
