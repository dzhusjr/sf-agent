# HANDOFF (Roman -> Oleksandr), updated 12 Nov 2026

Goal: train the agents on the VSC, produce win-rate curves for the milestone (**upload 13/11**, feedback 18/11),
poster 15/12, report 04/01/2027. Background and method: `README.md`.

## Where things stand

Done and verified by Roman on a Mac (SF2 `retro` backend, real game):
- Full pipeline works: train, eval, demo, resume, 7 smoke tests.
- RAM addresses (x/y/status) verified with `tools/probe_ram.py`.
- Round-intro skip (`retro.intro_frames: 120`) fixed: input is ignored for ~115 frames after reset.
- Difficulty calibrated. Stock state was too easy (random agent wins). Two start states are committed in `states/`:
  - `medium_guile.state` is the default (`configs/base.yaml`). 200k-step LSTM test: round_win_rate ~0.3, eval win_rate 0.35 (CI 0.18-0.57).
  - `hard_guile.state`: round_win_rate = 0 for 200k steps. Only for E4 (generalisation).
- DIAMBRA (SF3) support was removed to keep the repo minimal (their servers were down, and SF3 RAM has no positions). It is in git history.

NOT done (your part):
1. Windows setup (WSL2), see below.
2. VSC setup and all real training runs. **Nothing has been trained on the VSC yet.**
3. Baselines E1-E3, seeds, plots, milestone text.

## UPDATE 15 Dec: final run

Commands: README, section "Final run". What was found on the real game (local WSL) and what changed:

- **Blind spots.** The 9 basic features contain no fireballs, and the status codes (low byte: 0 stand, 2 crouch, 4 jump,
  A attack, C special, E hit/block) differ by only ~3e-5 after `/65535`, so the network could not tell them apart. This fits the
  weak results against Sagat, Ken and Ryu. `env.retro.features=full` appends 39 values: both fireballs, one-hot status, walls,
  velocities, facing-relative distances. Fireball objects: 0xFF8500 (agent), 0xFF8580 (enemy), x at +6, y at +0xA.
- **Warm start.** `train.init_from` starts from an exported PPO-MLP; new inputs get zero weights, so step 0 plays exactly like
  the old model (checked: action probabilities equal to 2e-7, same win rate over 100 rounds per opponent).
- **`opponent_sampling.prioritized`**: more fights against opponents with a low rolling win rate. Compare runs with
  `rollout/opp_mean_win_rate` or `eval/win_rate`, not `rollout/round_win_rate` (biased towards hard opponents).
- **`train.max_hours`**: stops and saves before Slurm kills the job.
- `slurm/seeds.slurm` no longer forces `n_envs=16`; the config decides (base.yaml: 16).
- **Tried and dropped** (1M steps, 1 seed, 60 rounds per opponent): training from scratch with new features + throws + single-round
  episodes gave 0.30 vs 0.35 for the old setup. Round 1 is about twice as hard as later rounds (random agent 15% vs 32%),
  so keep `episode: match`. Skipping the intro of rounds 2 and 3 cost the trained model ~10 points, so keep it too.
- Not known yet: how much the new inputs help after long training. That is what the final run shows.

## UPDATE 25 Nov: coach meeting, velocity features, AUC

- Coach (18/11): the report must compare our work with existing work (draft in the Claude Doc "SF2 RL related work") and compare win rates across different CPU opponents (`python tools/eval_all.py --all-opponents --rounds 50`, run on a machine with the ROM).
- Milestone upload deadline was 15/11 (not 13/11).
- New, off by default: `env.retro.use_velocity=true` adds 4 features (x/y velocity of both fighters, 13 RAM features instead of 9). It changes the observation shape, so train from scratch; old models still need `false`. Untested against the real emulator (needs ROM): first check `python -c` that obs["state"].shape == (13,), then train a short run.
- New: `aux/auc` (ROC AUC of the threat head on each aux phase) in progress.csv; 0.5 = chance. Smoke tests pass (7/7, dummy backend).
- Still to do: controlled rerun (ppo_mlp, lstm, lstm_aux with gamma 0.97, ent 0.01, 16 envs, linear LR, 3 seeds, save model.zip), then the same with `env.retro.use_velocity=true`; wall-distance feature needs the stage x-range from RAM (not done).

## UPDATE 12 Nov: what the first runs showed and what to do next

First VSC runs (5M steps, 9 training opponents): RAM agents (PPO-MLP, LSTM) reach round win rate ~0.45-0.5, the pixel-only CNN ~0.3, RAM+frame LSTM no better than RAM-only.
**The runs are NOT comparable yet:** `ppo_mlp` seeds 0-2 and `lstm` used gamma 0.97 / ent_coef 0.01 / 16 envs, `lstm_aux` still used gamma 0.94 / 32 envs, `lstm_frame`, `ppo_cnn` and
`ppo_mlp` seed 3 used gamma 0.99 / ent_coef 0.02. So "MLP > LSTM > aux" may be a hyper-parameter effect. Do not change `configs/base.yaml` per experiment; pass `--set` and a descriptive `run_name`.

New in the code (all off by default, so old runs stay reproducible):
- `train.lr_schedule=linear`: learning rate decays linearly to 0 (default `constant`).
- Per-opponent training win rate is logged as `opp/<state_name>` (rolling over the last 100 rounds) in `progress.csv`. Look at it before blaming the algorithm: a plateau at ~0.4 may be "easy opponents won, hard ones lost".
- Opponent curriculum: `curriculum.enabled=true curriculum.start=1 curriculum.threshold=0.5 curriculum.window=100`. Starts with the first state of `env.retro.state_paths` (ladder order) and adds the next one when the rolling win rate reaches the threshold; old opponents stay in the pool. Logged as `curriculum/active`.
- `tools/eval_all.py`: evaluates every `model.zip` on the training mix, held-out blanka / dhalsim / balrog and hard_guile (E4), in parallel, writes `eval_summary.csv`.
- `tools/plot_compare.py`: curves cut to a common budget, smoothed, 95% interval.

### Controlled rerun (priority 1, same settings for every agent, 3 seeds)
```bash
for cfg in ppo_mlp lstm lstm_aux; do
  sbatch slurm/seeds.slurm configs/$cfg.yaml train.gamma=0.97 train.ent_coef=0.01 train.n_envs=16 train.lr_schedule=linear run_name=${cfg}_v2
done
```
Check in `slurm/seeds.slurm` that the extra `--set` arguments really override its own `n_envs`. Then, as a separate experiment on the best algorithm:
`... curriculum.enabled=true run_name=<cfg>_curr` (E7). Afterwards: `python tools/eval_all.py --runs runs --rounds 100 --workers 6` and `python tools/plot_compare.py runs -o figures/win_rate.png`.

Known gap: the aux head's AUC is not logged; accuracy alone is meaningless (86% of steps are "no hit"). In the first runs its BCE was 9-13% below a constant predictor, i.e. it learns a weak signal.

## 0. Your machine (Windows): use WSL2

stable-retro has no Windows wheel. Install WSL2 + Ubuntu, then inside Ubuntu:
```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv python3-pip git build-essential
git clone git@github.com:dzhusjr/sf-agent.git && cd sf-agent/sf_agent
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch && pip install -r requirements.txt
python -m pytest -q tests/
```
You only need this for tests, demos and plotting. Training runs on the VSC.

## 1. The ROM (never in git)

File: `Street Fighter II' - Special Champion Edition (USA).md` (Genesis), sha1 `a5aad1d108046d9388e33247610dafb4c6516e0b`.
Ask Roman for it (or find it yourself and check the sha1 with `shasum`). Put it in a folder `~/roms` and import:
```bash
python -m stable_retro.import ~/roms
```
Then sanity check: `python tools/probe_ram.py` (agent_x must go up when walking right, agent_y must change when jumping).

## 2. VSC setup (once)

Cluster facts: wice, account `lp_deeplearning_gt_2026b`, partition `batch` for CPU jobs, always `--clusters=wice`.
Use `$VSC_DATA`, not `$VSC_HOME`. Training is CPU-bound (emulator), so GPUs are not needed for E1-E4.

```bash
ssh <vsc-id>@login.hpc.kuleuven.be
cd $VSC_DATA
git clone git@github.com:dzhusjr/sf-agent.git      # or https; add an SSH key to GitHub if needed
cd sf-agent/sf_agent
mkdir -p $VSC_DATA/roms                            # then scp the ROM into it from your laptop
bash vsc/setup_vsc.sh $VSC_DATA/roms               # venv + deps + ROM import + tests
sbatch slurm/bench.slurm                           # steps/s for 1/8/16/32 envs
```
Read the bench output (`logs/`) to choose `n_envs` and check the time budget: jobs are limited to 12 h,
checkpoints every 250k steps. `seeds.slurm` uses `cpus-per-task - 4` envs (32 on 36 CPUs).
Check the credit balance of the account before large sweeps.

If `setup_vsc.sh` fails on the ROM import, the ROM folder is wrong. If it fails on pytest, send the traceback to Roman.

## 3. Baseline runs (E1-E3), 3 seeds each

```bash
sbatch slurm/seeds.slurm configs/ppo_mlp.yaml      # E1: no memory
sbatch slurm/seeds.slurm configs/lstm.yaml         # E2: LSTM
sbatch slurm/seeds.slurm configs/lstm_aux.yaml     # E3: LSTM + threat head
squeue --me --clusters=wice
sacct --clusters=wice -X
tail -f logs/*.out
```
Each seed lands in `runs/<run_name>/seed<N>/` (`model.zip`, `config.yaml`, `vecnormalize.pkl`, `progress.csv`).
Defaults: 5M steps, eval every 100k, 20 rounds per eval. 20 rounds gives a wide CI (about +-0.2), so for final
numbers re-evaluate with more rounds: `python eval.py runs/lstm/seed0 --rounds 100`.

Resume after a time-out: add `train.resume=runs/<run>/seed<N>/checkpoints/rl_model_<N>_steps.zip`.

Then the ablation (E3 sweep): `sbatch slurm/seeds.slurm configs/lstm_aux.yaml aux.coef=0.1 run_name=lstm_aux_c0.1`
for `aux.coef` in {0, 0.1, 0.5, 1.0}. `coef=0` is the control.

## 4. Plots and milestone

```bash
python tools/plot_runs.py runs/ppo_mlp runs/lstm runs/lstm_aux -o figures/win_rate.png
python tools/plot_runs.py runs/lstm runs/lstm_aux --metric aux/accuracy -o figures/aux_acc.png
```
Milestone (13/11) needs: baseline win-rate curves (E1, E2), a first look at the aux head (E3), and the experiment plan.
Copy `runs/` to a laptop with `scp -r` or OnDemand download to view TensorBoard (`tensorboard --logdir runs`).

## 5. Later experiments

- **E4 generalisation:** evaluate the best model on `states/hard_guile.state` or other opponents:
  `python eval.py runs/<best>/seed0 --set env.retro.state_path=states/hard_guile.state`.
  To make more states: `python tools/make_state.py states/<name>.state` (keys: wasd move, u/i/o punches, j/k/l kicks,
  e/Enter start, p save, q quit). Set LEVEL in OPTIONS first, pick an opponent, press p at "ROUND 1".
  Commit the new `.state` (they are small).
- **E5 frame ablation:** `sbatch slurm/train_gpu.slurm configs/lstm_frame.yaml 0` (RAM + 84x84 frame; the last arg is the seed, run seeds 0-2).
- **E6 pixel-only baseline (your idea, Oleksandr):** `sbatch slurm/train_gpu.slurm configs/ppo_cnn.yaml 0`. PPO + CNN on 4 stacked 84x84 frames, no RAM features
  (`env.use_state=false`). Compare with `ppo_mlp` to show what reading RAM buys. It needs a GPU and more steps than the RAM agents.
- **Multi-opponent training (your 12-character idea):** put the `.state` files you already have (one per character/opponent) in `states/` and train with
  `--set env.retro.state_paths='[states/ryu.state,states/honda.state,...]'`. One state is drawn at random per episode; `info["state_name"]` tells which.
  For evaluation on one opponent use `--set env.retro.state_paths='[states/ken.state]'`. Train on some opponents and evaluate on held-out ones for E4.
  First check that the state files load: `python train.py -c configs/lstm.yaml --set env.retro.state_paths='[states/a.state,states/b.state]' train.n_envs=2 train.total_timesteps=4096`.
- **Demo on a laptop:** copy a run folder, then `python demo.py runs/<name>/seed0` (q quits). Needs the ROM imported locally.

## Known issues and watch-outs

- A deterministic (argmax) eval once gave 0% wins due to a degenerate action, so `eval.deterministic: false` is the default. Keep it.
- Look at `eval/top_action_share` and `eval/action_entropy`: a high top share means the agent spams one move.
- The RAM state has no wall-position feature; the agent can't see how close it is to the corner. Optional improvement.
- Git identity: set `git config --global user.name/email` before committing.
- Don't commit `runs/`, `logs/` or any ROM. `states/*.state` are committed on purpose.
