"""Street Fighter II' Special Champion Edition (Sega Genesis) via stable-retro.

No account, no Docker, no servers: `pip install stable-retro` + your own ROM.
Runs headless on the VSC (one emulator per *process* -> always use SubprocVecEnv).

Observation "state" vector (all roughly in [-1, 1]):
  0 own_hp            health / 176
  1 opp_hp
  2 dx                (enemy_x - agent_x) / 256   signed -> also encodes facing
  3 |dx|
  4 own_y, 5 opp_y    / 256   (jumping)
  6 own_status/65535, 7 opp_status/65535   raw animation/state codes (scaled)
  8 round_progress    steps in round / max_round_steps

With `features="full"` 39 values are appended, see `_state_extra`: facing-relative geometry,
distance to the walls, velocities, both fireballs and one-hot fighter states. Two blind spots of
the basic vector motivated it: fireballs are not in it at all, and the status codes
(0x200 stand, 0x202 crouch, 0x20A attack, ...) differ by ~3e-5 after the /65535 scaling.

RAM map (sf2_genesis_data.json): the first six variables are the stock stable-retro
integration. agent_*/enemy_* x, y, status, character are ADDED by us: player structs
start at 0xFF8000 (agent) and 0xFF8280 (enemy), health sits at +0x42 in both (matches
the stock addresses), x/y/status offsets come from community RAM maps.
Fireballs are objects at 0xFF8500 (agent) and 0xFF8580 (enemy): word 0 = active, x at +6, y at +0xA
(found by diffing RAM during a hadouken, checked for Ryu, Sagat, Guile and Dhalsim).
-> VERIFY them with tools/probe_ram.py (walk left/right, jump) before trusting them.

Actions: a Discrete set of meaningful moves + optional special-move macros
(Hadouken, Shoryuken, Tatsumaki), executed as short frame sequences relative
to the direction the agent is facing.
"""
from __future__ import annotations

import gzip
import os

import gymnasium as gym
import numpy as np

from .common import damage_reward

GAME = "StreetFighterIISpecialChampionEdition-Genesis-v0"
MAX_HP = 176.0
DATA_JSON = os.path.join(os.path.dirname(__file__), "sf2_genesis_data.json")

# 6-button Genesis pad in SF2: X/Y/Z = light/medium/heavy punch, A/B/C = light/medium/heavy kick
ATTACKS = {"LP": "X", "MP": "Y", "HP": "Z", "LK": "A", "MK": "B", "HK": "C"}

# Basic actions: (direction tokens, attack) ; "F"/"B" = forward/back relative to facing
BASIC = [
    ((), None), (("B",), None), (("F",), None), (("UP",), None), (("DOWN",), None),
    (("UP", "B"), None), (("UP", "F"), None), (("DOWN", "B"), None), (("DOWN", "F"), None),
] + [((), k) for k in ATTACKS] + [(("DOWN",), k) for k in ATTACKS] + [(("UP", "F"), k) for k in ("HP", "HK")]

# Special moves as frame sequences of (tokens, n_frames)
MACROS = {
    "hadouken":  [(("DOWN",), 2), (("DOWN", "F"), 2), (("F", "MP"), 3)],
    "shoryuken": [(("F",), 2), (("DOWN",), 2), (("DOWN", "F", "HP"), 3)],
    "tatsumaki": [(("DOWN",), 2), (("DOWN", "B"), 2), (("B", "MK"), 3)],
}


VEL_SCALE = 16.0   # position change per agent step (4 frames) mapped to ~[-1, 1] after clipping
GROUND_Y = 192                        # y of a standing fighter (smaller = higher)
WALL_L, WALL_R = 50, 460              # measured x range of the stage
N_STATUS = 11                         # low status byte / 2: 0 stand, 1 crouch, 2 jump, 5 attack, 6 special, 7 hit/block, 10 thrown
EXTRA_DIM = 17 + 2 * N_STATUS


class SF2RetroEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(self, state_path: str | None = None, frame_skip: int = 4,
                 use_frame: bool = False, use_macros: bool = True,
                 episode: str = "match", max_round_steps: int = 1500,
                 intro_frames: int = 120,
                 win_bonus: float = 1.0, render_mode: str | None = None,
                 state_paths: list[str] | None = None, seed: int | None = None,
                 use_velocity: bool = False, features: str = "basic"):
        import stable_retro  # imported lazily so other backends work without it

        self.frame_skip = frame_skip
        self.use_frame = use_frame
        self.episode = episode                 # "round" or "match" (best of 3)
        # "ROUND 1 ... FIGHT!" intro of the stock state: inputs are ignored for ~115 frames
        # (measured with tools/probe_ram.py), so skip it instead of wasting agent steps.
        self.intro_frames = intro_frames
        self.max_round_steps = max_round_steps
        self.win_bonus = win_bonus
        self.render_mode = render_mode
        self.use_velocity = use_velocity       # +4 features: per-step x/y velocity of both fighters
        assert features in ("basic", "full"), features
        self.features = features
        self._need_img = use_frame or render_mode is not None
        self._prev_pos = self._prev_extra = None

        self.env = stable_retro.make(
            GAME, info=DATA_JSON,
            use_restricted_actions=stable_retro.Actions.ALL,
            obs_type=stable_retro.Observations.IMAGE,
            render_mode="rgb_array",
        )
        # Custom save states (other opponent / character / difficulty), see tools/make_state.py.
        # `state_paths` (a list) wins over `state_path`; with several states one is drawn at
        # random on every reset, so a single policy trains on a mix of opponents.
        paths = list(state_paths) if state_paths else ([state_path] if state_path else [])
        self._states = []
        for sp in paths:
            with gzip.open(sp, "rb") as fh:
                self._states.append((os.path.splitext(os.path.basename(sp))[0], fh.read()))
        self._rng = np.random.default_rng(seed)
        self._active = len(self._states)      # curriculum: only the first `_active` states are drawn
        self._weights = None                  # opponent sampling probabilities (None = uniform)
        self.state_name = None
        self.buttons = list(self.env.buttons)

        self.actions = [("basic", a) for a in BASIC]
        if use_macros:
            self.actions += [("macro", m) for m in MACROS]
        self.action_space = gym.spaces.Discrete(len(self.actions))

        dim = (13 if use_velocity else 9) + (EXTRA_DIM if features == "full" else 0)
        spaces = {"state": gym.spaces.Box(-1.0, 1.0, (dim,), np.float32)}
        if use_frame:
            spaces["frame"] = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)
        self.observation_space = gym.spaces.Dict(spaces)

    # ------------------------------------------------------------------ helpers
    def action_names(self) -> list[str]:
        out = []
        for kind, a in self.actions:
            if kind == "macro":
                out.append(a)
            else:
                dirs, atk = a
                out.append("+".join(list(dirs) + ([atk] if atk else [])) or "noop")
        return out

    def _mask(self, tokens) -> np.ndarray:
        m = np.zeros(len(self.buttons), np.int8)
        facing_right = self.info.get("enemy_x", 0) >= self.info.get("agent_x", 0)
        for t in tokens:
            if t == "F":
                t = "RIGHT" if facing_right else "LEFT"
            elif t == "B":
                t = "LEFT" if facing_right else "RIGHT"
            elif t in ATTACKS:
                t = ATTACKS[t]
            m[self.buttons.index(t)] = 1
        return m

    def _sequence(self, action: int):
        kind, a = self.actions[int(action)]
        if kind == "macro":
            return MACROS[a]
        dirs, atk = a
        return [(tuple(dirs) + ((atk,) if atk else ()), self.frame_skip)]

    def _hp(self, info):
        return (max(info["health"], 0) / MAX_HP, max(info["enemy_health"], 0) / MAX_HP)

    def _frame(self, mask):
        """One emulator frame -> (img, emulator_done). Same as env.step(), but skips copying the screen
        when nobody looks at it (RAM-only training)."""
        if self._need_img:
            img, _, done, _, self.info = self.env.step(mask)
            return img, done
        em, data = self.env.em, self.env.data
        em.set_button_mask(mask.astype(np.uint8), 0)
        em.step()
        data.update_ram()
        self.info = dict(data.lookup_all())
        return None, bool(data.is_done())

    def _state_extra(self) -> np.ndarray:
        """All horizontal values are relative to the direction the agent faces (like the F/B actions),
        so the policy does not have to learn the left and the right side separately."""
        i = self.info
        ax, ex, ay, ey = (float(i.get(k, 0)) for k in ("agent_x", "enemy_x", "agent_y", "enemy_y"))
        s = 1.0 if ex >= ax else -1.0
        own, opp = self._hp(i)
        width = WALL_R - WALL_L
        pos = np.array([ax, ex, ay, ey], np.float32)
        vel = np.zeros(4, np.float32) if self._prev_extra is None else (pos - self._prev_extra) / VEL_SCALE
        self._prev_extra = pos
        mine, theirs = i.get("agent_proj", 0) != 0, i.get("enemy_proj", 0) != 0
        num = [own, opp, abs(ex - ax) / 256.0, s,
               ((ax - WALL_L) if s > 0 else (WALL_R - ax)) / width,     # room behind the agent
               ((WALL_R - ex) if s > 0 else (ex - WALL_L)) / width,     # room behind the opponent
               (GROUND_Y - ay) / 96.0, (GROUND_Y - ey) / 96.0,
               self.t / self.max_round_steps,
               s * vel[0], -s * vel[1], -vel[2], -vel[3],               # > 0: approaching / rising
               float(mine), s * (ex - i.get("agent_proj_x", 0)) / 256.0 if mine else 0.0,
               float(theirs), s * (i.get("enemy_proj_x", 0) - ax) / 256.0 if theirs else 0.0]
        status = np.zeros((2, N_STATUS), np.float32)
        for row, key in enumerate(("agent_status", "enemy_status")):
            status[row, min((int(i.get(key, 0)) & 0xFF) // 2, N_STATUS - 1)] = 1.0
        return np.concatenate([np.array(num, np.float32), status.reshape(-1)])

    def _state_basic(self) -> np.ndarray:
        i = self.info
        dx = (i.get("enemy_x", 0) - i.get("agent_x", 0)) / 256.0
        own, opp = self._hp(i)
        s = np.array([own, opp, dx, abs(dx), i.get("agent_y", 0) / 256.0, i.get("enemy_y", 0) / 256.0,
                      i.get("agent_status", 0) / 65535.0, i.get("enemy_status", 0) / 65535.0,
                      self.t / self.max_round_steps], np.float32)
        if self.use_velocity:
            pos = np.array([i.get("agent_x", 0), i.get("enemy_x", 0),
                            i.get("agent_y", 0), i.get("enemy_y", 0)], np.float32)
            vel = np.zeros(4, np.float32) if self._prev_pos is None else (pos - self._prev_pos) / VEL_SCALE
            self._prev_pos = pos
            s = np.concatenate([s, vel])
        return s

    def _obs(self, img):
        s = self._state_basic()
        if self.features == "full":           # basic values stay first, so basic policies can be extended (sf/warmstart.py)
            s = np.concatenate([s, self._state_extra()])
        obs = {"state": np.clip(s, -1.0, 1.0)}
        if self.use_frame:
            import cv2
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            obs["frame"] = cv2.resize(g, (84, 84), interpolation=cv2.INTER_AREA)[..., None]
        return obs

    def _wait_next_round(self, max_frames=600):
        """After a KO the game plays an animation; skip it with no-ops until both
        health bars are refilled (next round) or the match/scene ends."""
        noop = np.zeros(len(self.buttons), np.int8)
        img = None
        for _ in range(max_frames):
            img, done = self._frame(noop)
            if done or (self.info["health"] == MAX_HP and self.info["enemy_health"] == MAX_HP):
                break
        return img

    def set_active(self, k: int):
        """Curriculum hook: draw start states only from the first k of `state_paths`."""
        self._active = int(min(max(k, 1), len(self._states)))

    def set_weights(self, weights: dict):
        """Opponent sampling hook: {state_name: weight} (missing names get weight 0)."""
        w = np.array([float(weights.get(name, 0.0)) for name, _ in self._states])
        self._weights = w / w.sum() if w.sum() > 0 else None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        if self._states:
            if self._weights is None:
                k = int(self._rng.integers(self._active))
            else:
                k = int(self._rng.choice(len(self._states), p=self._weights))
            self.state_name, self.env.initial_state = self._states[k]
        img, self.info = self.env.reset(seed=seed)
        self.info = dict(self.info) if self.info else {}
        noop = np.zeros(len(self.buttons), np.int8)
        for _ in range(max(1, self.intro_frames)):        # also populates RAM variables
            img, _ = self._frame(noop)
        self.t = 0
        self._prev_pos = self._prev_extra = None
        self.rounds = {"won": 0, "lost": 0}
        self._last_img = img
        own, opp = self._hp(self.info)
        return self._obs(img), {"own_hp": own, "opp_hp": opp, "hp_lost": False,
                                "round_done": False, "round_won": None, "state_name": self.state_name}

    def step(self, action):
        prev_own, prev_opp = self._hp(self.info)
        prev_raw_own, prev_raw_opp = self.info["health"], self.info["enemy_health"]
        img, emu_done, round_done, won = self._last_img, False, False, None

        for tokens, n in self._sequence(action):
            mask = self._mask(tokens)
            for _ in range(n):
                img, emu_done = self._frame(mask)
                h, eh = self.info["health"], self.info["enemy_health"]
                if h < 0 or eh < 0:                      # KO (health goes to -1)
                    round_done, won = True, eh < 0 and h >= 0
                elif h > prev_raw_own and eh > prev_raw_opp:  # both refilled -> time-over round change
                    round_done, won = True, prev_raw_opp < prev_raw_own
                if round_done or emu_done:
                    break
            if round_done or emu_done:
                break
        self.t += 1
        own, opp = self._hp(self.info)
        reward = damage_reward(prev_own, own, prev_opp, opp)
        info = {"own_hp": own, "opp_hp": opp, "hp_lost": own < prev_own - 1e-6,
                "round_done": False, "round_won": None, "state_name": self.state_name}

        if not round_done and self.t >= self.max_round_steps:   # safety net
            round_done, won = True, opp < own
        terminated = bool(emu_done)
        if round_done:
            info["round_done"], info["round_won"] = True, bool(won)
            reward += self.win_bonus if won else -self.win_bonus
            self.rounds["won" if won else "lost"] += 1
            self.t = 0
            if self.episode == "round" or max(self.rounds.values()) >= 2:
                terminated = True
            else:
                img = self._wait_next_round()
        self._last_img = img
        return self._obs(img), float(reward), terminated, False, info

    def render(self):
        return self._last_img

    def close(self):
        self.env.close()
