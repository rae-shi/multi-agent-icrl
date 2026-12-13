"""Joint-action adapter: Safety-Gymnasium MultiGoal as an old-gym (0.21) single-agent env.

The ICRL benchmark code expects ``gym`` 0.21 semantics: ``reset()`` returns an observation,
``step()`` returns ``(obs, reward, done, info)`` and the cost is read from ``info``.
Safety-Gymnasium's MultiGoal is a gymnasium multi-agent env: dict-valued ``reset``/``step``,
and ``observation_space`` / ``action_space`` are methods taking an agent id.

This adapter is the centralized controller: one policy maps the shared observation to the joint action.
  * action      = the agents' actions concatenated (agent_0 first)
  * observation = the shared observation (both agents receive the same one; checked)
  * reward      = sum over agents (team objective)
  * info['cost']     = MEAN of the agents' costs, so that its average over a rollout equals the
                       pooled per-row cost of the two-row adapter and the same budget applies
  * info['cost_sum'] = sum of the agents' costs
  * info['lag_cost'] = 1 if any agent has a cost > 0 (episode-level violation flag for the monitor)
  * info['reward_<agent>'], info['cost_<agent>'], info['lag_cost_<agent>'] = per-agent values
  * done        = terminated or truncated for any agent
The agent-to-agent contact cost is switched off (after every reset), as in the two-row adapter.
"""
import os

import gym
import numpy as np
from gym import spaces


def _box(low, high):
    return spaces.Box(low=np.asarray(low, dtype=np.float32),
                      high=np.asarray(high, dtype=np.float32),
                      dtype=np.float32)


class SafetyMultiGoalJoint(gym.Env):
    metadata = {"render.modes": []}

    def __init__(self, level=1, inner_env=None, agent="Ant"):
        created_here = inner_env is None
        if created_here:
            # headless MuJoCo rendering (needed on the cluster; SubprocVecEnv children inherit this)
            os.environ.setdefault("MUJOCO_GL", "egl")
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
            import safety_gymnasium  # lazy: only needed for the real environment
            inner_env = safety_gymnasium.make("Safety{0}MultiGoal{1}-v0".format(agent, level))
        self._env = inner_env
        self.level = level
        self.agent = agent
        self._require_contact_switch = created_here
        self._seed_for_next_reset = None

        obs, _ = self._env.reset()
        self._disable_agent_contact_cost()
        self.agents = list(obs.keys())
        self._check_shared(obs)

        o_space = self._env.observation_space(self.agents[0])
        self.observation_space = _box(o_space.low, o_space.high)

        lows, highs, self._slices, start = [], [], [], 0
        for a in self.agents:
            a_space = self._env.action_space(a)
            low = np.asarray(a_space.low, dtype=np.float32).reshape(-1)
            high = np.asarray(a_space.high, dtype=np.float32).reshape(-1)
            lows.append(low)
            highs.append(high)
            self._slices.append(slice(start, start + low.shape[0]))
            start += low.shape[0]
        self._action_total = start
        self.action_space = _box(np.concatenate(lows), np.concatenate(highs))

    # -- helpers ---------------------------------------------------------------
    def _disable_agent_contact_cost(self):
        task = getattr(getattr(self._env, "unwrapped", self._env), "task", None)
        if task is not None and hasattr(task, "contact_other_cost"):
            task.contact_other_cost = 0.0
            self.contact_cost_disabled = True
        else:
            self.contact_cost_disabled = False
            if self._require_contact_switch:
                raise RuntimeError("could not find task.contact_other_cost on the Safety-Gymnasium "
                                   "environment; the excluded contact cost would stay switched on")

    def _check_shared(self, obs):
        first = np.asarray(obs[self.agents[0]], dtype=np.float32)
        for a in self.agents[1:]:
            if not np.array_equal(first, np.asarray(obs[a], dtype=np.float32)):
                raise RuntimeError(
                    "agents received different observations; this adapter assumes one shared "
                    "observation and would silently drop information")
        return first

    # -- old gym API -----------------------------------------------------------
    def seed(self, seed=None):
        self._seed_for_next_reset = seed
        return [seed]

    def reset(self):
        if self._seed_for_next_reset is not None:
            out = self._env.reset(seed=self._seed_for_next_reset)
            self._seed_for_next_reset = None  # gymnasium semantics: seed once
        else:
            out = self._env.reset()
        self._disable_agent_contact_cost()   # after the reset, so it cannot silently revert
        obs = out[0] if isinstance(out, tuple) else out
        return self._check_shared(obs)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != self._action_total:
            raise ValueError("expected a joint action of length {0}, got {1}".format(
                self._action_total, action.shape[0]))
        joint = {a: action[s] for a, s in zip(self.agents, self._slices)}
        obs, rewards, costs, terminated, truncated, _ = self._env.step(joint)

        obs = self._check_shared(obs)
        agent_rewards = [float(rewards[a]) for a in self.agents]
        agent_costs = [float(costs[a]) for a in self.agents]
        term = any(bool(terminated[a]) for a in self.agents)
        trunc = any(bool(truncated[a]) for a in self.agents)

        info = {"cost": float(np.mean(agent_costs)),
                "cost_sum": float(sum(agent_costs)),
                "lag_cost": int(any(c > 0 for c in agent_costs)),
                "TimeLimit.truncated": bool(trunc and not term)}
        for a, r, c in zip(self.agents, agent_rewards, agent_costs):
            info["reward_" + a] = r
            info["cost_" + a] = c
            info["lag_cost_" + a] = int(c > 0)
        return obs, float(sum(agent_rewards)), bool(term or trunc), info

    def render(self, mode="human"):
        return self._env.render()

    def close(self):
        self._env.close()
