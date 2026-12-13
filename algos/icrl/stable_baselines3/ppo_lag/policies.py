# This file defines the policies for PPO-Lagrangian
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch as th
from gym import spaces
from torch import nn

from stable_baselines3.common.policies import (ActorCriticPolicy,
                                               ActorTwoCriticsPolicy,
                                               ActorTwoCriticsCnnPolicy,
                                               BasePolicy,
                                               register_policy)

TwoCriticsMlpPolicy = ActorTwoCriticsPolicy


class PerAgentTwoCriticsPolicy(ActorCriticPolicy):
    """One complete ActorTwoCriticsPolicy (actor, reward critic, cost critic, log_std, optimizer) per agent.

    For the two-row env, whose rows are [observation from the environment, one-hot agent id]. The id
    only routes each row to its agent's networks; it is removed before the networks, which therefore
    see exactly the environment's observation. Nothing is shared between the agents' networks.
    Subclasses ActorCriticPolicy only so that the policy registry accepts it; its constructor is not used.
    """
    n_agents = 2

    def __init__(self, observation_space, action_space, lr_schedule: Callable[[float], float],
                 use_sde: bool = False, optimizer_class=th.optim.Adam,
                 optimizer_kwargs: Optional[Dict[str, Any]] = None, **kwargs):
        if optimizer_kwargs is None:
            optimizer_kwargs = {"eps": 1e-5} if optimizer_class == th.optim.Adam else {}
        BasePolicy.__init__(self, observation_space, action_space,
                            optimizer_class=optimizer_class, optimizer_kwargs=optimizer_kwargs,
                            squash_output=kwargs.get("squash_output", False))
        self.use_sde = use_sde
        self.sub_kwargs = dict(kwargs)

        self.obs_dim = int(observation_space.shape[0]) - self.n_agents
        low = np.asarray(observation_space.low, dtype=np.float32)[:self.obs_dim]
        high = np.asarray(observation_space.high, dtype=np.float32)[:self.obs_dim]
        env_obs_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # each sub-policy builds its own optimizer; in per-agent training each agent steps only its own
        self.agent_policies = nn.ModuleList([
            ActorTwoCriticsPolicy(env_obs_space, action_space, lr_schedule, use_sde=use_sde,
                                  optimizer_class=optimizer_class, optimizer_kwargs=optimizer_kwargs, **kwargs)
            for _ in range(self.n_agents)])
        # combined optimizer: kept so that the algorithm's learning-rate update and saving work unchanged
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    @staticmethod
    def agent1_mask(obs: th.Tensor) -> th.Tensor:
        """True for agent 1 rows (one-hot id [0, 1]); holds before and after observation normalization."""
        return obs[:, -1] > obs[:, -2]

    @staticmethod
    def _select(mask: th.Tensor, x0: th.Tensor, x1: th.Tensor) -> th.Tensor:
        m = mask.view(-1, *([1] * (x0.dim() - 1)))
        return th.where(m, x1, x0)

    def forward(self, obs: th.Tensor, deterministic: bool = False):
        mask, x = self.agent1_mask(obs), obs[:, :self.obs_dim]
        out0, out1 = (p.forward(x, deterministic=deterministic) for p in self.agent_policies)
        return tuple(self._select(mask, a, b) for a, b in zip(out0, out1))

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor):
        mask, x = self.agent1_mask(obs), obs[:, :self.obs_dim]
        out0, out1 = (p.evaluate_actions(x, actions) for p in self.agent_policies)
        return tuple(self._select(mask, a, b) for a, b in zip(out0, out1))

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        mask, x = self.agent1_mask(observation), observation[:, :self.obs_dim]
        a0, a1 = (p._predict(x, deterministic=deterministic) for p in self.agent_policies)
        return self._select(mask, a0, a1)

    def _get_data(self) -> Dict[str, Any]:
        data = BasePolicy._get_data(self)
        data.update(dict(lr_schedule=self._dummy_schedule, use_sde=self.use_sde,
                         optimizer_class=self.optimizer_class, optimizer_kwargs=self.optimizer_kwargs,
                         **self.sub_kwargs))
        return data


register_policy("TwoCriticsMlpPolicy", ActorTwoCriticsPolicy)
register_policy("TwoCriticsCnnPolicy", ActorTwoCriticsCnnPolicy)
register_policy("PerAgentTwoCriticsMlpPolicy", PerAgentTwoCriticsPolicy)
