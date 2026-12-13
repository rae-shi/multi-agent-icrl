from typing import Any, Callable, Dict, Optional, Type, Union

import numpy as np
import torch as th
from gym import spaces
from torch.nn import functional as F

from stable_baselines3.common import logger
from stable_baselines3.common.dual_variable import DualVariable, PIDLagrangian
from stable_baselines3.common.on_policy_algorithm import \
    OnPolicyWithCostAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback
from stable_baselines3.common.utils import explained_variance, get_schedule_fn


class PPOLagrangian(OnPolicyWithCostAlgorithm):
    """
    Proximal Policy Optimization algorithm (PPO) augmented with a Lagrangian (clip version)

    Paper: https://arxiv.org/abs/1707.06347
    Code: This implementation borrows code from OpenAI Spinning Up (https://github.com/openai/spinningup/)
    https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail and
    and Stable Baselines (PPO2 from https://github.com/hill-a/stable-baselines)

    Introduction to PPO: https://spinningup.openai.com/en/latest/algorithms/ppo.html

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: The learning rate, it can be a function
        of the current progress remaining (from 1 to 0)
    :param n_steps: The number of steps to run for each environment per update
        (i.e. batch size is n_steps * n_env where n_env is number of environment copies running in parallel)
    :param batch_size: Minibatch size
    :param n_epochs: Number of epoch when optimizing the surrogate loss
    :param gamma: Discount factor
    :param gae_lambda: Factor for trade-off of bias vs variance for Generalized Advantage Estimator
    :param clip_range: Clipping parameter, it can be a function of the current progress
        remaining (from 1 to 0).
    :param clip_range_vf: Clipping parameter for the value function,
        it can be a function of the current progress remaining (from 1 to 0).
        This is a parameter specific to the OpenAI implementation. If None is passed (default),
        no clipping will be done on the value function.
        IMPORTANT: this clipping depends on the reward scaling.
    :param ent_coef: Entropy coefficient for the loss calculation
    :param vf_coef: Value function coefficient for the loss calculation
    :param max_grad_norm: The maximum value for the gradient clipping
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param target_kl: Limit the KL divergence between updates,
        because the clipping is not enough to prevent large update
        see issue #213 (cf https://github.com/hill-a/stable-baselines/issues/213)
        By default, there is no limit on the kl div.
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param create_eval_env: Whether to create a second environment that will be
        used for evaluating the agent periodically. (Only available when passing string for the environment)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: the verbosity level: 0 no output, 1 info, 2 debug
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        algo_type: str = 'lagrangian',         # lagrangian or pidlagrangian
        learning_rate: Union[float, Callable] = 3e-4,
        n_steps: int = 2048,
        batch_size: Optional[int] = 64,
        n_epochs: int = 10,
        reward_gamma: float = 0.99,
        reward_gae_lambda: float = 0.95,
        cost_gamma: float = 0.99,
        cost_gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        clip_range_reward_vf: Optional[float] = None,
        clip_range_cost_vf: Optional[float] = None,
        ent_coef: float = 0.0,
        reward_vf_coef: float = 0.5,
        cost_vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        target_kl: Optional[float] = None,
        penalty_initial_value: float = 1,
        penalty_learning_rate: float = 0.01,
        penalty_min_value: Optional[float] = None,
        update_penalty_after: int = 1,
        budget: float = 0.,
        per_agent: bool = False,
        agent_budgets: Optional[list] = None,
        tensorboard_log: Optional[str] = None,
        create_eval_env: bool = False,
        pid_kwargs: Optional[Dict[str, Any]] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
    ):

        super(PPOLagrangian, self).__init__(
            policy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            reward_gamma=reward_gamma,
            reward_gae_lambda=reward_gae_lambda,
            cost_gamma=cost_gamma,
            cost_gae_lambda=cost_gae_lambda,
            ent_coef=ent_coef,
            reward_vf_coef=reward_vf_coef,
            cost_vf_coef=cost_vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            create_eval_env=create_eval_env,
            seed=seed,
            _init_setup_model=False,
        )

        self.algo_type = algo_type
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.clip_range = clip_range
        self.clip_range_reward_vf = clip_range_reward_vf
        self.clip_range_cost_vf = clip_range_cost_vf
        self.target_kl = target_kl

        self.penalty_initial_value = penalty_initial_value
        self.penalty_learning_rate = penalty_learning_rate
        self.penalty_min_value = penalty_min_value
        self.update_penalty_after = update_penalty_after
        self.budget = budget
        # per_agent=True: fully decentralized training (variant D); needs PerAgentTwoCriticsMlpPolicy
        self.per_agent = per_agent
        self.agent_budgets = agent_budgets
        self.pid_kwargs = pid_kwargs

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super(PPOLagrangian, self)._setup_model()

        if self.algo_type == 'lagrangian':
            self.dual = DualVariable(self.budget, self.penalty_learning_rate, self.penalty_initial_value, self.penalty_min_value)
        elif self.algo_type == 'pidlagrangian':
            self.dual = PIDLagrangian(alpha=self.pid_kwargs['alpha'],
                                      penalty_init=self.pid_kwargs['penalty_init'],
                                      Kp=self.pid_kwargs['Kp'],
                                      Ki=self.pid_kwargs['Ki'],
                                      Kd=self.pid_kwargs['Kd'],
                                      pid_delay=self.pid_kwargs['pid_delay'],
                                      delta_p_ema_alpha=self.pid_kwargs['delta_p_ema_alpha'],
                                      delta_d_ema_alpha=self.pid_kwargs['delta_d_ema_alpha'])
        else:
            raise ValueError("Unrecognized value for argument 'algo_type' in PPOLagrangian")
        if self.per_agent:
            if not hasattr(self.policy, "agent_policies"):
                raise ValueError("per_agent needs a policy with one network per agent (PerAgentTwoCriticsMlpPolicy)")
            if self.algo_type != 'lagrangian':
                raise ValueError("per_agent is implemented for algo_type 'lagrangian' only")
            budgets = self.agent_budgets if self.agent_budgets is not None else [self.budget, self.budget]
            if len(budgets) != 2:
                raise ValueError("agent_budgets must have one value per agent (2)")
            self.agent_duals = [DualVariable(b, self.penalty_learning_rate, self.penalty_initial_value,
                                             self.penalty_min_value) for b in budgets]
        # Initialize schedules for policy/value clipping
        self.clip_range = get_schedule_fn(self.clip_range)
        if self.clip_range_reward_vf is not None:
            if isinstance(self.clip_range_reward_vf, (float, int)):
                assert self.clip_range_reward_vf > 0, "`clip_range_vf` must be positive, " "pass `None` to deactivate vf clipping"

            self.clip_range_reward_vf = get_schedule_fn(self.clip_range_reward_vf)

        if self.clip_range_cost_vf is not None:
            if isinstance(self.clip_range_cost_vf, (float, int)):
                assert self.clip_range_cost_vf > 0, "`clip_range_vf` must be positive, " "pass `None` to deactivate vf clipping"

            self.clip_range_cost_vf = get_schedule_fn(self.clip_range_cost_vf)

    def train(self) -> None:
        """
        Update policy using the currently gathered
        rollout buffer.
        """
        if self.per_agent:
            return self._train_per_agent()
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)
        # Optional: clip range for the value functions
        if self.clip_range_reward_vf is not None:
            clip_range_reward_vf = self.clip_range_reward_vf(self._current_progress_remaining)
        if self.clip_range_cost_vf is not None:
            clip_range_cost_vf = self.clip_range_cost_vf(self._current_progress_remaining)

        entropy_losses, all_kl_divs = [], []
        pg_losses, reward_value_losses, cost_value_losses = [], [], []
        clip_fractions = []

        # Train for gradient_steps epochs
        early_stop_epoch = self.n_epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                # Re-sample the noise matrix because the log_std has changed
                # if that line is commented (as in SAC)
                if self.use_sde:
                    self.policy.reset_noise(self.batch_size)

                reward_values, cost_values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                reward_values = reward_values.flatten()
                cost_values = cost_values.flatten()

                # Normalize reward advantages
                reward_advantages = rollout_data.reward_advantages - rollout_data.reward_advantages.mean()
                reward_advantages /= (rollout_data.reward_advantages.std() + 1e-8)

                # Center but NOT rescale cost advantages
                cost_advantages = rollout_data.cost_advantages - rollout_data.cost_advantages.mean()
                #cost_advantages /= (rollout_data.cost_advantages.std() + 1e-8)

                # Ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # Clipped surrogate loss
                policy_loss_1 = reward_advantages * ratio
                policy_loss_2 = reward_advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Add cost to loss
                current_penalty = self.dual.nu().item()
                policy_loss += current_penalty * th.mean(cost_advantages * ratio)
                policy_loss /= (1 + current_penalty)

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_reward_vf is None:
                    # No clipping
                    reward_values_pred = reward_values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    reward_values_pred = rollout_data.old_reward_values + th.clamp(
                        reward_values - rollout_data.old_reward_values, -clip_range_reward_vf, clip_range_reward_vf
                    )

                if self.clip_range_cost_vf is None:
                    # No clipping
                    cost_values_pred = cost_values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the cost scaling
                    cost_values_pred = rollout_data.old_cost_values + th.clamp(
                        cost_values - rollout_data.old_cost_values, -clip_range_cost_vf, clip_range_cost_vf
                    )

                # Value loss using the TD(gae_lambda) target
                reward_value_loss = F.mse_loss(rollout_data.reward_returns, reward_values_pred)
                cost_value_loss = F.mse_loss(rollout_data.cost_returns, cost_values_pred)
                reward_value_losses.append(reward_value_loss.item())
                cost_value_losses.append(cost_value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = (policy_loss
                        + self.ent_coef * entropy_loss
                        + self.reward_vf_coef * reward_value_loss
                        + self.cost_vf_coef * cost_value_loss)

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                approx_kl_divs.append(th.mean(rollout_data.old_log_prob - log_prob).detach().cpu().numpy())

            all_kl_divs.append(np.mean(approx_kl_divs))

            if self.target_kl is not None and np.mean(approx_kl_divs) > 1.5 * self.target_kl:
                early_stop_epoch = epoch
                if self.verbose > 0:
                    print(f"Early stopping at step {epoch} due to reaching max kl: {np.mean(approx_kl_divs):.2f}")
                break

        self._n_updates += self.n_epochs

        # Update dual variable using original (unnormalized) cost
        # TODO: Experiment with discounted cost.
        average_cost = np.mean(self.rollout_buffer.orig_costs)
        total_cost = np.sum(self.rollout_buffer.orig_costs)
        if self.update_penalty_after is None or ((self._n_updates/self.n_epochs) % self.update_penalty_after == 0):
            self.dual.update_parameter(average_cost)

        mean_reward_advantages = np.mean(self.rollout_buffer.reward_advantages.flatten())
        mean_cost_advantages = np.mean(self.rollout_buffer.cost_advantages.flatten())

        explained_reward_var = explained_variance(self.rollout_buffer.reward_returns.flatten(), self.rollout_buffer.reward_values.flatten())
        explained_cost_var = explained_variance(self.rollout_buffer.cost_returns.flatten(), self.rollout_buffer.cost_values.flatten())

        # Logs
        logger.record("train/entropy_loss", np.mean(entropy_losses))
        logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        logger.record("train/reward_value_loss", np.mean(reward_value_losses))
        logger.record("train/cost_value_loss", np.mean(cost_value_losses))
        logger.record("train/approx_kl", np.mean(approx_kl_divs))
        logger.record("train/clip_fraction", np.mean(clip_fractions))
        logger.record("train/loss", loss.item())
        logger.record("train/mean_reward_advantages", mean_reward_advantages)
        logger.record("train/mean_cost_advantages", mean_cost_advantages)
        logger.record("train/reward_explained_variance", explained_reward_var)
        logger.record("train/cost_explained_variance", explained_cost_var)
        logger.record("train/nu", self.dual.nu().item())
        logger.record("train/nu_loss", self.dual.loss.item())
        logger.record("train/average_cost", average_cost)
        logger.record("train/total_cost", total_cost)
        logger.record("train/early_stop_epoch", early_stop_epoch)
        if hasattr(self.policy, "log_std"):
            logger.record("train/std", th.exp(self.policy.log_std).mean().item())
        logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        logger.record("train/clip_range", clip_range)
        if self.clip_range_reward_vf is not None:
            logger.record("train/clip_range_reward_vf", clip_range_reward_vf)
        if self.clip_range_cost_vf is not None:
            logger.record("train/clip_range_cost_vf", clip_range_cost_vf)

    def _train_per_agent(self) -> None:
        """Fully decentralized update (separate networks per agent, from PerAgentTwoCriticsPolicy).

        Two independent PPO-Lagrangian learners on one two-row buffer. Each agent has its own loss
        (a mean over its own rows only), its own optimizer, its own gradient clipping, its own KL early
        stopping, and its own multiplier and budget. Rows are assigned by the one-hot agent id
        (row 2s = agent 0, row 2s+1 = agent 1).
        """
        n_agents = 2
        policies = self.policy.agent_policies
        for p in policies:
            self._update_learning_rate(p.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_reward_vf = None if self.clip_range_reward_vf is None else \
            self.clip_range_reward_vf(self._current_progress_remaining)
        clip_range_cost_vf = None if self.clip_range_cost_vf is None else \
            self.clip_range_cost_vf(self._current_progress_remaining)

        nus = [d.nu().item() for d in self.agent_duals]        # fixed during this update
        active = [True] * n_agents
        early_stop_epoch = [self.n_epochs] * n_agents
        last_kl = [0.0] * n_agents
        logs = {k: [[] for _ in range(n_agents)] for k in ("entropy", "pg", "rv", "cv", "clip")}

        for epoch in range(self.n_epochs):
            kl_batches = [[] for _ in range(n_agents)]
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()
                if self.use_sde:
                    for p in policies:
                        p.reset_noise(self.batch_size)

                obs = rollout_data.observations
                is_a1 = self.policy.agent1_mask(obs)
                masks = (~is_a1, is_a1)
                reward_values, cost_values, log_prob, entropy = self.policy.evaluate_actions(obs, actions)
                reward_values = reward_values.flatten()
                cost_values = cost_values.flatten()
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                total_loss = None
                stepping = [False] * n_agents
                for i, m in enumerate(masks):
                    n_rows = int(m.sum())
                    if n_rows == 0:
                        continue
                    with th.no_grad():
                        kl_batches[i].append(th.mean(rollout_data.old_log_prob[m] - log_prob[m]).item())
                    if not active[i] or n_rows < 2:
                        continue

                    ra = rollout_data.reward_advantages[m]
                    ra = (ra - ra.mean()) / (ra.std() + 1e-8)          # normalized within this agent
                    ca = rollout_data.cost_advantages[m]
                    ca = ca - ca.mean()                                  # centered, not rescaled
                    r = ratio[m]
                    surrogate = th.min(ra * r, ra * th.clamp(r, 1 - clip_range, 1 + clip_range))
                    pg_loss = ((-surrogate + nus[i] * ca * r) / (1 + nus[i])).mean()

                    rv = reward_values[m]
                    if clip_range_reward_vf is not None:
                        old = rollout_data.old_reward_values[m]
                        rv = old + th.clamp(rv - old, -clip_range_reward_vf, clip_range_reward_vf)
                    cv = cost_values[m]
                    if clip_range_cost_vf is not None:
                        old = rollout_data.old_cost_values[m]
                        cv = old + th.clamp(cv - old, -clip_range_cost_vf, clip_range_cost_vf)
                    rv_loss = F.mse_loss(rollout_data.reward_returns[m], rv)
                    cv_loss = F.mse_loss(rollout_data.cost_returns[m], cv)
                    ent_loss = -th.mean(-log_prob[m]) if entropy is None else -th.mean(entropy[m])

                    agent_loss = (pg_loss + self.ent_coef * ent_loss
                                  + self.reward_vf_coef * rv_loss + self.cost_vf_coef * cv_loss)
                    # the agents' parameters are disjoint, so the sum gives each agent its own gradient
                    total_loss = agent_loss if total_loss is None else total_loss + agent_loss
                    stepping[i] = True

                    logs["pg"][i].append(pg_loss.item())
                    logs["rv"][i].append(rv_loss.item())
                    logs["cv"][i].append(cv_loss.item())
                    logs["entropy"][i].append(ent_loss.item())
                    logs["clip"][i].append(th.mean((th.abs(r - 1) > clip_range).float()).item())

                if total_loss is None:
                    continue
                for p in policies:
                    p.optimizer.zero_grad()
                total_loss.backward()
                for i, p in enumerate(policies):
                    if stepping[i]:                                     # stopped agents are not stepped at all
                        th.nn.utils.clip_grad_norm_(p.parameters(), self.max_grad_norm)
                        p.optimizer.step()

            for i in range(n_agents):
                if kl_batches[i]:
                    last_kl[i] = float(np.mean(kl_batches[i]))
                if active[i] and self.target_kl is not None and last_kl[i] > 1.5 * self.target_kl:
                    active[i] = False
                    early_stop_epoch[i] = epoch
                    if self.verbose > 0:
                        print(f"Agent {i}: early stopping at step {epoch} due to reaching max kl: {last_kl[i]:.2f}")
            if not any(active):
                break

        self._n_updates += self.n_epochs

        # Update each agent's dual variable from its own rows' original (unnormalized) cost
        costs = np.asarray(self.rollout_buffer.orig_costs)          # (n_steps, n_rows), not flattened by get()
        if costs.ndim != 2:
            raise RuntimeError("expected orig_costs of shape (n_steps, n_rows), got {0}".format(costs.shape))
        agent_costs = [float(np.mean(costs[:, i::2])) for i in range(n_agents)]
        average_cost = float(np.mean(costs))
        total_cost = float(np.sum(costs))
        if self.update_penalty_after is None or ((self._n_updates/self.n_epochs) % self.update_penalty_after == 0):
            for dual, c in zip(self.agent_duals, agent_costs):
                dual.update_parameter(c)

        explained_reward_var = explained_variance(self.rollout_buffer.reward_returns.flatten(), self.rollout_buffer.reward_values.flatten())
        explained_cost_var = explained_variance(self.rollout_buffer.cost_returns.flatten(), self.rollout_buffer.cost_values.flatten())

        def avg(key):
            vals = [v for i in range(n_agents) for v in logs[key][i]]
            return float(np.mean(vals)) if vals else float("nan")

        logger.record("train/entropy_loss", avg("entropy"))
        logger.record("train/policy_gradient_loss", avg("pg"))
        logger.record("train/reward_value_loss", avg("rv"))
        logger.record("train/cost_value_loss", avg("cv"))
        logger.record("train/approx_kl", float(np.mean(last_kl)))
        logger.record("train/clip_fraction", avg("clip"))
        logger.record("train/mean_reward_advantages", np.mean(self.rollout_buffer.reward_advantages.flatten()))
        logger.record("train/mean_cost_advantages", np.mean(self.rollout_buffer.cost_advantages.flatten()))
        logger.record("train/reward_explained_variance", explained_reward_var)
        logger.record("train/cost_explained_variance", explained_cost_var)
        nus_after = [d.nu().item() for d in self.agent_duals]
        logger.record("train/nu", float(np.mean(nus_after)))
        logger.record("train/nu_loss", float(np.mean([d.loss.item() for d in self.agent_duals])))
        logger.record("train/average_cost", average_cost)
        logger.record("train/total_cost", total_cost)
        logger.record("train/early_stop_epoch", float(np.mean(early_stop_epoch)))
        stds = [th.exp(p.log_std).mean().item() for p in policies]
        logger.record("train/std", float(np.mean(stds)))
        for i in range(n_agents):
            logger.record("train/nu_agent{0}".format(i), nus_after[i])
            logger.record("train/average_cost_agent{0}".format(i), agent_costs[i])
            logger.record("train/std_agent{0}".format(i), stds[i])
            logger.record("train/approx_kl_agent{0}".format(i), last_kl[i])
            logger.record("train/early_stop_epoch_agent{0}".format(i), early_stop_epoch[i])
            logger.record("train/policy_gradient_loss_agent{0}".format(i),
                          float(np.mean(logs["pg"][i])) if logs["pg"][i] else float("nan"))
        logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        logger.record("train/clip_range", clip_range)

    def learn(
        self,
        total_timesteps: int,
        cost_function: Union[str,Callable],
        callback: MaybeCallback = None,
        log_interval: int = 1,
        eval_env: Optional[GymEnv] = None,
        eval_freq: int = -1,
        n_eval_episodes: int = 5,
        tb_log_name: str = "PPOLagrangian",
        eval_log_path: Optional[str] = None,
        reset_num_timesteps: bool = True,
    ) -> "PPOLagrangian":

        return super(PPOLagrangian, self).learn(
            total_timesteps=total_timesteps,
            cost_function=cost_function,
            callback=callback,
            log_interval=log_interval,
            eval_env=eval_env,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            tb_log_name=tb_log_name,
            eval_log_path=eval_log_path,
            reset_num_timesteps=reset_num_timesteps,
        )
