"""Quick check of the per-agent policy used by variant D (no MuJoCo needed).

Run from the repo root:
    export PYTHONPATH="$PWD:$PWD/algos/icrl:$PYTHONPATH"
    python tests/test_per_agent_policy.py
"""
import numpy as np
import torch as th
from gym import spaces

from stable_baselines3.ppo_lag.policies import PerAgentTwoCriticsPolicy

OBS, ID, ACT = 152, 2, 2
obs_space = spaces.Box(-np.inf, np.inf, (OBS + ID,), np.float32)
act_space = spaces.Box(-1.0, 1.0, (ACT,), np.float32)

rows = np.random.randn(6, OBS + ID).astype(np.float32)
rows[:, OBS:] = 0.0
rows[0::2, OBS] = 1.0          # rows 0, 2, 4 = agent 0
rows[1::2, OBS + 1] = 1.0      # rows 1, 3, 5 = agent 1
obs = th.as_tensor(rows)
x = obs[:, :OBS]               # what the networks should see: the environment's observation only

pol = PerAgentTwoCriticsPolicy(obs_space, act_space, lambda _: 3e-5)   # default net_arch: 64x64 each
in_dims = [p.observation_space.shape[0] for p in pol.agent_policies]
assert in_dims == [OBS, OBS], "network inputs {0}".format(in_dims)

act = pol._predict(obs, deterministic=True)
a0 = pol.agent_policies[0]._predict(x, deterministic=True)
a1 = pol.agent_policies[1]._predict(x, deterministic=True)
assert th.allclose(act[0::2], a0[0::2]) and th.allclose(act[1::2], a1[1::2]), "routing of actions"

v, cv, lp, ent = pol.evaluate_actions(obs, act)
v0, cv0, _, _ = pol.agent_policies[0].evaluate_actions(x, act)
v1, cv1, _, _ = pol.agent_policies[1].evaluate_actions(x, act)
assert th.allclose(v[0::2], v0[0::2]) and th.allclose(v[1::2], v1[1::2]), "routing of reward values"
assert th.allclose(cv[0::2], cv0[0::2]) and th.allclose(cv[1::2], cv1[1::2]), "routing of cost values"

# a loss on agent 0's rows gives gradients to agent 0's networks only
for p in pol.agent_policies:
    p.optimizer.zero_grad()
lp[0::2].sum().backward()
g0 = sum(p.grad.abs().sum().item() for p in pol.agent_policies[0].parameters() if p.grad is not None)
g1 = sum(p.grad.abs().sum().item() for p in pol.agent_policies[1].parameters() if p.grad is not None)
assert g0 > 0 and g1 == 0, "gradient isolation ({0}, {1})".format(g0, g1)

# each agent's own optimizer holds exactly that agent's parameters, and stepping one leaves the other unchanged
for p in pol.agent_policies:
    ids = {id(q) for g in p.optimizer.param_groups for q in g["params"]}
    assert ids == {id(q) for q in p.parameters()}, "per-agent optimizer"
before = [q.detach().clone() for q in pol.agent_policies[1].parameters()]
pol.agent_policies[0].optimizer.step()
assert all(th.equal(a, b) for a, b in zip(before, pol.agent_policies[1].parameters())), "optimizer isolation"

# save / load round trip through the policy's own data
pol2 = PerAgentTwoCriticsPolicy(**pol._get_data())
pol2.load_state_dict(pol.state_dict())
assert th.allclose(pol2._predict(obs, deterministic=True), pol._predict(obs, deterministic=True)), "save/load"
print("all checks passed (network inputs {0})".format(in_dims))
