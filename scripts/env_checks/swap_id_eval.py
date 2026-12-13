"""Check whether a trained two-row policy uses the agent ID.

Runs the same episodes twice on one simulation:
  normal  : each row gets its own one-hot ID
  swapped : the two ID entries are exchanged in the raw observation, then normalized
            with the trained statistics, before the policy is queried
For each mode it reports per-agent return, violation rate, and how different the two
rows' deterministic actions are. Both agents receive the same base observation, so if
the policy ignored the ID it would output the same action for both rows.

Run from the repo root:
    export PYTHONPATH="$PWD:$PWD/algos/icrl:$PYTHONPATH"
    python scripts/env_checks/swap_id_eval.py --run-dir <run folder> --iteration 40 \
        --env-id SafetyPointMultiGoal1Pair-v0 --episodes 10
"""
import argparse, os, sys, tempfile
import numpy as np


def normalize(env, raw):
    if hasattr(env, "normalize_obs"):
        return env.normalize_obs(raw)
    if not getattr(env, "norm_obs", True):
        return raw
    rms = env.obs_rms
    return np.clip((raw - rms.mean) / np.sqrt(rms.var + env.epsilon), -env.clip_obs, env.clip_obs)


def run(env, model, n_episodes, seed, swap):
    rows = env.num_envs
    env.seed(seed)
    obs = env.reset()
    returns = np.zeros((n_episodes, rows))
    viol = np.zeros((n_episodes, rows))
    steps = np.zeros(n_episodes)
    act_diff, act_mag = [], []
    checked = False
    for ep in range(n_episodes):
        done = False
        while not done:
            raw = np.array(env.get_original_obs(), dtype=np.float32)
            if not checked:
                err = np.abs(normalize(env, raw) - obs).max()
                print("  sanity: re-normalized raw obs vs env obs, max diff {0:.2e}".format(err))
                checked = True
            if swap:
                id0, id1 = raw.shape[1] - 2, raw.shape[1] - 1
                raw[:, [id0, id1]] = raw[:, [id1, id0]]
                obs_in = normalize(env, raw)
            else:
                obs_in = obs
            action, _ = model.predict(obs_in, state=None, deterministic=True)
            action = np.asarray(action)
            act_diff.append(np.abs(action[0] - action[1]).mean())
            act_mag.append(np.abs(action).mean())
            obs, reward, dones, infos = env.step(action)
            for r in range(rows):
                returns[ep, r] += float(reward[r])
                viol[ep, r] += int(infos[r]["lag_cost"])
            steps[ep] += 1
            done = bool(np.all(dones))
    return returns, viol / steps[:, None], float(np.mean(act_diff)), float(np.mean(act_mag))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--iteration", required=True, help="iteration number (folder model_<i>_itrs)")
    ap.add_argument("--env-id", default="SafetyPointMultiGoal1Pair-v0")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    from common.cns_env import make_eval_env
    from stable_baselines3.common import vec_env
    from utils.data_utils import load_ppo_model

    stats = os.path.join(args.run_dir, "model_{0}_itrs".format(args.iteration), "train_env_stats.pkl")
    if not os.path.exists(stats):
        sys.exit("normalization statistics not found: {0}".format(stats))
    eval_env, _ = make_eval_env(env_id=args.env_id, config_path=None, save_dir=tempfile.mkdtemp(), group="PPO-Lag",
                                num_threads=1, mode="expert", use_cost=True, cost_info_str="cost", multi_env=False)
    env = vec_env.VecNormalizeWithCost.load(stats, eval_env.venv)
    env.training = False
    env.norm_reward = False
    model = load_ppo_model(args.run_dir, args.iteration, log_file=None)

    print("checkpoint {0}, {1} episodes, seed {2}".format(args.iteration, args.episodes, args.seed))
    for mode, swap in (("normal", False), ("swapped", True)):
        print(mode)
        ret, vr, diff, mag = run(env, model, args.episodes, args.seed, swap)
        for r in range(ret.shape[1]):
            print("  robot {0}: return {1:7.2f} +- {2:5.2f} | violations {3:5.1%}".format(
                r, ret[:, r].mean(), ret[:, r].std(), vr[:, r].mean()))
        print("  mean |a0 - a1| = {0:.4f}   (mean |a| = {1:.4f})".format(diff, mag))
    env.close()


if __name__ == "__main__":
    main()