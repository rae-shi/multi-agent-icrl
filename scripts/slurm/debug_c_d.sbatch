#!/bin/bash
#SBATCH --account=def-s2ganapa
#SBATCH --job-name=debug_c_d
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=debug_c_d_%j.out

set -e
cd "$SLURM_SUBMIT_DIR"                      # submit from the repo root
module load StdEnv/2023 glfw/3.3.8
source ~/projects/def-s2ganapa/raeshi/venv_safety/bin/activate
export PYGLFW_LIBRARY=$(find "$EBROOTGLFW" -name "libglfw.so*" | head -1)
export MUJOCO_GL=egl
export PYTHONPATH="$PWD:$PWD/algos/icrl:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "python: $(which python)"

echo "===== 1. policy test ====="
python tests/test_per_agent_policy.py

# short copies of the two configs: 2 iterations, 2 evaluation episodes, 2 rollouts per iteration
mkdir -p configs/multigoal/debug
make_debug () {   # $1 = source config, $2 = forward_timesteps for 2 rollouts
  local out=configs/multigoal/debug/$(basename "$1" .yaml)_debug.yaml
  sed -e "s/^task: '\(.*\)'/task: '\1-debug'/" \
      -e "s/^  n_iters: .*/  n_iters: 2/" \
      -e "s/^  save_every: .*/  save_every: 1/" \
      -e "s/^  n_eval_episodes: .*/  n_eval_episodes: 2/" \
      -e "s/^  forward_timesteps: .*/  forward_timesteps: $2/" "$1" > "$out"
  echo "$out"
}
CFG_D=$(make_debug configs/multigoal/train_ppo_lag_MG1Pair_point_decentral_budget3p0.yaml 40000)  # 16 rows x 2048 = 32,768 per rollout
CFG_C=$(make_debug configs/multigoal/train_ppo_lag_MG1Joint_point_budget3p0.yaml 20000)           #  8 rows x 2048 = 16,384 per rollout
grep -n "task:\|n_iters\|forward_timesteps\|policy_name\|per_agent\|train_env_id" "$CFG_D" "$CFG_C"

cd algos/icrl/interface

echo "===== 2. debug run: variant D (fully decentralized) ====="
python train_policy.py ../../../"$CFG_D" -n 8 -s 123

echo "===== 3. debug run: variant C (centralized controller) ====="
python train_policy.py ../../../"$CFG_C" -n 8 -s 123

echo "===== all done ====="