#!/bin/bash
#SBATCH --account=def-s2ganapa
#SBATCH --job-name=train_variant
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=train_variant_%j.out
# Usage (repo root): sbatch [--job-name=NAME] [--time=HH:MM:SS] scripts/slurm/train_variant.sbatch CONFIG [SEED]

set -e
CFG=${1:?usage: sbatch scripts/slurm/train_variant.sbatch CONFIG [SEED]}
SEED=${2:-123}
cd "$SLURM_SUBMIT_DIR"
[ -f "$CFG" ] || { echo "config not found: $CFG"; exit 1; }
module load StdEnv/2023 glfw/3.3.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/projects/def-s2ganapa/raeshi/venv_safety/bin/activate
export PYGLFW_LIBRARY=$(find "$EBROOTGLFW" -name "libglfw.so*" | head -1)
export MUJOCO_GL=egl
export PYTHONPATH="$PWD:$PWD/algos/icrl:${PYTHONPATH:-}"
echo "config: $CFG | seed: $SEED | python: $(which python)"
grep -n "task:\|n_iters\|save_every\|train_env_id\|policy_name\|budget\|per_agent\|forward_timesteps\|batch_size" "$CFG"

cd algos/icrl/interface
python train_policy.py ../../../"$CFG" -n 8 -s "$SEED"
