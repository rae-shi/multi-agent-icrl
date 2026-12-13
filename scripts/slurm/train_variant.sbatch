#!/bin/bash
#SBATCH --account=def-s2ganapa
#SBATCH --job-name=train_variant
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=train_variant_%j.out
# Usage (repo root): sbatch [--job-name=NAME] [--time=HH:MM:SS] scripts/slurm/train_variant.sbatch CONFIG [SEED]
# Records the git commit in the log and, after training, in <run folder>/git_info.txt.

set -e
CFG=${1:?usage: sbatch scripts/slurm/train_variant.sbatch CONFIG [SEED]}
SEED=${2:-123}
cd "$SLURM_SUBMIT_DIR"
[ -f "$CFG" ] || { echo "config not found: $CFG"; exit 1; }
REPO=$PWD
LOG="$REPO/train_variant_${SLURM_JOB_ID}.out"

# --- code version -------------------------------------------------------------------------------
COMMIT=$(git rev-parse HEAD)
BRANCH=$(git rev-parse --abbrev-ref HEAD)
DIRTY=$(git status --porcelain --untracked-files=no)
echo "commit: $COMMIT ($BRANCH)"
if [ -n "$DIRTY" ]; then
  echo "WARNING: uncommitted changes to tracked files; the commit does not fully describe this run:"
  echo "$DIRTY"
fi

module load StdEnv/2023 glfw/3.3.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/projects/def-s2ganapa/raeshi/venv_safety/bin/activate
export PYGLFW_LIBRARY=$(find "$EBROOTGLFW" -name "libglfw.so*" | head -1)
export MUJOCO_GL=egl
export PYTHONPATH="$REPO:$REPO/algos/icrl:${PYTHONPATH:-}"
echo "job: $SLURM_JOB_ID ($SLURM_JOB_NAME) | config: $CFG | seed: $SEED | python: $(which python)"
grep -n "task:\|n_iters\|save_every\|train_env_id\|policy_name\|budget\|per_agent\|forward_timesteps\|batch_size" "$CFG"

cd algos/icrl/interface
status=0
python train_policy.py ../../../"$CFG" -n 8 -s "$SEED" || status=$?

# --- save the code version next to the results --------------------------------------------------
RUN_DIR=$(grep -a -m1 "^Saving to the file:" "$LOG" | sed 's/^Saving to the file: //')
if [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ]; then
  {
    echo "commit: $COMMIT"
    echo "branch: $BRANCH"
    echo "job: $SLURM_JOB_ID ($SLURM_JOB_NAME)"
    echo "config: $CFG"
    echo "seed: $SEED"
    echo "exit status: $status"
    if [ -n "$DIRTY" ]; then echo "uncommitted changes:"; echo "$DIRTY"; fi
  } > "$RUN_DIR/git_info.txt"
  echo "wrote $RUN_DIR/git_info.txt"
else
  echo "WARNING: run folder not found in $LOG; git_info.txt not written"
fi
exit $status
