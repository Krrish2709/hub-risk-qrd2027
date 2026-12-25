# Sourced by every Slurm job. Uses the "bsb" conda environment by its absolute path, because
# "conda activate" does not take effect reliably inside batch jobs on this cluster.
export PATH="$HOME/.conda/envs/bsb/bin:$PATH"
export BSB_ROOT="$HOME/fbsb"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="/tmp/bsb_${USER}_${SLURM_JOB_ID:-login}"
mkdir -p "$TMPDIR"
cd "$BSB_ROOT/hub_screen"
python -c "import sys; assert sys.executable.startswith('$HOME/.conda/envs/bsb'), sys.executable" || { echo "wrong python: $(which python)"; return 1; }
# Large intermediate files go to /scratch (the /home quota is 10 GB); the small results stay in ~/fbsb/results.
SCR="/scratch/$USER/bsb"
if mkdir -p "$SCR/vecm_posterior" "$SCR/msgarch_paths" 2>/dev/null; then
  export BSB_POSTERIOR_DIR="$SCR/vecm_posterior" BSB_PATHS_DIR="$SCR/msgarch_paths"
fi
