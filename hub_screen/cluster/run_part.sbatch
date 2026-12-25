#!/bin/bash
#SBATCH --job-name=bsb_part
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=1-12:00:00
#SBATCH --output=%x_%j.out
# One multi-core job of the pipeline. PART=0 also runs the screen; PART=1 waits for the fit universe.
# The cluster limits the "course" QOS to 2 running jobs per user, so the VECM stage is split in two parts.
source "$HOME/fbsb/hub_screen/cluster/env.sh"
PART=${PART:-0}
if [ "$PART" = "0" ]; then
  python run_all.py --workers "$SLURM_CPUS_PER_TASK" --stages 1 1b 2 --part 0 --nparts 2
else
  while [ ! -f "$BSB_ROOT/results/screen/fit_universe.csv.gz" ]; do sleep 60; done
  sleep 120
  python run_all.py --workers "$SLURM_CPUS_PER_TASK" --stages 2 --part 1 --nparts 2
fi
