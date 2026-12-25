#!/bin/bash
#SBATCH --job-name=bsb_finish
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=1-12:00:00
#SBATCH --output=%x_%j.out
# Picks up any VECM key left unfinished (time limit), then MS-GARCH and the final collect.
source "$HOME/fbsb/hub_screen/cluster/env.sh"
python run_all.py --workers "$SLURM_CPUS_PER_TASK" --stages 2 3 4
