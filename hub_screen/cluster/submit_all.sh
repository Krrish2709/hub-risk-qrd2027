#!/bin/bash
# Run once on the HPC login node:  bash ~/fbsb/hub_screen/cluster/submit_all.sh
# Two 64-core jobs (screen + VECM half each), then one job for the remaining VECM keys, MS-GARCH and collect.
set -e
H="$HOME/fbsb/hub_screen/cluster"; mkdir -p "$H/logs"; cd "$H/logs"
source "$H/env.sh"
python -c "import pymc, statsmodels, numba, arviz; print('environment OK: pymc', pymc.__version__)"
python -m py_compile *.py && echo "code compiles"
cd "$H/logs"
A=$(sbatch --parsable --export=ALL,PART=0 "$H/run_part.sbatch")
B=$(sbatch --parsable --export=ALL,PART=1 "$H/run_part.sbatch")
C=$(sbatch --parsable --dependency=afterany:$A:$B "$H/run_finish.sbatch")
echo "submitted PART0=$A PART1=$B FINISH=$C" | tee "$H/logs/submitted.txt"
squeue -u "$USER"
