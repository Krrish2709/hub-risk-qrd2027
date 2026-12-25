#!/bin/bash
# bash ~/fbsb/hub_screen/cluster/status.sh   -> one-screen progress report
R="$HOME/fbsb/results"
squeue -u "$USER" -o "%.8i %.12j %.8T %.10M %.6C %R"
echo "screen checkpoints: $(ls $R/screen/checkpoints 2>/dev/null | grep -c csv) / 237"
[ -f $R/screen/fit_universe.csv.gz ] && echo "fit universe keys: $(($(zcat $R/screen/fit_universe.csv.gz | wc -l)-1))" && cat $R/screen/screen_summary.json | head -50
echo "VECM done: $(ls $R/vecm 2>/dev/null | grep -c json)   pass: $(grep -l '"status": "fit_diagnostics_pass"' $R/vecm/*.json 2>/dev/null | wc -l)   errors: $(grep -l '"status": "fit_error"' $R/vecm/*.json 2>/dev/null | wc -l)"
echo "MS-GARCH done: $(ls $R/msgarch/fits 2>/dev/null | grep -c json)"
[ -f $R/PIPELINE_DONE ] && echo "PIPELINE DONE"
for f in $HOME/fbsb/hub_screen/cluster/logs/bsb_*.out; do [ -f "$f" ] && echo "== $(basename $f)" && grep -E "^\[|smoke|Error|error|Traceback" "$f" | tail -3; done
