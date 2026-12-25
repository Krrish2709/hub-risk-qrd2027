"""Step 1b. Merge the screen, add Benjamini-Hochberg q-values and the nested threshold tiers.

Families for the BH correction: every tested (stock, hub) pair within one frequency, separately for the
Engle-Granger p-values and for each Granger direction. The fitting universe is the most relaxed tier
(EG p < 0.10); every stricter p, q or Granger tier is a subset of it, so the whole threshold sweep is
evaluated on fits that already exist and no pair is refitted after its result is seen.
"""
import json

import numpy as np
import pandas as pd

from common import CFG, FREQS, RES, bh_qvalues, hub_metadata, write_csv_gz

S = RES / 'screen'
parts = []
for f in FREQS:
    for h in hub_metadata().RIC:
        p = S / 'checkpoints' / f'{f}_{h.replace("/", "_")}.csv'
        if not p.exists():
            raise SystemExit(f'missing screen checkpoint {p.name}; rerun s01_screen.py')
        parts.append(pd.read_csv(p))
t = pd.concat(parts, ignore_index=True)
summary = {}
for f in FREQS:
    m = t.frequency.eq(f) & t.status.eq('tested')
    t.loc[m, 'q_bh'] = bh_qvalues(t.loc[m, 'p'])
    t.loc[m, 'granger_hub_to_stock_q'] = bh_qvalues(t.loc[m, 'granger_hub_to_stock_p'])
    t.loc[m, 'granger_stock_to_hub_q'] = bh_qvalues(t.loc[m, 'granger_stock_to_hub_p'])
tested = t.status.eq('tested')
for p in CFG['screen']['eg_p_tiers']:
    t[f'eg_p_lt_{p:g}'] = tested & (t.p < p)
for q in CFG['screen']['bh_q_tiers']:
    t[f'bh_q_lt_{q:g}'] = tested & (t.q_bh < q)
t['fit_universe'] = tested & (t.p < CFG['screen']['fit_universe_p'])
write_csv_gz(t, S / 'screen_all.csv.gz', index=False)
cand = t[t.fit_universe].sort_values(['frequency', 'p']).reset_index(drop=True)
cand['key'] = cand.frequency + '_' + cand.pair_id
assert not cand.key.duplicated().any()
write_csv_gz(cand, S / 'fit_universe.csv.gz', index=False)
for f in FREQS:
    x = t[t.frequency.eq(f)]
    xt = x[x.status.eq('tested')]
    summary[f] = dict(pairs=len(x), tested=len(xt), median_block=float(x.nobs.median()),
                      **{f'eg_p<{p:g}': int((xt.p < p).sum()) for p in CFG['screen']['eg_p_tiers']},
                      **{f'bh_q<{q:g}': int((xt.q_bh < q).sum()) for q in CFG['screen']['bh_q_tiers']},
                      both_I1=int(xt.both_I1.sum()),
                      eg_p05_and_both_I1=int(((xt.p < .05) & xt.both_I1).sum()),
                      granger_hub_to_stock_p05=int((xt.granger_hub_to_stock_p < .05).sum()),
                      granger_hub_to_stock_q10=int((xt.granger_hub_to_stock_q < .10).sum()),
                      expected_false_eg_p05_under_null=round(.05 * len(xt), 1))
summary['fit_universe_keys'] = int(len(cand))
(S / 'screen_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
