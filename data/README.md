# Data (not included)

All prices come from LSEG Workspace and are licensed, so they are not shared here.
With an LSEG Workspace licence, `python code/d01_fetch_market.py india us` downloads them into `data/market/`.
The Indian stock panel is read from `data/panels/levels_daily.csv` (daily log prices of NIFTY 500 stocks, hubs and the index).

Daily returns and the daily forecast series built from them are not shared either. The scripts in `code/` write them to
`results/`, after which `make_figures.py` draws every result figure.
