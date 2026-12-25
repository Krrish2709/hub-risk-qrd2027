"""Figures for the QRD 2027 paper, drawn from the result files in results/.
Figures that need daily series are skipped unless the full run has been done with LSEG data.

Usage (from the repository root):
    python make_figures.py --results results --out figures
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OURS = "#257de0"      # the managed / recommended model
BASE = "#f47230"      # buy-and-hold / equal weight / benchmark
GREY = "#8c8c8c"
INK = "#191919"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "mathtext.fontset": "cm",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": "#b0b0b0",
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
COL = 3.35  # one column width, inches


def drawdown(ret):
    """Fall from the highest value so far, counting the starting value of 1."""
    wealth = (1 + ret.fillna(0)).cumprod()
    return wealth / wealth.cummax().clip(lower=1.0) - 1


def fig_drawdown(res, out):
    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.3), sharex=True)
    for ax, mkt, name in zip(axes, ["india", "us"], ["India: NIFTY 50", "United States: S&P 500"]):
        d = pd.read_csv(res / "stress" / f"hist_{mkt}_daily.csv", parse_dates=["Date"], index_col="Date")
        bh, vt = drawdown(d["BH"]) * 100, drawdown(d["VT_GARCH-t"]) * 100
        ax.fill_between(bh.index, bh, 0, color=BASE, alpha=0.18, linewidth=0)
        ax.plot(bh.index, bh, color=BASE, lw=0.7, label=f"Buy and hold (worst {bh.min():.0f}%)")
        ax.plot(vt.index, vt, color=OURS, lw=0.8, label=f"Volatility-managed (worst {vt.min():.0f}%)")
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_ylabel("Fall from peak (%)")
        ax.set_ylim(-68, 3)
        ax.legend(loc="lower right", frameon=False, handlelength=1.4)
    import matplotlib.dates as mdates
    axes[1].xaxis.set_major_locator(mdates.YearLocator(3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout(h_pad=0.6)
    fig.savefig(out / "fig_drawdown.pdf")
    plt.close(fig)


BASEL_MODELS = [("GJR-skt", "Skewed-$t$ GJR"), ("GARCH-X", "HubGARCH\n(Proposed)"), ("GARCH-t", "Student-$t$ GARCH"),
                ("MS-GARCH", "Regime-\nswitching"), ("EWMA", "RiskMetrics"), ("HS", "Historical\nsimulation")]


def fig_basel(res, out):
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    y = np.arange(len(BASEL_MODELS))[::-1]
    for k, (mkt, col, name) in enumerate([("india", OURS, "India"), ("us", BASE, "United States")]):
        b = pd.read_csv(res / "extensions" / f"tail_{mkt}_basel.csv").set_index("model")
        vals = [100 * b.loc[m, "share_red"] for m, _ in BASEL_MODELS]
        ys = y + (0.5 - k) * 0.38
        ax.barh(ys, vals, height=0.36, color=col, label=name)
        for yb, v in zip(ys, vals):
            ax.text(v + 0.12, yb, f"{v:.1f}", va="center", fontsize=6.4, color="#444444")
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace("-\n", "-").replace("\n", " ") for _, n in BASEL_MODELS])
    mark_ours(ax, "y")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Days in the Basel red zone (%), 2008-2026")
    ax.set_xlim(0, 10)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2)
    fig.savefig(out / "fig_basel.pdf")
    plt.close(fig)


AUC_PRED = [("sigma_GARCH-t", "Student-$t$ GARCH"), ("sigma_MS-GARCH", "Regime-switching forecast"),
            ("vix_future", "VIX future"), ("hub_stress", "Hub-stress index"), ("neg_ret_22d", "Past month's loss")]


def fig_auc(res, out):
    a = pd.read_csv(res / "extensions" / "crash_auc.csv")
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    y = np.arange(len(AUC_PRED))[::-1]
    for k, (mkt, col, name) in enumerate([("india", OURS, "India"), ("us", BASE, "United States")]):
        s = a[(a.market == mkt) & (a.oos == "univariate")].set_index("predictor")
        v = np.array([s.loc[p, "auc"] for p, _ in AUC_PRED])
        ax.barh(y + (0.5 - k) * 0.38, v - 0.5, left=0.5, height=0.36, color=col, label=name)
    ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in AUC_PRED])
    mark_ours(ax, "y")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.5, 0.82)
    ax.set_xlabel("Crash-warning accuracy (AUC)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    fig.savefig(out / "fig_auc.pdf")
    plt.close(fig)


def fig_portfolio(res, out):
    mv = pd.read_csv(res / "extensions" / "minvar_bootstrap.csv")
    dcc = pd.read_csv(res / "extensions" / "dcc_books.csv")
    books = ["Inverse-vol.\nweights", "Min.-variance\n(GARCH-$t$)", "Min.-variance\n(+ DCC)"]
    vals = {}
    for mkt in ["india", "us"]:
        pm = pd.read_csv(res / mkt / "portfolio_bootstrap.csv")
        iv = pm[(pm["partition"] == "test") & (pm["rule"] == "IV_GT") & (pm["ref"] == "EW")]
        iv_ratio = iv["vol_ratio"].iloc[0] if len(iv) else np.nan
        m = mv[(mv.market == mkt) & (mv.rule == "MV_GARCH-t") & (mv.ref == "EW")]["vol_ratio"].iloc[0]
        d = dcc[(dcc.market == mkt) & (dcc.rule == "MV-DCC") & (dcc.ref == "EW")]["vol_ratio"].iloc[0]
        vals[mkt] = [100 * (1 - iv_ratio), 100 * (1 - m), 100 * (1 - d)]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    x = np.arange(3)
    for k, (mkt, col, name) in enumerate([("india", OURS, "India"), ("us", BASE, "United States")]):
        xs = x + (k - 0.5) * 0.38
        ax.bar(xs, vals[mkt], width=0.36, color=col, label=name)
        for xb, v in zip(xs, vals[mkt]):
            ax.text(xb, v + 0.8, f"{v:.0f}%", ha="center", fontsize=6.8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(books)
    ax.set_ylabel("Volatility cut vs\nequal weight (%)")
    ax.set_ylim(0, 40)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(out / "fig_portfolio.pdf")
    plt.close(fig)
    return vals


# ---------------------------------------------------------------- revision figures
HL = "#fff176"  # yellow highlight for our results


def mark_ours(ax, axis="x", match=("@@no-highlight@@",)):
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    for lab in labels:
        if any(m in lab.get_text() for m in match):
            lab.set_bbox(dict(facecolor=HL, edgecolor="none", pad=1.2))


def fig_benchmark_dm(res, out):
    """Stock-level forecast accuracy: benchmarks vs the selected Student-t GARCH (panel DM t of log score)."""
    bench = [("GARCH-N", "Gaussian GARCH"), ("MS-GARCH", "Regime-switching\n(Gaussian)"), ("EWMA", "RiskMetrics\n(EWMA)")]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    x = np.arange(len(bench))
    for k, (mkt, col, name) in enumerate([("india", OURS, "India"), ("us", BASE, "United States")]):
        d = pd.read_csv(res / mkt / "eval_dm.csv")
        d = d[(d.partition == "test") & (d.loss == "nlogscore")].set_index("model")
        v = [d.loc[m, "nw_t"] for m, _ in bench]
        xs = x + (k - 0.5) * 0.38
        ax.bar(xs, v, width=0.36, color=col, label=name)
        for xb, vv in zip(xs, v):
            ax.text(xb, vv + 0.3, f"{vv:.1f}", ha="center", fontsize=6.8)
    ax.axhline(1.96, color=GREY, ls=":", lw=0.8, label="5% significance")
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in bench])
    ax.set_ylabel("How much worse than\nStudent-$t$ GARCH (DM $t$)")
    ax.set_ylim(0, 15.5)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7)
    fig.savefig(out / "fig_benchmark_dm.pdf")
    plt.close(fig)


def fig_var_action(res, out):
    """Daily returns with our 1% VaR and historical simulation's, in two crises."""
    wins = [("india", "2008-09-01", "2009-03-31", "India, 2008-09 crisis"),
            ("us", "2020-02-01", "2020-06-30", "United States, 2020 COVID-19 crash")]
    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.4))
    for ax, (mkt, a, b, title) in zip(axes, wins):
        d = pd.read_csv(res / "stress" / f"hist_{mkt}_daily.csv", parse_dates=["Date"], index_col="Date").loc[a:b]
        r = d["r"] * 100
        ours, hs = d["GARCH-t|var1"] * 100, d["HS|var1"] * 100
        ax.bar(r.index, r, width=1.0, color="#b9b9b9", label="Daily return")
        ax.plot(ours.index, ours, color=OURS, lw=1.1, label="1% VaR, Student-$t$ GARCH")
        ax.plot(hs.index, hs, color=BASE, lw=1.1, ls="--", label="1% VaR, historical simulation")
        for s, col, mk in [(ours, OURS, "o"), (hs, BASE, "x")]:
            br = r[r < s]
            ax.scatter(br.index, br, s=10, color=col, marker=mk, zorder=3, linewidths=0.9)
        n_o, n_h = int((r < ours).sum()), int((r < hs).sum())
        ax.set_title(f"{title}: breaches {n_o} against {n_h}", loc="left", fontsize=7.6)
        ax.set_ylabel("Daily return (%)")
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1 if mkt == "us" else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y" if mkt == "india" else "%b"))
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=6.6)
    fig.tight_layout(h_pad=0.5)
    fig.savefig(out / "fig_var_action.pdf")
    plt.close(fig)


def fig_exposure(res, out):
    """Equity exposure chosen by the managed book in the two deepest crises."""
    wins = [("2008-02-01", "2009-12-31", "2008-09 financial crisis"), ("2020-01-01", "2020-12-31", "2020 COVID-19")]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    for ax, (a, b, title) in zip(axes, wins):
        for mkt, col, name in [("india", OURS, "India"), ("us", BASE, "United States")]:
            d = pd.read_csv(res / "stress" / f"hist_{mkt}_daily.csv", parse_dates=["Date"], index_col="Date").loc[a:b]
            ax.plot(d.index, 100 * d["VT_GARCH-t|exposure"], color=col, lw=1.0, label=name)
        ax.set_title(title, loc="left", fontsize=7.6)
        ax.xaxis.set_major_formatter(__import__("matplotlib.dates", fromlist=["x"]).DateFormatter("%b\n%y"))
        ax.xaxis.set_major_locator(__import__("matplotlib.dates", fromlist=["x"]).MonthLocator(bymonth=[1, 7] if a[:4] == "2008" else [1, 4, 7, 10]))
    axes[0].set_ylabel("Share invested (%)")
    axes[0].set_ylim(0, 105)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.07))
    fig.tight_layout(w_pad=0.4, rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig_exposure.pdf")
    plt.close(fig)


CRISES = {"india": ["GFC", "Euro debt crisis", "Taper tantrum", "China devaluation", "IL&FS default", "COVID crash",
                    "COVID aftermath", "Rate shock 2022", "FPI selloff 2024-25"],
          "us": ["GFC", "Flash crash", "US downgrade", "Q4 2018", "COVID crash", "COVID aftermath",
                 "Bear market 2022", "Tariff shock 2025", "Volmageddon"]}
CNAME = {"GFC": "2008 financial crisis", "IL&FS default": "IL&FS default 2018", "COVID crash": "COVID-19 crash",
         "COVID aftermath": "COVID-19 aftermath", "Rate shock 2022": "Rate shock 2022", "FPI selloff 2024-25":
         "Foreign sell-off 2024-25", "Euro debt crisis": "Euro debt crisis 2011", "Taper tantrum": "Taper tantrum 2013",
         "China devaluation": "China devaluation 2015", "Flash crash": "Flash crash 2010", "US downgrade":
         "US downgrade 2011", "Q4 2018": "Q4 2018 sell-off", "Bear market 2022": "Bear market 2022",
         "Tariff shock 2025": "Tariff shock 2025", "Volmageddon": "Volmageddon 2018"}


def fig_crises(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    for ax, mkt, name in zip(axes, ["india", "us"], ["India: NIFTY 50", "United States: S&P 500"]):
        e = pd.read_csv(res / "stress" / f"hist_{mkt}_episodes.csv")
        e = e[e.model == "BOOK:VT_GARCH-t"].set_index("episode")
        cr = CRISES[mkt]
        y = np.arange(len(cr))[::-1]
        bh = [-100 * e.loc[c, "bh_maxdd"] for c in cr]
        vt = [-100 * e.loc[c, "book_maxdd"] for c in cr]
        ax.barh(y + 0.19, bh, height=0.36, color=BASE, label="Buy and hold")
        ax.barh(y - 0.19, vt, height=0.36, color=OURS, label="Volatility-managed")
        ax.set_yticks(y)
        ax.set_yticklabels([CNAME[c] for c in cr])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(name, loc="left")
        ax.set_xlabel("Worst fall within the crisis (%)")
        ax.set_xlim(0, 66)
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "fig_crises.pdf")
    plt.close(fig)


def fig_india_var(res, out):
    """Volatility forecasts of both indexes and the 1% VaR of the NIFTY 50."""
    I = pd.read_csv(res / "index_daily_india.csv", index_col=0, parse_dates=True)
    U = pd.read_csv(res / "index_daily_us.csv", index_col=0, parse_dates=True)
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.9), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    ax = axes[0]
    ax.plot(I.index, I["GARCH-t|sigma"] * np.sqrt(252) * 100, color=OURS, lw=0.7, label="NIFTY 50")
    ax.plot(U.index, U["GARCH-t|sigma"] * np.sqrt(252) * 100, color=BASE, lw=0.7, alpha=0.85, label="S&P 500")
    ax.set_ylabel("Forecast volatility\n(% per year)")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("Student-$t$ GARCH volatility forecast, out of sample", loc="left")
    ax = axes[1]
    r = I["r"] * 100; v = I["GARCH-t|var10"] * 100
    ax.vlines(I.index, 0, r, color="#9a9a9a", lw=0.35, label="Daily return")
    ax.plot(I.index, v, color=OURS, lw=0.7, label="1% VaR")
    hit = r <= v
    ax.scatter(I.index[hit], r[hit], s=7, color=BASE, zorder=3, label=f"Breaches ({int(hit.sum())})")
    ax.set_ylabel("NIFTY 50 daily return (%)")
    ax.set_ylim(-15, 12)
    ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=6.3, handlelength=1.2, columnspacing=0.8)
    ax.set_title("NIFTY 50: 1% VaR of the Student-$t$ GARCH, 2008-2026", loc="left")
    fig.tight_layout(h_pad=0.6)
    fig.savefig(out / "fig_india_var.pdf")
    plt.close(fig)


def fig_size_direction(res, out):
    """Out-of-sample |r| by hub-stress decile, and r by decile of the predicted return."""
    D = pd.read_csv(res / "p3_deciles_tradable.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.4), sharey=True)
    x = np.arange(1, 11)
    for m, col, lab, off in (("india", OURS, "India", -0.17), ("us", BASE, "US", 0.17)):
        d = D[D.market == m].sort_values("dec")
        axes[0].bar(x + off, d.size_mean, width=0.34, color=col, label=lab)
        axes[1].bar(x + off, d.dir_mean, width=0.34, color=col, label=lab, yerr=1.96 * d.dir_sem,
                    error_kw=dict(lw=0.5, capsize=0, ecolor="#555555"))
    axes[0].set_title("Size: mean $|r|$,\nby hub-stress decile", loc="left")
    axes[1].set_title("Direction: mean $r$, by\npredicted-return decile", loc="left")
    axes[0].set_ylabel("Daily return (%)")
    for ax in axes:
        ax.set_xticks([1, 5, 10]); ax.set_xlabel("Decile"); ax.axhline(0, color="#999999", lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.92))
    fig.savefig(out / "fig_size_direction.pdf")
    plt.close(fig)


def fig_hub_gain(res, out):
    """Cumulative reduction of the 1% tick loss against the Student-t GARCH, NIFTY 50, by input set."""
    d = pd.read_csv(res / "q1_tick_india.csv", parse_dates=["Date"], index_col="Date")
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    for a, b in (("2008-01-01", "2009-03-31"), ("2020-02-15", "2020-06-30")):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#ececec", lw=0)
    ax.axhline(0, color="#999999", lw=0.6)
    for c, name, col, ls, lw in (("t:HUB+VIX", "HubGARCH (hub index and VIX)", OURS, "-", 1.4), ("t:VIX", "VIX only", BASE, "-", 0.9),
                                 ("t:HUB", "Hub index only", INK, "--", 0.9)):
        ax.plot(d.index, 100 * (d["t:none"] - d[c]).cumsum() / d["t:none"].sum(), color=col, ls=ls, lw=lw, label=name)
    ax.set_ylabel("Cumulative loss\nreduction (%)")
    ax.set_xlim(d.index[0], d.index[-1])
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)
    fig.savefig(out / "fig_hub_gain.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # these figures use only the stored summary results
    for f in (fig_basel, fig_auc, fig_portfolio, fig_benchmark_dm, fig_crises, fig_size_direction):
        f(res, out)
    # these need daily series built from licensed LSEG prices, which are not in the repository
    for f in (fig_drawdown, fig_var_action, fig_exposure, fig_india_var, fig_hub_gain):
        try:
            f(res, out)
        except FileNotFoundError as e:
            print(f"skipped {f.__name__}: {Path(e.filename).name} is not included (see data/README.md)")
