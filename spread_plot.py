from IPython.display import HTML, display
from matplotlib.ticker import StrMethodFormatter, SymmetricalLogLocator
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from .constants import COLORS, LINES, SPECS


def spread_plot(ticker, cusip, bond):
    first_iv = bond["Z_pred_in_sample_iv"].first_valid_index()
    if first_iv is None:
        first_iv = bond["Z_pred_in_sample_ewma"].first_valid_index()
    if first_iv is None and "Z_pred_in_sample_mle" in bond:
        first_iv = bond["Z_pred_in_sample_mle"].first_valid_index()
    bond = bond.loc[first_iv:] if first_iv is not None else bond

    title = f"{ticker} · {cusip}" + (" · Observed only" if first_iv is None else "")
    display(HTML(f"<strong>{title}</strong>"))

    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    observed = bond["Z_spread"].dropna()
    ax.plot(observed.index, observed, color="#242424", lw=1.6, label="Observed", zorder=5)
    for (spec, label), color, line in zip(SPECS.items(), COLORS, LINES):
        if f"Z_pred_{spec}" not in bond:
            continue
        series = bond[f"Z_pred_{spec}"]
        if series.notna().any():
            ax.plot(series.index, series, color=color, linestyle=line, lw=1.2, label=label)

    ax.set_ylabel("Z-spread (bp, symlog)")
    ax.set_yscale("symlog", linthresh=100)
    ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=100, subs=[1, 2, 5]))
    locator = mdates.AutoDateLocator(minticks=3, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="best", ncol=2, fontsize=9, frameon=False)
    plt.show()
    plt.close(fig)
