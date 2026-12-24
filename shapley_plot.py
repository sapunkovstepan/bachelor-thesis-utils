from IPython.display import HTML, display
from matplotlib.ticker import StrMethodFormatter, SymmetricalLogLocator
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from .constants import FACTORS, FACTOR_COLORS, SPECS


def shapley_plot(ticker, cusip, spec, attribution, predicted):
    if attribution.empty:
        return
    spread = predicted.loc[attribution.index]
    cumulative = attribution.cumsum()
    baseline = spread - cumulative.sum(axis=1, skipna=False)
    weekly = cumulative.assign(Spread=spread, Baseline=baseline).resample("W-FRI").mean()

    display(HTML(f"<strong>{ticker} · {cusip}</strong> &nbsp;|&nbsp; {SPECS[spec]} historical decomposition"))

    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    ax.plot(weekly.index, weekly["Baseline"], color="#8c8c8c", linestyle="--", lw=1, label="Baseline")
    ax.plot(weekly.index, weekly["Spread"], color="#202020", lw=1.4, label="Model", zorder=4)
    positive = weekly["Baseline"].to_numpy(copy=True)
    negative = positive.copy()
    for factor, color in zip(FACTORS, FACTOR_COLORS):
        if spec.endswith("_mle") and factor == "ATM IV":
            continue
        value = weekly[factor].to_numpy()
        ax.bar(weekly.index, value, bottom=np.where(value >= 0, positive, negative),
               width=7, color=color, linewidth=0, label=factor, zorder=2)
        positive += np.maximum(value, 0)
        negative += np.minimum(value, 0)

    ax.set_ylabel("Z-spread (bp)")
    locator = mdates.AutoDateLocator(minticks=3, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="best", ncol=2, fontsize=9, frameon=False)
    plt.show()
    plt.close(fig)
