import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri

from .constants import curve_cols
from .hull_option_snapshot import hull_option_snapshot
from .hull_option_residuals import hull_option_residuals


def hull_option_history(panel, ticker, options_dir, td, initial, bounds, tol):
    daily = panel.drop_duplicates("Date").set_index("Date")[curve_cols].sort_index()
    symbol = "CHK" if ticker == "EXE" else ticker
    folder = options_dir/symbol/"greeks_implied_volatility_1h_parquet"
    files = {path.stem: path for path in folder.glob("????-??-??.parquet")}
    history = pd.DataFrame(np.nan, index=daily.index, columns=["L", "sigma_A", "tau", "IV50", "IV25", "FitError"])
    z = ndtri([.5, .75])
    lower = [bounds[0][0], np.log(bounds[1][0])]
    upper = [bounds[0][1], np.log(bounds[1][1])]
    for date, row in daily.iterrows():
        path = files.get(date.date().isoformat())
        curve = row.to_numpy(dtype=float)
        if path is None or not np.isfinite(curve).all():
            continue
        quote = hull_option_snapshot(path, date, curve)
        if quote is None or quote[0] >= td:
            continue
        tau, iv50, iv25 = quote
        w = np.array([iv50, iv25])*np.sqrt(tau)
        kappa = np.exp(w*w/2-z*w)
        target = kappa*ndtr(w-z)-ndtr(-z)
        vega = np.exp(-z*z/2)*np.sqrt(tau/(2*np.pi))
        start = [initial[0], np.log(np.clip(initial[1]*iv50, *bounds[1]))]
        fit = least_squares(hull_option_residuals, start, bounds=(lower, upper),
                            args=(td, tau, kappa, target, vega, tol), max_nfev=60,
                            ftol=1e-10, xtol=1e-8, gtol=1e-10)
        d2, log_sigma = fit.x
        sigma = np.exp(log_sigma)
        w_asset = sigma*np.sqrt(td)
        leverage = np.exp(-d2*w_asset-w_asset*w_asset/2)
        history.loc[date] = leverage, sigma, tau, iv50, iv25, np.sqrt(np.mean(fit.fun**2))
    return history
