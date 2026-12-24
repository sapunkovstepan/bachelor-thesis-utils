import numpy as np
import pandas as pd

from .constants import curve_cols
from .fit_option_surface import fit_option_surface
from .option_snapshot import option_snapshot


def option_history(panel, ticker, options_dir, model_name, step_months, initial, bounds):
    daily = panel.drop_duplicates("Date").set_index("Date").sort_index()
    dividend_yield = daily["Dividends"].fillna(0).rolling("365D").sum()/daily["Close"]
    symbol = "CHK" if ticker == "EXE" else ticker
    folder = options_dir/symbol/"greeks_implied_volatility_1h_parquet"
    files = {path.stem: path for path in folder.glob("????-??-??.parquet")}
    parameters = np.asarray(initial, dtype=float)
    history = np.empty((len(daily), 7))
    last_period = None
    for i, date in enumerate(daily.index):
        period = (12*date.year+date.month-1)//step_months
        path = files.get(date.date().isoformat())
        if period != last_period and path is not None:
            curve = daily.loc[date, curve_cols].to_numpy(dtype=float)
            q = dividend_yield.at[date]
            if np.isfinite(curve).all() and np.isfinite(q):
                snapshot = option_snapshot(path, date)
                if snapshot is not None:
                    spot, surface = snapshot
                    fitted = fit_option_surface(surface, spot, date, curve, max(float(q), 0.0), model_name, initial, bounds)
                    last_period = period
                    if fitted is not None:
                        parameters = fitted
        theta, kappa, sigma, rho, _ = parameters[:5]
        mu_J, sigma_J, lambda_J = parameters[5:] if model_name == "bates" else (0.0, 0.0, 0.0)
        history[i] = kappa, theta, sigma, rho, lambda_J, mu_J, sigma_J
    return pd.DataFrame(history, index=daily.index)
