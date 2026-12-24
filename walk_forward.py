import numpy as np

from .fit_parameters import fit_parameters
from .asset_mle import asset_mle
from .asset_mle_history import asset_mle_history
from .constants import MLE_VOL_COL
from .predict_at import predict_at
from .walk_forward_windows import walk_forward_windows


def walk_forward(predict, data, dates, actual, present, baseline, cache, theta0, bounds, window_months, scalar_search=False, mle_settings=None):
    model, windows, parameters = {}, [], {}
    vol_col, suffix = (MLE_VOL_COL, "mle") if mle_settings is not None else (4, "iv")
    if mle_settings is not None:
        market, curves = data[:2]
        paired = (np.isfinite(actual).any(axis=1) & (market[:, 0] > 0) & (market[:, 1:3] >= 0).all(axis=1)
                  & (market[:, 1:3].sum(axis=1) > 0) & np.isfinite(curves).all(axis=1))
    else:
        paired = (np.isfinite(baseline) & np.isfinite(actual)).any(axis=1)
    for mode in ["rolling", "expanding"]:
        name = f"wf_{mode}_{suffix}"
        predictions = np.full_like(actual, np.nan)
        parameters[name] = np.full((len(dates), len(theta0) + (mle_settings is not None)), np.nan)
        model[name] = predictions
        if not paired.any():
            continue

        origin = dates[paired][0]
        for start, cutoff, stop in walk_forward_windows(dates, origin, mode, window_months):
            train = np.flatnonzero((dates >= start) & (dates < cutoff))
            test = np.flatnonzero((dates >= cutoff) & (dates < stop))
            if not len(test):
                continue
            mle = (asset_mle_history(data, train, mle_settings), mle_settings, {}) if mle_settings is not None else None
            if mle is not None:
                cache = {}
                initial = asset_mle(theta0, mle)
                baseline = np.full_like(actual, np.nan)
                rows = np.concatenate((train, test))
                baseline[rows] = predict_at(predict, data, rows, vol_col, initial, actual.shape, cache)
            baseline_days = np.isfinite(baseline[test]).any(axis=1).sum()
            theta, n_quotes = fit_parameters(predict, data, vol_col, train, actual, baseline, cache,
                                             theta0, bounds, scalar_search, mle)
            if n_quotes:
                forecast = predict_at(predict, data, test, vol_col, theta, actual.shape, cache)
                predictions[test] = np.where(present[test], forecast, np.nan)
                parameters[name][test] = theta
            forecast_days = np.isfinite(predictions[test]).any(axis=1).sum()
            windows.append([name, start, cutoff, cutoff, stop, n_quotes, len(test), baseline_days, forecast_days, *theta])
    return model, windows, parameters
