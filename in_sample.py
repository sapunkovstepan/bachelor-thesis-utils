import numpy as np
import pandas as pd

from .fit_parameters import fit_parameters
from .asset_mle import asset_mle
from .asset_mle_history import asset_mle_history
from .constants import MLE_VOL_COL
from .predict_at import predict_at


def in_sample(predict, data, dates, actual, present, theta0, bounds, scalar_search=False, mle_settings=None):
    model, windows, cache = {}, [], {}
    all_days = np.arange(len(dates))
    specs = [(3, "ewma"), (4, "iv")]
    if mle_settings is not None:
        specs.append((MLE_VOL_COL, "mle"))
    for vol_col, suffix in specs:
        mle = (asset_mle_history(data, all_days, mle_settings), mle_settings, {}) if vol_col == MLE_VOL_COL else None
        spec_cache = {} if mle is not None else cache
        initial = asset_mle(theta0, mle) if mle is not None else theta0
        baseline = predict_at(predict, data, all_days, vol_col, initial, actual.shape, spec_cache)
        baseline[~present] = np.nan
        model[f"in_sample_{suffix}"] = baseline
        theta, n_quotes = fit_parameters(predict, data, vol_col, all_days, actual, baseline, spec_cache, theta0, bounds, scalar_search, mle)
        name = f"in_sample_calib_{suffix}"
        if n_quotes:
            model[name] = predict_at(predict, data, all_days, vol_col, theta, actual.shape, spec_cache)
        else:
            model[name] = np.full_like(actual, np.nan)
        model[name][~present] = np.nan
        if mle is not None:
            windows.append([f"in_sample_{suffix}", dates[0], dates[-1] + pd.Timedelta(days=1),
                            pd.NaT, pd.NaT, 0, np.nan, np.nan, np.nan, *initial])
        windows.append([name, dates[0], dates[-1] + pd.Timedelta(days=1), pd.NaT, pd.NaT, n_quotes,
                        np.nan, np.nan, np.nan, *theta])
    return model, windows, cache
