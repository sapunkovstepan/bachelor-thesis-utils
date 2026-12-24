import numpy as np
import pandas as pd

from .constants import METRICS, SPECS
from .bootstrap_metrics import bootstrap_metrics
from .intervals import intervals
from .mean_scores import mean_scores


def issuer_metrics(wide, rng, n_boot):
    actual = wide["Z_spread"]
    reports = []
    for spec, label in SPECS.items():
        if f"Z_pred_{spec}" not in wide:
            continue
        predicted = wide[f"Z_pred_{spec}"]
        point, draws, block = bootstrap_metrics(actual, predicted, rng, n_boot)
        point = np.vstack([mean_scores(point, axis=0), point])
        draws = np.concatenate([mean_scores(draws, axis=1)[:, None, :], draws], axis=1)
        low, high = intervals(point, draws)
        n = (actual.notna() & predicted.notna()).sum().to_numpy()
        reports.append(pd.DataFrame({
            "CUSIP": np.repeat(["Issuer", *actual.columns], len(METRICS)), "Specification": label,
            "Metric": METRICS * len(point), "Quotes": np.repeat([n.sum(), *n], len(METRICS)), "Block days": block,
            "Estimate": point.ravel(), "CI lower": low.ravel(), "CI upper": high.ravel(),
        }))
    return pd.concat(reports, ignore_index=True)
