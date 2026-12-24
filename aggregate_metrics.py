import numpy as np
import pandas as pd

from .constants import METRICS, SPECS
from .bootstrap_metrics import bootstrap_metrics
from .intervals import intervals
from .mean_scores import mean_scores


def aggregate_metrics(wide_results, rng, n_boot):
    all_issuer_rows = []
    issuer_bootstrap = {}
    if wide_results:
        actual = pd.concat({ticker: wide["Z_spread"] for ticker, wide in wide_results.items()},
                           axis=1, names=["Ticker", "CUSIP"], sort=True).sort_index()
        ticker_cols = actual.columns.get_level_values("Ticker")
        for spec, label in SPECS.items():
            if not all(f"Z_pred_{spec}" in wide for wide in wide_results.values()):
                continue
            predicted = pd.concat({ticker: wide[f"Z_pred_{spec}"] for ticker, wide in wide_results.items()},
                                  axis=1, names=["Ticker", "CUSIP"], sort=True).reindex_like(actual)
            point, draws, block = bootstrap_metrics(actual, predicted, rng, n_boot)
            issuer_point = np.array([mean_scores(point[ticker_cols == ticker], axis=0) for ticker in wide_results])
            issuer_draws = np.stack([mean_scores(draws[:, ticker_cols == ticker], axis=1) for ticker in wide_results], axis=1)
            issuer_bootstrap[spec] = issuer_point, issuer_draws, block
            estimate = mean_scores(issuer_point, axis=0)
            lower, upper = intervals(estimate, mean_scores(issuer_draws, axis=1))
            all_issuer_rows.append(pd.DataFrame({
                "Specification": label, "Metric": METRICS,
                "Estimate": estimate, "95% CI lower": lower, "95% CI upper": upper,
                "Issuers": np.isfinite(issuer_point).sum(axis=0), "Block days": block,
            }))

    all_issuer_metrics = pd.concat(all_issuer_rows, ignore_index=True) if all_issuer_rows else pd.DataFrame()
    return all_issuer_metrics, issuer_bootstrap
