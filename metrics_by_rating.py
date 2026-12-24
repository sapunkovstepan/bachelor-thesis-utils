import numpy as np
import pandas as pd

from .constants import METRICS, SPECS
from .intervals import intervals
from .mean_scores import mean_scores


def metrics_by_rating(issuer_bootstrap, ratings, tickers):
    issuer_ratings = ratings.reindex(list(tickers)).fillna("NR")

    rating_rows = []
    for spec, (point, draws, block) in issuer_bootstrap.items():
        for rating in [*ratings.dropna().unique(), "NR"]:
            members = issuer_ratings.eq(rating).to_numpy()
            if not members.any():
                continue
            estimate = mean_scores(point[members], axis=0)
            lower, upper = intervals(estimate, mean_scores(draws[:, members], axis=1))
            rating_rows.append(pd.DataFrame({
                "Specification": SPECS[spec], "Rating": rating, "Metric": METRICS,
                "Estimate": estimate, "95% CI lower": lower, "95% CI upper": upper,
                "Issuers": np.isfinite(point[members]).sum(axis=0), "Block days": block,
            }))

    rating_metrics = pd.concat(rating_rows, ignore_index=True) if rating_rows else pd.DataFrame()
    return rating_metrics
