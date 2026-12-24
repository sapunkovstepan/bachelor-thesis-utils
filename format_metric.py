import numpy as np


def format_metric(estimate, lower, upper):
    if not np.isfinite(estimate):
        return "—"
    interval = f"[{lower:,.3f}, {upper:,.3f}]" if np.isfinite(lower + upper) else "—"
    return f"{estimate:,.3f}<small>{interval}</small>"
