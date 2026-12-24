
from .constants import METRICS
from .format_metric import format_metric


def compact_metrics(table):
    keys = ["CUSIP", "Specification", "Quotes", "Block days"]
    wide = table.loc[table["Metric"].eq(METRICS[0]), keys].reset_index(drop=True)
    for metric in METRICS:
        values = table.loc[table["Metric"].eq(metric), ["Estimate", "CI lower", "CI upper"]].to_numpy()
        wide[metric] = [format_metric(*v) for v in values]
    return wide.sort_values("CUSIP", ascending=False, kind="stable")
