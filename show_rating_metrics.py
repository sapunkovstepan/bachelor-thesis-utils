from IPython.display import HTML, display

from .constants import METRICS
from .format_metric import format_metric


def show_rating_metrics(rating_metrics):
    if not rating_metrics.empty:
        for label, table in rating_metrics.groupby("Specification", sort=False):
            values = table[["Estimate", "95% CI lower", "95% CI upper"]].to_numpy()
            formatted = [format_metric(*v) for v in values]
            summary = (table.assign(Value=formatted).pivot(index="Rating", columns="Metric", values="Value")
                       .reindex(index=table["Rating"].unique(), columns=METRICS))
            summary.insert(0, "Issuers", table.loc[table["Metric"].eq(METRICS[0])].set_index("Rating")["Issuers"])
            html = summary.reset_index().rename_axis(columns=None).to_html(index=False, border=0, classes="credit-table", escape=False)
            display(HTML(f"<h4>{label}</h4><div class='credit-scroll'>{html}</div>"))
