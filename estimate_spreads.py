import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .constants import SPECS, MLE_SPECS, curve_cols, market_cols
from .in_sample import in_sample
from .pricing_arrays import pricing_arrays
from .walk_forward import walk_forward


def estimate_spreads(predict, panels, output, tickers, parameter_names, theta0, bounds, window_months,
                     include_outstanding=True, surface_settings=None, rates=None, rate_lookback=756, scalar_search=False,
                     hull_settings=None, mle_settings=None):
    specs = [spec for spec in SPECS if mle_settings is not None or spec not in MLE_SPECS]
    columns = ["Date", "cusip_id", "Z_spread", "SettlementDate", "CouponDates", "Cashflows", *market_cols, *curve_cols]
    if include_outstanding:
        columns.append("bond_amt_outstanding")
    if surface_settings is not None:
        from .option_history import option_history
        columns.extend(["Close", "Dividends"])
    if hull_settings is not None:
        from .hull_option_history import hull_option_history
    if rates is not None:
        from .issuer_rate_parameters import issuer_rate_parameters
        columns.append("Adj Close")
    results, window_tables, shapley_inputs = {}, {}, {}
    for ticker in tickers:
        path = panels / f"{ticker}_final.parquet"
        read_columns = columns if pq.read_metadata(path).num_rows else ["Date", "cusip_id", "Z_spread"]
        panel = pd.read_parquet(path, columns=read_columns)
        panel = panel.rename(columns={"cusip_id": "CUSIP"}).sort_values(["Date", "CUSIP"], ignore_index=True)
        result = panel[["Date", "CUSIP"]].assign(Z_spread=panel["Z_spread"] * 10_000)
        if panel.empty:
            for spec in specs:
                result[f"Z_pred_{spec}"] = np.nan
        else:
            dates = pd.DatetimeIndex(panel["Date"].unique())
            cusips = pd.Index(sorted(panel["CUSIP"].unique()))
            i, j = dates.get_indexer(panel["Date"]), cusips.get_indexer(panel["CUSIP"])
            actual = np.full((len(dates), len(cusips)), np.nan)
            present = np.zeros(actual.shape, dtype=bool)
            actual[i, j], present[i, j] = result["Z_spread"], True

            surface = None if surface_settings is None else option_history(
                panel, ticker, panels.parent/"Options/theta_history", *surface_settings)
            if hull_settings is not None:
                surface = hull_option_history(panel, ticker, panels.parent/"Options/theta_history", *hull_settings)
            issuer_rates = None if rates is None else issuer_rate_parameters(panel, rates, rate_lookback)
            book = pricing_arrays(panel, cusips, include_outstanding, surface, issuer_rates)
            model, sample_windows, cache = in_sample(predict, book, dates, actual, present, theta0, bounds, scalar_search, mle_settings)
            wf, test_windows, theta = walk_forward(predict, book, dates, actual, present, model["in_sample_iv"],
                                                     cache, theta0, bounds, window_months, scalar_search)
            model.update(wf)
            if mle_settings is not None:
                wf, mle_windows, mle_theta = walk_forward(predict, book, dates, actual, present, None,
                                                          cache, theta0, bounds, window_months, scalar_search, mle_settings)
                model.update(wf)
                test_windows.extend(mle_windows)
                theta.update(mle_theta)
            for spec in specs:
                result[f"Z_pred_{spec}"] = model[spec][i, j]
            window_tables[ticker] = pd.DataFrame(
                sample_windows + test_windows,
                columns=["Specification", "Train start", "Train stop", "Test start", "Test stop",
                         "Train quotes", "Panel days", "Baseline days" if mle_settings is not None else "IV baseline days",
                         "Forecast days", *parameter_names,
                         *(["sigma_V_MLE"] if mle_settings is not None else [])],
            )
            shapley_inputs[ticker] = book, theta

        result.to_parquet(output / f"{ticker}.parquet", index=False)
        results[ticker] = result

    wide_results = {ticker: result.set_index(["Date", "CUSIP"]).unstack("CUSIP")
                    for ticker, result in results.items() if not result.empty}
    return results, wide_results, window_tables, shapley_inputs
