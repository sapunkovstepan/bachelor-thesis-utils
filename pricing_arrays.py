import numpy as np

from .constants import curve_cols, market_cols


def pricing_arrays(panel, cusips, include_outstanding=True, surface=None, rates=None):
    daily = panel.drop_duplicates("Date")
    market = daily[market_cols].to_numpy(dtype=float, copy=True)
    market[:, :3] /= 1_000_000
    if surface is not None:
        market = np.column_stack((market, surface.reindex(daily["Date"]).to_numpy()))
    curve = daily[curve_cols].to_numpy()
    if rates is not None:
        curve = np.column_stack((curve, rates.reindex(daily["Date"]).to_numpy()))
    trade = daily["Date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    settle = daily["SettlementDate"].to_numpy(dtype="datetime64[D]").astype(np.int64)

    # The cash-flow matrix has payment dates as rows and CUSIPs as columns.
    bonds = panel.drop_duplicates("CUSIP").set_index("CUSIP").loc[cusips]
    schedules = [dates.astype("datetime64[D]").astype(np.int64) for dates in bonds["CouponDates"]]
    days = np.unique(np.concatenate(schedules))
    cash = np.zeros((len(days), len(cusips)))
    # Positions of each issue's cash flows, left-padded with -1.
    payment_rows = np.full((len(cusips), max(map(len, schedules))), -1, dtype=np.int64)
    for j, (dates, payments) in enumerate(zip(schedules, bonds["Cashflows"])):
        rows = np.searchsorted(days, dates)
        cash[rows, j] = payments
        payment_rows[j, -len(rows):] = rows

    arrays = market, curve, trade, settle, days, cash, payment_rows
    if include_outstanding:
        # OSBAP reports par outstanding in thousands of USD.
        outstanding = panel.pivot(index="Date", columns="CUSIP", values="bond_amt_outstanding").ffill().fillna(0)
        return (*arrays, outstanding[cusips].to_numpy() / 1_000)
    return arrays
