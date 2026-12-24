import numpy as np
import pandas as pd


def option_snapshot(path, date):
    columns = ["timestamp", "expiration", "strike", "right", "bid", "ask", "implied_vol", "underlying_price"]
    quotes = pd.read_parquet(path, columns=columns)
    quotes = quotes.loc[(quotes.bid > 0) & (quotes.ask >= quotes.bid) & (quotes.implied_vol > 0.02)
                        & (quotes.implied_vol < 3) & (quotes.underlying_price > 0)
                        & ((quotes.ask-quotes.bid) <= 0.6*(quotes.ask+quotes.bid)/2)].copy()
    quotes["days"] = (pd.to_datetime(quotes.expiration)-date).dt.days
    quotes = quotes.loc[quotes.days.between(14, 760)].sort_values("timestamp", ascending=False)
    for _, chain in quotes.groupby("timestamp", sort=False):
        spot = chain.underlying_price.median()
        chain = chain.loc[((chain.right == "PUT") & (chain.strike <= spot))
                          | ((chain.right == "CALL") & (chain.strike > spot))].copy()
        chain["moneyness"] = chain.strike/spot
        chain = chain.loc[chain.moneyness.between(0.7, 1.3)]
        expiries = np.sort(chain.days.unique())
        if len(expiries) < 3:
            continue
        selected = np.unique([expiries[np.argmin(abs(expiries-t))] for t in (30, 60, 120, 250, 500, 730)])
        rows = []
        for expiry in selected:
            options = chain.loc[chain.days.eq(expiry)].drop_duplicates("strike").reset_index(drop=True)
            if len(options) < 3:
                continue
            positions = np.unique([np.argmin(abs(options.moneyness.to_numpy()-m))
                                   for m in (0.75, 0.85, 0.925, 1, 1.075, 1.15, 1.25)])
            rows.append(options.iloc[positions])
        if len(rows) >= 3:
            surface = pd.concat(rows, ignore_index=True)
            if len(surface) >= 15:
                return spot, surface[["days", "strike", "implied_vol"]]
    return None
