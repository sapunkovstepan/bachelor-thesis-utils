import numpy as np
import pandas as pd
from scipy.special import ndtr

from .curve_integral import curve_integral


def hull_option_snapshot(path, date, curve):
    first = (date + pd.DateOffset(months=1)).date().isoformat()
    last = (date + pd.DateOffset(months=2)).date().isoformat()
    columns = ["timestamp", "expiration", "strike", "bid", "ask", "implied_vol", "underlying_price"]
    quotes = pd.read_parquet(path, columns=columns, filters=[("right", "==", "PUT"),
                            ("expiration", ">=", first), ("expiration", "<=", last), ("bid", ">", 0)])
    quotes = quotes.loc[(quotes.ask >= quotes.bid) & (quotes.strike > 0) & (quotes.underlying_price > 0)
                        & quotes.implied_vol.between(0, 3, inclusive="neither")
                        & ((quotes.ask-quotes.bid) <= .6*(quotes.ask+quotes.bid)/2)]
    quotes = quotes.sort_values(["timestamp", "expiration"], ascending=False)
    for (_, expiry), chain in quotes.groupby(["timestamp", "expiration"], sort=False):
        chain = chain.drop_duplicates("strike").sort_values("strike")
        tau = (pd.Timestamp(expiry)-date).days/365.25
        vol = chain.implied_vol.to_numpy()
        spot = chain.underlying_price.median()
        d1 = (np.log(spot/chain.strike.to_numpy()) + curve_integral(tau, curve) + vol**2*tau/2)/(vol*np.sqrt(tau))
        delta = ndtr(-d1)
        vols = []
        for target in (.50, .25):
            brackets = np.flatnonzero((delta[:-1] <= target) & (delta[1:] >= target))
            if not len(brackets):
                break
            i = brackets[0]
            vols.append(np.interp(target, delta[i:i+2], vol[i:i+2]))
        if len(vols) == 2:
            return tau, *vols
    return None
