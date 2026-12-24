from math import comb
import numpy as np
import pandas as pd

from .constants import FACTORS, MLE_VOL_COL


def historical_shapley(predict, data, dates, predicted, theta, vol_col=4):
    market, curves, trade, settle = data[:4]
    valid_days = [np.flatnonzero(predicted[col].notna()) for col in predicted]
    pairs = [(old, new) for days in valid_days for old, new in zip(days[:-1], days[1:])]
    pairs = np.unique(np.asarray(pairs, dtype=int).reshape(-1, 2), axis=0)
    prev, curr = pairs.T
    debt_changed = (market[prev, 1:3] != market[curr, 1:3]).any(axis=1)
    if len(data) == 8:
        outstanding = data[-1]
        debt_changed |= (outstanding[prev] != outstanding[curr]).any(axis=1)
    changed_factors = np.column_stack([
        market[prev, 0] != market[curr, 0],
        (market[prev, 4:] != market[curr, 4:]).any(axis=1),
        debt_changed,
        (settle[prev] != settle[curr]) | (trade[prev] != trade[curr]),
        (curves[prev] != curves[curr]).any(axis=1),
    ])

    if vol_col == MLE_VOL_COL:
        changed_factors[:, 1] = False

    phi = np.zeros((len(pairs), len(FACTORS), predicted.shape[1]))
    spread = predicted.to_numpy()
    for changed in np.unique(changed_factors, axis=0):
        pair_rows = np.flatnonzero((changed_factors == changed).all(axis=1))
        factors = np.flatnonzero(changed)
        n = len(factors)
        if not n:
            continue
        masks = np.arange(2**n)
        included = (masks[:, None] & (1 << np.arange(n))) != 0
        old, new = prev[pair_rows], curr[pair_rows]
        values = np.empty((len(masks), len(old), predicted.shape[1]))
        values[0], values[-1] = spread[old], spread[new]
        # At a new calibration window, reprice the previous market state at today's parameters.
        recalibrated = (theta[old] != theta[new]).any(axis=1)
        if recalibrated.any():
            states = np.repeat(old[recalibrated, None], len(FACTORS), axis=1)
            values[0, recalibrated] = predict(data, states, vol_col, theta[new[recalibrated]])

        for mask in masks[1:-1]:
            states = np.repeat(old[:, None], len(FACTORS), axis=1)
            states[:, factors[included[mask]]] = new[:, None]
            values[mask] = predict(data, states, vol_col, theta[new])

        for k, factor in enumerate(factors):
            before = masks[~included[:, k]]
            weights = [1 / (n * comb(n - 1, count)) for count in included[before].sum(axis=1)]
            marginal = values[before | (1 << k)] - values[before]
            phi[pair_rows, factor] = np.einsum("s,sdi->di", weights, marginal)

    pair_index = pd.MultiIndex.from_arrays(pairs.T)
    result = {}
    for j, (cusip, days) in enumerate(zip(predicted.columns, valid_days)):
        steps = pair_index.get_indexer(pd.MultiIndex.from_arrays([days[:-1], days[1:]]))
        contributions = np.vstack([np.zeros(len(FACTORS)), phi[steps, :, j]])[:len(days)]
        result[cusip] = pd.DataFrame(contributions, index=dates[days], columns=FACTORS)
    return result
