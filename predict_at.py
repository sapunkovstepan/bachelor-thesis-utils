import numpy as np


def predict_at(predict, data, rows, vol_col, theta, shape, cache):
    key = (vol_col, *theta)
    if key not in cache:
        cache[key] = (np.zeros(shape[0], dtype=bool), np.full(shape, np.nan))
    computed, model = cache[key]
    missing_rows = rows[~computed[rows]]
    if len(missing_rows):
        states = np.repeat(missing_rows[:, None], 5, axis=1)
        parameters = np.broadcast_to(theta, (len(missing_rows), len(theta)))
        model[missing_rows] = predict(data, states, vol_col, parameters)
        computed[missing_rows] = True
    return model[rows]
