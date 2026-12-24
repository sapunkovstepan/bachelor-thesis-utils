import pandas as pd


def intervals(point, bootstrap):
    quantiles = pd.DataFrame(bootstrap.reshape(len(bootstrap), -1)).quantile([0.025, 0.975])
    return quantiles.to_numpy().reshape((2, *point.shape))
