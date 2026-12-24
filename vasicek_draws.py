from math import ceil, log2

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc


def vasicek_draws(n_paths, max_years, dt, seed):
    n_steps = ceil(max_years/dt)
    exponent = int(log2(n_paths))
    if n_paths != 2**exponent:
        raise ValueError("N_PATHS must be a power of two for Sobol sampling")
    draws = qmc.Sobol(d=5*n_steps, scramble=True, seed=seed).random_base2(exponent)
    draws = draws.reshape(n_paths, n_steps, 5)
    draws[:, :, :3] = ndtri(draws[:, :, :3])
    draws[:, :, 4] = ndtri(draws[:, :, 4])
    return np.ascontiguousarray(draws)
