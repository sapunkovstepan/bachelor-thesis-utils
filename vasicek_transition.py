from math import exp, sqrt

import numpy as np
from numba import njit

NODES, WEIGHTS = np.polynomial.legendre.leggauss(8)


def vasicek_transition(dt, kappa, eta, sigma, rho, speed, rate_loading):
    # Exact Gaussian transition of r, integrated r and log-distance to default.
    covariance = np.zeros((3, 3))
    for u, weight in zip(NODES, WEIGHTS):
        t = dt*(u+1)/2
        w = dt*weight/2
        decay_r, decay_x = exp(-kappa*t), exp(-speed*t)
        B = -np.expm1(-kappa*t)/kappa
        F = t*decay_x if abs(speed-kappa) < 1e-8 else (decay_r-decay_x)/(speed-kappa)
        rate = eta*decay_r
        integral = eta*B
        asset = rate_loading*eta*F + rho*sigma*decay_x
        a = np.array([rate, integral, asset])
        covariance += w*np.outer(a, a)
        covariance[2, 2] += w*(1-rho*rho)*sigma*sigma*decay_x**2

    L = np.zeros((3, 3))
    for i in range(3):
        for j in range(i+1):
            remaining = covariance[i, j]-np.dot(L[i, :j], L[j, :j])
            if i == j:
                L[i, j] = sqrt(max(remaining, 0.0))
            elif L[j, j] > 0:
                L[i, j] = remaining/L[j, j]
    return L


vasicek_transition = njit(vasicek_transition)
