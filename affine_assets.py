from math import sqrt

import numpy as np
from numba import njit

from .affine_debt_value import affine_debt_value


def affine_assets(E, sigma_E, D, T, kappa, theta, sigma, rho, lambda_J, mu_J, sigma_J, cos_terms, tol):
    V = E+D
    v = (sigma_E*E/V)**2
    lo, hi = 0.0, np.inf
    last_v, last_error = 0.0, -1.0
    for _ in range(40):
        V_lo, V_hi = E, E+D
        for _ in range(35):
            debt, delta, vega = affine_debt_value(V, D, T, v, kappa, theta, sigma, rho, lambda_J, mu_J, sigma_J, cos_terms)
            error = V-debt-E
            if abs(error)<=tol*E:
                break
            if error>0:
                V_hi=V
            else:
                V_lo=V
            trial = V-error/max(delta,1e-12)
            V = trial if V_lo<trial<V_hi else (V_lo+V_hi)/2
        else:
            return np.nan, np.nan

        a, b = V*delta, sigma*vega
        implied = sqrt(v*max(a*a+b*b+2*rho*a*b,0.0))/E
        error = implied/sigma_E-1
        if abs(error)<tol:
            return V,v
        if error>0:
            hi=v
        else:
            lo=v
        trial=v-error*(v-last_v)/(error-last_error) if error!=last_error else v
        last_v,last_error=v,error
        if lo<trial<hi:
            v=trial
        elif np.isfinite(hi):
            v=(lo+hi)/2
        else:
            v=max(2*v,1e-8)
    return np.nan,np.nan


affine_assets = njit(affine_assets)
