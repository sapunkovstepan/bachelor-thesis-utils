from math import exp

import numpy as np
from numba import njit

from .affine_assets import affine_assets
from .affine_debt_value import affine_debt_value
from .constants import YEAR_DAYS
from .curve_integral import curve_integral
from .debt_maturity import debt_maturity
from .payment_pv import payment_pv
from .merton_recover_assets import merton_recover_assets
from .z_spread import z_spread


def affine_bond_spreads(E, sigma_E, std, ltd, p, days, cash, payment_rows, amounts, settle, start, lag,
                        alpha, surface, cos_terms, short_years, long_years, tol):
    z = np.full(cash.shape[1], np.nan)
    B = std+alpha*ltd
    T_D = debt_maturity(std,ltd,days[payment_rows[:,-1]],amounts,settle,short_years,long_years)
    if T_D<=0:
        return z
    lag_integral = curve_integral(lag,p)
    df = exp(lag_integral-curve_integral(T_D+lag,p))
    D = B*df
    V_proxy, sigma_proxy = merton_recover_assets(E, sigma_E, B, T_D, df, tol)
    if not np.isfinite(V_proxy):
        return z
    leverage = sigma_E/sigma_proxy
    kappa, theta, sigma, rho, lambda_J, mu_J, sigma_J = surface
    theta /= leverage**2
    sigma /= leverage
    mu_J /= leverage
    sigma_J /= leverage
    V,v = affine_assets(E,sigma_E,D,T_D,kappa,theta,sigma,rho,lambda_J,mu_J,sigma_J,cos_terms,tol)
    if not np.isfinite(V):
        return z

    times = (days[start:]-settle)/YEAR_DAYS
    risky = np.empty(len(times))
    for k in range(len(times)):
        t=times[k]
        D=B*exp(lag_integral-curve_integral(t+lag,p))
        price,_,_=affine_debt_value(V,D,t,v,kappa,theta,sigma,rho,lambda_J,mu_J,sigma_J,cos_terms)
        risky[k]=price/D
    for j in range(len(z)):
        rows,t,pv=payment_pv(j,start,days,cash,payment_rows,settle,lag,p,lag_integral)
        z[j]=z_spread(np.dot(pv,risky[rows-start]),t,pv)
    return z


affine_bond_spreads = njit(affine_bond_spreads)
