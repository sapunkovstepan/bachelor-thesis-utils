from math import log, sqrt
from numba import njit

from .normal import normal
from .bivariate_normal import bivariate_normal
from .merton_asset_at_volatility import merton_asset_at_volatility


def compound_equity_put(leverage, sigma, td, tau, kappa, tol):
    w = sigma*sqrt(td)
    d1 = -log(leverage)/w + w/2
    d2 = d1 - w
    equity = normal(d1) - leverage*normal(d2)
    strike = kappa*equity
    alpha = merton_asset_at_volatility(strike, sigma, leverage, td-tau, tol)
    w_tau = sigma*sqrt(tau)
    a1 = -log(alpha)/w_tau + w_tau/2
    a2 = a1 - w_tau
    rho = -sqrt(tau/td)
    price = (leverage*bivariate_normal(-a2, d2, rho)
             - bivariate_normal(-a1, d1, rho) + strike*normal(-a2))/equity
    return min(kappa, max(0.0, kappa-1, price))


compound_equity_put = njit(compound_equity_put)
