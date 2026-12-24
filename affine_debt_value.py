from math import ceil, cos, exp, log, pi, sin, sqrt

import numpy as np
from numba import njit


def affine_debt_value(V, D, T, v, kappa, theta, sigma, rho, lambda_J, mu_J, sigma_J, cos_terms):
    # D is the risk-free present value of the promised zero-coupon payment.
    I = theta*T + (v-theta)*(-np.expm1(-kappa*T))/kappa
    nu_J = np.expm1(mu_J + sigma_J**2/2)
    center = -I/2 + lambda_J*T*(mu_J-nu_J)
    width = 12*(sqrt(I)*(1+sigma*(-np.expm1(-kappa*T))/(2*kappa)) + sqrt(lambda_J*T*(mu_J**2+sigma_J**2)))
    if lambda_J > 0:
        width = max(width, abs(mu_J)+8*sigma_J)
    a, b = center-width, center+width
    m = log(V/D)
    c = min(b, -m)
    if c <= a:
        return D, 1.0, 0.0
    if c == b:
        return min(V, D), 0.0, 0.0

    n = max(cos_terms, min(2048, ceil(8*width/max(sqrt(I), 1e-5))))
    put, asset_below, vega = 0.0, 0.0, 0.0
    ec, ea = exp(m+c), exp(m+a)
    for k in range(n):
        u = k*pi/(b-a)
        z = 1j*u
        if sigma > 0:
            h = kappa-rho*sigma*z
            d = np.sqrt(h*h + sigma*sigma*(u*u+z))
            g = (h-d)/(h+d)
            e = np.exp(-d*T)
            B = (h-d)/sigma**2*(1-e)/(1-g*e)
            A = kappa*theta/sigma**2*((h-d)*T-2*np.log((1-g*e)/(1-g)))
        else:
            B = -0.5*(u*u+z)*(-np.expm1(-kappa*T))/kappa
            A = -0.5*(u*u+z)*theta*(T-(-np.expm1(-kappa*T))/kappa)
        jump = lambda_J*T*(np.exp(z*mu_J-u*u*sigma_J**2/2)-1-z*nu_J)
        phi = np.exp(A+B*v+jump-z*a)
        arg = u*(c-a)
        psi = c-a if k==0 else sin(arg)/u
        chi = (ec*(cos(arg)+u*sin(arg))-ea)/(1+u*u)
        weight = (1 if k==0 else 2)/(b-a)
        put += weight*phi.real*(psi-chi)
        asset_below += weight*phi.real*chi
        vega += weight*(phi*B).real*(psi-chi)

    debt = min(V,D,max(0.0,D*(1-put)))
    delta = min(1.0,max(0.0,1-D/V*asset_below))
    return debt, delta, D*vega


affine_debt_value = njit(affine_debt_value)
