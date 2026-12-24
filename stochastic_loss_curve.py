from math import ceil, exp

import numpy as np
from numba import njit

from .vasicek_transition import vasicek_transition


def stochastic_loss_curve(x0, sigma, rates, speed, target, phi, jump_intensity, mu_J, sigma_J,
                          w0, w1, horizon, dt, draws):
    r0, kappa, theta_r, eta, rho = rates
    n = max(1, ceil(horizon/dt))
    if n > draws.shape[1]:
        raise ValueError("Increase SIMULATION_YEARS to cover the longest bond")
    paths = draws.shape[0]
    times = dt*np.arange(n+1)
    expected_loss = np.zeros(n+1)
    discount_sum = np.zeros(n+1)
    rate_loading = 1+speed*phi
    L = vasicek_transition(dt, kappa, eta, sigma, rho, speed, rate_loading)
    a, b = exp(-kappa*dt), exp(-speed*dt)
    B_r = -np.expm1(-kappa*dt)/kappa
    B_x = dt if speed == 0 else -np.expm1(-speed*dt)/speed
    F = dt*b if abs(speed-kappa) < 1e-8 else (a-b)/(speed-kappa)
    jump_mean = np.expm1(mu_J+sigma_J*sigma_J/2)
    drift = (speed*target+theta_r-sigma*sigma/2-jump_intensity*jump_mean)*B_x
    jump_probability = jump_intensity*dt
    bridge_var = sigma*sigma*dt
    boundary_loss = min(1.0, max(0.0, w0-w1))

    for p in range(paths):
        x, r, discount = x0, r0, 1.0
        alive, loss = 1.0, 0.0
        for i in range(n):
            z0, z1, z2, u, zJ = draws[p, i]
            integral = theta_r*dt + (r-theta_r)*B_r + L[1, 0]*z0 + L[1, 1]*z1
            r_next = theta_r + a*(r-theta_r) + L[0, 0]*z0
            discount *= exp(-integral)
            if alive > 1e-12:
                x_next = b*x + drift + rate_loading*F*(r-theta_r) + L[2, 0]*z0 + L[2, 1]*z1 + L[2, 2]*z2
                # Conditional Brownian bridge captures between-grid diffusion defaults.
                hit = 1.0 if x_next <= 0 else exp(-2*x*x_next/bridge_var)
                loss += alive*hit*boundary_loss
                alive *= 1-hit
                if jump_probability > 0 and u < jump_probability:
                    x_next += mu_J+sigma_J*zJ
                    if x_next <= 0:
                        loss += alive*min(1.0, max(0.0, w0-w1*exp(x_next)))
                        alive = 0.0
                x = x_next
            r = r_next
            expected_loss[i+1] += discount*loss
            discount_sum[i+1] += discount
    # Forward-measure expected writedown, normalized by simulated risk-free discount.
    expected_loss[1:] /= discount_sum[1:]
    return times, expected_loss


stochastic_loss_curve = njit(stochastic_loss_curve)
