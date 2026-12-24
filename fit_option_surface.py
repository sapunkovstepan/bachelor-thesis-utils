from math import exp

import numpy as np
import QuantLib as ql

from .curve_integral import curve_integral


def fit_option_surface(surface, spot, date, curve, dividend_yield, model_name, initial, bounds):
    today = ql.Date(date.day, date.month, date.year)
    ql.Settings.instance().evaluationDate = today
    day_count = ql.Actual365Fixed()
    calendar = ql.NullCalendar()
    expiries = np.sort(surface.days.unique())
    dates = [today, *[today+int(t) for t in expiries]]
    discount = [1.0, *[exp(-curve_integral(t/365.0, curve)) for t in expiries]]
    risk_free = ql.YieldTermStructureHandle(ql.DiscountCurve(dates, discount, day_count, calendar))
    dividends = ql.YieldTermStructureHandle(ql.FlatForward(today, float(dividend_yield), day_count))
    price = ql.QuoteHandle(ql.SimpleQuote(float(spot)))

    theta, kappa, sigma, rho, v0 = initial[:5]
    if model_name == "heston":
        process = ql.HestonProcess(risk_free, dividends, price, v0, kappa, theta, sigma, rho)
        model = ql.HestonModel(process)
        engine = ql.AnalyticHestonEngine(model, 128)
    else:
        mu_J, sigma_J, lambda_J = initial[5:]
        process = ql.BatesProcess(risk_free, dividends, price, v0, kappa, theta, sigma, rho,
                                  lambda_J, mu_J, sigma_J)
        model = ql.BatesModel(process)
        engine = ql.BatesEngine(model, 128)
    helpers = []
    for row in surface.itertuples(index=False):
        helper = ql.HestonModelHelper(ql.Period(int(row.days), ql.Days), calendar, float(spot),
                                     row.strike, ql.QuoteHandle(ql.SimpleQuote(row.implied_vol)),
                                     risk_free, dividends, ql.BlackCalibrationHelper.ImpliedVolError)
        helper.setPricingEngine(engine)
        helpers.append(helper)
    lower, upper = np.asarray(bounds).T
    constraint = ql.NonhomogeneousBoundaryConstraint(ql.Array(lower.tolist()), ql.Array(upper.tolist()))
    try:
        model.calibrate(helpers, ql.LevenbergMarquardt(), ql.EndCriteria(80, 15, 1e-6, 1e-6, 1e-6), constraint)
        fitted = np.asarray(list(model.params()))
        errors = np.array([helper.calibrationError() for helper in helpers])
    except RuntimeError:
        return None
    if np.isfinite(fitted).all() and np.isfinite(errors).all():
        return fitted
    return None
