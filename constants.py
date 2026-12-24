import numpy as np

YEAR_DAYS, FACE = 365.25, 100.0
market_cols = ["Equity", "STD", "LTD", "EWMA", "IV"]
curve_cols = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]

RECOVERY_NODES = 24
NODES, WEIGHTS = np.polynomial.legendre.leggauss(RECOVERY_NODES)
NODES, WEIGHTS = (NODES + 1)/2, WEIGHTS/2

FACTORS = ["Equity value", "ATM IV", "Debt", "Time to maturity", "Treasury curve"]
METRICS = ["MAE (bp)", "MSE (bp²)", "Bias (bp)", "R²", "Corr levels", "Corr changes"]
SPECS = {
    "in_sample_ewma": "EWMA",
    "in_sample_iv": "IV",
    "in_sample_calib_ewma": "EWMA calibrated",
    "in_sample_calib_iv": "IV calibrated",
    "wf_rolling_iv": "Rolling IV",
    "wf_expanding_iv": "Expanding IV",
}
MLE_VOL_COL = 5
MLE_SPECS = {
    "in_sample_mle": "MLE",
    "in_sample_calib_mle": "MLE calibrated",
    "wf_rolling_mle": "Rolling MLE",
    "wf_expanding_mle": "Expanding MLE",
}
SPECS.update(MLE_SPECS)
WF_SPECS = ["wf_rolling_iv", "wf_expanding_iv"]

FACTOR_COLORS = ["#4477aa", "#ee9922", "#228866", "#8855aa", "#bb4444"]
COLORS = ["#767676", "#3676a7", "#2c977b", "#6e51a6", "#d66526", "#b63a62", "#574a8f", "#8c6d31", "#406e75", "#c04d96"]
LINES = ["--", "-", (0, (3, 3)), "-", "-", (0, (6, 2)), "--", "-", "-.", ":"]
