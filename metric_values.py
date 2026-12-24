import numpy as np

from .divide import divide


def metric_values(sums):
    (n, abs_error, sq_error, error,
     x, y, xx, yy, xy,
     n_diff, dx, dy, dxx, dyy, dxy) = np.moveaxis(sums, -1, 0)
    squares = np.stack([n*xx, n*yy, n_diff*dxx, n_diff*dyy])
    variance = squares - np.stack([x*x, y*y, dx*dx, dy*dy])
    # Repeating the same observation gives zero variance, up to rounding error.
    vx, vy, vdx, vdy = np.where(variance > 16*np.finfo(float).eps*squares, variance, 0)
    return np.stack([
        divide(abs_error, n), divide(sq_error, n), divide(error, n), 1 - divide(n*sq_error, vx),
        divide(n*xy - x*y, np.sqrt(vx*vy)),
        divide(n_diff*dxy - dx*dy, np.sqrt(vdx*vdy)),
    ], axis=-1)
