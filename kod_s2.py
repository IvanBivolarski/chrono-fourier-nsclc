import numpy as np

def interpolate_to_daily_grid(t_days, values):
    """
    Linearly interpolate irregularly sampled longitudinal data
    onto a daily time grid.

    Parameters
    ----------
    t_days : array-like
        Time points in days (e.g., days since treatment start).
    values : array-like
        Measured values (e.g., NLR).

    Returns
    -------
    t_grid : np.ndarray
        Daily time grid.
    v_grid : np.ndarray
        Interpolated values on daily grid.
    """
    t_days = np.asarray(t_days, dtype=float)
    values = np.asarray(values, dtype=float)

    if len(t_days) != len(values):
        raise ValueError("t_days and values must have the same length.")

    order = np.argsort(t_days)
    t_days = t_days[order]
    values = values[order]

    t_grid = np.arange(
        np.floor(t_days.min()),
        np.ceil(t_days.max()) + 1,
        1.0
    )
    v_grid = np.interp(t_grid, t_days, values)

    return t_grid, v_grid

