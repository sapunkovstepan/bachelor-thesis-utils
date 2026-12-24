import pandas as pd


def walk_forward_windows(dates, origin, mode, window_months):
    train, test, step = window_months
    if min(train, test, step) <= 0:
        raise ValueError("Training, test and step lengths must be positive months")
    offset = 0
    while True:
        train_end = origin + pd.DateOffset(months=offset + train)
        if train_end > dates[-1]:
            break
        train_start = origin + pd.DateOffset(months=offset) if mode == "rolling" else origin
        test_end = origin + pd.DateOffset(months=offset + train + test)
        yield train_start, train_end, test_end
        offset += step
