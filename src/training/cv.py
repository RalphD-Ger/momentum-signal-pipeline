from collections.abc import Iterator

import numpy as np
import pandas as pd


class PurgedWalkForwardCV:
    """
    Walk-forward CV on a panel, split by unique timestamps so all tickers
    of one day stay on the same side. Drops horizon + embargo days before
    each validation block so forward-return labels can't reach into it.
    """

    def __init__(self, n_splits: int = 5, horizon: int = 5, embargo: int = 5) -> None:
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        if horizon < 0 or embargo < 0:
            raise ValueError(
                f"horizon and embargo must be >= 0, got {horizon}, {embargo}"
            )

        self.n_splits = n_splits
        # embargo also covers calendar mismatch: on the joint NYSE/Xetra time axis,
        # 5 trading days of one ticker can span more than 5 days
        self.gap = horizon + embargo

    def split(self, times: pd.Index) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        unique_times = np.sort(pd.Index(times).unique())
        n_uniq = len(unique_times)
        fold_size = n_uniq // (self.n_splits + 1)
        if fold_size <= self.gap:
            raise ValueError(
                f"{n_uniq} days are too few for {self.n_splits} splits with gap {self.gap}"
            )

        # position of each row's day on the unique time axis
        pos = np.searchsorted(unique_times, times)

        for i in range(self.n_splits):
            test_start = n_uniq - (self.n_splits - i) * fold_size
            test_end = test_start + fold_size
            train_end = test_start - self.gap

            train_idx = np.where(pos < train_end)[0]
            test_idx = np.where((pos >= test_start) & (pos < test_end))[0]
            yield train_idx, test_idx
