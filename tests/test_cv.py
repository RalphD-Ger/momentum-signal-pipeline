import numpy as np
import pandas as pd
import pytest

from src.training.cv import PurgedWalkForwardCV


@pytest.fixture
def panel_times():
    # 300 trading days, 3 tickers per day
    days = pd.bdate_range("2020-01-01", periods=300)
    return pd.Index(np.repeat(days, 3))


@pytest.fixture
def cv():
    return PurgedWalkForwardCV(n_splits=5, horizon=5, embargo=5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_splits": 0},
        {"horizon": -1},
        {"embargo": -1},
    ],
)
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        PurgedWalkForwardCV(**kwargs)


def test_yields_all_folds(cv, panel_times):
    assert len(list(cv.split(panel_times))) == 5


def test_gap_between_train_and_validation(cv, panel_times):
    days = np.sort(panel_times.unique())
    for train_idx, val_idx in cv.split(panel_times):
        last_train = days.searchsorted(panel_times[train_idx].max())
        first_val = days.searchsorted(panel_times[val_idx].min())
        assert first_val - last_train > cv.gap


def test_no_day_on_both_sides(cv, panel_times):
    for train_idx, val_idx in cv.split(panel_times):
        assert not set(panel_times[train_idx]) & set(panel_times[val_idx])


def test_too_few_days_raises(cv):
    times = pd.Index(pd.bdate_range("2020-01-01", periods=30))
    with pytest.raises(ValueError):
        list(cv.split(times))
