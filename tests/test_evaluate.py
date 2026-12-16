import numpy as np
import pandas as pd
import pytest

from src.training.evaluate import evaluate_predictions, format_report

TICKERS = ["AAPL", "MSFT", "NVDA", "SAP.DE"]


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=50), TICKERS],
        names=["timestamp", "ticker"],
    )
    y_true = rng.normal(0, 0.02, len(idx))
    return pd.DataFrame({"y_true": y_true, "y_pred": y_true}, index=idx)


@pytest.mark.parametrize("sign", [1, -1])
def test_perfect_and_inverted_signal(panel, sign):
    m = evaluate_predictions(panel.assign(y_pred=sign * panel["y_true"]))
    assert m["pooled_rank_ic"] == pytest.approx(sign)
    assert m["mean_cs_ic"] == pytest.approx(sign)
    assert m["ic_hit_rate"] == (1.0 if sign > 0 else 0.0)
    assert np.sign(m["long_short_spread"]) == sign
    assert m["n_ic_days"] == 50


@pytest.mark.parametrize(
    "break_input",
    [
        lambda df: df.drop(columns="y_pred"),
        lambda df: df.iloc[:0],
        lambda df: df.reset_index(drop=True),
        lambda df: df.assign(y_pred=np.nan),
        lambda df: pd.concat([df, df["y_pred"]], axis=1),
        lambda df: df.reset_index()
        .assign(timestamp=lambda d: d["timestamp"].where(d.index != 0))
        .set_index(["timestamp", "ticker"]),
    ],
    ids=["missing_column", "empty", "range_index", "nan", "duplicate_column", "nat"],
)
def test_invalid_input_raises(panel, break_input):
    with pytest.raises(ValueError):
        evaluate_predictions(break_input(panel))


@pytest.mark.parametrize("min_names", [0, -1, None])
def test_invalid_min_names_raises(panel, min_names):
    with pytest.raises(ValueError):
        evaluate_predictions(panel, min_names=min_names)


def test_constant_prediction_is_nan_not_zero(panel):
    m = evaluate_predictions(panel.assign(y_pred=0.001))
    assert np.isnan(m["pooled_rank_ic"])
    assert np.isnan(m["mean_cs_ic"])
    assert np.isnan(m["long_short_spread"])
    assert m["n_ic_days"] == 0


def test_tied_extremes_are_averaged():
    idx = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02"]), TICKERS], names=["timestamp", "ticker"]
    )
    df = pd.DataFrame(
        {"y_true": [0.02, 0.04, 0.0, -0.01], "y_pred": [1.0, 1.0, 0.0, -1.0]},
        index=idx,
    )
    # argmax would pick AAPL alone and report 0.03
    assert evaluate_predictions(df)["long_short_spread"] == pytest.approx(0.04)


def test_metric_types(panel):
    m = evaluate_predictions(panel)
    assert type(m["n_ic_days"]) is int
    assert all(type(v) is float for k, v in m.items() if k != "n_ic_days")


def test_format_report_prints_counts_as_int():
    report = format_report("holdout", {"n_ic_days": 420, "rmse": 0.01})
    assert "420" in report and "420.0" not in report
    assert "+0.01000" in report


def test_identical_daily_ics_give_nan_icir():
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=10), TICKERS],
        names=["timestamp", "ticker"],
    )
    y_true = np.tile([0.01, 0.02, 0.03, 0.04], 10)
    y_pred = np.tile([2.0, 1.0, 3.0, 4.0], 10)  # same ranking every day, IC 0.8
    m = evaluate_predictions(
        pd.DataFrame({"y_true": y_true, "y_pred": y_pred}, index=idx)
    )
    assert m["mean_cs_ic"] == pytest.approx(0.8)
    assert np.isnan(m["icir"])
