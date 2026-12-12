import numpy as np
import pandas as pd
import pytest
import yaml

from src.features.engineering import build_ticker_features, get_feature_columns, rsi


@pytest.fixture
def cfg():
    with open("config/pipeline.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def prices():
    # synthetic random walk with a fixed seed, so test needs no network
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=500, name="timestamp")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    return pd.DataFrame({"close": close}, index=idx)


def test_features_have_no_lookahead(prices, cfg):
    cols = get_feature_columns(cfg)
    cutoff = 400
    full = build_ticker_features(prices, cfg)[cols].iloc[: cutoff + 1]
    truncated = build_ticker_features(prices.iloc[: cutoff + 1], cfg)[cols]
    pd.testing.assert_frame_equal(full, truncated)


def test_feature_columns_exist(prices, cfg):
    feat = build_ticker_features(prices, cfg)
    assert set(get_feature_columns(cfg)) <= set(feat.columns)


def test_rsi_edge_cases():
    rising = pd.Series(np.arange(1.0, 41.0))
    flat = pd.Series(np.full(40, 100.0))
    assert rsi(rising, 14).dropna().eq(100).all()
    assert rsi(flat, 14).dropna().eq(50).all()
