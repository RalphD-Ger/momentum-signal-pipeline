import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.fetcher import fetch_universe

log = logging.getLogger(__name__)


def get_feature_columns(cfg: dict) -> list[str]:
    f = cfg["features"]
    cols = [f"ret_{p}" for p in f["returns"]["periods"]]
    cols.append(f"rsi_{f['rsi']['period']}")
    cols += ["macd", "macd_signal", "macd_hist"]
    cols.append(f"volatility_{f['volatility']['window']}")
    return cols


def target_column(cfg: dict) -> str:
    return f"target_fwd_return_{cfg['target']['horizon']}"


def trailing_returns(close: pd.Series, periods: list[int]) -> pd.DataFrame:
    return pd.DataFrame({f"ret_{p}": np.log(close / close.shift(p)) for p in periods})


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder smoothing is an EWM with alpha = 1/period, not span=period
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    values = 100 - 100 / (1 + avg_gain / avg_loss)

    # no losses at all: only gains means 100, a flat price means 50
    no_loss = avg_loss == 0
    values[no_loss] = 100.0
    values[no_loss & (avg_gain == 0)] = 50.0
    return values.rename(f"rsi_{period}")


def macd(close: pd.Series, fast=12, slow=26, signal=9, normalize=True) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, min_periods=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, min_periods=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    signal_line = line.ewm(span=signal, min_periods=signal, adjust=False).mean()

    # MACD is in price units. Dividing by close makes it comparable across tickers
    scale = close if normalize else 1.0
    return pd.DataFrame({
        "macd": line / scale,
        "macd_signal": signal_line / scale,
        "macd_hist": (line - signal_line) / scale,
    })


def realized_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window, min_periods=window).std().rename(f"volatility_{window}")


def forward_return(close: pd.Series, horizon: int, kind: str = "log_return") -> pd.Series:
    # shift(-horizon) looks into the future on purpose: label only, it's never a feature
    future = close.shift(-horizon)
    if kind == "log_return":
        target = np.log(future / close)
    elif kind == "simple_return":
        target = future / close - 1
    else:
        raise ValueError(f"unknown target type: {kind!r}")
    return target.rename(f"target_fwd_return_{horizon}")


def build_ticker_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    close = df["close"]
    f = cfg["features"]
    m = f["macd"]
    return pd.concat([
        close,
        trailing_returns(close, f["returns"]["periods"]),
        rsi(close, f["rsi"]["period"]),
        macd(close, m["fast"], m["slow"], m["signal"], m["normalize"]),
        realized_volatility(close, f["volatility"]["window"]),
        forward_return(close, cfg["target"]["horizon"], cfg["target"]["type"]),
    ], axis=1)


def build_dataset(raw_data: dict[str, pd.DataFrame], cfg: dict,
                  drop_unlabeled: bool = True) -> pd.DataFrame:
    feature_cols = get_feature_columns(cfg)
    frames = []
    for ticker, df in raw_data.items():
        feat = build_ticker_features(df, cfg)
        feat.insert(0, "ticker", ticker)
        feat = feat.dropna(subset=feature_cols)
        if drop_unlabeled:
            # the last horizon rows have no future price yet
            feat = feat.dropna(subset=[target_column(cfg)])
        frames.append(feat)

    # sort by ticker too, so the row order within a day is reproducible
    return pd.concat(frames).sort_values(["timestamp", "ticker"])


def main(config_path: str = "config/pipeline.yaml") -> None:
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    panel = build_dataset(fetch_universe(config_path), cfg)
    out_path = Path(cfg["features"]["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_path)
    log.info("saved %s, %d rows, %d tickers", out_path, len(panel), panel["ticker"].nunique())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()