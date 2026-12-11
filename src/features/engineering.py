from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.data.fetcher import fetch_universe


def get_feature_columns(cfg: dict) -> list[str]:
    """
    Dynamically derives the expected feature columns from pipeline.yaml
    No hard constants inside the code.
    """
    f_cfg = cfg["features"]
    cols = [f"ret_{p}" for p in f_cfg["returns"]["periods"]]
    cols.append(f"rsi_{f_cfg['rsi']['period']}")
    cols.extend(["macd", "macd_signal", "macd_hist"])
    cols.append(f"volatility_{f_cfg['volatility']['window']}")
    return cols


def trailing_returns(close: pd.Series, periods: list[int]) -> pd.DataFrame:
    """
    Calculates backward-looking log returns over specified time windows.
    """
    return pd.DataFrame(
        {f"ret_{p}": np.log(close / close.shift(p)) for p in periods},
        index=close.index,
    )

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculates the Relative Strength Index (0-100) using Wilder's Smoothing 
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # Wilder’s Smoothing (EWM with alpha = 1 / period)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    values = 100.0 - (100.0 / (1.0 + rs))
    values = values.where(~(avg_loss == 0.0), np.where(avg_gain == 0.0, 50.0, 100.0))

    return values.rename(f"rsi_{period}")


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Calculates the MACD line, signal line, and histogram using two EMAs
    """
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = macd_line - signal_line

    scale = close if normalize else 1.0
    return pd.DataFrame(
        {
            "macd": macd_line / scale,
            "macd_signal": signal_line / scale,
            "macd_hist": hist / scale,
        },
        index=close.index,
    )


def realized_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    """
    Calculates the rolling standard deviation of the daily log returns.
    Measures the stock's current level of volatility over the last 'window' days.
    """
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window=window, min_periods=window).std().rename(f"volatility_{window}")


def forward_return(close: pd.Series, horizon: int = 5, kind: str = "log_return") -> pd.Series:
    """
    Calculates the target variable: return over the next 'horizon' days.
    IMPORTANT: shift(-horizon) intentionally looks into the future.
    This column must be used exclusively as a label (y), never as a feature (X).
    """
    future = close.shift(-horizon) # forward-focused, only for the target
    target = np.log(future / close) if kind == "log_return" else (future / close - 1.0)
    return target.rename(f"target_fwd_return_{horizon}")


def build_ticker_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Builds all features and the target for exactly one ticker.
    All parameters are explicitly passed here from pipeline.yaml.
    """
    close = df["close"]
    f_cfg = cfg["features"]
    t_cfg = cfg["target"]

    parts = [
        pd.DataFrame({"close": close}, index=df.index),
        trailing_returns(close, f_cfg["returns"]["periods"]),
        rsi(close, f_cfg["rsi"]["period"]),
        macd(
            close,
            fast=f_cfg["macd"]["fast"],
            slow=f_cfg["macd"]["slow"],
            signal=f_cfg["macd"]["signal"],
            normalize=f_cfg["macd"]["normalize"],
        ),
        realized_volatility(close, f_cfg["volatility"]["window"]),
        forward_return(close, t_cfg["horizon"], t_cfg["type"]),
    ]
    return pd.concat(parts, axis=1)


def build_dataset(
        raw_data: dict[str, pd.DataFrame],
        cfg: dict,
        drop_unlabeled: bool = True,
) -> pd. DataFrame:
    """
    Combines all tickers into a single long-format panel
    """
    frames: list[pd.DataFrame] =  []
    feature_cols = get_feature_columns(cfg)
    target_col = f"target_fwd_return_{cfg['target']['horizon']}"

    for ticker, df in raw_data.items():
        feat = build_ticker_features(df, cfg)
        feat.insert(0, "ticker", ticker)

        # Always remove warm-up rows with missing feautures
        feat = feat.dropna(subset=feature_cols)
        # Remove unlabeled last horizon row, only for the training
        if drop_unlabeled:
            feat = feat.dropna(subset=[target_col])

        frames.append(feat)

    return pd.concat(frames, axis=0).sort_index()


def run_truncation_test(sample_df: pd.DataFrame, cfg: dict) -> float:
    """Checks whether features remain identical at time t if all data after t is missing."""
    feature_cols = get_feature_columns(cfg)
    cutoff_idx = len(sample_df) - 100
    cutoff_ts = sample_df.index[cutoff_idx]

    full_feat = build_ticker_features(sample_df, cfg).loc[cutoff_ts, feature_cols]
    trunc_feat = build_ticker_features(sample_df.iloc[: cutoff_idx + 1], cfg).loc[
        cutoff_ts, feature_cols
    ]

    max_diff = float((full_feat - trunc_feat).abs().max())
    assert max_diff == 0.0, f"Look-ahead-Leakage detected! max_diff={max_diff}"
    return max_diff


# main-call
if __name__ == "__main__":
    config_path = "config/pipeline.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_data = fetch_universe(config_path)

    # 1. Leakage-Test auf dem ersten Ticker
    first_ticker = next(iter(raw_data))
    max_diff = run_truncation_test(raw_data[first_ticker], cfg)
    print(f"[PASS] Truncation-Test ({first_ticker}): max_diff = {max_diff:.1e} (No Look-ahead-Bias)")

    # 2. Panel bauen & speichern
    panel = build_dataset(raw_data, cfg, drop_unlabeled=True)
    out_path = Path(cfg["features"]["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_path)

    feature_cols = get_feature_columns(cfg)
    target_col = f"target_fwd_return_{cfg['target']['horizon']}"
    print(f"[SAVED] {out_path} | Shape: {panel.shape} | NaNs: {panel.isna().sum().sum()}")
    print("\nFeature-Preview (Last 5 Rows):")
    print(panel[["ticker", "close"] + feature_cols[:3] + [target_col]].tail()) 
    