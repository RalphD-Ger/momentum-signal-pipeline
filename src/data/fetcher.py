import logging
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

log = logging.getLogger(__name__)

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]
PRICE_COLS = ["open", "high", "low", "close"]


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    # yfinance >= 0.2 returns MultiIndex columns even for a single ticker,
    # and the field level (Open, Close, ...) is on top or bottom depending on version
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    top = df.columns.get_level_values(0)
    if any(col in OHLCV_COLS for col in top):
        df.columns = top
    else:
        df.columns = df.columns.get_level_values(-1)
    return df


def normalize_ohlcv(df: pd.DataFrame, ticker: str, intraday: bool) -> pd.DataFrame:
    df = flatten_columns(df)

    missing = [c for c in ["Open", "High", "Low", "Close"] if c not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: missing columns {missing}")

    df = df[[c for c in OHLCV_COLS if c in df.columns]].copy()
    df.columns = df.columns.str.lower()

    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        # daily: keep the local date, otherwise Xetra bars shift to the previous day.
        # intraday: convert to UTC so Xetra and NYSE timestamps are comparable
        if intraday:
            df.index = df.index.tz_convert(None)
        else:
            df.index = df.index.tz_localize(None)
    df.index.name = "timestamp"

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=PRICE_COLS)
    df = df[df["close"] > 0]
    if df.empty:
        raise RuntimeError(f"{ticker}: no valid rows left after cleaning")
    return df


def resolve_end(end: str | None, today: date | None = None) -> str:
    # yfinance treats end as exclusive, so capping at today drops the unfinished bar
    today = today or date.today()
    if end is None or date.fromisoformat(end) > today:
        return today.isoformat()
    return end


def cache_path(cache_dir: Path, ticker: str, cfg: dict) -> Path:
    # end is resolved to a date before this
    adj = "adj" if cfg["auto_adjust"] else "raw"
    return (
        cache_dir
        / f"{ticker}_{cfg['interval']}_{adj}_{cfg['start']}_{cfg['end']}.parquet"
    )


def download(ticker: str, cfg: dict) -> pd.DataFrame:
    raw = yf.download(
        ticker,
        start=cfg["start"],
        end=cfg["end"],
        interval=cfg["interval"],
        auto_adjust=cfg["auto_adjust"],
        progress=False,
    )
    # yfinance doesn't raise on network errors or unknown tickers
    if raw.empty:
        raise RuntimeError(f"{ticker}: no data returned by yfinance")

    intraday = not cfg["interval"].endswith(("d", "wk", "mo"))
    return normalize_ohlcv(raw, ticker, intraday)


def fetch_universe(
    config_path: str = "config/pipeline.yaml",
) -> dict[str, pd.DataFrame]:
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]
    cfg = {**cfg, "end": resolve_end(cfg["end"])}

    cache_dir = Path(cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    for ticker in cfg["universe"]:
        path = cache_path(cache_dir, ticker, cfg)
        if path.exists() and not cfg["refresh"]:
            df = pd.read_parquet(path)
            log.info("%s: loaded %d rows from cache", ticker, len(df))
        else:
            df = download(ticker, cfg)
            df.to_parquet(path)
            log.info("%s: downloaded %d rows", ticker, len(df))
        data[ticker] = df
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for ticker, df in fetch_universe().items():
        print(
            f"{ticker:8s} {df.index.min().date()} to {df.index.max().date()}, "
            f"NaNs: {int(df.isna().sum().sum())}"
        )
