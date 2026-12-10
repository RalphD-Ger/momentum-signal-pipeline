from pathlib import Path
import pandas as pd
import yaml
import yfinance as yf

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]

# normalize columns for consistency
def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    # yfinance >= 0.2 often delivers multi-index-columns for solo tickers
    if isinstance(df.columns, pd.MultiIndex):
        level_0 = df.columns.get_level_values(0)
        df.columns = level_0 if set(OHLCV_COLS) & set(level_0) else df.columns.get_level_values(-1)

    available = [col for col in OHLCV_COLS if col in df.columns]
    df = df[available].copy()
    df.columns = [col.lower() for col in df.columns]

    df.index = pd.to_datetime(df.index)
    # Remove Timezone, so that US and DE ticker can fit together smoothly
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "timestamp"

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["close"] > 0]
    return df

# fetch data, use cache_file if already exists and no refresh option enabled
def fetch_universe(config_path: str = "config/pipeline.yaml") -> dict[str, pd.DataFrame]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    cache_dir = Path(cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, pd.DataFrame] = {}

    for ticker in cfg["universe"]:
        end_tag = cfg["end"] or "latest"
        cache_file = cache_dir / f"{ticker}_{cfg['interval']}_{cfg['start']}_{end_tag}.parquet"

        # cache-file exists and no refresh option -> do not download data again
        if cache_file.exists() and not cfg["refresh"]:
            df = pd.read_parquet(cache_file)
            print(f"[CACHE] {ticker}: {len(df)} Zeilen geladen")
        else:
            raw = yf.download(
                ticker,
                start=cfg["start"],
                end=cfg["end"],
                interval=cfg["interval"],
                auto_adjust=cfg["auto_adjust"],
                progress=False,
            )
            df = normalize_ohlcv(raw)
            df.to_parquet(cache_file)
            print(f"[FETCH] {ticker}: {len(df)} Zeilen gespeichert -> {cache_file}")

        results[ticker] = df

    return results

# main-call
if __name__ == "__main__":
    data = fetch_universe()
    for sym, frame in data.items():
        print(f"{sym:6s} | {frame.index.min().date()} bis {frame.index.max().date()} | NaNs: {frame.isna().sum().sum()}")
