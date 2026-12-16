import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, root_mean_squared_error


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # undefined for constant input: NaN, not 0.0, so a collapsed model can't hide
    if len(y_true) < 2 or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return np.nan
    return float(spearmanr(y_true, y_pred).statistic)


def check_predictions(df: pd.DataFrame) -> None:
    if df.columns.duplicated().any():
        raise ValueError("duplicate column names")
    missing = {"y_true", "y_pred"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("no predictions to evaluate")
    if not isinstance(df.index.get_level_values(0), pd.DatetimeIndex):
        raise ValueError("first index level must be the timestamp")
    if df.index.get_level_values(0).isna().any():
        raise ValueError("NaT in timestamp level")
    if df[["y_true", "y_pred"]].isna().any().any():
        raise ValueError("NaN in y_true or y_pred")


def evaluate_predictions(
    df: pd.DataFrame, min_names: int = 3
) -> dict[str, float | int]:
    check_predictions(df)
    if not isinstance(min_names, int) or min_names < 1:
        raise ValueError(f"min_names must be a positive int, got {min_names!r}")
    y_true = df["y_true"].to_numpy()
    y_pred = df["y_pred"].to_numpy()

    daily_ics = []
    spreads = []
    for _, day in df.groupby(level=0):
        if len(day) < min_names:
            continue
        daily_ics.append(rank_ic(day["y_true"].to_numpy(), day["y_pred"].to_numpy()))

        pred = day["y_pred"]
        if pred.max() == pred.min():
            continue  # no ranking, no trade
        # average over ties so ticker order can't pick the side
        long_ret = day.loc[pred == pred.max(), "y_true"].mean()
        short_ret = day.loc[pred == pred.min(), "y_true"].mean()
        spreads.append(long_ret - short_ret)

    ics = np.array(daily_ics, dtype=float)
    ics = ics[~np.isnan(ics)]
    mean_ic = float(ics.mean()) if len(ics) else np.nan
    std_ic = float(ics.std(ddof=1)) if len(ics) > 1 else np.nan

    return {
        "pooled_rank_ic": rank_ic(y_true, y_pred),
        "mean_cs_ic": mean_ic,
        # identical ICs give std = 1e-16 from float noise, not 0, so check the spread
        "icir": float(mean_ic / std_ic) if len(ics) > 1 and np.ptp(ics) > 0 else np.nan,
        "ic_hit_rate": float((ics > 0).mean()) if len(ics) else np.nan,
        "n_ic_days": len(ics),
        "directional_accuracy": float(np.mean(np.sign(y_true) == np.sign(y_pred))),
        "up_rate_baseline": float(np.mean(y_true > 0)),
        "long_short_spread": (
            float(np.mean(spreads)) if spreads else np.nan
        ),  # per horizon, not per day
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def format_report(title: str, metrics: dict[str, float | int]) -> str:
    lines = [f"=== {title} ==="]
    for key, val in metrics.items():
        if isinstance(val, int):
            lines.append(f"  {key:22s}: {val}")
        else:
            lines.append(f"  {key:22s}: {val:+.5f}")
    return "\n".join(lines)
