"""Forward-return labelling for research; labels are not trade recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd

SUPPORTED_INTERVAL_MINUTES = {"5m": 5, "15m": 15}


def label_forward_returns(frame: pd.DataFrame, horizons=(3, 6, 12)) -> pd.DataFrame:
    """Add forward returns without crossing instrument, timeframe, session, or gaps.

    Metadata-rich candle inputs must provide symbol, timeframe and timezone-aware
    timestamp together. For these inputs, labels are emitted only when the future
    endpoint is exactly horizon * interval after the source candle. Duplicate
    keys, malformed timestamps and unsupported timeframes fail closed.

    Inputs without any of the three metadata columns retain the legacy
    single-series row-sequence behaviour for compatibility.
    """
    if "close" not in frame.columns:
        raise ValueError("Missing required close column.")

    metadata = {"symbol", "timeframe", "timestamp"}
    present = metadata.intersection(frame.columns)
    if present and present != metadata:
        raise ValueError(
            "Provide symbol, timeframe and timestamp together for gap-safe outcomes."
        )

    df = frame.copy()
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    valid_close = np.isfinite(close) & (close > 0)
    work = pd.DataFrame({
        "__row_position": np.arange(len(df), dtype=np.int64),
        "__close": np.where(valid_close, close, np.nan),
    })

    if present == metadata:
        timeframe = df["timeframe"].astype(str).str.strip().str.lower()
        unsupported = sorted(set(timeframe) - set(SUPPORTED_INTERVAL_MINUTES))
        if unsupported:
            raise ValueError(
                "Unsupported timeframe(s); expected 5m or 15m: "
                + ", ".join(unsupported)
            )
        if df["symbol"].isna().any() or df["timeframe"].isna().any():
            raise ValueError("symbol and timeframe cannot be missing.")
        parsed = pd.to_datetime(df["timestamp"], errors="coerce")
        if parsed.isna().any():
            raise ValueError("Every timestamp must be parseable.")
        if getattr(parsed.dt, "tz", None) is None:
            raise ValueError("Timestamps must be timezone-aware; do not guess timezone.")
        work["__symbol"] = df["symbol"].astype(str).to_numpy()
        work["__timeframe"] = timeframe.to_numpy()
        work["__session_date"] = parsed.dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d").to_numpy()
        work["__timestamp"] = parsed.to_numpy()
        work["__interval_minutes"] = timeframe.map(SUPPORTED_INTERVAL_MINUTES).to_numpy()
        keys = ["__symbol", "__timeframe", "__timestamp"]
        if work.duplicated(keys).any():
            raise ValueError("Duplicate symbol/timeframe/timestamp rows must be resolved.")
        group_columns = ["__symbol", "__timeframe", "__session_date"]
        ordered = work.sort_values(group_columns + ["__timestamp"], kind="mergesort")
    else:
        group_columns = []
        ordered = work.sort_values("__row_position", kind="mergesort")

    current_close = close
    for horizon in horizons:
        try:
            steps = int(horizon)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Horizons must be positive integers.") from exc
        if isinstance(horizon, (bool, np.bool_)) or steps <= 0:
            raise ValueError("Horizons must be positive integers.")
        if isinstance(horizon, (float, np.floating)) and not float(horizon).is_integer():
            raise ValueError("Horizons must be positive integers.")

        grouped = ordered.groupby(group_columns, dropna=False, sort=False) if group_columns else None
        if grouped is not None:
            future = grouped["__close"].shift(-steps)
            future_timestamp = grouped["__timestamp"].shift(-steps)
            expected_delta = pd.to_timedelta(
                ordered["__interval_minutes"].to_numpy(dtype=float) * steps,
                unit="m",
            )
            continuous = (future_timestamp - ordered["__timestamp"]).eq(expected_delta)
            future = future.where(continuous)
        else:
            future = ordered["__close"].shift(-steps)

        future_by_position = np.full(len(df), np.nan, dtype=float)
        future_by_position[ordered["__row_position"].to_numpy()] = future.to_numpy(dtype=float)
        returns = np.full(len(df), np.nan, dtype=float)
        valid = valid_close & np.isfinite(future_by_position) & (future_by_position > 0)
        returns[valid] = (future_by_position[valid] / current_close[valid] - 1.0) * 100.0
        df[f"forward_return_{steps}"] = returns

    return df


def outcome_summary(frame: pd.DataFrame, pattern_column: str, horizon: int) -> dict:
    col = f"forward_return_{int(horizon)}"
    if pattern_column not in frame or col not in frame:
        raise ValueError("Pattern or forward-return column is missing.")
    values = frame.loc[frame[pattern_column].fillna(False).astype(bool), col].dropna()
    if values.empty:
        return {"observations": 0, "mean_return_pct": None, "positive_rate_pct": None}
    return {
        "observations": int(values.size),
        "mean_return_pct": float(values.mean()),
        "positive_rate_pct": float((values > 0).mean() * 100),
        "median_return_pct": float(values.median()),
    }
