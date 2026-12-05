"""Forward-return labelling for research; labels are not trade recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd

SUPPORTED_INTERVAL_MINUTES = {"5m": 5, "15m": 15}


def label_forward_returns(frame: pd.DataFrame, horizons=(3, 6, 12)) -> pd.DataFrame:
    """Add forward returns without crossing available instrument/session boundaries.

    When symbol, timeframe and timezone-aware timestamp are all supplied,
    enforce exact candle continuity for every horizon. Legacy inputs with
    partial metadata or naive timestamps retain grouped row-sequence behaviour
    for compatibility; callers should migrate those inputs to complete,
    timezone-aware candle metadata to receive strict gap validation.
    """
    if "close" not in frame.columns:
        raise ValueError("Missing required close column.")

    df = frame.copy()
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    valid_close = np.isfinite(close) & (close > 0)
    work = pd.DataFrame({
        "__row_position": np.arange(len(df), dtype=np.int64),
        "__close": np.where(valid_close, close, np.nan),
    })

    group_columns = [c for c in ("symbol", "timeframe") if c in df.columns]
    # Keep legacy grouping columns in the working frame as well as the source.
    # They are needed by sort_values/groupby when strict metadata is unavailable.
    for column in group_columns:
        work[column] = df[column].to_numpy()
    sort_columns = list(group_columns)
    strict_gap_check = False

    if "timestamp" in df.columns:
        parsed = pd.to_datetime(df["timestamp"], errors="coerce")
        if parsed.notna().any():
            work["__session_date"] = parsed.dt.strftime("%Y-%m-%d").to_numpy()
            work["__timestamp"] = parsed.to_numpy()
            group_columns.append("__session_date")
            sort_columns.extend(["__session_date", "__timestamp"])
            strict_gap_check = (
                {"symbol", "timeframe", "timestamp"}.issubset(df.columns)
                and parsed.notna().all()
                and getattr(parsed.dt, "tz", None) is not None
            )

    if strict_gap_check:
        timeframe = df["timeframe"].astype(str).str.strip().str.lower()
        unsupported = sorted(set(timeframe) - set(SUPPORTED_INTERVAL_MINUTES))
        if unsupported:
            raise ValueError(
                "Unsupported timeframe(s); expected 5m or 15m: "
                + ", ".join(unsupported)
            )
        if df["symbol"].isna().any() or df["timeframe"].isna().any():
            raise ValueError("symbol and timeframe cannot be missing.")
        work["__symbol"] = df["symbol"].astype(str).to_numpy()
        work["__timeframe"] = timeframe.to_numpy()
        work["__interval_minutes"] = timeframe.map(SUPPORTED_INTERVAL_MINUTES).to_numpy()
        keys = ["__symbol", "__timeframe", "__timestamp"]
        if work.duplicated(keys).any():
            raise ValueError("Duplicate symbol/timeframe/timestamp rows must be resolved.")
        group_columns = ["__symbol", "__timeframe", "__session_date"]
        sort_columns = group_columns + ["__timestamp"]

    ordered = work.sort_values(sort_columns if sort_columns else ["__row_position"], kind="mergesort")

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
        future = (
            grouped["__close"].shift(-steps)
            if grouped is not None
            else ordered["__close"].shift(-steps)
        )

        if strict_gap_check:
            future_timestamp = grouped["__timestamp"].shift(-steps)
            expected_delta = pd.to_timedelta(
                ordered["__interval_minutes"].to_numpy(dtype=float) * steps,
                unit="m",
            )
            continuous = (future_timestamp - ordered["__timestamp"]).eq(expected_delta)
            future = future.where(continuous)

        future_by_position = np.full(len(df), np.nan, dtype=float)
        future_by_position[ordered["__row_position"].to_numpy()] = future.to_numpy(dtype=float)
        returns = np.full(len(df), np.nan, dtype=float)
        valid = valid_close & np.isfinite(future_by_position) & (future_by_position > 0)
        returns[valid] = (future_by_position[valid] / close[valid] - 1.0) * 100.0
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
