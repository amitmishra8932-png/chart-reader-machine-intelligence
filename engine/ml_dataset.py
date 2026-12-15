"""Reproducible feature/target dataset assembly for Phase 8.5."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from engine.feature_validation import chronological_date_split
from engine.features import add_features
from engine.ml_targets import add_directional_targets
from engine.patterns import detect_patterns
from engine.vwap_amd_intelligence import add_vwap_amd_features


def _validate_ml_input(frame: pd.DataFrame) -> None:
    """Fail closed on malformed OHLCV rows before feature/label generation."""
    required = {"timestamp", "symbol", "timeframe", "open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required ML dataset columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Cannot prepare an empty dataset.")

    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Every timestamp must be parseable before ML preparation.")
    for column in ("symbol", "timeframe"):
        values = frame[column]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            raise ValueError(f"{column} cannot be missing or blank.")

    numeric = frame[["open", "high", "low", "close", "volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must all be finite numeric values.")
    if (numeric[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive.")
    if (numeric["volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")
    invalid_ohlc = (
        numeric["high"] < numeric[["open", "close", "low"]].max(axis=1)
    ) | (
        numeric["low"] > numeric[["open", "close", "high"]].min(axis=1)
    )
    if invalid_ohlc.any():
        raise ValueError("Invalid OHLC candle geometry must be resolved first.")

    keys = frame[["symbol", "timeframe"]].astype(str).copy()
    keys["timestamp"] = timestamps
    if keys.duplicated(["symbol", "timeframe", "timestamp"]).any():
        raise ValueError("Duplicate symbol/timeframe/timestamp rows must be resolved first.")



STRATEGY_BOOLEAN_FEATURES = (
    "vwap_cross_up", "vwap_cross_down",
    "vwap_retest_long", "vwap_retest_short",
    "vwap_followthrough_long", "vwap_followthrough_short",
    "amd_sweep_low_reclaim", "amd_sweep_high_reject",
    "amd_bullish_displacement", "amd_bearish_displacement",
)

STRATEGY_NUMERIC_FEATURES = (
    "vwap_distance_pct", "amd_range_width_pct",
    "amd_distance_to_range_high_pct", "amd_distance_to_range_low_pct",
    "liquidity_turnover_ratio_20",
)


def _add_chart_strategy_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add the same causal VWAP/AMD context used by the live decision engine.

    Strategy state is calculated independently per symbol/timeframe in
    chronological order. VWAP/AMD logic resets at each India trading date.
    Explicit timezone-aware timestamps are mandatory; naive provider times are
    rejected rather than guessed as UTC or IST.
    """
    parsed = pd.to_datetime(frame["timestamp"], errors="coerce")
    if parsed.isna().any():
        raise ValueError("VWAP/AMD ML features require valid timestamps.")

    result = frame.copy()
    feature_names = [
        f"feature_{name}"
        for name in STRATEGY_BOOLEAN_FEATURES + STRATEGY_NUMERIC_FEATURES
    ]
    if parsed.dt.tz is None:
        # Keep legacy historical research datasets usable without inventing
        # a timezone. Missing strategy features are explicit and reported;
        # the live ML trainer independently rejects naive timestamps.
        for column in feature_names:
            result[column] = np.nan
        return result, feature_names, "skipped_unverified_timezone"

    groups = result.groupby(["symbol", "timeframe"], sort=False, dropna=False).indices
    for positions in groups.values():
        positions = np.asarray(positions, dtype=int)
        ordered = positions[np.argsort(parsed.iloc[positions].astype("int64").to_numpy(), kind="stable")]
        part = result.iloc[ordered].copy()
        enriched = add_vwap_amd_features(part)

        close = pd.to_numeric(enriched["close"], errors="coerce")
        vwap = pd.to_numeric(enriched["vwap"], errors="coerce")
        enriched["feature_vwap_distance_pct"] = close / vwap.replace(0, np.nan) - 1.0
        range_high = pd.to_numeric(enriched["amd_range_high"], errors="coerce")
        range_low = pd.to_numeric(enriched["amd_range_low"], errors="coerce")
        enriched["feature_amd_distance_to_range_high_pct"] = close / range_high.replace(0, np.nan) - 1.0
        enriched["feature_amd_distance_to_range_low_pct"] = close / range_low.replace(0, np.nan) - 1.0

        traded_value = close * pd.to_numeric(enriched["volume"], errors="coerce")
        local_day = pd.to_datetime(enriched["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
        prior_median = traded_value.groupby(local_day, sort=False).transform(
            lambda values: values.shift(1).rolling(20, min_periods=5).median()
        )
        enriched["feature_liquidity_turnover_ratio_20"] = traded_value / prior_median.replace(0, np.nan)

        for name in STRATEGY_BOOLEAN_FEATURES:
            enriched[f"feature_{name}"] = enriched[name].fillna(False).astype("int8")
        for name in STRATEGY_NUMERIC_FEATURES:
            column = f"feature_{name}"
            if column not in enriched:
                source_name = name
                enriched[column] = pd.to_numeric(enriched[source_name], errors="coerce")
        result.loc[result.index[ordered], feature_names] = enriched[feature_names].to_numpy()

    for name in STRATEGY_BOOLEAN_FEATURES:
        result[f"feature_{name}"] = result[f"feature_{name}"].fillna(0).astype("int8")
    return result, feature_names, "computed"


def build_ml_dataset(
    frame: pd.DataFrame,
    *,
    neutral_bands_pct: dict[int, float],
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build causal features, explicit directional targets and date partitions.

    This prepares a research dataset only. It does not fit a model or claim
    predictive performance. All rows from a calendar date remain in one split.
    """
    _validate_ml_input(frame)

    # Reset only the working index so independently generated columns align
    # positionally even if the uploaded CSV contains duplicate index labels.
    source = frame.reset_index(drop=True).copy()
    features = add_features(source)

    # Add the live strategy's causal VWAP/AMD and traded-value liquidity context.
    features, strategy_feature_columns, strategy_features_status = _add_chart_strategy_features(features)

    # Feed the existing causal detector outputs into ML as explicit binary
    # inputs. Keep the human-readable detected_patterns string out of training.
    detected = detect_patterns(source)
    pattern_columns = sorted(
        column for column in detected.columns
        if column.startswith("pattern_")
        and pd.api.types.is_bool_dtype(detected[column])
    )
    for column in pattern_columns:
        features[f"feature_{column}"] = detected[column].astype("int8").to_numpy()

    labelled = add_directional_targets(
        features, neutral_bands_pct=neutral_bands_pct
    )
    split = chronological_date_split(
        labelled,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )

    feature_columns = [
        column for column in split.columns
        if column.startswith("feature_")
        and pd.api.types.is_numeric_dtype(split[column])
    ]
    if not feature_columns:
        raise ValueError("No numeric engineered feature columns were produced.")

    summary: dict[str, Any] = {
        "rows": int(len(split)),
        "symbols": sorted(split["symbol"].astype(str).unique().tolist()),
        "timeframes": sorted(split["timeframe"].astype(str).unique().tolist()),
        "feature_columns": feature_columns,
        "pattern_feature_columns": [
            f"feature_{column}" for column in pattern_columns
        ],
        "pattern_feature_count": int(len(pattern_columns)),
        "strategy_feature_columns": strategy_feature_columns,
        "strategy_feature_count": int(len(strategy_feature_columns)),
        "strategy_features_status": strategy_features_status,
        "neutral_bands_pct": {
            str(horizon): float(band)
            for horizon, band in sorted(neutral_bands_pct.items())
        },
        "splits": {},
        "target_distributions": {},
        "limitations": [
            "Dataset preparation only; no model has been fitted.",
            "Neutral bands are explicit research parameters, not calibrated trading costs.",
            "Forward labels use close-to-close returns and exclude the unobservable session tail.",
            "No execution, slippage, liquidity or profitability claim is modelled here.",
            "Source-provided session eligibility and timestamp semantics must be audited separately.",
            "VWAP/AMD features are skipped (left missing) when timestamps lack verified timezone information.",
            "Liquidity turnover is an OHLCV proxy, not bid/ask spread or order-book depth.",
        ],
    }

    for split_name, group in split.groupby("validation_split", sort=False):
        dates = pd.to_datetime(group["timestamp"]).dt.strftime("%Y-%m-%d")
        summary["splits"][str(split_name)] = {
            "rows": int(len(group)),
            "sessions": int(dates.nunique()),
            "first_date": str(dates.min()),
            "last_date": str(dates.max()),
        }
        for horizon in sorted(neutral_bands_pct):
            target_column = f"target_{int(horizon)}"
            counts = group[target_column].value_counts(dropna=False)
            summary["target_distributions"].setdefault(target_column, {})[
                str(split_name)
            ] = {
                str(label): int(count)
                for label, count in counts.items()
            }

    return split, summary
