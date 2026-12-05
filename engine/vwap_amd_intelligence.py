"""Causal VWAP, ICT AMD and candlestick-context features.

All event flags are emitted on the completed candle that confirms them. This
module describes observable price/volume behaviour; it does not claim to infer
institutional intent. It is research-only and never places orders.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _timestamps(frame: pd.DataFrame) -> pd.Series:
    if "timestamp" not in frame:
        raise ValueError("timestamp is required for session-aware VWAP/AMD features")
    ts = pd.to_datetime(frame["timestamp"], errors="coerce")
    if ts.isna().any():
        raise ValueError("timestamps must be valid")
    if ts.dt.tz is None:
        raise ValueError("timestamps must include an explicit timezone")
    return ts


def add_vwap_amd_features(frame: pd.DataFrame, *, accumulation_bars: int = 12,
                          sweep_lookback: int = 12) -> pd.DataFrame:
    """Add session VWAP, cross/retest and causal range-sweep features.

    The VWAP retest state machine uses completed bars only: a close across VWAP
    arms a setup; a retest must occur within the next three bars and close back
    on the breakout side; follow-through beyond the retest bar confirms it.
    """
    if accumulation_bars < 4 or sweep_lookback < 4:
        raise ValueError("lookbacks must be at least four bars")
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = frame.copy()
    ts = _timestamps(df)
    local_dates = ts.dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
    typical = (df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3
    volume = df["volume"].astype(float).clip(lower=0)
    pv = typical * volume
    cum_pv = pv.groupby(local_dates, sort=False).cumsum()
    cum_vol = volume.groupby(local_dates, sort=False).cumsum().replace(0, np.nan)
    df["vwap"] = cum_pv / cum_vol

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vwap = df["vwap"]
    # Prior close must be from the same session; yesterday's close cannot
    # manufacture a fresh-session VWAP crossover.
    prior_close = close.groupby(local_dates, sort=False).shift(1)
    prior_vwap = vwap.groupby(local_dates, sort=False).shift(1)
    cross_up = (close > vwap) & (prior_close <= prior_vwap)
    cross_down = (close < vwap) & (prior_close >= prior_vwap)
    df["vwap_cross_up"] = cross_up.fillna(False)
    df["vwap_cross_down"] = cross_down.fillna(False)
    df["vwap_retest_long"] = False
    df["vwap_retest_short"] = False
    df["vwap_followthrough_long"] = False
    df["vwap_followthrough_short"] = False

    # A single pending setup per side; all state resets at session boundaries.
    pending: dict[str, dict | None] = {"LONG": None, "SHORT": None}
    previous_date = None
    for i in range(len(df)):
        day = local_dates.iloc[i]
        if day != previous_date:
            pending = {"LONG": None, "SHORT": None}
            previous_date = day
        for side in ("LONG", "SHORT"):
            setup = pending[side]
            if setup is not None:
                if setup.get("retest_index") is None:
                    setup["age"] += 1
                    if setup["age"] > 3:
                        pending[side] = None
                        continue
                    touched = low.iloc[i] <= vwap.iloc[i] if side == "LONG" else high.iloc[i] >= vwap.iloc[i]
                    reclaimed = close.iloc[i] > vwap.iloc[i] if side == "LONG" else close.iloc[i] < vwap.iloc[i]
                    if touched and reclaimed:
                        setup["retest_index"] = i
                        setup["retest_high"] = high.iloc[i]
                        setup["retest_low"] = low.iloc[i]
                        df.iloc[i, df.columns.get_loc("vwap_retest_long" if side == "LONG" else "vwap_retest_short")] = True
                    elif (side == "LONG" and close.iloc[i] < vwap.iloc[i]) or (side == "SHORT" and close.iloc[i] > vwap.iloc[i]):
                        pending[side] = None
                elif i > setup["retest_index"]:
                    setup["followthrough_age"] = setup.get("followthrough_age", 0) + 1
                    if setup["followthrough_age"] > 3:
                        pending[side] = None
                        continue
                    confirmed = close.iloc[i] > setup["retest_high"] if side == "LONG" else close.iloc[i] < setup["retest_low"]
                    if confirmed:
                        col = "vwap_followthrough_long" if side == "LONG" else "vwap_followthrough_short"
                        df.iloc[i, df.columns.get_loc(col)] = True
                        pending[side] = None
        if cross_up.iloc[i]:
            pending["LONG"] = {"age": 0, "retest_index": None}
            pending["SHORT"] = None
        elif cross_down.iloc[i]:
            pending["SHORT"] = {"age": 0, "retest_index": None}
            pending["LONG"] = None

    # Accumulation range uses only preceding bars; sweeps/reclaims are confirmed
    # on the current close, never backdated to the wick/pivot.
    prior_high = high.groupby(local_dates, sort=False).transform(
        lambda values: values.shift(1).rolling(accumulation_bars, min_periods=accumulation_bars).max()
    )
    prior_low = low.groupby(local_dates, sort=False).transform(
        lambda values: values.shift(1).rolling(accumulation_bars, min_periods=accumulation_bars).min()
    )
    liquidity_high = high.groupby(local_dates, sort=False).transform(
        lambda values: values.shift(1).rolling(sweep_lookback, min_periods=sweep_lookback).max()
    )
    liquidity_low = low.groupby(local_dates, sort=False).transform(
        lambda values: values.shift(1).rolling(sweep_lookback, min_periods=sweep_lookback).min()
    )
    df["amd_range_high"] = prior_high
    df["amd_range_low"] = prior_low
    df["amd_range_width_pct"] = (prior_high - prior_low) / close.replace(0, np.nan) * 100
    df["amd_liquidity_high"] = liquidity_high
    df["amd_liquidity_low"] = liquidity_low
    df["amd_sweep_low_reclaim"] = ((low < liquidity_low) & (close > liquidity_low)).fillna(False)
    df["amd_sweep_high_reject"] = ((high > liquidity_high) & (close < liquidity_high)).fillna(False)
    df["amd_bullish_displacement"] = (
        df["amd_sweep_low_reclaim"] & (close > df["open"].astype(float))
        & ((close - df["open"].astype(float)) > (high - low) * 0.5)
    ).fillna(False)
    df["amd_bearish_displacement"] = (
        df["amd_sweep_high_reject"] & (close < df["open"].astype(float))
        & ((df["open"].astype(float) - close) > (high - low) * 0.5)
    ).fillna(False)
    return df


def add_candle_pattern_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Encode common candle patterns as causal numeric model features."""
    required = {"open", "high", "low", "close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing OHLC columns: {sorted(missing)}")
    df = frame.copy()
    o, h, l, c = (df[k].astype(float) for k in ("open", "high", "low", "close"))
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    po, pc = o.shift(1), c.shift(1)
    df["pattern_doji"] = (body / rng <= 0.10).fillna(False).astype("int8")
    df["pattern_hammer"] = ((lower >= 2 * body) & (upper <= body) & (c >= o)).fillna(False).astype("int8")
    df["pattern_shooting_star"] = ((upper >= 2 * body) & (lower <= body) & (c <= o)).fillna(False).astype("int8")
    df["pattern_bullish_engulfing"] = ((pc < po) & (c > o) & (o <= pc) & (c >= po)).fillna(False).astype("int8")
    df["pattern_bearish_engulfing"] = ((pc > po) & (c < o) & (o >= pc) & (c <= po)).fillna(False).astype("int8")
    df["pattern_inside_bar"] = ((h < h.shift(1)) & (l > l.shift(1))).fillna(False).astype("int8")
    df["pattern_body_to_range"] = (body / rng).fillna(0.0)
    df["pattern_close_location"] = ((c - l) / rng).fillna(0.5)
    # Context features: a pattern near VWAP/support is not equivalent to one
    # printed far from the reference level. These are model inputs, not rules.
    if "vwap" in df:
        df["pattern_vwap_distance_pct"] = c / df["vwap"].replace(0, np.nan) - 1.0
    else:
        df["pattern_vwap_distance_pct"] = np.nan
    return df
