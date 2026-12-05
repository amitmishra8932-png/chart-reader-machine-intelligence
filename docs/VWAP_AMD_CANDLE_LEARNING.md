# VWAP + ICT AMD + Candle Learning Upgrade

## Scope
This branch adds a research-only feature layer for completed 5m/15m candles:
session-reset VWAP, close-confirmed VWAP cross/retest/follow-through, prior-range
liquidity sweep/reclaim proxies, displacement flags, and numeric candlestick
pattern/context features. It does not place orders or claim to detect actual
institutional intent.

## Signal semantics
- VWAP cross requires a completed close across session VWAP.
- Retest must occur within the next three completed bars and close back on the
  breakout side. Follow-through must close beyond the retest bar extreme within
  the next three completed bars; stale setups expire.
- Pending states reset at the local trading-session boundary.
- AMD proxy uses only the preceding range; sweep/reclaim is timestamped on the
  confirming close. This is a measurable price-action proxy, not proof of
  manipulation or institutional accumulation/distribution.
- Candle pattern flags are descriptive features. The ML model must learn their
  conditional usefulness rather than treating any pattern as an automatic trade.

## Validation and model policy
- All timestamp inputs must be timezone-aware. Session VWAP groups by
  Asia/Kolkata session date.
- Use chronological train/validation splits; preserve untouched out-of-sample
  data. No random row split, future labels in features, or tuning on consumed
  test periods.
- Keep the existing ML approval gate fail-closed. Add new features only to
  training folds and evaluate on a later chronological holdout. A score is not
  a probability of profit.
- Candle OHLCV can validate volume and traded value, but cannot reconstruct
  historical bid/ask spread or order-book depth. Those require historical L2
  data. Liquidity hard-vetoes must not be inferred from candle volume alone.
- Existing timestamp evidence gate remains mandatory before any live feed or
  replay integration. Do not assume candle start/end semantics or localize
  naive timestamps by guess.
- Research-only; read-only broker integration; no automated orders.

## Next empirical gate
Run unit tests and compare baseline vs feature-augmented model using the same
frozen chronological benchmark, then a fresh untouched walk-forward period.
Report class-wise precision/recall, balanced accuracy, calibration, coverage,
trade frequency, costs/slippage sensitivity and symbol/session breakdown.
Do not promote unless the feature set improves robustly without degrading
risk or increasing false-positive rate.
