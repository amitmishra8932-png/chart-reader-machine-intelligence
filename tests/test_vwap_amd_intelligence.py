import unittest

import numpy as np
import pandas as pd

from engine.vwap_amd_intelligence import add_candle_pattern_features, add_vwap_amd_features


class VWAPAMDIntelligenceTests(unittest.TestCase):
    def bars(self):
        ts = pd.date_range("2026-12-01 09:15", periods=40, freq="5min", tz="Asia/Kolkata")
        close = np.linspace(100, 102, 40)
        return pd.DataFrame({
            "timestamp": ts, "open": close - 0.1, "high": close + 0.2,
            "low": close - 0.2, "close": close, "volume": np.full(40, 1000),
        })

    def test_vwap_resets_each_session(self):
        first = self.bars()
        second = self.bars()
        second["timestamp"] += pd.Timedelta(days=1)
        second[["open", "high", "low", "close"]] += 100
        both = pd.concat([first, second], ignore_index=True)
        result = add_vwap_amd_features(both)
        self.assertAlmostEqual(result.loc[40, "vwap"], result.loc[40, "close"], places=6)

    def test_new_session_open_does_not_create_false_vwap_cross(self):
        first = self.bars()
        second = self.bars()
        second["timestamp"] += pd.Timedelta(days=1)
        second[["open", "high", "low", "close"]] += 100
        result = add_vwap_amd_features(pd.concat([first, second], ignore_index=True))
        self.assertFalse(bool(result.loc[40, "vwap_cross_up"]))
        self.assertFalse(bool(result.loc[40, "vwap_cross_down"]))

    def test_vwap_followthrough_expires_after_three_bars(self):
        ts = pd.date_range("2026-12-01 09:15", periods=7, freq="5min", tz="Asia/Kolkata")
        frame = pd.DataFrame({
            "timestamp": ts,
            "open":   [100.0, 100.5, 100.2, 100.5, 100.5, 100.5, 102.0],
            "high":   [100.0, 102.0, 102.5, 101.5, 101.5, 101.5, 103.5],
            "low":    [100.0, 100.5, 99.8, 100.2, 100.2, 100.2, 101.5],
            "close":  [100.0, 101.0, 100.5, 101.0, 101.0, 101.0, 103.0],
            "volume": [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        })
        result = add_vwap_amd_features(frame)
        self.assertTrue(bool(result.loc[1, "vwap_cross_up"]))
        self.assertTrue(bool(result.loc[2, "vwap_retest_long"]))
        self.assertFalse(bool(result.loc[6, "vwap_followthrough_long"]))

    def test_rejects_naive_timestamps(self):
        frame = self.bars()
        frame["timestamp"] = frame["timestamp"].dt.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "explicit timezone"):
            add_vwap_amd_features(frame)

    def test_amd_range_uses_prior_bars_only(self):
        frame = self.bars()
        result = add_vwap_amd_features(frame, accumulation_bars=4)
        self.assertTrue(np.isnan(result.loc[3, "amd_range_high"]))
        self.assertAlmostEqual(result.loc[4, "amd_range_high"], frame.loc[:3, "high"].max())

    def test_pattern_features_are_numeric_and_causal(self):
        frame = self.bars()
        result = add_candle_pattern_features(frame)
        self.assertTrue(set(result["pattern_bullish_engulfing"].unique()).issubset({0, 1}))
        changed = frame.copy()
        changed.loc[10:, ["open", "high", "low", "close"]] += 50
        other = add_candle_pattern_features(changed)
        pd.testing.assert_frame_equal(
            result.loc[:9, ["pattern_doji", "pattern_hammer", "pattern_shooting_star",
                            "pattern_bullish_engulfing", "pattern_bearish_engulfing",
                            "pattern_inside_bar"]],
            other.loc[:9, ["pattern_doji", "pattern_hammer", "pattern_shooting_star",
                           "pattern_bullish_engulfing", "pattern_bearish_engulfing",
                           "pattern_inside_bar"]],
        )


if __name__ == "__main__":
    unittest.main()
