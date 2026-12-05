import unittest

import pandas as pd

from engine.outcomes import label_forward_returns


class TestForwardOutcomeGapSafety(unittest.TestCase):
    def _frame(self, timestamps, symbols=None, timeframe="5m"):
        n = len(timestamps)
        return pd.DataFrame({
            "timestamp": timestamps,
            "symbol": symbols or ["ABC"] * n,
            "timeframe": [timeframe] * n,
            "close": [100.0 + i for i in range(n)],
        })

    def test_contiguous_timezone_aware_candles_receive_forward_return(self):
        frame = self._frame(pd.date_range(
            "2026-12-01 09:15", periods=4, freq="5min", tz="Asia/Kolkata"
        ))
        result = label_forward_returns(frame, horizons=(2,))
        self.assertAlmostEqual(result.loc[0, "forward_return_2"], 2.0)
        self.assertTrue(pd.isna(result.loc[2, "forward_return_2"]))

    def test_missing_intermediate_candle_is_not_skipped(self):
        stamps = [
            "2026-12-01T09:15:00+05:30",
            "2026-12-01T09:20:00+05:30",
            "2026-12-01T09:30:00+05:30",
            "2026-12-01T09:35:00+05:30",
        ]
        result = label_forward_returns(self._frame(stamps), horizons=(2,))
        self.assertTrue(pd.isna(result.loc[0, "forward_return_2"]))

    def test_session_boundary_is_not_crossed(self):
        stamps = [
            "2026-12-01T15:20:00+05:30",
            "2026-12-01T15:25:00+05:30",
            "2026-12-02T09:15:00+05:30",
            "2026-12-02T09:20:00+05:30",
        ]
        result = label_forward_returns(self._frame(stamps), horizons=(2,))
        self.assertTrue(pd.isna(result.loc[0, "forward_return_2"]))

    def test_duplicate_keys_are_rejected_for_strict_metadata(self):
        stamps = ["2026-12-01T09:15:00+05:30"] * 2
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            label_forward_returns(self._frame(stamps), horizons=(1,))

    def test_naive_timestamps_keep_legacy_grouped_behaviour(self):
        stamps = pd.date_range("2026-12-01 09:15", periods=3, freq="5min")
        result = label_forward_returns(self._frame(stamps), horizons=(1,))
        self.assertAlmostEqual(result.loc[0, "forward_return_1"], 1.0)

    def test_partial_metadata_keeps_legacy_compatibility(self):
        frame = pd.DataFrame({
            "close": [100.0, 101.0, 102.0],
            "symbol": ["ABC", "ABC", "ABC"],
        })
        result = label_forward_returns(frame, horizons=(1,))
        self.assertAlmostEqual(result.loc[0, "forward_return_1"], 1.0)


if __name__ == "__main__":
    unittest.main()
