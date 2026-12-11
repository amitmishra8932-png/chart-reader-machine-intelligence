import unittest
import pandas as pd

from engine.historical_validation import audit_historical_ohlcv, audit_nse_session_integrity


def candles(times, volume=None):
    frame = pd.DataFrame({
        "timestamp": times,
        "open": [100.0] * len(times),
        "high": [102.0] * len(times),
        "low": [99.0] * len(times),
        "close": [101.0] * len(times),
    })
    if volume is not None:
        frame["volume"] = volume
    return frame


class HistoricalValidationTests(unittest.TestCase):
    def test_clean_intraday_data_has_no_integrity_warnings(self):
        frame = candles(pd.date_range("2026-01-05 09:15", periods=4, freq="5min"), [10, 11, 12, 13])
        report = audit_historical_ohlcv(frame, "5m")
        self.assertEqual(report["quality_status"], "No basic integrity issues detected")
        self.assertEqual(report["estimated_missing_intraday_bars"], 0)
        self.assertEqual(report["distinct_trading_dates"], 1)

    def test_overnight_gap_is_not_counted_as_missing_intraday_bars(self):
        times = list(pd.date_range("2026-01-05 15:25", periods=2, freq="5min"))
        times += list(pd.date_range("2026-01-06 09:15", periods=2, freq="5min"))
        report = audit_historical_ohlcv(candles(times), "5m")
        self.assertEqual(report["estimated_missing_intraday_bars"], 0)

    def test_same_session_gap_is_flagged(self):
        times = ["2026-01-05 09:15", "2026-01-05 09:20", "2026-01-05 09:35"]
        report = audit_historical_ohlcv(candles(times), "5m")
        self.assertEqual(report["estimated_missing_intraday_bars"], 2)
        self.assertIn("Possible missing intraday candles detected; verify against exchange sessions.", report["warnings"])

    def test_duplicate_unsorted_invalid_and_volume_rows_are_reported(self):
        frame = candles(["2026-01-05 09:20", "2026-01-05 09:15", "2026-01-05 09:15"], [10, -1, 0])
        frame.loc[2, "high"] = 1
        report = audit_historical_ohlcv(frame, "5m")
        self.assertEqual(report["duplicate_timestamps"], 1)
        self.assertEqual(report["out_of_order_steps"], 1)
        self.assertEqual(report["invalid_ohlc_rows"], 1)
        self.assertEqual(report["negative_volume_rows"], 1)
        self.assertEqual(report["zero_volume_rows"], 1)
        self.assertEqual(report["quality_status"], "Review required")

    def test_bad_timestamps_are_counted(self):
        frame = candles(["not-a-date", "2026-01-05 09:15", "2026-01-05 09:20"])
        report = audit_historical_ohlcv(frame)
        self.assertEqual(report["invalid_timestamps"], 1)

    def test_empty_or_missing_columns_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            audit_historical_ohlcv(pd.DataFrame())
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            audit_historical_ohlcv(pd.DataFrame({"timestamp": ["2026-01-01"]}))

    def test_unsupported_interval_rejected(self):
        frame = candles(pd.date_range("2026-01-05 09:15", periods=3, freq="5min"))
        with self.assertRaisesRegex(ValueError, "Unsupported interval"):
            audit_historical_ohlcv(frame, "2m")


if __name__ == "__main__":
    unittest.main()


class NSESessionIntegrityTests(unittest.TestCase):
    def test_regular_session_aligned_candles_pass(self):
        frame = candles(["2026-11-09 09:15", "2026-11-09 09:30", "2026-11-09 15:15"])
        report = audit_nse_session_integrity(frame, "15m")
        self.assertEqual(report["session_anomaly_rows"], 0)

    def test_weekend_timestamp_is_flagged(self):
        frame = candles(["2026-11-08 10:00"])
        report = audit_nse_session_integrity(frame, "15m")
        self.assertEqual(report["weekend_timestamps"], 1)
        self.assertEqual(report["session_anomaly_rows"], 1)

    def test_out_of_session_and_misaligned_timestamps_are_flagged(self):
        frame = candles(["2026-11-09 08:55", "2026-11-09 15:50", "2026-11-09 09:20"])
        report = audit_nse_session_integrity(frame, "15m")
        self.assertEqual(report["outside_session_timestamps"], 1)
        self.assertEqual(report["closing_session_timestamps"], 1)
        self.assertEqual(report["misaligned_timestamps"], 1)
        self.assertEqual(report["session_anomaly_rows"], 2)

    def test_supplied_holiday_dates_are_flagged(self):
        from datetime import date
        frame = candles(["2026-11-09 09:15"])
        report = audit_nse_session_integrity(frame, "15m", holidays={date(2026, 11, 9)})
        self.assertEqual(report["known_holiday_timestamps"], 1)
        self.assertEqual(report["session_anomaly_rows"], 1)

    def test_muhurat_special_session_is_not_misclassified_as_weekend_closure(self):
        frame = candles(["2026-11-08 14:20", "2026-11-08 14:25", "2026-11-08 15:35"])
        report = audit_nse_session_integrity(frame, "5m")
        self.assertEqual(report["special_session_timestamps"], 3)
        self.assertEqual(report["weekend_timestamps"], 3)
        self.assertEqual(report["session_anomaly_rows"], 0)

    def test_muhurat_15m_opening_stub_and_grid_are_accepted(self):
        frame = candles([
            "2026-11-08 14:20", "2026-11-08 14:30", "2026-11-08 14:45",
            "2026-11-08 15:00", "2026-11-08 15:15",
        ])
        report = audit_nse_session_integrity(frame, "15m")
        self.assertEqual(report["special_session_timestamps"], 5)
        self.assertEqual(report["misaligned_timestamps"], 0)
        self.assertEqual(report["session_anomaly_rows"], 0)
        self.assertEqual(report["session_classifications"][0], "special_continuous")

    def test_muhurat_15m_non_grid_timestamp_is_still_flagged(self):
        frame = candles(["2026-11-08 14:20", "2026-11-08 14:37", "2026-11-08 14:45"])
        report = audit_nse_session_integrity(frame, "15m")
        self.assertEqual(report["misaligned_timestamps"], 1)
        self.assertEqual(report["session_anomaly_rows"], 1)

    def test_unscheduled_weekend_candle_remains_an_anomaly(self):
        report = audit_nse_session_integrity(candles(["2026-11-15 14:20"]), "5m")
        self.assertEqual(report["session_anomaly_rows"], 1)
        self.assertEqual(report["special_session_timestamps"], 0)

    def test_non_cas_security_keeps_continuous_session_until_1530(self):
        frame = candles(["2026-11-12 15:15", "2026-11-12 15:25", "2026-11-12 15:29",
                         "2026-11-12 15:30", "2026-11-12 15:45", "2026-11-12 15:50"])
        report = audit_nse_session_integrity(frame, "5m", cas_eligible=False)
        self.assertEqual(report["regular_session_rows"], 3)
        self.assertEqual(report["closing_auction_session_timestamps"], 0)
        self.assertEqual(report["closing_transition_timestamps"], 2)
        self.assertEqual(report["closing_session_timestamps"], 1)
        self.assertEqual(report["non_regular_session_rows"], 3)

    def test_cas_security_uses_1515_to_1535_auction_window(self):
        frame = candles(["2026-11-12 15:10", "2026-11-12 15:15", "2026-11-12 15:25",
                         "2026-11-12 15:30", "2026-11-12 15:35", "2026-11-12 15:50"])
        report = audit_nse_session_integrity(frame, "5m", cas_eligible=True)
        self.assertEqual(report["regular_session_rows"], 1)
        self.assertEqual(report["closing_auction_session_timestamps"], 3)
        self.assertEqual(report["closing_transition_timestamps"], 1)
        self.assertEqual(report["closing_session_timestamps"], 1)
        self.assertEqual(report["non_regular_session_rows"], 5)
        self.assertEqual(report["cas_eligible"], True)

    def test_regular_session_misalignment_is_still_flagged(self):
        report = audit_nse_session_integrity(candles(["2026-11-12 09:17"]), "5m")
        self.assertEqual(report["misaligned_timestamps"], 1)
        self.assertEqual(report["session_anomaly_rows"], 1)
        self.assertEqual(report["session_anomaly_indices"], [0])
        self.assertEqual(report["session_eligible_indices"], [])

    def test_cas_2_schedule_applies_from_7_december_2026(self):
        frame = candles(["2026-12-04 15:10", "2026-12-04 15:15", "2026-12-04 15:30",
                         "2026-12-07 15:25", "2026-12-07 15:30", "2026-12-07 15:35",
                         "2026-12-07 15:40", "2026-12-07 15:45", "2026-12-07 15:50"])
        report = audit_nse_session_integrity(frame, "5m", cas_eligible=True)
        labels = report["session_classifications"]
        self.assertEqual(labels[0], "regular")
        self.assertEqual(labels[1], "closing_auction_session")
        self.assertEqual(labels[2], "closing_auction_session")
        self.assertEqual(labels[3], "regular")
        self.assertEqual(labels[4], "closing_auction_session")
        self.assertEqual(labels[5], "closing_auction_session")
        self.assertEqual(labels[6], "closing_auction_session")
        self.assertEqual(labels[7], "closing_transition")
        self.assertEqual(labels[8], "closing_session")
        self.assertEqual(report["closing_auction_session_timestamps"], 5)
        self.assertEqual(report["closing_transition_timestamps"], 1)

    def test_non_cas_schedule_remains_continuous_until_1530_after_cas2(self):
        frame = candles(["2026-12-07 15:25", "2026-12-07 15:30",
                         "2026-12-07 15:35", "2026-12-07 15:45", "2026-12-07 15:50"])
        report = audit_nse_session_integrity(frame, "5m", cas_eligible=False)
        labels = report["session_classifications"]
        self.assertEqual(labels[0], "regular")
        self.assertEqual(labels[1], "closing_transition")
        self.assertEqual(labels[2], "closing_transition")
        self.assertEqual(labels[3], "closing_transition")
        self.assertEqual(labels[4], "closing_session")
        self.assertEqual(report["closing_auction_session_timestamps"], 0)



class NSESignalPolicyTests(unittest.TestCase):
    def test_only_aligned_regular_candles_are_signal_eligible(self):
        from engine.historical_validation import apply_nse_signal_policy
        frame = candles([
            "2026-11-09 09:15", "2026-11-09 09:20",
            "2026-11-09 15:50", "2026-11-09 09:17",
        ])
        result = apply_nse_signal_policy(frame, "5m")
        self.assertEqual(result["regular_signal_eligible"].tolist(), [False, False, False, False])
        self.assertEqual(result["signal_exclusion_reason"].tolist(), [
            "provider_timestamp_semantics_unverified",
            "provider_timestamp_semantics_unverified",
            "non_continuous_closing_session",
            "misaligned_or_session_anomaly",
        ])

    def test_muhurat_session_is_research_only_and_preserved(self):
        from engine.historical_validation import apply_nse_signal_policy
        frame = candles(["2026-11-08 14:20", "2026-11-08 14:25", "2026-11-09 09:15"])
        result = apply_nse_signal_policy(frame, "5m", timestamp_semantics_verified=True)
        self.assertEqual(result["session_classification"].tolist(), [
            "special_continuous", "special_continuous", "regular"
        ])
        self.assertEqual(result["regular_signal_eligible"].tolist(), [False, False, True])
        self.assertEqual(result["research_only"].tolist(), [True, True, False])
        self.assertEqual(len(result), len(frame))

    def test_cas_transition_and_closing_rows_are_research_only(self):
        from engine.historical_validation import apply_nse_signal_policy
        frame = candles([
            "2026-11-12 15:10", "2026-11-12 15:15",
            "2026-11-12 15:35", "2026-11-12 15:50",
        ])
        result = apply_nse_signal_policy(
            frame, "5m", cas_eligible=True, timestamp_semantics_verified=True
        )
        self.assertEqual(result["regular_signal_eligible"].tolist(), [True, False, False, False])
        self.assertEqual(result["research_only"].tolist(), [False, True, True, True])


class ProviderTimestampGateTests(unittest.TestCase):
    def test_unverified_provider_semantics_fail_closed(self):
        from engine.historical_validation import apply_nse_signal_policy
        frame = candles(["2026-11-09 09:15", "2026-11-09 09:20"])
        result = apply_nse_signal_policy(frame, "5m")
        self.assertEqual(result["regular_signal_eligible"].tolist(), [False, False])
        self.assertEqual(
            set(result["signal_exclusion_reason"]),
            {"provider_timestamp_semantics_unverified"},
        )

    def test_verified_provider_semantics_allow_aligned_regular_rows(self):
        from engine.historical_validation import apply_nse_signal_policy
        frame = candles(["2026-11-09 09:15", "2026-11-09 09:20"])
        result = apply_nse_signal_policy(
            frame, "5m", timestamp_semantics_verified=True
        )
        self.assertEqual(result["regular_signal_eligible"].tolist(), [True, True])


class HistoricalLiveMergeTests(unittest.TestCase):
    def _history(self):
        times = pd.date_range("2026-12-11 09:15", periods=22, freq="5min")
        return pd.DataFrame({
            "timestamp": times,
            "symbol": "ADANIPORTS",
            "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0,
            "volume": 1000,
        })

    def test_merge_fails_closed_without_independent_timestamp_verification(self):
        from engine.historical_validation import merge_validated_historical_live_candles
        with self.assertRaisesRegex(ValueError, "not verified"):
            merge_validated_historical_live_candles(
                self._history(), pd.DataFrame(), "5m",
                as_of="2026-12-11T12:00:00+05:30",
            )

    def test_merge_requires_explicit_timezone_and_timestamp_label(self):
        from engine.historical_validation import merge_validated_historical_live_candles
        with self.assertRaisesRegex(ValueError, "timezone"):
            merge_validated_historical_live_candles(
                self._history(), pd.DataFrame(), "5m",
                timestamp_semantics_verified=True, provider_timezone="UTC",
                timestamp_label="start", as_of="2026-12-11T12:00:00+05:30",
            )

    def test_verified_merge_sorts_deduplicates_and_prefers_live(self):
        from engine.historical_validation import merge_validated_historical_live_candles
        history = self._history()
        live = pd.DataFrame([{
            "timestamp": pd.Timestamp("2026-12-11 11:00", tz="Asia/Kolkata"),
            "symbol": "ADANIPORTS", "open": 101.0, "high": 104.0,
            "low": 100.0, "close": 103.0, "volume": 1200,
            "is_complete": True,
        }, {
            "timestamp": pd.Timestamp("2026-12-11 11:05", tz="Asia/Kolkata"),
            "symbol": "ADANIPORTS", "open": 103.0, "high": 104.0,
            "low": 102.0, "close": 103.5, "volume": 500,
            "is_complete": False,
        }])
        merged = merge_validated_historical_live_candles(
            history, live, "5m", timestamp_semantics_verified=True,
            provider_timezone="Asia/Kolkata", timestamp_label="start",
            as_of="2026-12-11T12:00:00+05:30",
        )
        self.assertEqual(len(merged), 22)
        self.assertEqual(merged["timestamp"].is_monotonic_increasing, True)
        self.assertEqual(merged["timestamp"].duplicated().sum(), 0)
        latest = merged.iloc[-1]
        self.assertEqual(latest["source"], "live")
        self.assertEqual(latest["close"], 103.0)
        self.assertNotIn(pd.Timestamp("2026-12-11 11:05", tz="Asia/Kolkata"), set(merged["timestamp"]))

    def test_end_labeled_history_is_normalized_to_start_time(self):
        from engine.historical_validation import merge_validated_historical_live_candles
        history = self._history().copy()
        history["timestamp"] = history["timestamp"] + pd.Timedelta(minutes=5)
        merged = merge_validated_historical_live_candles(
            history, pd.DataFrame(), "5m", timestamp_semantics_verified=True,
            provider_timezone="Asia/Kolkata", timestamp_label="end",
            as_of="2026-12-11T12:00:00+05:30",
        )
        self.assertEqual(merged.iloc[0]["timestamp"], pd.Timestamp("2026-12-11 09:15", tz="Asia/Kolkata"))

    def test_out_of_session_history_is_excluded(self):
        from engine.historical_validation import merge_validated_historical_live_candles
        history = self._history().iloc[:2].copy()
        history.loc[history.index[-1], "timestamp"] = pd.Timestamp("2026-12-11 15:35")
        merged = merge_validated_historical_live_candles(
            history, pd.DataFrame(), "5m", timestamp_semantics_verified=True,
            provider_timezone="Asia/Kolkata", timestamp_label="start",
            as_of="2026-12-11T16:00:00+05:30",
        )
        self.assertEqual(len(merged), 1)

