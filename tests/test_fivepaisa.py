import unittest
import pandas as pd
from unittest.mock import Mock, patch

from providers.fivepaisa import (
    build_oauth_url, parse_historical_candles, parse_scrip_master,
    resolve_scrip_code, resolve_scrip_codes_via_market_feed, fetch_historical_candles,
)


class FivePaisaAdapterTests(unittest.TestCase):
    def test_oauth_url_encodes_callback(self):
        url = build_oauth_url("test-key", "https://example.streamlit.app/")
        self.assertIn("VendorKey=test-key", url)
        self.assertIn("ResponseURL=https%3A%2F%2Fexample.streamlit.app%2F", url)

    def test_scrip_master_resolves_equity_symbol(self):
        csv_text = (
            "Exch,ExchType,ScripCode,ScripData\n"
            "N,C,2885,ITC_EQ\n"
            "B,C,500875,ITC_EQ\n"
            "N,D,9999,ITC_FUT\n"
        )
        master = parse_scrip_master(csv_text)
        self.assertEqual(resolve_scrip_code(master, "ITC"), 2885)

    @patch("providers.fivepaisa.requests.get")
    def test_historical_fetch_uses_get_and_bearer_token(self, mock_get):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "status": "success",
            "data": {"candles": [
                ["2026-11-10T09:15:00", 100, 105, 99, 103, 1200],
                ["2026-11-12T15:15:00", 103, 106, 102, 105, 1500],
                ["2026-11-13T09:15:00", 105, 107, 104, 106, 1600],
            ]},
        }
        mock_get.return_value = response
        frame = fetch_historical_candles(
            "test-access-token", 2885, "5m", "2026-11-10", "2026-11-12",
            client_code="TESTCLIENT",
        )
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame["timestamp"].max(), pd.Timestamp("2026-11-12 15:15:00"))
        args, kwargs = mock_get.call_args
        self.assertIn("/V2/historical/N/C/2885/5m", args[0])
        self.assertEqual(kwargs["params"], {"from": "2026-11-10", "end": "2026-11-13"})
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-access-token")

    def test_historical_candle_payload_normalizes_columns(self):
        payload = {
            "status": "success",
            "data": {"candles": [
                ["2026-11-10T09:15:00", 100, 105, 99, 103, 1200],
                ["2026-11-10T09:20:00", 103, 106, 102, 105, 1500],
            ]},
        }
        frame = parse_historical_candles(payload)
        self.assertEqual(
            list(frame.columns),
            ["timestamp", "provider_timestamp_raw", "open", "high", "low", "close", "volume"],
        )
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.iloc[0]["close"], 103)
        self.assertEqual(frame.iloc[0]["provider_timestamp_raw"], "2026-11-10T09:15:00")

    def test_historical_parser_preserves_duplicate_timestamps(self):
        payload = {"data": {"candles": [
            ["2026-11-10T09:15:00", 100, 105, 99, 103, 1200],
            ["2026-11-10T09:15:00", 100, 106, 98, 104, 1300],
        ]}}
        frame = parse_historical_candles(payload)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame["timestamp"].duplicated().sum(), 1)
        self.assertEqual(
            frame["provider_timestamp_raw"].tolist(),
            ["2026-11-10T09:15:00", "2026-11-10T09:15:00"],
        )

    def test_historical_parser_preserves_malformed_rows_for_audit(self):
        payload = {"data": {"candles": [
            ["2026-11-10T09:15:00", 100, 105, 99, 103, 1200],
            ["bad-timestamp", 100, "bad-high", 99, 103, 1200],
        ]}}
        frame = parse_historical_candles(payload)
        self.assertEqual(len(frame), 2)
        self.assertTrue(pd.isna(frame.iloc[1]["timestamp"]))
        self.assertTrue(pd.isna(frame.iloc[1]["high"]))

    @patch("providers.fivepaisa.requests.get")
    def test_historical_fetch_filters_calendar_dates_without_stripping_timezone(self, mock_get):
        response = Mock()
        response.ok = True
        response.json.return_value = {"data": {"candles": [
            ["2026-11-10T09:15:00+05:30", 100, 105, 99, 103, 1200],
            ["2026-11-12T15:15:00+05:30", 103, 106, 102, 105, 1500],
            ["2026-11-13T09:15:00+05:30", 105, 107, 104, 106, 1600],
        ]}}
        mock_get.return_value = response
        frame = fetch_historical_candles("token", 2885, "5m", "2026-11-10", "2026-11-12")
        self.assertEqual(len(frame), 2)
        self.assertIsNotNone(frame["timestamp"].dt.tz)
        self.assertEqual(frame.iloc[-1]["timestamp"].date().isoformat(), "2026-11-12")

    @patch("providers.fivepaisa.fetch_scrip_master")
    @patch("providers.fivepaisa.requests.post")
    def test_market_feed_token_only_rows_are_verified_by_master_not_position(self, mock_post, mock_master):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "head": {"status": "0", "statusDescription": "Success"},
            # Deliberately reversed relative to request order.
            "body": {"Status": 0, "Message": "Success", "Data": [
                {"Exch": "N", "ExchType": "C", "Token": 2885},
                {"Exch": "N", "ExchType": "C", "Token": 1333},
            ]},
        }
        mock_post.return_value = response
        mock_master.return_value = pd.DataFrame({
            "symbol_key": ["HDFCBANK", "RELIANCE"],
            "ScripCode": [1333, 2885],
        })
        codes = resolve_scrip_codes_via_market_feed(
            "test-token", "test-api-key", "CLIENT1", ["HDFCBANK", "RELIANCE"]
        )
        self.assertEqual(codes, {"HDFCBANK": 1333, "RELIANCE": 2885})
        mock_master.assert_called_once()
        args, kwargs = mock_post.call_args
        self.assertIn("/V1/MarketFeed", args[0])
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-token")
        self.assertEqual(kwargs["json"]["head"], {"key": "test-api-key"})
        self.assertEqual(kwargs["json"]["body"]["ClientCode"], "CLIENT1")
        self.assertEqual(kwargs["json"]["body"]["RefreshRate"], "H")
        self.assertEqual(kwargs["json"]["body"]["LastRequestTime"], "/Date(0)/")
        self.assertNotIn("COUNT", kwargs["json"]["body"])
        self.assertNotIn("ClientLoginType", kwargs["json"]["body"])
        request_data = kwargs["json"]["body"]["MarketFeedData"]
        self.assertEqual(request_data[0]["ScripData"], "HDFCBANK_EQ")
        self.assertEqual(request_data[0]["Exch"], "N")
        self.assertEqual(request_data[0]["ExchType"], "C")

    @patch("providers.fivepaisa.requests.post")
    def test_market_feed_symbol_rows_are_matched_by_symbol_not_order(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "head": {"status": "0"},
            "body": {"Status": 0, "Data": [
                {"Exch": "N", "ExchType": "C", "Symbol": "RELIANCE", "Token": 2885},
                {"Exch": "N", "ExchType": "C", "Symbol": "HDFCBANK", "Token": 1333},
            ]},
        }
        mock_post.return_value = response
        codes = resolve_scrip_codes_via_market_feed(
            "test-token", "key", "CLIENT1", ["HDFCBANK", "RELIANCE"]
        )
        self.assertEqual(codes, {"HDFCBANK": 1333, "RELIANCE": 2885})

    @patch("providers.fivepaisa.requests.post")
    def test_market_feed_rejects_unknown_symbol(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "head": {"status": "0"},
            "body": {"Status": 0, "Data": [
                {"Symbol": "UNKNOWN", "Token": 1234},
            ]},
        }
        mock_post.return_value = response
        with self.assertRaisesRegex(RuntimeError, "unexpected symbol"):
            resolve_scrip_codes_via_market_feed("test-token", "key", "CLIENT1", ["HDFCBANK"])

    @patch("providers.fivepaisa.fetch_scrip_master")
    @patch("providers.fivepaisa.requests.post")
    def test_market_feed_rejects_token_set_not_matching_master(self, mock_post, mock_master):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "head": {"status": "0"},
            "body": {"Status": 0, "Data": [{"Token": 9999}]},
        }
        mock_post.return_value = response
        mock_master.return_value = pd.DataFrame({"symbol_key": ["HDFCBANK"], "ScripCode": [1333]})
        with self.assertRaisesRegex(RuntimeError, "token set does not match"):
            resolve_scrip_codes_via_market_feed("test-token", "key", "CLIENT1", ["HDFCBANK"])

    @patch("providers.fivepaisa.fetch_scrip_master")
    @patch("providers.fivepaisa.requests.post")
    def test_market_feed_rejects_mixed_symbol_token_mismatch(self, mock_post, mock_master):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "head": {"status": "0"},
            "body": {"Status": 0, "Data": [
                {"Symbol": "HDFCBANK", "Token": 2885},
                {"Token": 1333},
            ]},
        }
        mock_post.return_value = response
        mock_master.return_value = pd.DataFrame({
            "symbol_key": ["HDFCBANK", "RELIANCE"],
            "ScripCode": [1333, 2885],
        })
        with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
            resolve_scrip_codes_via_market_feed(
                "test-token", "key", "CLIENT1", ["HDFCBANK", "RELIANCE"]
            )

    @patch("providers.fivepaisa.requests.post")
    def test_market_feed_rejects_duplicate_tokens(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "head": {"status": "0"},
            "body": {"Status": 0, "Data": [
                {"Symbol": "HDFCBANK", "Token": 1333},
                {"Symbol": "RELIANCE", "Token": 1333},
            ]},
        }
        mock_post.return_value = response
        with self.assertRaisesRegex(RuntimeError, "duplicate ScripCodes"):
            resolve_scrip_codes_via_market_feed("test-token", "key", "CLIENT1", ["HDFCBANK", "RELIANCE"])

    @patch("providers.fivepaisa.requests.post")
    def test_market_feed_rejects_missing_scrip_code(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"head": {"status": "0"}, "body": {"Status": 0, "Data": []}}
        mock_post.return_value = response
        with self.assertRaisesRegex(RuntimeError, "unexpected number of instruments"):
            resolve_scrip_codes_via_market_feed("test-token", "key", "CLIENT1", ["HDFCBANK"])

    @patch("providers.fivepaisa.requests.post")
    def test_market_feed_rejects_missing_scrip_code(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"head": {"status": "0"}, "body": {"Status": 0, "Data": []}}
        mock_post.return_value = response
        with self.assertRaisesRegex(RuntimeError, "unexpected number of instruments|did not return a valid NSE cash ScripCode"):
            resolve_scrip_codes_via_market_feed("test-token", "key", "CLIENT1", ["HDFCBANK"])

    @patch("providers.fivepaisa.requests.get")
    def test_scrip_master_download_accepts_gzip_csv(self, mock_get):
        import gzip
        response = Mock()
        response.ok = True
        response.content = gzip.compress(
            b"Exch,ExchType,ScripCode,ScripData\nN,C,1333,HDFCBANK_EQ\n"
        )
        response.headers = {"Content-Type": "application/gzip"}
        mock_get.return_value = response
        from providers.fivepaisa import fetch_scrip_master
        master = fetch_scrip_master()
        self.assertEqual(resolve_scrip_code(master, "HDFCBANK"), 1333)

    @patch("providers.fivepaisa.requests.get")
    def test_scrip_master_download_reports_http_status(self, mock_get):
        response = Mock()
        response.ok = False
        response.status_code = 503
        response.headers = {"Content-Type": "text/plain"}
        response.text = "Service unavailable"
        mock_get.return_value = response
        from providers.fivepaisa import fetch_scrip_master
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            fetch_scrip_master()

    @patch("providers.fivepaisa.requests.get")
    def test_scrip_master_uses_official_all_segments_dump_and_filters_nse_cash(self, mock_get):
        response = Mock()
        response.ok = True
        response.content = (
            b"Exch,ExchType,ScripCode,ScripData\n"
            b"N,C,1333,HDFCBANK_EQ\n"
            b"B,C,9999,HDFCBANK_EQ\n"
            b"N,D,8888,HDFCBANK_FUT\n"
        )
        response.headers = {"Content-Type": "text/csv"}
        mock_get.return_value = response
        from providers.fivepaisa import fetch_scrip_master, SCRIP_MASTER_URL
        master = fetch_scrip_master()
        self.assertTrue(SCRIP_MASTER_URL.endswith("/ScripMaster/segment/All"))
        self.assertEqual(mock_get.call_args.args[0], SCRIP_MASTER_URL)
        self.assertEqual(resolve_scrip_code(master, "HDFCBANK"), 1333)
        self.assertEqual(len(master), 1)

    def test_scrip_master_rejects_html_response(self):
        from providers.fivepaisa import _decode_scrip_master_response
        with self.assertRaisesRegex(RuntimeError, "HTML instead of CSV"):
            _decode_scrip_master_response(b"<html>maintenance</html>")

    def test_scrip_master_reports_changed_columns(self):
        with self.assertRaisesRegex(RuntimeError, "Received columns"):
            parse_scrip_master("unexpected,columns\na,b\n")


if __name__ == "__main__":
    unittest.main()
