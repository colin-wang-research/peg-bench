"""Conservation, calendar boundaries, streaming and failed-run isolation."""

import csv
from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_replay import Decision, Mapping, MarketStep, replay
from recorded_replay import DAY_NS, DailyRecorder, RunSpec, record_session


def session():
    start = DAY_NS - 10**9
    prices = [100, 101, 103, 102]
    return [MarketStep(Decision("asset", start+i*10**9, start+i*10**9, prices[i], p),
                       start+(i+1)*10**9, prices[i+1]) for i, p in enumerate([1, 1, -1])]


class RecordedReplayTests(unittest.TestCase):
    def test_events_and_days_conserve_pnl_including_terminal_fees(self):
        events, days = [], []
        sink = DailyRecorder(days.append, events.append)
        state = replay(session(), fee_bps=100, on_event=sink)
        sink.finish()
        self.assertEqual([d["date"] for d in days], ["1970-01-01", "1970-01-02"])
        self.assertEqual([d["terminal_closes"] for d in days], [0, 1])
        self.assertEqual([d["position_end"] for d in days], [1, 0])
        self.assertEqual(events[-1].kind, "terminal_close")
        self.assertEqual(events[-1].elapsed_ns, 0)
        self.assertAlmostEqual(state.equity, -0.08)
        for name in ("gross_pnl", "fees", "traded_notional", "turnover_units", "nonzero_trades", "elapsed_ns", "active_ns"):
            self.assertAlmostEqual(sum(d[name] for d in days), getattr(state, name))
            self.assertAlmostEqual(sum(getattr(e, name) for e in events), getattr(state, name))
        self.assertAlmostEqual(sum(d["net_pnl"] for d in days), state.equity)
        self.assertAlmostEqual(sum(e.net_pnl for e in events), state.equity)
        self.assertAlmostEqual(days[-1]["terminal_fees"], 1.02)

    def test_full_and_chunked_records_match_for_all_four_mappings(self):
        for family in ("sign", "threshold", "smoothing", "combined"):
            with self.subTest(family=family):
                mapping = Mapping(family=family, rho=.6, threshold=.1)
                days, events, chunk_days, chunk_events = [], [], [], []
                a = DailyRecorder(days.append, events.append)
                b = DailyRecorder(chunk_days.append, chunk_events.append)
                full = replay(session(), mapping=mapping, on_event=a)
                state = replay(session()[:1], mapping=mapping, on_event=b, close=False)
                state = replay(session()[1:], mapping=mapping, on_event=b, state=state)
                self.assertEqual(asdict(full), asdict(state))
                self.assertEqual(days, chunk_days)
                self.assertEqual(events, chunk_events)

    def test_terminal_fee_at_midnight_is_on_last_interval_date(self):
        days = []
        sink = DailyRecorder(days.append)
        replay(session()[:1], on_event=sink)
        self.assertEqual(len(days), 1)
        self.assertEqual(days[0]["date"], "1970-01-01")
        self.assertEqual(days[0]["end_timestamp_ns"], DAY_NS)
        self.assertEqual(days[0]["terminal_closes"], 1)

    def test_straddling_midnight_requires_observed_mark_and_does_not_publish(self):
        bad = [MarketStep(Decision("asset", DAY_NS-1, DAY_NS-1, 100, 1), DAY_NS+1, 101)]
        with TemporaryDirectory() as temp:
            destination = Path(temp) / "bad"
            with self.assertRaisesRegex(ValueError, "straddles"):
                record_session(bad, destination, RunSpec("A", "A", "h20", "one"))
            self.assertFalse(destination.exists())

    def test_file_outputs_preserve_existing_experiment_and_path_hashes(self):
        with TemporaryDirectory() as temp:
            a, b = Path(temp)/"a", Path(temp)/"b"
            record_session(session(), a, RunSpec("A", "A", "h20", "one"))
            record_session(session(), b, RunSpec("B", "B", "h20", "one"), mapping=Mapping("smoothing"))
            def read_days(root):
                with (root/"daily.csv").open() as f:
                    return list(csv.DictReader(f))
            da, db = read_days(a), read_days(b)
            self.assertEqual([d["market_sha256"] for d in da], [d["market_sha256"] for d in db])
            self.assertNotEqual([d["net_pnl"] for d in da], [d["net_pnl"] for d in db])
            with self.assertRaises(FileExistsError):
                record_session(session(), a, RunSpec("A", "A", "h20", "one"))

    def test_recorder_requires_explicit_close(self):
        sink = DailyRecorder(lambda _: None)
        replay(session(), on_event=sink, close=False)
        with self.assertRaisesRegex(ValueError, "closed"):
            sink.finish()


if __name__ == "__main__":
    unittest.main()
