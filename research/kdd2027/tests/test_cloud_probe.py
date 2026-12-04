"""Offline parsing checks; tests never require a network download."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe_google2011 import inspect_usage


class CloudProbeTests(unittest.TestCase):
    def test_partial_last_row_is_not_promoted_to_observation(self):
        names = ["start time", "end time", "job ID", "task index", "machine ID", "CPU rate"] + [f"f{i}" for i in range(14)]
        line = ",".join(["600000000", "900000000", "job", "0", "machine", "0.01"] + [""]*14)
        rows, summary = inspect_usage(line + "\n" + line[:20], names, 10)
        self.assertEqual(len(rows), 1)
        self.assertEqual(summary["min_start_us"], 600_000_000)
        self.assertEqual(summary["max_end_us"], 900_000_000)

    def test_bad_cpu_rate_or_interval_or_field_count_rejected(self):
        names = ["start time", "end time", "job ID", "task index", "machine ID", "CPU rate"] + [f"f{i}" for i in range(14)]
        for fields in (["1", "2", "j", "0", "m", "nan"] + [""]*14,
                       ["2", "1", "j", "0", "m", ".1"] + [""]*14,
                       ["1", "2"]):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                inspect_usage(",".join(fields) + "\n", names, 10)


if __name__ == "__main__":
    unittest.main()
