import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from hw4_load_test import ollama_durations


class LoadLogTest(unittest.TestCase):
    def test_only_chat_calls_after_start_of_series(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "ollama.log"
            log.write_text('[GIN] date | 200 | 900ms | 127.0.0.1 | POST "/api/chat"\n')
            offset = log.stat().st_size
            with log.open("a", encoding="utf-8") as stream:
                stream.write(
                    '[GIN] date | 200 | 140µs | 127.0.0.1 | POST "/api/chat"\n'
                    '[GIN] date | 200 | 6.22ms | 127.0.0.1 | POST "/api/chat"\n'
                    '[GIN] date | 200 | 6.9ms | 127.0.0.1 | POST "/api/chat"\n'
                    '[GIN] date | 200 | 1.5s | 127.0.0.1 | POST "/api/chat"\n'
                    '[GIN] date | 200 | 1ms | 127.0.0.1 | POST "/api/show"\n'
                )
            self.assertEqual(ollama_durations(log, offset), {1: 1, 7: 2, 1500: 1})


class SloTest(unittest.TestCase):
    def test_denominator_includes_busy_partial_slow_and_unavailable(self):
        from hw4_load_test import summarize

        runs = [
            dict(status=status, scored=scored, seconds=elapsed, retries=0, calls=0)
            for status, scored, elapsed in [
                (200, 30, 60),
                (200, 30, 60.01),
                (200, 29, 1),
                (429, 0, 0.1),
                (0, 0, 70),
            ]
        ]
        report = summarize(runs, 71, 5, 1, 1)
        self.assertEqual(report["slo_fraction"], 0.2)
        self.assertEqual(report["successful_latency_s"]["p95"], 60.01)
        self.assertEqual(report["technical_errors"], 1)
        self.assertEqual(summarize(runs[-2:], 70, 2, 1, 1)["successful_latency_s"], {})

    def test_payload_covers_eda_and_boundary_cases(self):
        from hw4_load_test import payload, profile

        self.assertEqual(payload(42), payload(42))
        stats = profile(1, 130)
        self.assertEqual(stats["nonempty_chars"], {"p50": 233, "p95": 1369, "max": 1500})
        self.assertEqual((stats["empty_descriptions"], stats["empty_cards"]), (303, 195))
        self.assertEqual(set(stats["criteria_counts"]), {1, 2, 3, 4, 12})
