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
