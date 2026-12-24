import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hw4_quality as quality


class QualityTest(unittest.TestCase):
    def test_request_boundaries_and_no_targets_in_payload(self):
        rows = [
            dict(
                id=str(i),
                query=i % 2,
                criteria=["Мебель"],
                name="Фирма",
                description="",
                label="relevant",
            )
            for i in range(3)
        ]

        def respond(path, body):
            self.assertEqual(path, "/v1/relevance")
            self.assertEqual(set(body), {"criteria", "companies"})
            for c in body["companies"]:
                self.assertEqual(set(c), {"company_id", "name", "description"})
            return dict(
                results=[
                    dict(
                        company_id=c["company_id"],
                        label="irrelevant",
                        reason="",
                        reason_verified=False,
                    )
                    for c in body["companies"]
                ]
            )

        with patch.object(quality, "api", side_effect=respond) as service:
            pred = quality.evaluate(rows)
        self.assertEqual(pred, {"0": "irrelevant", "1": "irrelevant", "2": "irrelevant"})
        self.assertEqual(service.call_count, 2)

    def test_rejects_mismatched_response(self):
        row = dict(id="a", query=1, criteria=["Мебель"], name="Фирма", description="")
        unexpected = dict(results=[dict(company_id="other", label="irrelevant")])
        with patch.object(quality, "api", return_value=unexpected), self.assertRaises(ValueError):
            quality.evaluate([row])
