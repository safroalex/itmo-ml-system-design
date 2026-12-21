import asyncio
import json
import sys
import time
import unittest
from http.client import IncompleteRead
from pathlib import Path
from threading import Event
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import inference_api as api


def batch(*ids):
    return dict(
        criteria=["Производство мебели"],
        companies=[dict(company_id=i, name="", description="") for i in ids],
    )


class InferenceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await self.enterAsyncContext(api.lifespan(api.app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test")
        )
        self.model_ids = self.enterContext(
            patch.object(api.llm, "model_ids", return_value={api.MODEL: api.DIGEST})
        )

    async def http(self, method, path, data=None):
        response = await self.client.request(method, path, json=data)
        return response.status_code, response.json()

    async def test_empty_and_scored_in_input_order(self):
        body = batch(" b ", "a")
        body["companies"][0].update(name="Фирма Б", description="info@example.org " + "д" * 1700)
        reply = {
            "message": {"content": json.dumps(dict(label="relevant", reason="Производит мебель."))}
        }
        with patch.object(api.llm, "request", return_value=reply) as request:
            status, out = await self.http("POST", "/v1/relevance", body)
        self.assertEqual(status, 200)
        self.assertTrue(out["complete"])
        self.assertEqual(
            [(r["company_id"], r["label"], r["truncated"], r["attempts"]) for r in out["results"]],
            [(" b ", "relevant", True, 1), ("a", "insufficient_data", False, 0)],
        )
        self.assertEqual(request.call_count, 1)
        company = json.loads(request.call_args.args[1]["messages"][1]["content"])["company"]
        self.assertEqual(len(company["description"]), 1500)
        self.assertTrue(company["description"].startswith("<email>"))
        self.assertNotIn("company_id", company)

    async def test_invalid_payloads(self):
        for data in (
            batch(),
            batch("a", "a"),
            batch("   "),
            batch(*map(str, range(31))),
            dict(batch("a"), criteria=[" "]),
            dict(batch("a"), criteria=["😊"]),
            dict(batch("a"), contacts=["private-value"]),
        ):
            with self.subTest(data=data.get("criteria")):
                status, out = await self.http("POST", "/v1/relevance", data)
                self.assertEqual(status, 422)
                self.assertNotIn("private-value", json.dumps(out))

    async def test_partial_failure_preserves_other_rows(self):
        body = batch("first", "second")
        body["companies"][0]["name"] = "Фирма"
        for failure in (TimeoutError(), IncompleteRead(b""), []):
            with self.subTest(failure=str(failure)):
                with patch.object(api.llm, "request", side_effect=[failure, failure]) as request:
                    status, out = await self.http("POST", "/v1/relevance", body)
                self.assertEqual((status, out["complete"], request.call_count), (200, False, 2))
                self.assertEqual(
                    [r["label"] for r in out["results"]], ["technical_error", "insufficient_data"]
                )

    async def test_deadline_releases_client_with_unfinished_work(self):
        finished = Event()
        body = batch("1", "2", "3", "4", "5", "empty")
        for company in body["companies"][:5]:
            company["name"] = "Фирма"

        def delayed(*args):
            finished.wait(2)
            return dict(label="irrelevant", reason="Другой профиль.", attempts=1)

        try:
            with (
                patch.object(api.llm, "classify", side_effect=delayed),
                patch.object(api, "BATCH_SECONDS", 0.05),
            ):
                start = time.monotonic()
                status, out = await self.http("POST", "/v1/relevance", body)
                self.assertLess(time.monotonic() - start, 1)
        finally:
            finished.set()
        self.assertEqual(
            (status, out["complete"], out["results"][0]["error"]), (200, False, "batch_timeout")
        )

        self.assertEqual([r["error"] for r in out["results"][:5]], ["batch_timeout"] * 5)
        empty = out["results"][5]
        self.assertEqual(
            (empty["company_id"], empty["label"], empty["attempts"]),
            ("empty", "insufficient_data", 0),
        )

    async def test_liveness_readiness_and_recovery(self):
        self.model_ids.side_effect = IncompleteRead(b"")
        self.assertEqual((await self.http("GET", "/healthz"))[0], 200)
        self.assertEqual((await self.http("GET", "/readyz"))[0], 503)
        self.assertEqual((await self.http("POST", "/v1/relevance", batch("a")))[0], 503)
        self.model_ids.side_effect = None
        self.model_ids.return_value = {api.MODEL: "changed"}
        self.assertEqual((await self.http("GET", "/readyz"))[0], 503)
        self.model_ids.return_value = {api.MODEL: api.DIGEST}
        self.assertEqual((await self.http("GET", "/readyz"))[0], 200)
        self.assertEqual((await self.http("POST", "/v1/relevance", batch("a")))[0], 200)

    async def test_two_active_batches_third_gets_busy(self):
        body = batch("nonempty")
        body["companies"][0]["name"] = "Фирма"
        first, second, release = Event(), Event(), Event()

        def delayed(*args):
            if first.is_set():
                second.set()
            first.set()
            release.wait(3)
            return dict(label="relevant", reason="Производство.", attempts=1)

        with patch.object(api.llm, "classify", side_effect=delayed):
            one = asyncio.create_task(self.http("POST", "/v1/relevance", body))
            try:
                self.assertTrue(await asyncio.to_thread(first.wait, 1))
                two = asyncio.create_task(self.http("POST", "/v1/relevance", body))
                self.assertTrue(await asyncio.to_thread(second.wait, 1))
                self.assertEqual((await self.http("POST", "/v1/relevance", body))[0], 429)
            finally:
                release.set()
            self.assertEqual([item[0] for item in await asyncio.gather(one, two)], [200, 200])

    async def test_timeout_blocks_retries_until_workers_exit(self):
        body = batch(*map(str, range(30)))
        for company in body["companies"]:
            company["name"] = "Фирма"
        release = Event()

        def slow(*args):
            release.wait(5)
            return dict(label="relevant", reason="Не проверено", attempts=1)

        with patch.object(api.llm, "classify", side_effect=slow) as classify:
            try:
                with patch.object(api, "BATCH_SECONDS", 0.15):
                    status, out = await self.http("POST", "/v1/relevance", body)
                self.assertEqual((status, out["complete"]), (200, False))
                self.assertEqual(classify.call_count, 5)
                for _ in range(3):
                    retry = await self.client.post("/v1/relevance", json=body)
                    self.assertEqual(retry.status_code, 429)
                    self.assertEqual(retry.headers["retry-after"], "1")
                self.assertEqual(self.model_ids.call_count, 1)
            finally:
                release.set()
            for _ in range(100):
                if not api.app.state.slots.draining:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(classify.call_count, 5)
            status, out = await self.http("POST", "/v1/relevance", body)
            self.assertEqual((status, out["complete"]), (200, True))
            self.assertEqual(classify.call_count, 35)
            self.assertTrue(
                all(not r["reason_verified"] and not r["reason"] for r in out["results"])
            )
