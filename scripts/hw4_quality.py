"""Проверка локального HTTP-сервиса на зафиксированных парах ДЗ №3."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from hw3_baseline import paired_ci, scores
from hw3_data import LABELS, index, json_rows
from hw3_experiment import read, save, sha
from hw3_llm import PROMPT

URL = "http://127.0.0.1:18764"


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def api(path, body=None):
    req = Request(
        URL + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({}), LocalOnly()).open(req, timeout=70) as response:
        return json.load(response)


def evaluate(rows):
    by_query = defaultdict(list)
    for row in rows:
        by_query[row["query"]].append(row)

    predictions = {}
    for batch in by_query.values():
        criteria = batch[0]["criteria"]
        if any(r["criteria"] != criteria for r in batch):
            raise ValueError("Inconsistent criteria for one request")
        companies = [
            dict(company_id=str(i), name=row["name"], description=row["description"])
            for i, row in enumerate(batch)
        ]
        response = api("/v1/relevance", dict(criteria=criteria, companies=companies))
        for row, company, result in zip(batch, companies, response["results"], strict=True):
            if company["company_id"] != result["company_id"] or result["label"] not in (
                *LABELS,
                "technical_error",
            ):
                raise ValueError("Unexpected response from service")
            if result["reason"] and not result["reason_verified"]:
                raise ValueError("Unverified explanation in response")
            predictions[row["id"]] = result["label"]
    return predictions


def metrics(rows, original, public):
    truth = [r["label"] for r in rows]
    prev = [original[r["id"]]["label"] for r in rows]
    now = [public[r["id"]] for r in rows]
    return dict(
        queries=len({r["query"] for r in rows}),
        groups=len({r["group"] for r in rows}),
        changed=sum(a != b for a, b in zip(prev, now, strict=True)),
        original=scores(truth, prev),
        public=scores(truth, now),
        public_minus_original_ci95=paired_ci(rows, prev, now)["llm_minus_baseline"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    test = args.run / "test.jsonl"
    stored = read(args.run / "test-run/report.json")
    original = index(json_rows(args.run / "test-run/predictions.jsonl"), "id")
    rows = json_rows(test)
    if sha(test) != stored["test_sha256"] or set(index(rows, "id")) != set(original):
        raise ValueError("Test set mismatch")
    model = api("/readyz")
    if (
        model["model"] != stored["model"]
        or model["digest"] != stored["model_digest"]
        or sha(PROMPT) != stored["prompt"]
    ):
        raise ValueError("Model tag, digest or prompt mismatch")
    before = scores([r["label"] for r in rows], [original[r["id"]]["label"] for r in rows])
    if before["matrix"] != stored["llm"]["matrix"]:
        raise ValueError("Archived predictions do not match test metrics")
    public = evaluate(rows)
    groups = Counter(r["group"] for r in rows)
    small = [r for r in rows if 4 * groups[r["group"]] <= len(rows)]
    save(
        args.out,
        dict(
            test_sha256=sha(test),
            prompt_sha256=sha(PROMPT),
            examples_sha256=sha(PROMPT.with_name("relevance-examples.json")),
            model=model,
            all=metrics(rows, original, public),
            without_large_group=metrics(small, original, public),
        ),
    )


if __name__ == "__main__":
    main()
