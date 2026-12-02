"""Нагрузочная проверка выбранной модели на 100 пакетах по 30 карточек."""

import argparse
import random
from itertools import islice
from pathlib import Path

import hw3_llm as llm
from hw3_data import SEED, json_rows
from hw3_experiment import fresh, meta, read, resource_budget, save, sha


def shuffled_passes(rows):
    rng = random.Random(SEED)
    while True:
        batch = list(rows)
        rng.shuffle(batch)
        yield from batch


def measure(run, output):
    ref = read(run / "test-run" / "report.json")
    spec = read(run / "llm" / "report.json")
    dev_path = run / "dev.jsonl"
    test_path = run / "test.jsonl"
    model = ref["model"]
    if (
        any(ref[k] != v for k, v in meta(dev_path).items())
        or sha(test_path) != ref["test_sha256"]
        or sha(llm.PROMPT) != ref["prompt"]
        or llm.model_ids([model])[model] != ref["model_digest"]
        or model != spec["selected"]
    ):
        raise ValueError("Model, prompt, environment or evaluation data differ from the test run.")
    dev, rows = json_rows(dev_path), json_rows(test_path)
    if not rows:
        raise ValueError("Empty test set.")
    rate = spec["rub_hour"]
    sample = list(islice(shuffled_passes(rows), 3000))
    resource_budget([sample], rate, 1000)

    def calculate(out):
        llm.request("generate", dict(model=model, prompt="", stream=False), timeout=90)
        predictions, batches = llm.run(model, dev, sample, rate)
        if len(predictions) != 3000 or len(batches) != 100:
            raise ValueError("Incomplete load series.")
        save(
            out / "report.json",
            dict(
                model=model,
                digest=ref["model_digest"],
                prompt=ref["prompt"],
                test_sha256=ref["test_sha256"],
                seed=SEED,
                rows=len(sample),
                unique_rows=len({r["id"] for r in sample}),
                rub_hour=rate,
                retries=sum(max(p["attempts"] - 1, 0) for p in predictions),
                technical_errors=sum(p["label"] == "technical_error" for p in predictions),
                within_60s=sum(b["complete"] and b["seconds"] <= 60 for b in batches),
                resources=llm.resources(batches),
                batches=batches,
            ),
        )

    fresh(output, calculate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measure(args.run, args.out)
