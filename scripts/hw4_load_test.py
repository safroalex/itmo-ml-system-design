"""Замер HTTP-инференса на вымышленных карточках. Запускать с одного клиента."""

import argparse
import json
import math
import platform
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

PROFILES = (
    ("Изготовление мебели", "Производит столы и кресла на своей фабрике."),
    ("Ремонт грузовиков", "Ремонтирует грузовые автомобили и меняет коробки передач."),
    ("Выпечка хлеба", "Выпекает ржаной хлеб и булочки для местных магазинов."),
    ("Установка вентиляции", "Монтирует вентиляционные системы в производственных зданиях."),
    ("Грузоперевозки", "Доставляет сборные грузы собственными автомобилями."),
    ("Пошив спецодежды", "Шьёт рабочую одежду на заказ для промышленных предприятий."),
)
DETAILS = (
    "Работает с организациями по договору.",
    "Принимает заказы круглый год.",
    "Отдел продаж оформляет заявки по будням.",
    "Открыла второй филиал в прошлом году.",
    "Стоимость зависит от объёма заказа.",
    "Условия обслуживания указываются в договоре.",
)


def payload(number):
    rng = random.Random(42 + number)
    criterion = PROFILES[number % len(PROFILES)][0]
    companies = []
    for i in range(30):
        profile = rng.choice(PROFILES)[1]
        detail = " ".join(rng.sample(DETAILS, rng.randint(0, len(DETAILS))))
        companies.append(
            dict(
                company_id=f"{number}-{i}",
                name=f"Фирма {i}",
                description=f"{profile} {detail}".strip(),
            )
        )
    return dict(criteria=[criterion], companies=companies)


def submit(url, number, barrier):
    body = payload(number)
    req = Request(
        url + "/v1/relevance",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    barrier.wait()
    start = time.perf_counter()
    status, scored, retries = 0, 0, 0
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=70) as response:
            data = json.load(response)
            status = response.status
        results = data["results"]
        ids = [c["company_id"] for c in body["companies"]]
        if [r["company_id"] for r in results] != ids:
            raise ValueError("Lost, duplicated or reordered results")
        scored = sum(
            r["label"] in ("relevant", "irrelevant", "insufficient_data") and bool(r["reason"])
            for r in results
        )
        retries = sum(max((r["attempts"] or 0) - 1, 0) for r in results)
        if data["complete"] != (scored == 30):
            raise ValueError("Inconsistent batch status")
    except HTTPError as exc:
        status = exc.code
    except (URLError, TimeoutError, OSError):
        status = 0
    return dict(
        status=status, seconds=round(time.perf_counter() - start, 4), scored=scored, retries=retries
    )


def series(url, clients, rounds, start_index):
    runs = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        for i in range(rounds):
            barrier = Barrier(clients)
            calls = [
                pool.submit(submit, url, start_index + clients * i + j, barrier)
                for j in range(clients)
            ]
            runs.extend(call.result() for call in calls)
    elapsed = time.perf_counter() - start
    ok = sorted(r["seconds"] for r in runs if r["scored"] == 30)
    scored = sum(r["scored"] for r in runs)
    return dict(
        clients=clients,
        rounds=rounds,
        requests=len(runs),
        status_counts=dict(Counter(r["status"] for r in runs)),
        complete=len(ok),
        within_60s=sum(s <= 60 for s in ok),
        scored=scored,
        technical_errors=sum(30 - r["scored"] for r in runs if r["status"] == 200),
        retries=sum(r["retries"] for r in runs),
        elapsed_s=round(elapsed, 4),
        companies_per_s=round(scored / elapsed, 3),
        successful_latency_s={
            name: ok[math.ceil(p * len(ok)) - 1]
            for name, p in (("p50", 0.5), ("p95", 0.95), ("max", 1))
        }
        if ok
        else {},
        samples=runs,
    )


def ollama_durations(path, offset):
    pattern = re.compile(
        r'\|\s*\d{3}\s*\|\s*([\d.]+)(ns|µs|μs|us|ms|s)\s*\|[^|]*\| POST\s+"/api/chat"'
    )
    to_ms = {"ns": 1e-6, "µs": 1e-3, "μs": 1e-3, "us": 1e-3, "ms": 1, "s": 1000}
    histogram = Counter()
    with path.open("rb") as log:
        log.seek(offset)
        for line in log:
            match = pattern.search(line.decode("utf-8", errors="replace"))
            if match:
                upper_ms = math.ceil(float(match[1]) * to_ms[match[2]])
                histogram[upper_ms] += 1
    return dict(sorted(histogram.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18764")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--ollama-log", type=Path, help="Локальный access log выделенной для замера Ollama"
    )
    args = parser.parse_args()
    with build_opener(ProxyHandler({})).open(args.url + "/readyz", timeout=20) as response:
        model = json.load(response)
    warm = submit(args.url, 0, Barrier(1))
    if warm["scored"] != 30:
        raise RuntimeError(f"Warm-up failed: {warm}")
    report = dict(
        started_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        model=model,
        seed=42,
        batch_size=30,
        scenarios=[],
    )
    offset = 1
    for clients, rounds in [(1, 10), (2, 50), (4, 5)]:
        capture = args.ollama_log is not None and clients == 2
        start_byte = args.ollama_log.stat().st_size if capture else None
        result = series(args.url, clients, rounds, offset)
        if capture:
            histogram = ollama_durations(args.ollama_log, start_byte)
            if (
                result["complete"] == result["requests"]
                and sum(histogram.values()) != result["scored"] + result["retries"]
            ):
                raise ValueError(
                    "Ollama access log does not match the number of calls in the main series."
                )
            result["ollama_call_counts_by_upper_ms"] = histogram
        report["scenarios"].append(result)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(
            {
                k: v
                for k, v in result.items()
                if k not in {"samples", "ollama_call_counts_by_upper_ms"}
            },
            flush=True,
        )
        offset += clients * rounds


if __name__ == "__main__":
    main()
