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


LENGTHS = (
    28,
    44,
    57,
    75,
    96,
    114,
    132,
    145,
    163,
    183,
    197,
    211,
    227,
    233,
    233,
    270,
    308,
    361,
    450,
    524,
    632,
    743,
    855,
    946,
    1084,
    1205,
    1369,
    1500,
)
EXTRA = (
    "Собственный склад",
    "Доставка по России",
    "Оптовые заказы",
    "Гарантийное обслуживание",
    "Работа с юридическими лицами",
    "Онлайн-оплата",
    "Выезд к клиенту",
    "Филиал в Москве",
    "Есть каталог",
    "Опыт от пяти лет",
    "Приём срочных заказов",
)


def payload(number):
    rng = random.Random(42 + number)
    criterion = PROFILES[number % len(PROFILES)][0]
    extra = (0, 1, 2, 0, 3, 1, 0, 2, 1, 11)[number % 10]
    companies = []
    lengths = [0, 0, *LENGTHS]
    if number % 3 == 0:
        lengths[2] = 0
    for i, size in enumerate(lengths):
        text = rng.choice(PROFILES)[1]
        while len(text) < size:
            text += " " + " ".join(rng.sample(DETAILS, len(DETAILS)))
        companies.append(
            dict(
                company_id=f"{number}-{i}",
                name="" if i == 0 or (i == 1 and number % 2 == 0) else f"Фирма {i}",
                description=text[:size].rstrip().ljust(size, "."),
            )
        )
    rng.shuffle(companies)
    return dict(criteria=[criterion, *rng.sample(EXTRA, extra)], companies=companies)


def profile(start, count):
    batches = [payload(i) for i in range(start, start + count)]
    cards = [c for b in batches for c in b["companies"]]
    lengths = sorted(len(c["description"]) for c in cards if c["description"])
    return dict(
        criteria_counts=dict(sorted(Counter(len(b["criteria"]) for b in batches).items())),
        cards=len(cards),
        empty_descriptions=len(cards) - len(lengths),
        empty_cards=sum(not c["description"] and not c["name"] for c in cards),
        nonempty_chars={
            name: lengths[math.ceil(q * len(lengths)) - 1]
            for name, q in (("p50", 0.5), ("p95", 0.95), ("max", 1))
        },
    )


def submit(url, number, barrier):
    body = payload(number)
    req = Request(
        url + "/v1/relevance",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    barrier.wait()
    start = time.perf_counter()
    status, scored, retries, calls = 0, 0, 0, 0
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=70) as response:
            data = json.load(response)
            status = response.status
        results = data["results"]
        ids = [c["company_id"] for c in body["companies"]]
        if [r["company_id"] for r in results] != ids:
            raise ValueError("Lost, duplicated or reordered results")
        scored = sum(r["label"] in ("relevant", "irrelevant", "insufficient_data") for r in results)
        calls = sum(r["attempts"] or 0 for r in results)
        retries = sum(max((r["attempts"] or 0) - 1, 0) for r in results)
        if data["complete"] != (scored == 30):
            raise ValueError("Inconsistent batch status")
    except HTTPError as exc:
        status = exc.code
    except (URLError, TimeoutError, OSError):
        status = 0
    return dict(
        status=status,
        seconds=round(time.perf_counter() - start, 4),
        scored=scored,
        retries=retries,
        calls=calls,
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
    return summarize(runs, elapsed, clients, rounds, start_index)


def summarize(runs, elapsed, clients, rounds, start_index):
    ok = sorted(r["seconds"] for r in runs if r["status"] == 200 and r["scored"] == 30)
    scored = sum(r["scored"] for r in runs)
    return dict(
        clients=clients,
        rounds=rounds,
        requests=len(runs),
        status_counts=dict(Counter(r["status"] for r in runs)),
        complete=len(ok),
        within_60s=sum(s <= 60 for s in ok),
        slo_fraction=sum(s <= 60 for s in ok) / len(runs),
        calls=sum(r["calls"] for r in runs),
        profile=profile(start_index, len(runs)),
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
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Проверить выгрузку модели перед первым запросом на локальном стенде",
    )
    parser.add_argument(
        "--network", action="store_true", help="10 одиночных пакетов с отдельного клиента"
    )
    args = parser.parse_args()
    if args.cold:
        with build_opener(ProxyHandler({})).open(
            "http://127.0.0.1:11434/api/ps", timeout=8
        ) as response:
            if json.load(response)["models"]:
                raise RuntimeError("Start with an unloaded local model")
    with build_opener(ProxyHandler({})).open(args.url + "/readyz", timeout=20) as response:
        model = json.load(response)
    started = datetime.now(UTC).isoformat()
    warm = submit(args.url, 0, Barrier(1))
    if warm["scored"] != 30:
        raise RuntimeError(f"Warm-up failed: {warm}")
    report = dict(
        started_utc=started,
        first_batch=warm,
        cold_model=args.cold,
        separate_client=args.network,
        python=platform.python_version(),
        model=model,
        seed=42,
        batch_size=30,
        scenarios=[],
    )
    offset = 1
    for clients, rounds in [(1, 10)] if args.network else [(1, 10), (2, 50), (4, 5)]:
        capture = args.ollama_log is not None and clients == 2
        start_byte = args.ollama_log.stat().st_size if capture else None
        result = series(args.url, clients, rounds, offset)
        if capture:
            histogram = ollama_durations(args.ollama_log, start_byte)
            if (
                result["complete"] == result["requests"]
                and sum(histogram.values()) != result["calls"]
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
