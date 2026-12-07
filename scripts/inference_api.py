"""Пакетная оценка компаний через локальную Ollama."""

import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import asynccontextmanager
from threading import BoundedSemaphore
from typing import Annotated

import hw3_llm as llm
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from hw3_data import clean
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

MODEL = "qwen2.5:1.5b"
DIGEST = "65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b"
BATCH_SECONDS = 60
Identifier = Annotated[str, StringConstraints(pattern=r"\S", min_length=1, max_length=128)]
Criterion = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class Company(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    company_id: Identifier
    name: str = Field(max_length=512)
    description: str = Field(max_length=8192)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    criteria: list[Criterion] = Field(min_length=1, max_length=12)
    companies: list[Company] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({c.company_id for c in self.companies}) != len(self.companies):
            raise ValueError("company_id must be unique within a batch")
        return self


def check_model():
    try:
        digest = llm.model_ids([MODEL])[MODEL]
    except llm.OLLAMA_ERRORS as exc:
        raise HTTPException(503, "model_unavailable") from exc
    if digest != DIGEST:
        raise HTTPException(503, "model_digest_mismatch")


@asynccontextmanager
async def lifespan(app):
    app.state.prompt = llm.PROMPT.read_text(encoding="utf-8")
    app.state.examples = json.loads(
        llm.PROMPT.with_name("relevance-examples.json").read_text(encoding="utf-8")
    )
    app.state.slots = BoundedSemaphore(2)
    with ThreadPoolExecutor(max_workers=5) as pool:
        app.state.pool = pool
        yield


app = FastAPI(title="DealRocket Relevance", version="1", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    errors = [{"field": e["loc"], "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/readyz")
def ready():
    check_model()
    return {"model": MODEL, "digest": DIGEST}


def score_batch(batch, state, deadline):
    criteria = [clean(term) for term in batch.criteria]
    if not all(criteria):
        raise HTTPException(422, "empty_criterion_after_cleaning")
    futures = {}
    results = []
    for company in batch.companies:
        description = clean(company.description)
        result = dict(company_id=company.company_id, truncated=len(description) > 1500)
        results.append(result)
        row = dict(
            id=company.company_id,
            criteria=criteria,
            name=clean(company.name),
            description=description[:1500],
        )
        if not row["name"] and not row["description"]:
            result.update(llm.EMPTY_CARD)
            continue
        future = state.pool.submit(llm.classify, MODEL, state.prompt, state.examples, row, deadline)
        futures[future] = result

    done, pending = wait(futures, timeout=max(0, deadline - time.monotonic()))
    for future in pending:
        future.cancel()
        futures[future].update(
            label="technical_error", reason="", error="batch_timeout", attempts=None
        )
    for future in done:
        raw = future.result()
        futures[future].update(
            (k, raw[k]) for k in ("label", "reason", "attempts", "error") if k in raw
        )
    complete = all(r["label"] != "technical_error" for r in results)
    return dict(model=MODEL, complete=complete, results=results)


@app.post("/v1/relevance")
def relevance(batch: Batch):
    start = time.monotonic()
    state = app.state
    if not state.slots.acquire(blocking=False):
        raise HTTPException(429, "busy", headers={"Retry-After": "1"})
    try:
        check_model()
        return score_batch(batch, state, start + BATCH_SECONDS)
    finally:
        state.slots.release()
