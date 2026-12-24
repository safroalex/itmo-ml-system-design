"""Коэффициенты бейзлайна и разбор сохранённых прогнозов ДЗ №3."""

import argparse
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from hw3_baseline import predictions as baseline_predictions
from hw3_baseline import scores
from hw3_data import csv_rows, index, json_rows
from hw3_experiment import read, save, sha
from query_roles import ROLE


def coefficients(vectorizer, classifier):
    names = [
        (vector.analyzer, token)
        for vector in vectorizer.vectors
        for token in vector.get_feature_names_out()
    ]
    n = len(names)
    scalars = ["cosine", "log_description_length", "matching_criteria", "matching_share"]
    if not n:
        scalars.remove("cosine")
    if classifier.coef_.shape[1] != 2 * n + len(scalars):
        raise ValueError("Feature names do not match the fitted model.")
    result = {}
    for label, weights in zip(classifier.classes_, classifier.coef_, strict=True):
        top = []
        for k in np.argsort(-np.abs(weights[: 2 * n]), kind="stable")[:3]:
            analyzer, token = names[k % n]
            top.append(
                dict(
                    block="product" if k < n else "absolute_difference",
                    analyzer=analyzer,
                    ngram=token,
                    weight=float(weights[k]),
                )
            )
        result[label] = dict(
            scalars=dict(zip(scalars, weights[2 * n :].tolist(), strict=True)), top_ngrams=top
        )
    return result


def error_counts(rows, predictions):
    return dict(
        n=len(rows),
        queries=len({r["query"] for r in rows}),
        baseline_errors=sum(r["label"] != predictions[r["id"]]["baseline"] for r in rows),
        llm_errors=sum(r["label"] != predictions[r["id"]]["label"] for r in rows),
    )


def analyze(run, queries):
    dev_file, test_file = run / "dev.jsonl", run / "test.jsonl"
    test_report = read(run / "test-run/report.json")
    baseline = read(run / "baseline/report.json")
    llm = read(run / "llm/report.json")
    if not all(s["dev_sha256"] == sha(dev_file) for s in (test_report, baseline, llm)) or (
        test_report["test_sha256"] != sha(test_file) or llm["selected"] != test_report["model"]
    ):
        raise ValueError("Inconsistent experiment artifacts.")
    dev, test = json_rows(dev_file), json_rows(test_file)
    queries = index(csv_rows(queries), "query_id")
    test_ids = set(index(test, "id"))
    predictions = index(json_rows(run / "test-run/predictions.jsonl"), "id")
    if set(predictions) != test_ids:
        raise ValueError("Wrong test predictions.")
    vec, clf, _ = joblib.load(run / "baseline/baseline.joblib")
    stored = [predictions[r["id"]]["baseline"] for r in test]
    if baseline_predictions(clf, vec.transform(test), test) != stored:
        raise ValueError("Saved classifier does not reproduce the test predictions.")
    baseline_oof = index(json_rows(run / "baseline/oof.jsonl"), "id")
    if set(baseline_oof) != set(index(dev, "id")):
        raise ValueError("Wrong baseline development predictions.")
    cv = []
    for fold in range(5):
        valid = [r for r in dev if r["fold"] == fold]
        truth = [r["label"] for r in valid]
        f1 = {
            "baseline": scores(truth, [baseline_oof[r["id"]]["prediction"] for r in valid])[
                "macro_f1"
            ]
        }
        for i, name in enumerate(llm["order"]):
            outputs = index(read(run / "llm" / f"model-{i}-fold-{fold}.json")["answers"], "id")
            if set(outputs) != {r["id"] for r in valid}:
                raise ValueError("Wrong validation fold.")
            f1[name] = scores(truth, [outputs[r["id"]]["label"] for r in valid])["macro_f1"]
        cv.append(
            dict(fold=fold + 1, n=len(valid), groups=len({r["group"] for r in valid}), macro_f1=f1)
        )
    by_query, by_group = defaultdict(list), defaultdict(list)
    for row in test:
        by_query[row["query"]].append(row)
        by_group[row["group"]].append(row)
    role_ids = {q for q in by_query if ROLE.search(queries[q]["query_text"])}
    completely_off = {
        q for q, rows in by_query.items() if all(r["label"] == "irrelevant" for r in rows)
    }
    no_confirmed_hit = sum(
        all(r["label"] != "relevant" for r in rows) for rows in by_query.values()
    )
    slices = {
        "empty_description": [r for r in test if not r["description"]],
        "short_description_1_to_49": [r for r in test if 0 < len(r["description"]) < 50],
        "description_50_or_more": [r for r in test if len(r["description"]) >= 50],
        "query_with_role_marker": [r for r in test if r["query"] in role_ids],
        "query_without_role_marker": [r for r in test if r["query"] not in role_ids],
        "all_results_irrelevant": [r for r in test if r["query"] in completely_off],
    }
    return dict(
        coefficients=coefficients(vec, clf),
        development_folds=cv,
        test_slices={name: error_counts(rows, predictions) for name, rows in slices.items()},
        test_groups=[error_counts(by_group[group], predictions) for group in sorted(by_group)],
        queries_without_relevant=no_confirmed_hit,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, analyze(args.run, args.queries))
