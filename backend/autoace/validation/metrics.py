"""Leave-one-call-out metrics. Groups by filename/call to avoid leakage."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Callable

from autoace.schema import EmotionalTone, Prediction

logger = logging.getLogger("autoace.validation.metrics")

TONES = [t.value for t in EmotionalTone]


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def per_class_f1(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> dict[str, dict]:
    labels = labels or sorted(set(y_true) | set(y_pred))
    out: dict[str, dict] = {}
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        support = sum(t == lab for t in y_true)
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": support}
    return out


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> float:
    stats = per_class_f1(y_true, y_pred, labels)
    if not stats:
        return 0.0
    return sum(v["f1"] for v in stats.values()) / len(stats)


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> dict:
    labels = labels or TONES
    matrix = [[0 for _ in labels] for _ in labels]
    index = {l: i for i, l in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            matrix[index[t]][index[p]] += 1
    return {"labels": labels, "matrix": matrix}


def call_group_id(filename: str) -> str:
    """Keep clips from the same production call together."""
    stem = Path(filename).stem
    # call_001_a.wav and call_001_b.wav → call_001
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-1].isalpha() and len(parts[-1]) == 1:
        return "_".join(parts[:-1])
    return stem


def leave_one_call_out(
    labeled: list[tuple[str, Prediction, Prediction]],
) -> dict:
    """
    labeled: (filename, gold, pred) — preds already computed without training on gold.
    We still report LOO-style grouping: metrics excluding each call in turn,
    plus pooled metrics. No model is fit on production labels.
    """
    logger.info("loo_start n=%s", len(labeled))
    groups: dict[str, list[tuple[str, Prediction, Prediction]]] = defaultdict(list)
    for item in labeled:
        groups[call_group_id(item[0])].append(item)

    folds = []
    for held_out, items in groups.items():
        rest = [x for g, xs in groups.items() if g != held_out for x in xs]
        y_true = [x[1].emotional_tone.value for x in rest]
        y_pred = [x[2].emotional_tone.value for x in rest]
        ho_true = [x[1].emotional_tone.value for x in items]
        ho_pred = [x[2].emotional_tone.value for x in items]
        folds.append(
            {
                "held_out_call": held_out,
                "train_like_n": len(rest),
                "held_out_n": len(items),
                "held_out_true": ho_true,
                "held_out_pred": ho_pred,
                "held_out_accuracy": accuracy(ho_true, ho_pred),
                "rest_accuracy": accuracy(y_true, y_pred) if rest else None,
            }
        )
        logger.info("loo_fold held_out=%s acc=%.3f", held_out, folds[-1]["held_out_accuracy"])

    y_true_all = [x[1].emotional_tone.value for x in labeled]
    y_pred_all = [x[2].emotional_tone.value for x in labeled]
    observed = sorted({*y_true_all})
    report = {
        "n": len(labeled),
        "n_calls": len(groups),
        "groups": list(groups.keys()),
        "accuracy": accuracy(y_true_all, y_pred_all),
        "macro_f1": macro_f1(y_true_all, y_pred_all, TONES),
        "macro_f1_observed_classes": macro_f1(y_true_all, y_pred_all, observed),
        "per_class": per_class_f1(y_true_all, y_pred_all, TONES),
        "confusion_matrix": confusion_matrix(y_true_all, y_pred_all, TONES),
        "folds": folds,
        "leakage_notes": [
            "No classifier is trained on these production labels.",
            "Leave-one-call-out groups clips by call id so the same call is never split.",
            "Duplicate filenames would share a group.",
        ],
    }
    logger.info("loo_done accuracy=%.3f macro_f1=%.3f", report["accuracy"], report["macro_f1"])
    return report
