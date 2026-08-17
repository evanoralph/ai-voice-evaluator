"""Evaluate an approach on labeled or demo data with leave-one-call-out metrics."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from autoace.audio.preprocess import SUPPORTED_SUFFIXES
from autoace.batch.manifest import parse_manifest
from autoace.classifiers import foundation as foundation_module
from autoace.config import get_settings
from autoace.logging_setup import setup_logging
from autoace.pipeline import Approach, analyze_file
from autoace.schema import parse_label_json
from autoace.validation.metrics import leave_one_call_out

logger = logging.getLogger("autoace.scripts.evaluate")


def evaluate(data_dir: Path, approach: Approach) -> dict:
    setup_logging()
    logger.info("evaluate_start dir=%s approach=%s", data_dir, approach.value)
    foundation_models_active = None
    if approach in (Approach.FOUNDATION, Approach.HYBRID):
        foundation_models_active = {
            "ser": foundation_module._try_load_ser() is not None,
            "yamnet": foundation_module._try_yamnet() is not None,
        }
        logger.warning("foundation_models_active=%s", foundation_models_active)
    csvs = list(data_dir.glob("*.csv"))
    manifest = next((p for p in csvs if p.name.lower() == "labels.csv"), csvs[0] if csvs else None)
    if not manifest:
        raise FileNotFoundError(f"no CSV manifest in {data_dir}")
    rows, _ = parse_manifest(manifest.read_text(encoding="utf-8"))
    labeled = []
    latency = []
    for row in rows:
        path = data_dir / row.name
        if not path.exists():
            logger.warning("skip_missing %s", row.name)
            continue
        gold = parse_label_json(row.result_json)
        t0 = time.perf_counter()
        pred, meta = analyze_file(path, approach=approach)
        latency.append(meta)
        if gold is None:
            logger.info("no_gold name=%s pred_tone=%s", row.name, pred.emotional_tone.value)
            continue
        labeled.append((row.name, gold, pred))
        logger.info("eval_item name=%s gold=%s pred=%s", row.name, gold.emotional_tone.value, pred.emotional_tone.value)
    report = leave_one_call_out(labeled) if labeled else {"n": 0, "note": "no gold labels"}
    report["approach"] = approach.value
    report["foundation_models_active"] = foundation_models_active
    report["latency"] = latency
    if latency:
        report["avg_elapsed_s"] = sum(m["elapsed_s"] for m in latency) / len(latency)
        report["avg_rtf"] = sum(m["rtf"] for m in latency) / len(latency)
        mins = sum(m["duration_s"] for m in latency) / 60.0
        report["audio_minutes"] = mins
        report["seconds_per_audio_minute"] = (sum(m["elapsed_s"] for m in latency) / mins) if mins else None
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="")
    parser.add_argument("--approach", default="hybrid", choices=[a.value for a in Approach])
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    settings = get_settings()
    if args.data:
        data = Path(args.data)
    else:
        labeled_audio = [
            p
            for p in settings.labeled_dir.glob("*")
            if p.suffix.lower() in SUPPORTED_SUFFIXES
        ]
        data = settings.labeled_dir if labeled_audio else settings.demo_dir
        logger.info("evaluate_data_dir=%s labeled_audio=%s", data, len(labeled_audio))
    report = evaluate(data, Approach(args.approach))
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        logger.info("wrote_report %s", args.out)


if __name__ == "__main__":
    main()
