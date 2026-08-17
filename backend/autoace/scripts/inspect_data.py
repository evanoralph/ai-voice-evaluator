"""Inspect labeled production audio (no audio content in logs)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import soundfile as sf

from autoace.audio.preprocess import OGG_ALIASES, SUPPORTED_SUFFIXES
from autoace.batch.manifest import parse_manifest
from autoace.config import get_settings
from autoace.logging_setup import setup_logging

logger = logging.getLogger("autoace.scripts.inspect_data")


def inspect(root: Path) -> dict:
    setup_logging()
    logger.info("inspect_start root=%s", root)
    if not root.exists():
        report = {"ok": False, "reason": "directory missing", "root": str(root)}
        logger.warning("inspect_missing %s", report)
        return report
    files = [p for p in root.iterdir() if p.is_file()]
    csvs = [p for p in files if p.suffix.lower() == ".csv"]
    manifest = next((p for p in csvs if p.name.lower() == "labels.csv"), csvs[0] if csvs else None)
    audio_meta = []
    for p in files:
        if p.suffix.lower() in SUPPORTED_SUFFIXES:
            try:
                suffix = p.suffix.lower()
                info_kwargs = {}
                if suffix in {".oog", ".oga"}:
                    info_kwargs["format"] = "OGG"
                    logger.info("inspect_ogg_alias name=%s", p.name)
                info = sf.info(str(p), **info_kwargs)
                audio_meta.append(
                    {
                        "name": p.name,
                        "sr": info.samplerate,
                        "channels": info.channels,
                        "duration_s": round(info.duration, 3),
                        "format": info.format,
                    }
                )
                logger.info("inspect_audio name=%s sr=%s ch=%s dur=%.3f", p.name, info.samplerate, info.channels, info.duration)
            except Exception as exc:
                logger.warning("inspect_audio_failed name=%s err=%s", p.name, exc)
                audio_meta.append({"name": p.name, "error": str(exc)})
    labels = []
    if manifest:
        rows, malformed = parse_manifest(manifest.read_text(encoding="utf-8", errors="replace"))
        for r in rows:
            labels.append({"name": r.name, "has_label": bool(r.result_json.strip())})
        logger.info("inspect_labels rows=%s malformed=%s", len(rows), len(malformed))
    report = {
        "ok": True,
        "root": str(root),
        "n_files": len(files),
        "manifest": manifest.name if manifest else None,
        "audio": audio_meta,
        "labels": labels,
        "note": "Production audio is confidential; this report contains metadata only.",
    }
    return report


def main() -> None:
    settings = get_settings()
    labeled = inspect(settings.labeled_dir)
    demo = inspect(settings.demo_dir)
    print(json.dumps({"labeled": labeled, "demo": demo}, indent=2))


if __name__ == "__main__":
    main()
