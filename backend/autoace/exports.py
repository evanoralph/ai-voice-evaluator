"""CSV / JSON export of batch results. Original filename is preserved."""

from __future__ import annotations

import csv
import io
import json
import logging

logger = logging.getLogger("autoace.exports")


def export_json(rows: list[dict]) -> str:
    logger.info("export_json count=%s", len(rows))
    return json.dumps(rows, indent=2)


def export_csv(rows: list[dict]) -> str:
    logger.info("export_csv count=%s", len(rows))
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["name", "result_json"])
    for row in rows:
        name = row["name"]
        payload = row["result_json"]
        writer.writerow([name, json.dumps(payload, separators=(",", ":"))])
    return buf.getvalue()
