"""CSV manifest parsing and batch validation. Invalid files do not abort the batch."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

from autoace.audio.preprocess import SUPPORTED_SUFFIXES

logger = logging.getLogger("autoace.batch.manifest")

IGNORED_UPLOAD_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}


@dataclass
class ManifestRow:
    name: str
    result_json: str = ""
    line: int = 0


@dataclass
class FileIssue:
    name: str
    issue: str


@dataclass
class ValidationResult:
    ok: bool
    manifest_path: str | None
    rows: list[ManifestRow] = field(default_factory=list)
    missing: list[FileIssue] = field(default_factory=list)
    unmatched: list[FileIssue] = field(default_factory=list)
    unsupported: list[FileIssue] = field(default_factory=list)
    malformed: list[FileIssue] = field(default_factory=list)
    valid_names: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "manifest_path": self.manifest_path,
            "row_count": len(self.rows),
            "valid_count": len(self.valid_names),
            "missing": [i.__dict__ for i in self.missing],
            "unmatched": [i.__dict__ for i in self.unmatched],
            "unsupported": [i.__dict__ for i in self.unsupported],
            "malformed": [i.__dict__ for i in self.malformed],
            "valid_names": self.valid_names,
            "messages": self.messages,
        }


def parse_manifest(text: str) -> tuple[list[ManifestRow], list[FileIssue]]:
    malformed: list[FileIssue] = []
    rows: list[ManifestRow] = []
    f = StringIO(text)
    try:
        reader = csv.DictReader(f)
    except Exception as exc:
        logger.warning("manifest_csv_open_failed err=%s", exc)
        return [], [FileIssue(name="labels.csv", issue=f"cannot parse CSV: {exc}")]
    if not reader.fieldnames or "name" not in {h.strip() for h in reader.fieldnames}:
        logger.warning("manifest_missing_name_column fields=%s", reader.fieldnames)
        return [], [FileIssue(name="labels.csv", issue="missing required column: name")]
    fields = {h.strip(): h for h in reader.fieldnames}
    json_key = fields.get("result_json")
    name_key = fields["name"]
    for i, row in enumerate(reader, start=2):
        name = (row.get(name_key) or "").strip()
        if not name:
            malformed.append(FileIssue(name=f"line_{i}", issue="empty name"))
            continue
        result_json = (row.get(json_key) or "") if json_key else ""
        rows.append(ManifestRow(name=name, result_json=result_json, line=i))
    logger.info("manifest_parsed rows=%s malformed=%s", len(rows), len(malformed))
    return rows, malformed


def is_ignored_upload_name(name: str) -> bool:
    base = Path(name.replace("\\", "/")).name
    lower = base.lower()
    ignored = lower in IGNORED_UPLOAD_NAMES or lower.startswith("._") or "__macosx" in name.lower()
    if ignored:
        logger.info("upload_ignore junk name=%s", name)
    return ignored


def find_manifest(files: list[Path]) -> Path | None:
    csvs = [p for p in files if p.suffix.lower() == ".csv"]
    for preferred in ("labels.csv", "manifest.csv"):
        for p in csvs:
            if p.name.lower() == preferred:
                return p
    return csvs[0] if csvs else None


def validate_batch(root: Path) -> ValidationResult:
    root = Path(root)
    logger.info("validate_batch_start root=%s", root)
    files = [p for p in root.rglob("*") if p.is_file()]
    # flatten: ignore macOS junk
    files = [p for p in files if not is_ignored_upload_name(p.name) and "__MACOSX" not in p.parts]
    manifest_path = find_manifest(files)
    result = ValidationResult(ok=False, manifest_path=str(manifest_path) if manifest_path else None)
    if not manifest_path:
        audio_files = [p for p in files if p.suffix.lower() in SUPPORTED_SUFFIXES]
        result.valid_names = [p.name for p in audio_files]
        result.ok = bool(result.valid_names)
        if result.valid_names:
            result.messages.append(
                f"CSV manifest not found; processing {len(result.valid_names)} audio file(s) without labels"
            )
            logger.warning(
                "validate_no_manifest_fallback audio=%s names=%s",
                len(result.valid_names),
                result.valid_names,
            )
        else:
            result.messages.append("CSV manifest not found and no supported audio files")
            logger.warning("validate_failed reason=no_manifest")
        return result

    text = manifest_path.read_text(encoding="utf-8", errors="replace")
    rows, malformed = parse_manifest(text)
    result.rows = rows
    result.malformed.extend(malformed)
    if not rows and malformed:
        result.messages.append("manifest has no valid rows")
        logger.warning("validate_failed reason=no_valid_rows")
        return result

    audio_files = {p.name: p for p in files if p.suffix.lower() in SUPPORTED_SUFFIXES}
    all_non_csv = {p.name: p for p in files if p.suffix.lower() != ".csv"}
    manifest_names = {r.name for r in rows}

    for row in rows:
        suffix = Path(row.name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            result.unsupported.append(FileIssue(name=row.name, issue=f"unsupported format: {suffix or 'none'}"))
            continue
        if row.name not in audio_files and row.name not in all_non_csv:
            result.missing.append(FileIssue(name=row.name, issue="referenced audio file does not exist"))
            continue
        if row.name not in audio_files and row.name in all_non_csv:
            result.unsupported.append(FileIssue(name=row.name, issue="file exists but format is unsupported"))
            continue
        result.valid_names.append(row.name)

    for name, path in all_non_csv.items():
        if name not in manifest_names:
            if path.suffix.lower() in SUPPORTED_SUFFIXES:
                result.unmatched.append(FileIssue(name=name, issue="audio file not listed in manifest"))
            else:
                result.unmatched.append(FileIssue(name=name, issue="unmatched non-manifest file"))

    result.ok = True  # batch can proceed with valid_names even if some files failed
    result.messages.append(
        f"{len(result.valid_names)} valid, {len(result.missing)} missing, "
        f"{len(result.unmatched)} unmatched, {len(result.unsupported)} unsupported, "
        f"{len(result.malformed)} malformed"
    )
    logger.info("validate_batch_done %s", result.messages[-1])
    return result
