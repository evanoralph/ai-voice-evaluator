from pathlib import Path

from autoace.batch.manifest import parse_manifest, validate_batch


def test_parse_manifest_requires_name():
    rows, malformed = parse_manifest("foo,bar\n1,2\n")
    assert rows == []
    assert malformed and "name" in malformed[0].issue


def test_validate_missing_unmatched_unsupported(tmp_path: Path):
    (tmp_path / "call_001.wav").write_bytes(b"RIFF")
    (tmp_path / "orphan.wav").write_bytes(b"RIFF")
    (tmp_path / "bad.txt").write_text("nope")
    (tmp_path / "labels.csv").write_text(
        "name,result_json\ncall_001.wav,\nmissing.wav,\nnotes.txt,\n"
    )
    result = validate_batch(tmp_path)
    assert result.ok
    names_missing = {i.name for i in result.missing}
    assert "missing.wav" in names_missing
    unmatched = {i.name for i in result.unmatched}
    assert "orphan.wav" in unmatched
    unsupported = {i.name for i in result.unsupported}
    assert "notes.txt" in unsupported
    # one bad file does not prevent valid files
    assert "call_001.wav" in result.valid_names


def test_ds_store_is_ignored(tmp_path: Path):
    (tmp_path / "call_001.ogg").write_bytes(b"OggS")
    (tmp_path / ".DS_Store").write_bytes(b"junk")
    (tmp_path / "labels.csv").write_text(
        "name,result_json\ncall_001.ogg,\n",
        encoding="utf-8",
    )
    result = validate_batch(tmp_path)
    unmatched = {i.name for i in result.unmatched}
    assert ".DS_Store" not in unmatched
    assert "call_001.ogg" in result.valid_names
