"""FastAPI application: auth, batch upload, process, results, export."""

from __future__ import annotations

import hashlib
import hmac
import logging
import shutil
import zipfile
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import BackgroundTasks, Cookie, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from autoace.batch.manifest import is_ignored_upload_name, validate_batch
from autoace.batch.store import BatchStore
from autoace.config import ensure_dirs, get_settings
from autoace.exports import export_csv, export_json
from autoace.logging_setup import setup_logging
from autoace.pipeline import Approach, analyze_file

setup_logging()
logger = logging.getLogger("autoace.api")
settings = get_settings()
ensure_dirs(settings)
store = BatchStore(settings.data_dir / "batches.db")

app = FastAPI(title="AutoAce AI", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list + ["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sign(email: str) -> str:
    mac = hmac.new(settings.session_secret.encode(), email.encode(), hashlib.sha256).hexdigest()
    return f"{email}|{mac}"


def _verify(token: str | None) -> str:
    if not token or "|" not in token:
        raise HTTPException(status_code=401, detail="not authenticated")
    email, mac = token.rsplit("|", 1)
    expected = hmac.new(settings.session_secret.encode(), email.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac, expected):
        raise HTTPException(status_code=401, detail="invalid session")
    if email != settings.evaluator_email:
        raise HTTPException(status_code=401, detail="invalid session")
    return email


AuthCookie = Annotated[str | None, Cookie(alias="autoace_session")]


@app.get("/health")
def health() -> dict:
    logger.info("health_check")
    return {"status": "ok"}


@app.post("/auth/login")
def login(payload: dict, response: Response) -> dict:
    email = (payload.get("email") or "").strip()
    password = payload.get("password") or ""
    logger.info("login_attempt email=%s", email)
    if email != settings.evaluator_email or password != settings.evaluator_password:
        logger.warning("login_failed email=%s", email)
        raise HTTPException(status_code=401, detail="invalid credentials")
    token = _sign(email)
    response.set_cookie(
        "autoace_session",
        token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 7,
    )
    logger.info("login_ok email=%s", email)
    return {"ok": True, "email": email}


@app.post("/auth/logout")
def logout(response: Response) -> dict:
    response.delete_cookie("autoace_session")
    logger.info("logout")
    return {"ok": True}


@app.get("/auth/me")
def me(session: AuthCookie) -> dict:
    email = _verify(session)
    return {"email": email}


@app.post("/batches")
def create_batch(session: AuthCookie) -> dict:
    _verify(session)
    root = settings.upload_dir / uuid4().hex
    root.mkdir(parents=True, exist_ok=True)
    batch_id = store.create_batch(root)
    logger.info("api_batch_created id=%s", batch_id)
    return {"id": batch_id}


@app.post("/batches/{batch_id}/upload")
async def upload_batch(
    batch_id: str,
    session: AuthCookie,
    files: list[UploadFile] = File(default=[]),
    archive: UploadFile | None = File(default=None),
) -> dict:
    _verify(session)
    batch = store.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="batch not found")
    root = Path(batch["root_path"])
    root.mkdir(parents=True, exist_ok=True)
    saved = 0
    max_bytes = settings.upload_max_mb * 1024 * 1024

    async def _save(upload: UploadFile, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with dest.open("wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail="upload too large")
                out.write(chunk)
        logger.info("upload_saved name=%s bytes=%s dest=%s", upload.filename, size, dest)

    if archive is not None and archive.filename:
        zip_path = root / (archive.filename or "batch.zip")
        await _save(archive, zip_path)
        if zipfile.is_zipfile(zip_path):
            extract_dir = root / "extracted"
            extract_dir.mkdir(exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(extract_dir)
            logger.info("zip_extracted dest=%s", extract_dir)
            # hoist single top-level folder
            children = [p for p in extract_dir.iterdir() if p.name != "__MACOSX"]
            if len(children) == 1 and children[0].is_dir():
                for p in children[0].iterdir():
                    shutil.move(str(p), root / p.name)
            else:
                for p in extract_dir.iterdir():
                    if p.name == "__MACOSX":
                        continue
                    target = root / p.name
                    if p.resolve() != target.resolve():
                        shutil.move(str(p), target)
            saved += 1
        else:
            logger.warning("upload_not_zip name=%s", archive.filename)

    for upload in files:
        if not upload.filename:
            continue
        # preserve relative paths from folder upload (webkitdirectory)
        rel = Path(upload.filename.replace("\\", "/")).name
        if is_ignored_upload_name(rel) or is_ignored_upload_name(upload.filename):
            logger.info("upload_skip_junk name=%s", upload.filename)
            continue
        await _save(upload, root / rel)
        saved += 1

    validation = validate_batch(root)
    store.set_validation(batch_id, validation.to_dict())
    failed = (
        [(i.name, i.issue) for i in validation.missing]
        + [(i.name, i.issue) for i in validation.unsupported]
        + [(i.name, i.issue) for i in validation.malformed]
        + [(i.name, i.issue) for i in validation.unmatched]
    )
    # unmatched audio is reported but not processed
    store.add_files(batch_id, validation.valid_names, failed)
    logger.info("upload_complete batch=%s saved=%s valid=%s", batch_id, saved, len(validation.valid_names))
    return {"saved": saved, "validation": validation.to_dict()}


@app.post("/batches/{batch_id}/process")
def process_batch(
    batch_id: str,
    session: AuthCookie,
    background_tasks: BackgroundTasks,
    approach: str = "hybrid",
) -> dict:
    _verify(session)
    batch = store.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="batch not found")
    try:
        appr = Approach(approach)
    except ValueError:
        appr = Approach.HYBRID
    pending = [f for f in batch["files"] if f["status"] == "Pending"]
    if not pending:
        msg = "no valid audio files to process"
        logger.warning("process_empty batch=%s files=%s", batch_id, len(batch["files"]))
        store.set_batch_status(batch_id, "Failed", current_file=None, error=msg)
        return {"ok": False, "batch_id": batch_id, "error": msg, "approach": appr.value}
    store.set_batch_status(batch_id, "Processing")
    background_tasks.add_task(_run_batch, batch_id, appr)
    logger.info("process_queued batch=%s approach=%s pending=%s", batch_id, appr.value, len(pending))
    return {"ok": True, "batch_id": batch_id, "approach": appr.value}


def _run_batch(batch_id: str, approach: Approach) -> None:
    batch = store.get_batch(batch_id)
    if not batch:
        logger.error("run_batch_missing id=%s", batch_id)
        return
    root = Path(batch["root_path"])
    pending = [f for f in batch["files"] if f["status"] == "Pending"]
    logger.info("run_batch_start id=%s pending=%s", batch_id, len(pending))
    for f in pending:
        name = f["name"]
        store.set_batch_status(batch_id, "Processing", current_file=name)
        store.set_file_status(batch_id, name, "Processing")
        path = _find_file(root, name)
        try:
            if path is None:
                raise FileNotFoundError(name)
            pred, meta = analyze_file(path, approach=approach)
            store.set_file_result(batch_id, name, pred.model_dump(), meta)
        except Exception as exc:
            logger.exception("file_failed batch=%s name=%s", batch_id, name)
            store.set_file_status(batch_id, name, "Failed", error=str(exc))
            # continue remaining files
            continue
    store.set_batch_status(batch_id, "Completed", current_file=None)
    logger.info("run_batch_done id=%s", batch_id)


def _find_file(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.exists():
        return direct
    matches = list(root.rglob(name))
    return matches[0] if matches else None


@app.get("/batches/{batch_id}")
def get_batch(batch_id: str, session: AuthCookie) -> dict:
    _verify(session)
    batch = store.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="batch not found")
    return batch


@app.get("/batches/{batch_id}/results")
def get_results(batch_id: str, session: AuthCookie) -> dict:
    _verify(session)
    batch = store.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="batch not found")
    return {"files": batch["files"], "results": store.list_results(batch_id)}


@app.get("/batches/{batch_id}/export.json")
def get_export_json(batch_id: str, session: AuthCookie) -> Response:
    _verify(session)
    rows = store.list_results(batch_id)
    body = export_json(rows)
    return Response(content=body, media_type="application/json")


@app.get("/batches/{batch_id}/export.csv")
def get_export_csv(batch_id: str, session: AuthCookie) -> PlainTextResponse:
    _verify(session)
    rows = store.list_results(batch_id)
    body = export_csv(rows)
    return PlainTextResponse(content=body, media_type="text/csv")
