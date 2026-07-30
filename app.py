from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from fallguard.jobs import JobStore, TERMINAL_STATUSES
from fallguard.processor import AnalysisCancelled, VideoProcessor


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
RUNTIME_DIR = Path(os.getenv("FALL_RUNTIME_DIR", BASE_DIR / "runtime"))
MAX_UPLOAD_BYTES = int(os.getenv("FALL_MAX_UPLOAD_MB", "500")) * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("fallguard-web")

app = FastAPI(title="FallGuard Edge", version="0.1.0")
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

store = JobStore(RUNTIME_DIR / "jobs")
executor = ThreadPoolExecutor(max_workers=int(os.getenv("FALL_WORKERS", "2")))


def review_settings(environment: Mapping[str, str] = os.environ) -> tuple[str | None, str, str | None]:
    model = environment.get("FALL_ONNX_MODEL", "").strip() or None
    profile = environment.get("FALL_REVIEW_INFERENCE_PROFILE", "").strip() or None
    policy = environment.get("FALL_REVIEW_POLICY", "").strip() or None
    configured = {
        "FALL_ONNX_MODEL": model,
        "FALL_REVIEW_INFERENCE_PROFILE": profile,
        "FALL_REVIEW_POLICY": policy,
    }
    if any(configured.values()) and not all(configured.values()):
        missing = ", ".join(name for name, value in configured.items() if value is None)
        raise ValueError(
            "The selected alarm decision requires model, inference profile, and policy; "
            f"missing: {missing}"
        )
    return model, profile or "single", policy


def public_job(job_id: str) -> dict[str, Any]:
    payload = store.snapshot(job_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return payload


def run_job(job_id: str) -> None:
    record = store.get(job_id)
    if record is None:
        return
    job_dir = store.job_dir(job_id)
    input_path = job_dir / record.input_filename
    def update(progress: float, stage: str, message: str, detector_state: str) -> bool:
        if store.is_cancel_requested(job_id):
            return False
        store.update(
            job_id,
            status="processing",
            progress=round(progress, 2),
            stage=stage,
            message=message,
            detector_state=detector_state,
        )
        return True

    try:
        model_path, inference_profile, review_policy = review_settings()
        processor = VideoProcessor(
            pose_backend=os.getenv("FALL_POSE_BACKEND", "auto"),
            model_path=model_path,
            review_inference_profile=inference_profile,
            review_policy=review_policy,
        )
        result = processor.analyze(input_path, job_dir, update)
        store.update(
            job_id,
            status="completed",
            stage="completed",
            progress=100.0,
            message="Analysis complete",
            detector_state=("CONFIRMED" if result.summary["confirmed_falls"] else "NORMAL"),
            output_filename=result.output_filename,
            source=result.source,
            summary=result.summary,
            events=result.events,
            runtime=result.runtime,
        )
    except AnalysisCancelled:
        store.update(
            job_id,
            status="cancelled",
            stage="cancelled",
            message="Analysis cancelled",
            detector_state="NORMAL",
        )
    except Exception as exc:
        LOG.exception("Analysis job %s failed", job_id)
        store.update(
            job_id,
            status="failed",
            stage="failed",
            message="Analysis failed",
            error=str(exc),
            detector_state="NORMAL",
        )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/jobs", status_code=202)
async def create_job(file: UploadFile = File(...)) -> JSONResponse:
    original_name = Path(file.filename or "video").name
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported video type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )
    record = store.create(original_name, extension)
    destination = store.job_dir(record.id) / record.input_filename
    written = 0
    try:
        with destination.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the upload size limit")
                output.write(chunk)
        store.update(
            record.id,
            progress=1.0,
            message="Upload complete; queued for analysis",
        )
        executor.submit(run_job, record.id)
        return JSONResponse(public_job(record.id), status_code=202)
    except Exception:
        if destination.exists():
            destination.unlink()
        store.update(record.id, status="failed", stage="failed", message="Upload failed")
        raise
    finally:
        await file.close()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    return public_job(job_id)


@app.delete("/api/jobs/{job_id}")
def delete_or_cancel_job(job_id: str) -> JSONResponse:
    record = store.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if record.status not in TERMINAL_STATUSES:
        store.request_cancel(job_id)
        return JSONResponse({"status": "cancelling"}, status_code=202)
    store.delete(job_id)
    return JSONResponse({"status": "deleted"})


@app.get("/media/{job_id}/{filename:path}")
def media(job_id: str, filename: str) -> FileResponse:
    path = store.resolve_media(job_id, filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Media not found")
    media_type = None
    if path.suffix.lower() == ".webm":
        media_type = "video/webm"
    elif path.suffix.lower() in {".mp4", ".m4v"}:
        media_type = "video/mp4"
    elif path.suffix.lower() == ".json":
        media_type = "application/json"
    return FileResponse(path, media_type=media_type, filename=None)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=os.getenv("FALL_HOST", "127.0.0.1"),
        port=int(os.getenv("FALL_PORT", "8000")),
        reload=False,
    )
