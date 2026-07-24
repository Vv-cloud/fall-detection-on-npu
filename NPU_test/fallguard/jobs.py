from __future__ import annotations

import json
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    id: str
    original_name: str
    input_filename: str
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Waiting for analysis"
    detector_state: str = "NORMAL"
    cancel_requested: bool = False
    output_filename: Optional[str] = None
    source: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    events: list[Dict[str, Any]] = field(default_factory=list)
    runtime: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def public(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("cancel_requested", None)
        data["source_url"] = f"/media/{self.id}/{self.input_filename}"
        data["result_url"] = (
            f"/media/{self.id}/{self.output_filename}" if self.output_filename else None
        )
        for event in data["events"]:
            filename = event.get("json_filename")
            if filename:
                event["details_url"] = f"/media/{self.id}/{filename}"
        return data


class JobStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: Dict[str, JobRecord] = {}
        self._lock = threading.RLock()

    def create(self, original_name: str, extension: str) -> JobRecord:
        job_id = uuid.uuid4().hex
        job_dir = self.root / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        record = JobRecord(
            id=job_id,
            original_name=original_name,
            input_filename=f"input{extension.lower()}",
        )
        with self._lock:
            self._jobs[job_id] = record
            self._persist(record)
        return record

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            record = self._jobs.get(job_id)
            return record.public() if record else None

    def update(self, job_id: str, **changes: Any) -> JobRecord:
        with self._lock:
            record = self._jobs[job_id]
            for key, value in changes.items():
                if not hasattr(record, key):
                    raise AttributeError(f"Unknown job field: {key}")
                setattr(record, key, value)
            record.updated_at = utc_now()
            self._persist(record)
            return record

    def request_cancel(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            record.cancel_requested = True
            record.message = "Cancelling analysis"
            record.updated_at = utc_now()
            self._persist(record)
            return record

    def is_cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            record = self._jobs.get(job_id)
            return bool(record and record.cancel_requested)

    def delete(self, job_id: str) -> bool:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return False
            if record.status not in TERMINAL_STATUSES:
                raise RuntimeError("A running job must be cancelled before deletion")
            del self._jobs[job_id]
        job_dir = self.job_dir(job_id)
        if job_dir.exists():
            shutil.rmtree(job_dir)
        return True

    def job_dir(self, job_id: str) -> Path:
        candidate = (self.root / job_id).resolve()
        if candidate.parent != self.root:
            raise ValueError("Invalid job path")
        return candidate

    def resolve_media(self, job_id: str, filename: str) -> Optional[Path]:
        job_dir = self.job_dir(job_id)
        candidate = (job_dir / filename).resolve()
        if job_dir not in candidate.parents:
            return None
        return candidate if candidate.is_file() else None

    def _persist(self, record: JobRecord) -> None:
        job_dir = self.job_dir(record.id)
        payload = record.public()
        destination = job_dir / "job.json"
        temporary = job_dir / "job.json.tmp"
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(destination)

