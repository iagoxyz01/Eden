"""Job queue contract and the in-process implementation used by default."""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from spriteforge.domain.metadata import GenerationRequest
from spriteforge.storage.artifacts import NotFound, write_json
from spriteforge.storage.paths import check_id, safe_join

log = logging.getLogger("spriteforge.jobs")


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINAL = {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}


def _now() -> datetime:
    return datetime.now(UTC)


class Job(BaseModel):
    id: str
    status: JobStatus = JobStatus.QUEUED
    request: GenerationRequest
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    asset_id: str | None = None
    created_at: datetime = Field(default_factory=_now)
    finished_at: datetime | None = None


class JobCancelled(Exception):
    pass


# Runs a job and returns the asset id. It receives a progress callback and a cancel check.
Handler = Callable[[Job, Callable[[float, str], None], Callable[[], bool]], str]


class JobQueue(ABC):
    """Replace this to move jobs to another process or machine."""

    @abstractmethod
    def submit(self, request: GenerationRequest) -> Job: ...

    @abstractmethod
    def get(self, job_id: str) -> Job: ...

    @abstractmethod
    def cancel(self, job_id: str) -> Job: ...

    @abstractmethod
    def close(self) -> None: ...


class QueueFull(RuntimeError):
    pass


class LocalJobQueue(JobQueue):
    """One worker thread. Job records are JSON files, so finished jobs survive a restart."""

    def __init__(self, folder: Path, handler: Handler, limit: int = 100) -> None:
        self.folder = folder
        self.handler = handler
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.cancelled: set[str] = set()
        self.pending: queue.Queue[str | None] = queue.Queue(maxsize=limit)
        self._recover()
        self.thread = threading.Thread(target=self._work, name="spriteforge-worker", daemon=True)
        self.thread.start()

    def _recover(self) -> None:
        for path in self.folder.glob("*.json"):
            job = Job.model_validate_json(path.read_text("utf-8"))
            if job.status not in FINAL:
                job.status = JobStatus.FAILED
                job.error = "interrupted by a restart"
                job.finished_at = _now()
                self._save(job)

    def _save(self, job: Job) -> None:
        write_json(safe_join(self.folder, f"{job.id}.json"), job.model_dump(mode="json"))

    def submit(self, request: GenerationRequest) -> Job:
        job = Job(id=uuid.uuid4().hex, request=request)
        with self.lock:
            self.jobs[job.id] = job
            self._save(job)
            snapshot = job.model_copy()
        try:
            self.pending.put_nowait(job.id)
        except queue.Full:
            self._finish(job, JobStatus.FAILED, error="queue is full")
            raise QueueFull("too many jobs are waiting") from None
        return snapshot

    def get(self, job_id: str) -> Job:
        check_id(job_id)
        with self.lock:
            if job_id in self.jobs:
                return self.jobs[job_id].model_copy()
        path = safe_join(self.folder, f"{job_id}.json")
        if not path.is_file():
            raise NotFound(f"job {job_id!r} does not exist")
        return Job.model_validate_json(path.read_text("utf-8"))

    def cancel(self, job_id: str) -> Job:
        """A queued job stops at once; a running one stops at its next checkpoint."""
        job = self.get(job_id)
        if job.status in FINAL:
            return job
        with self.lock:
            live = self.jobs[job_id]
            self.cancelled.add(job_id)
            queued = live.status is JobStatus.QUEUED
        if queued:
            self._finish(live, JobStatus.CANCELLED)
        return self.get(job_id)

    def close(self) -> None:
        self.pending.put(None)
        self.thread.join(timeout=10)

    def _finish(
        self, job: Job, status: JobStatus, *, error: str | None = None, asset: str | None = None
    ) -> None:
        with self.lock:
            if job.status in FINAL:
                return
            job.status, job.error, job.asset_id, job.finished_at = status, error, asset, _now()
            if status is JobStatus.SUCCEEDED:
                job.progress = 1.0
            self.cancelled.discard(job.id)
            self._save(job)

    def _work(self) -> None:
        while (job_id := self.pending.get()) is not None:
            with self.lock:
                job = self.jobs[job_id]
                if job.status is not JobStatus.QUEUED:
                    continue
                job.status = JobStatus.RUNNING
                self._save(job)

            def progress(fraction: float, message: str, job: Job = job) -> None:
                with self.lock:
                    job.progress, job.message = round(fraction, 3), message

            def is_cancelled(job_id: str = job_id) -> bool:
                return job_id in self.cancelled

            try:
                asset = self.handler(job, progress, is_cancelled)
            except JobCancelled:
                self._finish(job, JobStatus.CANCELLED)
            except Exception as error:  # a bad job must not stop the worker
                log.exception("job %s failed", job_id)
                self._finish(job, JobStatus.FAILED, error=f"{type(error).__name__}: {error}")
            else:
                self._finish(job, JobStatus.SUCCEEDED, asset=asset)
