"""Job queue contract and the in-process implementation used by default."""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from spriteforge.domain.base import SAFE_ID, SpecModel
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.observability import METRICS, correlation
from spriteforge.storage.artifacts import NotFound, write_json
from spriteforge.storage.paths import check_id, safe_join
from spriteforge.storage.staging import RenderPlan

log = logging.getLogger("spriteforge.jobs")


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Stage(StrEnum):
    """What a job is doing, in the words of the public API."""

    QUEUED = "queued"
    ANALYZING = "analyzing"
    AWAITING_APPROVAL = "awaiting_approval"
    MODEL_SHEET = "generating_model_sheet"
    KEYFRAMES = "generating_keyframes"
    INBETWEENS = "generating_inbetweens"
    VFX = "generating_vfx"
    VALIDATING = "validating"
    COMPILING = "compiling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINAL = {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}


class CharacterTask(SpecModel):
    """Work on a character that is not a generation, but still too slow for a request."""

    kind: Literal["analyze", "research", "compile", "repair"]
    character_id: str = Field(pattern=SAFE_ID)
    query: str = Field(default="", max_length=200)
    animation: str | None = Field(default=None, max_length=96, description="Only for repair")
    frames: list[int] = Field(default_factory=list, max_length=512, description="Only for repair")
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1, description="Only for repair")


JobRequest = GenerationRequest | CharacterTask


def _now() -> datetime:
    return datetime.now(UTC)


class Job(BaseModel):
    id: str
    status: JobStatus = JobStatus.QUEUED
    stage: Stage = Stage.QUEUED
    request: JobRequest
    plan: RenderPlan | None = Field(default=None, exclude=True, repr=False)
    priority: int = Field(default=0, ge=-10, le=10, description="Higher runs first")
    timeout_s: float | None = Field(default=None, gt=0, le=24 * 3600)
    attempt: int = 1
    reuse: bool = Field(default=True, description="An equal request may answer with its old asset")
    correlation_id: str = ""
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    asset_id: str | None = None
    result: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobCancelled(Exception):
    pass


class JobTimeout(Exception):
    pass


@dataclass
class PendingAsset:
    """A render waiting for the queue's last cancellation checkpoint."""

    asset_id: str
    publish: Callable[[], None]
    close: Callable[[], None]


Outcome = str | dict[str, Any] | PendingAsset | None
# Runs a job and returns the asset id, or another result. It gets a progress callback and a
# cancel check.
Handler = Callable[[Job, Callable[[float, str], None], Callable[[], bool]], Outcome]


def stage_of(request: JobRequest, fraction: float) -> Stage:
    """The engine reports fractions: guides until 0.35, painting until 0.8, then packing."""
    if isinstance(request, CharacterTask):
        if request.kind == "repair":
            return Stage.KEYFRAMES if fraction < 0.6 else Stage.COMPILING
        return Stage.COMPILING if request.kind == "compile" else Stage.ANALYZING
    if fraction >= 0.9:
        return Stage.COMPILING
    if fraction >= 0.8:
        return Stage.VALIDATING
    if request.task == "model_sheet":
        return Stage.MODEL_SHEET
    if request.task == "vfx":
        return Stage.VFX
    return Stage.KEYFRAMES if fraction < 0.35 or request.task == "fighter" else Stage.INBETWEENS


def cloud_event(job: Job) -> dict[str, Any]:
    """CloudEvents 1.0, so that other tools can follow the jobs."""
    kind = "progress" if job.status not in FINAL else str(job.status)
    return {
        "specversion": "1.0", "type": f"spriteforge.job.{kind}", "source": "/spriteforge/jobs",
        "id": uuid.uuid4().hex, "subject": f"job/{job.id}", "time": _now().isoformat(),
        "datacontenttype": "application/json", "data": job.model_dump(mode="json", exclude={"request"})}


class JobQueue(ABC):
    """Replace this to move jobs to another process or machine."""

    @abstractmethod
    def submit(
        self, request: JobRequest, *, priority: int = 0, timeout_s: float | None = None,
        reuse: bool = True, plan: RenderPlan | None = None) -> Job: ...

    @abstractmethod
    def get(self, job_id: str) -> Job: ...

    @abstractmethod
    def recent(self, limit: int = 50) -> list[Job]: ...

    @abstractmethod
    def cancel(self, job_id: str) -> Job: ...

    @abstractmethod
    def retry(self, job_id: str) -> Job: ...

    @abstractmethod
    def events(self, job_id: str | None = None, wait: float = 15) -> Iterator[dict[str, Any] | None]: ...

    @abstractmethod
    def close(self) -> None: ...


class QueueFull(RuntimeError):
    pass


class LocalJobQueue(JobQueue):
    """One worker thread. Job records are JSON files, so jobs survive a restart.

    A job that a restart interrupted waits as failed; ``retry`` continues it, and pictures that
    were already painted come from the cache.
    """

    def __init__(self, folder: Path, handler: Handler, limit: int = 100) -> None:
        self.folder = folder
        self.handler = handler
        self.limit = limit
        self.on_asset: Callable[[str], None] | None = None
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self.cancelled: set[str] = set()
        self.pending: queue.PriorityQueue[tuple[int, int, str | None]] = queue.PriorityQueue()
        self.order = 0
        self.listeners: list[queue.Queue[Job | None]] = []
        self._recover()
        self.thread = threading.Thread(target=self._work, name="spriteforge-worker", daemon=True)
        self.thread.start()

    def _recover(self) -> None:
        for path in self.folder.glob("*.json"):
            try:
                job = Job.model_validate_json(path.read_text("utf-8"))
            except (OSError, ValueError):
                log.warning("unreadable job record kept on disk: %s", path)
                continue
            if job.status not in FINAL:
                job.status, job.stage = JobStatus.FAILED, Stage.FAILED
                job.error = "interrupted by a restart; retry it to continue"
                job.finished_at = _now()
                self._save(job)

    def _save(self, job: Job) -> None:
        record = job.model_dump(mode="json")
        if job.plan is not None and job.status != JobStatus.SUCCEEDED:
            record["plan"] = job.plan.model_dump(mode="json")
        write_json(safe_join(self.folder, f"{job.id}.json"), record)

    def _tell(self, job: Job) -> None:
        for listener in list(self.listeners):
            listener.put(job.model_copy())

    def _enqueue(self, job: Job) -> Job:
        with self.lock:
            waiting = sum(j.status is JobStatus.QUEUED for j in self.jobs.values() if j is not job)
            self.jobs[job.id] = job
            self._save(job)
            self.order += 1
            order = self.order
            snapshot = job.model_copy()
        if waiting >= self.limit:
            self._finish(job, JobStatus.FAILED, error="queue is full")
            raise QueueFull("too many jobs are waiting")
        self.pending.put((-job.priority, order, job.id))
        self._tell(snapshot)
        return snapshot

    def submit(
        self, request: JobRequest, *, priority: int = 0, timeout_s: float | None = None,
        reuse: bool = True, plan: RenderPlan | None = None,
    ) -> Job:
        ident = uuid.uuid4().hex
        return self._enqueue(Job(
            id=ident, request=request, priority=priority, timeout_s=timeout_s, reuse=reuse, plan=plan,
            correlation_id=correlation.get() or ident[:16]))

    def get(self, job_id: str) -> Job:
        check_id(job_id)
        with self.lock:
            if job_id in self.jobs:
                return self.jobs[job_id].model_copy()
        path = safe_join(self.folder, f"{job_id}.json")
        if not path.is_file():
            raise NotFound(f"job {job_id!r} does not exist")
        return Job.model_validate_json(path.read_text("utf-8"))

    def recent(self, limit: int = 50) -> list[Job]:
        with self.lock:
            found = {k: j.model_copy() for k, j in self.jobs.items()}
        paths = sorted(self.folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths[:limit]:
            if path.stem not in found:
                try:
                    found[path.stem] = Job.model_validate_json(path.read_text("utf-8"))
                except (OSError, ValueError):
                    log.warning("unreadable job record kept on disk: %s", path)
        return sorted(found.values(), key=lambda j: j.created_at, reverse=True)[:limit]

    def cancel(self, job_id: str) -> Job:
        """A queued job stops at once; a running one stops at its next checkpoint."""
        with self.lock:
            job = self.get(job_id)
            if job.status in FINAL:
                return job
            live = self.jobs[job_id]
            self.cancelled.add(job_id)
            if live.status is JobStatus.QUEUED:
                self._finish(live, JobStatus.CANCELLED)
            return self.get(job_id)

    def retry(self, job_id: str) -> Job:
        """Run a failed or cancelled job again under the same id. The cache keeps what is done."""
        with self.lock:
            job = self.get(job_id)
            if job.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
                raise ValueError("only a failed or cancelled job can be run again")
            job = job.model_copy(update={
                "status": JobStatus.QUEUED, "stage": Stage.QUEUED, "attempt": job.attempt + 1,
                "progress": 0.0, "message": "", "error": None, "started_at": None, "finished_at": None})
            self.cancelled.discard(job_id)
            return self._enqueue(job)

    def events(
        self, job_id: str | None = None, wait: float = 15
    ) -> Iterator[dict[str, Any] | None]:
        """CloudEvents as they happen. ``None`` is a pause, so that a connection can be checked."""
        inbox: queue.Queue[Job | None] = queue.Queue()
        self.listeners.append(inbox)
        try:
            if job_id:
                job = self.get(job_id)
                yield cloud_event(job)
                if job.status in FINAL:
                    return
            while True:
                try:
                    news = inbox.get(timeout=wait)
                except queue.Empty:
                    yield None
                    continue
                if news is None:
                    return
                if job_id is None or news.id == job_id:
                    yield cloud_event(news)
                    if job_id and news.status in FINAL:
                        return
        finally:
            self.listeners.remove(inbox)

    def close(self) -> None:
        self.pending.put((-1000, 0, None))
        for listener in list(self.listeners):
            listener.put(None)
        self.thread.join(timeout=10)

    def _finish(self, job: Job, status: JobStatus, *, error: str | None = None,
                outcome: Outcome = None) -> None:
        with self.lock:
            if job.status in FINAL:
                return
            job.status, job.error, job.finished_at = status, error, _now()
            job.asset_id = outcome if isinstance(outcome, str) else None
            job.result = outcome if isinstance(outcome, dict) else None
            job.stage = {JobStatus.SUCCEEDED: Stage.COMPLETED, JobStatus.FAILED: Stage.FAILED,
                         JobStatus.CANCELLED: Stage.CANCELLED}[status]
            if status is JobStatus.SUCCEEDED:
                job.progress = 1.0
                job.plan = None
                kinds = ("analyze", "research")
                if isinstance(job.request, CharacterTask) and job.request.kind in kinds:
                    job.stage = Stage.AWAITING_APPROVAL  # a person has to look at it now
            self.cancelled.discard(job.id)
            self._save(job)
        kind = job.request.task if isinstance(job.request, GenerationRequest) else job.request.kind
        METRICS.count("spriteforge_jobs_total", status=str(status), task=kind)
        if job.started_at and job.finished_at:
            METRICS.observe("spriteforge_job_seconds",
                            (job.finished_at - job.started_at).total_seconds(), task=kind)
        self._tell(job)
        if job.asset_id and status is JobStatus.SUCCEEDED and self.on_asset:
            try:
                self.on_asset(job.asset_id)
            except Exception:  # optional observers cannot turn a successful render into a failure
                log.exception("could not notify the asset observer")

    def _work(self) -> None:
        while (job_id := self.pending.get()[2]) is not None:
            with self.lock:
                job = self.jobs[job_id]
                if job.status is not JobStatus.QUEUED:
                    continue
                job.status, job.started_at = JobStatus.RUNNING, _now()
                job.stage = stage_of(job.request, 0)
                self._save(job)
            self._tell(job)
            self._run(job)

    def _run(self, job: Job) -> None:
        deadline = time.monotonic() + job.timeout_s if job.timeout_s else None

        def progress(fraction: float, message: str) -> None:
            with self.lock:
                job.progress, job.message = round(fraction, 3), message
                job.stage = stage_of(job.request, fraction)
            self._tell(job)

        def is_cancelled() -> bool:
            if deadline and time.monotonic() > deadline:
                raise JobTimeout
            return job.id in self.cancelled

        token = correlation.set(job.correlation_id)
        outcome: Outcome = None
        try:
            outcome = self.handler(job, progress, is_cancelled)
            # A cancel must happen before publication or observe a finished job.
            with self.lock:
                if is_cancelled():
                    raise JobCancelled
                if isinstance(outcome, PendingAsset):
                    outcome.publish()
                result = outcome.asset_id if isinstance(outcome, PendingAsset) else outcome
                self._finish(job, JobStatus.SUCCEEDED, outcome=result)
        except JobCancelled:
            self._finish(job, JobStatus.CANCELLED)
        except JobTimeout:
            self._finish(job, JobStatus.FAILED, error=f"stopped after {job.timeout_s:g} s")
        except Exception as error:  # a bad job must not stop the worker
            log.exception("job %s failed", job.id)
            self._finish(job, JobStatus.FAILED, error=f"{type(error).__name__}: {error}")
        finally:
            correlation.reset(token)
            if isinstance(outcome, PendingAsset):
                outcome.close()
