from __future__ import annotations

from fastapi import APIRouter, status

from spriteforge.api.deps import Forge, Queue
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.jobs.queue import Job
from spriteforge.storage.staging import RenderPlan

router = APIRouter(tags=["jobs"])


@router.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
def create_job(
    request: GenerationRequest, forge: Forge, queue: Queue, priority: int = 0,
    timeout_s: float | None = None, reuse: bool = True,
) -> Job:
    plan = None
    if request.character_id:
        character = forge.workspace.load_character(request.character_id)
        if request.task != "fighter":
            plan = RenderPlan(character=character)
    return queue.submit(
        request, priority=max(-10, min(priority, 10)), timeout_s=timeout_s, reuse=reuse, plan=plan)


@router.get("/jobs")
def recent_jobs(queue: Queue, limit: int = 50) -> list[Job]:
    return queue.recent(max(1, min(limit, 200)))


@router.get("/jobs/{job_id}")
def read_job(job_id: str, queue: Queue) -> Job:
    return queue.get(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, queue: Queue) -> Job:
    return queue.cancel(job_id)


@router.post("/jobs/{job_id}/retry", status_code=status.HTTP_202_ACCEPTED)
def retry_job(job_id: str, queue: Queue) -> Job:
    """Run a failed, cancelled or interrupted job again. Finished pictures come from the cache."""
    return queue.retry(job_id)
