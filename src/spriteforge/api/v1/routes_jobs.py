from __future__ import annotations

from fastapi import APIRouter, status

from spriteforge.api.deps import Forge, Queue
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.jobs.queue import Job

router = APIRouter(tags=["jobs"])


@router.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
def create_job(request: GenerationRequest, forge: Forge, queue: Queue) -> Job:
    if request.character_id:
        forge.workspace.load_character(request.character_id)  # 404 now, not a failed job later
    return queue.submit(request)


@router.get("/jobs/{job_id}")
def read_job(job_id: str, queue: Queue) -> Job:
    return queue.get(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, queue: Queue) -> Job:
    return queue.cancel(job_id)
