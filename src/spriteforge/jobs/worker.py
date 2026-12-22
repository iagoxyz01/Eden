"""Connect the queue to the generation engine."""

from __future__ import annotations

from collections.abc import Callable

from spriteforge.engine import Cancelled, SpriteForge
from spriteforge.jobs.queue import Handler, Job, JobCancelled


def make_handler(forge: SpriteForge) -> Handler:
    def handle(
        job: Job, progress: Callable[[float, str], None], cancelled: Callable[[], bool]
    ) -> str:
        try:
            return forge.generate(job.request, progress, cancelled).asset_id
        except Cancelled as error:
            raise JobCancelled from error

    return handle
