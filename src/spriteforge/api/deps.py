from __future__ import annotations

from typing import Annotated, cast

from fastapi import Depends, Request

from spriteforge.engine import SpriteForge
from spriteforge.jobs.queue import JobQueue


def get_forge(request: Request) -> SpriteForge:
    return cast(SpriteForge, request.app.state.forge)


def get_queue(request: Request) -> JobQueue:
    return cast(JobQueue, request.app.state.queue)


Forge = Annotated[SpriteForge, Depends(get_forge)]
Queue = Annotated[JobQueue, Depends(get_queue)]
