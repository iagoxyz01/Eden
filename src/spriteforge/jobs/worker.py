"""Connect the queue to the generation engine and to the character pipeline."""

from __future__ import annotations

from collections.abc import Callable

from spriteforge.engine import Cancelled, SpriteForge
from spriteforge.jobs.queue import CharacterTask, Handler, Job, JobCancelled, Outcome
from spriteforge.production import Production


def make_handler(forge: SpriteForge, production: Production | None = None) -> Handler:
    factory = production or Production(forge)

    def handle(
        job: Job, progress: Callable[[float, str], None], cancelled: Callable[[], bool]
    ) -> Outcome:
        def step(fraction: float, message: str) -> None:
            if cancelled():
                raise JobCancelled
            progress(fraction, message)

        request = job.request
        if isinstance(request, CharacterTask):
            step(0.05, "Começando")
            if request.kind == "analyze":
                spec = factory.canon.analyze(request.character_id)
                return {"character_id": spec.stable_id, "attributes": len(spec.attributes()),
                        "warnings": spec.warnings}
            if request.kind == "research":
                found = factory.canon.research(request.character_id, request.query)
                return {"character_id": request.character_id, "attributes": len(found.attributes),
                        "conflicts": len(found.conflicts), "notes": found.notes}
            return factory.compile(request.character_id, step)
        try:
            return forge.generate(request, progress, cancelled).asset_id
        except Cancelled as error:
            raise JobCancelled from error

    return handle
