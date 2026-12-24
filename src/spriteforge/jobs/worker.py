"""Connect the queue to the generation engine and to the character pipeline."""

from __future__ import annotations

from collections.abc import Callable

from spriteforge.engine import Cancelled, SpriteForge
from spriteforge.jobs.queue import CharacterTask, Handler, Job, JobCancelled, Outcome
from spriteforge.production import Production
from spriteforge.storage.results import ResultCache


def make_handler(forge: SpriteForge, production: Production | None = None) -> Handler:
    factory = production or Production(forge)
    results = ResultCache(forge)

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
            if request.kind == "repair":
                return factory.repair(
                    request.character_id, request.animation, request.frames, request.seed, step)
            return factory.compile(request.character_id, step)
        try:
            step(0.0, "Preparando")
            key = results.key(request)
            if job.reuse and (ready := results.get(key, request)):
                progress(1.0, "Já estava pronto")
                return ready
            made = forge.generate(request, progress, cancelled).asset_id
            results.put(key, made)
            return made
        except Cancelled as error:
            raise JobCancelled from error

    return handle
