"""Connect the queue to the generation engine and to the character pipeline."""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import copy

from spriteforge.engine import Cancelled, SpriteForge
from spriteforge.jobs.queue import CharacterTask, Handler, Job, JobCancelled, Outcome, PendingAsset
from spriteforge.production import Production
from spriteforge.storage.results import ResultCache
from spriteforge.storage.staging import RenderPlan, RenderWorkspace

log = logging.getLogger("spriteforge.jobs")


def prepare_render(factory: Production, character_id: str) -> tuple[Production, RenderPlan]:
    """Build a request with synchronous validation, without replacing the live character."""
    plan = RenderPlan()
    if factory.canon.exists(character_id):
        plan.revision = factory.canon.get(character_id).revision
    draft = copy(factory.forge)
    draft.workspace = RenderWorkspace(factory.workspace, plan)
    return Production(draft, factory.canon), plan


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
            if request.kind == "repair":
                return factory.repair(
                    request.character_id, request.animation, request.frames, request.seed, step)
            return factory.compile(request.character_id, step)
        plan = job.plan.model_copy(deep=True) if job.plan else RenderPlan()
        workspace = RenderWorkspace(forge.workspace, plan)
        draft = copy(forge)
        draft.workspace = workspace
        results = ResultCache(draft)
        character_id = request.character_id

        def check_revision() -> None:
            if plan.revision is not None and character_id:
                current = factory.canon.get(character_id)
                if current.status != "locked" or current.revision != plan.revision:
                    raise ValueError("a ficha mudou na fila. Confira e solicite a geração novamente")

        try:
            step(0.0, "Preparando")
            check_revision()
            workspace.align_version()
            key = results.key(request)
            ready = results.get(key, request) if job.reuse else None
            if ready:
                asset_id = ready
                step(1.0, "Já estava pronto")
            else:
                asset_id = draft.generate(request, progress, cancelled).asset_id

            def publish() -> None:
                check_revision()
                workspace.publish(asset_id)
                if not ready:
                    try:
                        results.put(key, asset_id)
                    except OSError:
                        log.warning("could not cache %s", asset_id, exc_info=True)

            return PendingAsset(asset_id, publish, workspace.close)
        except Cancelled as error:
            workspace.close()
            raise JobCancelled from error
        except Exception:
            workspace.close()
            raise

    return handle
