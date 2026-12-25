"""A job must not replace the last working character before successful publication."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

from spriteforge.api.v1.routes_generate import list_assets
from spriteforge.config import Settings
from spriteforge.engine import SpriteForge
from spriteforge.jobs.queue import FINAL, Job, JobStatus, LocalJobQueue, Outcome
from spriteforge.jobs.worker import make_handler, prepare_render
from spriteforge.production import Production


def _factory(home: Path) -> Production:
    factory = Production(SpriteForge(Settings(home=home)))
    factory.canon.create(text="ninja azul com espada", character_id="ninja")
    factory.canon.approve("ninja")
    return factory


def _wait(queue: LocalJobQueue, job: Job) -> Job:
    until = time.monotonic() + 45
    while time.monotonic() < until:
        current = queue.get(job.id)
        if current.status in FINAL:
            return current
        time.sleep(0.01)
    raise AssertionError(queue.get(job.id))


def test_cancel_after_paint_keeps_the_package(tmp_path: Path) -> None:
    factory = _factory(tmp_path)
    base = factory.forge.generate(factory.animation_request("ninja", ["fight_idle"], size=48))
    version = factory.compile("ninja")["version"]
    recipe = tmp_path / "characters/ninja/render.json"
    before = recipe.read_bytes()
    draft, plan = prepare_render(factory, "ninja")
    request = draft.animation_request("ninja", ["light_punch"], size=64)
    assert factory.workspace.load_character("ninja").width == 48
    assert recipe.read_bytes() == before
    handler = make_handler(factory.forge, factory)
    drawn, release = threading.Event(), threading.Event()

    def pause(job: Job, progress: Callable[[float, str], None], cancel: Callable[[], bool]) -> Outcome:
        pending = handler(job, progress, cancel)
        drawn.set()
        release.wait(45)
        return pending

    queue = LocalJobQueue(tmp_path / "jobs", pause)
    try:
        job = queue.submit(request, plan=plan)
        assert drawn.wait(45)
        assert [a.asset_id for a in factory.workspace.list_assets()] == [base.asset_id]
        queue.cancel(job.id)
        release.set()
        assert _wait(queue, job).status == JobStatus.CANCELLED
    finally:
        release.set()
        queue.close()
    assert recipe.read_bytes() == before
    assert factory.workspace.load_character("ninja").width == 48
    assert [a.asset_id for a in factory.workspace.list_assets()] == [base.asset_id]
    assert not list((tmp_path / "cache").glob("render-*"))
    assert factory.compile("ninja")["version"] == version


def test_failed_save_can_retry_from_disk(tmp_path: Path) -> None:
    factory = _factory(tmp_path)
    factory.render_spec("ninja", size=48)
    draft, plan = prepare_render(factory, "ninja")
    request = draft.animation_request("ninja", ["light_punch"], size=64)
    queue = LocalJobQueue(tmp_path / "jobs", make_handler(factory.forge, factory))
    try:
        with patch.object(factory.workspace, "save_recipe", side_effect=OSError("disk full")):
            failed = _wait(queue, queue.submit(request, plan=plan))
        assert failed.status == JobStatus.FAILED and "disk full" in str(failed.error)
        assert "plan" not in failed.model_dump()
        assert not factory.workspace.list_assets()
        assert factory.workspace.load_character("ninja").width == 48
        assert not (tmp_path / "characters/ninja/versions/v2.json").exists()
    finally:
        queue.close()
    queue = LocalJobQueue(tmp_path / "jobs", make_handler(factory.forge, factory))
    try:
        done = _wait(queue, queue.retry(failed.id))
        assert done.status == JobStatus.SUCCEEDED and done.attempt == 2
        assert factory.workspace.load_character("ninja").width == 64
        assert '"plan"' not in (tmp_path / "jobs" / f"{done.id}.json").read_text("utf-8")
    finally:
        queue.close()


def test_render_sizes_stay_with_their_jobs_and_cache(tmp_path: Path) -> None:
    factory = _factory(tmp_path)
    small, first = prepare_render(factory, "ninja")
    a = small.animation_request("ninja", ["fight_idle"], size=48)
    big, second = prepare_render(factory, "ninja")
    b = big.animation_request("ninja", ["fight_idle"], size=64)
    assert not factory.workspace.character_exists("ninja")
    queue = LocalJobQueue(tmp_path / "jobs", make_handler(factory.forge, factory))
    try:
        jobs = [queue.submit(a, plan=first), queue.submit(b, plan=second)]
        done = [_wait(queue, job) for job in jobs]
        for job, expected in zip(done, [48, 64], strict=True):
            assert job.status == JobStatus.SUCCEEDED and job.asset_id
            assert factory.workspace.load_metadata(job.asset_id).width == expected
        assert factory.workspace.load_character("ninja").version == 2
        again = _wait(queue, queue.submit(a, plan=first))
        assert again.asset_id == done[0].asset_id and again.message == "Já estava pronto"
        active = factory.workspace.load_character("ninja")
        assert active.width == 48 and active.version == 3
        with patch.object(Path, "rglob", side_effect=AssertionError("scanned frame files")):
            compact = list_assets(factory.forge, limit=1, compact=True)
        full = list_assets(factory.forge)
        assert len(compact) == 1 and len(full) == 2
        assert compact[0]["asset_id"] == full[0]["asset_id"]
        assert compact[0]["thumbnail"] in full[0]["files"] and "files" not in compact[0]
    finally:
        queue.close()


def test_changed_card_cannot_be_published(tmp_path: Path) -> None:
    factory = _factory(tmp_path)
    draft, plan = prepare_render(factory, "ninja")
    request = draft.model_sheet_request("ninja", size=48)
    factory.canon.unlock("ninja")
    queue = LocalJobQueue(tmp_path / "jobs", make_handler(factory.forge, factory))
    try:
        job = _wait(queue, queue.submit(request, plan=plan))
        assert job.status == JobStatus.FAILED and "ficha mudou" in str(job.error)
        assert not factory.workspace.character_exists("ninja")
        assert not factory.workspace.list_assets()
    finally:
        queue.close()
