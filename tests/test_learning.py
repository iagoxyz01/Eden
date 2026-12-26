"""CPU practice, independent silhouette groups, promotion gates and card integration."""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from spriteforge.api.app import create_app
from spriteforge.config import Settings
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.intelligence.canon import Canon
from spriteforge.intelligence.ocr import Line, TextReader
from spriteforge.jobs.queue import LocalJobQueue
from spriteforge.learning.audit import audit_set, report
from spriteforge.learning.examples import CHECK, TRAIN_FROM, group, render_sample, reserved_set
from spriteforge.learning.lab import TRIGGER, LearningLab, suggest
from spriteforge.learning.practice import Progress, Score, State, confirm, decide, load_state, save_state
from spriteforge.learning.vision import LABELS, OTHER, WORDS, mirror, silhouette
from spriteforge.storage.artifacts import Workspace
from spriteforge.storage.images import Rgba, png_bytes


class Quiet(TextReader):
    name = "quiet"

    def available(self) -> tuple[bool, str]:
        return False, "offline"

    def read(self, image: Rgba) -> list[Line]:
        return []


def wait_for_lab(lab: LearningLab) -> None:
    until = time.monotonic() + 120
    while lab.status()["running"] and time.monotonic() < until:
        time.sleep(0.02)
    assert not lab.status()["running"]


def test_training_groups_and_image_guards() -> None:
    assert silhouette(np.zeros((48, 48, 4), np.uint8)) is None
    assert silhouette(np.full((48, 48, 4), 255, np.uint8)) is None
    rng = np.random.default_rng(10)
    assert silhouette(rng.integers(0, 256, (120, 90, 4), dtype=np.uint8)) is None
    samples = audit_set(1)
    assert len(samples) == len(LABELS)
    for data, _ in samples:
        assert group(data) == group(mirror(data))
        assert 64 <= group(data)[0] < TRAIN_FROM


def test_training_rejects_regressions_and_objects() -> None:
    good = Score(hits=[17] * OTHER, mistakes=0, missed=15, false_positives=0)
    assert decide(good, None)[0]
    assert not decide(good, good)[0]
    assert not decide(good.model_copy(update={"false_positives": 1}), None)[0]
    assert not decide(good.model_copy(update={"mistakes": 1, "missed": 14}), good)[0]
    lost = good.model_copy(update={"hits": [16, 19, 18, 17, 17], "missed": 13})
    assert not decide(lost, good)[0]
    assert decide(good.model_copy(update={"hits": [18] * OTHER, "missed": 10}), good)[0]


def test_second_comparison_rejects_a_lucky_promotion() -> None:
    first = reserved_set(1, 10, 0, 64, [], lambda _: None)
    # Same seed and mirrored exclusions must force six new silhouettes.
    second = reserved_set(1, 10, 0, 64, [(mirror(d), k) for d, k in first], lambda _: None)
    assert len({group(d) for d, _ in first + second}) == 2 * len(LABELS)
    assert all(group(d)[0] < 64 for d, _ in second)
    old = Score(hits=[34] * OTHER, mistakes=1, missed=29, false_positives=1)
    improved = Score(hits=[35] * OTHER, mistakes=1, missed=24, false_positives=0)
    assert confirm(improved, old)[0]
    assert not confirm(old, improved)[0]
    assert not confirm(improved.model_copy(update={"mistakes": 2, "missed": 23}), old)[0]
    assert not confirm(improved.model_copy(update={"false_positives": 2}), old)[0]
    lucky = Score(hits=[33, 37, 37, 23, 37], mistakes=2, missed=31, false_positives=0)
    assert not confirm(lucky, old)[0]


def test_real_training_and_card_review(tmp_path: Path) -> None:
    """Train real weights, inspect, reload, review and verify the prompt sent to the renderer."""
    app = create_app(Settings(home=tmp_path))
    with TestClient(app) as client:
        assert client.get("/v1/learning").json()["active"] is None
        assert client.post("/v1/learning/train", json={"rounds": 6}).status_code == 422
        # The first round may miss the strict bar; the examples it kept make the next one better.
        for done in range(1, 6):
            assert client.post("/v1/learning/train", json={"rounds": 1}).status_code == 202
            wait_for_lab(app.state.learning)
            state = load_state(tmp_path)
            assert len(state.history) == done
            if state.active:
                break
        assert state.active and state.history[-1].accepted
        assert all(group(bytes.fromhex(code))[0] >= TRAIN_FROM for code, _ in state.replay)
        score = state.history[-1].candidate
        assert score.correct + score.missed + score.mistakes == CHECK * OTHER
        assert score.false_positives == 0
        small = audit_set(1)
        for copies in (1, 50):
            audit = report(state.active, small * copies)
            assert audit["correct"] + audit["wrong"] + audit["abstained"] == copies * OTHER
            assert audit["objects"] == copies
        assert not app.state.forge.workspace.list_assets()
        info = client.get("/v1/learning").json()
        assert "weights" not in str(info) and "replay" not in info
        assert client.post("/v1/learning/rollback").status_code == 422
        assert client.post("/v1/learning/inspect", files={"file": b"bad"}).status_code == 422
        image = render_sample(1, 5)
        png = png_bytes(image)
        found = client.post("/v1/learning/inspect", files={"file": ("sprite.png", png)})
        assert found.json()["body"] == WORDS[1]
        canon = Canon(Workspace(tmp_path), Quiet())
        canon.create(character_id="jelly")
        canon.add_source("jelly", png, "jelly.png")
        draft = canon.analyze("jelly")
        body = draft.attributes()["body_type"]
        assert body.value == WORDS[1] and body.source == "inferred"
        assert draft.status == "draft" and design_from_prompt(draft.prompt).appearance.rig == "slime"
        canon.edit("jelly", {"body_type": "morcego"})
        assert canon.analyze("jelly").attributes()["body_type"].value == "morcego"
        canon.create(character_id="other", data={"species": "lobo"})
        canon.add_source("other", png, "wolf.png")
        assert "body_type" not in canon.analyze("other").attributes()
        canon.create(character_id="again")
        canon.add_source("again", png, "again.png")
        assert "body_type" in canon.analyze("again").attributes()
        options = {"enabled": False, "automatic": False}
        assert not client.post("/v1/learning/options", json=options).json()["enabled"]
        assert suggest(tmp_path, image) is None
        assert "body_type" not in canon.analyze("again").attributes()
        assert canon.analyze("jelly").attributes()["body_type"].value == "morcego"
    reloaded = load_state(tmp_path)
    assert not reloaded.enabled and reloaded.active == state.active
    assert reloaded.replay == state.replay  # neither inspecting nor importing teaches the network
    restored = state.active.model_copy(update={"version": state.active.version + 1})
    save_state(tmp_path, state.model_copy(update={"active": restored, "previous": state.active}))
    with TestClient(create_app(Settings(home=tmp_path))) as client:
        assert client.post("/v1/learning/rollback").json()["active"] == state.active.version
        assert load_state(tmp_path).active == state.active
    # A valid JSON file with inconsistent results must never feed the next training round.
    broken = state.history[-1].model_copy(update={"candidate": score.model_copy(update={"hits": []})})
    save_state(tmp_path, state.model_copy(update={"history": [broken]}))
    assert LearningLab(tmp_path).status()["blocked"]


def test_automatic_session_and_cancel(tmp_path: Path) -> None:
    entered, resume = threading.Event(), threading.Event()

    def slow(state: State, progress: Progress) -> State:
        entered.set()
        resume.wait(10)
        progress(0.5, "teste")
        return State(enabled=False)

    lab = LearningLab(tmp_path)
    queue = LocalJobQueue(tmp_path / "jobs", lambda job, progress, cancel: job.id)
    queue.on_asset = lab.generated
    try:
        lab.generated("first")
        assert lab.status()["seen"] == 0
        lab.configure(True, True)
        before = load_state(tmp_path)
        with patch("spriteforge.learning.lab.practice", side_effect=slow):
            for i in range(TRIGGER - 1):
                lab.generated(str(i))
                lab.generated(str(i))
            assert not lab.status()["running"]
            queue.submit(GenerationRequest(task="object", prompt="bola"))
            assert entered.wait(10)
            assert lab.status()["running"]
            lab.cancel()
            resume.set()
            wait_for_lab(lab)
        assert load_state(tmp_path) == before
        assert not lab.status()["error"]
    finally:
        resume.set()
        lab.close()
        queue.close()


def test_real_queue_triggers_one_round_without_modifying_assets(tmp_path: Path) -> None:
    def snapshots() -> dict[Path, bytes]:
        return {p: hashlib.sha256(p.read_bytes()).digest()
                for p in (tmp_path / "artifacts").rglob("*.png")}

    app = create_app(Settings(home=tmp_path))
    with TestClient(app) as client:
        options = {"enabled": True, "automatic": True}
        assert client.post("/v1/learning/options", json=options).json()["automatic"]
        for seed in range(TRIGGER):
            data = dict(task="object", backend="procedural", prompt="gema", seed=seed)
            job = client.post("/v1/jobs", json=data).json()
            until = time.monotonic() + 60
            while not job["finished_at"] and time.monotonic() < until:
                time.sleep(0.02)
                job = client.get("/v1/jobs/" + job["id"]).json()
            assert job["status"] == "succeeded"
        before = snapshots()
        assert len(before) >= TRIGGER
        until = time.monotonic() + 120
        lab = app.state.learning
        while not lab.status()["history"] and not lab.status()["error"] and time.monotonic() < until:
            time.sleep(0.05)
        wait_for_lab(lab)
        result = lab.status()
        assert len(result["history"]) == 1 and result["seen"] == 0
        assert snapshots() == before


def test_failure_never_replaces_a_checkpoint(tmp_path: Path) -> None:
    lab = LearningLab(tmp_path)
    lab.configure(True, True)
    before = load_state(tmp_path)
    with patch("spriteforge.learning.lab.practice", return_value=State(enabled=False)), patch(
        "spriteforge.learning.lab.save_state", side_effect=OSError("disk full")
    ):
        lab.start(1)
        wait_for_lab(lab)
    assert lab.status()["error"] and lab.state == before == load_state(tmp_path)
    lab.close()


def test_corrupt_checkpoint_is_preserved(tmp_path: Path) -> None:
    path = tmp_path / "learning" / "silhouettes.json"
    path.parent.mkdir()
    path.write_bytes(b"{")
    assert suggest(tmp_path, render_sample(1, 5)) is None
    with TestClient(create_app(Settings(home=tmp_path))) as client:
        assert client.get("/v1/learning").json()["blocked"]
        assert client.post("/v1/learning/train", json={}).status_code == 422
    assert path.read_bytes() == b"{"
