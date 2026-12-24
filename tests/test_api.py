from __future__ import annotations

import base64
import io
import json
import threading
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from spriteforge.api.app import create_app
from spriteforge.config import Settings
from spriteforge.datasets import check_manifest
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.jobs.queue import Job, JobCancelled, JobStatus, LocalJobQueue
from spriteforge.storage.images import png_bytes

V1 = "/api/v1"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(Settings(home=tmp_path))) as c:
        yield c


def finish(client: TestClient, body: dict[str, object]) -> dict[str, object]:
    response = client.post(f"{V1}/jobs", json=body)
    assert response.status_code == 202, response.text
    for _ in range(600):
        job = client.get(f"{V1}/jobs/{response.json()['id']}").json()
        if job["status"] not in ("queued", "running"):
            return dict(job)
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_information_routes(client: TestClient) -> None:
    assert client.get(f"{V1}/health").json()["status"] == "ok"
    caps = client.get(f"{V1}/capabilities").json()
    assert "walk" in caps["animations"] and len(caps["directions"]) == 8
    assert any(m["backend"] == "sdxl" for m in client.get(f"{V1}/models").json()["licenses"])
    assert "SpriteForge" in client.get("/").text


def test_character_job_and_files(client: TestClient) -> None:
    made = client.post(f"{V1}/characters", json={"prompt": "mago", "id": "m", "width": 32, "height": 32})
    assert made.status_code == 201
    assert client.post(f"{V1}/characters", json={"prompt": "x", "id": "m"}).status_code == 409
    assert client.get(f"{V1}/characters/m").json()["equipment"]["weapon"] == "staff"
    job = finish(client, {"task": "character_animation", "character_id": "m", "directions": ["S"]})
    assert job["status"] == "succeeded", job
    asset = job["asset_id"]
    assert client.post(f"{V1}/validate", json={"asset_id": asset}).json()["passed"]
    archive = zipfile.ZipFile(io.BytesIO(client.get(f"{V1}/assets/{asset}/zip").content))
    assert any(n.endswith(".tres") for n in archive.namelist())
    page = client.get(f"{V1}/assets/{asset}/play")
    assert page.headers["content-type"].startswith("text/html")
    data = json.loads(page.text.split('type="application/json">')[1].split("</script>")[0])
    (character,) = data["characters"]
    assert {f["a"] for f in character["frames"]} == set(character["labels"])
    assert {character["sheet"], character["floor"], *character["layers"]} == set(data["images"])
    assert client.get(f"{V1}/assets/none/play").status_code == 404
    assert client.get(f"{V1}/assets/{asset}/files/frames/idle_S_00.png").status_code == 200
    assert client.get(f"{V1}/assets").json()[0]["asset_id"] == asset
    mask = np.full((32, 32, 4), 255, np.uint8)
    redo = client.post(f"{V1}/regenerate", json={
        "asset_id": asset, "frames": ["idle_S_00"], "region": "mask",
        "mask_png_base64": base64.b64encode(png_bytes(mask)).decode()})
    assert redo.status_code == 200, redo.text


@pytest.mark.parametrize(("path", "code"), [
    ("/characters/nobody", 404), ("/jobs/nothing", 404), ("/assets/none", 404),
    ("/characters/..%2f..%2fetc", 404), ("/assets/x/files/..%2f..%2fsecret", 422)])
def test_bad_paths(client: TestClient, path: str, code: int) -> None:
    assert client.get(V1 + path).status_code == code


def test_bad_requests(client: TestClient) -> None:
    assert client.post(f"{V1}/jobs", json={"task": "object"}).status_code == 422
    assert client.post(f"{V1}/jobs", json={
        "task": "object", "prompt": "x", "surprise": 1}).status_code == 422
    assert client.post(f"{V1}/jobs", json={
        "task": "character_sprite", "character_id": "ghost"}).status_code == 404
    job = finish(client, {"task": "object", "prompt": "x", "backend": "nope"})
    assert job["status"] == "failed" and "nope" in str(job["error"])


def test_uploads_are_limited(client: TestClient) -> None:
    client.post(f"{V1}/characters", json={"prompt": "mago", "id": "m"})
    url = f"{V1}/characters/m/references"
    good = png_bytes(np.zeros((8, 8, 4), np.uint8))
    assert len(client.post(url, files={"file": ("../../x.png", good)}).json()["reference_hashes"]) == 1
    assert client.post(url, files={"file": ("x.png", b"not an image")}).status_code == 422
    big = b"0" * (Settings.max_upload_bytes + 1)
    assert client.post(url, files={"file": ("x.png", big)}).status_code == 422


def test_other_websites_cannot_write(client: TestClient) -> None:
    body = {"prompt": "mago"}
    evil = client.post(f"{V1}/characters", json=body, headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403
    same = client.post(f"{V1}/characters", json=body, headers={"Origin": "http://testserver"})
    assert same.status_code == 201


REQUEST = GenerationRequest(task="object", prompt="x")


def wait(queue: LocalJobQueue, job: Job, status: JobStatus) -> Job:
    for _ in range(200):
        if queue.get(job.id).status is status:
            return queue.get(job.id)
        time.sleep(0.01)
    raise AssertionError(f"{queue.get(job.id).status} instead of {status}")


def test_job_lifecycle(tmp_path: Path) -> None:
    release = threading.Event()

    def handler(job: Job, progress: object, cancelled: object) -> str:
        while not release.is_set():
            if cancelled():  # type: ignore[operator]
                raise JobCancelled
            time.sleep(0.005)
        return "asset"

    queue = LocalJobQueue(tmp_path, handler)
    running, waiting = queue.submit(REQUEST), queue.submit(REQUEST)
    wait(queue, running, JobStatus.RUNNING)
    assert queue.get(waiting.id).status is JobStatus.QUEUED
    assert queue.cancel(waiting.id).status is JobStatus.CANCELLED
    queue.cancel(running.id)
    wait(queue, running, JobStatus.CANCELLED)
    release.set()
    done = wait(queue, queue.submit(REQUEST), JobStatus.SUCCEEDED)
    assert done.asset_id == "asset" and done.finished_at
    queue.close()
    assert LocalJobQueue(tmp_path, handler).get(done.id).status is JobStatus.SUCCEEDED


def test_failed_and_interrupted_jobs(tmp_path: Path) -> None:
    def handler(job: Job, progress: object, cancelled: object) -> str:
        raise RuntimeError("boom")

    queue = LocalJobQueue(tmp_path, handler)
    failed = wait(queue, queue.submit(REQUEST), JobStatus.FAILED)
    assert failed.error == "RuntimeError: boom"
    queue.close()
    stale = Job(id="abc", request=REQUEST, status=JobStatus.RUNNING)
    (tmp_path / "abc.json").write_text(stale.model_dump_json(), "utf-8")
    assert LocalJobQueue(tmp_path, handler).get("abc").status is JobStatus.FAILED


def test_cache_does_not_return_an_incomplete_asset(client: TestClient, tmp_path: Path) -> None:
    request = {"task": "object", "prompt": "chave dourada", "width": 32, "height": 32,
               "backend": "procedural"}
    first = finish(client, request)
    assert first["status"] == "succeeded"
    folder = tmp_path / "artifacts" / str(first["asset_id"])
    frame = next((folder / "frames").glob("*.png"))
    original = frame.read_bytes()
    again = finish(client, request)
    assert again["asset_id"] == first["asset_id"] and again["message"] == "Já estava pronto"
    frame.unlink()
    repaired = finish(client, request)
    assert repaired["status"] == "succeeded"
    assert frame.read_bytes() == original and repaired["message"] != "Já estava pronto"


def test_cache_redraws_an_invalid_character_snapshot(client: TestClient, tmp_path: Path) -> None:
    response = client.post(f"{V1}/characters", json={
        "id": "cached", "prompt": "mago azul", "width": 32, "height": 32})
    assert response.status_code == 201
    request = {"task": "character_sprite", "character_id": "cached",
               "directions": ["S"], "backend": "procedural"}
    first = finish(client, request)
    assert first["status"] == "succeeded"
    snapshot = tmp_path / "artifacts" / str(first["asset_id"]) / "character.json"
    document = json.loads(snapshot.read_text("utf-8"))
    document["prompt"] = "another character"
    snapshot.write_text(json.dumps(document), "utf-8")
    repaired = finish(client, request)
    assert repaired["status"] == "succeeded" and repaired["message"] != "Já estava pronto"
    assert json.loads(snapshot.read_text("utf-8"))["prompt"] == "mago azul"


def test_corrupt_job_record_does_not_block_recovery(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text('{"status":', "utf-8")
    interrupted = Job(id="old", request=REQUEST, status=JobStatus.RUNNING)
    (tmp_path / "old.json").write_text(interrupted.model_dump_json(), "utf-8")
    queue = LocalJobQueue(tmp_path, lambda job, progress, cancelled: "asset")
    try:
        assert queue.get("old").status is JobStatus.FAILED
        assert [job.id for job in queue.recent()] == ["old"]
        assert broken.read_text("utf-8") == '{"status":'
        assert wait(queue, queue.submit(REQUEST), JobStatus.SUCCEEDED).asset_id == "asset"
        assert not list(tmp_path.glob("*.tmp"))
    finally:
        queue.close()


def test_cancel_during_last_uninterruptible_operation(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()

    def handler(job: Job, progress: object, cancelled: object) -> str:
        entered.set()
        release.wait(5)
        return "asset"

    queue = LocalJobQueue(tmp_path, handler)
    try:
        job = queue.submit(REQUEST)
        assert entered.wait(5)
        queue.cancel(job.id)
        release.set()
        assert wait(queue, job, JobStatus.CANCELLED).asset_id is None
    finally:
        release.set()
        queue.close()


def test_genre_routes(client: TestClient) -> None:
    caps = client.get(f"{V1}/capabilities").json()
    assert {"luta", "corrida", "rpg"} <= {g["name"] for g in caps["genres"]}
    assert len(caps["animation_info"]) == len(caps["animations"])
    made = client.post(f"{V1}/characters", json={
        "prompt": "lutador", "id": "k", "view": "side", "genre": "luta", "directions": ["E"],
        "width": 48, "height": 48})
    assert made.status_code == 201, made.text
    wanted = client.get(f"{V1}/genres/luta/requests", params={"character_id": "k"}).json()
    assert wanted[0]["task"] == "character_animation" and len(wanted[0]["animations"]) > 50
    assert finish(client, wanted[1])["status"] == "succeeded"
    assert client.get(f"{V1}/genres/nada/requests").status_code == 422
    assert client.post(f"{V1}/characters", json={"prompt": "x", "genre": "nada"}).status_code == 422


def test_delete_and_restore(client: TestClient) -> None:
    client.post(f"{V1}/characters", json={"prompt": "mago", "id": "m", "width": 32, "height": 32})
    job = {"task": "character_animation", "character_id": "m", "directions": ["S"]}
    first = finish(client, {**job, "animations": ["idle"]})["asset_id"]
    second = finish(client, {**job, "animations": ["walk"]})["asset_id"]

    assert client.delete(f"{V1}/assets/{first}").status_code == 204
    assert client.get(f"{V1}/assets/{first}").status_code == 404
    assert client.get(f"{V1}/characters/m").status_code == 200  # the second asset still uses it
    assert client.delete(f"{V1}/assets/{second}").status_code == 204
    assert client.get(f"{V1}/characters/m").status_code == 404
    assert client.get(f"{V1}/assets").json() == []

    assert client.post(f"{V1}/assets/{second}/restore").json()["asset_id"] == second
    assert client.get(f"{V1}/characters/m").status_code == 200
    assert client.delete(f"{V1}/characters/m").json() == {"assets": 1}
    assert client.delete(f"{V1}/trash").json() == {"removed": 2}
    assert client.post(f"{V1}/assets/{second}/restore").status_code == 404
    assert client.delete(f"{V1}/assets/{first}").status_code == 404


def test_collection_keeps_reading_apart_from_training(tmp_path: Path) -> None:
    picture = io.BytesIO()
    Image.new("RGB", (40, 30), "red").save(picture, "PNG")
    text = "O centro de gravidade cai sobre o pé de apoio.\nA mão volta para a guarda."
    with TestClient(create_app(Settings(home=tmp_path))) as http:
        def add(name: str, data: bytes) -> dict[str, Any]:
            answer = http.post("/v1/library", files={"file": (name, data)})
            assert answer.status_code == 201
            return dict(answer.json())

        book, art = add("peso.txt", text.encode()), add("folha.png", picture.getvalue())
        assert (book["purpose"], art["purpose"]) == ("knowledge", "reference")
        assert add("outra.png", picture.getvalue())["id"] == art["id"]  # the same bytes are one item
        found = http.get("/v1/library/search", params={"q": "Gravidades apoio"}).json()
        assert found[0]["item"] == book["id"] and "pé de apoio" in found[0]["text"]
        assert http.get("/v1/library/search", params={"q": "gravidade dragão"}).json() == []

        assert http.get("/v1/library/training-set").status_code == 422
        notes = {"purpose": "training", "source": "meu caderno", "author": "eu", "license": "own-work",
                 "training_allowed": True, "title": "Folha"}
        told = http.put(f"/v1/library/{art['id']}", json=notes).json()
        assert told["problems"] == ["ninguém conferiu ainda"]
        http.put(f"/v1/library/{art['id']}", json={**notes, "reviewed": True})
        http.put(f"/v1/library/{book['id']}", json={
            **notes, "reviewed": True, "license": "all-rights-reserved"})
        pack = zipfile.ZipFile(io.BytesIO(http.get("/v1/library/training-set").content))
        pack.extractall(tmp_path / "set")
        entries, wrong = check_manifest(tmp_path / "set" / "dataset_manifest.jsonl")
        assert [e.asset_id for e in entries] == [art["id"]] and not wrong
        small = http.get(f"/v1/library/{art['id']}/file?small=true")
        assert small.headers["content-type"] == "image/webp"
        assert http.delete(f"/v1/library/{art['id']}").status_code == 204
        assert [i["id"] for i in http.get("/v1/library").json()["items"]] == [book["id"]]
        assert http.get("/v1/library/lib_nada/file").status_code == 404


def test_studio_serves_the_sdk_and_the_export_screens(tmp_path: Path) -> None:
    with TestClient(create_app(Settings(home=tmp_path))) as http:
        sdk = http.get("/v1/sdk/python")
        assert sdk.status_code == 200 and "class SpriteForgeClient" in sdk.text
        assert "spriteforge_client.py" in sdk.headers["content-disposition"]
        page = http.get("/").text
        assert "#/exportar" in page and "#/integracao" in page
        assert "export async function integrate" in http.get("/static/deliver.js").text


def test_the_api_offers_the_painted_haircuts(client: TestClient) -> None:
    bodies = {b["name"]: b for b in client.get("/v1/capabilities").json()["physiques"]}
    assert {"name": "careca", "label": "Careca"} in bodies["atletico"]["heads"]
