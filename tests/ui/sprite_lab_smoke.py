"""Optional browser smoke test: python tests/ui/sprite_lab_smoke.py (Playwright + Chromium).

Uses fake API responses and tiny generated test images, never edits actual assets.
Run alongside, not instead of, the backend's pytest suite.
"""
from __future__ import annotations

import io
import json
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src/spriteforge/api/static"


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/":
            self.path = "/index.html"
        elif self.path.startswith("/static/"):
            self.path = self.path[len("/static"):]
        super().do_GET()


def png() -> bytes:
    image = Image.new("RGBA", (64, 64))
    draw = ImageDraw.Draw(image)
    draw.rectangle((16, 10, 47, 56), fill="#b1373e")
    draw.rectangle((20, 12, 43, 32), fill="#e8b993")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def frame(label: str, index: int = 0, animation: str = "static") -> dict:
    return dict(name=label, index=index, animation=animation,
                direction="E" if animation != "static" else None,
                w=64, h=64, duration_ms=100, loop=True, pivot=[32, 55], hurtbox=[16, 10, 48, 56],
                hitbox=None, effects=[], metrics={})


def meta(asset_id: str, task: str, frames: list[dict], **extra: object) -> dict:
    return dict(asset_id=asset_id, name=asset_id, task=task, frames=frames, width=64, height=64,
                backend="procedural", model="fixture-only", model_license="Apache-2.0",
                style="pixel_art",
                seed=42, warnings=[], palette=["#b1373e"], request={"view": "side"},
                validation={"passed": True, "metrics": [], "failed_frames": []}, **extra)


def main() -> None:
    assets = {
        "fighter": meta("fighter", "character_animation",
                        [frame("idle_" + str(i), i, "idle") for i in range(12)]),
        "tile": meta("tile", "tileset", [frame("tile_0")], tileset={"layout": "seamless"}),
        "car": meta("car", "object", [frame("car_0")]),
        "fx": meta("fx", "vfx", [frame("fx_" + str(i), i, "effect") for i in range(3)]),
        "scene": meta("scene", "background", [frame("cena")]),
        "ui": meta("ui", "ui", [frame("ui_0")]),
    }
    genres = [
        dict(name="luta", title="Luta", view="side", size=128, animations=["idle", "attack"],
             directions=["E"], extras=1, example="lutador", painted=True),
        dict(name="rpg", title="RPG", view="topdown", size=64, animations=["idle", "walk"],
             directions=["S", "E", "N", "W"], extras=1, example="mago"),
        dict(name="corrida", title="Corrida", view="overhead", size=64, animations=[],
             directions=[], extras=1, example=""),
    ]
    caps = dict(
                animation_info=[dict(name=a, label=a, category="Base")
                                for a in ("idle", "walk", "attack")],
                genres=genres,
                backends=[dict(name=b, ready=True, neural=False) for b in ("kit", "procedural")],
                materials=["grass", "dirt"], physiques=[], gear=[], equipment={})
    requests: list[dict] = []
    errors: list[str] = []
    gallery_queries: list[str] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=STATIC))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    image = png()

    def route_api(route):
        url = urlsplit(route.request.url)
        path = url.path
        if path == "/v1/events":
            return route.fulfill(status=200, content_type="text/event-stream", body=": test\n\n")
        if "/files/" in path or path == "/v1/characters/fixture/card":
            return route.fulfill(content_type="image/png", body=image)
        if path == "/v1/capabilities":
            data = caps
        elif path == "/v1/contracts":
            data = {}
        elif path == "/v1/assets":
            gallery_queries.append(url.query)
            data = [dict(asset_id=k, name=k, task=v["task"], passed=True,
                         thumbnail="frames/" + v["frames"][0]["name"] + ".png")
                    for k, v in assets.items()]
        elif path.startswith("/v1/assets/"):
            data = assets[path.split("/")[3]]
        elif path == "/v1/characters/fixture":
            data = dict(stable_id="fixture", name="Personagem de teste", status="locked", revision=1,
                        sources=[dict(kind="character_card", name="card.png")], evidence=[],
                        prompt="lutador de teste")
        elif path == "/v1/characters/fixture/revisions":
            data = [1]
        elif path == "/v1/characters/fixture/validate":
            data = dict(passed=False, problems=["atlas corrompido (teste)"])
        elif path == "/v1/characters/fixture/assets":
            data = [assets["fighter"]]
        elif path in ("/v1/characters/fixture/animations", "/v1/characters/fixture/compile"):
            requests.append(route.request.post_data_json)
            data = dict(id="test-forge", status="succeeded", finished_at="2026-01-01T00:00:00Z")
        elif path == "/v1/genres/corrida/requests":
            data = [dict(task="object", prompt=part, view="overhead", backend="auto")
                    for part in ("carro", "pneu")]
        elif path == "/v1/jobs" and route.request.method == "POST":
            payload = route.request.post_data_json
            requests.append(payload)
            result_id = "tile" if payload["task"] == "tileset" else "car"
            if payload["task"] in ("fighter", "character_animation"):
                result_id = "fighter"
            data = dict(id="test", status="succeeded", asset_id=result_id)
        elif path == "/v1/learning/inspect":
            pixels = [255 if (x - 7.5) ** 2 + (y - 9) ** 2 <= 36 and y < 13 else 0
                      for y in range(16) for x in range(16)]
            data = dict(version=2, body="slime", pixels=pixels, side=16)
        elif path.startswith("/v1/learning"):
            history = []
            if path == "/v1/learning/train":
                requests.append(route.request.post_data_json)
                score = dict(hits=[15, 20, 17, 15, 19], mistakes=1, missed=13, false_positives=0)
                history.append(dict(candidate=score, previous=None, accepted=True, version=2,
                                    samples=348, reason="Aprovado na comparação", focus=["morcego"]))
            data = dict(active=2 if history else None, enabled=True, automatic=False, seen=0,
                        trigger=8, classes=["humanoide", "slime", "fantasma", "morcego", "quadrúpede"],
                        per_class=20, samples=348 if history else 0, running=False,
                        progress=int(bool(history)),
                        history=history,
                        message="Treino concluído" if history else "Pronto para treinar")
        elif path == "/api/v1/characters":
            requests.append(route.request.post_data_json)
            data = {"character": {"id": "fixture"}}
        else:
            data = []
        return route.fulfill(content_type="application/json", body=json.dumps(data))

    try:
        with sync_playwright() as pw:
            executable = os.environ.get("CHROMIUM_PATH")
            browser = pw.chromium.launch(executable_path=executable)
            page = browser.new_page(viewport={"width": 1440, "height": 950}, reduced_motion="reduce")
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.route("**/v1/**", route_api)
            page.route("**/api/v1/**", route_api)
            page.goto("http://127.0.0.1:" + str(server.server_port) + "/#/oficina")
            page.locator("#gallery button").first.wait_for()
            assert page.locator("#character [name=genre] option").count() == 4
            page.locator("#character [name=genre]").select_option("luta")
            page.locator("#backend").select_option("kit")
            assert page.locator("#body").is_visible()
            assert page.locator("#quick-preview").is_hidden()
            page.locator("#character [name=genre]").select_option("rpg")
            assert page.locator("#backend").input_value() == "auto"
            assert not page.locator("#body").is_visible()
            page.locator("#gallery [data-id=fighter]").click()
            page.locator("#viewer").wait_for()
            page.wait_for_function(
                'document.querySelector("#canvas").getContext("2d").getImageData(32,20,1,1).data[3] > 0'
            )
            assert page.locator("#frame-strip button").count() == 12
            page.locator("#forth").click()
            assert page.locator("#scrubber").input_value() == "1"
            page.locator("#zoom").select_option("2")
            assert page.locator("#canvas").evaluate("(n) => n.style.width") == "128px"
            page.locator("#backdrop").select_option("isometric")
            assert page.locator("#screen").get_attribute("data-backdrop") == "isometric"
            page.locator("#pivot-toggle input").check()
            page.locator("#toggle").click()
            page.locator("#sheet").wait_for(state="visible")
            page.wait_for_function('document.querySelector("#sheet").naturalWidth > 0')
            page.locator("#toggle").click()
            assert page.locator("#canvas").is_visible()
            assert page.locator("#arena").is_visible()
            assert page.locator("#frame-download").get_attribute("href").endswith("idle_1.png")
            page.locator("#gallery-type").select_option("tileset")
            assert page.locator("#gallery button").count() == 1
            page.locator("#gallery [data-id=tile]").click()
            page.locator("#repeat-toggle input").check()
            assert page.locator("#canvas").evaluate("(n) => n.width") == 192
            assert not page.locator("#arena").is_visible()
            page.locator("#gallery-type").select_option("")
            page.locator("#gallery-search").fill("car")
            assert page.locator("#gallery button").count() == 1
            page.locator("#gallery-search").fill("")
            page.locator("#character [name=genre]").select_option("corrida")
            assert page.locator("#character-style").is_visible()
            assert page.locator("#quick-preview").is_hidden()
            before, sent = len(gallery_queries), len(requests)
            page.locator("#character .primary").click()
            page.wait_for_function('document.querySelector("#asset-id").textContent === "car"')
            page.wait_for_function('document.querySelector("#job").hidden')
            assert requests[-1]["view"] == "overhead"
            assert len(requests) == sent + 2 and len(gallery_queries) == before + 1
            page.locator('[data-tab="item"]').click()
            page.locator("#item [name=task]").select_option("object")
            page.locator("#item [name=view]").select_option("overhead")
            page.locator("#item [name=directions]").select_option("8")
            page.locator("#item [name=prompt]").fill("nave espacial")
            page.locator("#item .primary").click()
            page.wait_for_function('document.querySelector("#job").hidden')
            assert len(requests[-1]["directions"]) == 8
            assert requests[-1]["view"] == "overhead"
            page.locator('[data-tab="tiles"]').click()
            page.locator("#tiles .primary").click()
            page.wait_for_function('document.querySelector("#asset-id").textContent === "tile"')
            page.wait_for_function('document.querySelector("#job").hidden')
            assert requests[-1]["task"] == "tileset"
            page.locator("#gallery [data-id=fighter]").click()
            page.wait_for_function('document.querySelector("#asset-id").textContent === "fighter"')
            page.locator("#zoom").select_option("fit")
            page.locator('[data-tab="character"]').click()
            page.locator("#character [name=genre]").select_option("rpg")
            page.locator("#character [name=prompt]").fill("Maga de manto vermelho")
            page.locator("#character [name=size]").select_option("256")
            page.locator("#character [name=eight]").check()
            before = len(gallery_queries)
            with page.expect_response("**/v1/jobs"):
                page.locator("#quick-preview").click()
            page.wait_for_function('document.querySelector("#job").hidden')
            character, job = requests[-2:]
            assert character["width"] == character["height"] == 64 and character["directions"] == ["S"]
            assert job["backend"] == character["backend"] == "procedural"
            assert job["profile"] == "fast" and job["animations"] == ["idle"]
            assert str(character["seed"]) == page.locator("#character [name=seed]").input_value()
            assert page.locator("#character [name=size]").input_value() == "256"
            assert page.locator("#character [name=eight]").is_checked()
            assert len(gallery_queries) == before + 1 and "compact=true" in gallery_queries[-1]
            page.evaluate("window.scrollTo(0,0)")
            if os.environ.get("EDEN_SCREENSHOT"):
                page.locator('[data-tab="character"]').click()
                page.locator("#character [name=genre]").select_option("rpg")
                page.evaluate("window.scrollTo(0,0)")
                page.screenshot(path=os.environ["EDEN_SCREENSHOT"], full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(100)
            if os.environ.get("EDEN_SCREENSHOT"):
                page.screenshot(path="sprite-lab-mobile.png", full_page=True)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
            # Card-to-character workflow: a failed validation is not a ready package.
            page.set_viewport_size({"width": 1440, "height": 950})
            page.evaluate('location.hash = "#/forja/fixture/criar"')
            page.locator("#view img.card-picture").wait_for()
            page.wait_for_function('document.querySelector("#view img.card-picture").naturalWidth > 0')
            page.evaluate('location.hash = "#/forja/fixture/animar"')
            page.get_by_text("Pacote com problemas: atlas corrompido (teste)").wait_for()
            assert page.get_by_role("button", name="Montar pacote").is_visible()
            assert page.locator('#view input[name="mode"][value="PRODUCTION"]').is_checked()
            game = page.locator("#view").get_by_label("Tipo de jogo")
            game.select_option("rpg")
            page.locator('#view input[name="mode"][value="CONSISTENT"]').check()
            assert not game.is_visible()
            with page.expect_response("**/v1/characters/fixture/compile"):
                page.get_by_role("button", name="Gerar animações").click()
            page.get_by_role("button", name="Gerar animações").wait_for()
            assert requests[-2]["genre"] == "luta" and requests[-2]["style"] == "anime"
            assert requests[-2]["animations"] is None
            page.locator('#rail a[href="#/aprendizado"]').click()
            page.get_by_text("Pronto para treinar").wait_for()
            page.locator("#learn-rounds").select_option("2")
            page.locator("#learn-start").click()
            page.get_by_text("86 de 100 personagens reconhecidos").wait_for()
            assert requests[-1] == {"rounds": 2}
            panel = page.locator(".practice")
            assert "null" not in panel.inner_text()
            assert "1 erro · 13 sem resposta" in panel.inner_text()
            page.locator("#learn-image").set_input_files(
                {"name": "sprite.png", "mimeType": "image/png", "buffer": image})
            page.get_by_text("v2 sugere slime.").wait_for()
            assert panel.locator("canvas").evaluate(
                'c => c.getContext("2d").getImageData(8, 8, 1, 1).data[3] === 255')
            if os.environ.get("EDEN_SCREENSHOT"):
                page.screenshot(path="sprite-lab-learning.png", full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
            assert not errors, errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    print("EDEN Sprite Lab smoke: passed")


if __name__ == "__main__":
    main()
