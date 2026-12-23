from __future__ import annotations

import json
from typing import ClassVar

from spriteforge.adapters.base import Adapter
from spriteforge.compiler.bundle import Bundle
from spriteforge.contracts.models import AnimationSpec


class UnityAdapter(Adapter):
    """Atlases plus one JSON in Unity's conventions: y up, pivots from 0 to 1, time in seconds."""

    name: ClassVar[str] = "unity"
    title: ClassVar[str] = "Unity (atlas + JSON)"
    verified: ClassVar[str] = "Formato conferido por testes; ainda não aberto dentro da Unity."

    def export(self, bundle: Bundle) -> dict[str, bytes]:
        ident = bundle.manifest.character_id
        root = f"Assets/SpriteForge/{ident}"
        out: dict[str, bytes] = {}
        clips = []
        for folder, group in (("animations", bundle.animations()), ("vfx", bundle.effects())):
            for name, clip in group.items():
                image = f"{folder}_{name}.png"
                out[f"{root}/{image}"] = bundle.files[f"{folder}/{name}/{clip.atlas.image}"]
                height = bundle.image(f"{folder}/{name}/{clip.atlas.image}").shape[0]
                sprites = []
                for i, f in enumerate(clip.frames):
                    x, y, w, h = f.region
                    sprites.append({
                        "name": f"{name}_{i:02d}", "time": round(f.frame / clip.fps, 5),
                        "rect": {"x": x, "y": height - y - h, "width": w, "height": h},
                        "pivot": {"x": round(f.pivot[0] / w, 5), "y": round(1 - f.pivot[1] / h, 5)}})
                events = [
                    {"time": round(e.frame / clip.fps, 5), "functionName": "On" + "".join(
                        p.title() for p in e.type.split("_")), "stringParameter": e.target}
                    for e in (clip.events if isinstance(clip, AnimationSpec) else [])]
                clips.append({
                    "name": name, "kind": folder, "texture": image, "loop": clip.loop,
                    "length": round(clip.duration_frames / clip.fps, 5), "sprites": sprites,
                    "events": events})
        out[f"{root}/{ident}.spriteforge.json"] = json.dumps(
            {"character": ident, "clips": clips,
             "hitboxes": bundle.json("physics/hitboxes.json")["animations"],
             "hurtboxes": bundle.json("physics/hurtboxes.json")["animations"],
             "states": bundle.json("state_machine.json")}, indent=1).encode()
        out[f"{root}/license.json"] = bundle.files["license.json"]
        return out
