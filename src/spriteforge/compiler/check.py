"""Check a package file by file, the way an importer would need it."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spriteforge.compiler.bundle import Bundle
from spriteforge.contracts.schemas import problems
from spriteforge.domain.base import sha256_bytes
from spriteforge.storage.artifacts import NotFound
from spriteforge.storage.images import ImageRejected
from spriteforge.storage.paths import UnsafePath, safe_join

KINDS = {"character.json": "character-spec", "license.json": "license-manifest",
         "manifest.json": "asset-manifest", "state_machine.json": "state-machine",
         "hitboxes.json": "box-sheet", "hurtboxes.json": "box-sheet", "atlas.json": "atlas-manifest",
         "animation.json": "animation-spec", "vfx.json": "vfx-spec"}


def check(bundle: Bundle) -> list[str]:
    """Every problem found, in plain words. An empty list means the package is sound."""
    bad: list[str] = []
    for path, data in bundle.files.items():
        try:
            safe_join(Path.cwd(), path)
        except UnsafePath:
            return [f"{path}: unsafe path"]
        kind = KINDS.get(path.rpartition("/")[2])
        if kind:
            try:
                bad += [f"{path}: {p}" for p in problems(kind, bundle.json(path))]
            except ValueError as error:
                bad.append(f"{path}: not valid JSON: {error}")
        elif path.endswith(".png") and data[24:26] != b"\x08\x06":
            bad.append(f"{path}: not an 8-bit RGBA PNG")
    for path in ("manifest.json", "character.json", "license.json", "state_machine.json",
                 "physics/hitboxes.json", "physics/hurtboxes.json"):
        if path not in bundle.files:
            bad.append(f"{path}: missing")
    if bad:
        return bad
    manifest = bundle.manifest
    listed = {f.path: f.sha256 for f in manifest.files}
    for path, digest in listed.items():
        if path not in bundle.files:
            bad.append(f"{path}: listed but missing")
        elif sha256_bytes(bundle.files[path]) != digest:
            bad.append(f"{path}: the content does not match its hash")
    bad += [f"{p}: not in the manifest" for p in bundle.files if p not in {*listed, "manifest.json"}]
    if bad:
        return bad
    hit = bundle.json("physics/hitboxes.json")["animations"]
    hurt = bundle.json("physics/hurtboxes.json")["animations"]
    for folder, clips in (("animations", bundle.animations()), ("vfx", bundle.effects())):
        for name, clip in clips.items():
            base = f"{folder}/{name}"
            try:
                sheet = bundle.image(f"{base}/{clip.atlas.image}")
            except (NotFound, ImageRejected) as error:
                bad.append(f"{base}: {error}")
                continue
            height, width = sheet.shape[:2]
            widest, tallest = (max(f.region[i] for f in clip.frames) for i in (2, 3))
            for f in clip.frames:
                x, y, w, h = f.region
                if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
                    bad.append(f"{base}: tick {f.frame} is outside the atlas")
                elif folder == "animations" and not np.any(sheet[y:y + h, x:x + w, 3]):
                    bad.append(f"{base}: tick {f.frame} is empty")
                near = (-widest <= f.pivot[0] <= 2 * widest
                        and -tallest <= f.pivot[1] <= 2 * tallest)
                if folder == "animations" and not near:
                    bad.append(f"{base}: tick {f.frame} has a pivot far from the drawing")
    for name, spec in bundle.animations().items():
        boxes = {t["id"] for t in hit.get(name, [])}
        if not hurt.get(name):
            bad.append(f"animations/{name}: no hurtbox")
        for track in [*hit.get(name, []), *hurt.get(name, [])]:
            if track["end"] > spec.duration_frames:
                bad.append(f"animations/{name}: box {track['id']} outlives the animation")
        for event in spec.events:
            if event.type.startswith("hitbox") and event.target not in boxes:
                bad.append(f"animations/{name}: event names missing hitbox {event.target}")
            if event.type == "spawn_vfx" and event.target not in manifest.vfx:
                bad.append(f"animations/{name}: event names missing effect {event.target}")
    for name, state in bundle.json("state_machine.json")["states"].items():
        if state["animation"] not in manifest.animations:
            bad.append(f"state {name}: missing animation {state['animation']}")
    return bad
