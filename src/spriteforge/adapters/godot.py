from __future__ import annotations

import json
from collections.abc import Mapping
from typing import ClassVar

from spriteforge.adapters.base import Adapter
from spriteforge.compiler.bundle import Bundle
from spriteforge.contracts.models import AnimationSpec, VFXSpec

SCRIPT = '''extends Node2D
## Plays a SpriteForge character: sprites, hitboxes, hurtboxes and effects, tick by tick.
signal combat_event(type: String, target: String)
signal animation_done(animation: String)

const TICK := 1.0 / 60.0
@export var state := ""
var data: Dictionary
var tick := 0
var _clock := 0.0
var _hits: Array[Area2D] = []
var _hurts: Array[Area2D] = []
@onready var body: AnimatedSprite2D = $Body

func _ready() -> void:
	var folder := (get_script() as Script).resource_path.get_base_dir()
	data = JSON.parse_string(FileAccess.get_file_as_string(folder + "/character_data.json"))
	play(state if state else data.initial)

func play(name: String) -> void:
	state = name
	tick = 0
	_clock = 0.0
	_step()

## Follows the state machine: send conditions such as "input_light_punch" or "hit_light".
func send(condition: String) -> bool:
	for t in data.states[state].transitions:
		if t.condition == condition:
			play(t.to)
			return true
	return false

func clip() -> Dictionary:
	return data.clips[data.states[state].animation]

func _physics_process(delta: float) -> void:
	_clock += delta
	while _clock >= TICK:
		_clock -= TICK
		tick += 1
		if tick >= int(clip().length):
			if clip().loop:
				tick = 0
			else:
				var ended := state
				animation_done.emit(ended)
				if not send("animation_finished"):
					tick = int(clip().length) - 1
				return
		_step()

func _step() -> void:
	var c := clip()
	var shown := 0
	for i in c.frames.size():
		if tick >= int(c.frames[i].tick):
			shown = i
	body.animation = c.name
	body.frame = shown
	body.offset = Vector2(-c.frames[shown].pivot[0], -c.frames[shown].pivot[1])
	for e in c.events:
		if int(e.frame) == tick:
			combat_event.emit(e.type, e.target)
			if e.type == "spawn_vfx":
				_effect(e.target)
	_hits = _boxes(_hits, c.hitboxes, "Hitbox")
	_hurts = _boxes(_hurts, c.hurtboxes, "Hurtbox")

func _boxes(old: Array[Area2D], tracks: Array, group: String) -> Array[Area2D]:
	for area in old:
		area.queue_free()
	var made: Array[Area2D] = []
	for t in tracks:
		if tick < int(t.start) or tick >= int(t.end):
			continue
		var area := Area2D.new()
		area.name = group
		area.add_to_group(group.to_lower())
		var shape := CollisionShape2D.new()
		var box := RectangleShape2D.new()
		box.size = Vector2(t.w, t.h)
		shape.shape = box
		shape.position = Vector2(t.x + t.w / 2.0, t.y + t.h / 2.0)
		area.add_child(shape)
		add_child(area)
		made.append(area)
	return made

func _effect(id: String) -> void:
	if not data.vfx.has(id):
		return
	var sprite := AnimatedSprite2D.new()
	sprite.sprite_frames = $Effects.sprite_frames
	sprite.animation = id
	sprite.centered = false
	var pivots: Array = data.vfx[id].pivots
	var place := func(): sprite.offset = Vector2(-pivots[sprite.frame][0], -pivots[sprite.frame][1])
	place.call()
	sprite.frame_changed.connect(place)
	sprite.z_index = -1 if data.vfx[id].behind else 1
	add_child(sprite)
	sprite.animation_finished.connect(sprite.queue_free)
	sprite.play(id)
'''


def _resource(folder: str, clips: Mapping[str, AnimationSpec | VFXSpec]) -> str:
    external, parts, blocks = [], [], []
    for n, (name, clip) in enumerate(clips.items()):
        external.append(
            f'[ext_resource type="Texture2D" path="{folder}/{name}.png" id="t{n}"]')
        items = []
        for i, f in enumerate(clip.frames):
            x, y, w, h = f.region
            parts += [f'[sub_resource type="AtlasTexture" id="a{n}_{i}"]',
                      f'atlas = ExtResource("t{n}")', f"region = Rect2({x}, {y}, {w}, {h})", ""]
            items.append(f'{{\n"duration": {f.duration}.0,\n"texture": SubResource("a{n}_{i}")\n}}')
        blocks.append(f'{{\n"frames": [{", ".join(items)}],\n"loop": {str(clip.loop).lower()},\n'
                      f'"name": &"{name}",\n"speed": {clip.fps}.0\n}}')
    steps = len(external) + sum(len(c.frames) for c in clips.values()) + 1
    return "\n".join([f'[gd_resource type="SpriteFrames" load_steps={steps} format=3]', "", *external,
                      "", *parts, "[resource]", f"animations = [{', '.join(blocks)}]", ""])


class GodotAdapter(Adapter):
    """A scene that plays, with boxes, events and effects driven by the package's own data."""

    name: ClassVar[str] = "godot"
    title: ClassVar[str] = "Godot 4 (cena pronta)"
    verified: ClassVar[str] = "Cena aberta e jogada no Godot 4.4.1, sem tela."

    def export(self, bundle: Bundle) -> dict[str, bytes]:
        ident = bundle.manifest.character_id
        root = f"characters/{ident}"
        clips, effects = bundle.animations(), bundle.effects()
        machine = bundle.json("state_machine.json")
        hits = bundle.json("physics/hitboxes.json")["animations"]
        hurts = bundle.json("physics/hurtboxes.json")["animations"]
        out = {f"{root}/{folder}/{n}.png": bundle.files[f"{folder}/{n}/{c.atlas.image}"]
               for folder, group in (("animations", clips), ("vfx", effects))
               for n, c in group.items()}
        pixel = bundle.json(f"animations/{next(iter(clips))}/atlas.json")["pixel_art"]
        data = {
            "initial": machine["initial"], "states": machine["states"],
            "clips": {n: {
                "name": n, "length": c.duration_frames, "loop": c.loop,
                "frames": [{"tick": f.frame, "pivot": f.pivot} for f in c.frames],
                "events": [e.model_dump(mode="json") for e in c.events],
                "gameplay": c.gameplay and c.gameplay.model_dump(mode="json"),
                "root_motion": c.root_motion, "hitboxes": hits.get(n, []),
                "hurtboxes": hurts.get(n, [])} for n, c in clips.items()},
            "vfx": {n: {"pivots": [f.pivot for f in v.frames], "behind": v.behind}
                    for n, v in effects.items()}}
        out[f"{root}/character_data.json"] = json.dumps(data, indent=1).encode()
        out[f"{root}/body.tres"] = _resource("animations", clips).encode()
        out[f"{root}/effects.tres"] = _resource("vfx", effects).encode()
        out[f"{root}/character.gd"] = SCRIPT.encode()
        first = data["states"][data["initial"]]["animation"]
        out[f"{root}/character.tscn"] = (
            '[gd_scene load_steps=4 format=3]\n\n'
            '[ext_resource type="Script" path="character.gd" id="1"]\n'
            '[ext_resource type="SpriteFrames" path="body.tres" id="2"]\n'
            '[ext_resource type="SpriteFrames" path="effects.tres" id="3"]\n\n'
            f'[node name="Character" type="Node2D"]\n{"texture_filter = 1" + chr(10) if pixel else ""}'
            'script = ExtResource("1")\n\n'
            '[node name="Body" type="AnimatedSprite2D" parent="."]\n'
            f'sprite_frames = ExtResource("2")\nanimation = &"{first}"\ncentered = false\n\n'
            '[node name="Effects" type="AnimatedSprite2D" parent="."]\nvisible = false\n'
            'sprite_frames = ExtResource("3")\n').encode()
        out[f"{root}/license.json"] = bundle.files["license.json"]
        return out
