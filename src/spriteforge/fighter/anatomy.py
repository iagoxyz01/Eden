"""A body on the table: one pose of any mix of parts, its skeleton, its measures and its balance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from spriteforge.domain.prompt import COLORS_PT
from spriteforge.fighter import kit
from spriteforge.fighter.assemble import Drawing
from spriteforge.fighter.hybrid import Part, _capsules, _spot, near_side
from spriteforge.fighter.keyposes import KEY_POSES, STAND_INS
from spriteforge.fighter.physique import DEFAULT, PHYSIQUES, Physique

BONES = (("head", "neck"), ("neck", "hips"), *(
    pair for s in "rl" for pair in (
        ("neck", f"shoulder_{s}"), (f"shoulder_{s}", f"elbow_{s}"), (f"elbow_{s}", f"wrist_{s}"),
        ("hips", f"hip_{s}"), (f"hip_{s}", f"knee_{s}"), (f"knee_{s}", f"ankle_{s}"))))
POSES = {
    "idle": "Guarda", "walk1": "Andar", "walk3": "Andar, passada", "dash": "Investida",
    "run1": "Correr", "run3": "Correr, passada", "backdash": "Esquiva para trás",
    "crouch": "Agachado", "jump_up": "Subindo no salto", "jump_top": "Alto do salto",
    "jump_down": "Caindo", "guard": "Defesa", "jab": "Soco fraco", "strong_1": "Preparo do soco",
    "strong_2": "Soco forte", "lunge": "Soco com avanço", "upper_2": "Uppercut",
    "chamber": "Joelho erguido", "side_kick": "Chute lateral", "high_kick": "Chute alto",
    "sweep": "Rasteira", "air_kick": "Voadora", "knee": "Joelhada", "axe_1": "Chute de machado",
    "tuck": "Mortal", "throw": "Arremesso", "ball_2": "Soltar energia", "hit_high": "Golpe na cabeça",
    "hit_low": "Golpe na barriga", "fall_1": "Queda", "lying": "Caído", "rise": "Levantando",
    "win": "Vitória", "taunt": "Provocação",
}
_ON_GROUND = 0.06  # what is drawn this close to the floor stands on it: the far foot is a bit higher
IN_THE_AIR = {
    "jump_up", "jump_top", "jump_down", "air_kick", "tuck", "backdash", "run3", "run6", "fall_1"}
# Colours that the text reader knows, as (with "cabelo", with "roupa", colour).
COLOURS = tuple((a, b, COLORS_PT[stem]) for a, b, stem in (
    ("branco", "branca", "branc"), ("preto", "preta", "pret"), ("cinza", "cinza", "cinza"),
    ("vermelho", "vermelha", "vermelh"), ("laranja", "laranja", "laranja"),
    ("amarelo", "amarela", "amarel"), ("dourado", "dourada", "dourad"), ("verde", "verde", "verde"),
    ("turquesa", "turquesa", "turquesa"), ("ciano", "ciano", "ciano"), ("azul", "azul", "azul"),
    ("roxo", "roxa", "roxo"), ("rosa", "rosa", "rosa"), ("marrom", "marrom", "marrom")))
SKINS = (("clara", "#f3c9a6"), ("bege", COLORS_PT["bege"]), ("negra", "#7a4a30"))
_IN_WORDS = {"head": "cabeça", "legs": "pernas"}


@dataclass(frozen=True)
class Balance:
    """Where the weight falls. ``over`` is how far it passes the feet, in body heights."""

    state: str  # "steady", "leaning" or "airborne"
    over: float
    centre: tuple[float, float]  # pixels of the picture
    support: tuple[float, float] | None  # left and right end of what stands on the floor


@dataclass(frozen=True)
class Study:
    drawing: Drawing
    joints: dict[str, tuple[float, float]]
    balance: Balance
    stand_in: str | None  # the pose shown when this body has no drawing of the one asked for


def study(
    body: str, pose: str, materials: Mapping[str, str], parts: Mapping[Part, str] | None = None,
) -> Study:
    """Draw one pose of a body, with parts of other bodies, and measure it."""
    if pose not in KEY_POSES:
        raise ValueError(f"unknown pose: {pose}")
    for name in (body, *(parts or {}).values()):
        if name not in PHYSIQUES or not kit.ready(name):
            raise ValueError(f"no drawings of this body: {name}")
    other = STAND_INS.get(pose)
    made = kit.paint(dict(materials), body, parts, poses=[p for p in (pose, other) if p])
    instead = other if pose not in made else None
    drawing = made[instead or pose]
    spots = {k: _spot(drawing, v) for k, v in drawing.joints.items()}
    ears = [spots[k] for k in ("ear_r", "ear_l") if k in spots] or [spots["nose"]]
    spots["head"] = _middle(*ears)
    spots["hips"] = _middle(spots["hip_r"], spots["hip_l"])
    return Study(drawing, spots, balance(drawing, PHYSIQUES[body], pose in IN_THE_AIR), instead)


def balance(drawing: Drawing, physique: Physique, airborne: bool = False) -> Balance:
    """The centre of mass of the pose against what touches the floor under it."""
    total, centre = 0.0, np.zeros(2)
    for _, _, a, b, radius in _capsules(drawing.joints, physique):
        mass = radius ** 2 * (float(np.hypot(*(b - a))) + 4 / 3 * radius)
        total += mass
        centre += (a + b) / 2 * mass
    centre /= total
    spot = _spot(drawing, centre)
    line = round(drawing.ground[1])
    touch = int(_ON_GROUND * drawing.scale)
    soles = np.nonzero((drawing.image[max(line - touch, 0):line + touch, :, 3] > 128).any(0))[0]
    if airborne or not len(soles):
        return Balance("airborne", 0.0, spot, None)
    ends = float(soles.min()), float(soles.max())
    left, right = ((x - drawing.ground[0]) / drawing.scale for x in ends)
    over = float(max(left - centre[0], centre[0] - right, 0.0))
    return Balance("leaning" if over > 0.02 else "steady", round(over, 3), spot, ends)


def measures(physique: Physique) -> dict[str, float]:
    """Proportions of a body, as fractions of its own height unless the name says otherwise."""
    body = physique.body
    return {"height": physique.height, "heads": round(1 / body.head, 1), "legs": body.legs,
            "arms": body.arm_length, "shoulders": body.shoulder_width, "bulk": body.bulk}


def in_words(
    body: str, parts: Mapping[Part, str], colours: Mapping[str, str] | None = None,
) -> str:
    """The text that asks the generator for this very body. ``hybrid.parts_of`` reads it back."""
    def named(name: str) -> str:
        if name == "pesado":  # "braço pesado" says how the arm feels, not whose it is
            return "gordo"
        label = PHYSIQUES[name].label.lower()
        return label.split()[0] if name in ("gigante", "alto") else label

    own = PHYSIQUES[body]
    borrowed = {k: v for k, v in parts.items() if v != body}
    text = {DEFAULT: "lutador", "feminino": "lutadora"}.get(body, f"lutador {named(body)}")
    if own.creature:
        text = f"lutador com corpo de {named(body)}"
    for part, word in _IN_WORDS.items():
        if part in borrowed:
            text += f", {word} de {named(borrowed[part])}"
    near, far = borrowed.get("arm_near"), borrowed.get("arm_far")
    if near and near == far:
        text += f", braços de {named(near)}"
    elif near and far:
        text += f", um braço de {named(near)} e o outro de {named(far)}"
    elif near:
        text += f", braço direito de {named(near)}"
    elif far:
        text += f", braço esquerdo de {named(far)}"
    looks = colours or {}
    skin = next((word for word, value in SKINS if value == looks.get("skin")), None)
    if skin and not own.creature:
        text += f", pele {skin}"
    for key, noun, which in (("hair", "cabelo", 0), ("cloth", "calça" if own.creature else "roupa", 1),
                             ("belt", "faixa", 1)):
        named_so = next((c[which] for c in COLOURS if c[2] == looks.get(key)), None)
        if named_so and not (key == "hair" and own.creature):
            text += f", {noun} {named_so}"
    return text


def sides(drawing: Drawing) -> dict[str, str]:
    """Which side of the skeleton is the arm near the viewer."""
    near = near_side(drawing.joints)
    return {"near": near, "far": {"r": "l", "l": "r"}[near]}


def _middle(*points: tuple[float, float]) -> tuple[float, float]:
    x, y = np.mean(points, 0)
    return float(x), float(y)
