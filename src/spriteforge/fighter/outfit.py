"""What people wear without being told: a policeman has boots and long sleeves, a suit has a tie.

The text wins over all of it. Every colour that it names stays, and "descalço" or "sem gravata" leaves
the piece out. What lies on the chest is drawn along the line from the hips to the neck of each pose.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np

from spriteforge.fighter.armour import chest_frame, chest_of, waist_line
from spriteforge.fighter.assemble import Drawing
from spriteforge.fighter.clothes import Piece
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import closed, grow, shrink
from spriteforge.fighter.physique import plain
from spriteforge.pixel.cleanup import Rgba

_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_BARE_FEET = r"muay ?thai|kickboxers?|surfistas?|judocas?|karatecas?|descalc[oa]s?|barefoot"
_WHITE = "#e9e6df"
_ARMS = [PARTS.index("arm_near") + 1, PARTS.index("arm_far") + 1]
BACKS = {"spin_2", "spin_3"}  # but the woman turns one step later


@dataclass(frozen=True)
class Kind:
    label: str
    words: str
    cloth: str | None = None  # None keeps the colour of the character
    pants: str | None = "#363646"  # None is the same as the cloth
    belt: str = "#2b2326"
    boots: str | None = "#33292a"
    sleeves: str | None = "cloth"  # "cloth", a colour, or None for bare arms
    front: tuple[str, ...] = ()


KINDS = [
    Kind("terno", r"ternos?|paletos?|smoking|blazers?|empresari[oa]s?|executiv[oa]s?|mafios[oa]s?|"
         r"detetives?|agente secret[oa]|espi(?:ao|a)|businessm[ae]n|gangsters?|mobsters?|detectives?",
         "#343748", None, "#1f1c22", "#241d1f", front=("shirt", "tie")),
    Kind("uniforme de polícia", r"polici(?:al|ais)|police\w*|xerifes?|sheriffs?|segurancas?",
         "#35548a", "#262e47", "#1d1b20", "#1f1d22", front=("badge",)),
    Kind("farda", r"soldad[oa]s?|militar(?:es)?|mercenari[oa]s?|fuzileir\w+|soldiers?|marines?|fardas?",
         "#5d6b45", "#4d5640", "#3a3326", "#3a3028"),
    Kind("jaleco", r"jalecos?|medic[oa]s?|cientistas?|doutora?|scientists?|lab coat", "#eceef0",
         "#46557a", "#eceef0", "#3a3436", front=("open",)),
    Kind("colete e camisa", r"coletes?|vests?|waistcoats?|cowboys?|cowgirl|vaqueir[oa]|pistoleir[oa]",
         None, "#465a86", "#4a3020", "#5e3f2c", _WHITE, ("shirt",)),
    Kind("roupa de pirata", r"pirat[ae]s?|corsari[oa]s?", "#8c2f3a", "#34303c", "#4a3020", "#3d2a22",
         "cloth", ("shirt",)),
    Kind("jaqueta", r"jaquetas?|casacos?|sobretudos?|motoqueir[oa]s?|motociclistas?|jackets?|"
         r"(?<!lab )coats?|bikers?", None, front=("open",)),
    Kind("moletom", r"moletom|moletons|agasalhos?|hoodies?|sweaters?|sueter(?:es)?", None),
    Kind("uniforme de jogo", r"jogador[ae]?s?|surfistas?|atletas?|(?:soccer|basketball) players?|"
         r"athletes?", None, "#e8e8ec", boots="#2a2830", sleeves=None),
    Kind("camiseta", r"camisetas?|camisas?|regatas?|blusas?|t.?shirts?|shirts?|tank tops?", None,
         "#465a86", boots="#33292a", sleeves=None),
]
NECKLACE = r"colar|colares|cordao|correntes? (?:de ouro|n[oa] pescoco)|necklaces?"
TIE = r"gravatas?|neckties?|tie"


@dataclass
class Worn:
    label: str = ""
    front: list[str] = field(default_factory=list)
    trousers: str | None = None
    necklace: bool = False


def asked(
    prompt: str, materials: dict[str, str], pieces: dict[Piece, str], named: Collection[str],
) -> Worn:
    """The clothes that go with the text. Changes ``materials`` and ``pieces`` where it says nothing."""
    text = plain(prompt)

    def says(words: str) -> bool:
        return bool(re.search(rf"\b(?:{words})\b", text)) and not re.search(rf"{_NO}(?:{words})\b", text)

    out = Worn(necklace=says(NECKLACE))
    kind = next((k for k in KINDS if says(k.words)), None)
    if kind is None:
        if says(TIE):
            out.front += ["shirt", "tie"]
        return out
    out.label, out.front = kind.label, list(kind.front)
    if kind.cloth and "cloth" not in named:
        materials["cloth"] = kind.cloth
    if "cape" not in named:
        materials["cape"] = kind.belt
    if "pants" not in named:
        out.trousers = kind.pants
    if kind.sleeves and not re.search(rf"{_NO}mangas?\b|regata|sleeveless", text):
        pieces.setdefault("sleeves", materials["cloth"] if kind.sleeves == "cloth" else materials.get(
            "shirt", kind.sleeves))
    if not kind.sleeves and "gloves" not in named:
        materials["gloves"] = materials["skin"]  # no bandage on the arms
    if kind.boots and not re.search(rf"\b(?:{_BARE_FEET})\b|{_NO}(?:botas?|sapatos?)\b", text):
        pieces.setdefault("shoes", materials["boots"] if "boots" in named else kind.boots)
    if says(TIE) and "tie" not in out.front:
        out.front = [*dict.fromkeys(["shirt", *(f for f in out.front if f != "open"), "tie"])]
    if "tie" in out.front and re.search(rf"{_NO}(?:{TIE})\b", text):
        out.front.remove("tie")
    return out


def wear(
    drawings: Mapping[str, Drawing], worn: Worn, materials: Mapping[str, str], body: str = "",
) -> dict[str, Drawing]:
    """Every pose with what lies on the chest. Nothing of it shows on a back."""
    parts = [*worn.front, *(["necklace"] if worn.necklace else [])]
    if not parts:
        return dict(drawings)
    backs = BACKS - {"spin_2"} if body == "feminino" else BACKS
    return {pose: d if pose in backs or d.stuff is None or d.limbs is None
            else _with(d, parts, materials) for pose, d in drawings.items()}


def _with(drawing: Drawing, parts: Collection[str], materials: Mapping[str, str]) -> Drawing:
    where = chest_of(drawing, reach=0.02)
    if where.sum() < 200:
        return drawing
    ink = (drawing.stuff == 0) & (drawing.limbs == 0)  # the folds inside the jacket
    where |= ink & shrink(grow(where, 13), 13)
    up, side, long = chest_frame(drawing)
    whole = grow(shrink(where, 9), 9) & (up > 0.25) & (up < 0.9)  # no scrap beside a hand
    seen = side[whole if whole.sum() > 200 else where]
    front, rear = (float(v) for v in np.quantile(seen, (0.97, 0.03)))
    where &= up < 0.97
    if drawing.joints["nose"][0] < drawing.joints["neck"][0]:
        front, rear = rear, front
    width = front - rear if abs(front - rear) > 0.04 else 0.04
    across = (side - rear) / width
    unit = abs(width)  # so that a line is as wide on every chest
    middle = 0.7 - 0.06 * np.sin(up * 3)
    off = (across - middle) * unit

    paint = partial(_front, parts=parts, materials=materials, up=up, off=off, long=long,
                    thick=2.6 / drawing.scale)
    assert drawing.limbs is not None
    arms = np.isin(drawing.limbs, _ARMS) & (up > waist_line(drawing)) & (up < 0.97)
    chest = closed(where | (arms & (across > -0.05) & (across < 1.05)), 9)
    return replace(drawing, image=paint(drawing.image, where),
                   front=(drawing.image, lambda image, whole: paint(image, whole & chest)))


def _front(
    before: Rgba, where: np.ndarray, *, parts: Collection[str], materials: Mapping[str, str],
    up: np.ndarray, off: np.ndarray, long: float, thick: float,
) -> Rgba:
    image = before.copy()
    light = before[..., :3].astype(np.float32).max(-1)
    lit = max(float(np.quantile(light[where], 0.7)), 1.0) if where.any() else 1.0
    shade = np.where(light < 0.62 * lit, 0.74, 1.0)

    def lay(mask: np.ndarray, colour: str, tone: np.ndarray | float = 1.0) -> None:
        base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        made = np.clip(base * np.asarray(tone * shade)[..., None], 0, 255)
        image[mask & where, :3] = made[mask & where].astype(np.uint8)

    if "shirt" in parts or "open" in parts:
        low = 0.5 if "shirt" in parts else 0.12
        half = np.interp(up, [low, 1.0], [0.0 if "shirt" in parts else 0.012, 0.062])
        gap = np.abs(off) - half
        lapel = (gap < 0.021 * np.clip((up - low) * 5, 0, 1)) & (up > low)
        lay(lapel, materials["cloth"], 0.8)
        lay(lapel & (gap > 0.021 * np.clip((up - low) * 5, 0, 1) - thick), materials["cloth"], 0.3)
        lay((gap < 0) & (up > low), materials.get("shirt", _WHITE))
        lay((np.abs(gap) < thick) & (up > low), "#221c26")
        if "shirt" in parts:  # it closes below the opening
            lay((np.abs(off) < thick * 0.8) & (up <= low), materials["cloth"], 0.35)
    if "tie" in parts:
        tie = materials.get("tie", "#a8262e")
        wide = np.interp(up, [0.5, 0.56, 0.86, 0.9, 0.98], [0.004, 0.017, 0.009, 0.015, 0.018])
        lay((np.abs(off) < wide + thick) & (up > 0.48), "#221c26")
        lay((np.abs(off) < wide) & (up > 0.5), tie)
        lay((np.abs(off) < wide) & (np.abs(up - 0.88) * long < thick), "#221c26")
    if "badge" in parts:
        away = np.hypot(off - 0.045, (up - 0.7) * long)
        lay(away < 0.0165, "#3a2a12")
        lay(away < 0.013, "#e8bd45")
        lay(away < 0.005, "#a87c22")
    if "necklace" in parts:
        colour = materials.get("necklace", "#e0ac35")
        drop = 0.97 - 0.27 * np.sqrt(np.clip(1 - (off / 0.075) ** 2, 0, 1))
        near = np.abs(up - drop) * long * np.sqrt(np.clip(1 - (off / 0.08) ** 2, 0.15, 1))
        on = np.abs(off) < 0.075
        turn = np.arctan2((0.97 - up) * long, off) * 0.075 / 0.0135
        bead = np.abs(turn - np.round(turn)) * 0.0135
        round_ = np.hypot(near, bead)
        lay(on & (round_ < 0.0085), "#2a1a12")
        lay(on & (round_ < 0.0058), colour)
        lay(on & (np.hypot(near, bead - 0.001) < 0.0022), colour, 1.35)
    return image
