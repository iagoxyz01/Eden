"""Other heads for the painted bodies: haircuts, masks and hats that a text can ask for.

A head is one drawing seen from the side. It goes onto the neck of every pose, turned the way that
the pose looks, so the face and the hair stay the same in all of the frames.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS, turned_head
from spriteforge.fighter.masks import closed, grow, shrink
from spriteforge.fighter.physique import Physique, is_woman, plain

FOLDER = Path(__file__).parent.parent / "data" / "fighter_heads"
OWN = "own"  # the head that the body was painted with
_FLAGS = tuple(MADE_OF.index(k) for k in ("skin", "hair", "cloth"))
HEAD = PARTS.index("head") + 1
# bodies painted with a beard over the neck, which has to be drawn under any other head: half its width
_HIDDEN_NECK = {"baixinho": 0.045}

# style -> its name and the words that ask for it; the first match wins
STYLES: dict[str, tuple[str, str]] = {
    "ninja": ("Capuz de ninja", r"mascara (?:de )?ninja|capuz ninja|ninja mascarad\w+|"
              r"ninja (?:mask|hood)"),
    "kasa": ("Chapéu de palha", r"chapeu (?:de palha|japones|conico|chines)|kasa|straw hat"),
    "careca": ("Careca", r"carecas?|calv[oa]|cabeca raspada|sem cabelo|bald|shaved head"),
    "moicano": ("Moicano", r"moicano|punk|mohawk"),
    "espetado": ("Cabelo espetado", r"(?:cabelos? )(?:\w+ ){0,2}?(?:espetad|arrepiad)[oa]s?|spiky hair"),
    "topete": ("Topete", r"topete|pompadour|rockabilly"),
    "dreads": ("Dreads", r"dreads?|dreadlocks|rastafari"),
    "afro": ("Black power", r"black power|afro|cabelo (?:crespo|cacheado)|curly hair"),
    "chiquinhas": ("Maria-chiquinha", r"marias?.chiquinhas?|chiquinhas|twin ?tails|pigtails"),
    "coques": ("Dois coques", r"(?:dois|2) coques|coques|odango|double buns?|two buns"),
    "tranca": ("Trança", r"trancas?|trancad[oa]|braid(?:ed|s)?"),
    "chanel": ("Chanel", r"chanel|bob cut"),
    "coque": ("Coque de samurai", r"coque|topknot|chonmage|samurais?|man bun"),
    "rabo": ("Rabo de cavalo", r"rabo de cavalo|ponytail"),
    "longo": ("Cabelo comprido", r"(?:cabelos? |cabeleira )(?:\w+ ){0,2}?(?:long[oa]s?|comprid[oa]s?|"
              r"solto)|cabelud[oa]|long (?:\w+ )?hair"),
    "bandana": ("Faixa na cabeça", r"bandana|faixa (?:\w+ )?na (?:cabeca|testa)|headband"),
    "curto": ("Cabelo curto", r"(?:cabelos? )(?:\w+ ){0,2}?(?:curt[oa]s?|raspad[oa]s?)|corte militar|"
              r"short (?:\w+ )?hair|buzz ?cut|crew cut"),
}

# Strong and heavy bodies that also play a woman, with the heads of the agile one this much larger.
_SISTER = {"gigante": 1.0, "pesado": 1.1}
SHE = "mulher_"
STYLES |= {SHE + k: (f"Rosto de mulher, {name.lower()}", r"(?!)") for k, (name, _) in STYLES.items()}


@lru_cache
def _notes() -> dict[str, dict[str, object]]:
    path = FOLDER / "heads.json"
    return dict(json.loads(path.read_text("utf-8"))) if path.is_file() else {}


def styles(body: str) -> list[str]:
    """The heads that are drawn for a body."""
    return [s for s in STYLES if "_".join(_drawn_as(body, s)) in _notes()]


def _drawn_as(body: str, style: str) -> tuple[str, str]:
    """The body and the style under which a head is kept."""
    return ("feminino", style[len(SHE):]) if style.startswith(SHE) and body in _SISTER else (body, style)


def of_woman(head: str | None) -> bool:
    return bool(head and head.startswith(SHE))


def chosen(body: str, text: str, asked: str | None = None) -> str | None:
    """The head to draw: the one asked for by name, or else the one that the text describes."""
    if asked == OWN:
        return None
    if asked and asked not in styles(body):
        known = ", ".join(styles(body)) or "só a dele"
        raise ValueError(f"este corpo não tem a cabeça {asked!r}; há: {known}")
    return asked or style_of(text, body)


def style_of(text: str, body: str) -> str | None:
    """The head that a text asks for, among those drawn for this body."""
    clean = plain(text)
    if body in _SISTER and is_woman(text):
        return SHE + (style_of(text, "feminino") or "longo")
    drawn = styles(body)
    if "ninja" in drawn and re.search(r"\b(?:ninjas?|shinobi)\b", clean) and not re.search(
            r"cabelo|hair|careca|bald", clean):  # a hood would hide the hair that was asked for
        return "ninja"
    found = next((s for s, (_, words) in STYLES.items()
                  if s in drawn and re.search(rf"\b(?:{words})\b", clean)), None)
    if body in _HIDDEN_NECK and found == "careca" and re.search(r"\b(?:barba|barbud[oa]|beard)", clean):
        return None  # that is how it was painted
    girl = r"\b(?:menina|menininha|garotinha|girl)s?\b"
    if not found and body == "crianca" and re.search(girl, clean):
        return "chanel"  # the child was painted as a boy
    return found


def load(body: str, style: str) -> Drawing:
    kept = "_".join(_drawn_as(body, style))
    note: Mapping[str, object] = _notes()[kept]
    zoom = _SISTER[body] if of_woman(style) else 1.0
    path = FOLDER / kept
    with Image.open(path.with_suffix(".webp")) as image, Image.open(path.with_suffix(".png")) as map_:
        parts = np.asarray(map_)
        joints = note["joints"]
        ground = note["ground"]
        assert isinstance(joints, dict) and isinstance(ground, list)
        return Drawing(np.asarray(image.convert("RGBA")), (float(ground[0]), float(ground[1])),
                       float(str(note["scale"])) / zoom,
                       {k: np.array(v) * zoom for k, v in joints.items()},
                       np.where(parts >> 4, HEAD, 0).astype(np.uint8), stuff=parts & 15)


def wear(drawings: Mapping[str, Drawing], physique: Physique, head: Drawing) -> dict[str, Drawing]:
    """Every pose with another head. What an arm holds before the face stays before it."""
    assert head.stuff is not None
    # Each kind of stuff travels in its own colour, so that turning the head cannot blend two into
    # a third: red skin, green hair, blue cloth, white for a band.
    flags = [np.isin(head.stuff, (k, MADE_OF.index("belt"))) * 255 for k in _FLAGS]
    kinds = replace(head, image=np.dstack([*flags, head.image[..., 3]]).astype(np.uint8))
    away = _mirrored(head), _mirrored(kinds)
    return {pose: _worn(drawing, physique, *(away if _looks_back(drawing) else (head, kinds)))
            for pose, drawing in drawings.items()}


def _stuff_of(flags: np.ndarray) -> np.ndarray:
    seen = flags[..., :3]
    kind = np.array(_FLAGS)[seen.argmax(-1)]
    return np.asarray(np.where(seen.max(-1) < 100, 0, np.where(
        seen.min(-1) > 127, MADE_OF.index("belt"), kind)))


def _near(mask: np.ndarray, reach: int) -> np.ndarray:
    return grow(mask, 2 * reach + 1)


def _looks_back(drawing: Drawing) -> bool:
    at = drawing.joints
    ears = [at[k][0] for k in ("ear_r", "ear_l") if k in at]
    return float(at["nose"][0]) < float(sum(ears) / len(ears))


def _mirrored(head: Drawing) -> Drawing:
    assert head.limbs is not None
    return replace(head, image=head.image[:, ::-1], limbs=head.limbs[:, ::-1],
                   ground=(head.image.shape[1] - 1 - head.ground[0], head.ground[1]),
                   joints={k: v * np.array([-1, 1, 1][:len(v)]) for k, v in head.joints.items()})


def _nape(
    drawing: Drawing, ground: tuple[float, float], x: np.ndarray, y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The back of the neck, under the ear, which belongs to the body and stays when the head goes,
    and where the old chin is, which must go."""
    at, scale = drawing.joints, drawing.scale
    ears = [k for k in ("ear_r", "ear_l") if k in at]
    if not ears:
        none = np.zeros(x.shape, dtype=bool)
        return none, none
    ear = np.mean([at[k][:2] for k in ears], axis=0)
    ahead = at["nose"][:2] - ear
    ahead = ahead / max(float(np.hypot(*ahead)), 1e-6)
    down = np.array([ahead[1], -ahead[0]])
    if down @ (at["neck"][:2] - ear) < 0:
        down = -down
    away = np.dstack([(x - ground[0]) / scale - ear[0], (ground[1] - y) / scale - ear[1]])
    back = (away @ down > 0.01) & (away @ down < 0.14) & (away @ ahead < 0.03) & (away @ ahead > -0.14)
    return np.asarray(back), np.asarray((away @ ahead > 0.048) & (away @ down < 0.1))


def _draw_neck(
    image: np.ndarray, limbs: np.ndarray, stuff: np.ndarray, face: np.ndarray,
    joints: Mapping[str, np.ndarray], half: float, ground: tuple[float, float], scale: float,
) -> None:
    """Draws the neck from the collar to under the jaw, behind the face and the arms, for a body that
    never had one. The collar, torn where the beard lay on it, gets one clean line."""
    def spot(name: str) -> np.ndarray:
        return np.array([ground[0] + joints[name][0] * scale, ground[1] - joints[name][1] * scale])

    skin, wide = MADE_OF.index("skin"), half * scale
    y, x = np.mgrid[: image.shape[0], : image.shape[1]]
    nose = spot("nose")
    ear = np.mean([spot(k) for k in ("ear_r", "ear_l") if k in joints], axis=0)
    top, base = ear * 0.72 + nose * 0.28, spot("neck")
    trunk = (limbs == 0) & (image[..., 3] > 127)
    cloth = trunk & (stuff != skin) & shrink(trunk, 7)
    ys, xs = np.nonzero(cloth)
    shift = -0.35
    if len(xs):  # a body that lies back or rolls up has its collar beside the joint
        nearest = np.hypot(xs - base[0], ys - base[1]).argmin()
        gap = np.array([xs[nearest], ys[nearest]]) - base
        ahead = float(gap[0] * np.sign(nose[0] - ear[0]))
        if np.hypot(*gap) > 1.3 * wide or ahead > 0.3 * wide:
            base, shift = np.array([xs[nearest], ys[nearest]], dtype=float), 0.2 if ahead > 0 else 0.9
    up = (top - base) / max(float(np.hypot(*(top - base))), 1e-6)
    out = np.array([-up[1], up[0]])
    out = -out if out @ (nose - ear) < 0 else out
    base = base + out * wide * shift
    edge = [(-1.2, -0.7), (0.0, -1.05), (None, -0.95), (None, 0.95), (0.0, 1.2), (-1.4, 1.1)]
    points = [(top if along is None else base + up * wide * along) + out * wide * aside
              for along, aside in edge]
    mask = Image.new("L", (image.shape[1], image.shape[0]))
    ImageDraw.Draw(mask).polygon([(float(px), float(py)) for px, py in points], fill=255)
    zone = np.asarray(mask) > 127
    height = (x - base[0]) * up[0] + (y - base[1]) * up[1]
    aside = np.abs((x - base[0]) * out[0] + (y - base[1]) * out[1])
    middle = (base + top) / 2
    around = np.hypot(x - middle[0], y - middle[1]) < 3 * wide
    even = np.asarray(Image.fromarray((trunk * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.011 * scale))) > 127
    high = (height > 0.12 * wide) & (aside < 3 * wide)
    torn = (limbs == 0) & around & (high | (stuff == skin) | trunk & ~even)
    image[torn] = 0
    limbs[torn] = stuff[torn] = 0
    notch = even & around & ~high & (image[..., 3] < 128) & (limbs == 0)
    if notch.any() and (cloth & around).any():
        image[notch] = (*np.median(image[cloth & around][:, :3], axis=0).round().astype(np.uint8), 255)
        stuff[notch] = MADE_OF.index("cloth")
    solid = image[..., 3] > 127
    whole = solid | zone
    whole |= closed(whole, 2 * round(0.012 * scale) + 1) & _near(zone, round(0.02 * scale))
    bare = whole & ~solid
    tone = np.median(image[face & (stuff == skin)][:, :3], axis=0) * (0.86, 0.77, 0.72)
    image[bare] = (*tone.round().astype(np.uint8), 255)
    collar = _near(solid & (limbs == 0), 1)
    image[bare & (~shrink(whole, 5) | collar), :3] = (38, 24, 30)
    limbs[bare], stuff[bare] = HEAD, skin


def _worn(drawing: Drawing, physique: Physique, head: Drawing, kinds: Drawing) -> Drawing:
    margin = round(0.35 * drawing.scale)
    pad = ((margin, margin), (margin, margin))
    image = np.pad(drawing.image, (*pad, (0, 0)))
    assert drawing.limbs is not None and drawing.stuff is not None
    limbs, stuff = np.pad(drawing.limbs, pad), np.pad(drawing.stuff, pad)
    ground = (drawing.ground[0] + margin, drawing.ground[1] + margin)
    size = (image.shape[1], image.shape[0])
    face = turned_head(head, physique, drawing.joints, ground, drawing.scale, size)
    kind = turned_head(kinds, physique, drawing.joints, ground, drawing.scale, size)
    old = (limbs == HEAD) | (stuff == MADE_OF.index("hair"))
    arms = np.isin(limbs, [PARTS.index(p) + 1 for p in ("arm_near", "arm_far")]) & ~old
    arms &= image[..., 3] > 0
    y, x = np.mgrid[: size[1], : size[0]]
    neck = drawing.joints["neck"]
    throat = np.hypot(x - ground[0] - neck[0] * drawing.scale, y - ground[1] + neck[1] * drawing.scale)
    skin = stuff == MADE_OF.index("skin")
    nape, chin = _nape(drawing, ground, x, y)
    if physique.name not in _HIDDEN_NECK:
        old &= ~(skin & ((throat < 0.04 * drawing.scale) & ~chin | nape))
    # the ink around the old hair goes with it, unless it also draws the body
    ink = (stuff == 0) & ~arms & _near(stuff == MADE_OF.index("hair"), 8)
    old |= ink & ~_near((stuff > 0) & ~old, 2)
    image = image.copy()
    image[old] = 0
    # so do the specks that were left around it
    left = image[..., 3] > 0
    old |= left & ~grow(shrink(left, 5), 9) & _near(old, 6)
    image[old] = 0
    limbs[old] = stuff[old] = 0
    alpha = face[..., 3:].astype(np.float32) / 255 * ~arms[..., None]
    under = image[..., 3:].astype(np.float32) / 255
    total = alpha + under * (1 - alpha)
    rgb = (face[..., :3] * alpha + image[..., :3] * under * (1 - alpha)) / np.maximum(total, 1e-6)
    image = np.dstack([rgb, total * 255]).round().astype(np.uint8)
    new = alpha[..., 0] > 0.5
    limbs, stuff = np.where(new, HEAD, limbs), np.where(new, _stuff_of(kind), stuff)
    # the slit that the old jaw leaves between the new one and the collar is throat, in shade
    solid = image[..., 3] > 127
    slit = closed(solid, 2 * round(0.007 * drawing.scale) + 1) & ~solid
    slit &= (throat < 0.12 * drawing.scale) & ~chin & _near(
        new & (stuff == MADE_OF.index("skin")), round(0.025 * drawing.scale))
    lit = new & (stuff == MADE_OF.index("skin"))
    if slit.any() and lit.any():
        image[slit] = (*(np.median(image[lit][:, :3], axis=0) * 0.78).round().astype(np.uint8), 255)
        limbs[slit], stuff[slit] = HEAD, MADE_OF.index("skin")
    if physique.name in _HIDDEN_NECK and lit.any():
        _draw_neck(image, limbs, stuff, new, drawing.joints, _HIDDEN_NECK[physique.name], ground,
                   drawing.scale)
    ys, xs = np.nonzero(image[..., 3])
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return Drawing(image[y0:y1, x0:x1], (ground[0] - x0, ground[1] - y0), drawing.scale,
                   drawing.joints, limbs[y0:y1, x0:x1].astype(np.uint8),
                   stuff=stuff[y0:y1, x0:x1].astype(np.uint8), belly=drawing.belly)
