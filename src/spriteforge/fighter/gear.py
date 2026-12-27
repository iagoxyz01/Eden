"""Weapons, wings and tails for painted fighters.

Each one is a single drawing that lies along the x axis. It is turned to fit the hand or the back in
every key pose, so it keeps its shape in all frames.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from spriteforge.domain.prompt import read_colors
from spriteforge.fighter import bow, cloak, elements, hide, links
from spriteforge.fighter.arms import STYLES, armed_moves
from spriteforge.fighter.assemble import AIRBORNE, Drawing
from spriteforge.fighter.clips import APART, Clip, Step, fluid, in_stance, stance_of, with_stand_ins
from spriteforge.fighter.hybrid import Part, near_side
from spriteforge.fighter.physique import Physique, plain
from spriteforge.fighter.puppet import LENDERS, OPEN_FACE, Layer, Pieces, Puppet, Weapon
from spriteforge.fighter.talents import ELEMENTS
from spriteforge.parallel import spread
from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba

FOLDER = Path(str(resources.files("spriteforge"))) / "data" / "fighter_gear"
Casting = Callable[[Mapping[str, Clip], str | None], dict[str, Clip]]
Kind = Literal["slash", "thrust", "smash", "wing", "tail", "arms", "shield"]


@dataclass(frozen=True)
class Gear:
    name: str
    label: str
    kind: Kind
    length: float  # body heights
    hold: float  # where the hand holds it, as a share of the length
    asked_by: str
    twin_of: str = ""  # one in each hand, with the drawing of the single one
    muzzle: float | None = None  # of a gun: how far its barrel lies above the hand, in body heights
    bolt: bool = False  # what flies off is an arrow, without fire
    tint: str = ""  # the colour of the hide, for the red wings and tail of a dragon that is not red
    colour: str = ""  # the one that the text gives to this thing: "espada dourada", "asas negras"
    element: str = ""  # what a weapon burns, freezes or sparks with: "espada flamejante"

    @property
    def art(self) -> str:
        return self.twin_of or self.name

    @property
    def weapon(self) -> bool:
        return self.kind in ("slash", "thrust", "smash")

    @property
    def ready(self) -> bool:
        return self.kind == "arms" or self.name == "arco" or (FOLDER / f"{self.art}.webp").is_file()


_ROLES = re.compile(
    r"samurai|ninja\w*|kunoichi|gladiador\w*|espartan[oa]s?|spartans?|ronin|cavaleir[oa]|knight|paladin[oa]?s?|templari[oa]s?|templars?|"
    r"viking|lenhador|lanceir[oa]|ceifador\w*|"
    r"arqueir[oa]s?|archer|robin hood|"
    r"mag[oa]s?|feiticeir[oa]s?|wizard|sorcer(?:er|ess)|mage|invocador[ae]?s?|conjurador[ae]?s?|"
    r"summoners?|domador[ae]?s?|"
    r"acougueir[oa]s?|butchers?|clerig[oa]s?|clerics?|bard[oa]s?|bards?|menestre(?:l|is)|trovador\w*|"
    r"minstrels?|guitarristas?|guitarists?|necromantes?|necromancers?|"
    r"pistoleir[oa]|cowboy|vaqueir[oa]|gunslinger|soldad[oa]|soldier|sniper|atirador\w*|cacador\w*")
_BAT = "#5a4a6e"
_DARK = re.compile(r"\b(?:demoni\w*|diab[oa]|demon|devil|vampir\w+|dragao|dragon|gargula\w*)\b")
_TWO = r"(?:duas|dois|2|two|dual|twin|par de|pair of)"
GEAR: dict[str, Gear] = {g.name: g for g in (
    Gear("katana", "Katana", "slash", .66, .07, r"katana|samurai|ninja\w*|ronin"),
    Gear("espada", "Espada", "slash", .66, .07, r"espadas?|sword|sabre|cavaleir[oa]|knight|gladiador\w*|"
         r"paladin[oa]?s?|templari[oa]s?|templars?"),
    Gear("espadao", "Espadão", "smash", .92, .1,
         r"espad(?:ao|oes)|montantes?|espadas? (?:gigantes?|enormes?|de duas maos)|great ?swords?"),
    Gear("machado", "Machado", "smash", .62, .16, r"machad(?:o|os|inho)|axe|viking|lenhador"),
    Gear("martelo", "Martelo", "smash", .7, .16, r"martelos?|marreta|hammer"),
    Gear("lanca", "Lança", "thrust", 1.15, .34, r"lancas?|spear|lanceir[oa]|espartan[oa]s?|spartans?"),
    Gear("foice", "Foice", "slash", .95, .24, r"foices?|scythe|ceifador\w*"),
    Gear("bastao", "Bastão", "thrust", 1.05, .36, r"bast(?:ao|oes)|staff|bo"),
    Gear("cajado", "Cajado mágico", "thrust", 1.05, .34,
         r"cajados?|mag[oa]s?|feiticeir[oa]s?|wizard|sorcer(?:er|ess)|mage|"
         r"invocador[ae]?s?|conjurador[ae]?s?|summoners?"),
    Gear("cajado_caveira", "Cajado de caveira", "thrust", 1.05, .34,
         r"cajados? (?:de|com) (?:uma )?caveiras?|skull staff|necromantes?|necromancers?"),
    Gear("adaga", "Adaga", "slash", .32, .16, r"adaga|faca|punhal|dagger|knife"),
    Gear("leque", "Leque de combate", "slash", .3, .1,
         r"leques?(?: de (?:combate|guerra|aco))?|war fans?"),
    Gear("leques", "Dois leques", "slash", .3, .1, rf"(?:{_TWO} )?leques(?: de (?:combate|guerra|aco))?",
         "leque"),
    Gear("adagas", "Duas adagas", "slash", .32, .16,
         rf"(?:{_TWO} )?(?:adagas|facas|punhais|daggers|knives)", "adaga"),
    Gear("kunai", "Kunai", "slash", .27, .2, r"kunai|kunoichi"),
    Gear("kunais", "Duas kunais", "slash", .27, .2, rf"(?:{_TWO} )?kunais|{_TWO} kunai", "kunai"),
    Gear("espadas", "Duas espadas", "slash", .54, .07, rf"{_TWO} (?:espadas|laminas|swords|blades)|"
         r"espadas (?:duplas|gemeas)|dual wield", "espada"),
    Gear("katanas", "Duas katanas", "slash", .56, .07, rf"katanas|{_TWO} katanas", "katana"),
    Gear("tridente", "Tridente", "thrust", 1.1, .34, r"tridentes?|trident"),
    Gear("clava", "Clava", "smash", .66, .14, r"clavas?|porretes?|tacape|club|kanabo|mace"),
    Gear("taco", "Taco de beisebol", "smash", .6, .1, r"tacos?(?: de beise?bol)?|baseball bat"),
    Gear("cano", "Cano de ferro", "smash", .56, .1, r"canos?(?: de ferro)?|lead pipe|iron pipe"),
    Gear("chave", "Chave inglesa", "smash", .46, .12,
         r"chaves? (?:inglesas?|grifo|de cano)|grifo de encanador|wrench"),
    Gear("pe_de_cabra", "Pé de cabra", "smash", .52, .12, r"pes? de cabra|crowbar"),
    Gear("motosserra", "Motosserra", "smash", .62, .13, r"moto.?ss?erras?|chain.?saws?"),
    Gear("guarda_chuva", "Guarda-chuva", "slash", .54, .1,
         r"guarda.?chuvas?|sombrinhas?|umbrellas?"),
    Gear("garrafa", "Garrafa quebrada", "slash", .28, .16, r"garrafas?(?: quebradas?)?|broken bottle"),
    Gear("besta", "Besta", "thrust", .5, .3,
         r"bestas? (?:de mao|medieval|pesada|leve)|(?<=com )besta|(?<=com uma )besta|(?<= e )besta|"
         r"(?<= e uma )besta|balestras?|crossbow", muzzle=.02, bolt=True),
    Gear("cetro", "Cetro", "smash", .5, .22, r"cetros?|scept(?:er|re)s?"),
    Gear("maca", "Maça", "smash", .52, .14,
         r"macas? (?:de (?:ferro|guerra|batalha|aco|espinhos|combate)|medieval)|(?<=com )maca|"
         r"(?<=com uma )maca|(?<= e )maca|(?<= e uma )maca|morning ?star|clerig[oa]s?|clerics?"),
    Gear("alaude", "Alaúde", "smash", .62, .16,
         r"alaudes?|violao|violoes|lutes?|bard[oa]s?|bards?|menestre(?:l|is)|"
         r"trovador\w*|minstrels?"),
    Gear("guitarra", "Guitarra", "smash", .66, .16,
         r"guitarras?(?: eletricas?)?|baixo eletrico|guitarristas?|(?:electric )?guitars?|guitarists?"),
    Gear("skate", "Skate", "smash", .5, .14, r"skates?|skateboards?|skatistas?|skaters?"),
    Gear("bengala", "Bengala", "smash", .56, .1, r"bengalas?|walking (?:cane|stick)|canes?"),
    Gear("seringa", "Seringa gigante", "thrust", .5, .2,
         r"seringas?|syringes?|enfermeir[oa]s?|nurses?"),
    Gear("cassetete", "Cassetete", "smash", .4, .14, r"cassetetes?|(?:police )?batons?|nightstick"),
    Gear("cutelo", "Cutelo", "slash", .34, .2, r"cutelos?|cleavers?|acougueir[oa]s?|butchers?"),
    Gear("corrente", "Corrente", "smash", .56, .09,
         r"correntes?(?! (?:de ouro|de prata|dourad|pratead|n[oa] pescoco))|"
         r"(?<!gold )(?<!silver )chains?(?!.?saw)"),
    Gear("chicote", "Chicote", "smash", .92, .07, r"chicotes?|domador[ae]?s?|(?:bull)?whips?"),
    Gear("pistola", "Pistola", "thrust", .24, .15,
         r"pistola|revolver|pistol|handgun|gun|pistoleir[oa]|cowboy|vaqueir[oa]|gunslinger",
         muzzle=.058),
    Gear("pistolas", "Duas pistolas", "thrust", .24, .15,
         rf"(?:{_TWO} )?(?:pistolas|revolveres|pistols|guns|handguns)", "pistola", .058),
    Gear("fuzil", "Fuzil", "thrust", .62, .24,
         r"fuzil|fuzis|rifles?|metralhadoras?|machine gun|soldad[oa]|soldier|sniper|atirador\w*",
         muzzle=.048),
    Gear("escopeta", "Escopeta", "thrust", .58, .21, r"escopetas?|espingardas?|shotgun|cacador\w*",
         muzzle=.021),
    Gear("arco", "Arco e flecha", "thrust", bow.ARROW, 0,
         r"arcos?(?![- ]iris)(?: e flechas?)?|flechas?|bow|arqueir[oa]s?|archer|robin hood"),
    Gear("escudo", "Escudo", "shield", .4, 0,
         r"escudos?|broquel|shield|buckler|espartan[oa]s?|spartans?|"
         r"gladiador\w*(?!.*\brede\b)"),
    Gear("livro", "Livro de magia", "shield", .25, 0,
         r"livros?(?: (?:de )?(?:magias?|feiticos?|magicos?))?|grimorios?|(?:spell ?)?books?|"
         r"grimoires?"),
    Gear("bandeja", "Bandeja", "shield", .24, 0, r"bandejas?|garcom|garcons|garconetes?|waiters?|"
         r"waitress(?:es)?|serving trays?"),
    Gear("frasco", "Frasco de poção", "shield", .15, 0,
         r"(?:frascos?|garrafas?) de (?:pocao|pocoes|veneno|acido)|frascos?|pocao|pocoes|"
         r"alquimistas?|potions?|flasks?|alchemists?"),
    Gear("rede", "Rede", "shield", .4, 0,
         r"redes?(?: de (?:pesca|combate|gladiador))?|(?:fishing )?nets?"),
    Gear("bomba", "Bomba", "shield", .18, 0, r"bombas?(?! de (?:gasolina|agua|ar))|bombs?|dinamites?"),
    Gear("quatro_bracos", "Quatro braços", "arms", .4, 0,
         r"(?:quatro|4|varios|seis|6|muitos) bracos|(?:four|4) arms|bracos extras?"),
    Gear("asa_dragao", "Asas de dragão", "wing", .62, 0, r"asas? de (?:dragao|demonio|morcego)"),
    Gear("asa_anjo", "Asas de anjo", "wing", .62, 0, r"asas?|alad[oa]|anj[oa]s?|angels?|wings?|winged"),
    Gear("cauda_dragao", "Cauda de dragão", "tail", .6, 0,
         r"(?:cauda|rabo) de (?:dragao|crocodilo|jacare|lagarto|dinossauro)"),
    Gear("cauda_dragao_rubra", "Cauda de dragão vermelho", "tail", .6, 0,
         r"(?:cauda|rabo) de dragao vermelh[oa]"),
    Gear("cauda_demonio", "Cauda de demônio", "tail", .56, 0,
         r"(?:cauda|rabo) (?:de (?:demoni[oa]|diab[oa]|capeta)|pontud[oa])"),
    Gear("cauda_leao", "Cauda de leão", "tail", .5, 0,
         r"(?:cauda|rabo)(?: de (?:leao|touro)|(?! de cavalo))|(?<!pony )(?<!pig )tail"),
    Gear("cauda_raposa", "Cauda de raposa", "tail", .5, 0, r"(?:cauda|rabo) de (?:raposa|lobo)|kitsune"),
    Gear("cauda_escorpiao", "Cauda de escorpião", "tail", .6, 0, r"(?:cauda|rabo) de escorpiao"),
)}
# What a body is born with, unless the text names another or says that it has none.
_BORN = {"dragao": ("asa_dragao", "cauda_dragao_rubra"), "demonio": ("cauda_demonio",)}
_WITHOUT = {"shield": r"sem escudo|without (?:a )?shield",
            "wing": r"sem asas?|wingless|without wings",
            "tail": r"sem (?:cauda|rabo)|without (?:a )?tail"}


def gear_of(prompt: str) -> list[str]:
    """At most one weapon, one pair of wings, one tail and more arms, as named in a text."""
    text = plain(prompt)
    if re.search(r"\b(?:sem armas?|desarmad[oa]|unarmed)\b", text):
        text = re.sub("|".join(g.asked_by for g in GEAR.values() if g.weapon), " ", text)
    found: dict[str, tuple[int, str]] = {}
    for gear in GEAR.values():
        slot = "weapon" if gear.weapon else gear.kind
        for match in re.finditer(rf"\b(?:{gear.asked_by})\b", text):
            # a weapon that is named counts for more than the usual one of a ninja or a knight
            sure = 0 if gear.weapon and _ROLES.fullmatch(match.group()) else len(match.group())
            if slot not in found or sure > found[slot][0]:
                found[slot] = (sure, gear.name)
    names = [name for _, name in found.values()]
    if "cajado" in names and re.search(r"\bcaveiras? n[oa] cajado|\bnecroman", text):
        names[names.index("cajado")] = "cajado_caveira"
    if "asa_anjo" in names and _DARK.search(text) and not re.search(r"\b(?:anj[oa]|angel)\b", text):
        names[names.index("asa_anjo")] = "asa_dragao"  # a demon has no feathers
    if re.search(rf"\b(?:{_WITHOUT['shield']})\b", text) and "escudo" in names:
        names.remove("escudo")
    return names


def colours_of(prompt: str) -> dict[str, str]:
    """The colours that the text gives to things. The wings of a bat are dark by themselves."""
    named = dict(read_colors(prompt)[0])
    if re.search(r"\basas? de morcego\b|\bbat wings?\b", plain(prompt)):
        named.setdefault("wings", _BAT)
    return named


def element_of(prompt: str, name: str) -> str:
    """What this weapon burns or freezes with, when the text says so next to it."""
    gear = GEAR[name]
    if not gear.weapon or gear.muzzle is not None or name == "arco":
        return ""
    text = plain(prompt)
    for element in ELEMENTS.values():
        words = "|".join(w for w in (element.sure, element.loose) if w)
        if re.search(rf"\b(?:{gear.asked_by})(?: (?!(?:e|com|and|with)\b)\w+){{0,2}} (?:{words})\b",
                     text) or (
                re.search(rf"\b(?:{words}) (?:{gear.asked_by})\b", text)):
            return element.name
    return ""


def born_with(body: str, prompt: str, asked: Sequence[str]) -> list[str]:
    """``asked`` with the wings and the tail of a dragon, or the tail of a demon."""
    text = plain(prompt)
    out = [n for n in asked if n not in GEAR or not (
        (no := _WITHOUT.get(GEAR[n].kind)) and re.search(rf"\b(?:{no})\b", text))]
    kinds = {GEAR[n].kind for n in out if n in GEAR}
    own = [n for n in _BORN.get(body, ()) if GEAR[n].kind not in kinds
           and not re.search(rf"\b(?:{_WITHOUT[GEAR[n].kind]})\b", text)]
    return [*out, *own]


# The part of a thing that takes the colour of the text, where that is not its metal: the painted
# field of a shield, the case of a chainsaw, the cloth of an umbrella.
_FIELD: dict[str, tuple[int, int]] = {"escudo": (2, 0), "motosserra": (0, 2), "guarda_chuva": (2, 0),
                                      "livro": (2, 1), "skate": (0, 2),
                                      "leque": (0, 2), "frasco": (0, 1)}
_OWN_SLOT = {"livro": "book", "frasco": "potion"}
_HELD = ("livro", "bandeja", "frasco", "bomba", "rede")
HANGS = {"rede": .06}  # held by its top, at this share of its height, and not by the middle


@lru_cache(maxsize=32)
def art_of(name: str, tint: str = "", colour: str = "") -> Rgba:
    with Image.open(FOLDER / f"{name}.webp") as image:
        art = np.asarray(image.convert("RGBA"))
    if colour:
        return _coloured(art, colour, _FIELD.get(name))
    return hide.dyed(art, tint) if tint else art


def _coloured(art: Rgba, colour: str, field: tuple[int, int] | None = None) -> Rgba:
    """The metal of a weapon in another colour, or all of a thing that has none, such as a wing.

    Of some it is a ``field``: where one channel, counted from red, is well above another.
    """
    rgb = art[..., :3].astype(np.float32)
    light, dull = rgb.max(-1), rgb.max(-1) - rgb.min(-1)
    there = art[..., 3] > 0
    drawn = there & (light > 60)  # not the ink
    metal = drawn & (dull < 0.28 * light)
    gem = drawn & (rgb[..., 2] > 1.3 * rgb[..., 0]) & (dull > 0.4 * light)
    part = metal if metal.sum() > 0.25 * drawn.sum() else drawn & ~gem
    if field:
        more, less = field
        part = drawn & (rgb[..., more] > 1.3 * rgb[..., less]) & (dull > 0.4 * light)
    if not part.any():
        return art
    shade = light / max(float(np.percentile(light[part], 70)), 1.0)
    base = np.array(parse_hex(colour), np.float32)
    made = base * np.minimum(shade, 1)[..., None]
    made += (255 - made) * np.clip((shade - 1) * 1.6, 0, 0.55)[..., None]
    out = art.copy()
    out[part, :3] = made[part].clip(0, 255).round()
    return out


@lru_cache(maxsize=32)
def _note(name: str) -> dict[str, float]:
    """``y``: the height of the axis of the drawing, as a share of its image."""
    out: dict[str, float] = json.loads((FOLDER / "gear.json").read_text("utf-8"))[name]
    return out


def timed(
    clips: dict[str, Clip], names: Sequence[str], physique: Physique, drawn: Collection[str],
    cast: Casting | None = None,
) -> dict[str, Clip]:
    """The clips as this fighter does them: with its weapon or its stance, and the steps in between.

    ``cast`` chooses and names them for a game that is not a fighting game, see ``roles``.
    """
    clips = with_stand_ins(clips, drawn)
    weapon = next((n for n in names if GEAR[n].weapon), None)
    stance = stance_of(physique.name)
    if weapon:
        clips = with_stand_ins(armed_moves(weapon, clips, physique.body.head > 0.17), drawn)
        stance = STYLES[weapon].stance
    elif stance:
        clips = {name: in_stance(clip, stance) for name, clip in clips.items()}
    if cast:
        clips = cast(clips, weapon)
    return {name: fluid(clip, stance, APART.get(physique.name, ())) for name, clip in clips.items()}


def poses_for(clips: Iterable[Clip]) -> set[str]:
    """The painted poses behind these ``timed`` clips, and those that lend them a face or an arm."""
    steps = [step for clip in clips for step in clip.steps]
    return {*LENDERS, *OPEN_FACE.values(),
            *(pose for step in steps for pose in (step.pose, step.into) if pose)}


def dress(
    drawings: dict[str, Drawing], clips: dict[str, Clip], names: Sequence[str], physique: Physique,
    parts: Mapping[Part, str] | None = None, cloths: Sequence[cloak.Cloth] = (),
    only: Collection[str] | None = None, pieces: dict[str, Pieces] | None = None,
    tint: str | None = None, colours: Mapping[str, str] | None = None, cast: Casting | None = None,
    element: str = "",
) -> tuple[dict[str, Drawing], dict[str, Clip]]:
    """Every drawing that the clips need, in-between ones too, with weapon, wings, tail and more arms.

    ``cloths`` hang from the neck: a cloak or a scarf. ``only`` names the clips to make, and
    ``drawings`` then needs no more than ``poses_for`` them. ``pieces`` keeps the poses that were cut
    into parts, for the next call with the same fighter. ``tint`` is the colour of the hide, which the
    wings and the tail of a dragon or a demon share. ``colours`` are those that the text gives to
    the ``weapon``, the ``wings``, the ``tail`` and the ``shield``. ``element`` runs along the blade.
    """
    born = _BORN.get(physique.name, ())
    if born:  # a demon is born without wings, but they are of its hide too
        born = (*born, "asa_dragao")
    gears = [replace(GEAR[n], tint=tint) if tint and n in born else GEAR[n] for n in names]
    own = colours or {}
    of_kind = {"wing": "wings", "tail": "tail", "shield": "shield"}
    gears = [replace(g, colour=own.get(
        "weapon" if g.weapon else _OWN_SLOT.get(g.name) or of_kind.get(g.kind, ""), ""),
                     element=element if g.weapon else "") for g in gears]
    weapon = next((g for g in gears if g.weapon), None)
    behind = [g for g in gears if g.kind in ("wing", "tail")]
    shield = next((g for g in gears if g.kind == "shield"), None)
    extra = any(g.kind == "arms" for g in gears)
    puppet = Puppet({k: d.settled(k in AIRBORNE) for k, d in drawings.items()},
                    physique, parts, pieces)
    puppet.shield = partial(_shield, shield) if shield else None
    held = Weapon(weapon.length, 1 - weapon.hold, partial(_blade, weapon),
                  bool(weapon.twin_of), weapon.muzzle,
                  _bow if weapon.name == "arco" else None, weapon.bolt) if weapon else None
    jobs: dict[str, tuple[Step, int, float | None]] = {}
    known: dict[tuple[Any, ...], str] = {}
    out = {}
    for name, clip in timed(clips, names, physique, drawings, cast).items():
        if only is not None and name not in only:
            continue
        steps = []
        total, clock = sum(s.ms for s in clip.steps), 0.0
        for step in clip.steps:
            beats = cloak.BEATS if cloths else 4
            beat = round(beats * clock / total) % beats if behind or cloths else 0
            clock += step.ms
            taut = _taut(step, clip) if weapon and weapon.name in _SUPPLE else None
            look = (step.pose, step.into, step.share, step.hold, step.ends, beat, taut)
            if look not in known:
                known[look] = key = f"{step.pose}~{len(known)}"
                jobs[key] = (step, beat, taut)
            steps.append(replace(step, pose=known[look]))
        out[name] = replace(clip, steps=steps)

    def make(job: tuple[Step, int, float | None]) -> Drawing:
        step, beat, taut = job
        own = held
        if weapon and held and taut is not None:
            floor = puppet.drawings[step.pose].ground[1]
            own = held._replace(draw=partial(_blade, weapon, taut=taut, floor=floor))
        drawing = puppet.draw(step, own, extra)
        return _wear(drawing, step, beat, behind, cloths) if behind or cloths else drawing

    return dict(zip(jobs, spread(make, jobs.values()), strict=True)), out


def _bow(at: tuple[float, float], angle: float, scale: float, pull: float, nocked: bool) -> Layer:
    """The bow and its string, as premultiplied pixels."""
    r = int((bow.ARROW + bow.HALF) * scale) + 10
    x, y = int(at[0]) - r, int(at[1]) - r
    return _cropped(bow.draw((2 * r, 2 * r), (at[0] - x, at[1] - y), angle, scale, pull, nocked), x, y)


_SUPPLE = {"corrente": (links.TONES, links.path, links.draw),
           "chicote": (links.LEATHER, links.lash, links.whip)}


def _taut(step: Step, clip: Clip) -> float:
    """How far a chain is stretched while this step lasts."""
    if step.phase == "active" and (step.strike or clip.strike or "").startswith("blade"):
        return links.FLIES
    return links.TRAILS if step.phase else links.HANGS


def _blade(gear: Gear, at: tuple[float, float], angle: float, scale: float,
           taut: float = links.FLIES, floor: float = math.inf) -> Layer:
    """A weapon with its handle at a point, as premultiplied pixels."""
    long = gear.length * scale
    r = int(long * 1.1) + 10
    x, y = int(at[0]) - r, int(at[1]) - r
    size, hand = (2 * r, 2 * r), (at[0] - x, at[1] - y)
    way = np.array([math.cos(math.radians(angle)), -math.sin(math.radians(angle))])
    root, tip = (tuple(np.array(hand) + way * long * share) for share in (0.24, 0.96 - gear.hold))
    if gear.name in _SUPPLE:
        tones, line_of, picture_of = _SUPPLE[gear.name]
        line = line_of(hand, angle, long * (1 - gear.hold), taut, floor - y - 0.012 * scale)
        picture = picture_of(size, line, scale, _coloured(tones, gear.colour) if gear.colour else tones)
        root, tip = tuple(line[6]), tuple(line[-1] if taut else line[27])
    else:
        picture = _put(gear, size, hand, angle, long)
    if gear.element:
        beat = round(angle / 9 + at[0] / 11) % 8
        power = elements.along(size, root, tip, ELEMENTS[gear.element], scale, beat)
        over = power.copy()  # the blade glows through what covers it
        over.putalpha(power.getchannel("A").point([round(v * 0.45) for v in range(256)]))
        power.alpha_composite(picture)
        power.alpha_composite(over)
        picture = power
    return _cropped(picture, x, y)


def _shield(
    gear: Gear, joints: Mapping[str, np.ndarray], ground: tuple[float, float], scale: float,
) -> Layer:
    """A shield strapped to the far forearm, which leans with the back."""
    far = "l" if near_side(joints) == "r" else "r"
    out = 1.05 if gear.name in _HELD else 0.7  # these lie in the hand
    at = joints[f"elbow_{far}"][:2] * (1 - out) + joints[f"wrist_{far}"][:2] * out
    art = art_of(gear.art, "", gear.colour)
    if joints["nose"][0] < joints["neck"][0]:
        art = art[:, ::-1]
    back = joints["neck"][:2] - (joints["hip_r"][:2] + joints["hip_l"][:2]) / 2
    tilt = (math.degrees(math.atan2(float(back[1]), float(back[0]))) - 90) * 0.7
    grip = HANGS.get(gear.name, .5)
    if gear.name in HANGS:
        tilt = 0.0
    r = round(gear.length * scale * (0.6 if grip == .5 else 1.1)) + 4
    spot = (ground[0] + float(at[0]) * scale, ground[1] - float(at[1]) * scale)
    x, y = int(spot[0]) - r, int(spot[1]) - r
    return _cropped(_turned(
        art, (art.shape[1] / 2, art.shape[0] * grip), (2 * r, 2 * r), (spot[0] - x, spot[1] - y), tilt,
        gear.length * scale / art.shape[0], 0.94), x, y)


def _cropped(picture: Image.Image, x: int, y: int) -> Layer:
    pixels = np.asarray(picture).astype(np.float32)
    rows, cols = (np.nonzero(pixels[..., 3].any(axis))[0] for axis in (1, 0))
    top, left = int(rows[0]), int(cols[0])
    pixels = pixels[top:int(rows[-1]) + 1, left:int(cols[-1]) + 1]
    pixels[..., :3] *= pixels[..., 3:] / 255
    return Layer(pixels, x + left, y + top)


def _wear(
    drawing: Drawing, step: Step, beat: int, gears: Sequence[Gear],
    cloths: Sequence[cloak.Cloth] = (),
) -> Drawing:
    """Cloak, wings and tails behind the body. ``beat`` tells how far they have swayed."""
    pose = step.pose
    margin = round(max([g.length for g in gears] + [c.long for c in cloths]) * drawing.scale * 1.1)
    h, w = drawing.image.shape[:2]
    size = (w + 2 * margin, h + 2 * margin)
    ground = (drawing.ground[0] + margin, drawing.ground[1] + margin)
    joints = drawing.joints

    def spot(point: np.ndarray) -> tuple[float, float]:
        return (ground[0] + float(point[0]) * drawing.scale, ground[1] - float(point[1]) * drawing.scale)

    behind = Image.new("RGBA", size)
    hips = (joints["hip_r"] + joints["hip_l"]) / 2
    spine = joints["neck"] - hips
    lean = math.degrees(math.atan2(float(spine[1]), float(spine[0])))
    sway = math.sin(beat * 2 * math.pi / (cloak.BEATS if cloths else 4))
    flat = pose.startswith(("lying", "fall"))
    front = Image.fromarray(drawing.image)
    for cloth in cloths:
        last = step.into or pose
        wind = cloak.wind_of(pose) + (cloak.wind_of(last) - cloak.wind_of(pose)) * step.share
        down = cloak.lies(last if step.share > 0.5 else pose)
        behind.alpha_composite(cloak.draw(size, ground, drawing.scale, joints, wind, down, beat, cloth))
        if drawing.limbs is not None and not down:
            seen = (drawing.limbs == 0) & (drawing.image[..., 3] > 128)
            cloak.collar(front, seen, drawing.ground, drawing.scale, joints, cloth)
    for gear in gears:
        reach = gear.length * drawing.scale
        if gear.kind == "wing":
            root = hips + spine * 0.86
            for share, turn, dark in ((0.92, -16, 0.72), (1.0, 0, 1.0)):
                angle = lean + (75 if flat else 48) + turn + 9 * sway * (1 if dark == 1 else 0.7)
                behind.alpha_composite(_put(gear, size, spot(root), angle, reach * share, dark))
        else:
            root = hips + spine * 0.02
            behind.alpha_composite(_put(gear, size, spot(root), lean + 104 + 8 * sway, reach))
    behind.alpha_composite(front, (margin, margin))
    box = behind.getchannel("A").getbbox() or (0, 0, *size)
    centre = drawing.centre or (w / 2, h / 2)
    return Drawing(
        np.asarray(behind.crop(box)), (ground[0] - box[0], ground[1] - box[1]), drawing.scale, joints,
        centre=(centre[0] + margin - box[0], centre[1] + margin - box[1]))


def _put(
    gear: Gear, size: tuple[int, int], at: tuple[float, float], angle: float, reach: float,
    light: float = 1.0,
) -> Image.Image:
    """The drawing turned around its handle. It is mirrored when it points back, so its edge leads."""
    art = art_of(gear.art, gear.tint, gear.colour)
    h, w = art.shape[:2]
    return _turned(art, (gear.hold * w, _note(gear.art)["y"] * h), size, at, angle, reach / w, light,
                   mirror=not gear.weapon)  # wings and tails are drawn for the back


def _turned(
    art: Rgba, hold: tuple[float, float], size: tuple[int, int], at: tuple[float, float], angle: float,
    zoom: float, light: float = 1.0, mirror: bool = False,
) -> Image.Image:
    """A picture turned and scaled around one of its points, which lands on ``at``."""
    h, w = art.shape[:2]
    a = math.radians(angle)
    back = -1.0 if mirror else 1.0
    turn = np.array([[math.cos(a), math.sin(a) * back], [-math.sin(a), math.cos(a) * back]]) * zoom
    inverse = np.linalg.inv(turn)
    start = np.array(hold) - inverse @ np.array(at)
    pre = art.astype(np.float32)
    pre[..., :3] *= pre[..., 3:] / 255 * light
    picture = Image.fromarray(pre.round().astype(np.uint8))
    if zoom < 0.7:  # shrink first, so that thin lines survive
        half = max(zoom * 1.3, 0.1)
        picture = picture.resize((max(1, round(w * half)), max(1, round(h * half))), 
                                 Image.Resampling.BOX)
        inverse = np.diag([picture.width / w, picture.height / h]) @ inverse
        start = np.array([picture.width / w, picture.height / h]) * start
    moved = picture.transform(
        size, Image.Transform.AFFINE,
        (inverse[0, 0], inverse[0, 1], start[0], inverse[1, 0], inverse[1, 1], start[1]),
        Image.Resampling.BICUBIC)
    out = Image.new("RGBA", size)
    box = moved.getchannel("A").getbbox()
    if box:
        part = np.asarray(moved.crop(box), np.float32).copy()
        part[..., :3] *= 255 / np.maximum(part[..., 3:], 1)
        out.paste(Image.fromarray((part + 0.5).clip(0, 255).astype(np.uint8)), box[:2])
    return out
