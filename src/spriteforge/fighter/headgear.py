"""Things on a head that are drawn as shapes: horns, long ears, a crown, a hat, a cap, glasses.

Each one is laid on the key poses, turned with the face, so the in-between frames carry it along.
Lengths are in body heights, measured from the eye: ``ahead`` runs towards the nose, ``up`` to the crown.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.physique import plain
from spriteforge.validation.defects import pieces

Point = tuple[float, float]
_HEAD = PARTS.index("head") + 1
_ARMS = [PARTS.index("arm_near") + 1, PARTS.index("arm_far") + 1]
_INK = (24, 20, 30)
_FINE = 4  # drawn this much larger, then reduced


@dataclass(frozen=True)
class Shape:
    outline: tuple[Point, ...]
    colour: str  # a colour, or "skin", "metal" or "trim" of the character
    light: float = 1.0
    behind: bool = False
    line: bool = False  # an open stroke of ink colour, such as the frame of glasses
    ink: bool = True
    level: bool = False  # it floats and does not lean with the head


def _horn(at: Point, light: float, behind: bool) -> list[Shape]:
    """A horn that rises from the hairline and bends back over the head."""
    front = [(0.0, 0.0), (0.012, 0.02), (0.016, 0.042), (0.008, 0.066), (-0.012, 0.088)]
    back = [(-0.008, 0.064), (-0.008, 0.044), (-0.014, 0.026), (-0.022, 0.012)]
    move = [(x + at[0], y + at[1]) for x, y in [*front, *back]]
    dark = [(x + at[0], y + at[1]) for x, y in [
        (-0.022, 0.012), (-0.014, 0.026), (-0.008, 0.044), (-0.008, 0.064), (-0.012, 0.088),
        (-0.002, 0.064), (0.0, 0.042), (-0.004, 0.022), (-0.012, 0.004)]]
    rings = [Shape(tuple((x + at[0], y + at[1]) for x, y in ring), "bone", 0.45 * light, behind, True)
             for ring in ([(-0.013, 0.024), (0.0, 0.019), (0.0115, 0.0235)],
                          [(-0.008, 0.042), (0.003, 0.038), (0.0145, 0.041)])]
    return [Shape(tuple(move), "bone", light, behind),
            Shape(tuple(dark), "bone", 0.62 * light, behind, ink=False), *rings]


def _plume(root: Point, turn: float, long: float, light: float) -> list[Shape]:
    """A feather with a dark tip that stands on the headband, ``turn`` degrees back from upright."""
    a = np.deg2rad(turn)
    along, wide = np.array([-np.sin(a), np.cos(a)]), np.array([np.cos(a), np.sin(a)])

    def at(up: float, side: float) -> Point:
        x, y = np.array(root) + along * up * long + wide * side
        return float(x), float(y)

    edge = [(0.0, 0.004), (0.35, 0.013), (0.7, 0.014), (0.9, 0.008), (1.0, 0.0)]
    whole = [at(u, s) for u, s in edge] + [at(u, -s) for u, s in edge[-2::-1]]
    tip = [at(0.74, 0.0135), at(0.9, 0.008), at(1.0, 0.0), at(0.9, -0.008), at(0.74, -0.0135),
           at(0.8, 0.0)]
    return [Shape(tuple(whole), "plume", light), Shape(tuple(tip), "ink", light, ink=False),
            Shape((at(0.05, 0.0), at(0.76, 0.0)), "plume", 0.62 * light, line=True)]


def _oval(x: float, y: float, wide: float, high: float, start: float = 0, stop: float = 360,
          ) -> tuple[Point, ...]:
    """Points around an ellipse, from ``start`` to ``stop`` in degrees, back again if that is smaller."""
    turns = np.deg2rad(np.linspace(start, stop, 28, endpoint=stop - start != 360))
    return tuple((x + wide * float(np.cos(a)), y + high * float(np.sin(a))) for a in turns)


def _soft(*points: Point) -> tuple[Point, ...]:
    """The same outline with its corners cut twice, as cloth has none."""
    for _ in range(2):
        after = (*points[1:], points[0])
        points = tuple((a[0] * k + b[0] * (1 - k), a[1] * k + b[1] * (1 - k))
                       for a, b in zip(points, after, strict=True) for k in (.75, .25))
    return points


_TURNED = r"(?: \w+)? (?:virad[oa]|para tras|ao contrario)"

_WIDE_HAT = [
    Shape(((0.034, 0.05), (0.03, 0.1), (0.018, 0.138), (-0.004, 0.147), (-0.03, 0.136),
           (-0.062, 0.146), (-0.094, 0.14), (-0.114, 0.104), (-0.126, 0.044)), "hat"),
    Shape(((-0.004, 0.147), (-0.03, 0.136), (-0.062, 0.146), (-0.07, 0.128), (-0.036, 0.118),
           (-0.01, 0.128)), "hat", 0.66, ink=False),
    Shape(((-0.094, 0.14), (-0.114, 0.104), (-0.126, 0.044), (-0.094, 0.044), (-0.09, 0.09)),
          "hat", 0.72, ink=False),
    Shape(((0.034, 0.05), (0.033, 0.07), (-0.04, 0.066), (-0.122, 0.072), (-0.126, 0.044)),
          "hat", 0.42),
    Shape(((0.098, 0.062), (0.084, 0.044), (0.044, 0.03), (-0.04, 0.028), (-0.13, 0.026),
           (-0.176, 0.042), (-0.196, 0.072), (-0.168, 0.06), (-0.126, 0.052), (-0.04, 0.05),
           (0.04, 0.054)), "hat"),
    Shape(((0.084, 0.044), (0.044, 0.03), (-0.04, 0.028), (-0.13, 0.026), (-0.176, 0.042),
           (-0.13, 0.036), (-0.04, 0.036), (0.044, 0.04)), "hat", 0.66, ink=False),
]

GEAR: dict[str, tuple[str, str, list[Shape]]] = {
    "chifres": ("Chifres", r"chifres?|chifrud[oa]|horns?|horned", [
        *_horn((0.022, 0.034), 0.72, True), *_horn((-0.014, 0.036), 1.0, False)]),
    "orelhas": ("Orelhas pontudas", r"orelhas? (?:pontudas?|de elfo|compridas?)|pointy ears|elf[oa]?s?|"
                r"elven|goblins?|duendes?", [
        Shape(((-0.036, 0.010), (-0.05, 0.030), (-0.108, 0.052), (-0.074, 0.004),
               (-0.048, -0.022)), "skin"),
        Shape(((-0.048, 0.008), (-0.06, 0.022), (-0.094, 0.043), (-0.068, 0.006)), "skin", 0.72,
              ink=False)]),
    "coroa": ("Coroa", r"coroas?|crown|reis?|rainhas?|king|queen", [
        Shape(((-0.082, 0.052), (-0.092, 0.108), (-0.068, 0.084), (-0.054, 0.122), (-0.036, 0.088),
               (-0.014, 0.122), (-0.002, 0.084), (0.022, 0.104), (0.020, 0.050),
               (-0.03, 0.042)), "gold"),
        Shape(((-0.082, 0.052), (-0.084, 0.064), (-0.03, 0.054), (0.021, 0.062), (0.020, 0.050),
               (-0.03, 0.042)), "gold", 0.68, ink=False)]),
    "elmo": ("Elmo", r"elmos?|capacetes?(?! (?:de )?(?:astronauta|"
             r"espacial|bombeir|moto|obras?|construcao|pedreir|seguranca))|"
             r"(?<!space )(?<!fire )helmets?|cavaleir[oa]s?|knights?|viking\w*|"
             r"gladiador\w*", [
        Shape(((-0.04, 0.112), (-0.072, 0.142), (-0.118, 0.138), (-0.15, 0.1), (-0.165, 0.04),
               (-0.142, 0.012), (-0.128, 0.05), (-0.1, 0.09)), "trim"),
        Shape(((-0.118, 0.138), (-0.15, 0.1), (-0.165, 0.04), (-0.142, 0.012), (-0.14, 0.05),
               (-0.122, 0.095)), "trim", 0.7, ink=False),
        Shape(((0.036, 0.02), (0.034, 0.052), (0.012, 0.088), (-0.026, 0.108), (-0.066, 0.108),
               (-0.102, 0.086), (-0.122, 0.044), (-0.122, -0.012), (-0.108, -0.056), (-0.07, -0.062),
               (-0.03, -0.054), (-0.014, -0.034), (-0.034, -0.022), (-0.042, 0.006), (-0.036, 0.022)),
              "metal"),
        Shape(((-0.066, 0.108), (-0.102, 0.086), (-0.122, 0.044), (-0.122, -0.012), (-0.108, -0.056),
               (-0.078, -0.06), (-0.088, -0.01), (-0.088, 0.05)), "metal", 0.72, ink=False),
        Shape(((0.0, 0.082), (-0.026, 0.098), (-0.042, 0.096), (-0.016, 0.07), (-0.004, 0.05),
               (0.012, 0.05)), "metal", 1.2, ink=False),
        Shape(((0.038, 0.02), (0.038, 0.038), (-0.036, 0.042), (-0.12, 0.034), (-0.121, 0.016),
               (-0.036, 0.022)), "metal", 0.84),
        Shape(((0.038, 0.03), (0.026, 0.02), (0.028, -0.008), (0.038, -0.012)), "metal", 0.9)]),
    "capacete_espacial": ("Capacete espacial", r"capacete (?:de )?(?:astronauta|espacial)|"
                          r"space helmet", [
        Shape(_oval(-0.034, 0.012, 0.104, 0.108), "shell"),
        Shape(_oval(-0.034, 0.012, 0.104, 0.108, 95, 265) + _oval(-0.020, 0.018, 0.088, 0.098, 265, 95),
              "shell", 0.78, ink=False),
        Shape(_oval(0.012, 0.012, 0.062, 0.070), "shell", 0.62),
        Shape(_oval(0.017, 0.012, 0.054, 0.060), "visor"),
        Shape(_oval(0.017, 0.012, 0.052, 0.058, 190, 350), "visor", 0.62, ink=False),
        Shape(((0.0, 0.052), (0.018, 0.060), (-0.012, 0.0), (-0.024, 0.012)), "visor", 2.0, ink=False),
        Shape(((0.032, 0.058), (0.040, 0.054), (0.012, 0.0), (0.004, 0.004)), "visor", 1.7, ink=False),
        Shape(_oval(-0.088, 0.004, 0.020, 0.024), "shell", 0.7),
        Shape(((0.030, -0.082), (0.026, -0.104), (-0.096, -0.104), (-0.106, -0.076), (-0.034, -0.094)),
              "shell", 0.66)]),
    "capacete_moto": ("Capacete de moto", r"capacetes? de moto\w*|motorcycle helmet", [
        Shape(_soft((0.050, 0.040), (0.030, 0.104), (-0.030, 0.128), (-0.096, 0.110), (-0.134, 0.050),
                    (-0.130, -0.030), (-0.104, -0.082), (-0.030, -0.098), (0.040, -0.100),
                    (0.074, -0.074), (0.066, -0.034), (0.052, -0.004)), "hat"),
        Shape(_soft((-0.060, 0.120), (-0.100, 0.104), (-0.134, 0.050), (-0.130, -0.030),
                    (-0.104, -0.082), (-0.030, -0.098), (0.030, -0.099), (-0.060, -0.070),
                    (-0.092, -0.010), (-0.088, 0.060)), "hat", 0.7, ink=False),
        Shape(_soft((0.000, 0.102), (-0.030, 0.114), (-0.066, 0.102), (-0.036, 0.094)), "hat", 1.35,
              ink=False),
        Shape(_soft((0.060, 0.030), (0.036, 0.050), (-0.044, 0.044), (-0.062, 0.010), (-0.040, -0.034),
                    (0.040, -0.040), (0.066, -0.026)), "glass"),
        Shape(((0.034, 0.036), (0.012, 0.038), (-0.010, -0.022), (0.006, -0.024)), "glass", 2.4,
              ink=False),
        Shape(((0.066, -0.060), (0.036, -0.062)), "hat", 0.4, line=True)]),
    "capacete_bombeiro": ("Capacete de bombeiro", r"(?:capacete (?:de )?)?bombeir[oa]s?|firefighters?|"
                          r"fire helmet", [
        Shape(((0.036, 0.036), (0.032, 0.076), (0.010, 0.112), (-0.030, 0.128), (-0.072, 0.120),
               (-0.106, 0.092), (-0.124, 0.040)), "fire"),
        Shape(((-0.072, 0.120), (-0.106, 0.092), (-0.124, 0.040), (-0.096, 0.040), (-0.088, 0.086)),
              "fire", 0.7, ink=False),
        Shape(((0.016, 0.110), (-0.030, 0.140), (-0.078, 0.130), (-0.110, 0.098), (-0.098, 0.092),
               (-0.070, 0.116), (-0.030, 0.124)), "fire", 1.2),
        Shape(((0.082, 0.032), (0.040, 0.024), (-0.040, 0.026), (-0.128, 0.018), (-0.186, -0.014),
               (-0.176, 0.016), (-0.128, 0.046), (-0.040, 0.050), (0.040, 0.046)), "fire", 0.86),
        Shape(((0.040, 0.046), (0.050, 0.084), (0.032, 0.112), (0.014, 0.084), (0.018, 0.048)), "gold"),
        Shape(((0.034, 0.056), (0.040, 0.080), (0.031, 0.098), (0.024, 0.080)), "gold", 0.6,
              ink=False)]),
    "nemes": ("Toucado de faraó", r"farao|faraos|pharaohs?|cleopatra|nemes", [
        Shape(((0.044, 0.040), (0.036, 0.086), (0.004, 0.118), (-0.046, 0.130), (-0.098, 0.118),
               (-0.136, 0.080), (-0.160, 0.020), (-0.180, -0.050), (-0.196, -0.140), (-0.150, -0.158),
               (-0.106, -0.146), (-0.092, -0.070), (-0.078, -0.010), (-0.062, 0.034), (-0.020, 0.044)),
              "gold"),
        Shape(((-0.025, 0.115), (0.023, 0.077), (0.033, 0.091), (-0.015, 0.129)), "blue",
              ink=False),
        Shape(((-0.079, 0.115), (-0.014, 0.077), (-0.006, 0.091), (-0.071, 0.129)), "blue",
              ink=False),
        Shape(((-0.121, 0.090), (-0.053, 0.062), (-0.047, 0.078), (-0.115, 0.106)), "blue",
              ink=False),
        Shape(((-0.148, 0.044), (-0.072, 0.022), (-0.068, 0.038), (-0.144, 0.060)), "blue",
              ink=False),
        Shape(((-0.167, -0.013), (-0.083, -0.023), (-0.081, -0.007), (-0.165, 0.003)), "blue",
              ink=False),
        Shape(((-0.182, -0.070), (-0.092, -0.074), (-0.092, -0.058), (-0.182, -0.054)), "blue",
              ink=False),
        Shape(((-0.190, -0.127), (-0.102, -0.127), (-0.102, -0.109), (-0.190, -0.109)), "blue",
              ink=False),
        Shape(((0.048, 0.034), (0.046, 0.058), (-0.020, 0.062), (-0.064, 0.052), (-0.064, 0.032),
               (-0.020, 0.042)), "gold", 1.12),
        Shape(((0.044, 0.056), (0.052, 0.082), (0.068, 0.092), (0.066, 0.112), (0.046, 0.108),
               (0.036, 0.084), (0.034, 0.060)), "gold", 0.9)]),
    "capacete_obra": ("Capacete de obra", r"capacetes? de (?:obras?|construcao|pedreir[oa]|seguranca)|"
                      r"pedreir[oa]s?|construtor(?:a|es)?|operari[oa]s? de obras?|hard hat|"
                      r"construction workers?|builders?", [
        Shape(_soft((0.044, 0.036), (0.036, 0.082), (0.006, 0.116), (-0.034, 0.128), (-0.078, 0.116),
                    (-0.108, 0.086), (-0.122, 0.036)), "hat"),
        Shape(((-0.078, 0.116), (-0.108, 0.086), (-0.122, 0.036), (-0.096, 0.036), (-0.088, 0.084)),
              "hat", 0.72, ink=False),
        Shape(((0.012, 0.106), (-0.004, 0.132), (-0.044, 0.142), (-0.084, 0.124), (-0.078, 0.114),
               (-0.036, 0.126), (-0.002, 0.116)), "hat", 1.12),
        Shape(((0.092, 0.030), (0.044, 0.024), (-0.040, 0.026), (-0.130, 0.024), (-0.134, 0.040),
               (-0.040, 0.046), (0.044, 0.048), (0.082, 0.042)), "hat", 0.9)]),
    "aureola": ("Auréola", r"aureolas?|\banj[oa]s?(?! ca[ií])|halo|angels?", [
        *(Shape((*_oval(-0.045, 0.188, 0.082, 0.027, *half),
                 *_oval(-0.045, 0.19, 0.056, 0.01, *half[::-1])), "gold", light, ink=False, level=True)
          for half, light in [((0, 180), 0.86), ((180, 360), 1.12)]),
        Shape((*_oval(-0.045, 0.188, 0.082, 0.027), (0.037, 0.188)), "ink", line=True, level=True),
        Shape((*_oval(-0.045, 0.19, 0.056, 0.01), (0.011, 0.19)), "ink", line=True, level=True)]),
    "chapeu_cozinheiro": ("Chapéu de cozinheiro", r"cozinheir[oa]s?|chefs?(?: de cozinha)?|padeir[oa]s?|"
                          r"chapeu de (?:cozinheir[oa]|chef)|chef hat", [
        Shape(((0.024, 0.090), (0.052, 0.112), (0.056, 0.146), (0.030, 0.170), (0.000, 0.172),
               (-0.028, 0.190), (-0.066, 0.188), (-0.090, 0.168), (-0.126, 0.164), (-0.146, 0.134),
               (-0.134, 0.104), (-0.106, 0.084)), "shell"),
        Shape(((-0.066, 0.188), (-0.090, 0.168), (-0.126, 0.164), (-0.146, 0.134), (-0.134, 0.104),
               (-0.106, 0.084), (-0.090, 0.090), (-0.108, 0.126), (-0.088, 0.156)), "shell", 0.78,
              ink=False),
        Shape(((0.012, 0.098), (0.022, 0.130), (0.014, 0.150)), "shell", 0.55, line=True),
        Shape(((-0.036, 0.098), (-0.040, 0.132), (-0.030, 0.160)), "shell", 0.55, line=True),
        Shape(((-0.080, 0.096), (-0.090, 0.128), (-0.078, 0.154)), "shell", 0.55, line=True),
        Shape(((0.032, 0.040), (0.030, 0.098), (-0.040, 0.100), (-0.116, 0.092), (-0.124, 0.036),
               (-0.040, 0.038)), "shell"),
        Shape(((-0.090, 0.094), (-0.116, 0.092), (-0.124, 0.036), (-0.094, 0.037)), "shell", 0.78,
              ink=False)]),
    "quepe": ("Quepe", r"quepes?|polici(?:al|ais)|police (?:cap|hat|officers?)|police(?:wo)?m[ae]n", [
        Shape(((0.034, 0.044), (0.054, 0.092), (0.040, 0.118), (-0.010, 0.124), (-0.070, 0.112),
               (-0.134, 0.088), (-0.140, 0.072), (-0.124, 0.036)), "navy"),
        Shape(((-0.070, 0.112), (-0.134, 0.088), (-0.140, 0.072), (-0.124, 0.036), (-0.098, 0.038),
               (-0.106, 0.074)), "navy", 0.66, ink=False),
        Shape(((0.034, 0.044), (0.036, 0.066), (-0.040, 0.062), (-0.128, 0.058), (-0.126, 0.034),
               (-0.040, 0.040)), "ink"),
        Shape(((0.084, 0.018), (0.072, 0.038), (0.034, 0.052), (-0.008, 0.046), (-0.004, 0.034),
               (0.040, 0.032)), "ink", 1.5),
        Shape(((0.024, 0.060), (0.038, 0.084), (0.028, 0.106), (0.012, 0.086)), "gold")]),
    "chapeu_pena": ("Chapéu com pena", r"chapeus?(?: \w+)? (?:com|de) (?:uma )?(?:penas?|plumas?)|"
                    r"mosqueteir[oa]s?|musketeers?|feathered hat", [
        *_WIDE_HAT, *_plume((-0.05, 0.066), 62, 0.17, 1.0)]),
    "chapeu": ("Chapéu de aba larga", r"chapeus?(?! (?:de palha|japones|conico|chines|pontudo|de "
               r"(?:brux[oa]|mag[oa]|cozinheir[oa]|chef)))|cowboys?|cowgirl|vaqueir[oa]|pistoleir[oa]|"
               r"(?<!straw )(?<!wizard )(?<!witch )hat|fedora", [
        *_WIDE_HAT]),
    "cocar": ("Cocar", r"cocar(?:es)?|penachos?|(?:feather|war) (?:headdress|bonnet)", [
        *(shape for x, y, turn, long in [
            (-0.122, 0.02, 128, 0.12), (-0.122, 0.04, 106, 0.135), (-0.112, 0.06, 84, 0.145),
            (-0.094, 0.066, 62, 0.15), (-0.072, 0.068, 42, 0.15), (-0.048, 0.066, 24, 0.145),
            (-0.022, 0.064, 8, 0.135), (0.006, 0.06, -8, 0.12)]
          for shape in _plume((x, y), turn, long, 1.0 if turn < 70 else 0.86)),
        Shape(((0.034, 0.04), (0.03, 0.068), (-0.04, 0.076), (-0.122, 0.066), (-0.13, 0.036),
               (-0.04, 0.046)), "trim"),
        *(Shape(((x, y), (x + 0.012, y + 0.011), (x + 0.024, y), (x + 0.012, y - 0.011)), "gold",
                ink=False) for x, y in [(-0.108, 0.054), (-0.066, 0.059), (-0.024, 0.059)])]),
    "nariz_palhaco": ("Rosto de palhaço", r"palhac[oa]s?|clowns?|nariz vermelho|red nose", [
        Shape(((-0.012, 0.016), (-0.006, 0.05), (0.002, 0.016)), "blue", ink=False),
        Shape(((-0.012, -0.018), (-0.007, -0.042), (0.0, -0.018)), "blue", ink=False),
        Shape(tuple((0.034 + 0.0165 * float(np.cos(a)), -0.014 + 0.0165 * float(np.sin(a)))
                    for a in np.linspace(0, 2 * np.pi, 14, endpoint=False)), "red"),
        Shape(tuple((0.037 + 0.005 * float(np.cos(a)), -0.008 + 0.004 * float(np.sin(a)))
                    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)), "red", 1.5, ink=False)]),
    "chapeu_mago": ("Chapéu pontudo", r"chapeu (?:pontudo|de (?:brux[oa]|mag[oa]))|brux[oa]s?|mag[oa]s?|"
                    r"feiticeir[oa]s?|wizards?|witch(?:es)?|mages?|sorcer\w+", [
        Shape(((0.034, 0.046), (0.014, 0.102), (-0.024, 0.158), (-0.076, 0.196), (-0.15, 0.198),
               (-0.176, 0.176), (-0.13, 0.17), (-0.112, 0.12), (-0.128, 0.042)), "hat"),
        Shape(((-0.076, 0.196), (-0.15, 0.198), (-0.176, 0.176), (-0.13, 0.17), (-0.112, 0.12),
               (-0.128, 0.042), (-0.092, 0.042), (-0.086, 0.12), (-0.098, 0.168)), "hat", 0.7,
              ink=False),
        Shape(((0.034, 0.046), (0.027, 0.068), (-0.04, 0.062), (-0.124, 0.07), (-0.128, 0.042)), "gold"),
        Shape(((0.1, 0.034), (0.05, 0.028), (-0.04, 0.026), (-0.13, 0.024), (-0.2, 0.026),
               (-0.13, 0.05), (-0.04, 0.048), (0.05, 0.05)), "hat"),
        Shape(((0.1, 0.034), (0.05, 0.028), (-0.04, 0.026), (-0.13, 0.024), (-0.2, 0.026),
               (-0.13, 0.035), (-0.04, 0.034), (0.05, 0.036)), "hat", 0.66, ink=False)]),
    "bone": ("Boné", r"bones?(?! (?:armou?r|sword))|baseball cap", [
        Shape(((0.03, 0.036), (0.03, 0.068), (0.012, 0.1), (-0.024, 0.12), (-0.066, 0.12),
               (-0.104, 0.098), (-0.124, 0.056), (-0.124, 0.028), (-0.04, 0.034)), "hat"),
        Shape(((-0.066, 0.12), (-0.104, 0.098), (-0.124, 0.056), (-0.124, 0.028), (-0.092, 0.031),
               (-0.09, 0.08)), "hat", 0.72, ink=False),
        Shape(((-0.012, 0.117), (-0.03, 0.08), (-0.034, 0.036)), "hat", 0.5, line=True),
        Shape(((0.092, 0.03), (0.082, 0.044), (0.03, 0.056), (-0.012, 0.046), (-0.012, 0.032),
               (0.034, 0.036)), "hat", 0.82)]),
    "touca_enfermeira": ("Touca de enfermagem", r"enfermeir[oa]s?|nurses?|toucas? de enfermeir[oa]|"
                         r"nurse caps?", [
        Shape(((0.012, 0.064), (0.028, 0.120), (-0.024, 0.138), (-0.084, 0.128), (-0.092, 0.082),
               (-0.040, 0.086)), "shell"),
        Shape(((0.012, 0.064), (0.016, 0.082), (-0.036, 0.102), (-0.091, 0.096), (-0.092, 0.082),
               (-0.040, 0.086)), "shell", 0.8, ink=False),
        Shape(((-0.022, 0.128), (-0.010, 0.126), (-0.014, 0.098), (-0.026, 0.100)), "red", ink=False),
        Shape(((-0.034, 0.120), (0.000, 0.116), (-0.002, 0.105), (-0.036, 0.109)), "red", ink=False)]),
    "touca": ("Touca", r"toucas?(?! de (?:banho|enfermeir[oa]))|gorros?|beanies?", [
        Shape(_soft((0.032, 0.046), (0.034, 0.096), (0.002, 0.130), (-0.050, 0.138), (-0.108, 0.118),
                    (-0.138, 0.066), (-0.130, 0.020), (-0.040, 0.040)), "hat"),
        Shape(_soft((-0.060, 0.132), (-0.106, 0.112), (-0.134, 0.066), (-0.126, 0.026), (-0.096, 0.034),
                    (-0.094, 0.084)), "hat", 0.72, ink=False),
        Shape(_soft((0.042, 0.036), (0.040, 0.070), (-0.040, 0.066), (-0.140, 0.044), (-0.138, 0.004),
                    (-0.040, 0.030)), "hat", 0.86),
        *(Shape(((x, 0.034 + 0.18 * min(x + 0.04, 0)), (x, 0.062 + 0.18 * min(x + 0.04, 0))), "hat", 0.5,
                line=True) for x in (0.018, -0.006, -0.030, -0.054, -0.078, -0.102))]),
    "bone_virado": ("Boné virado para trás", rf"bones?{_TURNED}|backwards? (?:baseball )?cap", [
        Shape(((-0.150, 0.004), (-0.182, -0.026), (-0.176, -0.040), (-0.136, -0.018), (-0.108, 0.012),
               (-0.120, 0.034)), "hat", 0.82),
        Shape(((0.03, 0.036), (0.03, 0.068), (0.012, 0.1), (-0.024, 0.12), (-0.066, 0.12),
               (-0.104, 0.098), (-0.124, 0.056), (-0.130, 0.012), (-0.112, 0.008), (-0.04, 0.034)),
              "hat"),
        Shape(((-0.066, 0.12), (-0.104, 0.098), (-0.124, 0.056), (-0.130, 0.012), (-0.112, 0.008),
               (-0.092, 0.028), (-0.09, 0.08)), "hat", 0.72, ink=False),
        Shape(((-0.012, 0.117), (-0.03, 0.08), (-0.034, 0.036)), "hat", 0.5, line=True),
        Shape(((0.03, 0.036), (0.031, 0.052), (-0.006, 0.050), (-0.006, 0.034)), "hat", 0.6)]),
    "capuz": ("Capuz", r"(?<!moletom com )(?<!moletom de )(?<!casaco com )(?<!jaqueta com )"
              r"(?:capuz(?:es)?(?! (?:de )?ninja)|hood)|encapuzad[oa]s?|hooded", [
        Shape(_soft((0.036, 0.038), (0.034, 0.080), (0.010, 0.116), (-0.034, 0.136), (-0.088, 0.134),
                    (-0.142, 0.112), (-0.186, 0.088), (-0.158, 0.040), (-0.152, -0.020),
                    (-0.134, -0.078), (-0.092, -0.114), (-0.030, -0.110), (-0.002, -0.084),
                    (-0.032, -0.066), (-0.052, -0.024), (-0.050, 0.016), (-0.022, 0.042),
                    (0.010, 0.046)), "hat"),
        Shape(_soft((-0.088, 0.128), (-0.138, 0.106), (-0.174, 0.084), (-0.154, 0.040),
                    (-0.147, -0.020), (-0.130, -0.070), (-0.092, -0.106), (-0.074, -0.106),
                    (-0.108, -0.062), (-0.118, -0.010), (-0.112, 0.050), (-0.100, 0.092)), "hat", 0.7,
              ink=False),
        Shape(_soft((0.034, 0.040), (0.033, 0.056), (0.006, 0.064), (-0.034, 0.056), (-0.064, 0.022),
                    (-0.066, -0.026), (-0.044, -0.076), (-0.020, -0.094), (-0.008, -0.082),
                    (-0.032, -0.066), (-0.052, -0.024), (-0.050, 0.016), (-0.022, 0.042),
                    (0.010, 0.046)), "hat", 0.52, ink=False),
        Shape(((-0.092, 0.092), (-0.104, 0.040), (-0.100, -0.010)), "hat", 0.45, line=True),
        Shape(((-0.072, -0.066), (-0.050, -0.090)), "hat", 0.45, line=True)]),
    "oculos": ("Óculos", r"oculos|glasses|goggles|sunglasses", [
        Shape(((-0.02, 0.011), (0.017, 0.011), (0.013, -0.013), (-0.013, -0.013)), "glass"),
        Shape(((-0.012, 0.007), (-0.002, 0.007), (-0.008, -0.007), (-0.013, -0.004)), "glass", 2.2,
              ink=False),
        Shape(((-0.02, 0.008), (-0.062, 0.006)), "ink", line=True)]),
    "mascara_gas": ("Máscara de gás", r"mascaras? (?:de |contra |anti)?gas|gas masks?", [
        Shape(((-0.066, 0.022), (-0.118, 0.034)), "ink", line=True),
        Shape(((-0.050, -0.030), (-0.112, -0.026)), "ink", line=True),
        Shape(_soft((0.040, 0.030), (0.000, 0.040), (-0.044, 0.034), (-0.060, 0.000), (-0.052, -0.050),
                    (-0.022, -0.082), (0.022, -0.082), (0.046, -0.050), (0.048, -0.010)), "rubber"),
        Shape(_soft((-0.026, 0.032), (-0.060, 0.022), (-0.060, -0.040), (-0.022, -0.082),
                    (-0.004, -0.080), (-0.034, -0.030)), "rubber", 0.7, ink=False),
        Shape(_oval(0.006, 0.004, 0.024, 0.022), "visor"),
        Shape(((-0.006, 0.012), (0.004, 0.018), (0.000, 0.000), (-0.008, -0.002)), "visor", 1.9,
              ink=False),
        Shape(_soft((0.026, -0.032), (0.060, -0.022), (0.078, -0.052), (0.056, -0.082), (0.022, -0.070)),
              "metal", 0.8),
        Shape(((0.060, -0.030), (0.070, -0.052), (0.056, -0.074)), "metal", 0.4, line=True)]),
    "mascara_tribal": ("Máscara de madeira", r"mascaras? (?:tribal|tribais|xamanica|ritual|"
                       r"de (?:madeira|xama|ritual|osso))|(?:tribal|wooden) masks?", [
        *_plume((-0.004, 0.084), 24, 0.105, 0.8), *_plume((0.006, 0.09), 4, 0.125, 1.0),
        *_plume((0.016, 0.086), -14, 0.1, 0.9),
        Shape(((-0.05, 0.016), (-0.118, 0.03)), "ink", line=True),
        Shape(_soft((0.034, 0.104), (-0.012, 0.106), (-0.046, 0.07), (-0.058, 0.0), (-0.044, -0.064),
                    (-0.004, -0.106), (0.036, -0.112), (0.056, -0.06), (0.066, -0.008), (0.054, 0.05)),
              "wood"),
        Shape(_soft((-0.012, 0.104), (-0.046, 0.07), (-0.058, 0.0), (-0.044, -0.064), (-0.004, -0.106),
                    (-0.016, -0.06), (-0.034, 0.0), (-0.024, 0.06)), "wood", 0.7, ink=False),
        Shape(((-0.018, 0.02), (0.024, 0.006), (0.026, -0.01), (-0.004, -0.012)), "ink"),
        Shape(_oval(0.01, -0.001, 0.0065, 0.0055), "fire", 1.3, ink=False),
        Shape(((-0.014, 0.06), (0.044, 0.046), (0.044, 0.034), (-0.018, 0.044)), "red", ink=False),
        Shape(((-0.024, -0.034), (0.006, -0.028), (0.002, -0.04), (-0.022, -0.046)), "bone", ink=False),
        Shape(((-0.018, -0.054), (0.01, -0.044), (0.006, -0.056), (-0.014, -0.066)), "bone", ink=False),
        Shape(((0.02, -0.06), (0.052, -0.05), (0.046, -0.082), (0.024, -0.086)), "ink"),
        Shape(((0.026, -0.062), (0.034, -0.06), (0.03, -0.072)), "bone", ink=False),
        Shape(((0.038, -0.058), (0.046, -0.055), (0.042, -0.068)), "bone", ink=False)]),
    "charuto": ("Charuto", r"charutos?|cigars?", [
        Shape(((0.016, -0.050), (0.074, -0.044), (0.075, -0.057), (0.017, -0.062)), "cigar"),
        Shape(((0.066, -0.045), (0.078, -0.043), (0.079, -0.057), (0.067, -0.058)), "red", 1.2,
              ink=False)]),
    "tapa_olho": ("Tapa-olho", r"tapa.olho|eye ?patch|pirat[ae]s?", [
        Shape(((-0.017, 0.012), (0.012, 0.012), (0.012, -0.004), (-0.002, -0.017),
               (-0.015, -0.006)), "ink"),
        Shape(((0.012, 0.012), (0.026, 0.024)), "ink", line=True),
        Shape(((-0.017, 0.010), (-0.066, 0.024)), "ink", line=True)]),
}
# From the nose joint to the painted eye of each body, ahead and up, in body heights.
_EYES = {"": (-0.029, 0.0155), "feminino": (-0.035, 0.015), "gigante": (-0.011, 0.0225)}
_HATS = {"chapeu": 0.05, "chapeu_pena": 0.05,
         "chapeu_mago": 0.048, "capacete_moto": 0.03, "touca": 0.05, "bone": 0.046,
         "bone_virado": 0.046, "quepe": 0.046,
         "capacete_bombeiro": 0.046, "capacete_obra": 0.044, "nemes": 0.044,
         "chapeu_cozinheiro": 0.046,
         "capuz": 0.05}  # no hair shows above this height
_NAPE = -0.06  # hair further back than this is behind the crown of a hat
_ON_THE_FACE = {"oculos", "tapa_olho", "nariz_palhaco", "mascara_gas", "mascara_tribal", "charuto"}
# Unless the text names another.
_OF_A_TRADE = {"capacete_bombeiro", "capacete_obra", "nemes", "quepe", "chapeu_cozinheiro",
               "touca_enfermeira"}
_ROOM = 0.27  # the tallest piece fits in this, around the eye
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_COLOURS = {"bone": "#e8dcc0", "gold": "#e6b43c", "glass": "#2c3a4e", "ink": "#22202a",
            "plume": "#f0ece2", "red": "#d8322c", "blue": "#2f62c4", "shell": "#e4e7ee",
            "visor": "#c98a2a", "fire": "#c9352a", "navy": "#2c3862", "rubber": "#4a4e48",
            "cigar": "#7a4a2a", "wood": "#a8703c"}


def gear_of(prompt: str, but: Collection[str] = ()) -> list[str]:
    """The pieces that a text asks for. An elf has long ears and a king has a crown."""
    text = plain(prompt)
    found = [name for name, (_, words, _) in GEAR.items()
             if name not in but and re.search(rf"\b(?:{words})\b", text)
             and not re.search(rf"{_NO}(?:{words})\b", text)]
    if "chapeu_mago" in found:
        if re.search(rf"{_NO}(?:chapeu|hat)\b", text) or _HATS.keys() & set(found) == {"bone"}:
            found.remove("chapeu_mago")
        elif "chapeu" in found:  # the hat of a witch is one hat
            found.remove("chapeu")
    if "capuz" in found:  # one thing on the head: a wizard with a hood goes without the hat
        found = [name for name in found if name == "capuz" or name not in _HATS]
    if "chapeu_pena" in found and "chapeu" in found:
        found.remove("chapeu")
    if "bone_virado" in found and "bone" in found:
        found.remove("bone")
    if {"capacete_obra", "elmo"} <= set(found) and not re.search(r"\belmos?\b", text):
        found.remove("elmo")  # the helmet of a builder is a hard hat
    own = [name for name in found if name in _OF_A_TRADE]
    if own and {"elmo", "chapeu", "chapeu_pena", "bone", "bone_virado", "touca",
                "capacete_espacial", "capacete_moto"} & set(found):
        found = [name for name in found if name not in own]  # the text gives the head something else
    return found


def wear(
    drawings: Mapping[str, Drawing], names: Collection[str], materials: Mapping[str, str],
    body: str = "",
) -> dict[str, Drawing]:
    """Every pose with these pieces on its head. ``body`` tells where the eye of that face is."""
    shapes = [s for name in names for s in GEAR[name][2]]
    if not shapes:
        return dict(drawings)
    colours = {**_COLOURS, "skin": materials["skin"], "metal": materials.get("armor", "#a9b4c6"),
               "trim": materials["cape"], "hat": materials.get("hat", "#5e3f2c")}
    hats = [_HATS[name] for name in names if name in _HATS]
    if hats:
        hood = "capuz" in names
        drawings = {pose: _flat(d, min(hats), body, pose, hood) for pose, d in drawings.items()}
    round_the_head = [s for name in names if name not in _ON_THE_FACE for s in GEAR[name][2]]
    return {pose: _with(d, round_the_head if looks_away(d, body, pose) else shapes, colours, body, pose)
            for pose, d in drawings.items()}


def looks_away(drawing: Drawing, body: str = "", pose: str = "") -> bool:
    """Only hair where the eye would be."""
    seen = eye_of(drawing, body, pose)
    if seen is None or drawing.stuff is None or drawing.limbs is None:
        return False
    eye = seen[0]
    y, x = np.mgrid[: drawing.limbs.shape[0], : drawing.limbs.shape[1]]
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    face = (drawing.limbs == _HEAD) & (drawing.image[..., 3] > 0) & (
        np.hypot(x - eye[0], y - eye[1]) < 0.045)
    return bool(face.any()) and float((drawing.stuff[face] == MADE_OF.index("hair")).mean()) > 0.7


def eye_of(drawing: Drawing, body: str = "", pose: str = "") -> tuple[np.ndarray, np.ndarray] | None:
    """Where the eye is painted, in body heights, and the way that the face looks."""
    if drawing.stuff is None or drawing.limbs is None:
        return None
    at = drawing.joints
    ears = [at[k][:2] for k in ("ear_r", "ear_l") if k in at]
    if not ears:
        return None
    nose, ear = at["nose"][:2], np.asarray(sum(ears) / len(ears))
    ahead = (nose - ear) / max(float(np.hypot(*(nose - ear))), 1e-6)
    away = _EYES.get(body, _EYES[""])
    guess = nose + ahead * away[0] + up_of(ahead) * away[1]
    y, x = np.mgrid[: drawing.limbs.shape[0], : drawing.limbs.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    white = (drawing.limbs == _HEAD) & (drawing.stuff == 0) & (
        drawing.image[..., :3].min(-1) > 165) & (drawing.image[..., 3] > 200)
    around = [(guess, 0.018), (guess, 0.05), (nose, 0.07)]
    for spot, reach in around[:1] if body == "gigante" else around:  # his brows are white too
        near = white & (np.hypot(x - spot[0], y - spot[1]) < reach)
        if near.sum() >= 6:
            return np.array([np.median(x[near]), np.median(y[near])]), ahead
    return guess, ahead


def _flat(drawing: Drawing, height: float, body: str, pose: str, hood: bool = False) -> Drawing:
    """The hair above this height goes under the hat, and the hair at the back into a hood."""
    seen = eye_of(drawing, body, pose)
    if seen is None or drawing.limbs is None:
        return drawing
    eye, ahead = seen
    up = up_of(ahead)
    y, x = np.mgrid[: drawing.limbs.shape[0], : drawing.limbs.shape[1]].astype(np.float32)
    x = (x - drawing.ground[0]) / drawing.scale - float(eye[0])
    y = (drawing.ground[1] - y) / drawing.scale - float(eye[1])
    above = (drawing.limbs == _HEAD) & (x * up[0] + y * up[1] > height)
    head = (drawing.limbs == _HEAD) & (drawing.image[..., 3] > 128)
    if above.any() and _large(head & ~above, drawing.scale) > _large(head, drawing.scale):
        above &= x * ahead[0] + y * ahead[1] > _NAPE  # a pony tail that flies up stays on the head
    if hood and drawing.stuff is not None:
        back = x * ahead[0] + y * ahead[1]  # the ink of a pony tail is not marked as hair
        above |= (drawing.limbs == _HEAD) & (
            (drawing.stuff == MADE_OF.index("hair")) & (back < -0.1) | (back < -0.17))
    image, limbs = drawing.image.copy(), drawing.limbs.copy()
    image[above], limbs[above] = 0, 0
    return replace(drawing, image=image, limbs=limbs)


def _large(mask: np.ndarray, scale: float) -> int:
    """How many pieces that are more than a crumb."""
    return int((pieces(mask)[1] > (0.02 * scale) ** 2).sum())


def up_of(ahead: np.ndarray) -> np.ndarray:
    sign = 1.0 if ahead[0] >= 0 else -1.0
    return np.array([-sign * float(ahead[1]), sign * float(ahead[0])])


def _with(
    drawing: Drawing, shapes: list[Shape], colours: Mapping[str, str], body: str, pose: str,
) -> Drawing:
    seen = eye_of(drawing, body, pose) if shapes else None
    if seen is None:
        return drawing
    eye, ahead = seen
    assert drawing.limbs is not None and drawing.stuff is not None
    up = up_of(ahead)
    margin = round(_ROOM * drawing.scale)
    pad = ((margin, margin), (margin, margin))
    image, limbs, stuff = (np.pad(drawing.image, (*pad, (0, 0))), np.pad(drawing.limbs, pad),
                           np.pad(drawing.stuff, pad))
    ground = (drawing.ground[0] + margin, drawing.ground[1] + margin)
    middle = (ground[0] + eye[0] * drawing.scale, ground[1] - eye[1] * drawing.scale)
    reach = round(_ROOM * drawing.scale)
    x0, y0 = max(int(middle[0]) - reach, 0), max(int(middle[1]) - reach, 0)
    x1, y1 = min(x0 + 2 * reach, image.shape[1]), min(y0 + 2 * reach, image.shape[0])

    def spot(point: Point, level: bool = False) -> Point:
        at = eye + ahead * point[0] + up * point[1]
        if level and abs(ahead[0]) > 0.7:
            at = eye + np.array([float(np.sign(ahead[0])) * point[0], point[1]])
        return ((ground[0] + float(at[0]) * drawing.scale - x0) * _FINE,
                (ground[1] - float(at[1]) * drawing.scale - y0) * _FINE)

    window = image[y0:y1, x0:x1].astype(np.float32)
    arms = np.isin(limbs[y0:y1, x0:x1], _ARMS) & (window[..., 3] > 0)
    new = np.zeros(arms.shape, bool)
    for behind in (True, False):
        layer = Image.new("RGBA", ((x1 - x0) * _FINE, (y1 - y0) * _FINE))
        pen = ImageDraw.Draw(layer)
        width = max(2, round(0.0042 * drawing.scale * _FINE))
        for shape in shapes:
            if shape.behind is not behind:
                continue
            base = colours[shape.colour]
            tone = tuple(min(255, round(int(base[i:i + 2], 16) * shape.light)) for i in (1, 3, 5))
            points = [spot(p, shape.level) for p in shape.outline]
            if shape.line:
                pen.line(points, fill=(*tone, 255), width=width, joint="curve")
                continue
            pen.polygon(points, fill=(*tone, 255))
            if shape.ink:
                pen.line([*points, points[0], points[1]], fill=(*_INK, 255), width=width, joint="curve")
        art = np.asarray(layer.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)).astype(np.float32)
        over = art[..., 3:] / 255 * ~arms[..., None]
        under = window[..., 3:] / 255
        if behind:
            over = over * (1 - under)
        total = over + under * (1 - over)
        rgb = (art[..., :3] * over + window[..., :3] * under * (1 - over)) / np.maximum(total, 1e-6)
        window = np.dstack([rgb, total * 255])
        new |= over[..., 0] > 0.5
    image[y0:y1, x0:x1] = window.round().clip(0, 255).astype(np.uint8)
    limbs[y0:y1, x0:x1][new], stuff[y0:y1, x0:x1][new] = _HEAD, 0
    ys, xs = np.nonzero(image[..., 3])
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return replace(drawing, image=image[top:bottom, left:right], limbs=limbs[top:bottom, left:right],
                   stuff=stuff[top:bottom, left:right], ground=(ground[0] - left, ground[1] - top))
