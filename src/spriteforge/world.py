"""Small playable maps seen from above, put together from the same tiles and objects as a genre pack.

A map is a plan (which ground is in which cell, what stands where, which creatures live there) and the
pictures drawn from it. The plan has no pixels, so an engine can read it as data and use its own art.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from spriteforge.animation.poses import BUILTIN
from spriteforge.domain.base import slugify
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.genres import GENRES
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.tileset_spec import Material
from spriteforge.domain.view_spec import Direction, ViewKind, ViewSpec
from spriteforge.render.character import fit_character, render_character
from spriteforge.render.noise import fractal
from spriteforge.standalone import render_standalone
from spriteforge.tiles.autotile import blob_mask, neighbour_mask, reduce_mask
from spriteforge.tiles.ground import LIQUIDS, decorated, edge, ground, scraps

Cells = NDArray[np.bool_]
Rgba = NDArray[np.uint8]
TILE = 32
TRACK: Material = "asphalt"
PHASES = 4  # drawings of moving water


@dataclass(frozen=True)
class Thing:
    """An object on the map. ``x`` and ``y`` are where it touches the ground, in cells."""

    prompt: str
    width: int
    height: int
    x: float
    y: float
    solid: float = 0.0  # radius that nobody walks through, in cells; 0 = flat or small
    facing: Direction | None = None


@dataclass(frozen=True)
class Herd:
    """Creatures of one kind that walk about inside a rectangle of cells."""

    prompt: str
    count: int
    area: tuple[float, float, float, float]
    size: int = 64
    hostile: bool = False


@dataclass
class World:
    genre: str
    title: str
    base: Material
    cols: int = 30
    rows: int = 20
    seed: int = 1
    layers: list[tuple[Material, Cells]] = field(default_factory=list)
    things: list[Thing] = field(default_factory=list)
    herds: list[Herd] = field(default_factory=list)
    lines: list[tuple[float, float, float, float]] = field(default_factory=list)  # white boxes, in cells
    start: tuple[float, float] = (15.0, 11.0)
    view: ViewKind = "topdown"
    paint: list[tuple[str, list[tuple[float, float]]]] = field(default_factory=list)  # colour, corners
    route: list[tuple[float, float]] = field(default_factory=list)  # the middle of a race track
    lane: float = 0.0  # from the middle of the track to its edge, in cells

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng([self.seed, 41])
        self.closed = self.cells()  # walls and other ground that nobody enters

    # --- planning ---------------------------------------------------------------------
    def cells(self) -> Cells:
        return np.zeros((self.rows, self.cols), dtype=bool)

    def box(self, material: Material, x0: int, y0: int, x1: int, y1: int) -> None:
        cells = self.cells()
        cells[y0:y1, x0:x1] = True
        self._lay(material, cells)

    def pool(self, material: Material, x: float, y: float, rx: float, ry: float) -> None:
        """A patch with an irregular outline."""
        cy, cx = np.mgrid[: self.rows, : self.cols] + 0.5
        rough = (fractal(self.cols, self.rows, 4, 2, self.rng)[: self.rows, : self.cols] - 0.5) * 0.7
        self._lay(material, np.hypot((cx - x) / rx, (cy - y) / ry) + rough < 1)

    def road(self, material: Material, *points: tuple[int, int], width: int = 2) -> None:
        """Straight stretches from corner to corner."""
        cells = self.cells()
        for (ax, ay), (bx, by) in pairwise(points):
            x0, x1, y0, y1 = min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)
            cells[max(0, y0): y1 + width, max(0, x0): x1 + width] = True
        self._lay(material, cells)

    def circuit(self, corners: list[tuple[float, float]], lane: float) -> None:
        """A closed track that bends smoothly through the corners, with kerbs and a finish line."""
        knots = np.array(corners, dtype=float)
        a, b, c, d = (np.roll(knots, k, axis=0)[:, None] for k in (1, 0, -1, -2))
        t = np.linspace(0, 1, 40, endpoint=False)[None, :, None]
        curve = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
                       + (3 * b - a - 3 * c + d) * t**3)
        curve = curve.reshape(-1, 2)
        # Points at equal distances, about half a cell.
        closed = np.vstack([curve, curve[:1]])
        along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
        count = round(along[-1] * 2)
        at = np.linspace(0, along[-1], count, endpoint=False)
        middle = np.stack([np.interp(at, along, closed[:, k]) for k in (0, 1)], axis=1)
        middle = np.mean([np.roll(middle, k, axis=0) for k in range(-6, 7)], axis=0)  # no sharp corner
        ahead = np.roll(middle, -1, axis=0) - np.roll(middle, 1, axis=0)
        ahead /= np.hypot(*ahead.T)[:, None]
        side = np.stack([-ahead[:, 1], ahead[:, 0]], axis=1)
        self.route, self.lane = [(float(x), float(y)) for x, y in middle], lane
        cy, cx = np.mgrid[: self.rows, : self.cols] + 0.5
        near = np.min(np.hypot(cx[..., None] - middle[:, 0], cy[..., None] - middle[:, 1]), axis=-1)
        self._lay(TRACK, near < lane + 0.6)

        def strip(i: int, inner: float, outer: float, colour: str) -> None:
            j = (i + 1) % count
            ends, ways = (middle[i], middle[j]), (side[i], side[j])
            out = (ends[0] + ends[1] + (ways[0] + ways[1]) * outer) / 2
            if np.hypot(*(middle - out).T).min() < abs(outer) - 0.03:
                return  # inside a tight bend the edge would fold over itself
            self.paint.append((colour, [(float(p[0]), float(p[1])) for p in (
                ends[0] + ways[0] * inner, ends[1] + ways[1] * inner,
                ends[1] + ways[1] * outer, ends[0] + ways[0] * outer)]))

        came, goes = np.roll(ahead, 3, axis=0), np.roll(ahead, -3, axis=0)
        turn = came[:, 0] * goes[:, 1] - came[:, 1] * goes[:, 0]
        bend = np.convolve(np.concatenate([turn[-4:], turn, turn[:4]]), np.ones(9) / 9, "valid")
        for i in range(count):
            for edge_of in (-1, 1):
                if abs(bend[i]) > 0.22:
                    colour = "#d8434a" if i // 2 % 2 else "#f2efe6"
                    strip(i, edge_of * (lane - 0.05), edge_of * (lane - 0.42), colour)
                else:
                    strip(i, edge_of * (lane - 0.05), edge_of * (lane - 0.14), "#e8e6dc")
            if i % 6 < 3 and abs(bend[i]) <= 0.22:
                strip(i, -0.05, 0.05, "#c9c6b8")
        squares = 10
        for row in range(3):
            for k in range(squares):
                x0 = -lane + 0.15 + k * (2 * lane - 0.3) / squares
                strip(row - 1 if row else count - 1, x0, x0 + (2 * lane - 0.3) / squares,
                      "#f4f2ea" if (row + k) % 2 else "#1d1d26")

    def _lay(self, material: Material, cells: Cells) -> None:
        for _, below in self.layers:
            below &= ~cells  # the newest ground wins
        for i, (known, old) in enumerate(self.layers):
            if known == material:
                self.layers[i] = (known, old | cells)
                return
        self.layers.append((material, cells))

    def put(self, prompt: str, size: int | tuple[int, int], x: float, y: float, solid: float = 0.0,
            facing: Direction | None = None) -> None:
        w, h = size if isinstance(size, tuple) else (size, size)
        self.things.append(Thing(prompt, w, h, x, y, solid, facing))

    def taken(self) -> Cells:
        """Cells with another ground, or close to an object or to the start."""
        used = self.cells()
        for _, cells in self.layers:
            used |= cells
        cy, cx = np.mgrid[: self.rows, : self.cols] + 0.5
        if self.route:  # a tree is wide, and a car that slides needs room
            way = np.array(self.route)
            near = np.min(np.hypot(cx[..., None] - way[:, 0], cy[..., None] - way[:, 1]), axis=-1)
            used |= near < self.lane + 1.5
        for t in self.things:
            wide = max(t.width / TILE / 2 * 0.8, 0.6)
            used |= (abs(cx - t.x) < wide + 0.5) & (cy < t.y + 0.7) & (cy > t.y - t.height / TILE * 0.7)
        return np.asarray(used | (np.hypot(cx - self.start[0], cy - self.start[1]) < 2))

    def sprinkle(self, count: int, *kinds: tuple[str, int, float]) -> None:
        """Objects such as trees and stones wherever the ground is still free."""
        planned = self.taken()
        for i in range(count):
            prompt, size, solid = kinds[i % len(kinds)]
            hidden = planned.copy()  # a tall tree may not cover what the plan put behind it
            for up in range(1, size // TILE + 1):
                hidden[up:] |= planned[:-up]
            if size > TILE * 2:
                hidden[:, 1:] |= hidden[:, :-1].copy()
                hidden[:, :-1] |= hidden[:, 1:].copy()
            free = np.argwhere(~(self.taken() | hidden)[1:-1, 1:-1]) + 1
            if not len(free):
                continue
            y, x = free[self.rng.integers(len(free))]
            self.put(prompt, size, x + 0.3 + 0.4 * self.rng.random(), y + 0.6 + 0.3 * self.rng.random(),
                     solid)

    def fence(self, x0: int, y0: int, x1: int, y1: int, gate: int) -> None:
        """A closed yard with one opening in its lower side."""
        for x in range(x0, x1):
            self.put("cerca", 36, x + 0.5, y0, 0.5)
            if x != gate:
                self.put("cerca", 36, x + 0.5, y1, 0.5)
        for y in range(y0, y1):
            for x in (x0, x1):
                self.put("cerca", 36, x, y + 0.75, 0.42, Direction.E)

    # --- reading ----------------------------------------------------------------------
    def blocked(self) -> Cells:
        """Cells that nobody can walk on: water, lava, walls."""
        out = self.closed.copy()
        for material, cells in self.layers:
            if material in LIQUIDS:
                out |= cells
        return out

    def grid(self) -> list[list[str]]:
        """The material of every cell, row by row."""
        names = np.full((self.rows, self.cols), self.base, dtype=object)
        for material, cells in self.layers:
            names[cells] = material
        return [[str(n) for n in row] for row in names]

    def data(self) -> dict[str, Any]:
        """The plan as plain data for an engine."""
        route = [[round(x, 2), round(y, 2)] for x, y in self.route]
        return {
            "schema": "eden/map@1", "genre": self.genre, "title": self.title, "tile_size": TILE,
            "columns": self.cols, "rows": self.rows, "base": self.base, "cells": self.grid(),
            "blocked": [[int(c) for c in row] for row in self.blocked()], "start": list(self.start),
            "objects": [{
                "prompt": t.prompt, "width": t.width, "height": t.height, "x": round(t.x, 2),
                "y": round(t.y, 2), "solid": t.solid, "facing": t.facing.value if t.facing else None,
            } for t in sorted(self.things, key=lambda t: t.y)],
            "creatures": [{"prompt": h.prompt, "count": h.count, "area": list(h.area), "size": h.size,
                           "hostile": h.hostile} for h in self.herds],
            **({"track": {"lane": self.lane, "route": route}} if route else {})}


# --- the maps -----------------------------------------------------------------------------------
def _farm(w: World) -> None:
    w.pool("water", 25, 15.5, 4.2, 3)
    w.road("path", (7, 6), (7, 11), (21, 11), width=1)
    w.road("path", (15, 6), (15, 11), width=1)
    w.box("soil", 2, 13, 8, 17)
    w.box("soil", 10, 13, 16, 17)
    w.put("casa", 128, 7.5, 6, 1.6)
    w.put("celeiro", 144, 15.5, 6, 1.8)
    w.put("poço", 64, 11.4, 6.4, 0.6)
    w.put("espantalho", (48, 64), 9, 15.2, 0.3)
    w.put("feno", 44, 18.6, 6.2, 0.5)
    w.put("feno", 44, 19.4, 6.7, 0.5)
    w.put("barril", 36, 4.8, 6.2, 0.35)
    for y, left, right in ((13, "milho", "tomate"), (14, "milho", "tomate"),
                           (15, "cenoura", "abóbora"), (16, "cenoura", "abóbora")):
        size = (28, 44) if y < 15 else (26, 26)
        for x in range(6):
            w.put(left, size, 2.5 + x, y + 0.8)
            w.put(right, size, 10.5 + x, y + 0.8)
    w.fence(21, 3, 28, 9, 24)
    w.start = (12, 11.5)
    w.herds += [Herd("vaca", 2, (21.8, 4, 27.4, 8.4), 72), Herd("ovelha", 2, (21.8, 4, 27.4, 8.4), 60),
                Herd("galinha", 3, (3, 7.5, 13, 10.5), 36), Herd("porco", 1, (21.8, 4, 27.4, 8.4), 56),
                Herd("cavalo", 1, (17, 8, 20, 17), 80)]
    w.sprinkle(16, ("árvore", 96, 0.4), ("macieira", 88, 0.4), ("flores", 26, 0), ("arbusto", 40, 0.4))


def _woods(w: World) -> None:
    w.pool("water", 24, 5, 4.5, 3)
    w.pool("leaves", 7, 14, 5, 3.5)
    w.pool("dirt", 15, 10, 4.5, 3)
    w.put("fogueira", 48, 15, 9.8, 0.4)
    w.put("barraca", 88, 12.2, 9, 1.0)
    w.put("caixa", 38, 18, 9.2, 0.4)
    w.put("kit médico", 26, 18.3, 10.8)
    w.put("lata", 20, 13.4, 11.2)
    w.start = (15, 11.4)
    w.herds += [Herd("zumbi", 3, (3, 12, 12, 18), 64, True),
                Herd("aranha", 2, (19, 12, 28, 18), 56, True),
                Herd("cobra", 1, (3, 2, 10, 8), 48, True),
                Herd("lobisomem", 1, (12, 2, 19, 7), 112, True)]
    w.sprinkle(44, ("árvore", 96, 0.4), ("pinheiro", 96, 0.4), ("árvore morta", 88, 0.35),
               ("toco", 40, 0.4), ("pedra", 44, 0.45), ("minério", 44, 0.45), ("arbusto", 40, 0.4))


def _crypt(w: World) -> None:
    w.closed[:] = True
    w.closed[2:18, 3:27] = False
    w.box("brick", 3, 0, 27, 2)
    w.box("stone", 3, 2, 27, 18)
    w.pool("lava", 7, 14, 3.2, 2.3)
    w.pool("lava", 23.5, 5.5, 3, 2.2)
    for col in (8, 13, 18, 23):
        for row in (4, 9, 16):
            if not w.blocked()[row - 1: row + 1, col - 1: col + 1].any():
                w.put("pilar", (48, 72), col - 0.5, row, 0.4)
    w.put("portal", 104, 15.2, 4.4, 1.0)
    w.put("baú", 44, 25, 15.6, 0.45)
    w.put("baú", 44, 4.6, 4.4, 0.45)
    w.put("estátua", (52, 80), 10.4, 4.6, 0.45)
    w.put("estátua", (52, 80), 20.0, 4.6, 0.45)
    for tx, ty in ((4, 9), (26, 9.5), (12, 17.2), (19, 17.2)):
        w.put("tocha", (28, 44), tx, ty, 0.2)
    for grave in (20, 21.6, 23.2):
        w.put("túmulo", 44, grave, 13.2, 0.4)
    w.put("cristal", 44, 4.4, 17, 0.4)
    w.start = (15, 11.5)
    w.herds += [Herd("esqueleto com espada", 3, (18, 11, 26, 16.5), 80, True),
                Herd("golem de pedra", 1, (12, 13, 17, 16.5), 96, True),
                Herd("aranha", 2, (4, 5, 12, 11), 64, True),
                Herd("demônio com asas e tridente", 1, (12, 5.6, 18, 8.4), 152, True)]


def _town(w: World) -> None:
    w.road("asphalt", (0, 9), (29, 9), width=4)
    w.road("asphalt", (20, 0), (20, 19), width=4)
    w.pool("dirt", 8, 4, 4, 2)
    for x in range(1, 30, 3):
        w.lines.append((x, 10.95, x + 1.2, 11.05))
    w.put("carro de polícia", 88, 6, 11.6, 0.9, Direction.E)
    w.put("táxi", 88, 13.4, 10.2, 0.9, Direction.SW)
    w.put("carro cinza", 88, 22, 5.6, 0.9, Direction.S)
    w.put("tanque de guerra", 96, 26.4, 12, 1.0, Direction.W)
    w.put("pneus", 44, 18.4, 8.6, 0.45)
    w.put("barril", 40, 17.2, 8.4, 0.4)
    for bx in (9.6, 10.8, 10.2):
        w.put("caixa", 40, bx, 8.3 if bx != 10.2 else 7.6, 0.45)
    w.put("kit médico", 28, 25, 7.8)
    w.start = (16, 11.8)
    w.herds += [Herd("zumbi", 4, (2, 13.5, 18, 18.5), 64, True),
                Herd("aranha", 2, (25, 14, 29, 18), 60, True),
                Herd("olho voador", 2, (3, 2, 17, 7), 48, True),
                Herd("escorpião gigante", 1, (24.4, 2, 28.6, 7), 128, True)]
    w.sprinkle(18, ("árvore morta", 88, 0.35), ("pedra", 44, 0.45), ("cacto", 56, 0.3),
               ("pedra", 32, 0.3))


def _kingdom(w: World) -> None:
    w.pool("water", 4, 15, 4.5, 3.2)
    w.road("path", (14, 6), (14, 13), (24, 13), width=1)
    w.put("castelo", 192, 14.5, 6.4, 2.4)
    w.put("quartel", 112, 21.5, 7, 1.4)
    w.put("mina de ouro", 96, 26, 13.4, 1.2)
    w.put("casa", 88, 7.5, 6.5, 1.1)
    w.put("casa azul", 88, 5, 9, 1.1)
    w.put("torre de arqueiro", (64, 104), 11, 10.4, 0.7)
    w.put("torre de arqueiro", (64, 104), 18.5, 10.4, 0.7)
    w.put("catapulta", 72, 19.6, 15.8, 0.8, Direction.SE)
    w.put("minério", 44, 27.4, 15, 0.45)
    w.start = (14.5, 12)
    w.herds += [Herd("goblin verde", 4, (15, 15, 27, 18.6), 60, True),
                Herd("dragão vermelho", 1, (9, 14, 14, 18), 168, True),
                Herd("minotauro com machado", 1, (21, 14.8, 27, 18.4), 128, True)]
    w.sprinkle(22, ("árvore", 88, 0.4), ("pinheiro", 88, 0.4), ("pedra", 44, 0.45))


def _road_of_towers(w: World) -> None:
    w.road("path", (0, 4), (8, 4), (8, 13), (16, 13), (16, 6), (25, 6), (25, 15), (28, 15), width=2)
    w.put("castelo", 136, 27.6, 15.6, 1.4)
    for prompt, x, y in (("torre de arqueiro", 6, 8.6), ("torre de canhão", 12.6, 11),
                         ("torre de magia", 20.6, 11.4), ("torre de gelo", 14, 7),
                         ("torre de canhão", 23.2, 10.2), ("torre de arqueiro", 12, 17)):
        w.put(prompt, (68, 108), x, y, 0.7)
    w.start = (17, 14)
    w.herds += [Herd("aranha", 2, (1, 4.4, 9, 5.6), 56, True),
                Herd("golem de pedra", 1, (8.4, 6, 9.6, 14), 80, True),
                Herd("olho voador", 2, (16.4, 6.4, 25, 7.6), 48, True),
                Herd("treant", 1, (16.4, 6.4, 17.6, 13.6), 144, True)]
    w.sprinkle(26, ("árvore", 88, 0.4), ("pedra", 44, 0.45), ("arbusto", 40, 0.4), ("flores", 26, 0))


def _pitch(w: World) -> None:
    x0, y0, x1, y1 = 3, 3, 27, 18
    mid = (y0 + y1) / 2
    t = 0.09
    boxes = [(x0, y0, x1, y1), (x0, mid - 3.5, x0 + 4, mid + 3.5), (x1 - 4, mid - 3.5, x1, mid + 3.5)]
    for ax, ay, bx, by in boxes:
        w.lines += [(ax, ay, bx, ay + t), (ax, by - t, bx, by),
                    (ax, ay, ax + t, by), (bx - t, ay, bx, by)]
    w.lines.append((15 - t / 2, y0, 15 + t / 2, y1))
    w.put("gol", (128, 96), x0, mid + 1.6, 0.4, Direction.E)
    w.put("gol", (128, 96), x1, mid + 1.6, 0.4, Direction.W)
    w.put("bola de futebol", 18, 16, mid + 0.3)
    for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        w.put("cone", 24, x, y + 0.2)
    w.start = (13, mid + 0.4)


def _village(w: World) -> None:
    w.pool("water", 25, 4, 4.2, 2.8)
    w.pool("dirt", 24.5, 15.5, 4, 2.8)
    w.road("path", (0, 9), (29, 9), width=2)
    w.road("path", (6, 6), (6, 9), width=1)
    w.road("path", (17, 6), (17, 9), width=1)
    w.box("path", 9, 7, 14, 13)
    w.put("casa", 128, 6.5, 6, 1.6)
    w.put("casa azul", 128, 17.5, 6, 1.6)
    w.put("casa verde", 128, 5.5, 15.6, 1.6)
    w.put("estátua", (60, 96), 11.5, 8, 0.5)
    w.put("poço", 64, 11.5, 12.4, 0.6)
    w.put("placa", 40, 20.4, 8.7, 0.25)
    w.put("barril", 36, 9, 5.9, 0.35)
    w.put("caixa", 38, 20.3, 5.9, 0.4)
    w.put("flores", 26, 4, 6.4)
    w.put("flores", 26, 8.6, 15.8)
    w.put("portal", 104, 26.8, 14.4, 1.0)
    for x, y in ((22, 14.4), (23.4, 14.4), (22, 16.8), (23.4, 16.8)):
        w.put("túmulo", 44, x, y, 0.4)
    w.put("baú", 44, 27.6, 17.4, 0.45)
    w.start = (11.5, 9.8)
    w.herds += [Herd("galinha", 3, (2, 11.5, 8.6, 13), 36),
                Herd("slime verde", 3, (12, 14, 19, 18.5), 48, True),
                Herd("esqueleto com espada", 2, (21, 14, 27.5, 18), 64, True),
                Herd("lobo", 1, (14, 13.5, 20, 18.5), 64, True)]
    w.sprinkle(24, ("árvore", 96, 0.4), ("pinheiro", 96, 0.4), ("arbusto", 40, 0.4), ("flores", 26, 0),
               ("pedra", 40, 0.4))


def _track(w: World) -> None:
    w.pool("water", 28, 17.5, 4.6, 2.4)
    w.pool("sand", 42.5, 26.5, 4.6, 3.6)
    w.pool("sand", 4, 5, 4.4, 3.4)
    w.circuit([(24, 28.4), (13, 28.4), (5.6, 25), (5.6, 18), (12, 14.6), (12.4, 9.6), (15.6, 4.6),
               (23, 4.4), (28, 8.6), (34, 9.4), (39, 4.8), (44, 8), (42.6, 14), (37.4, 18.2),
               (41.6, 23.4), (36, 28.2)], 2.1)
    for x, y in ((3, 29.6), (2.2, 28.4), (2.4, 11), (3.4, 10.2), (45, 3), (45.6, 4.2), (17.8, 15.8),
                 (17, 16.8), (45.4, 19), (44.8, 18)):
        w.put("pneus", 44, x, y, 0.55)
    for x in (18.4, 20, 21.6):
        w.put("cone", 24, x, 24.6, 0.2)
    w.put("bandeira quadriculada", (48, 64), 24, 24.9, 0.2)
    w.start = (27, 28.4)
    w.sprinkle(54, ("árvore", 80, 0.6), ("arbusto", 40, 0.4), ("pedra", 40, 0.45), ("flores", 26, 0),
               ("pinheiro", 72, 0.5), ("flores", 26, 0))


PLANS: dict[str, tuple[str, Material, Callable[[World], None]]] = {
    "rpg": ("Vila, cemitério e portal", "grass", _village),
    "fazenda": ("Fazenda com animais", "grass", _farm),
    "sobrevivencia": ("Acampamento na mata", "grass", _woods),
    "acao": ("Cripta com lava", "dirt", _crypt),
    "tiro_topo": ("Rua abandonada", "sand", _town),
    "estrategia": ("Reino e castelo", "grass", _kingdom),
    "defesa_de_torre": ("Caminho das torres", "grass", _road_of_towers),
    "esportes": ("Campo de futebol", "lawn", _pitch),
    "corrida": ("Autódromo do lago", "lawn", _track),
}


def plan_world(genre: str, seed: int = 1) -> World | None:
    """The map of a kind of game, or nothing where that game is not seen from above."""
    if genre not in PLANS:
        return None
    title, base, lay = PLANS[genre]
    world = (World(genre, title, base, 48, 33, seed, view="overhead") if genre == "corrida"
             else World(genre, title, base, seed=seed))
    lay(world)
    return world


# --- drawing ------------------------------------------------------------------------------------
def _between(route: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The points of a closed route with three more after each one."""
    ends = np.array([*route, route[0]])
    return [tuple(a + (b - a) * k / 4) for a, b in pairwise(ends) for k in range(4)]


def draw_ground(world: World, phase: int = 0) -> Rgba:
    """Every cell of the map. The phases differ only in the water and the lava."""
    base = ground(world.base, TILE, world.seed)
    extra = [decorated(base, world.base, i, world.seed) for i in range(scraps(world.base))]
    rng = np.random.default_rng([world.seed, 43])
    out = np.tile(base, (world.rows, world.cols, 1))
    for y in range(world.rows):
        for x in range(world.cols):
            if extra and rng.random() < 0.16:
                out[y * TILE: (y + 1) * TILE, x * TILE: (x + 1) * TILE] = extra[rng.integers(len(extra))]
    wobble = 0.5 + (fractal(TILE, TILE, 3, 2, np.random.default_rng([world.seed, 77])) - 0.5)
    for material, cells in world.layers:
        if world.route and material == TRACK:
            continue  # the cells are for whoever reads the plan; the drawing follows the curve
        liquid = material in LIQUIDS
        top = ground(material, TILE, world.seed, phase / PHASES if liquid else 0.0)
        more = [] if material == "soil" else [
            decorated(top, material, i, world.seed) for i in range(scraps(material))]
        # Beyond the frame of the map the ground goes on, so a road can leave it.
        padded = np.pad(cells, 1, mode="edge")
        drawn: dict[tuple[int, int], Rgba] = {}
        for y, x in np.argwhere(cells):
            bits = reduce_mask(neighbour_mask(padded, int(y) + 1, int(x) + 1))
            which = int(rng.integers(len(more))) if more and rng.random() < 0.14 else -1
            if (bits, which) not in drawn:
                mask = blob_mask(bits, TILE, wobble)
                drawn[bits, which] = edge(
                    mask, more[which] if which >= 0 else top, base, material, world.base)
            out[y * TILE: (y + 1) * TILE, x * TILE: (x + 1) * TILE] = drawn[bits, which][..., :3]
    for ax, ay, bx, by in world.lines:
        x0, y0, x1, y1 = (round(v * TILE) for v in (ax, ay, bx, by))
        part = out[y0: max(y1, y0 + 1), x0: max(x1, x0 + 1)]
        part[:] = (part * 0.25 + np.array([240, 244, 236]) * 0.75).astype(np.uint8)
    if world.route:
        tarmac = np.tile(ground(TRACK, TILE, world.seed), (world.rows, world.cols, 1))
        for shoulder, shade in ((0.34, 0.45), (0.26, 0.82), (0.18, 1.0)):  # a dark rim, then the road
            stamp = Image.new("1", (out.shape[1], out.shape[0]))
            pen = ImageDraw.Draw(stamp)
            r = (world.lane + shoulder) * TILE
            for px, py in _between(world.route):
                pen.ellipse((px * TILE - r, py * TILE - r, px * TILE + r, py * TILE + r), fill=1)
            inside = np.asarray(stamp)
            out[inside] = (tarmac[inside] * shade).astype(np.uint8)
    if world.paint:
        sheet = Image.fromarray(out)
        brush = ImageDraw.Draw(sheet)
        for colour, corners in world.paint:
            brush.polygon([(x * TILE, y * TILE) for x, y in corners], fill=colour)
        # The grain of the ground still shows through the paint.
        out = (out * 0.22 + np.asarray(sheet) * 0.78).astype(np.uint8)
    return np.dstack([out, np.full(out.shape[:2], 255, np.uint8)])


def moving(world: World) -> list[Rgba]:
    """What changes in the ground, as see-through pictures to lay over it one after the other."""
    if not any(material in LIQUIDS for material, _ in world.layers):
        return []
    first = draw_ground(world)
    out = []
    for phase in range(1, PHASES):
        now = draw_ground(world, phase)
        now[(now[..., :3] == first[..., :3]).all(-1)] = 0
        out.append(now)
    return out


@lru_cache(maxsize=256)
def _picture(
    prompt: str, width: int, height: int, facing: Direction | None, view: ViewKind = "topdown",
) -> tuple[Rgba, tuple[int, int]]:
    made = render_standalone(GenerationRequest(
        task="object", prompt=prompt, width=width, height=height, view=view, seed=1,
        directions=[facing] if facing else None), 1, None)
    frame = made.frames[0]
    return frame.image, (round(frame.pivot[0]), round(frame.pivot[1]))


def draw_thing(thing: Thing, view: ViewKind = "topdown") -> tuple[Rgba, tuple[int, int]]:
    """The object and the point of its picture that stands on ``x, y``."""
    return _picture(thing.prompt, thing.width, thing.height, thing.facing, view)


@dataclass(frozen=True)
class Step:
    """One drawing of a creature."""

    clip: str
    facing: Direction
    index: int
    image: Rgba
    pivot: tuple[int, int]
    ms: int
    loop: bool
    body: tuple[int, int, int, int]
    active: bool  # this drawing of the attack hits


# What the own attack of a boss throws: a breath, or a wave that breaks the ground.
_POWERS = {"dragon": "fogo", "hydra": "veneno", "scorpion": "veneno", "treant": "terra",
           "golem": "terra"}
BOSS_SIZE = 80


def own_attack(herd: Herd) -> tuple[str, str] | None:
    """The clip of the attack that only this boss has, and what it throws, if anything."""
    if not herd.hostile or herd.count > 1 or herd.size < BOSS_SIZE:
        return None
    rig = design_from_prompt(herd.prompt, 1).appearance.rig
    if rig == "humanoid":
        return "spin_attack", ""
    return ("cast", _POWERS[rig]) if rig in _POWERS else None


@lru_cache(maxsize=32)
def draw_creature(prompt: str, size: int, clips: tuple[str, ...], seed: int = 1) -> tuple[Step, ...]:
    """The creature from the front, the side and the back; the other side is the mirror of this one."""
    design = design_from_prompt(prompt, seed)
    view = ViewSpec.preset("topdown")
    view.quarter = 24
    view.directions = [Direction.S, Direction.E, Direction.N]
    spec = CharacterSpec(
        id=slugify(prompt, "creature"), prompt=prompt, seed=seed, backend="procedural",
        model_id="spriteforge/procedural-v1", width=size, height=size, view=view,
        appearance=design.appearance, equipment=design.equipment, body=design.body)
    fit_character(spec, [BUILTIN[c] for c in clips])
    out = []
    for name in clips:
        clip = BUILTIN[name]
        for facing in view.directions:
            for i in range(clip.frames):
                drawn = render_character(spec, clip, i, facing)
                image = drawn.rendered.rgba
                ys, xs = np.nonzero(image[..., 3])
                out.append(Step(
                    name, facing, i, image, spec.pivot_point,
                    clip.duration(i), clip.loop,
                    (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                    clip.phase(i) == "active" or (name == "attack" and abs(i - clip.frames * 0.55) < 1)))
    return tuple(out)


def draw_world(world: World, extra: Iterable[tuple[Rgba, tuple[int, int], float, float]] = ()) -> Rgba:
    """One picture of the whole map. ``extra`` adds characters: image, pivot and place in cells."""
    out = draw_ground(world)
    all_of = [(*draw_thing(t, world.view), t.x, t.y) for t in world.things] + list(extra)
    for image, (px, py), x, y in sorted(all_of, key=lambda a: a[3]):
        left, top = round(x * TILE) - px, round(y * TILE) - py
        h, w = image.shape[:2]
        x0, y0 = max(left, 0), max(top, 0)
        x1, y1 = min(left + w, out.shape[1]), min(top + h, out.shape[0])
        if x0 >= x1 or y0 >= y1:
            continue
        part = image[y0 - top: y1 - top, x0 - left: x1 - left]
        solid = part[..., 3] > 127
        out[y0:y1, x0:x1][solid] = part[solid]
    return out


assert set(PLANS) <= set(GENRES)
