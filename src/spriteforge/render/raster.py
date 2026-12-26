"""Orthographic ray-caster for ellipsoids and boxes, shaded like a sprite.

Characters are described once, in 3D units, so every direction, view and frame shows the
same volumes. That shared geometry is what keeps identity stable between frames.
World axes: x right, y up, z towards the viewer. The world origin always lands on the pivot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import oklab_to_rgb, parse_hex, ramp, rgb_to_oklab, to_hex

Vec = NDArray[np.float64]
Style = Literal["pixel_art", "flat", "anime", "painted"]
OUTLINE = "outline"


def vec(x: float, y: float, z: float) -> Vec:
    return np.array([x, y, z], dtype=np.float64)


def rot_x(deg: float) -> Vec:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(deg: float) -> Vec:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(deg: float) -> Vec:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def basis_along(direction: Vec) -> Vec:
    """Rotation whose local y axis follows ``direction``."""
    y = direction / max(float(np.linalg.norm(direction)), 1e-9)
    helper = vec(1, 0, 0) if abs(y[0]) < 0.9 else vec(0, 0, 1)
    z = np.cross(helper, y)
    z /= np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z], axis=1)


@dataclass
class Prim:
    kind: Literal["ellipsoid", "box"]
    center: Vec
    radii: Vec
    material: str
    layer: str
    rot: Vec = field(default_factory=lambda: np.eye(3))
    group: str = ""
    # Weights of the local normal axes. Stacked discs set y to 0 so they shade as one surface.
    shade: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass
class Scene:
    """A list of primitives with helpers to add common shapes."""

    prims: list[Prim] = field(default_factory=list)

    def ellipsoid(
        self, center: Vec, radii: tuple[float, float, float], material: str, layer: str,
        rot: Vec | None = None, group: str = "",
        shade: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        r = np.eye(3) if rot is None else rot
        self.prims.append(Prim(
            "ellipsoid", center, np.array(radii, float), material, layer, r, group or layer, shade
        ))

    def box(
        self, center: Vec, half: tuple[float, float, float], material: str, layer: str,
        rot: Vec | None = None, group: str = "",
    ) -> None:
        r = np.eye(3) if rot is None else rot
        self.prims.append(
            Prim("box", center, np.array(half, float), material, layer, r, group or layer)
        )

    def tube(
        self, a: Vec, b: Vec, ra: float, rb: float, material: str, layer: str,
        group: str = "", steps: int = 0, flat: float = 1.0, rot: Vec | None = None,
    ) -> None:
        """Tapered limb between two points; ``flat`` squashes the local z radius."""
        length = float(np.linalg.norm(b - a))
        count = steps or max(2, int(np.ceil(length / max(min(ra, rb) * 0.45, 0.012))) + 1)
        for t in np.linspace(0, 1, min(count, 24)):
            r = ra + (rb - ra) * t
            self.ellipsoid(a + (b - a) * t, (r, r, r * flat), material, layer, rot, group)

    def transform(self, rot: Vec, offset: Vec) -> None:
        for p in self.prims:
            p.center = rot @ p.center + offset
            p.rot = rot @ p.rot

    def min_y(self) -> float:
        return min(
            float(p.center[1] - _extent(p.rot[1], p.radii, p.kind)) for p in self.prims
        )


def _extent(row: Vec, radii: Vec, kind: str) -> float:
    if kind == "box":
        return float(np.abs(row * radii).sum())
    return float(np.sqrt(((row * radii) ** 2).sum()))


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    pivot: tuple[float, float]
    scale: float
    pitch: float = 0.0

    def view_matrix(self) -> Vec:
        c, s = np.cos(np.radians(self.pitch)), np.sin(np.radians(self.pitch))
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    def project(self, point: Vec) -> tuple[float, float]:
        v = self.view_matrix() @ point
        return self.pivot[0] + float(v[0]) * self.scale, self.pivot[1] - float(v[1]) * self.scale

    def scaled(self, factor: float) -> Camera:
        return Camera(
            round(self.width * factor), round(self.height * factor),
            (self.pivot[0] * factor, self.pivot[1] * factor), self.scale * factor, self.pitch,
        )


@dataclass
class Buffers:
    depth: NDArray[np.float64]
    prim: NDArray[np.int32]
    normal: NDArray[np.float64]


def trace(scene: Scene, camera: Camera, min_radius: float | None = None) -> Buffers:
    h, w = camera.height, camera.width
    depth = np.full((h, w), -np.inf)
    owner = np.full((h, w), -1, dtype=np.int32)
    normal = np.zeros((h, w, 3))
    view = camera.view_matrix()
    # Keep thin parts at least about one pixel wide.
    min_r = 0.62 / camera.scale if min_radius is None else min_radius
    for index, p in enumerate(scene.prims):
        c = view @ p.center
        r = view @ p.rot
        rad = np.maximum(p.radii, min_r)
        ex, ey = _extent(r[0], rad, p.kind), _extent(r[1], rad, p.kind)
        cx, cy = camera.pivot[0] + c[0] * camera.scale, camera.pivot[1] - c[1] * camera.scale
        x0 = max(int(np.floor(cx - ex * camera.scale)), 0)
        x1 = min(int(np.ceil(cx + ex * camera.scale)) + 1, w)
        y0 = max(int(np.floor(cy - ey * camera.scale)), 0)
        y1 = min(int(np.ceil(cy + ey * camera.scale)) + 1, h)
        if x0 >= x1 or y0 >= y1:
            continue
        sx = (np.arange(x0, x1) + 0.5 - cx) / camera.scale
        sy = (cy - (np.arange(y0, y1) + 0.5)) / camera.scale
        gx, gy = np.meshgrid(sx, sy)
        # Local coordinates of the ray origin (depth 0) and its direction, in radius units.
        origin = (gx[..., None] * r[0] + gy[..., None] * r[1]) / rad
        direction = r[2] / rad
        if p.kind == "ellipsoid":
            a = float(direction @ direction)
            b = origin @ direction
            disc = b * b - a * ((origin**2).sum(-1) - 1)
            hit = disc > 0
            t = (-b + np.sqrt(np.maximum(disc, 0))) / a
            local = (origin + t[..., None] * direction) / rad
        else:
            safe = np.where(np.abs(direction) < 1e-9, 1e-9, direction)
            t1, t2 = (-1 - origin) / safe, (1 - origin) / safe
            near, far = np.maximum(t1, t2), np.minimum(t1, t2)
            t = near.min(-1)
            hit = t >= far.max(-1)
            axis = near.argmin(-1)
            local = np.zeros(origin.shape)
            np.put_along_axis(local, axis[..., None], np.sign(safe)[axis][..., None], -1)
        z = c[2] + t
        win = hit & (z > depth[y0:y1, x0:x1])
        if not win.any():
            continue
        n = (local[win] * p.shade) @ r.T
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        depth[y0:y1, x0:x1][win] = z[win]
        owner[y0:y1, x0:x1][win] = index
        normal[y0:y1, x0:x1][win] = n
    return Buffers(depth, owner, normal)


@dataclass
class Rendered:
    """RGBA pixels plus one boolean mask per layer, all in canvas space."""

    rgba: NDArray[np.uint8]
    masks: dict[str, NDArray[np.bool_]]


FLAT_MATERIALS = {"eye", "eye_white", "mouth", "glow", "slash", "slash_edge"}
METALS = {"metal", "gold", "armor", "blade"}
LINE = 4


def material_ramps(materials: dict[str, str]) -> dict[str, list[str]]:
    """Four tones per material, dark to light, then the tone of its outline (``LINE``)."""
    out = {}
    ink = rgb_to_oklab(np.array(parse_hex(materials.get(OUTLINE, "#1a1423"))))
    for name, base in materials.items():
        if name == OUTLINE or name in FLAT_MATERIALS:
            tones = [base] * 4
        else:
            tones = ramp(base, 4, 1.25 if name in METALS else 1.0)
        own = rgb_to_oklab(np.array(parse_hex(tones[0])))
        line = ink * 0.62 + own * 0.38
        line[0] = min(line[0], 0.30)
        out[name] = [*tones, to_hex(oklab_to_rgb(line))]
    return out


def _shift(a: NDArray[Any], dy: int, dx: int, fill: float) -> NDArray[Any]:
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(dy, 0): h + min(dy, 0), max(dx, 0): w + min(dx, 0)] = a[
        max(-dy, 0): h + min(-dy, 0), max(-dx, 0): w + min(-dx, 0)
    ]
    return out


NEIGHBOURS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def render(
    scene: Scene,
    camera: Camera,
    materials: dict[str, str],
    style: Style = "pixel_art",
    light: tuple[float, float, float] = (-0.55, 0.75, 0.6),
    outline: bool = True,
) -> Rendered:
    if style == "pixel_art":
        from spriteforge.render import pixelart  # it builds on this module

        return pixelart.draw(scene, camera, materials, light, outline)
    factor = 3
    big = _shade(scene, camera.scaled(factor), materials, style, light, outline, factor)
    return _downsample(big, factor)


def _downsample(big: Rendered, factor: int) -> Rendered:
    h, w = big.rgba.shape[0] // factor, big.rgba.shape[1] // factor
    cells = big.rgba.astype(np.float64).reshape(h, factor, w, factor, 4)
    alpha = cells[..., 3:4]
    total = alpha.sum((1, 3))
    rgb = (cells[..., :3] * alpha).sum((1, 3)) / np.maximum(total, 1)
    rgba = np.concatenate([rgb, total / factor**2], -1)
    masks = {
        k: m.reshape(h, factor, w, factor).mean((1, 3)) >= 0.5 for k, m in big.masks.items()
    }
    return Rendered(np.rint(rgba).astype(np.uint8), masks)


def _shade(
    scene: Scene, camera: Camera, materials: dict[str, str], style: Style,
    light: tuple[float, float, float], outline: bool, line_px: int,
) -> Rendered:
    buf = trace(scene, camera)
    ramps = material_ramps(materials)
    names = list(ramps)
    table = np.array([[parse_hex(c) for c in ramps[n]] for n in names], dtype=np.float64)
    solid = buf.prim >= 0
    mat_of = np.array([names.index(p.material) for p in scene.prims] + [0])
    groups = sorted({p.group for p in scene.prims})
    group_of = np.array([groups.index(p.group) for p in scene.prims] + [-1])
    mat = mat_of[buf.prim]
    group = group_of[buf.prim]

    l_vec = np.array(light) / np.linalg.norm(light)
    lum = buf.normal @ l_vec
    metal = np.isin(mat, [i for i, n in enumerate(names) if n in METALS])
    lum = np.where(metal, lum * 1.15, lum)
    if style == "flat":
        level = np.where(lum > 0.15, 2, 1)
    elif style == "anime":
        level = np.digitize(lum, [-0.35, 0.2, 0.93])
    else:
        level = np.digitize(lum, [-0.2, 0.28, 0.82])
    if style == "painted":
        pos = np.clip((lum + 0.7) / 1.7, 0, 1) * 3
        low = np.minimum(pos.astype(int), 2)
        frac = (pos - low)[..., None]
        rgb = table[mat, low] * (1 - frac) + table[mat, low + 1] * frac
    else:
        rgb = table[mat, level]

    if outline and style != "painted":
        crease = np.zeros_like(solid)
        for dy, dx in NEIGHBOURS:
            for step in range(1, line_px + 1):
                near = _shift(buf.depth, dy * step, dx * step, -np.inf)
                other = _shift(group, dy * step, dx * step, -1)
                crease |= solid & (other != group) & (other >= 0) & (near > buf.depth + 0.03)
        flat = np.isin(mat, [i for i, n in enumerate(names) if n in FLAT_MATERIALS])
        rgb = np.where((crease & ~flat)[..., None], table[mat, 0], rgb)

    rgba = np.zeros((*solid.shape, 4))
    rgba[solid, :3] = rgb[solid]
    rgba[solid, 3] = 255
    layers = sorted({p.layer for p in scene.prims})
    layer_of = np.array([layers.index(p.layer) for p in scene.prims] + [-1])
    layer = layer_of[buf.prim]

    if outline and style != "painted":
        line = parse_hex(materials.get(OUTLINE, "#1a1423"))
        grown, grown_layer = solid.copy(), layer.copy()
        for _ in range(line_px):
            before, before_layer = grown.copy(), grown_layer.copy()
            for dy, dx in NEIGHBOURS:
                touch = ~grown & (_shift(before, dy, dx, 0) > 0)
                grown_layer[touch] = _shift(before_layer, dy, dx, -1)[touch]
                grown |= touch
        ring = grown & ~solid
        rgba[ring] = (*line, 255)
        layer = grown_layer
    masks = {name: layer == i for i, name in enumerate(layers)}
    return Rendered(np.rint(rgba).astype(np.uint8), masks)
