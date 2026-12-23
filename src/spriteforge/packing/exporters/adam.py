"""Adam (https://github.com/0xNicolinux/Adam): PNG for ``assets/`` and a Lua module.

Games in Adam are closed Lua scripts that cannot read JSON, so the data and the few functions
that play it travel in one module, to be placed beside ``game.lua``. Times are in game ticks.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from spriteforge.domain.metadata import AssetMetadata, Box, FrameMetadata
from spriteforge.packing.atlas import SpriteFrame, pack
from spriteforge.storage.images import png_bytes

TICKS_PER_SECOND = 60
MAX_SIDE = 8192  # Adam refuses larger images
LUA_WORDS = frozenset((
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function", "goto", "if",
    "in", "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while"))
GAP = 2  # keeps smooth scaling from picking up the neighbouring frame
MARK = "-- Gerado pelo SpriteForge"

HEADER = MARK + """ para a engine Adam. Exporte de novo em vez de editar.
-- Origem: {asset} | modelo: {model} | licença do modelo: {licence}
--
-- Coloque este arquivo ao lado de game.lua e as imagens em assets/. Exemplo em draw.lua:
--   local {name} = require("{name}")
--   {name}.draw("{clip}", s.frame - inicio, x, y, {{scale=2, flip=true}})
-- x, y é o ponto de apoio (os pés de um personagem). O tempo é em passos do jogo, 60 por segundo.
-- frame, duration, hurtbox, hitbox e anchor também servem em game.lua. Passe a eles as mesmas
-- opções scale e flip do desenho; as áreas voltam prontas para adam.overlap, ou nil.
"""

RUNTIME = """
-- Quadro atual e se a animação terminou. As que repetem nunca terminam.
function M.frame(clip, tick)
  local c = M.clips[clip]
  if not c then error("animação desconhecida: " .. tostring(clip), 2) end
  tick = math.max(0, tick)
  local finished = not c.loop and tick >= c.duration
  if c.loop then tick = tick % c.duration end
  for i = 1, #c.frames do
    if tick < c.frames[i].till then return c.frames[i], finished end
  end
  return c.frames[#c.frames], finished
end
function M.duration(clip)
  local c = M.clips[clip]
  if not c then error("animação desconhecida: " .. tostring(clip), 2) end
  return c.duration
end

local function area(field, clip, tick, x, y, o)
  local f = M.frame(clip, tick)
  local b, k = f[field], o and o.scale or 1
  if not b then return nil end
  local left = o and o.flip and f.px - b[1] - b[3] or b[1] - f.px
  return {x=x + left*k, y=y + (b[2] - f.py)*k, w=b[3]*k, h=b[4]*k}
end
-- Área do corpo e área que acerta, na posição em que o quadro é desenhado.
function M.hurtbox(clip, tick, x, y, o) return area("hurt", clip, tick, x, y, o) end
function M.hitbox(clip, tick, x, y, o) return area("hit", clip, tick, x, y, o) end
-- Posição de uma parte: "hand_r", "hand_l", "head"... Devolve nil se o quadro não a tiver.
function M.anchor(clip, tick, name, x, y, o)
  local f, k = M.frame(clip, tick), o and o.scale or 1
  local a = f.at and f.at[name]
  if not a then return nil end
  return x + (o and o.flip and f.px - a[1] or a[1] - f.px)*k, y + (a[2] - f.py)*k
end

-- Só em draw.lua. Opções: scale, flip, alpha e tint.
function M.draw(clip, tick, x, y, o)
  o = o or {}
  local f, k = M.frame(clip, tick), o.scale or 1
  local w, h = f.src[3], f.src[4]
  image(M.images[f.image], x - (o.flip and w - f.px or f.px)*k, y - f.py*k, w*k, h*k,
    {src=f.src, flip=o.flip, alpha=o.alpha, tint=o.tint, filter=M.filter})
end
return M
"""


def module_name(text: str) -> str:
    """A name that Adam's ``require`` accepts and that is not one of the game's own files."""
    name = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")[:64]
    if not name or name[0].isdigit():
        name = f"sprite_{name}"
    return f"{name}_sprite" if name in ("adam", "draw", "game") or name in LUA_WORDS else name


def _text(value: str) -> str:
    """A Lua string literal. Imported packages can carry any text."""
    return '"' + re.sub(
        r'[\x00-\x1f\x7f"\\]', lambda m: f"\\{ord(m[0]):03d}", value) + '"'


def _box(box: Box) -> str:
    x0, y0, x1, y1 = box
    return f"{{{x0},{y0},{x1 - x0},{y1 - y0}}}"


def _frame(f: FrameMetadata, page: int, till: int) -> str:
    parts = [f"image={page}", f"src={{{f.x},{f.y},{f.w},{f.h}}}",
             f"px={f.pivot[0]:g}", f"py={f.pivot[1]:g}", f"till={till}"]
    if f.phase:
        parts.append(f"phase={_text(f.phase)}")
    if f.hurtbox:
        parts.append(f"hurt={_box(f.hurtbox)}")
    if f.hitbox:
        parts.append(f"hit={_box(f.hitbox)}")
    if f.anchors:
        parts.append("at={" + ",".join(
            f"[{_text(k)}]={{{a.x:g},{a.y:g}}}" for k, a in f.anchors.items()) + "}")
    return "{" + ",".join(parts) + "}"


def _pages(frames: list[SpriteFrame]) -> list[list[SpriteFrame]]:
    cell_w = max(f.image.shape[1] for f in frames) + GAP
    cell_h = max(f.image.shape[0] for f in frames) + GAP
    size = ((MAX_SIDE + GAP) // cell_w) * ((MAX_SIDE + GAP) // cell_h)
    if not size:
        raise ValueError(f"Adam only opens images up to {MAX_SIDE} pixels a side")
    return [frames[i: i + size] for i in range(0, len(frames), size)]


def export(meta: AssetMetadata, frames: list[SpriteFrame], name: str | None = None
           ) -> dict[str, bytes]:
    """Files of the asset by their path inside a game folder."""
    module = module_name(name or meta.name)
    files: dict[str, bytes] = {}
    images: list[str] = []
    clips: dict[str, list[tuple[int, FrameMetadata]]] = {}
    for number, page in enumerate(_pages(frames), 1):
        cell_w = max(f.image.shape[1] for f in page) + GAP
        cell_h = max(f.image.shape[0] for f in page) + GAP
        square = math.ceil(math.sqrt(len(page) * cell_h / cell_w))
        fewest = math.ceil(len(page) / ((MAX_SIDE + GAP) // cell_h))
        columns = min((MAX_SIDE + GAP) // cell_w, max(square, fewest))
        sheet, placed = pack(page, columns, GAP)
        images.append(module if number == 1 else f"{module}_{number}")
        files[f"assets/{images[-1]}.png"] = png_bytes(sheet)
        for f in placed:
            # Tiles, bars and scenery layers are chosen by name, they do not play in sequence.
            single = meta.tileset or meta.task == "ui" or f.animation == "static"
            key = f.name if single else (
                f"{f.animation}_{f.direction}" if f.direction else f.animation)
            clips.setdefault(key, []).append((number, f))
    lines = []
    for key, items in clips.items():
        elapsed, till, rows = 0, 0, []
        for number, f in items:
            # Rounding the running total keeps the clip's length; a frame lasts at least a tick.
            elapsed += f.duration_ms
            till = max(till + 1, round(elapsed * TICKS_PER_SECOND / 1000))
            rows.append("    " + _frame(f, number, till))
        lines.append(f"  [{_text(key)}]={{loop={str(items[0][1].loop).lower()},duration={till},"
                     "frames={\n" + ",\n".join(rows) + "}},")
    model, licence = (" ".join(v.split()) for v in (meta.model, meta.model_license))
    example = next(iter(clips))
    header = HEADER.format(
        asset=meta.asset_id, model=model, licence=licence, name=module,
        clip=" ".join(example.split()))
    pixel = "nearest" if meta.style == "pixel_art" else "linear"
    body = (f'local M = {{filter="{pixel}",images={{{",".join(map(_text, images))}}},clips={{\n'
            + "\n".join(lines) + "\n}}\n")
    files[f"{module}.lua"] = (header + body + RUNTIME).encode()
    return files


def install(game: Path, files: dict[str, bytes]) -> list[Path]:
    """Copy into a game. Only files of an earlier export are replaced."""
    if not (game / "game.lua").is_file():
        raise ValueError(f"{game} is not an Adam game: it has no game.lua")
    module = next(p for p in files if p.endswith(".lua"))
    target = game / module
    again = target.is_file() and target.read_text("utf-8", "replace").startswith(MARK)
    if not again:
        for path in files:
            if (game / path).exists():
                raise FileExistsError(f"{game / path} already exists; choose another name")
    for path, data in files.items():
        (game / path).parent.mkdir(exist_ok=True)
        (game / path).write_bytes(data)
    return [game / path for path in files]
