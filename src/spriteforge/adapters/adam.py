from __future__ import annotations

import json
import re
from typing import Any, ClassVar

from spriteforge.adapters.base import Adapter
from spriteforge.compiler.bundle import Bundle
from spriteforge.contracts.models import AnimationSpec, VFXSpec

MAX_SIDE = 8192  # Adam refuses larger images
RESERVED = frozenset((
    "adam", "and", "break", "do", "draw", "else", "elseif", "end", "false", "for", "function", "game",
    "goto", "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true", "until",
    "while"))

HEADER = """\
-- Gerado pelo SpriteForge para a engine Adam. Exporte de novo em vez de editar.
-- Este arquivo fica ao lado de game.lua e as imagens em assets/. O tempo é em passos do jogo.
--
--   game.lua:  local {name} = require("{name}")
--              s.p1 = s.p1 or {name}.new(200, 400, {{scale=2}})
--              {name}.send(s.p1, "input_light_punch")   -- pede um golpe; diz se a troca aconteceu
--              for _, e in ipairs({name}.step(s.p1)) do ... end   -- eventos: e.type, e.target, e.x, e.y
--              {name}.strike(s.p1, s.p2)                -- dano do golpe que acertou, ou nil
--   draw.lua:  {name}.draw(s.p1)
--
-- Licenças:
"""

RUNTIME = """
local function clip(p) return M.clips[M.states[p.state].animation] end
local function frame(c, tick)
  for i = #c.frames, 2, -1 do
    if tick >= c.frames[i].tick then return c.frames[i] end
  end
  return c.frames[1]
end
-- Do ponto de apoio para a tela.
local function place(p, x, y)
  return p.x + (p.flip and -x or x)*p.scale, p.y + (p.height + y)*p.scale
end
local function events(p)
  for _, e in ipairs(clip(p).events) do
    if e.frame == p.tick then
      local x, y = place(p, e.x or 0, e.y or 0)
      p.pending[#p.pending + 1] = {type=e.type, target=e.target, x=x, y=y}
    end
  end
end
-- Deslocamento do golpe até um passo: para a frente e para baixo.
local function motion(c, tick)
  local list = c.motion
  if not list then return 0, 0 end
  if tick <= list[1][1] then return list[1][2], list[1][3] end
  for i = 2, #list do
    local a, b = list[i - 1], list[i]
    if tick <= b[1] then
      local t = (tick - a[1])/(b[1] - a[1])
      return a[2] + (b[2] - a[2])*t, a[3] + (b[3] - a[3])*t
    end
  end
  return list[#list][2], list[#list][3]
end

-- Personagem para guardar em s. x, y é o chão sob os pés. Opções: scale, flip (olha para a
-- esquerda) e health. Mude x, y, flip e health à vontade; o resto é da animação.
function M.new(x, y, o)
  o = o or {}
  local p = {x=x, y=y, scale=o.scale or 1, flip=o.flip or false, health=o.health or 100,
    height=0, stop=0, pending={}}
  M.play(p, M.initial)
  return p
end
-- Entra em um estado sem consultar as transições.
function M.play(p, state)
  if not M.states[state] then error("estado desconhecido: " .. tostring(state), 2) end
  p.state, p.tick, p.height, p.struck = state, 0, 0, {}
  events(p)
end
-- Segue uma transição: "input_light_punch", "input_forward", "release_forward", "hit_light"...
function M.send(p, condition)
  for _, t in ipairs(M.states[p.state].transitions) do
    if t.condition == condition then M.play(p, t.to) return true end
  end
  return false
end
-- Avança um passo e devolve os eventos desde o passo anterior.
function M.step(p)
  if p.stop > 0 then p.stop = p.stop - 1
  else
    local c = clip(p)
    p.tick = p.tick + 1
    if p.tick >= c.duration then
      if c.loop then p.tick = 0
      elseif not M.send(p, "animation_finished") then p.tick = c.duration - 1 end
    else
      if c.motion then
        local x0 = motion(c, p.tick - 1)
        local x, y = motion(c, p.tick)
        p.x, p.height = p.x + (p.flip and x0 - x or x - x0)*p.scale, y
      end
      events(p)
    end
  end
  local out = p.pending
  p.pending = {}
  return out
end

local function areas(p, tracks)
  local out = {}
  for _, t in ipairs(tracks or {}) do
    if p.tick >= t.start and p.tick < t["end"] then
      local x, y = place(p, p.flip and t.x + t.w or t.x, t.y)
      out[#out + 1] = {x=x, y=y, w=t.w*p.scale, h=t.h*p.scale, group=t.group}
    end
  end
  return out
end
-- Áreas que acertam e áreas do corpo neste passo, prontas para adam.overlap.
function M.hitboxes(p) return areas(p, clip(p).hits) end
function M.hurtboxes(p) return areas(p, clip(p).hurts) end
-- Posição de uma parte, como "hand_r" ou "head"; nil se o quadro não a tiver.
function M.anchor(p, name)
  local f = frame(clip(p), p.tick)
  local a = f.anchors and f.anchors[name]
  if a then return place(p, a[1] - f.pivot[1], a[2] - f.pivot[2]) end
end
-- a (deste módulo) acerta b (do módulo other, ou deste): tira vida, para os dois por um instante
-- e põe b no estado de dano. Cada golpe acerta uma vez. Devolve o dano, ou nil.
function M.strike(a, b, other)
  other = other or M
  for _, hit in ipairs(M.hitboxes(a)) do
    local done = false
    for _, group in ipairs(a.struck) do done = done or group == hit.group end
    if not done then
      for _, hurt in ipairs(other.hurtboxes(b)) do
        if adam.overlap(hit, hurt) then
          local play = clip(a).gameplay
          local damage = play and play.damage or 1
          a.struck[#a.struck + 1] = hit.group
          b.health = math.max(0, b.health - damage)
          a.stop = play and play.hitstop_frames or 0
          b.stop = a.stop
          other.send(b, b.health == 0 and "health_empty" or damage >= 10 and "hit_heavy" or "hit_light")
          return damage
        end
      end
    end
  end
end

local function picture(c, tick, x, y, k, flip, o)
  local f = frame(c, tick)
  local w, h = f.region[3], f.region[4]
  image(c.image, x - (flip and w - f.pivot[1] or f.pivot[1])*k, y - f.pivot[2]*k, w*k, h*k,
    {src=f.region, flip=flip, alpha=o and o.alpha, tint=o and o.tint, filter=c.filter})
end
-- Só em draw.lua. Desenha o personagem e os efeitos do golpe. Opções: alpha e tint.
function M.draw(p, o)
  local c = clip(p)
  local function effects(behind)
    for _, e in ipairs(c.events) do
      local v = e.type == "spawn_vfx" and M.effects[e.target]
      if v and v.behind == behind and p.tick >= e.frame and p.tick < e.frame + v.duration then
        local x, y = place(p, e.x or 0, e.y or 0)
        picture(v, p.tick - e.frame, x, y, p.scale, p.flip, o)
      end
    end
  end
  effects(true)
  local x, y = place(p, 0, 0)
  picture(c, p.tick, x, y, p.scale, p.flip, o)
  effects(false)
end
-- Um efeito solto, tick passos depois do início. Devolve false quando já acabou.
-- Opções: scale, flip, alpha e tint.
function M.draw_effect(name, tick, x, y, o)
  local v = M.effects[name]
  if not v then error("efeito desconhecido: " .. tostring(name), 2) end
  if v.loop then tick = tick % v.duration elseif tick >= v.duration then return false end
  picture(v, tick, x, y, o and o.scale or 1, o and o.flip or false, o)
  return true
end
return M
"""


def module_name(text: str) -> str:
    """A name that Adam's ``require`` accepts and that is not one of the game's own files."""
    name = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")[:64]
    if not name or name[0].isdigit():
        name = f"sprite_{name}"
    return f"{name}_sprite" if name in RESERVED else name


def lua(value: Any) -> str:
    """A Lua literal for JSON-like data. Missing values are left out, as Lua has no null."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"{value:.10g}"
    if isinstance(value, str):
        return '"' + re.sub(
            r'[\x00-\x1f\x7f"\\]', lambda m: f"\\{ord(m[0]):03d}", value) + '"'
    if isinstance(value, dict):
        return "{" + ",".join(
            f"[{lua(k)}]={lua(v)}" for k, v in value.items() if v is not None) + "}"
    return "{" + ",".join(map(lua, value)) + "}"


class AdamAdapter(Adapter):
    """Images plus one Lua module: Adam's games are closed scripts that cannot read JSON."""

    name: ClassVar[str] = "adam"
    title: ClassVar[str] = "Adam (módulo Lua + PNG)"
    verified: ClassVar[str] = "Luta jogada na Adam 1.0, no Linux e sem janela."

    def export(self, bundle: Bundle) -> dict[str, bytes]:
        module = module_name(bundle.manifest.character_id)
        out: dict[str, bytes] = {}

        def sprite(folder: str, name: str, clip: AnimationSpec | VFXSpec) -> dict[str, Any]:
            base = f"{folder}/{name}"
            atlas = bundle.json(f"{base}/atlas.json")
            if max(atlas["width"], atlas["height"]) > MAX_SIDE:
                raise ValueError(f"{base}: Adam only opens images up to {MAX_SIDE} pixels a side")
            image = re.sub(r"[^A-Za-z0-9_-]", "_", f"{module}{'_vfx' if folder == 'vfx' else ''}_{name}")
            out[f"assets/{image}.png"] = bundle.files[f"{base}/{clip.atlas.image}"]
            return {
                "image": image, "filter": "nearest" if atlas["pixel_art"] else "linear",
                "duration": clip.duration_frames, "loop": clip.loop,
                "frames": [{"tick": f.frame, "region": f.region, "pivot": f.pivot,
                            "anchors": f.anchors or None} for f in clip.frames]}

        hits = bundle.json("physics/hitboxes.json")["animations"]
        hurts = bundle.json("physics/hurtboxes.json")["animations"]

        def boxes(tracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{k: t[k] for k in ("start", "end", "group", "x", "y", "w", "h")} for t in tracks]

        machine = bundle.json("state_machine.json")
        lines = [f"local M = {{initial={lua(machine['initial'])}, clips={{}}, effects={{}}}}",
                 f"M.states = {lua(machine['states'])}"]
        for name, clip in bundle.animations().items():
            play = clip.gameplay
            lines.append(f"M.clips[{lua(name)}] = " + lua({
                **sprite("animations", name, clip),
                "motion": clip.root_motion or None,
                "gameplay": play and {"damage": play.damage, "hitstop_frames": play.hitstop_frames},
                "events": [{"frame": e.frame, "type": e.type, "target": e.target,
                            "x": e.position and e.position[0], "y": e.position and e.position[1]}
                           for e in clip.events],
                "hits": boxes(hits.get(name, [])), "hurts": boxes(hurts.get(name, []))}))
        for name, effect in bundle.effects().items():
            lines.append(f"M.effects[{lua(name)}] = " + lua(
                {**sprite("vfx", name, effect), "behind": effect.behind}))
        entries = json.loads(bundle.files["license.json"])["entries"]
        licences = "".join(
            "--   " + " ".join(f"{e['subject']}: {e['name']}: {e['license']}".split()) + "\n"
            for e in entries)
        out[f"{module}.lua"] = (
            HEADER.format(name=module) + licences + "\n".join(lines) + "\n" + RUNTIME).encode()
        return out
