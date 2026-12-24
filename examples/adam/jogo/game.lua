-- Uma luta de teste com personagens do SpriteForge. O personagem inteiro fica em s.p1 e s.p2.
local who = require("personagens")
local FLOOR, LEFT, RIGHT, WALK, SHOT, BODY = 470, 60, 900, 2.6, 9, 110

-- Tecla apertada agora -> pedido ao personagem. Ele só atende se o golpe puder começar.
local moves = {
  {"soco", "input_light_punch"}, {"action", "input_light_punch"},
  {"soco_forte", "input_heavy_punch"}, {"secondary", "input_heavy_punch"},
  {"chute", "input_medium_kick"}, {"mode", "input_medium_kick"},
  {"chute_forte", "input_heavy_kick"},
  {"poder", "input_special_01"}, {"poder2", "input_special_02"}, {"super", "input_ultimate"},
  {"up", "input_up"}, {"boost", "input_dash"}, {"defesa", "input_block"}}
local pattern = {"input_light_punch", "input_medium_kick", "input_heavy_punch", "input_special_01"}

local function start(s)
  s.p1 = who[1].new(300, FLOOR)
  s.p2 = who[2].new(660, FLOOR, {flip=true})
  s.shots, s.sparks, s.over = {}, {}, nil
end

-- Segurar uma direção: entra no estado e sai dele ao soltar.
local function hold(m, p, key, down, state)
  if down then m.send(p, "input_" .. key) elseif p.state == state then m.send(p, "release_" .. key) end
end

local function spark(s, i, x, y) s.sparks[#s.sparks + 1] = {who=i, x=x, y=y, t=0} end

local function advance(s, i, p)
  for _, e in ipairs(who[i].step(p)) do
    if e.type == "projectile" then
      s.shots[#s.shots + 1] = {who=i, x=e.x, y=e.y, flip=p.flip, t=0}
    end
    -- e.type == "sound" traz em e.target o nome do som: toque com adam.play se você tiver o arquivo.
  end
  if p.state == "fight_forward" then p.x = p.x + (p.flip and -WALK or WALK) end
  if p.state == "fight_back" then p.x = p.x + (p.flip and WALK or -WALK) end
  p.x = adam.clamp(p.x, LEFT, RIGHT)
end

local function hit(s, i, a, j, b)
  if who[i].strike(a, b, who[j]) then
    local body = who[j].hurtboxes(b)[1]
    spark(s, i, b.x, body and body.y + body.h*0.35 or b.y - 100)
  end
end

function step(s, input)
  if not s.p1 or input.restart then start(s) end
  local tap = adam.edges(s, input)
  local a, b = s.p1, s.p2
  if tap.areas then s.areas = not s.areas end
  if tap.rival then s.rival = not s.rival end

  if not s.over then
    local ahead, behind = input.right, input.left
    if a.flip then ahead, behind = behind, ahead end
    hold(who[1], a, "forward", ahead, "fight_forward")
    hold(who[1], a, "back", behind, "fight_back")
    hold(who[1], a, "down", input.down, "fight_crouch_idle")
    if not input.defesa then who[1].send(a, "release_block") end
    for _, m in ipairs(moves) do
      if tap[m[1]] then who[1].send(a, m[2]) end
    end
    -- O rival fica parado até você apertar T.
    local gap = math.abs(a.x - b.x)
    local far = gap > (b.state == "fight_forward" and 150 or 210)
    hold(who[2], b, "forward", s.rival and far, "fight_forward")
    if s.rival and s.frame % 70 == 0 then
      who[2].send(b, far and "input_special_01" or pattern[s.frame // 70 % #pattern + 1])
    end
  end

  advance(s, 1, a) advance(s, 2, b)
  -- No chão, um não atravessa o outro.
  local over = BODY - math.abs(a.x - b.x)
  if over > 0 and a.height == 0 and b.height == 0 then
    local side = a.x <= b.x and -1 or 1
    a.x = adam.clamp(a.x + side*over/2, LEFT, RIGHT)
    b.x = adam.clamp(b.x - side*over/2, LEFT, RIGHT)
  end
  -- Quem está parado vira para o outro.
  for _, pair in ipairs({{a, b}, {b, a}}) do
    if pair[1].state == "fight_idle" then pair[1].flip = pair[2].x < pair[1].x end
  end
  hit(s, 1, a, 2, b) hit(s, 2, b, 1, a)

  -- Projéteis: voam, acertam o corpo do outro e usam as mesmas transições de dano.
  local flying = {}
  for _, shot in ipairs(s.shots) do
    shot.x, shot.t = shot.x + (shot.flip and -SHOT or SHOT), shot.t + 1
    local j = 3 - shot.who
    local other, struck = j == 1 and a or b, false
    for _, body in ipairs(who[j].hurtboxes(other)) do
      struck = struck or adam.inside(body, shot.x, shot.y)
    end
    if struck then
      other.health = math.max(0, other.health - 8)
      who[j].send(other, other.health == 0 and "health_empty" or "hit_light")
      spark(s, shot.who, shot.x, shot.y)
    elseif shot.x > -100 and shot.x < 1060 then flying[#flying + 1] = shot end
  end
  s.shots = flying
  local lit = {}
  for _, e in ipairs(s.sparks) do
    e.t = e.t + 1
    if e.t < 60 then lit[#lit + 1] = e end
  end
  s.sparks = lit

  if not s.over and (a.health == 0 or b.health == 0) then s.over = a.health == 0 and 2 or 1 end
  return s
end
