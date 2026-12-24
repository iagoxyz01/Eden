local who = require("personagens")

local function bar(x, health, left)
  box(x, 24, 380, 18, 0x2a2430)
  local w = 380*health/100
  box(left and x + 380 - w or x, 24, w, 18, 0xc8283c)
end

local function areas(list, colour)
  for _, r in ipairs(list) do
    outline({r.x, r.y, r.x + r.w, r.y, r.x + r.w, r.y + r.h, r.x, r.y + r.h}, colour, 2)
  end
end

function draw(s)
  gradient(0, 0, 960, 540, 0x3a3f5c, 0x8f7f8a, 90)
  box(0, 450, 960, 90, 0x3b2f33)
  if not s.p1 then return end  -- a abertura é desenhada antes do primeiro passo
  local pair = {s.p1, s.p2}
  who[2].draw(s.p2)
  who[1].draw(s.p1)
  for _, shot in ipairs(s.shots) do
    who[shot.who].draw_effect("projectile", shot.t, shot.x, shot.y, {flip=shot.flip})
  end
  for _, e in ipairs(s.sparks) do who[e.who].draw_effect("impact", e.t, e.x, e.y) end
  if s.areas then
    for i, p in ipairs(pair) do
      areas(who[i].hurtboxes(p), 0x40ff70)
      areas(who[i].hitboxes(p), 0xff3040)
    end
  end
  bar(70, s.p1.health, true)
  bar(510, s.p2.health, false)
  text(480, 500, "A/D andar  W pular  S agachar  J K soco  U I chute  L O poder  H super  Ctrl defesa",
    0xe8e0e0, {size=16, align="center"})
  text(480, 520, "T liga o rival  Y mostra as áreas  R recomeça", 0xb8a8ac, {size=14, align="center"})
  if s.over then
    text(480, 120, s.over == 1 and "Você venceu" or "Você perdeu", 0xffffff, {size=48, align="center"})
  end
end
