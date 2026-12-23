# Usar na engine Adam

Monte o pacote do personagem e exporte para a pasta do jogo, a que tem `game.lua`:

```bash
spriteforge asset compile heroi
spriteforge asset export heroi --engine adam --out ../adam-jogos/meu-jogo
```

O módulo `heroi.lua` fica ao lado de `game.lua` e as imagens ficam em `assets/`. Exportar de novo substitui
esses arquivos. Com `--out heroi.zip`, sai um `.zip` para extrair na pasta do jogo.

```lua
-- game.lua
local heroi = require("heroi")
function step(s, input)
  local tap = adam.edges(s, input)
  s.p1 = s.p1 or heroi.new(200, 400, {scale=2})
  s.p2 = s.p2 or heroi.new(400, 400, {scale=2, flip=true})
  if tap.action then heroi.send(s.p1, "input_light_punch") end
  heroi.step(s.p1)
  heroi.step(s.p2)
  heroi.strike(s.p1, s.p2)
  return s
end
```

```lua
-- draw.lua
local heroi = require("heroi")
function draw(s)
  box(0, 0, 960, 540, 0x6f93b5)
  heroi.draw(s.p2)
  heroi.draw(s.p1)
end
```

| Função | Efeito |
|---|---|
| `new(x, y, opções)` | cria o personagem, com o chão em `x, y`; opções `scale`, `flip`, `health` |
| `send(p, condição)` | troca de estado, como `input_light_punch` ou `input_forward`; diz se conseguiu |
| `play(p, estado)` | entra em um estado direto |
| `step(p)` | avança um passo e devolve os eventos (som, projétil, efeito) |
| `strike(a, b, outro)` | golpe de `a` em `b`; `outro` é o módulo de `b`, se for diferente |
| `hitboxes(p)`, `hurtboxes(p)`, `anchor(p, nome)` | áreas e pontos do quadro atual |
| `draw(p, opções)`, `draw_effect(nome, tempo, x, y, opções)` | só em `draw.lua` |

Andar para a frente toca a animação, mas quem move `p.x` é o jogo. Testado na Adam 1.0, no Linux e sem janela.
