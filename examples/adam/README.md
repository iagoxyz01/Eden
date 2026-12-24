# Usar na engine Adam

## Ver uma luta em cinco minutos

1. Copie a pasta [`jogo`](jogo) para `adam-jogos/luta`. Ela é um jogo completo: dois lutadores, golpes, projéteis,
   vida e um rival que ataca.
2. Exporte um personagem para lá:

   ```bash
   spriteforge asset export lutadora --engine adam --out ../adam-jogos/luta
   ```

3. Escreva o nome dele em `personagens.lua`: `return {require("lutadora"), require("lutadora")}`. Podem ser dois
   personagens diferentes.
4. Abra o jogo na Adam. A/D andam, J e K socam, U e I chutam, L e O soltam poderes, T liga o rival e Y mostra as
   áreas de acerto.

`python3 tools/adam.py check ../adam-jogos/luta --shot`, na pasta da Adam, joga a fita `smoke.jsonl` sem janela.
Troque o `expected.json` por algo do seu jogo.

## Colocar em um jogo seu

O personagem precisa estar montado (`spriteforge asset compile lutadora`, ou o botão no estúdio). O módulo
`lutadora.lua` fica ao lado de `game.lua` e as imagens ficam em `assets/`. Exportar de novo substitui esses arquivos.
Com `--out lutadora.zip`, sai um `.zip` para extrair na pasta do jogo.

Com o servidor aberto, `spriteforge asset sync lutadora --engine adam --out PASTA_DO_JOGO --watch` importa cada
mudança sozinho. Para pedir personagens de dentro de um programa em C++, veja
[docs/integracao.md](../../docs/integracao.md).

```lua
-- game.lua
local lutadora = require("lutadora")
function step(s, input)
  local tap = adam.edges(s, input)
  s.p1 = s.p1 or lutadora.new(200, 400, {scale=2})
  s.p2 = s.p2 or lutadora.new(400, 400, {scale=2, flip=true})
  if tap.action then lutadora.send(s.p1, "input_light_punch") end
  lutadora.step(s.p1)
  lutadora.step(s.p2)
  lutadora.strike(s.p1, s.p2)
  return s
end
```

```lua
-- draw.lua
local lutadora = require("lutadora")
function draw(s)
  box(0, 0, 960, 540, 0x6f93b5)
  lutadora.draw(s.p2)
  lutadora.draw(s.p1)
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

Andar para a frente toca a animação, mas quem move `p.x` é o jogo. Todo o estado de um personagem cabe em
`s`, então saves e repetições funcionam. O golpe vem com dano e pausa; um projétil é do jogo, que o cria quando
`step` devolve o evento `projectile`, como no exemplo.

Testado na Adam 2.0 (commit `cee996a`), no Linux e sem janela, com dois lutadores anime de armas e corpos
diferentes. Ainda não foi testado com janela nem no Windows. Um lutador anime completo ocupa de 20 a 50 MB em PNG.
