# Batalha do EDEN para o seu motor

Abra `jogar.html` para ver como a batalha deve ficar. Tudo o que o motor precisa está em `battle.json` e `images/`.
As medidas são em pixels, com o zero no canto de cima à esquerda e o y crescendo para baixo.

| Campo | O que é |
|---|---|
| `view` | Largura e altura da tela do jogo |
| `party` | O grupo, até três: desenho, `stats` e `skills` |
| `foes`, `boss` | Os inimigos e o chefe: desenho, `stats`, `weak` (o elemento que fere mais), `flies` (voa) e `shoots` (ataca de longe) |
| `waves` | Os combates, em ordem. Cada um lista os números dos inimigos em `foes`; o chefe vem depois do último |
| `potions` | Quantas poções o grupo leva |
| `effects` | Os efeitos: fogo, gelo, raio, cura, corte, impacto, projétil e explosão |
| `layers`, `floor` | Quantas camadas de fundo há (`back0` é a mais distante) e a altura em que a imagem `floor` começa |
| `images` | O arquivo de cada imagem. As de fundo e a do chão se repetem para os lados |

## Números

`stats` traz `health` (vida), `mana`, `power` (golpes), `magic` (magias) e `speed` (quem é mais rápido joga antes).
Cada item de `skills` traz `name`, `aim` (`foe` um inimigo, `foes` todos, `ally` um do grupo, `party` o grupo todo),
`cost` (mana), `force` (vezes `power`, ou `magic` quando `clip` é `cast`), `effect`, `clip` e `element`. São um ponto
de partida; mude à vontade.

## Desenhos

Cada desenho diz a imagem (`image`), o tamanho do quadro (`w`, `h`), o ponto que fica no chão (`px`, `py`) e a caixa do
corpo dentro do quadro (`body`: esquerda, cima, direita, baixo). Todos olham para a direita; espelhe os inimigos.

`clips` traz as animações. Em cada quadro, `x` e `y` são o canto do recorte na imagem, `ms` é a duração, `hit` diz se
o golpe acerta naquele quadro e `tip` é a ponta da arma, quando há uma. `loop` diz se a animação se repete.
