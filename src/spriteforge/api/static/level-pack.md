# Fase do EDEN para o seu motor

Abra `jogar.html` para ver como a fase deve ficar. Tudo o que o motor precisa está em `level.json` e `images/`.
As medidas são em pixels, com o zero no canto de cima à esquerda e o y crescendo para baixo.

| Campo | O que é |
|---|---|
| `view` | Largura e altura da tela do jogo |
| `level` | A planta: `mode` (`jump`, `run` ou `fly`), `tile`, `columns`, `rows`, `cells` (o mapa em texto) e `signs` (o que cada sinal quer dizer) |
| `level.scenery` | Os enfeites do chão: `thing` (o nome em `things`), `x` e `y`. Ninguém esbarra neles |
| `level.lifts` | Os elevadores: vão de (`x`, `y`) até (`to_x`, `to_y`) em `seconds` segundos e voltam. O ponto é o meio da tábua de cima |
| `solids` | O chão em retângulos `[x, y, largura, altura]`, prontos para a colisão. Caixas ficam em `objects` |
| `objects` | Tudo o que está na fase: `kind`, `x` (meio) e `y` (onde toca o chão da célula). Um inimigo traz `foe`, o número dele em `foes` |
| `hero`, `boss`, `foes`, `things` | Os desenhos de cada um |
| `layers` | Quantas camadas de fundo há: `back0` é a mais distante |
| `images` | O arquivo de cada imagem |

## Peças que reagem

| `kind` | O que faz | Desenho em `things` |
|---|---|---|
| `spring` | Joga para o alto quem cai em cima (540 pixels por segundo na página) | `spring`: `idle`, e `push` ao jogar |
| `lift` | Leva quem está em cima. Traz também `to_x`, `to_y` e `seconds` | `lift` |
| `coin_box`, `heart_box` | Bloco sólido. A cabeçada por baixo solta uma moeda ou um coração, uma vez só | `box`: `idle`, e `open` depois |
| `checkpoint` | Quem morre volta daqui | `checkpoint`: `idle`, e `on` depois de tocada |
| `power` | Na página, a nave passa a atirar dois e depois três tiros; perde um nível ao se ferir | `power` |
| `shield` | Aguenta um golpe por quem pegou | `shield`, e `bubble` em volta de quem está protegido |
| `magnet` | Puxa moedas e gemas por 9 segundos | `magnet` |

`ground` é o chão inteiro já desenhado, na posição (0, 0). A fase de nave não tem chão.

## Desenhos

Cada desenho diz a imagem (`image`), o tamanho do quadro (`w`, `h`), o ponto que fica em `x`, `y` (`px`, `py`: os pés
de quem anda) e a caixa do corpo dentro do quadro (`body`: esquerda, cima, direita, baixo). Todos olham para a
direita; espelhe para a esquerda.

`clips` traz as animações. Em cada quadro, `x` e `y` são o canto do recorte na imagem, `ms` é a duração, `hit` diz se
o golpe acerta naquele quadro e `tip` é a ponta da arma, quando há uma. `loop` diz se a animação se repete.

Na fase de plataforma o herói tem uma sequência de três golpes (`combo_1`, `combo_2`, `combo_3`) e um golpe no ar
(`air_attack`). Se a arma dele atira, `hero.throws` diz qual desenho de `things` sai em cada golpe.

Inimigos e chefe trazem também `does` (`walk` anda, `fly` voa, `still` fica parado), `life`, `shoots` e `spiked`
(pular em cima machuca o herói). `fast` marca quem voa reto e depressa, como um míssil.
