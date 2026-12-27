# SpriteForge AI

> **Handoff (24/12/2026):** ChatGPT/OpenAI contribuiu para o EDEN Sprite Lab enquanto
> Claude estava temporariamente indisponível. Escopo exclusivo Eden: **não alterar Adam**.
> Consulte [AGENTS.md](AGENTS.md) e o [guia do laboratório](docs/sprite-lab.md).

**Versão 0.2.0.** Veja o que mudou em [Novidades](docs/novidades.md).

Cria personagens, animações, objetos, efeitos, interface, cenários e tilesets 2D a partir de um texto em
português ou inglês. Funciona **sem placa de vídeo** e exporta direto para o Godot 4.

![Lutadores anime](docs/anime.gif)

*Lutadores anime criados a partir de um texto. Funciona sem placa de vídeo.*

![Personagens gerados sem GPU](docs/showcase.gif)

*Desenhados por código, sem modelo neural.*

![Golpes de um jogo de luta](docs/luta.gif)

*Alguns dos 60 golpes e movimentos do pacote de luta.*

> **In English:** SpriteForge turns a short description into consistent 2D sprites, animations and
> tilesets. It runs without a GPU; SDXL, SD 1.5, FLUX.1 Schnell and Qwen-Image are optional. Prompts work
> in English and Portuguese. Apache-2.0.

## Começar no Windows

1. Instale o [Python](https://www.python.org/downloads/) 3.11, 3.12 ou 3.13.
2. Baixe este repositório (botão **Code > Download ZIP**) e extraia.
3. Abra `instalar.bat`. Só precisa uma vez.
4. Abra `iniciar.bat`. O estúdio aparece no navegador.

<details><summary>Pelo terminal: PowerShell, cmd ou Linux</summary>

```powershell
# PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[cards]"
spriteforge serve --open
```

```bat
:: cmd.exe
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -e ".[cards]"
spriteforge serve --open
```

```bash
# Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[cards]"
spriteforge serve --open
```

</details>

## Do Card ao personagem jogável

No estúdio, solte um Card (PNG, JPG, WEBP, PDF, JSON ou texto) no **Painel**. As etapas são:

1. **Revisar**: a ficha mostra cada atributo, de onde veio e a confiança. Corrija e aprove. Depois disso, a
   identidade só muda com confirmação, e toda mudança pode ser desfeita.
2. **Animar**: gere as animações e veja preparo, ativo, recuperação, áreas, efeitos e eventos na linha do tempo.
3. **Combate**: arraste as áreas, mude tempos, dano e pausa no impacto.
4. **Exportar**: baixe para Godot, Unity, Adam ou o pacote neutro em PNG e JSON.

O mesmo caminho pelo terminal, sem abrir o estúdio:

```bash
spriteforge character import-card card.png --id heroi          # lê e mostra a ficha
spriteforge character edit heroi hair="branco espetado"        # corrige
spriteforge character research heroi "samurai"                 # opcional; nada entra sem "accept"
spriteforge character approve heroi
spriteforge character generate heroi --mode CONSISTENT         # lutador anime e pacote
spriteforge asset validate heroi
spriteforge asset export heroi --engine godot --out meu_jogo
```

Como as partes se encaixam: [`docs/arquitetura.md`](docs/arquitetura.md). Bibliotecas e licenças:
[`docs/dependencias.md`](docs/dependencias.md). Página para criar personagens no celular:
[`docs/celular.md`](docs/celular.md).

## Tipos de jogo

Escolha o tipo de jogo no estúdio, ou use um comando, e o pacote sai com a câmera, o tamanho, as animações
e os itens daquele gênero:

```bash
spriteforge genres                                             # lista os tipos
spriteforge moves                                              # lista as 130 animações
spriteforge game luta "lutador de karatê com faixa vermelha" --id ken
spriteforge game corrida                                       # carros, motos e caminhões em 8 direções
spriteforge game fazenda "fazendeira de camisa vermelha" --foes  # com vaca, porco, ovelha, galinha e cavalo
spriteforge game acao --foes                                   # com inimigos e o chefe, num quadro com o dobro do lado
spriteforge map fazenda --out mapa                             # mapa pronto: imagem e planta em JSON
spriteforge level plataforma "raposa ninja com espada"          # fase jogável numa página HTML
spriteforge level corrida "moto verde"                          # corrida vista de cima contra quatro rivais
```

Os jogos vistos de cima (`rpg`, `fazenda`, `sobrevivencia`, `acao`, `tiro_topo`, `estrategia`,
`defesa_de_torre`, `esportes` e `corrida`) têm um mapa feito com os mesmos terrenos e objetos do pacote. "Testar no
teclado" abre esse mapa com o personagem: água e paredes seguram, animais passeiam e inimigos atacam. Uma
engine lê a planta em `GET /v1/genres/{tipo}/map` (chão de cada célula, objetos com posição, criaturas e
células fechadas) e a imagem em `/map.png`. O mapa é fixo por tipo; `seed` só muda árvores e pedras de lugar.

Em pixel art, os pacotes `plataforma`, `corrida_infinita`, `rpg_turnos` e `tiro` ganham um desenho a mais no meio
de cada passo lento, sem mudar a duração dos movimentos; os quadros rápidos de um golpe ficam como estão. Em
outros casos use `--fluid` em `generate animation` ou `"fluid": true` na API.

Quatro jogos vistos de lado (`plataforma`, `tiro`, `corrida_infinita` e `nave_lateral`) têm uma fase jogável
em pixel art, com inimigos, itens, som e controles de toque; as fases têm chefe, menos a corrida, que não acaba.
`spriteforge level` escolhe o herói pelo texto ou por `--character ID` (a nave só pelo texto); no estúdio é o
botão "Jogar uma fase". O personagem salvo é redesenhado em pixel art no tamanho da fase, e na fase de tiro recebe
um fuzil se não tiver arma de fogo. A API entrega a planta em `GET /v1/genres/{tipo}/level` e as páginas em
`/v1/genres/{tipo}/level.html?hero=...` e `/v1/characters/{id}/level.html?genre=...`.

As fases de plataforma e de tiro têm elevadores e bandeiras: quem morre continua da última que tocou. A de plataforma
tem ainda molas e caixas surpresa, que soltam moeda ou coração com uma cabeçada. Na nave há baterias, que somam tiros,
e escudos; na corrida, escudo, ímã de moedas e molas.

O lugar também sai do texto: `spriteforge level plataforma "raposa ninja no deserto"`, ou `--scene` (na API,
`scene=`) com `floresta`, `deserto`, `neve`, `caverna`, `vulcao`, `noite`, `cidade`, `praia`,
`pantano`, `castelo`, `cemiterio`, `selva`, `fabrica`, `nuvens` ou `outono`. Cada um troca chão, fundo,
inimigos e, na plataforma, o chefe. `--seed` com outro número remonta o caminho com trechos feitos à mão em outra
ordem e espelhados. `--foes "lobo, corvo"` e `--boss "dragão azul"`
trocam os inimigos e o chefe: quem voa fica no ar, quem anda fica no chão. A nave tem lugares próprios:
`espaco`, `mar`, `ceu`, `entardecer`, `cidade` e `caverna`. "submarino amarelo" vai sozinho para o mar e "avião vermelho", para o céu. No estúdio, a tela "Fases" monta tudo isso,
deixa jogar ali mesmo e baixa o arquivo.

`rpg_turnos` tem uma batalha por turnos: um grupo de três, dois combates e um chefe, com magias, poções, defesa,
fraquezas e golpes no tempo certo. O texto aceita até três heróis separados por ponto e vírgula, e quem faltar entra
sozinho: `spriteforge level rpg_turnos "mago de barba branca; ninja com katana na neve"`. A profissão de cada um
(guerreiro, mago, cura ou arco) sai do texto e da arma.

Para levar a fase a outro motor, use `--out fase.zip`, o botão "Baixar para o seu motor" ou troque `level.html` por
`level.zip` na API. O pacote traz `level.json` (`battle.json` na batalha) (chão em retângulos, objetos com posição, animações com recorte,
duração e quadro de golpe), um PNG por imagem, a página jogável e um guia do formato.
`GET /v1/levels` lista os jogos e os lugares.

`corrida` tem uma pista vista de cima com três voltas: o texto escolhe o veículo (carro, kart, moto, táxi, ônibus,
caminhão, ambulância, trator ou tanque), desenhado em 32 direções. Todos andam com a mesma força; só o tamanho e o
desenho mudam. No estúdio, um veículo ganha o botão "Dirigir na pista". A planta em `/v1/genres/corrida/map` leva em
`track` o meio da pista e a largura, para a engine guiar os rivais. Batidas não quebram o carro.

| Tipo | Vista | Animações | Quadros do personagem |
|---|---|---|---|
| `luta` | de lado | 64 | 435 em 1 direção |
| `briga_de_rua` | de lado | 29 | 172 em 1 direção |
| `plataforma` | de lado | 23 | 256 em 2 direções |
| `corrida_infinita` | de lado | 13 | 69 em 1 direção |
| `rpg` | de cima | 21 | 500 em 4 direções |
| `rpg_turnos` | de lado | 17 | 214 em 2 direções |
| `acao` | de cima | 19 | 888 em 8 direções |
| `tiro` | de lado | 22 | 232 em 2 direções |
| `tiro_topo` | de cima | 13 | 608 em 8 direções |
| `sobrevivencia` | de cima | 19 | 432 em 4 direções |
| `fazenda` | de cima | 21 | 500 em 4 direções |
| `estrategia` | isométrica | 12 | 268 em 4 direções |
| `defesa_de_torre` | de cima | 5 | 112 em 4 direções |
| `esportes` | de cima | 13 | 648 em 8 direções |
| `corrida`, `nave`, `nave_lateral`, `quebra_cabeca` | do alto ou de lado | só itens | veículos, naves, peças e efeitos |

**Jogos de luta.** O pacote traz guarda, pulos, socos e chutes fracos, médios e fortes, golpes abaixados e
no ar, rasteira, especiais, agarrões, defesas, danos, queda, nocaute, provocação e vitória. Cada quadro de
golpe diz no JSON se é preparação (`startup`), acerto (`active`) ou recuperação (`recovery`), com a área do
corpo (`hurtbox`) e a área que acerta (`hitbox`), em pixels do quadro. As áreas são um ponto de partida:
ajuste-as no seu jogo. O personagem olha para a direita; vire a imagem no motor para o outro lado, ou use
`--directions E,W`.

Em cada pacote, o corpo é ajustado para todos os golpes caberem na tela. Por isso, crie o personagem já com
o tipo de jogo certo.

### RPG e briga de rua em anime

Três jogos além da luta têm personagens anime pintados, com o motor `kit`, que roda sem GPU:

| Tipo | O que sai |
|---|---|
| `briga_de_rua` | golpes em sequência, voadora correndo, chute para trás, agarrar, arremessar, pilão, rasteira, investida, giro contra todos, levantar golpeando, bater no caído, pegar arma ou objeto do chão, comer |
| `rpg_turnos` | correr até o alvo, golpe crítico e supremo, magia, invocação, defesa, poção, cura, veneno, sono, quase sem vida, fugir, reviver |
| `rpg` e os outros vistos de cima | andar, correr, sequência de três golpes, giro, magia, rolar, defender, falar, empurrar, carregar, em 4 direções |

```bash
spriteforge fighter "punk de moicano verde" --jogo briga_de_rua --papel enemy   # inimigo: só os golpes que usa
spriteforge fighter "herói de roupa azul com espada" --jogo rpg
spriteforge cast briga_de_rua --quantos 6 --seed 3              # inimigos variados e um chefe
spriteforge play ID1 ID2 ID3                                    # joga com todos eles
```

O elenco (`cast`, ou **Criar elenco variado com chefe** no estúdio) combina corpos, cores e armas sem repetir
e sugere vida, força, velocidade e agressividade de cada um para o jogo. Na API é
`GET /v1/genres/{tipo}/cast`; no cliente Python, `forge.cast("rpg", 6)` e `forge.draw(membro["request"])`.

Os personagens vistos de cima são figuras pintadas de frente, de lado e de costas e cortadas em camadas, que
seguem o mesmo esqueleto dos outros estilos. O texto escolhe a figura, a cabeça (`"cavaleiro de cabelo longo loiro"`), as cores e a arma; `--fisico mago --cabeca cavaleiro`
ou `physique` e `head_style` na API escolhem à mão, e `GET /v1/capabilities` lista as opções em `overworld`. Limites: a figura é uma
das que já foram pintadas (`src/spriteforge/data/overworld`), o oeste é o leste espelhado e, em 8 direções,
saem só as 4 retas. As notas para cortar uma figura nova ficam em `scripts/figures`.

## Lutador anime com IA

Há dois caminhos, com os mesmos 53 movimentos de luta, rastros e energia:

| Motor | O que faz | Precisa de |
|---|---|---|
| `kit` | Lutadores já pintados, nas cores do seu personagem: pele, cabelo, roupa, faixa e luvas. O cabelo pode trocar entre os cortes já pintados; a roupa aceita luvas, mangas compridas, máscara e calçado. | qualquer computador |
| `anime` | Pinta um lutador novo com o Animagine XL 4.0, pose por pose. | GPU NVIDIA ou processador de servidor |

```bash
spriteforge fighter "lutador com quimono vermelho, cabelo preto e faixa preta"    # escolhe sozinho
python -m pip install -e ".[ml]" && spriteforge models download anime             # para desenhos novos
spriteforge fighter "lutadora de cabelo azul longo" --backend anime
```

### Exportar e Integração

Na tela **Exportar** você escolhe o formato (neutro, Godot, Unity ou Adam), monta os pacotes de todos os
personagens e baixa cada `.zip`. Cada pacote é conferido depois de montado.

A tela **Integração** mostra como uma engine pede um personagem sem abrir o estúdio: exemplos em Python,
C++, HTTP e terminal, os SDKs em um arquivo só (`GET /v1/sdk/python` e `GET /v1/sdk/cpp`), os contratos em
JSON, um teste da ligação e os avisos ao vivo de `/v1/events`. O guia para quem programa a engine está em
[docs/integracao.md](docs/integracao.md): versões, cancelamento, cache, troca de quadros e importação automática.

### Pesquisa de um personagem na web

Na tela **Pesquisa** você digita um nome ou um tema. O programa lê a Wikipedia (português e inglês) e o
Wikidata e separa aparência, equipamento, luta e história, cada item com a página de onde saiu. Você marca o que
quer e ele cria uma ficha em rascunho, que ainda passa pela sua aprovação. Só texto é lido: nenhuma imagem é
baixada nem entra em treino. Por programa: `POST /v1/research` e `POST /v1/research/{id}/character`.

### Acervo: consulta, referência e treino

Na tela **Acervo** você guarda PDFs, imagens, folhas de sprites, JSON e textos, com origem, autor e licença. São
coisas diferentes, e a tela não mistura: *consulta* são textos em que se pesquisa (por palavras, sem modelo),
*referência* são imagens para olhar, e *treino* são arquivos que podem entrar em um ajuste de modelo. O conjunto de
treino só sai com arquivos conferidos e de licença permitida ([política](DATASET_POLICY.md)). Guardar um PDF não
treina a rede. O aprendizado local de silhuetas usa apenas desenhos gerados pela própria Eden.

### Corpos, criaturas, armas e misturas

O cabelo sai do texto ("lutador careca", "moicano", "cabelo comprido", "coque") ou do menu **Cabelo** no estúdio,
e vale para todas as poses. Na linha de comando é `--cabeca careca`. Só aparecem os cortes já pintados para aquele
corpo (`spriteforge` nunca finge um corte que não tem). Nas poses de costas ou de lado, a cabeça é a mesma,
girada ou espelhada.

**Roupa por cima do desenho pronto.** O texto também veste o lutador, cada peça na cor que você pedir:

- **No corpo:** luvas, mangas compridas, máscara (inteira de luta livre, ou só nos olhos) e calçado
  (a bota é desenhada sobre o pé, sem os dedos, com cano curto e sola).
  "Traje colado" ou "super-herói" dá mangas e luvas. Elas pintam a pele desenhada, então seguem o corpo em todos
  os quadros, mas não têm volume próprio.
- **Marcas na pele:** barba e bigode (na cor do cabelo ou em outra, como "barba branca"), cicatriz no olho e tatuagem
  nos braços. A tatuagem acompanha o braço em todos os quadros.
- **Sem camisa:** "sem camisa", "bárbaro" ou "sumô" tira a parte de cima e desenha peitoral, abdômen e costas (só nos
  corpos masculinos).
- **Saia e vestido:** curtos, médios ou longos, da cor pedida. O tecido sai da faixa, estica em volta das coxas e acompanha
  as pernas. Por baixo aparece a canela, ou a calça e a meia-calça se o pedido falar delas. A túnica longa do mago vai até o tornozelo.
- **Mochila:** fica presa nas costas, com alça no peito, também quando o lutador cai ou gira.
- **Luvas de boxe:** "boxeador", "lutador de boxe" ou "luvas de boxe". Vermelhas, ou da cor pedida ("luvas azuis").
  Com uma arma na mão ele fica com a luva fina, porque a mão precisa fechar no cabo.
- **Armadura:** peitoral, ombreiras, braçadeiras, caneleiras e botas de metal, de qualquer cor ("armadura dourada"). "Cavaleiro"
  e "gladiador" já vêm com ela e com o elmo.
- **Capa e cachecol:** a capa pende do pescoço, cai no chão quando o lutador se abaixa e voa para trás na corrida, no salto e nos
  giros. É desenhada de novo em cada quadro. O cachecol voa sempre. Cada um tem a sua cor.
- **Na cabeça:** cocar de penas, rosto e nariz de palhaço, chapéu de aba larga (o cowboy já vem com o dele), chapéu pontudo de bruxa ou mago, boné, elmo, chifres, orelhas pontudas, coroa, óculos e tapa-olho. São formas desenhadas pelo programa,
  presas ao olho de cada pose. Só vale para corpos de gente: um leão fica com a cabeça que tem.
- **Demônio:** tem desenho próprio, com chifres, garras nos pés e cauda. A pele muda com o texto ("demônio azul"). "Com asas" dá
  asas, "sem cauda" tira a cauda. "Mulher demônio" ainda é o corpo feminino com chifres e a pele da cor pedida.
- **Dragão:** cabeça de dragão, garras, asas e cauda de nascença. "Dragão verde" pinta escamas, asas e cauda de verde.
  "Sem asas" e "sem cauda" tiram uma ou outra. O crocodilo também tem escamas.

- **Roupa da profissão:** empresário, detetive ou "terno" (camisa e gravata), policial, soldado, médico ou cientista, cowboy,
  pirata, bombeiro, mecânico, cozinheiro, ninja, arqueiro, zumbi, vampiro, rei, princesa, mago, padre, "jaqueta", "colete", "moletom" e "camiseta" já vêm com mangas, calçado, cinto e cores que combinam. O que o
  pedido diz sempre vale mais: "policial descalço", "terno sem gravata", "cowboy de calça preta".
- **Short ou bermuda:** a calça acaba no joelho e a canela aparece, desenhada em cada pose. Boxeador, muay thai e jogador já
  vêm de short, e os lutadores de ringue vêm sem camisa quando o pedido não fala de uma.
- **Colar:** de contas, em volta do pescoço, na cor pedida.

Brinco, pulseira e outros itens ainda não têm desenho nesse motor, e o programa avisa quando o
pedido traz um deles.

Na tela **Anatomia** você monta o corpo peça por peça (cabeça, cada braço, pernas, cores), vê qualquer pose com
o esqueleto por cima e onde cai o peso do corpo, e cria o personagem dali. O ponto de equilíbrio é uma conta
aproximada: cada parte do corpo entra como um cilindro com a grossura do esqueleto.

O texto escolhe tudo, e o estúdio, a API e o terminal também deixam escolher à mão:

```bash
spriteforge fighter "corpo de leão, um braço de gorila e o outro de crocodilo"
spriteforge fighter "gigante com martelo e calça preta" --altura 1.4
spriteforge fighter "cavaleiro de armadura dourada" --hd    # quadros até 50% maiores, com mais detalhe
spriteforge fighter "leão com asas de dragão, cauda e quatro braços"
spriteforge fighter "lutador" --fisico leao --parte arm_near=gorila --equipar machado
```

- **Corpos prontos no motor `kit`:** atlético, feminino, gigante, pesado (gordo ou sumô), leão,
  gorila, crocodilo, lobo, demônio, dragão, robô, esqueleto, golem, baixinho e alto (magro). As outras criaturas pedem o motor `anime`.
- **Baixinho:** "mestre baixinho", "anão" e parecidos têm um corpo só deles, de barba, com 58 poses próprias. Também vem careca, de moicano, topete, dreads, black power, coque,
  cabelo comprido ou capuz de ninja; "barba" no pedido funciona com qualquer um deles.
- **Criança:** "menino", "menina" e "criança" têm um corpo só deles, de cabeça grande, com 17 cabelos (o menino vem despenteado e a menina de chanel).
- **Alto e magro:** "lutador magro", "homem alto" e parecidos têm um corpo só deles, de pernas e braços
  compridos, com 74 poses próprias, incluindo corrida, boxe, muay thai e agarrões. Só a queda longa
  usa a pose mais próxima.
- **Robô:** "robô", "androide" e parecidos têm um corpo só deles, de placas de metal e visor azul, com 74 poses
  próprias. O braço, a cabeça ou as pernas dele também servem em outros corpos ("leão com braço de robô").
- **Esqueleto:** "esqueleto" e "caveira" têm um corpo só deles, de ossos e costelas à mostra, com 76 poses próprias.
- **Golem:** monstro de pedra com a cabeça em blocos, olhos que brilham em azul, calça e faixa nas cores do pedido. 75 poses próprias, e o peito pintado por trás dos braços para as armas.
- **Partes:** cabeça, braço da frente, braço de trás e pernas podem vir de corpos diferentes.
- **Cor de cada coisa:** "espada dourada", "asas negras" e "cachecol vermelho" pintam só a arma, as asas e o cachecol. A roupa fica
  com a cor dela.
- **Quimono:** "quimono" e "kimono" ganham mangas largas até o meio do antebraço, com dobras, em todos os golpes. "Quimono sem
  mangas" continua como antes.
- **Brincos e pulseiras:** "brincos de ouro" e "pulseiras vermelhas" aparecem em todos os golpes em que a orelha e o pulso ficam à vista.
- **Sapatos e botas:** "sapatos" e "tênis" têm bico, cadarço, salto e sola. "Botas" e "coturnos", e também soldado, policial, pirata, caubói e bombeiro, têm cano alto com a calça por dentro.
- **Criaturas na cor pedida:** "robô vermelho", "lobo branco", "gorila marrom", "esqueleto dourado", "golem azul". Olhos, dentes, roupa e barriga clara ficam como são. "Robô azul e dourado" tem os braços na segunda cor.
- **Cabeças do gigante:** careca, moicano, cabelo longo e topete.
- **Roupa branca ou clara:** as sombras da pintura, que é azul-escura, ficam claras e sem manchas, como em desenho de anime.
- **Cabeças do gordo e do alto:** careca, moicano, cabelo longo, topete, ninja, black power e dreads no lutador gordo; careca, moicano, cabelo longo, topete, coque, ninja, black power e dreads no alto.
- **Cabeças da mulher:** curto, chanel, longo, coque, coques, chiquinhas, trança, moicano, black power, careca, capuz de ninja, chapéu de palha e faixa na testa, sempre com o mesmo rosto em todos os golpes.
- **Equipamento:** 19 armas, 2 pares de asas, 4 caudas e quatro braços. A arma fica presa na mão em todos
  os quadros, com as duas mãos no cabo quando ela é de duas mãos.
- **Golpes de cada arma:** katana e espada cortam em sequência, lança, bastão e tridente estocam e giram,
  martelo, machado e clava pesam e batem no chão, foice puxa, adaga fura rápido. Com duas adagas, duas espadas ou
  duas katanas, há uma em cada mão e os golpes alternam as duas. Cada arma tem também três
  golpes só dela, como o corte em mortal, o salto apoiado na haste e o terremoto.
- **Kunai, escudo e armas com elemento:** "ninja com duas kunais", "cavaleiro com espada e escudo vermelho" (o escudo fica
  preso no outro antebraço em todos os golpes) e "espada flamejante", "martelo de gelo" ou "katana elétrica", com o
  fogo, o gelo ou o raio correndo pela lâmina. Espartano já vem com elmo, capa, lança e escudo.
- **Ciborgue:** uma pessoa com um braço de metal; "braço mecânico" e "pernas de metal" trocam só aquela parte. As
  roupas do pedido continuam no resto do corpo, e as pernas de metal aparecem inteiras, a menos que o texto diga "calça".
- **Mulheres de vários corpos:** ágil, musculosa ou gigante ("guerreira musculosa") e gorda ("lutadora gorda"), com 14 cabelos.
- **Roupa rasgada:** "zumbi com roupa rasgada", "calça jeans rasgada", com os rasgos no mesmo lugar do corpo em todos os golpes.
- **Calção em criaturas:** "gorila boxeador de calção amarelo", "robô de bermuda", com a canela da cor do pé.
- **Tom de pele e olhos pelo texto:** "boxeador negro", "mulher morena", "olhos verdes". Também nas
  criaturas ("lobo de olhos azuis", "robô de visor vermelho", "esqueleto de olhos verdes"), menos no gorila e no dragão.
- **Arena no celular:** a página de teste mostra botões de toque, aceita dois dedos ao mesmo tempo e carrega só os dois
  personagens em uso. Balas e flechas voam na direção do cano, pelas âncoras `muzzle` e `aim`.
- **Cajado mágico:** magos e feiticeiras já vêm com um cajado de cristal, usado com os golpes de haste.
- **Arco e flecha:** "arqueira com arco e flecha" puxa a corda até o queixo, solta, tira outra flecha da aljava e atira em pé, agachada, no ar, para cima e em rolamento. A flecha que sai fica em uma camada separada e o quadro traz a âncora `muzzle`.
- **Armas de fogo:** pistola, duas pistolas (atiram uma de cada vez), fuzil e escopeta atiram em pé, agachado, no ar, para cima e em rolamento, com coice,
  coronhada e recarga. O fogo do cano sai em camada separada e cada quadro de tiro traz a âncora `muzzle`, o
  ponto de onde a engine solta a bala.
- **Supremo, transformação e derrota:** o combo supremo encadeia os golpes daquele lutador, com a arma
  ou as garras dele, e termina no mais forte. A transformação junta a energia de joelhos e explode em uma
  aura da cor ou do elemento do personagem. A aura e o clarão saem em camadas separadas do corpo. Há
  também derrota de joelhos, ser arremessado, choque elétrico e defesa no ar.
- **Ataques de cada corpo:** oito golpes próprios além dos golpes comuns. O gorila esmaga e gira os braços,
  o leão arranha e dá o bote, o crocodilo morde e vira torpedo, a lutadora chuta em mortal.
- **Poderes, estilo e golpes:** a ficha do Card, ou `--poderes "Estilo de luta: muay thai. Poderes: fogo.
  Golpes: Bola de Fogo, Joelhada do Tigre"`, escolhe o elemento (fogo, gelo, raio, água, vento, terra, veneno,
  sombra, luz ou sangue), o estilo (boxe, muay thai, chutes, capoeira, agarrão, kung fu, ninja ou selvagem) e
  os golpes, que aparecem com o nome da ficha. Golpe forte, projétil e impacto usam o elemento, sempre como
  efeito separado do corpo. Um golpe pedido que ainda não tem desenho é avisado, não inventado.
- **Movimento:** entre os desenhos pintados entram desenhos intermediários, feitos dobrando o corpo e os
  braços. Um lutador armado tem cerca de 520 quadros.
- **Cor:** nas criaturas, a cor pedida vale para a calça e a faixa. O pelo e a pele ficam como foram pintados.

- No estúdio, use **Animar > Lutador anime**, ou o motor **Lutador anime pronto** na Oficina com o tipo de
  jogo **Luta**.
- Sem GPU, o [Colab](notebooks/spriteforge_colab.ipynb) roda o motor `anime`: baixe o `.zip` e abra com
  **Importar pacote** ou `spriteforge import arquivo.zip`.
- O personagem é original. O projeto não copia nem treina com a arte de jogos comerciais.

## Apagar e recuperar

No estúdio, use **Apagar** em um sprite ou **Selecionar** para apagar vários; **Desfazer** traz de volta.
No terminal: `spriteforge delete ID`, `spriteforge restore ID` e `spriteforge empty-trash`, que apaga de vez.

## Como a consistência funciona

Pedir cada quadro separado a um modelo de imagem faz o personagem mudar a cada quadro. Aqui, o texto vira
um `CharacterSpec`: corpo, proporções, equipamentos, paleta, câmera e semente, salvos em um arquivo. Um
esqueleto 3D simples desenha todos os quadros a partir dele.

```text
texto → CharacterSpec → esqueleto e pose → [modelo neural opcional] → pixels e paleta → validação → atlas
```

- A paleta é travada: no pixel art nenhuma cor de fora entra.
- O pivô é o mesmo em todos os quadros, então o personagem não treme.
- Cada equipamento é uma camada. Trocar a espada por um machado não redesenha o resto.
- O modelo neural, quando usado, só pinta dentro da silhueta do esqueleto.

## O que funciona em cada máquina

| | Sem GPU | Com GPU NVIDIA |
|---|---|---|
| Personagens, 8 direções, 130 animações | sim | sim, com mais detalhe |
| Objetos e armas | os [conhecidos](#o-que-o-modo-sem-gpu-entende) | qualquer objeto |
| Efeitos, interface, cenários | sim | sim (sempre por código) |
| Tilesets | 9 materiais | textura livre |
| Movimento generativo (experimental) | não | `sd15` |

Sem GPU no computador, dá para usar o modelo neural de graça no Google Colab com
[`notebooks/spriteforge_colab.ipynb`](notebooks/spriteforge_colab.ipynb).

### O que o modo sem GPU entende

Este modo não é uma rede neural: ele reconhece palavras e monta o desenho. Quando não reconhece algo, ele
avisa.

- **Personagens:** cavaleiro, guerreiro, viking, mago, arqueiro, ladrão, ferreiro, minerador, anão,
  fazendeiro, rei, mercador, aldeão, esqueleto, zumbi, goblin, orc, demônio, elfo, lutador de karatê, samurai, boxeador,
  capoeirista, lutador de rua, soldado moderno, astronauta, robô, cowboy, pirata, jogador, sobrevivente, slime, fantasma,
  morcego, lobo, urso, gato, leão, tigre, elefante, cervo, rato, coelho, sapo, pinguim, gorila, macaco, jacaré, coruja,
  águia, fênix, abelha, formiga, camelo, unicórnio, cabra, burro, pato, peru,
  cachorro, javali, esquilo, pavão, borboleta, lagarta, baú mímico, onça,
  panda, rinoceronte, hipopótamo, girafa, zebra, capivara, canguru, flamingo, arara, caracol, tiranossauro,
  triceratops, elementais (fogo, água, terra, vento), polvo, tubarão, boneco de neve, abóbora,
  cogumelo, tartaruga, ouriço, torreta, drone, peixe.
- **Chefes:** mecha, encouraçado espacial, rei cogumelo, rei dos slimes, hidra, treant (árvore viva), escorpião gigante,
  minotauro; vistos de cima, a hidra cospe veneno, o treant levanta raízes, o escorpião lança veneno,
  o dragão cospe fogo e o golem faz saltar pedras do chão. Nos mapas jogáveis os chefes usam esses golpes.
  "Chefe" deixa uma pessoa maior. `--foes` traz os inimigos e o chefe do jogo, num quadro com o dobro do lado.
- **Só fora do tipo `luta`** (os lutadores pintados têm peças próprias):
  - Sobre rodas: ciclista, motoqueiro e cadeirante ("menina de bicicleta", "velhinha em cadeira de rodas").
  - Na mão: bazuca, motosserra, alabarda, balde, poção, granada, caveira e caneca.
  - Gente: medusa, ciclope, cavaleiro sem cabeça, súcubo, esgrimista, esquiador, padeiro, mergulhador, hacker, SWAT, escoteiro, leiteira, golfista, dançarina, vendedor de poções, tratorista, capitão pirata,
    princesa, médico, cientista, mecânico, cozinheiro, vampiro, anjo, fada, ninja, ceifador,
    policial, bombeiro, enfermeira, padre, freira, druida, gladiador, romano, pescador, vaqueiro, construtor, piloto,
    apicultor, juiz, tenista, nadador, agente secreto, bardo, palhaço, múmia, espantalho, indígena, faraó, bailarina,
    alienígena, sereia, centauro.
  - Montaria: "montado em cavalo branco", "a cavalo", "montado em lobo".
  - Elementos: "mago de gelo", "golem de lava", "dragão de gelo" mudam a cor e o brilho.
  - Com cabeça de animal: minotauro, lobisomem, homem lagarto, homem gato, homem porco, harpia.
  - Corpo: gordo, magro, musculoso, gigante, baixinho, criança. Asas de penas ou de morcego.
  - Cabelo: moicano, black power, coque, coque de samurai, maria-chiquinha, trança. Roupa: vestido, saia,
    jaleco, casaco, jaqueta, macacão, sunga, camisa listrada, avental, gravata.
  - Na cabeça e no rosto: chapéu de cowboy, de pirata e de cozinheiro, bandana, kabuto, elmo viking, óculos,
    óculos de aviador, tapa-olho, máscara, máscara de gás, cachecol, quepe, gorro, cocar, capacete espacial.
  - Armas: katana, espada gigante, foice, maça de guerra, tridente, porrete, espada de laser, cetro, vassoura, duas
    pistolas, alaúde; na outra mão, lanterna, cesta, ursinho, flores, saco, bola ou prancha;
    papagaio no ombro.
  - Na fazenda, cada trabalho usa a sua ferramenta: enxada, regador, vara de pescar, machado, picareta, martelo.
- **Detalhes:** cores ("capa vermelha", "cabelo azul"), cabelo, barba, capa, mochila, armas brancas, pistola, fuzil, duas espadas, duas adagas, escudo, tocha,
  elmo, capuz, coroa, chifres, "sem escudo".
- **Objetos:** baú, barril, caixa, poção, árvore, pinheiro, pedra, moeda, gema, chave, fogueira, cogumelo,
  arbusto, placa, tocha, casa, coração, bomba, armas, escudo, elmo, carro, moto, caminhão, tanque, nave,
  disco voador, avião, barco, míssil, canhão, asteroide, bolas, cone, troféu, espinhos, bandeira, torre, granada.
  - Móveis, construções, carroça e outros objetos com frente também saem virados para a direção pedida.
  - **Comida:** pão, carne, maçã, banana, laranja, morango, uva, cereja, melancia, queijo, ovo, bolo, pizza,
    hambúrguer, leite, sorvete, rosquinha, café.
  - **Casa:** mesa, cadeira, sofá, cama, estante, guarda-roupa, fogão, geladeira, pia, banheira, vaso sanitário,
    televisão, computador, rádio, piano, relógio, quadro, espelho, janela, lareira, tapete, cofre, fliperama.
  - **Cidade e construções:** igreja, templo, pirâmide, iglu, muralha, prédio, hospital, escola, loja, moinho, farol,
    ponte, fonte, barraca de feira, banco, poste, lixeira, hidrante, semáforo, barreira, caixa de correio,
    bomba de gasolina, carroça, jangada, painel solar, turbina eólica, drone, satélite.
  - **Aventura e trabalho:** livro, pergaminho, mapa, anel, colar, coroa, cálice, barra de ouro, saco de moedas,
    medalha, bola de cristal, bússola, ampulheta, armadura, botas, luvas, chapéu, boné, mochila, lanterna, bigorna,
    fornalha, caldeirão, balista, armadilha, gaiola, caixão, trono, corda, escada, vara de pescar, peixe, engrenagem.
  - **Brinquedos e natureza:** pipa, skate, balão, presente, dado, peão, cartas, pião, violão, tambor, trompete,
    trigo, girassol, bambu, lenha, ninho, colmeia, vulcão, nuvem, sol, lua.
  Com "girando", "flutuando", "pulsando", "tremulando" ou "animada" o objeto vem em 8 quadros que se repetem.
- **Efeitos em pixel art:** explosão, fumaça, raio, corte, cura, impacto, fogo, magia, projétil, aura, bloqueio,
  tornado, respingo de água, gelo, veneno, chuva, neve, corações, tontura, sono, notas musicais, subir de nível, brilho,
  onda de choque, buraco negro, folhas, bolhas, teletransporte, meteoro, laser, confete, espinhos de pedra.
  O elemento dá a cor: "explosão de gelo", "tornado de fogo".
- **Interface em pixel art:** botão, painel, barra, moldura, corações, estrelas, balão de fala, pergaminho, faixa de
  título, caixa de seleção, interruptor, controle deslizante, cursor, direcional, joystick, tecla, minimapa, orbe,
  recarga, mira, aba, aviso e botões com sinal (jogar, pausa, fechar, som, configurações, voltar). Cada peça vem com
  os seus estados. "Ícone de poção" desenha o objeto dentro da moldura.
- **Cenários em pixel art:** floresta, noite, deserto, caverna, neve, pôr do sol, cidade, espaço,
  praia, fundo do mar, pântano, ilhas voadoras, castelo, fazenda, selva, cemitério, vila, fábrica, mundo de doces,
  outono e cerejeiras. O lugar aceita a hora: "praia ao entardecer", "vila à noite".

No estilo **anime**, cenários, objetos, armas e plataformas saem de peças já pintadas, e os efeitos são desenhados com o
mesmo traço dos lutadores. Tudo muda de cor, hora e clima pelo texto. A lista está em
[Cenários, objetos e efeitos anime](docs/cenarios.md).

## Arena de teste

No estúdio, abra um personagem e clique em **Jogar no teclado**. A arena também sai em um
arquivo HTML único, que abre sem internet e sem o servidor. Nos lutadores anime, a lista **Cenário** troca o lugar da
luta por um dos cenários da IA (cidade com chuva, floresta, deserto, neve, caverna, castelo), com profundidade:

```bash
spriteforge play ID_DO_ASSET
```

| Tecla | Jogos de luta | Outros jogos |
|---|---|---|
| `A` `D` ou setas | andar | andar (`W` `S` também, na visão de cima) |
| `W` ou espaço | pular | pular (na visão de lado) |
| `S` | abaixar | abaixar (na visão de lado) |
| `Shift` | investida | correr |
| `F` | defender | defender |
| `U` `I` `O` | socos fraco, médio e forte | |
| `K` `L` | chutes médio e forte | ataques, com o `J` também; `J` repetido faz o combo |
| `Q` | esquiva | rolar |
| `1` a `9` | especiais | outros movimentos |

A página mostra só as teclas que o personagem tem e um botão para cada movimento. O adversário pode ficar
parado, defender ou atacar. Há câmera lenta, pausa, avanço quadro a quadro e a área de acerto de cada golpe.

Os personagens anime de `briga_de_rua`, `rpg_turnos` e dos RPGs vistos de cima abrem um jogo próprio em vez da
arena: uma rua com profundidade e ondas de inimigos, uma batalha com comandos ou uma vila com moradores, inimigos
e baú. São jogos de teste, para ver os sprites em uso; as teclas aparecem embaixo da tela e há botões no celular.

## Linha de comando

```bash
spriteforge doctor                                             # o que funciona nesta máquina
spriteforge character create "cavaleiro com capa vermelha" --id heroi
spriteforge generate animation heroi -a idle,walk,attack       # ou -a all --directions all
spriteforge generate animation heroi --custom examples/wave.json
spriteforge generate sprite "baú de madeira"
spriteforge generate sprite "explosão" --kind vfx
spriteforge generate sprite "floresta" --kind background --width 320 --height 180
spriteforge generate tileset "grama sobre terra" --layout blob47
spriteforge generate sprite "cidade à noite com chuva" --kind background --style anime --width 960 --height 540
spriteforge generate sprite "explosão de gelo" --kind vfx --style anime --size 256
spriteforge generate sprite "plataforma de pedra" --style anime --width 384 --height 110
spriteforge generate tileset "grama" --style anime --view side --size 64    # para jogo de plataforma
spriteforge play ID_DO_ASSET                                   # arena de teste com teclado
spriteforge validate ID_DO_ASSET
spriteforge pack pasta/com/pngs --out atlas.png
spriteforge serve --open
spriteforge benchmark --identities 5
```

Trocar um equipamento em uma folha que já existe:

```bash
spriteforge character equip heroi --weapon axe
spriteforge regenerate ID_DO_ASSET --frames all --layer weapon
```

`regenerate` também aceita `--frames walk_S_03`, `--bbox x0,y0,x1,y1` e `--mask mascara.png`. Fora da
região escolhida, os pixels são copiados sem mudança. O resultado é um asset novo; o antigo fica guardado.

Num lutador anime, `regenerate --frames nome1,nome2` troca cada quadro ruim pelo desenho bom mais próximo
do mesmo golpe, sem mudar o tempo nem os efeitos. O programa aponta sozinho os quadros com pedaço solto,
mancha de cor ou salto de tamanho (`validation/defects.py`), e a Oficina tem o botão que troca todos. Essas
medidas não julgam se um rosto ou uma mão ficou bonito: isso ainda precisa de uma pessoa.

## Modelos neurais

```bash
python -m pip install -e ".[ml]"
spriteforge models list
spriteforge models download sdxl      # vários gigabytes
spriteforge generate animation heroi --backend sdxl
```

No Windows, instale antes o PyTorch com CUDA seguindo <https://pytorch.org/get-started/locally/>; a versão
padrão do PyPI para Windows usa só o processador. Nada é baixado sem o comando `models download`.

| Backend | Meta de VRAM | Licença |
|---|---|---|
| `anime` | 12 GB | CreativeML Open RAIL++-M |
| `sd15` | 4 GB | CreativeML Open RAIL-M |
| `sdxl` | 8 GB | CreativeML Open RAIL++-M |
| `flux` | 24 GB | Apache-2.0 |
| `qwen` | 40 GB | Apache-2.0 |

Os valores de VRAM são metas de projeto, não medições. Fluxo recomendado: gere um `--sheet`, aprove com
`spriteforge character approve ID` e só depois gere as animações; assim o modelo usa o sheet como
referência. Licenças: [`THIRD_PARTY_MODELS.md`](THIRD_PARTY_MODELS.md).

## API

Com `spriteforge serve` rodando, a documentação interativa fica em <http://127.0.0.1:8000/docs>.

```bash
API=http://127.0.0.1:8000/v1
curl -X POST $API/characters -H "Content-Type: application/json" -d '{"id": "heroi"}'
curl -X POST $API/characters/heroi/sources -F file=@card.png
curl -X POST $API/characters/heroi/analyze                     # responde com uma tarefa
curl $API/jobs/ID_DA_TAREFA
curl -X POST $API/characters/heroi/approve-spec -H "Content-Type: application/json" -d '{}'
curl -X POST $API/characters/heroi/animations -H "Content-Type: application/json" -d '{"mode": "PRODUCTION"}'
curl -X POST $API/characters/heroi/compile
curl -o heroi.zip $API/characters/heroi/export/generic
```

O progresso ao vivo sai em `/v1/events` (server-sent events), as métricas em `/v1/metrics` e os contratos em
`/v1/contracts`. As rotas antigas de `/api/v1` continuam funcionando.

Para um editor ou um script em Python há um cliente pronto, em um arquivo só e sem dependências
(`src/spriteforge/client.py`, pode ser copiado para outro projeto):

```python
from spriteforge.client import SpriteForgeClient

forge = SpriteForgeClient()
pasta = forge.make("lutadora de fogo com espada", "assets/lutadora", adapter="generic",
                   on_progress=lambda tarefa: print(tarefa["progress"], tarefa["message"]))
```

`make` faz tudo de uma vez e aprova a ficha sozinho. `create`, `send_card`, `edit`, `approve`, `animate`,
`wait`, `cancel`, `replace_frames`, `compile` e `download` fazem um passo de cada vez. Uma engine em outra
linguagem usa as mesmas rotas HTTP acima.

A API não tem senha e atende só o próprio computador. Não a exponha na internet.

## Arquivos gerados

Cada asset é uma pasta em `spriteforge_data/artifacts/`:

| Arquivo | Conteúdo |
|---|---|
| `NOME.png`, `NOME.json` | folha e atlas: posição, pivô, duração, animação, direção e âncoras (mãos, cabeça, ponta da arma) |
| `frames/` | um PNG por quadro |
| `preview_*.gif` | prévia animada |
| `NOME.tscn`, `NOME_frames.tres`, `NOME_tileset.tres` | [Godot 4](examples/godot/README.md) |
| `NOME.unity.json` | [Unity 6](examples/unity/README.md) |
| `metadata.json` | modelo, licença, semente, paleta, versões, métricas e avisos |

## Aprendizado local

Abra **Aprendizado** no estúdio e escolha **Iniciar treino**. A rede pequena roda na CPU e usa
exemplos desenhados pela Eden para reconhecer humanoides, slimes, fantasmas, morcegos e quadrúpedes.
Você pode testar uma imagem, conferir os acertos de cada classe, restaurar o modelo anterior e ativar
o treino automático. A sugestão de corpo aparece na revisão do Card. O gerador de imagens continua
independente. Veja [como treinar, avaliar e recuperar o modelo](docs/aprendizado-local.md).

## Validação

Toda geração é medida: paleta, transparência, pivô, silhueta, tremor da caixa e dos pés, bordas, fechamento
do ciclo, semelhança com a referência e emendas dos tiles. Paleta, alpha e pivô reprovam por regra. As
outras métricas só informam até você calibrar com dados seus:

```bash
spriteforge benchmark --calibrate
```

## Limites conhecidos

- O Card é lido por OCR. Uma rede local opcional sugere o corpo em desenhos isolados.
  A paleta e as estimativas de pele, cabelo e roupa usam regras de cor em volta do rosto.
  Em 150 desenhos do próprio programa, com cores
  sorteadas, ele acertou 95% das peles, 84% dos cabelos e 91% das roupas; com foto ou desenho de outro estilo
  ainda não foi medido. Corte de cabelo, modelo da roupa e criaturas você completa na revisão.
- A pesquisa na web lê a Wikipedia e o Wikidata por regras de palavras, sem modelo de linguagem: confira cada item antes de usar. Os testes automáticos usam respostas de exemplo.
- Dano, tempos e áreas de fábrica são um ponto de partida, não um jogo balanceado.
- O projeto é experimental. Consistência perfeita não é garantida, principalmente com modelos neurais.
- O `sd15` foi testado com os pesos reais, só no processador e com 6 passos. Ele manteve corpo e cores, mas
  a espada e o escudo mudaram de forma entre os quadros da caminhada. Para animações longas, o modo sem GPU
  é hoje o mais consistente. `sdxl` e `flux` só rodaram com pesos aleatórios minúsculos, e IP-Adapter e
  Qwen-Image não foram executados.
- Os lutadores anime saem virados para um lado só, e refazer um quadro usa outro
  desenho bom do mesmo golpe, não um novo.
  Eles foram testados em processador de servidor, não em GPU nem no Colab.
- Slime, fantasma, morcego e lobo não têm braços: eles reagem aos golpes, mas não dão socos e chutes.
- O importador da Unity e as imagens Docker ainda não foram executados.
- Não há treino de LoRA; arquivos `.safetensors` prontos podem ser listados em `lora_paths`.
- A mesma semente repete o resultado na mesma máquina e versão, não necessariamente em outra.

## Desenvolvimento

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m mypy
```

Código sob [Apache-2.0](LICENSE). Dados de treino: [`DATASET_POLICY.md`](DATASET_POLICY.md).
