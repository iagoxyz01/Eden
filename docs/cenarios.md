# Cenários, objetos, interface e efeitos anime

Peça com o estilo `anime` no estúdio (**Oficina > Objeto e cena** e **Oficina > Tiles**), no terminal ou na API.
Nada disto precisa de placa de vídeo.

Esta página lista só o que já está no programa.

## Cenários

O texto escolhe o lugar, a hora, o clima e o que fica no chão: "floresta ao amanhecer com névoa, barril e baú".

| Parte | O que ele entende |
|---|---|
| Lugar | floresta, cidade, deserto, neve, caverna, castelo, templo japonês, praia, vulcão, vila, cemitério, ruínas, fundo do mar, espaço |
| Hora | dia, amanhecer, entardecer, noite, nublado, sombrio. À noite, janelas e chamas ficam acesas |
| Clima | chuva, neve caindo, pétalas, folhas, brasas, vaga-lumes, névoa |
| Objetos | qualquer objeto da lista abaixo, em pé no chão e cada um com a sua cor: "carro azul e barril" |

Cada camada é um PNG que se repete na horizontal sem emenda, mais larga que a tela. A imagem `cena` mostra o
resultado montado. Outra `seed` muda a posição de tudo.

O JSON do atlas e o `metadata.json` trazem o campo `scene`, com o que a engine precisa para mover as camadas:

```json
{
  "place": "floresta", "hour": "noite", "ground_y": 432,
  "layers": [
    {"frame": "ceu", "parallax": 0.0, "repeat_x": true, "repeat_y": false, "scroll_px_per_second": [0.0, 0.0]},
    {"frame": "chuva", "parallax": 1.2, "repeat_x": true, "repeat_y": true, "scroll_px_per_second": [-189.0, 1296.0]}
  ]
}
```

- As camadas vêm na ordem em que são desenhadas, do fundo para a frente.
- `parallax` é a parte do movimento da câmera que a camada acompanha: 0 fica parada, 1 anda com o chão.
- `scroll_px_per_second` é o movimento próprio da camada, com x para a direita e y para baixo.
- `ground_y` é a altura em que os personagens pisam.

## Objetos, armas e veículos

A cor do texto troca a cor da parte principal: "carro azul", "poção verde", "casa roxa". Com a palavra **ícone**, o
objeto vem em uma moldura de inventário.

- **Objetos:** baú, barril, caixa, casa, torre, árvore, pinheiro, arbusto, cogumelo, pedra, fogueira, tocha, placa,
  bandeira, poção, moeda, gema, chave, coração, troféu, bomba, granada, canhão, espinhos, cone, asteroide, bola de
  futebol e de basquete.
- **Veículos:** carro, moto, caminhão, tanque, avião, barco, nave, disco voador, míssil.
- **Armas:** espada, katana, machado, martelo, adaga, tridente, lança, foice, clava, cajado, bastão, arco, escopeta,
  fuzil, pistola. São os mesmos desenhos que os lutadores seguram.
- **Armaduras e equipamentos:** armadura completa, peitoral, ombreira, manopla (ou luva), bota, elmo, escudo, cinto,
  coroa e anel. "Peitoral dourado" muda o metal; os enfeites continuam em ouro. São peças soltas, para loja,
  inventário ou cenário. Para vestir um lutador, peça a armadura no texto do personagem.

Os objetos têm um lado só. Para 4 ou 8 direções, o programa usa o modelo 3D desenhado por código.
Um objeto fora da lista também usa o desenho por código, com aviso.

## Interface

Em **Oficina > Objeto e cena > Interface**, com o estilo `anime`. A peça é desenhada no tamanho pedido, então a borda
fica nítida em qualquer largura.

| Peça | O que vem |
|---|---|
| Botão | `normal`, `foco`, `apertado`, `desligado`. O texto pode pedir um sinal: jogar, pausa, fechar, confirmar, mais, menos, voltar, próximo, início, configurações, estrela, coração |
| Barra | `vazia`, `p25`, `p50`, `p75`, `cheia` e `preenchimento`, só a cor, para a engine cortar na medida exata. Vida, mana, energia e XP têm cor e sinal próprios |
| Painel, caixa de diálogo | a moldura vazia; a de diálogo tem a placa do nome |
| Moldura de inventário | `normal` e `escolhido` |
| Cursor | a seta |
| Ícone | qualquer objeto das listas acima: "ícone de elmo azul" |

A barra tem no máximo um quinto da largura em altura. O programa não escreve texto nas peças: a engine escreve por cima.
Outros elementos usam o desenho antigo, com aviso.

## Plataformas e tiles

"Plataforma de grama" devolve a plataforma inteira e três partes: `esquerda`, `meio` e `direita`. O meio se repete
para qualquer comprimento. Materiais: grama, areia, neve, madeira, pedra, rocha e rua.

Um tileset com a vista **de lado** traz 47 peças com a superfície pintada onde não há nada em cima. Existe para
grama, terra, areia, neve, madeira, pedra, tijolo e lava. A vista **de cima** continua com o desenho por código.

## Efeitos

Explosão, clarão de tiro, laser, tornado, portal, barreira, estacas de gelo e de pedra, respingo, projétil, aura,
bloqueio, poeira, fumaça, raio, corte, cura, subir de nível, brilho, impacto, fogo e círculo mágico. Um elemento ou
uma cor muda os tons: "explosão de gelo", "portal verde". Os efeitos em ciclo voltam ao primeiro quadro sem salto.

## De onde vêm as peças

As peças em `src/spriteforge/data/scenery` foram feitas para este projeto. Os cenários, a casa, as árvores e o
arbusto foram pintados com o Animagine XL 4.0 e o LoRA SDXL-Lightning, sobre guias desenhados por código. A rua, os
veículos e os outros objetos foram desenhados por código, com o traço das armas dos lutadores, porque a pintura
desses saía com restos e formas quebradas. A interface é desenhada na hora, sem imagens guardadas. Nenhuma imagem de jogo existente foi usada. Os pesos não estão no
repositório. Um lugar novo precisa de até três peças (`NOME_far`, `NOME_mid` e um chão), uma entrada no `index.json` e
uma linha em `PLACES`, em `scenery/scene.py`.
