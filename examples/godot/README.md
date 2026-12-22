# Usar no Godot 4

Cada asset já sai com arquivos nativos do Godot. Nenhum plugin é necessário.

1. Baixe o `.zip` no estúdio, ou abra a pasta em `spriteforge_data/artifacts/`.
2. Copie a pasta inteira para dentro do projeto do Godot. Os caminhos são relativos.
3. Arraste `NOME.tscn` para a cena. É um `AnimatedSprite2D` com a origem nos pés do personagem.

| Arquivo | O que é |
|---|---|
| `NOME.tscn` | cena pronta, com pivô e filtro de pixel art |
| `NOME_frames.tres` | `SpriteFrames` com todas as animações e durações |
| `NOME_tileset.tres` | `TileSet` com terrenos configurados (só em tilesets) |
| `NOME.json` | atlas genérico com pivôs e âncoras |

As animações se chamam `walk_S`, `walk_E` e assim por diante. `player.gd` mostra um personagem que anda
em quatro direções: coloque a cena como filha de um `CharacterBody2D`, com o nome `Sprite`, e anexe o
script ao corpo.

No tileset, escolha a aba *Terrains* do `TileMapLayer` e pinte: o Godot encaixa as bordas sozinho.

Conferido no Godot 4.4.1: importação das texturas, `SpriteFrames`, cena e `TileSet`.
