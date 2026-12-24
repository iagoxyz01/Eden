# Forja no navegador (computador e celular)

A página em `mobile/` cria personagens no navegador, sem PC e sem servidor. Ela roda o mesmo código de
`src/spriteforge` com o [Pyodide](https://pyodide.org) (Python em WebAssembly, licença MPL 2.0), dentro de um
Web Worker. A ponte é `src/spriteforge/browser.py`.

## Montar

1. Baixe e abra `pyodide-0.28.3.tar.bz2` em https://github.com/pyodide/pyodide/releases/tag/0.28.3
2. `python scripts/build_mobile.py PASTA_DO_PYODIDE PASTA_DE_SAIDA`
3. Sirva a pasta de saída com qualquer servidor de arquivos, por exemplo `python -m http.server`.

As opções do montador ficam em `mobile/options.json`. A montagem pede ao próprio gerador a figura de cada opção.
Um corpo novo em `data/fighter_kit/` precisa entrar nessa lista (`tests/test_browser.py` avisa se faltar) e ter
em `not` as peças que ainda não aparecem nele.

## A página

- `forge.js`: montador, texto livre e ideias. As escolhas viram o texto que o gerador lê.
- `stage.js`: palco com cenários, zoom, quadros vizinhos, áreas de golpe e a linha do tempo por fase.
- `app.js`: fila de golpes, galeria (guardada no aparelho) e downloads (PNG, JSON e ZIP).
- `worker.js` e `zip.js`: o gerador em Python e o empacotador.

## Como funciona

- `SpriteForge.fighter_take(pedido, only=[...])` desenha só os golpes pedidos. `before` reaproveita as poses
  já pintadas do mesmo personagem.
- Os desenhos de um corpo só são baixados quando um personagem precisa dele.
- Os arquivos vão como texto, imagem e WebAssembly, porque a página privada do Claude não serve ZIP.

## Limites

- Só o motor `kit`. O motor neural `anime` não cabe em um celular.
- Cada golpe levou de 5 a 12 segundos em um Chromium de computador. Não foi medido em um celular real.
- A galeria guarda o texto e uma miniatura. Ao abrir de novo, os golpes são desenhados outra vez, iguais.
