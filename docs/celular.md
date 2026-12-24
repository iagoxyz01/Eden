# Página do celular

A página em `mobile/` cria personagens no navegador, sem PC e sem servidor. Ela roda o mesmo código de
`src/spriteforge` com o [Pyodide](https://pyodide.org) (Python em WebAssembly, licença MPL 2.0), dentro de um
Web Worker. A ponte é `src/spriteforge/browser.py`.

## Montar

1. Baixe e abra `pyodide-0.28.3.tar.bz2` em https://github.com/pyodide/pyodide/releases/tag/0.28.3
2. `python scripts/build_mobile.py PASTA_DO_PYODIDE PASTA_DE_SAIDA`
3. Sirva a pasta de saída com qualquer servidor de arquivos, por exemplo `python -m http.server`.

Um corpo novo em `data/fighter_kit/` entra sozinho na próxima montagem. A lista de corpos escrita no fim de
`mobile/index.html` é mudada à mão.

## Como funciona

- `SpriteForge.fighter_take(pedido, only=[...])` desenha só os golpes pedidos. `before` reaproveita as poses
  já pintadas do mesmo personagem.
- Os desenhos de um corpo só são baixados quando um personagem precisa dele.
- Os arquivos vão como texto, imagem e WebAssembly, porque a página privada do Claude não serve ZIP.

## Limites

- Só o motor `kit`. O motor neural `anime` não cabe em um celular.
- Cada golpe levou de 5 a 12 segundos em um Chromium de computador. Não foi medido em um celular real.
- Os golpes ficam na memória da página: ao fechar, é preciso criar de novo. O estúdio guarda tudo no disco.
