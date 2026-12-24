# Dependências

As versões são as usadas nos testes. As mínimas aceitas estão em `pyproject.toml`.

## Sempre instaladas

| Pacote | Versão | Licença | Para quê |
|---|---|---|---|
| [pydantic](https://github.com/pydantic/pydantic) | 2.14.4 | MIT | contratos, validação e JSON Schema |
| [fastapi](https://github.com/fastapi/fastapi) | 0.168.4 | MIT | API e documentação OpenAPI |
| [uvicorn](https://github.com/Kludex/uvicorn) | 0.58.0 | BSD-3-Clause | servidor local |
| [python-multipart](https://github.com/Kludex/python-multipart) | 0.0.37 | Apache-2.0 | envio de arquivos |
| [typer](https://github.com/fastapi/typer) | 0.29.5 | MIT | terminal |
| [numpy](https://github.com/numpy/numpy) | 2.5.5 | BSD-3-Clause e outras permissivas | pixels |
| [pillow](https://github.com/python-pillow/Pillow) | 13.0.0 | MIT-CMU | ler e gravar imagens |
| [pyodide](https://github.com/pyodide/pyodide) | 0.28.3 | MPL-2.0 | só na página do celular: Python no navegador (não vem no repositório) |

## Leitura de Card: `pip install -e ".[cards]"`

| Pacote | Versão | Licença | Por que este |
|---|---|---|---|
| [rapidocr](https://github.com/RapidAI/RapidOCR) | 3.10.1 | Apache-2.0 | lê português no processador, sem PyTorch e sem serviço pago; os modelos vêm no pacote |
| [onnxruntime](https://github.com/microsoft/onnxruntime) | 1.32.0 | MIT | executa os modelos do rapidocr |
| [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) | 5.16.0 | BSD-3-Clause ou Apache-2.0 | abre PDF; o PyMuPDF foi descartado por ser AGPL |

Sem este extra, Cards em JSON e texto continuam funcionando.

## Modelos neurais: `pip install -e ".[ml]"`

PyTorch, diffusers, transformers, accelerate, peft, safetensors, scipy e sentencepiece. Os pesos têm licença
própria e só são baixados com `spriteforge models download`. Veja
[`THIRD_PARTY_MODELS.md`](../THIRD_PARTY_MODELS.md).

## Desenvolvimento: `pip install -e ".[dev]"`

Entre as ferramentas de teste está o [lupa](https://github.com/scoder/lupa) (MIT), que roda em Lua 5.4 o módulo
exportado para a Adam. O teste do SDK em C++ usa o `g++` ou o `clang++` da máquina e é pulado sem eles.

## Fontes do estúdio

Grenze Gotisch, Barlow e Barlow Condensed, sob SIL Open Font License 1.1. Os textos das licenças estão em
`src/spriteforge/api/static/fonts/`.

## Pesquisa na web

Usa a API pública da Wikipedia, sem chave e sem custo. O texto é CC BY-SA; o SpriteForge guarda só o trecho
citado, com o endereço da página.
