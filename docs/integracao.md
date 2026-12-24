# Ligar uma engine ao SpriteForge

A engine conversa com o servidor local (`spriteforge serve`) por `/v1`, sem abrir o estúdio. Há dois SDKs, cada um
em um arquivo sem dependências: Python (`GET /v1/sdk/python`) e C++17 (`GET /v1/sdk/cpp`, ou
`src/spriteforge/sdk/spriteforge.hpp`). Nenhum depende de Unity, Godot ou Unreal.

## Do texto ao jogo

```cpp
#include "spriteforge.hpp"

spriteforge::Client forge;  // http://127.0.0.1:8000
auto done = forge.make("lutadora de fogo com espada", "lutadora", "meu-jogo", "adam",
    [](const spriteforge::Json& job) {
      std::printf("%3.0f%%\n", job["progress"].number() * 100);
      return true;  // false cancela
    });
```

```python
from spriteforge.client import SpriteForgeClient

forge = SpriteForgeClient()
forge.make("lutadora de fogo com espada", "meu-jogo", character_id="lutadora", adapter="adam",
           on_progress=lambda job: print(job["progress"]), should_cancel=lambda: False)
```

`make` aprova a ficha sem ninguém olhar. Para revisar antes, use os passos separados: `create`, `edit`,
`approve`, `animate`, `compile` e `sync`. As chamadas esperam a resposta, então um editor deve usá-las fora da
thread da tela. Um exemplo completo está em `examples/cpp/import_character.cpp`.

## O que a engine pode pedir

| Pedido | Rota | SDK |
|---|---|---|
| Acompanhar uma tarefa | `GET /v1/jobs/{id}`, ou ao vivo em `GET /v1/events` | `wait`, `job` |
| Cancelar | `POST /v1/jobs/{id}/cancel` | `cancel`, ou a função de progresso |
| Refazer alguns quadros | `POST /v1/characters/{id}/repair` | `repair` |
| Ver as versões do pacote | `GET /v1/characters/{id}/versions` | `versions` |
| Voltar a uma versão | `POST /v1/characters/{id}/versions/{n}/use` | `use_version` |
| Saber quais arquivos ter | `GET /v1/characters/{id}/export/{formato}/files` | `sync` |
| Baixar um arquivo | `GET /v1/characters/{id}/export/{formato}/files/{caminho}` | `sync` |
| Baixar tudo em `.zip` | `GET /v1/characters/{id}/export/{formato}` | `download` (Python) |

As três últimas aceitam `?version=N`.

**Cancelar.** Uma tarefa na fila para na hora. Uma tarefa em andamento para no próximo ponto de verificação.

**Cache.** Um pedido igual ao anterior responde com o mesmo asset, sem desenhar de novo. O cache vale para o mesmo
texto, as mesmas opções e a mesma instalação do programa; uma atualização o invalida. Use `reuse: false` para
desenhar de qualquer jeito.

**Versões.** Cada pacote com conteúdo diferente ganha um número, em `bundle_version` no `manifest.json`. Conteúdo
igual mantém o número. As 20 versões mais novas ficam guardadas. Depois de voltar a uma versão antiga, montar o
pacote de novo usa outra vez os sprites mais novos.

**Refazer quadros.** `animation` é o id no pacote e `frames` são as posições em `animation.json`. Sem `frames`, o
servidor refaz os que o próprio verificador marcou com defeito. O resto do pacote fica igual, byte por byte. Num
lutador anime pronto, o quadro ruim dá lugar ao desenho bom mais próximo do mesmo golpe.

## Importação automática

`sync` compara a pasta do jogo com o servidor e baixa só os arquivos diferentes. Uma nota em `.spriteforge/`
lembra o que foi importado, e os dois SDKs usam a mesma. Um arquivo que você editou à mão depois disso fica como
está e aparece em `edited`. As imagens são gravadas antes dos textos, e cada arquivo troca de uma vez.

Para importar cada mudança sozinho, com o servidor aberto:

```bash
spriteforge asset sync lutadora --out meu-jogo --engine adam --watch
```

Em Python, `follow` faz o mesmo. Em C++, chame `delivery_hash` de tempos em tempos e `sync` quando mudar.

## Pelo terminal

```bash
spriteforge asset versions lutadora
spriteforge asset repair lutadora -a light_punch --frames 0,3
spriteforge asset use lutadora 2
```

## Limites

- O servidor atende só o próprio computador, sem senha, e o SDK em C++ só fala HTTP comum.
- Uma tarefa por vez. As outras esperam na fila.
