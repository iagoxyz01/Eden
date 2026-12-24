# Arquitetura

O SpriteForge é um serviço que transforma um Card ou um texto em um pacote de personagem que uma engine
consegue jogar. O estúdio é só um dos clientes: tudo o que ele faz passa pela API `/v1`, e o terminal usa o
mesmo código.

```
Card (PNG, JPG, WEBP, PDF, JSON, texto)
  -> leitura do texto (OCR) -> rascunho da ficha -> revisão de uma pessoa -> identidade aprovada
  -> model sheet -> animações -> compilador -> pacote neutro -> adaptador da engine
```

## Camadas

| Camada | Pasta | Responsabilidade |
|---|---|---|
| Contratos | `contracts/` | Modelos com versão e JSON Schema. Outra versão principal é recusada com mensagem clara. |
| Inteligência do personagem | `intelligence/` | Ler o Card, montar a ficha, guardar revisões, pesquisar na web, travar o que foi aprovado. |
| Como o lutador luta | `fighter/talents.py`, `fighter/elements.py` | Lê elemento, estilo e golpes do Card; pinta fogo, gelo, raio e outros por cima de uma máscara. |
| IA e desenho | `backends/`, `render/`, `fighter/` | Motores de imagem atrás de uma interface: por código, SD 1.5, SDXL, FLUX, Qwen e anime. |
| Compilador | `compiler/` | Atlas, tempos em quadros de jogo, áreas, eventos, estados, licenças, hashes e conferência. |
| Adaptadores | `adapters/` | Traduzem o pacote para Godot, Unity, Adam ou outra engine. Nunca mudam o conteúdo. |
| Produção | `production.py` | O caminho completo, usado pela API, pela fila e pelo terminal. |
| Versões | `compiler/versions.py` | Guarda as 20 últimas versões do pacote, sem repetir arquivos iguais. |
| SDK | `client.py`, `sdk/spriteforge.hpp` | Python e C++17, cada um em um arquivo sem dependências. Veja [integracao.md](integracao.md). |
| Fila | `jobs/` | Prioridade, limite de tempo, cancelar, tentar de novo e eventos ao vivo. |
| Armazenamento | `storage/` | Pastas do projeto, cache por conteúdo e lixeira. |
| Entradas | `api/`, `cli.py`, `cli_production.py` | HTTP, terminal e estúdio. |

## O pacote

```
manifest.json            lista de arquivos, hashes, receita e dependências de cada parte
character.json           a ficha aprovada, com a origem de cada atributo
state_machine.json       estados e as entradas que levam de um para outro
animations/<nome>/       animation.json, atlas.json, atlas.png
vfx/<nome>/              efeitos separados do corpo, criados por eventos
physics/                 hitboxes.json e hurtboxes.json
references/, thumbnails/ model sheet e retrato
license.json             código, pesos, dados de treino e arte, cada um com a sua licença
```

O tempo é contado em quadros de 60 por segundo. As posições são em pixels a partir do ponto de apoio dos
pés, com x para a frente e y para baixo. Um golpe traz preparo, ativo, recuperação, dano, pausa no impacto e
janela de cancelamento. Os números de fábrica são um ponto de partida para o designer, não um jogo balanceado.

Compilar de novo só regrava o que mudou. O `manifest.json` diz de que partes da ficha cada arquivo depende,
e `spriteforge asset pending ID` mostra o que uma mudança invalida e o que pode ficar.

## Modos

| Modo | O que faz |
|---|---|
| `PRODUCTION` | Desenha sobre um esqueleto, com corpo e tamanho iguais em todos os quadros. |
| `FAST` | O mesmo caminho com menos passos nos motores neurais. Sem motor neural, o resultado é igual ao de produção. |
| `CONSISTENT` | Lutador anime. Com o motor `anime`, pinta cada pose ao lado de uma referência. Sem ele, usa o motor `kit`: 58 poses já pintadas por corpo, mais 18 novas (corrida, queda longa, boxe, muay thai, agarrão) nos corpos que já as têm, nas cores da ficha. Partes de corpos diferentes e armas são montadas sobre o mesmo esqueleto (`hybrid.py`, `gear.py`). |

## Novo adaptador

Crie uma classe em `adapters/` com `name`, `title`, `verified` e `export(bundle) -> dict[str, bytes]` e
registre em `ADAPTERS`. Ela aparece sozinha na API, no terminal e no estúdio. `adapters/testbed.py` é uma
engine mínima que joga o pacote e serve de referência de comportamento.

## Auditoria e migração

Partida: o projeto já tinha geração por esqueleto, folha com metadados, fila simples, exportação Godot e um
estúdio de uma página. Faltavam ficha com origem dos dados, contratos com versão, dados de combate e um
pacote independente de engine. A mudança foi por adição:

1. Contratos e ficha novos ao lado dos antigos. Um personagem criado só com texto ganha uma ficha derivada.
2. Efeitos separados do corpo nos quadros. A folha antiga continua sendo gerada.
3. Compilador e adaptadores leem os assets existentes, sem converter pastas.
4. Fila com o mesmo formato de arquivo mais campos novos. Tarefas antigas continuam legíveis.
5. API pública em `/v1`. As rotas de `/api/v1` continuam funcionando.
6. Estúdio novo sobre `/v1`. O antigo virou a tela **Oficina**.

## Ainda não existe

- Leitura do Card por um modelo que entende imagens. Hoje o texto é lido por OCR e as cores vêm da imagem;
  um Card só com desenho, sem texto, precisa que você preencha a ficha.
- Vários trabalhadores ou várias máquinas. A fila roda uma tarefa por vez neste computador.
- Senha e usuários. A API atende só o próprio computador.
