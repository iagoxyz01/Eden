# EDEN Sprite Lab

Handoff: ChatGPT/OpenAI — 24/12/2026, a pedido de Iago. Escopo: interface web local de EDEN.
**Adam permanece intocado.** Nenhum contrato de engine, adaptador ou modelo foi alterado.

## Abrir

Com a Eden instalada, execute `spriteforge serve --open` e acesse **Laboratório de sprites**
(`http://127.0.0.1:8000/#/oficina`). O painel também oferece "Abrir Sprite Lab".

## Roteiro de teste

1. Em Geração, escolha um gênero. Os gêneros, movimentos e motores vêm de `/v1/capabilities`.
2. Gere um personagem ou pacote; em Objeto e cena, escolha objeto, efeito, UI ou cenário; em Tiles,
   configure terreno, vista e encaixe. A seed pode ser informada para repetir o pedido.
3. Selecione um asset na biblioteca. Busque pelo nome ou filtre pela categoria.
4. Inspecione a animação: clipe/direção, quadro individual, reprodução em 0,25×–2×, fundo,
   tamanho real ou zoom, pivô, caixas e onion skin, conforme os metadados disponíveis.
   No canvas focado: espaço alterna reprodução; esquerda/direita navegam pelos quadros.
5. Inspecione efeitos sobre o corpo (quando disponíveis), camadas de cenário e repetição 3×3
   de tiles. A grade isométrica é uma referência visual, não converte a perspectiva do sprite.
6. Veja informações técnicas: motor efetivamente registrado, licença, dimensões, seed, avisos,
   métricas e quadros sinalizados. "Validação aprovada" significa aprovação pelas regras
   automatizadas do motor, **não** aprovação estética ou identidade visual garantida.
7. Baixe o PNG original do quadro (sem overlays de inspeção) ou o pacote ZIP. A opção de
   testar no teclado abre a arena existente para personagens animados.

## Limites de geração

O laboratório usa as rotas públicas existentes. O preset de luta permite os motores de lutador
Kit/Anime; os demais gêneros usam os modelos gerais disponíveis. Corrida, nave e quebra-cabeça
produzem pacotes de assets sem personagem; a arena não implementa um jogo completo desses gêneros.
O teste de tiles repetidos mostra a repetição do quadro selecionado, não simula todos os
encaixes de autotile. As ferramentas de comparação e combate compilado continuam na área de
Personagens. Nenhum peso neural foi treinado ou aprimorado nesta intervenção.

## Teste automatizado da interface (opcional)

`python -m pip install playwright`, `python -m playwright install chromium` e depois
`python tests/ui/sprite_lab_smoke.py`. O teste serve os arquivos estáticos em loopback,
intercepta as chamadas com fixtures locais e verifica os controles e o layout móvel. Não gera
sprites reais nem baixa modelos. Para usar um Chromium já instalado, defina `CHROMIUM_PATH`.

Na sessão de desenvolvimento, os arquivos JavaScript passaram pela verificação de sintaxe do
Node e os IDs/seletores foram conferidos; o teste de navegador ficou pendente porque o
executável Chromium não estava disponível. A CI do projeto continua responsável pelos testes
do backend.

A arena autônoma (HTML exportável) também ganhou identidade visual comum com o laboratório,
indicação da vista efetivamente testada e botões de pausa/avanço que acionam os controles
existentes. Os comandos de teclado e toque e as regras de simulação foram preservados.

O workflow separado **Sprite Lab UI** executa o smoke test de Chromium nas alterações de frontend;
não instala nem baixa os modelos da Eden.
