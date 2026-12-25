# Eden — ciclo de evolução e qualidade

Responsável pelo ciclo de 24/12/2026: ChatGPT (OpenAI), a pedido de Iago, continuando
o trabalho de Claude. Escopo exclusivo: Eden/SpriteForge. **Não modificar Adam,
seus adaptadores, SDK ou contratos de integração neste ciclo.** A integração futura
depende de pacotes estáveis, não de alterações na engine.

## Prioridades

| Prioridade | Frente | Critério de aceite |
| --- | --- | --- |
| P0 | Integridade de identidade | Não misturar desenhos de personagens, aparências, resoluções, estilos ou modelos incompatíveis. Preservar animações ainda compatíveis. |
| P0 | Fila/cache e recuperação de falhas | Um cache incompleto não pode impedir a geração; jobs cancelados ou interrompidos devem ter estado verificável. |
| P0 | Validação do pacote | Laboratório não deve abrir um pacote inválido como se estivesse aprovado; regressões automatizadas. |
| P1 | Variedade de jogos e direções | Testar plataforma, RPG/top-down, luta, shooter, isométrico e outros gêneros efetivamente suportados. Conferir direções, pivôs e alinhamento. |
| P1 | Card para sprite | Evidências separadas de palpites; confirmar silhueta, roupa, cabelo, acessórios, visão e habilidades antes de gerar. |
| P1 | Métricas visuais | Medir estabilidade de proporções/paleta, clipping, transparência, movimento e continuidade; não confundir aprovação estrutural com qualidade artística. |
| P2 | Referências e modelos | Preparar dataset próprio/licenciado, protocolos de benchmark e comparação com GPU; não afirmar que houve treinamento sem execução e métricas. |
| P2 | Laboratório | Preview, controle por frame, comparação, histórico, exportação e diagnóstico real de erros; manter acessibilidade e responsividade. |

## Rodada 1 — integridade do pacote

- A receita de renderização considera o backend resolvido e sua versão.
- Seleção de sprites usa o snapshot da identidade renderizada, a receita e as dimensões;
  um take pintado é indivisível para não misturar silhuetas e roupas.
- Uma ficha alterada requer sprites atuais; a imagem antiga permanece no histórico.
- O laboratório diferencia HTTP bem-sucedido de pacote validado e mostra o card
  reconhecido pelo tipo `character_card`.
- Regressões: troca de backend, resolução, aprovação de referência, alteração de
  ficha e atualização parcial de animações.

## Rodada 2 — confiabilidade de cache e fila

- A chave do cache considera o backend/modelo/revisão efetivos, inclusive no modo automático.
- Cache com frame, efeito, atlas ou snapshot ausente/vazio é tratado como um miss.
  Não é uma verificação criptográfica de todos os pixels; ela permanece uma prioridade.
- O cache de lutadores preserva a sequência de versões ao voltar a um take anterior.
- Escritas JSON e de cache passam a usar substituição por arquivo temporário no mesmo
  diretório; registros de jobs truncados ficam preservados e não impedem a recuperação.
- Cancelamento ou timeout recebido na etapa final deixa de ser marcado como sucesso
  apenas porque a operação terminou; arquivos já escritos podem continuar no histórico.
- Regressões: cache com frame removido, recuperação de JSON truncado e cancelamento tardio.

## Rodada 3 — produção para diferentes gêneros

- Atualização incremental por par animação/direção: um novo norte não apaga o sul.
- O compilador e o reparo usam o mesmo conjunto global de direções na composição
  dos identificadores, evitando colisões entre sprites produzidos separadamente.
- Refazer uma animação pela API mantém o backend da ficha de renderização.
- A etapa Gerar começa no modo multigênero; o modo anime pintado é claramente
  reservado a lutadores completos. Combinações não suportadas retornam erro
  explícito em vez de gerar outro gênero ou ignorar movimentos solicitados.
- Regressões: atualização em direções parciais, reparo, rejeição de modo incompatível
  e fluxo de card/pacote inválido no smoke test de navegador.
- Smoke de todos os gêneros cadastrados: gerar um sprite procedural original e
  conferir se os PNGs têm as dimensões declaradas e pixels visíveis.

## Rodada 4 — aprovação de referências e integridade do snapshot

- Uma model sheet de uma receita anterior não pode ser aprovada como referência
  do personagem atual; a ficha e a imagem antiga continuam no histórico.
- O cache confere a identidade e o hash do snapshot de personagens, evitando reutilizar
  um arquivo alterado ou pertencente a outra tarefa.
- Regra de regressão: aprovação de sheet antigo e cache com snapshot inconsistente.

Ainda falta congelar a receita de cada job na submissão, evitando que mudanças
concorrentes de configuração entre a fila e a execução afetem pedidos pendentes.

## Rodada 5 — cards com múltiplas páginas

- PDFs mistos mantêm o texto extraível e tentam OCR nas páginas que não têm
  texto extraível, na ordem original. Quando não há OCR, a revisão informa quais
  páginas ficaram sem leitura.
- Se o personagem está numa página posterior, a miniatura é escolhida pela
  evidência visual disponível; o resultado continua sendo uma hipótese de cor,
  e a página é indicada na evidência.
- Limitação: não é um modelo de visão semântica; uma mesma página que mescla
  texto extraível com palavras impressas na imagem ainda pode precisar de revisão.
- Regressões: PDF misto com/sem OCR e retrato encontrado depois da capa.
- Smoke local adicional: PDF real de três páginas (texto, imagem, texto),
  com leitor OCR simulado, confirmou a ordem e aviso para a página sem OCR.

## Rodada 6 — fila de geração e prévia leve (25/12/2026)

Intervenção do ChatGPT na Eden e no Sprite Lab. A branch anterior já recuperava
os últimos desenhos para compilação. Agora a configuração de uma geração na fila
só entra em uso quando o trabalho termina com sucesso.

- A fila guarda a configuração de cada pedido para que dois tamanhos não se misturem.
  Os arquivos novos ficam em uma pasta temporária até a última verificação de
  cancelamento. O plano privado sobrevive a falha e nova tentativa, sem ir para a API.
- Uma ficha desbloqueada ou com outra revisão exige um novo pedido. O teste de
  gravação simula falta de espaço e verifica a versão anterior após a falha.
- Em **Oficina → Personagem**, escolha um gênero com personagem e um motor geral.
  **Prévia leve · CPU** usa desenho procedural, a primeira animação marcada,
  uma direção, até 64 px e nenhum extra. A seed fica no formulário. Alterar motor
  ou resolução pode mudar os pixels. Para Kit ou Anime de luta, use a geração completa.
- A galeria pede apenas os dados de identificação, o resultado da validação
  e o caminho da miniatura. Um lote atualiza a galeria uma vez ao terminar.
  A resposta padrão de `GET /v1/assets` continua com arquivos e avisos.

### Como conferir

Rodar `python -m pytest -q tests/test_render_queue.py tests/test_eden_genres.py`
e `python -m pytest -q tests/test_integration.py::test_a_job_is_cancelled_from_the_program_that_asked`.
Com Playwright e Chromium instalados, rodar `python tests/ui/sprite_lab_smoke.py`.
A interface usa respostas de teste. A fila e o compilador usam sprites procedurais reais.

A proteção cobre geração na fila local de um processo, inclusive a reutilização
do cache. Não oferece uma transação entre processos ou recuperação automática
de queda de energia durante a publicação. O reparo e a compilação mantêm seus
fluxos próprios. Próximos passos incluem medir RAM no Windows com acervos reais
e testar a recuperação de uma interrupção forçada durante a publicação.

### Arquivos desta rodada

- Em `src/spriteforge/`, `engine.py`, `production.py`, `jobs/queue.py`, `jobs/worker.py`,
  `storage/artifacts.py`, `storage/results.py` e `storage/staging.py`.
- Em `src/spriteforge/api/`, `v1/routes_characters.py`, `v1/routes_jobs.py`,
  `v1/routes_generate.py`, `static/index.html`, `static/studio.js` e `static/workshop.css`.
- `tests/test_render_queue.py`, `tests/ui/sprite_lab_smoke.py`,
  `.github/workflows/eden-quick-regression.yml` e `docs/eden-roadmap.md`.

## Como trabalhar

O workflow **Eden quick regression** executa os testes focados e smoke dos gêneros
com limite de tempo, em paralelo com o CI completo.

Cada alteração deve ter teste reproduzível. Executar testes unitários, lint, análise
de tipos, CI completa e verificação visual do laboratório quando aplicável; corrigir
regressões antes de avançar. Registrar as decisões e limitações. Não apagar assets
para mascarar falhas. Trabalhar em branch/PR, sem merge automático.

Os motores procedural e kit não são modelos neurais treinados. Medidas de consistência
e qualidade visual no backend neural exigem execução com pesos e hardware adequados.
Um ciclo de desenvolvimento é finito: sempre parar em um estado revisável, deixando
as próximas prioridades documentadas.
