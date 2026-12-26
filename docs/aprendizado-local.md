# Aprendizado local da Eden

A rede aprende a reconhecer o tipo de corpo de um sprite para sugerir uma estrutura de animação
na revisão do Card. Ela trabalha na CPU. O desenho, as poses e as texturas continuam a cargo do
gerador escolhido. Este treino não altera o gerador de imagens nem ensina um novo estilo de arte.

## Testar no estúdio

1. Inicie a Eden e abra **Aprendizado** no menu lateral.
2. Escolha de uma a cinco rodadas e clique em **Iniciar treino**. Três é o padrão. Se nenhuma
   candidata passar, o painel continua sem modelo e mostra a razão. É possível tentar outra rodada.
3. Use **Testar uma imagem** com um PNG, WebP ou JPEG de corpo inteiro, com margem e fundo
   transparente ou uniforme. O quadrado exibe os 16 × 16 pixels que a rede recebeu.
   Uma resposta em branco significa que faltou evidência. A imagem de teste não vai para o acervo.
4. Para usar uma sugestão, deixe **Sugerir corpo** ligado, importe o desenho como Card e analise.
   Confira a dedução na revisão. Corrija se necessário antes de aprovar. Texto digitado, espécie,
   arquétipo ou tipo de corpo já definidos têm prioridade. Reanalisar um rascunho atualiza apenas
   a sugestão de corpo da rede. Aprovações e correções manuais são preservadas.
5. Para praticar sem clicar, marque **Treinar automaticamente**. A cada oito resultados com IDs
   distintos concluídos pela fila, a Eden inicia uma rodada. O contador fica na memória do servidor,
   zera ao iniciar treino ou desligar a opção e ignora resultados durante o treino. Os IDs servem
   só para contar. Cards, fotos, biblioteca e resultados do usuário ficam fora do conjunto.

A opção automática vem desligada. Uma sessão por vez evita treinos concorrentes. **Interromper**
mantém as rodadas concluídas. Desligue a opção automática para evitar uma próxima sessão.
**Restaurar** recupera a versão anterior disponível e desativa o treino automático. O histórico e
os exemplos continuam disponíveis. A primeira versão pode ser desativada em **Sugerir corpo**.

## Como a Eden aprende

O renderizador procedural fornece a resposta conhecida de cada exemplo. Variam tamanho, pose,
direção, câmera, proporções e semente. Há cinco classes de personagem e uma classe de objetos.
As silhuetas são centralizadas e normalizadas. O primeiro byte do SHA-256 da menor representação
entre a silhueta e seu reflexo reserva grupos separados. Os valores 0 a 63 servem para promoção,
64 a 95 ficam para auditoria e 96 a 255 para treino. Uma silhueta idêntica ou espelhada não troca
de grupo entre rodadas. Poses parecidas do mesmo gerador podem existir nos três grupos.

A memória retém até 80 exemplos por classe. A primeira rodada gera 36 por classe. Nas demais,
entram 16 novos por classe, mais 12 para cada classe abaixo de 17 acertos em 20 na última
candidata, ou para objetos quando houve falso positivo. Cada candidata começa com pesos novos
e reaprende com a memória recente e exemplos espelhados. A rede tem 256 entradas, 32 unidades
ocultas com tanh e seis saídas com softmax. São 60 épocas de AdaGrad em lotes de até 64 exemplos.
Ela recusa uma sugestão abaixo de 0,80 na saída ou acima de 0,085 de distância quadrática média
da referência mais próxima na classe. O valor da saída não é uma probabilidade calibrada.

Cada rodada avalia a candidata e a versão ativa nas mesmas 120 silhuetas reservadas. Para entrar,
a candidata deve acertar pelo menos 70 dos 100 personagens, acertar 10 ou mais por tipo, dar
no máximo duas respostas erradas e recusar todos os 20 objetos. Com uma versão ativa, também
precisa melhorar alguma métrica sem perder acertos em nenhuma classe nem aumentar os erros.
Empates preservam a versão ativa. A rejeição de uma candidata não descarta os exemplos da rodada.

Para substituir um modelo existente, quem passa pela primeira avaliação enfrenta mais 200 personagens
e 40 objetos da partição de validação. A segunda comparação exclui as 120 silhuetas da primeira e
seus reflexos. Ela exige pelo menos 70% de acertos no total e metade por classe, sem queda no total
de acertos nem aumento de erros ou de falsos positivos frente ao modelo em uso. Essa confirmação
leva mais tempo e só roda se a candidata puder substituir a rede atual. O painel mostra a pontuação
da primeira avaliação e inclui o resultado da confirmação no motivo da decisão. Os exemplos de
auditoria ficam fora das duas comparações.

## Medição e limites

Em seis rodadas locais, entraram as versões 1, 2 e 5. Uma auditoria separada usou as mesmas 300
silhuetas elegíveis para as três versões. Erros e abstenções abaixo contam apenas personagens.

| Rede | Acertos em 250 | Erros | Sem sugestão | Objetos classificados como personagem em 50 |
| --- | ---: | ---: | ---: | ---: |
| v1 | 187 | 4 | 59 | 2 |
| v2 | 207 | 2 | 41 | 1 |
| v5 | 209 | 4 | 37 | 0 |

A v5 acertou 40 humanoides, 44 slimes, 47 fantasmas, 34 morcegos e 44 quadrúpedes em 50 de cada.
A v2 cometeu menos erros em personagens nesse teste. A proteção contra regressão vale para a
validação de cada rodada, sem garantia de melhoria fora dela. São desenhos da própria Eden que
passaram pelo recorte. Fotos, arte externa, figuras cortadas ou com texto e fundos complexos
não têm taxa de acerto medida. Os resultados podem variar conforme o ambiente e o renderizador.

Com a Eden instalada, execute a auditoria em modo de leitura para avaliar a versão anterior e a
atual. Use o mesmo SPRITEFORGE_HOME do estúdio. Para comparar com a primeira rodada, registre
a saída antes de continuar o treino.

```sh
python -m spriteforge.learning.audit --per-class 50
python -m pytest -q tests/test_learning.py
```

## Dados locais e API

O arquivo `learning/silhouettes.json` fica dentro de `SPRITEFORGE_HOME` (padrão
`spriteforge_data`). Contém parâmetros em JSON, referências sintéticas, memória de treino,
preferências e as últimas 20 rodadas. A gravação usa substituição atômica. Para fazer backup,
feche o servidor e copie o arquivo. Se ele estiver ilegível, o treino fica bloqueado. Preserve o
original e restaure uma cópia válida com o servidor fechado. Use apenas um servidor por pasta.

| Rota em `/v1/learning` | Uso |
| --- | --- |
| GET na raiz | Histórico, versão ativa, progresso e opções |
| POST `/train` | `{"rounds": 3}` inicia em segundo plano |
| POST `/cancel` | Interrompe a rodada em curso |
| POST `/rollback` | Restaura a anterior e desliga a automação |
| POST `/options` | `{"enabled": true, "automatic": false}` controla sugestões e automação |
| POST `/inspect` | Envie um campo multipart `file` para testar em memória |

## Registro de colaboração

ChatGPT, 25/12/2026. Alterações restritas à Eden. Sem mudanças em Adam, SDKs ou adaptadores.
Os pesos, os exemplos e o histórico são locais e não entram no Git.

- `src/spriteforge/api/app.py`
- `src/spriteforge/api/static/forge.js`
- `src/spriteforge/api/static/index.html`
- `src/spriteforge/intelligence/canon.py`
- `tests/ui/sprite_lab_smoke.py`
- `.github/workflows/eden-quick-regression.yml`
- `README.md`
- `src/spriteforge/api/static/library.js`
- `src/spriteforge/jobs/queue.py`
- `src/spriteforge/learning/__init__.py`
- `src/spriteforge/learning/examples.py`
- `src/spriteforge/learning/vision.py`
- `src/spriteforge/learning/practice.py`
- `src/spriteforge/learning/lab.py`
- `src/spriteforge/learning/audit.py`
- `src/spriteforge/api/v1/routes_learning.py`
- `src/spriteforge/api/static/learning.css`
- `src/spriteforge/api/static/learning.js`
- `tests/test_learning.py`
- `docs/aprendizado-local.md`
