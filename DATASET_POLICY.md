# Política de dados

Este projeto não inclui dados de treino. Se você treinar uma LoRA, cada arquivo precisa de uma linha em
`dataset_manifest.jsonl` com origem, autor, licença e SHA-256 (veja
`datasets/dataset_manifest.example.jsonl`).

`spriteforge dataset check caminho/dataset_manifest.jsonl` recusa um item quando:

- `review_status` não é `approved`;
- a licença não está na lista permitida (CC0-1.0, CC-BY-4.0, Apache-2.0, MIT, `commissioned`, `own-work`);
- uso comercial, derivados ou treino não são permitidos;
- falta a atribuição exigida pela CC-BY;
- o arquivo não existe ou o hash é diferente.

Não use imagens apenas "encontradas na internet". Assets do Liberated Pixel Cup são em boa parte
CC-BY-SA/GPL e por isso ficam fora da lista: o compartilhamento obrigatório pode alcançar o que você
derivar deles.
