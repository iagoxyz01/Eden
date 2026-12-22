# Usar na Unity 6

1. Copie `Editor/SpriteForgeImporter.cs` para uma pasta `Editor` dentro de `Assets`.
2. Instale o pacote *2D Sprite* pelo Package Manager, se ele ainda não estiver no projeto.
3. Copie a pasta do asset (PNG e `NOME.unity.json`) para dentro de `Assets`.
4. Clique com o botão direito em `NOME.unity.json` e escolha **SpriteForge > Import Sprites**.

O importador recorta o PNG pela API atual (`ISpriteEditorDataProvider`), aplica os pivôs, liga o filtro
*Point* em pixel art e cria um `AnimationClip` para cada animação na pasta `Animations`.

O script foi escrito para a documentação da Unity 6, mas **ainda não foi executado dentro da Unity**.
Se aparecer um erro, abra uma issue com a mensagem do console.
