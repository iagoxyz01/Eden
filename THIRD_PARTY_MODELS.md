# Modelos de terceiros

O repositório não contém pesos. Eles só são baixados quando você roda `spriteforge models download`.
A lista usada pelo programa é `MODEL_LICENSES.json`; esta página resume o que ela diz.

| Backend | Modelo | Licença | No modo estrito |
|---|---|---|---|
| `procedural` | nenhum, desenho por código | Apache-2.0 | permitido |
| `sdxl` | SDXL Base 1.0 | CreativeML Open RAIL++-M | permitido, com restrições de uso |
| `kit` | 52 poses pintadas por este projeto com o Animagine XL 4.0 | CreativeML Open RAIL++-M | permitido, com restrições de uso |
| `anime` | Animagine XL 4.0, com SDXL-Lightning | CreativeML Open RAIL++-M | permitido, com restrições de uso |
| `anime` | sdxl-vae-fp16-fix | MIT | permitido |
| `sd15` | Stable Diffusion 1.5 | CreativeML Open RAIL-M | permitido, com restrições de uso |
| `flux` | FLUX.1 Schnell | Apache-2.0 | permitido; a página pede aceite antes do download |
| `flux` | FLUX.1 Dev | não comercial | **recusado** |
| `qwen` | Qwen-Image | Apache-2.0 | permitido |
| `qwen` | Qwen-Image-2.1 | Qwen Research License | **recusado** |

O modo estrito (`SPRITEFORGE_STRICT_LICENSE=true`) é o padrão. Um modelo que não está no registro
também é recusado. O adaptador AnimateDiff está marcado como `unverified` até alguém conferir a página
dele. LoRAs têm licença própria: confira cada uma antes de usar.

As licenças foram registradas em dezembro de 2026 e podem mudar. Releia a página do modelo antes de
publicar um jogo. Isto não é aconselhamento jurídico.
