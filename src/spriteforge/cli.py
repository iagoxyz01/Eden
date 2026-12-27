"""Command line interface."""

from __future__ import annotations

import json
import logging
import platform
import sys
from pathlib import Path
from typing import Annotated, Any, cast

import typer

from spriteforge import __version__, cli_production
from spriteforge.animation.poses import BUILTIN, CORE, describe
from spriteforge.backends.base import BackendUnavailable
from spriteforge.backends.registry import choose_backend, download_models, list_backends
from spriteforge.battle import GENRE as TURNS
from spriteforge.casting import cast as cast_of
from spriteforge.config import Settings
from spriteforge.domain.animation_spec import AnimationSpec
from spriteforge.domain.base import canonical_json
from spriteforge.domain.genres import GENRES, find_genre
from spriteforge.domain.metadata import GenerationRequest, GenerationResult, ValidationReport
from spriteforge.domain.view_spec import Direction
from spriteforge.engine import SpriteForge
from spriteforge.fighter.books import PAINTED
from spriteforge.fighter.gear import GEAR
from spriteforge.fighter.heads import STYLES
from spriteforge.fighter.physique import PHYSIQUES
from spriteforge.hardware import detect
from spriteforge.level import LEVELS
from spriteforge.licenses import LicenseError
from spriteforge.observability import use_json_logs
from spriteforge.overworld.cast import games
from spriteforge.production import Production
from spriteforge.race import GENRE as RACE
from spriteforge.storage.artifacts import NotFound
from spriteforge.storage.images import png_bytes, read_image
from spriteforge.world import PLANS, draw_world, plan_world

app = typer.Typer(no_args_is_help=True, help="SpriteForge AI: sprites 2D consistentes.",
                  pretty_exceptions_enable=False)
models_app = typer.Typer(no_args_is_help=True, help="Modelos neurais opcionais.")
character_app = typer.Typer(no_args_is_help=True, help="Identidade dos personagens.")
generate_app = typer.Typer(no_args_is_help=True, help="Gerar imagens e animações.")
dataset_app = typer.Typer(no_args_is_help=True, help="Regras de licença dos dados de treino.")
app.add_typer(models_app, name="models")
app.add_typer(character_app, name="character")
app.add_typer(generate_app, name="generate")
app.add_typer(dataset_app, name="dataset")

_settings = Settings()
Size = Annotated[int, typer.Option(help="Lado da imagem em pixels.")]
Backend = Annotated[str, typer.Option(help="auto, procedural, anime, sdxl, sd15, flux, qwen ou mock.")]
Seed = Annotated[int | None, typer.Option(help="Semente; vazia = derivada do personagem.")]
Style = Annotated[str, typer.Option(help="pixel_art, flat, anime ou painted.")]
View = Annotated[str, typer.Option(help="topdown, side, isometric ou overhead.")]
Dirs = Annotated[str | None, typer.Option(help="Direções, ex.: S,E,N,W ou all.")]
Profile = Annotated[str, typer.Option(help="fast, balanced ou deterministic.")]


@app.callback()
def main(
    home: Annotated[Path | None, typer.Option(help="Pasta de trabalho.")] = None,
    strict_license: Annotated[bool | None, typer.Option(
        "--strict-license/--no-strict-license", help="Recusar modelos sem licença aprovada.",
    )] = None,
    verbose: Annotated[bool, typer.Option(help="Mostrar detalhes.")] = False,
) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    if home:
        _settings.home = home.expanduser().resolve()
    if strict_license is not None:
        _settings.strict_license_mode = strict_license


def _forge() -> SpriteForge:
    return SpriteForge(_settings)


def _directions(value: str | None) -> list[Direction] | None:
    if not value:
        return None
    if value.lower() == "all":
        return list(Direction)
    return [Direction(v.strip().upper()) for v in value.split(",")]


def _show(result: GenerationResult) -> None:
    meta = result.metadata
    typer.secho(f"OK  {result.asset_id}", fg="green")
    typer.echo(f"    pasta: {result.directory}")
    typer.echo(f"    quadros: {len(meta.frames)}  backend: {meta.backend}")
    if meta.validation:
        typer.echo(f"    validação: {'aprovada' if meta.validation.passed else 'REPROVADA'}")
    for warning in meta.warnings:
        typer.secho(f"    aviso: {warning}", fg="yellow")


def _run(request: GenerationRequest) -> None:
    _show(_forge().generate(request))


def _print_report(report: ValidationReport) -> None:
    for m in report.metrics:
        state = {True: "ok", False: "FALHOU", None: "info"}[m.passed]
        limit = "-" if m.threshold is None else f"{m.threshold:g}"
        typer.echo(f"{state:7} {m.name:30} {m.value:<10g} limite {limit:6} {m.detail}")


@app.command()
def doctor() -> None:
    """Mostrar o que funciona neste computador."""
    typer.echo(f"SpriteForge {__version__}  Python {sys.version.split()[0]}  "
               f"{platform.system()} {platform.machine()}")
    typer.echo(f"Pasta de trabalho: {_settings.home}")
    found = detect(_settings.home)
    typer.echo(f"Disco livre: {found['disk_free_gb']} GB, memória: {found['memory_gb'] or '?'} GB")
    for package in ("torch", "diffusers", "transformers", "accelerate"):
        try:
            module = __import__(package)
            typer.echo(f"{package}: {module.__version__}")
        except ImportError:
            typer.echo(f"{package}: não instalado (opcional)")
    typer.echo(f"GPU: {found['gpu']} ({found['vram_gb']} GB)" if found["gpu"] else "GPU CUDA: nenhuma")
    typer.echo(f"Perfil: {found['profile']}. {found['advice']}")
    typer.echo(f"Backend automático agora: {choose_backend(_settings)}")
    for row in list_backends(_settings):
        mark = "pronto " if row["ready"] else "ausente"
        typer.echo(f"  {mark} {row['name']:11} {row['license']:26} {row['status']}")


@models_app.command("list")
def models_list() -> None:
    """Listar backends, licenças e disponibilidade."""
    typer.echo(json.dumps(list_backends(_settings), indent=2, ensure_ascii=False))


@models_app.command("download")
def models_download(
    name: Annotated[str, typer.Argument(help="anime, sdxl, sd15, flux ou qwen.")],
    extras: Annotated[bool, typer.Option(help="Incluir ControlNet e IP-Adapter.")] = True,
) -> None:
    """Baixar os pesos de um modelo (vários gigabytes) para o cache do Hugging Face."""
    for path in download_models(name, _settings, extras):
        typer.echo(path)


@character_app.command("create")
def character_create(
    prompt: Annotated[str, typer.Argument(help="Descrição, em português ou inglês.")],
    ident: Annotated[str | None, typer.Option("--id", help="Identificador, ex.: heroi.")] = None,
    size: Size = 64, style: Style = "pixel_art", view: View = "topdown", directions: Dirs = None,
    seed: Seed = None, backend: Backend = "auto",
    mirror: Annotated[bool, typer.Option(help="Permitir espelhar direções.")] = False,
    overwrite: Annotated[bool, typer.Option(help="Substituir se já existir.")] = False,
    genre: Annotated[str | None, typer.Option(help="Tipo de jogo, ex.: luta.")] = None,
) -> None:
    """Criar e salvar a identidade de um personagem."""
    spec, warnings = _forge().create_character(
        prompt, character_id=ident, seed=seed, width=size, height=size,
        style=style, view=view, directions=_directions(directions),  # type: ignore[arg-type]
        backend=backend, allow_mirroring=mirror, overwrite=overwrite,
        genre=_genre(genre) if genre else None)
    typer.secho(f"OK  personagem {spec.id} (versão {spec.version})", fg="green")
    e = spec.equipment
    typer.echo(f"    corpo: {spec.appearance.rig}  arma: {e.weapon}  mão livre: {e.off_hand}  "
               f"cabeça: {e.headgear}  capa: {'sim' if e.cape else 'não'}")
    for warning in warnings:
        typer.secho(f"    aviso: {warning}", fg="yellow")


@character_app.command("list")
def character_list() -> None:
    """Listar os personagens salvos."""
    for spec in _forge().workspace.list_characters():
        typer.echo(f"{spec.id:32} v{spec.version}  {spec.prompt}")


@character_app.command("inspect")
def character_inspect(ident: str) -> None:
    """Mostrar a especificação completa."""
    typer.echo(_forge().workspace.load_character(ident).model_dump_json(indent=2))


@character_app.command("equip")
def character_equip(
    ident: str, weapon: Annotated[str | None, typer.Option()] = None,
    off_hand: Annotated[str | None, typer.Option()] = None,
    headgear: Annotated[str | None, typer.Option()] = None,
    cape: Annotated[bool | None, typer.Option("--cape/--no-cape")] = None,
    backpack: Annotated[bool | None, typer.Option("--backpack/--no-backpack")] = None,
) -> None:
    """Trocar equipamento sem mudar o resto do personagem."""
    options: dict[str, Any] = {
        "weapon": weapon, "off_hand": off_hand, "headgear": headgear, "cape": cape,
        "backpack": backpack}
    changes = {k: v for k, v in options.items() if v is not None}
    spec = _forge().edit_equipment(ident, **changes)
    typer.echo(f"OK  {spec.id} agora é a versão {spec.version}: {spec.equipment}")


@character_app.command("approve")
def character_approve(
    ident: Annotated[str, typer.Argument(help="Personagem revisado, ou um model sheet dele.")],
    only: Annotated[str | None, typer.Option(help="Travar só estes atributos (com vírgulas).")] = None,
    relock_palette: Annotated[bool, typer.Option(help="Extrair a paleta deste sheet.")] = False,
) -> None:
    """Aprovar a identidade de um personagem, ou um model sheet como referência oficial."""
    factory = _factory()
    if factory.canon.exists(ident):
        cli_production.show(factory.canon.approve(ident, only.split(",") if only else None))
        return
    spec = factory.forge.approve_references(ident, relock_palette)
    typer.echo(f"OK  {spec.id}: {len(spec.reference_hashes)} referências")


def _factory() -> Production:
    return Production(_forge())


def _genre(text: str) -> str:
    found = find_genre(text)
    if not found:
        raise ValueError(f"tipo de jogo desconhecido; use um destes: {', '.join(GENRES)}")
    return found.name


@app.command()
def fighter(
    prompt: str, seed: Annotated[int, typer.Option(help="Mude para ter outro lutador.")] = 1,
    backend: Annotated[str, typer.Option(help="auto, anime ou kit.")] = "auto",
    physique: Annotated[str | None, typer.Option(
        "--fisico", help=f"{', '.join(PHYSIQUES)}. Vazio: pelo texto.")] = None,
    stature: Annotated[float | None, typer.Option(
        "--altura", help="1 é a altura padrão; de 0.6 a 1.5. Vazio: a do físico.")] = None,
    parts: Annotated[list[str] | None, typer.Option(
        "--parte", help="Ex.: head=tubarao arm_near=gorila arm_far=crocodilo legs=robo.")] = None,
    head: Annotated[str | None, typer.Option(
        "--cabeca", help=f"{', '.join(STYLES)}; own é a do físico. Vazio: pelo texto.")] = None,
    gear: Annotated[list[str] | None, typer.Option(
        "--equipar", help=f"{', '.join(GEAR)}. Vazio: pelo texto.")] = None,
    hd: Annotated[bool, typer.Option("--hd", help="Quadros maiores, com mais detalhe.")] = False,
    talents: Annotated[str, typer.Option(
        "--poderes", help='Ex.: "Estilo de luta: boxe. Poderes: fogo. Golpes: Bola de Fogo".')] = "",
    genre: Annotated[str, typer.Option("--jogo", help=f"{', '.join((*PAINTED, *games()))}.")] = "luta",
    role: Annotated[str, typer.Option(
        "--papel", help="hero, enemy ou boss; muda os golpes fora do jogo de luta.")] = "hero",
    pickups: Annotated[list[str] | None, typer.Option(
        "--pegar", help="Arma que o personagem pode pegar do chão. Vazio: as do jogo.")] = None,
) -> None:
    """Criar um personagem anime completo, com os movimentos do tipo de jogo.

    Sem o modelo anime, usa o que vem pronto."""
    request = GenerationRequest(task="fighter", prompt=prompt, seed=seed, backend=backend,
                                physique=physique, stature=stature, gear=gear or None, talents=talents,
                                head_style=head, definition="hd" if hd else "normal",
                                genre=_genre(genre), role=cast(Any, role), pickups=pickups,
                                parts=cast(Any, dict(p.split("=", 1) for p in parts or ())))

    def show(fraction: float, message: str) -> None:
        typer.echo(f"{fraction:4.0%}  {message}")

    _show(_forge().generate(request, show))


@app.command("import")
def import_pack(files: Annotated[list[Path], typer.Argument(help="Pacotes .zip.")]) -> None:
    """Trazer pacotes criados em outro computador ou no Colab."""
    workspace = _forge().workspace
    for path in files:
        typer.secho(f"OK  {workspace.import_zip(path.read_bytes())}", fg="green")


@app.command("cast")
def make_cast(
    genre: Annotated[str, typer.Argument(help="briga_de_rua, rpg_turnos ou rpg.")],
    size: Annotated[int, typer.Option("--quantos", help="De 1 a 24; o último é o chefe.")] = 6,
    seed: Annotated[int, typer.Option(help="Mude para ter outro elenco.")] = 0,
    boss: Annotated[bool, typer.Option("--chefe/--sem-chefe")] = True,
    only_list: Annotated[bool, typer.Option(
        "--so-lista", help="Mostrar o elenco sem desenhar.")] = False,
) -> None:
    """Criar inimigos variados, um chefe e, no RPG visto de cima, os moradores da vila."""
    forge = _forge()
    for member in cast_of(_genre(genre), size, seed, boss):
        typer.echo(f"{member.name:18} {member.role:6} {member.request.prompt}")
        if not only_list:
            _show(forge.generate(member.request))


@app.command("genres")
def list_genres() -> None:
    """Listar os tipos de jogo prontos."""
    for g in GENRES.values():
        typer.echo(f"{g.name:18} {g.title:36} {len(g.animations):3} animações  "
                   f"{len(g.extras):2} itens e efeitos  "
                   f"{len(g.foes)} inimigos ou animais  {int(bool(g.boss))} chefe")


@app.command("moves")
def list_moves() -> None:
    """Listar todas as animações, por categoria."""
    last = ""
    for info in map(describe, BUILTIN):
        if info["category"] != last:
            last = info["category"]
            typer.secho(last, fg="cyan")
        typer.echo(f"  {info['name']:22} {info['label']}")


@app.command("map")
def make_map(
    genre: Annotated[str, typer.Argument(help="Tipo de jogo visto de cima, ex.: fazenda.")],
    out: Annotated[Path, typer.Option(help="Pasta de saída.")] = Path("mapa"),
    seed: Annotated[int, typer.Option(min=0, help="Outro número muda árvores e pedras de lugar.")] = 1,
) -> None:
    """Montar um mapa pronto: a imagem (PNG) e a planta com chão, objetos e criaturas (JSON)."""
    plan = plan_world(_genre(genre), seed)
    if plan is None:
        raise typer.BadParameter(f"há mapas para: {', '.join(PLANS)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{plan.genre}.png").write_bytes(png_bytes(draw_world(plan)))
    (out / f"{plan.genre}.json").write_text(canonical_json(plan.data()), "utf-8")
    typer.secho(f"OK  {out / plan.genre}.png e .json", fg="green")


@app.command("level")
def make_level(
    genre: Annotated[str, typer.Argument(
        help="plataforma, tiro, corrida_infinita, nave_lateral ou corrida.")] = "",
    hero: Annotated[str, typer.Argument(help="Descrição do herói (ou da nave, ou do carro).")] = "",
    character: Annotated[str | None, typer.Option(help="Usar um personagem salvo.")] = None,
    scene: Annotated[str, typer.Option(
        help="Lugar: floresta, deserto, neve, caverna, vulcao, noite, cidade, praia, "
             "pantano, castelo, cemiterio, selva, fabrica, nuvens ou outono.")] = "",
    seed: Annotated[int, typer.Option(min=0, help="Outro número muda o caminho da fase.")] = 1,
    foes: Annotated[str, typer.Option(help='Inimigos, como "lobo, corvo, aranha".')] = "",
    boss: Annotated[str, typer.Option(help='Chefe, como "dragão azul".')] = "",
    out: Annotated[Path, typer.Option(
        help="Página HTML de saída, ou um .zip com imagens e JSON.")] = Path("fase.html"),
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="Abrir agora.")] = True,
) -> None:
    """Criar uma fase jogável numa página só: vista de lado, com chefe, ou uma corrida vista de cima."""
    import webbrowser

    name = _genre(genre) if genre else ""
    if name and name not in (*LEVELS, TURNS, RACE):
        raise typer.BadParameter(f"há fases para: {', '.join((*LEVELS, TURNS, RACE))}")
    forge = _forge()
    spec = forge.workspace.load_character(character) if character else None
    try:
        if out.suffix == ".zip":
            out.write_bytes(forge.level_pack(name, hero, spec, scene, seed, foes, boss))
            typer.echo(f"OK  {out}")
            return
        page = forge.level(name, hero, spec, scene, seed, foes, boss)
    except (ValueError, NotFound) as error:
        raise typer.BadParameter(str(error)) from None
    out.write_text(page, "utf-8")
    typer.echo(f"OK  {out}")
    if open_browser:
        webbrowser.open(out.resolve().as_uri())


@app.command("game")
def make_game(
    genre: Annotated[str, typer.Argument(help="Tipo de jogo, ex.: luta. Veja 'spriteforge genres'.")],
    prompt: Annotated[str, typer.Argument(help="Descrição do personagem.")] = "",
    ident: Annotated[str | None, typer.Option("--id", help="Identificador do personagem.")] = None,
    size: Annotated[int | None, typer.Option(help="Lado do quadro; vazio = o do gênero.")] = None,
    style: Style = "pixel_art", directions: Dirs = None, seed: Seed = None, backend: Backend = "auto",
    extras: Annotated[bool, typer.Option(help="Incluir efeitos, itens, interface e cenário.")] = True,
    foes: Annotated[bool, typer.Option(help="Incluir os inimigos e o chefe do jogo.")] = False,
    overwrite: Annotated[bool, typer.Option(help="Substituir se já existir.")] = False,
) -> None:
    """Criar o pacote completo de um tipo de jogo: personagem com todos os golpes e o resto."""
    for result in _forge().create_game(
            _genre(genre), prompt, character_id=ident, seed=seed, size=size,
            style=style, backend=backend, directions=_directions(directions),  # type: ignore[arg-type]
            extras=extras, foes=foes, overwrite=overwrite):
        _show(result)


@generate_app.command("sprite")
def generate_sprite(
    prompt: Annotated[str | None, typer.Argument(help="Texto do objeto, efeito, UI ou cenário.")] = None,
    character: Annotated[str | None, typer.Option(help="Id de um personagem salvo.")] = None,
    kind: Annotated[str, typer.Option(help="object, vfx, ui ou background.")] = "object",
    sheet: Annotated[bool, typer.Option(help="Model sheet com todas as direções.")] = False,
    size: Size = 64, width: Annotated[int | None, typer.Option()] = None,
    height: Annotated[int | None, typer.Option()] = None, style: Style = "pixel_art",
    view: View = "topdown", directions: Dirs = None, seed: Seed = None, backend: Backend = "auto",
    profile: Profile = "balanced",
) -> None:
    """Gerar um sprite de personagem, objeto, efeito, interface ou cenário."""
    task = ("model_sheet" if sheet else "character_sprite") if character else kind
    _run(GenerationRequest(
        task=task, character_id=character, prompt=prompt or "",  # type: ignore[arg-type]
        directions=_directions(directions), width=width or size, height=height or size,
        style=style, view=view, seed=seed, backend=backend,  # type: ignore[arg-type]
        profile=profile))  # type: ignore[arg-type]


@generate_app.command("animation")
def generate_animation(
    character: str,
    animations: Annotated[str, typer.Option("--animation", "-a", help=(
        "Separadas por vírgula, ou all. A lista está em 'spriteforge moves'."))] = "idle,walk,attack",
    custom: Annotated[Path | None, typer.Option(help="JSON com um AnimationSpec próprio.")] = None,
    frames: Annotated[int | None, typer.Option(help="Número de quadros.")] = None,
    fluid: Annotated[bool, typer.Option(help="Mais desenhos nas partes lentas.")] = False,
    directions: Dirs = None, seed: Seed = None, backend: Backend = "auto",
    profile: Profile = "balanced",
    strength: Annotated[float, typer.Option(help="Liberdade do modelo neural, 0.05 a 1.")] = 0.55,
) -> None:
    """Gerar animações de um personagem salvo."""
    forge = _forge()
    names = [a.strip() for a in animations.split(",")]
    if animations == "all":  # the clips that this character was sized for
        genre = forge.workspace.load_character(character).genre
        names = list(GENRES[genre].animations if genre else CORE)
    clip = AnimationSpec.model_validate_json(custom.read_text("utf-8")) if custom else None
    if clip:
        names = [clip.name]
    _show(forge.generate(GenerationRequest(
        task="character_animation", character_id=character, animations=names, custom_animation=clip,
        frames=frames, fluid=fluid, directions=_directions(directions), seed=seed, backend=backend,
        profile=profile, refine_strength=strength)))  # type: ignore[arg-type]


@generate_app.command("tileset")
def generate_tileset(
    prompt: Annotated[str, typer.Argument(help="Ex.: 'grama sobre terra'.")],
    layout: Annotated[str, typer.Option(help="blob47, wang16 ou seamless.")] = "blob47",
    size: Size = 32, seed: Seed = None, backend: Backend = "auto", style: Style = "pixel_art",
    view: View = "topdown",
) -> None:
    """Gerar um tileset com encaixe automático."""
    from spriteforge.standalone import tileset_from_prompt

    spec = tileset_from_prompt(prompt, seed or 0, size)
    spec.layout = layout  # type: ignore[assignment]
    _run(GenerationRequest(task="tileset", prompt=prompt, tileset=spec, width=size, height=size,
                           seed=seed, backend=backend, style=style, view=view))  # type: ignore[arg-type]


@app.command()
def validate(asset_id: str) -> None:
    """Conferir a consistência de um asset gerado."""
    report = _forge().validate_asset(asset_id)
    _print_report(report)
    if not report.passed:
        raise typer.Exit(1)


@app.command()
def play(
    asset_ids: Annotated[list[str], typer.Argument(help="Uma ou mais animações de personagem.")],
    out: Annotated[Path, typer.Option(help="Página HTML de saída.")] = Path("arena.html"),
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="Abrir agora.")] = True,
) -> None:
    """Criar a arena de teste, onde o personagem é movido pelo teclado."""
    import webbrowser

    out.write_text(_forge().playtest(asset_ids), "utf-8")
    typer.echo(f"OK  {out}")
    if open_browser:
        webbrowser.open(out.resolve().as_uri())


@app.command()
def delete(
    asset_ids: Annotated[list[str], typer.Argument(help="Assets a apagar.")],
) -> None:
    """Mandar assets para a lixeira."""
    workspace = _forge().workspace
    for ident in asset_ids:
        workspace.delete_asset(ident)
        typer.echo(f"OK  {ident} foi para a lixeira")


@app.command()
def restore(asset_ids: Annotated[list[str], typer.Argument(help="Assets a trazer de volta.")]) -> None:
    """Trazer assets de volta da lixeira."""
    workspace = _forge().workspace
    for ident in asset_ids:
        workspace.restore_asset(ident)
        typer.echo(f"OK  {ident} voltou")


@app.command("empty-trash")
def empty_trash() -> None:
    """Esvaziar a lixeira. Isto não pode ser desfeito."""
    typer.confirm("Apagar de vez tudo o que está na lixeira?", abort=True)
    typer.echo(f"{_forge().workspace.empty_trash()} assets apagados de vez")


@app.command()
def regenerate(
    asset_id: str,
    frames: Annotated[str, typer.Option(help="Nomes separados por vírgula, ou all.")],
    layer: Annotated[str | None, typer.Option(help="Só uma camada: weapon, cape, headgear...")] = None,
    bbox: Annotated[str | None, typer.Option(help="Só um retângulo: x0,y0,x1,y1.")] = None,
    mask: Annotated[Path | None, typer.Option(help="PNG: branco = refazer.")] = None,
    seed: Seed = None, backend: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Refazer só alguns quadros, ou só uma parte deles."""
    if sum(x is not None for x in (layer, bbox, mask)) > 1:
        raise typer.BadParameter("use só um entre --layer, --bbox e --mask")
    area, box, region = None, None, "frame"
    if layer:
        region = "layer"
    elif bbox:
        region = "bbox"
        a, b, c, d = (int(v) for v in bbox.split(","))
        box = (a, b, c, d)
    elif mask:
        region = "mask"
        image = read_image(mask)
        area = (image[..., :3].max(-1) >= 128) & (image[..., 3] >= 128)
    _show(_forge().regenerate(
        asset_id, [f.strip() for f in frames.split(",")], region=region,  # type: ignore[arg-type]
        bbox=box, mask=area, layer=layer, seed=seed, backend=backend))


@app.command()
def pack(
    folder: Annotated[Path, typer.Argument(help="Pasta com PNGs, na ordem do nome.")],
    out: Annotated[Path, typer.Option(help="PNG de saída; o JSON fica ao lado.")] = Path("atlas.png"),
    columns: Annotated[int, typer.Option()] = 8, padding: Annotated[int, typer.Option()] = 0,
    pivot: Annotated[str | None, typer.Option(help="x,y em pixels; padrão: base, centro.")] = None,
    frame_ms: Annotated[int, typer.Option()] = 100,
) -> None:
    """Juntar PNGs próprios em um atlas PNG + JSON."""
    from spriteforge.packing.atlas import SpriteFrame
    from spriteforge.packing.atlas import pack as pack_frames
    from spriteforge.storage.artifacts import write_json
    from spriteforge.storage.images import write_png

    files = sorted(p for p in folder.glob("*.png") if p.resolve() != out.resolve())
    if not files:
        raise ValueError(f"no PNG files in {folder}")
    items = []
    for i, path in enumerate(files):
        image = read_image(path)
        h, w = image.shape[:2]
        x, y = (float(v) for v in pivot.split(",")) if pivot else (w / 2, float(h))
        items.append(SpriteFrame(path.stem, image, (x, y), index=i, duration_ms=frame_ms))
    sheet, meta = pack_frames(items, columns, padding)
    write_png(out, sheet)
    write_json(out.with_suffix(".json"), {
        "schema": "spriteforge.atlas.v1", "image": out.name,
        "size": {"w": sheet.shape[1], "h": sheet.shape[0]},
        "frames": [{"name": m.name, "x": m.x, "y": m.y, "w": m.w, "h": m.h, "rotated": False,
                    "pivot": {"x": m.pivot[0], "y": m.pivot[1]}, "duration": m.duration_ms,
                    "animation": m.animation, "direction": None, "index": m.index, "anchors": {}}
                   for m in meta]})
    typer.echo(f"OK  {out} ({len(items)} quadros)")


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1", port: Annotated[int, typer.Option()] = 8000,
    open_browser: Annotated[bool, typer.Option("--open", help="Abrir o navegador.")] = False,
    json_logs: Annotated[bool, typer.Option(help="Registros em JSON, com id de correlação.")] = False,
) -> None:
    """Abrir a API e o estúdio no navegador."""
    import threading
    import webbrowser

    import uvicorn

    from spriteforge.api.app import create_app

    if json_logs:
        use_json_logs()
    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.secho("Aviso: a API não tem senha. Qualquer pessoa na rede poderá usá-la.", fg="yellow")
    if open_browser:
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    typer.echo(f"Estúdio: http://{host}:{port}    (Ctrl+C para sair)")
    uvicorn.run(create_app(_settings), host=host, port=port, log_level="warning",
                timeout_graceful_shutdown=2)  # open pages keep a live connection


@app.command()
def benchmark(
    backend: Backend = "procedural", out: Annotated[Path, typer.Option()] = Path("benchmark_results"),
    identities: Annotated[int, typer.Option(min=1, max=20)] = 20,
    seeds: Annotated[int, typer.Option(min=1, max=3)] = 1, size: Size = 64, directions: Dirs = None,
    calibrate: Annotated[bool, typer.Option(help="Propor limites a partir das medidas.")] = False,
) -> None:
    """Medir tempo e consistência nos casos fixos; grava JSON e CSV."""
    from spriteforge.benchmark import calibrate as propose
    from spriteforge.benchmark import run_benchmark

    rows, samples = run_benchmark(
        _forge(), backend, out, identities=identities, seeds=seeds, size=size,
        directions=_directions(directions))
    total = sum(r["wall_seconds"] for r in rows)
    frames = sum(r["frames"] for r in rows)
    typer.echo(f"OK  {len(rows)} casos, {frames} quadros, {total:.1f}s. Resultados em {out}")
    if calibrate:
        typer.echo(f"Limites propostos: {propose(samples, out)}")


@dataset_app.command("check")
def dataset_check(
    manifest: Path, strict: Annotated[bool, typer.Option("--strict/--no-strict")] = True
) -> None:
    """Conferir hashes e licenças de um dataset_manifest.jsonl."""
    from spriteforge.datasets import check_manifest

    entries, problems = check_manifest(manifest, strict)
    for problem in problems:
        typer.secho(problem, fg="red")
    typer.echo(f"{len(entries)} itens, {len(problems)} problemas")
    if problems:
        raise typer.Exit(1)


cli_production.register(app, character_app, _factory)


def run() -> None:
    """Console entry point: expected errors become one line instead of a traceback."""
    for stream in (sys.stdout, sys.stderr):  # old Windows consoles are not UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        app()
    except (ValueError, KeyError, NotFound, FileExistsError, FileNotFoundError, LicenseError,
            BackendUnavailable) as error:
        text = str(error.args[0]) if error.args and not isinstance(error, OSError) else str(error)
        if isinstance(error, FileExistsError) and error.args:
            text = str(error.args[-1])
        typer.secho(f"Erro: {text}", fg="red", err=True)
        sys.exit(1)


if __name__ == "__main__":
    run()
