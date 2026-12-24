"""Commands for the road from a card to a package: character, asset, job and contracts."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer

from spriteforge.adapters import ADAPTERS
from spriteforge.client import SpriteForgeClient, SpriteForgeError
from spriteforge.compiler.bundle import Bundle
from spriteforge.compiler.check import check
from spriteforge.contracts.models import CharacterSpec
from spriteforge.contracts.schemas import write_schemas
from spriteforge.jobs.queue import Job
from spriteforge.production import Production
from spriteforge.storage.artifacts import NotFound
from spriteforge.storage.paths import check_id, safe_join

asset_app = typer.Typer(no_args_is_help=True, help="Pacotes de personagem para engines.")
job_app = typer.Typer(no_args_is_help=True, help="Tarefas da fila do servidor.")
Ident = Annotated[str, typer.Argument(help="Id do personagem.")]
Server = Annotated[str, typer.Option(help="Endereço do 'spriteforge serve'.")]
SERVER = "http://127.0.0.1:8000"


def _progress(fraction: float, message: str) -> None:
    typer.echo(f"{fraction:4.0%}  {message}")


def show(spec: CharacterSpec) -> None:
    typer.secho(f"{spec.stable_id}  {spec.name or '(sem nome)'}  "
                f"[{spec.status}, revisão {spec.revision}]", fg="green")
    for name, item in sorted(spec.attributes().items()):
        lock = "*" if name in spec.visual.locked else " "
        value = "; ".join(item.value) if isinstance(item.value, list) else item.value
        typer.echo(f"  {lock} {name:20} {value}  ({item.source}, {item.confidence:.0%})")
    if spec.visual.palette:
        typer.echo(f"    paleta               {' '.join(spec.visual.palette)}")
    for warning in spec.warnings:
        typer.secho(f"  ! {warning}", fg="yellow")


def register(app: typer.Typer, character_app: typer.Typer, factory: Callable[[], Production]) -> None:
    app.add_typer(asset_app, name="asset")
    app.add_typer(job_app, name="job")

    @character_app.command("import-card")
    def import_card(
        file: Annotated[Path, typer.Argument(help="PNG, JPG, WEBP, PDF, JSON ou texto.")],
        ident: Annotated[str | None, typer.Option("--id", help="Id; vazio = automático.")] = None,
    ) -> None:
        """Criar um rascunho de personagem a partir de um Card e já ler o conteúdo."""
        canon = factory().canon
        spec = canon.create(character_id=ident)
        canon.add_source(spec.stable_id, file.read_bytes(), file.name)
        show(canon.analyze(spec.stable_id))
        typer.echo(f"Confira, corrija e aprove: spriteforge character approve {spec.stable_id}")

    @character_app.command("analyze")
    def analyze(character_id: Ident) -> None:
        """Ler de novo todos os Cards do personagem."""
        show(factory().canon.analyze(character_id))

    @character_app.command("review")
    def review(character_id: Ident) -> None:
        """Mostrar o que foi entendido, de onde veio e a confiança. * = travado."""
        show(factory().spec(character_id))

    @character_app.command("edit")
    def edit(
        character_id: Ident,
        values: Annotated[list[str], typer.Argument(help="Ex.: hair='branco espetado' weapon=")],
        unlock: Annotated[bool, typer.Option(help="Permitir mudar o que foi aprovado.")] = False,
    ) -> None:
        """Corrigir atributos. Um valor vazio remove o atributo."""
        changes: dict[str, Any] = {}
        for item in values:
            name, equal, value = item.partition("=")
            if not equal:
                raise typer.BadParameter(f"use nome=valor, não {item!r}")
            changes[name] = value or None
        show(factory().canon.edit(character_id, changes, unlock))

    @character_app.command("research")
    def research(
        character_id: Ident, query: Annotated[str, typer.Argument(help="O que pesquisar.")] = "",
    ) -> None:
        """Pesquisar na web. Nada entra no personagem sem 'character accept'."""
        found = factory().canon.research(character_id, query)
        for name, item in found.attributes.items():
            source = next(e for e in found.evidence if e.id == item.evidence_id)
            typer.echo(f"  {name:20} {item.value}  ({source.title}: {source.url})")
        for conflict in found.conflicts:
            typer.secho(f"  ! {conflict.attribute}: hoje é {conflict.current.value!r}", fg="yellow")
        for note in found.notes:
            typer.secho(f"  ! {note}", fg="yellow")

    @character_app.command("accept")
    def accept(
        character_id: Ident, names: Annotated[list[str], typer.Argument(help="Atributos aceitos.")],
        unlock: Annotated[bool, typer.Option(help="Permitir mudar o que foi aprovado.")] = False,
    ) -> None:
        """Aceitar atributos encontrados na pesquisa."""
        show(factory().canon.accept(character_id, names, unlock))

    @character_app.command("undo")
    def undo(
        character_id: Ident, revision: Annotated[int | None, typer.Option(help="Revisão.")] = None,
    ) -> None:
        """Voltar para uma revisão anterior."""
        show(factory().canon.undo(character_id, revision))

    @character_app.command("generate")
    def generate(
        character_id: Ident,
        animations: Annotated[str | None, typer.Option("-a", help="Separadas por vírgula.")] = None,
        mode: Annotated[str, typer.Option(help="FAST, CONSISTENT ou PRODUCTION.")] = "PRODUCTION",
        genre: Annotated[str, typer.Option(help="Tipo de jogo.")] = "luta",
        style: Annotated[str, typer.Option(help="pixel_art, flat, anime ou painted.")] = "pixel_art",
        backend: Annotated[str, typer.Option(help="auto, procedural, anime, sdxl...")] = "auto",
        size: Annotated[int | None, typer.Option(help="Lado do quadro em pixels.")] = None,
    ) -> None:
        """Gerar model sheet, animações e pacote de um personagem aprovado."""
        made = factory().produce(
            character_id, animations.split(",") if animations else None,
            mode.upper(), _progress,  # type: ignore[arg-type]
            genre=genre, style=style, backend=backend, size=size)
        typer.secho(f"OK  {made['animations']} animações, {made['vfx']} efeitos", fg="green")

    @asset_app.command("compile")
    def compile_bundle(character_id: Ident) -> None:
        """Montar o pacote com os sprites mais novos. Só regrava o que mudou."""
        made = factory().compile(character_id, _progress)
        typer.secho(f"OK  {made['animations']} animações, {made['vfx']} efeitos; "
                    f"{made['written']} arquivos novos, {made['kept']} mantidos", fg="green")

    @asset_app.command("validate")
    def validate(
        target: Annotated[str, typer.Argument(help="Id do personagem, pasta ou .zip do pacote.")],
    ) -> None:
        """Conferir contratos, hashes, atlas, pivôs, caixas, eventos e estados."""
        path = Path(target)
        if path.is_file():
            found = check(Bundle.from_zip(path.read_bytes()))
        elif folder := next((p.parent for p in [path / "manifest.json", *path.rglob("manifest.json")]
                             if p.is_file()), None):
            found = check(Bundle.read(folder))
        else:
            found = factory().validate(target)
        for problem in found:
            typer.secho(f"  - {problem}", fg="red")
        if found:
            raise typer.Exit(1)
        typer.secho("OK  pacote válido", fg="green")

    @asset_app.command("export")
    def export(
        character_id: Ident,
        engine: Annotated[str, typer.Option(help=", ".join(ADAPTERS))] = "generic",
        out: Annotated[Path, typer.Option(help="Pasta do jogo, ou um .zip.")] = Path("export"),
    ) -> None:
        """Escrever os arquivos no formato de uma engine."""
        files = factory().export(character_id, engine)
        if out.suffix == ".zip":
            out.write_bytes(files.zip())
        else:
            for name, data in files.files.items():
                target = safe_join(out.resolve(), name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        typer.secho(f"OK  {len(files.files)} arquivos em {out}", fg="green")

    @asset_app.command("versions")
    def versions(character_id: Ident) -> None:
        """Listar as versões guardadas do pacote. * = em uso."""
        current, known = factory().versions(character_id)
        for v in known:
            typer.echo(f"{'*' if v.version == current else ' '} {v.version:4}  "
                       f"{v.created_at:%Y-%m-%d %H:%M} UTC  {v.animations} animações, "
                       f"{len(v.files)} arquivos, revisão {v.revision} da ficha")

    @asset_app.command("use")
    def use(
        character_id: Ident, version: Annotated[int, typer.Argument(help="Número da versão.")],
    ) -> None:
        """Voltar para uma versão guardada do pacote."""
        factory().use_version(character_id, version)
        typer.secho(f"OK  versão {version} em uso", fg="green")

    @asset_app.command("repair")
    def repair(
        character_id: Ident,
        animation: Annotated[str | None, typer.Option("-a", help="Vazio = todas.")] = None,
        frames: Annotated[str, typer.Option(help="Ex.: 0,3. Vazio = os marcados com defeito.")] = "",
        seed: Annotated[int | None, typer.Option(help="Outra semente, para outro desenho.")] = None,
    ) -> None:
        """Refazer só alguns quadros e montar a próxima versão do pacote."""
        chosen = [int(f) for f in frames.split(",") if f.strip()]
        made = factory().repair(character_id, animation, chosen, seed, _progress)
        typer.secho(f"OK  {len(made['redone'])} quadros refeitos, {len(made['changed'])} mudaram; "
                    f"versão {made['version']}", fg="green")

    @asset_app.command("sync")
    def sync(
        character_id: Ident,
        out: Annotated[Path, typer.Option(help="Pasta do jogo.")],
        engine: Annotated[str, typer.Option(help=", ".join(ADAPTERS))] = "generic",
        watch: Annotated[bool, typer.Option(help="Continuar e importar cada mudança.")] = False,
        overwrite_edits: Annotated[bool, typer.Option(help="Trocar também o que você editou.")] = False,
        server: Server = SERVER,
    ) -> None:
        """Importar do servidor para a pasta do jogo só o que mudou."""
        sdk = SpriteForgeClient(server)

        def tell(done: dict[str, Any]) -> None:
            typer.secho(f"OK  versão {done['version']}: {len(done['written'])} arquivos novos, "
                        f"{len(done['removed'])} removidos", fg="green")
            for path in done["edited"]:
                typer.secho(f"  ! {path} foi editado à mão e ficou como está", fg="yellow")

        try:
            tell(sdk.sync(character_id, out, engine, overwrite_edits=overwrite_edits))
            if watch:
                typer.echo("Esperando mudanças. Ctrl+C para sair.")
                for done in sdk.follow(character_id, out, engine):
                    tell(done)
        except SpriteForgeError as error:
            raise ValueError(str(error)) from error

    @asset_app.command("pending")
    def pending(character_id: Ident) -> None:
        """Mostrar o que mudou desde o último pacote e o que precisa ser refeito."""
        typer.echo(json.dumps(factory().pending(character_id), indent=2, ensure_ascii=False))

    @job_app.command("list")
    def jobs() -> None:
        """Últimas tarefas."""
        folder = factory().workspace.root / "jobs"
        paths = sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths[:20]:
            _job(Job.model_validate_json(path.read_text("utf-8")))

    @job_app.command("status")
    def job_status(job_id: Annotated[str, typer.Argument(help="Id da tarefa.")]) -> None:
        """Estado de uma tarefa."""
        path = factory().workspace.root / "jobs" / f"{check_id(job_id)}.json"
        if not path.is_file():
            raise NotFound(f"job {job_id!r} does not exist")
        _job(Job.model_validate_json(path.read_text("utf-8")))

    @job_app.command("cancel")
    def job_cancel(
        job_id: Annotated[str, typer.Argument(help="Id da tarefa.")], server: Server = SERVER,
    ) -> None:
        """Cancelar uma tarefa do servidor em execução."""
        _job(Job.model_validate(_call(f"{server}/v1/jobs/{check_id(job_id)}", "DELETE")))

    @job_app.command("retry")
    def job_retry(
        job_id: Annotated[str, typer.Argument(help="Id da tarefa.")], server: Server = SERVER,
    ) -> None:
        """Rodar de novo uma tarefa que falhou; o que já estava pronto é reaproveitado."""
        _job(Job.model_validate(_call(f"{server}/v1/jobs/{check_id(job_id)}/retry", "POST")))

    @app.command("contracts")
    def contracts(
        out: Annotated[Path, typer.Argument(help="Pasta de saída.")] = Path("schemas"),
    ) -> None:
        """Escrever os JSON Schemas de todos os contratos."""
        for path in write_schemas(out):
            typer.echo(path)


def _job(job: Job) -> None:
    typer.echo(f"{job.id}  {job.stage}  {job.progress:.0%}  {job.message or job.error or ''}")


def _call(url: str, method: str) -> Any:
    if not url.startswith(("http://", "https://")):
        raise typer.BadParameter("o servidor deve começar com http:// ou https://")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=10) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as error:
        raise ValueError(json.loads(error.read()).get("detail", str(error))) from error
    except urllib.error.URLError as error:
        raise ValueError(f"o servidor não respondeu em {url}: {error.reason}") from error
