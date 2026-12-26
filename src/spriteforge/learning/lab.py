"""One bounded CPU practice session per local server. Only completed rounds reach disk."""

from __future__ import annotations

import logging
import threading
from functools import partial
from pathlib import Path
from typing import Any

from spriteforge.learning.examples import CHECK
from spriteforge.learning.practice import State, load_state, practice, save_state
from spriteforge.learning.vision import OTHER, WORDS, silhouette
from spriteforge.storage.images import Rgba

log = logging.getLogger("spriteforge.learning")
TRIGGER = 8


class _Interrupted(Exception):
    pass


class LearningLab:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._invalid = False
        self._seen: set[str] = set()
        self._message = "Pronto para treinar"
        self._progress = 0.0
        self._error: str | None = None
        try:
            self.state = load_state(root)
        except (OSError, ValueError):
            self.state = State()
            self._invalid = True
            self._error = "Memória ilegível. Preserve o arquivo e recupere uma cópia válida."
            log.warning("unreadable local classifier kept on disk", exc_info=True)

    def status(self) -> dict[str, Any]:
        with self.lock:
            active, previous = self.state.active, self.state.previous
            return {
                "active": active.version if active else None,
                "previous": previous.version if previous else None,
                "enabled": self.state.enabled, "automatic": self.state.automatic,
                "seen": len(self._seen), "trigger": TRIGGER, "classes": WORDS[:OTHER],
                "per_class": CHECK, "samples": len(self.state.replay),
                "running": self._thread is not None, "progress": round(self._progress, 3),
                "message": self._message, "error": self._error, "blocked": self._invalid,
                "history": [r.model_dump(mode="json") for r in reversed(self.state.history)],
            }

    def _check_idle(self) -> None:
        if self._invalid or self._closed:
            raise ValueError("aprendizado local indisponível")
        if self._thread is not None:
            raise ValueError("há um treino em andamento")

    def _commit(self, updated: State) -> None:
        save_state(self.root, updated)
        self.state = updated

    def configure(self, enabled: bool, automatic: bool) -> None:
        with self.lock:
            self._check_idle()
            self._commit(self.state.model_copy(update={"enabled": enabled, "automatic": automatic}))
            if not automatic:
                self._seen.clear()

    def rollback(self) -> None:
        with self.lock:
            self._check_idle()
            if self.state.previous is None:
                raise ValueError("ainda não há uma versão anterior")
            self._commit(self.state.model_copy(update={
                "active": self.state.previous, "previous": None, "automatic": False}))
            self._seen.clear()
            self._message = "Versão anterior restaurada. Treino automático desligado."
            self._error = None

    def generated(self, asset_id: str) -> None:
        """Count distinct completed assets, without opening the user's files."""
        with self.lock:
            if not self.state.automatic or self._thread is not None or self._closed or self._error:
                return
            self._seen.add(asset_id)
            if len(self._seen) >= TRIGGER:
                self.start(1)

    def start(self, rounds: int) -> None:
        with self.lock:
            self._check_idle()
            if not 1 <= rounds <= 5:
                raise ValueError("escolha de uma a cinco rodadas")
            self._stop.clear()
            self._seen.clear()
            self._progress = 0.0
            self._message = "Preparando treino local"
            self._error = None
            worker = threading.Thread(
                target=self._run, args=(rounds,), name="eden-practice", daemon=True)
            self._thread = worker
            try:
                worker.start()
            except RuntimeError:
                self._thread = None
                raise

    def _run(self, rounds: int) -> None:
        def report(index: int, fraction: float, stage: str) -> None:
            with self.lock:
                if self._stop.is_set():
                    raise _Interrupted
                self._progress = (index + fraction) / rounds
                self._message = f"Rodada {index + 1} de {rounds} · {stage}"

        try:
            for index in range(rounds):
                progress = partial(report, index)
                progress(0, "Preparando")
                updated = practice(self.state, progress)
                with self.lock:
                    progress(1, "Gravando")
                    self._commit(updated)
                    self._message = "Treino concluído"
        except _Interrupted:
            with self.lock:
                self._message = "Treino interrompido. Rodadas concluídas foram preservadas."
        except Exception:
            log.exception("local learning failed")
            with self.lock:
                self._error = "Falha no treino. Confira o registro e o espaço disponível em disco."
                self._message = "Treino interrompido"
        finally:
            with self.lock:
                self._thread = None

    def cancel(self) -> None:
        with self.lock:
            if self._thread is not None:
                self._stop.set()

    def close(self) -> None:
        with self.lock:
            self._closed = True
            self._stop.set()
            worker = self._thread
        if worker:
            worker.join(timeout=10)


def suggest(root: Path, image: Rgba) -> tuple[str, int] | None:
    """Return a reviewable body type only. Never learn from a card."""
    try:
        state = load_state(root)
        if state.active is None or not state.enabled:
            return None
        data = silhouette(image)
        if data is not None:
            guess = state.active.predict([data])[0]
            if guess.label != OTHER:
                return WORDS[guess.label], state.active.version
    except (OSError, ValueError):
        log.warning("could not load the local silhouette model", exc_info=True)
    return None
