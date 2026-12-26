"""Practice in bounded rounds. A candidate must beat the incumbent on the same unseen sprites."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from spriteforge.domain.base import SpecModel
from spriteforge.learning.examples import CHECK, PER_CLASS, TRAIN_FROM, group, make_batch, reserved_set
from spriteforge.learning.vision import EPOCHS, LABELS, OTHER, PIXELS, WORDS, Example, Network, fit
from spriteforge.storage.artifacts import write_text_atomic

Progress = Callable[[float, str], None]
CONFIRM = CHECK * 2


class Score(SpecModel):
    hits: list[int] = Field(min_length=OTHER, max_length=OTHER)
    missed: int = Field(ge=0)
    mistakes: int = Field(ge=0)
    false_positives: int = Field(ge=0)

    @property
    def correct(self) -> int:
        return sum(self.hits)


class Round(SpecModel):
    version: int = Field(ge=1)
    date: str
    samples: int
    focus: list[str]
    candidate: Score
    previous: Score | None
    accepted: bool
    reason: str

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        # Only promotion rounds have a fixed sample size. Standalone audits choose their own.
        for score in (self.candidate, self.previous):
            if score is None:
                continue
            if min(score.hits) < 0 or max(score.hits) > CHECK or score.false_positives > CHECK:
                raise ValueError("invalid validation scores")
            if score.correct + score.missed + score.mistakes != CHECK * OTHER:
                raise ValueError("invalid validation count")
        return self


class State(SpecModel):
    schema_id: Literal["eden.silhouettes.v1"] = "eden.silhouettes.v1"
    active: Network | None = None
    previous: Network | None = None
    enabled: bool = True
    automatic: bool = False
    replay: list[tuple[str, int]] = Field(default_factory=list, max_length=PER_CLASS * len(LABELS))
    history: list[Round] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def validate_replay(self) -> Self:
        seen: set[bytes] = set()
        counts = [0] * len(LABELS)
        for code, label in self.replay:
            data = bytes.fromhex(code)
            if len(data) != PIXELS or not 0 <= label <= OTHER:
                raise ValueError("invalid training memory")
            token = group(data)
            counts[label] += 1
            if counts[label] > PER_CLASS or token[0] < TRAIN_FROM or token in seen:
                raise ValueError("invalid training group")
            seen.add(token)
        for network in (self.active, self.previous):
            if network and any(group(bytes.fromhex(code))[0] < TRAIN_FROM
                               for row in network.anchors for code in row):
                raise ValueError("invalid classifier references")
        return self


def load_state(root: Path) -> State:
    path = root / "learning" / "silhouettes.json"
    if not path.exists():
        return State()
    if path.stat().st_size > 3_000_000:
        raise ValueError("invalid model file size")
    return State.model_validate_json(path.read_bytes())


def save_state(root: Path, state: State) -> None:
    write_text_atomic(root / "learning" / "silhouettes.json", state.model_dump_json())


def measure(network: Network, tests: list[Example]) -> Score:
    answers = network.predict([data for data, _ in tests])
    hits = [0] * OTHER
    missed = mistakes = false_positives = 0
    for (_, label), answer in zip(tests, answers, strict=True):
        if label == OTHER:
            false_positives += int(answer.label != OTHER)
        elif answer.label == OTHER:
            missed += 1
        elif label == answer.label:
            hits[label] += 1
        else:
            mistakes += 1
    return Score(hits=hits, missed=missed, mistakes=mistakes, false_positives=false_positives)


def decide(score: Score, old: Score | None) -> tuple[bool, str]:
    if score.false_positives:
        return False, "Confundiu um objeto com um personagem."
    if score.mistakes > 2 or score.correct < 0.70 * CHECK * OTHER or min(score.hits) < CHECK / 2:
        return False, "Ainda há erros ou poucas respostas seguras."
    if old is not None:
        if score.mistakes > old.mistakes or score.correct < old.correct:
            return False, "Piorou em relação ao modelo ativo."
        if any(a < b for a, b in zip(score.hits, old.hits, strict=True)):
            return False, "Perdeu acertos em pelo menos uma classe."
        if score == old:
            return False, "Empate. Mantida a versão anterior."
    return True, "Aprovado na comparação com imagens reservadas."


def confirm(score: Score, old: Score) -> tuple[bool, str]:
    """A good first draw is insufficient. Check total hits and both error counts again."""
    accepted = (
        score.correct >= old.correct and score.mistakes <= old.mistakes
        and score.false_positives <= old.false_positives
        and min(score.hits) >= CONFIRM / 2 and score.correct >= 0.7 * CONFIRM * OTHER
    )
    reason = "Troca confirmada." if accepted else "Troca recusada na segunda comparação."
    return accepted, (
        f"{reason} Em mais {CONFIRM * OTHER} personagens e {CONFIRM} objetos, candidata e ativa "
        f"tiveram {score.correct} e {old.correct} acertos, {score.mistakes} e {old.mistakes} erros "
        f"de corpo, {score.false_positives} e {old.false_positives} falsos positivos."
    )


def practice(state: State, progress: Progress) -> State:
    """Build a replacement in memory. The caller owns cancellation and publication."""
    last = state.history[-1] if state.history else None
    version = last.version + 1 if last else 1
    weak: list[int] = []
    if last:
        weak = [i for i, n in enumerate(last.candidate.hits) if n < CHECK * 0.85]
        if last.candidate.false_positives:
            weak.append(OTHER)
    memory = [(bytes.fromhex(code), label) for code, label in state.replay]
    share = 0.5 if state.active else 1.0
    samples, tests = make_batch(
        version, memory, weak, lambda f: progress(share * 0.72 * f, "Desenhando exemplos"))
    network = fit(samples, version,
                  lambda i: progress(share * (0.72 + 0.23 * i / EPOCHS), "Treinando a rede na CPU"))
    progress(share * 0.96, "Comparando com a versão ativa")
    candidate = measure(network, tests)
    previous = measure(state.active, tests) if state.active else None
    accepted, reason = decide(candidate, previous)
    if accepted and state.active:
        extra = reserved_set(
            CONFIRM, 279103 + version, 0, 64, tests,
            lambda f: progress(0.5 + 0.48 * f, "Conferindo em outras silhuetas"))
        accepted, reason = confirm(measure(network, extra), measure(state.active, extra))
    report = Round(version=version, date=datetime.now(UTC).isoformat(), samples=len(samples),
                   focus=[WORDS[i] for i in weak], candidate=candidate, previous=previous,
                   accepted=accepted, reason=reason)
    return State(active=network if accepted else state.active,
                 previous=state.active if accepted else state.previous,
                 enabled=state.enabled, automatic=state.automatic,
                 replay=[(data.hex(), label) for data, label in samples],
                 history=[*state.history[-19:], report])
