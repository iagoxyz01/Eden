"""Independent evaluation on a reserved hash partition. Never updates the model."""

from __future__ import annotations

import argparse
import json
from typing import Any

from spriteforge.config import Settings
from spriteforge.learning.examples import TRAIN_FROM, reserved_set
from spriteforge.learning.practice import load_state, measure
from spriteforge.learning.vision import OTHER, WORDS, Example, Network


def audit_set(count: int) -> list[Example]:
    """Generate distinct eligible silhouettes. No evaluation example can enter fit or promotion."""
    return reserved_set(count, 824195, 64, TRAIN_FROM, [], lambda _: None)


def report(model: Network, rows: list[Example]) -> dict[str, Any]:
    score = measure(model, rows)
    return {
        "version": model.version, "characters": sum(k != OTHER for _, k in rows),
        "correct": score.correct, "wrong": score.mistakes, "abstained": score.missed,
        "objects": sum(k == OTHER for _, k in rows), "false_positives": score.false_positives,
        "hits": dict(zip(WORDS[:OTHER], score.hits, strict=True))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=50)
    args = parser.parse_args()
    state = load_state(Settings().home)
    if state.active is None:
        parser.error("treine um modelo no painel de aprendizado antes de avaliar")
    rows = audit_set(args.per_class)
    results = [report(m, rows) for m in (state.previous, state.active) if m is not None]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
