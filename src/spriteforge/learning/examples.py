"""Generate labelled examples with Eden's own renderer, never from the user's library."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable

from spriteforge.animation.poses import BUILTIN
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewKind, ViewSpec
from spriteforge.learning.vision import LABELS, OTHER, WORDS, Example, mirror, silhouette
from spriteforge.render.character import render_character
from spriteforge.standalone import render_standalone
from spriteforge.storage.images import Rgba

_PEOPLE = ("guerreira", "mago", "arqueira", "robô", "ninja", "pirata", "elfo", "goblin", "cavaleiro",
           "fazendeira", "jogador", "lutador", "soldado", "bárbaro", "esqueleto", "orc")
_OBJECTS = ("baú", "barril", "poção", "gema", "escudo", "árvore", "chave", "moeda", "espada",
            "troféu", "carro", "nave", "caixa", "cone", "martelo", "torre", "flor", "livro", "coração")
_CAMERAS: tuple[ViewKind, ...] = ("topdown", "side", "isometric")
_CLIPS = ("idle", "idle", "walk", "run", "attack", "hurt", "jump")
PER_CLASS = 80
CHECK = 20
# 0..63 selects the promotion set, 64..95 is only for an independent audit.
TRAIN_FROM = 96


def render_sample(label: int, seed: int) -> Rgba:
    rng = random.Random(seed)
    side = rng.randint(44, 88)
    if label == OTHER:
        req = GenerationRequest(task="object", prompt=rng.choice(_OBJECTS), width=side, height=side,
                                backend="procedural", seed=seed, view=rng.choice(_CAMERAS[:2]))
        return render_standalone(req, seed, None).frames[0].image
    prompt = rng.choice(_PEOPLE) if label == 0 else WORDS[label]
    design = design_from_prompt(prompt, seed, tall=rng.choice((True, False)))
    if design.appearance.rig != LABELS[label]:
        raise ValueError("o desenho gerado não corresponde à classe de treino")
    spec = CharacterSpec(
        id="practice", prompt=prompt, seed=seed, width=side, height=side,
        body=design.body, equipment=design.equipment, appearance=design.appearance,
        view=ViewSpec.preset(rng.choice(_CAMERAS)),
        body_scale=rng.uniform(0.39, 0.69))
    spec.body.bulk = rng.uniform(0.72, 1.35)
    spec.body.height = rng.uniform(0.75, 1.12)
    clip = BUILTIN[rng.choice(_CLIPS)]
    frame = render_character(spec, clip, rng.randrange(clip.frames), rng.choice(list(Direction)))
    return frame.rendered.rgba


def group(data: bytes) -> bytes:
    """Identical silhouettes and their reflections always belong to the same split."""
    return hashlib.sha256(min(data, mirror(data))).digest()


def make_batch(
    version: int, memory: list[Example], weak: list[int], tick: Callable[[float], None],
) -> tuple[list[Example], list[Example]]:
    rng = random.Random(20261225 + version)
    seen = {group(data) for data, _ in memory}
    training: list[Example] = []
    checks: list[Example] = []
    for label in range(len(LABELS)):
        old = [item for item in memory if item[1] == label]
        target = 36 if not old else 16 + (12 if label in weak else 0)
        fresh: list[Example] = []
        holdout: list[Example] = []
        for _ in range(12 * (target + CHECK)):
            progress = (len(fresh) + len(holdout)) / (target + CHECK)
            tick((label + progress) / len(LABELS))
            data = silhouette(render_sample(label, rng.getrandbits(32)))
            if data is None:
                continue
            key = group(data)
            if key in seen:
                continue
            seen.add(key)
            if key[0] < 64:
                if len(holdout) < CHECK:
                    holdout.append((data, label))
            elif key[0] >= TRAIN_FROM and len(fresh) < target:
                fresh.append((data, label))
            if len(fresh) == target and len(holdout) == CHECK:
                break
        else:
            raise ValueError(f"faltaram silhuetas distintas para {WORDS[label]}")
        training.extend((old + fresh)[-PER_CLASS:])
        checks.extend(holdout)
    return training, checks


def reserved_set(
    count: int, seed: int, low: int, high: int, exclude: list[Example], tick: Callable[[float], None],
) -> list[Example]:
    """Sample a balanced evaluation set without reusing a primary test or its reflection."""
    if not 1 <= count <= 100 or not 0 <= low < high <= TRAIN_FROM:
        raise ValueError("invalid evaluation size or partition")
    rng = random.Random(seed)
    result: list[Example] = []
    seen = {group(data) for data, _ in exclude}
    for label in range(len(LABELS)):
        added = 0
        for _ in range(100 * count):
            tick((label + added / count) / len(LABELS))
            data = silhouette(render_sample(label, rng.getrandbits(32)))
            if data is None:
                continue
            token = group(data)
            if token in seen or not low <= token[0] < high:
                continue
            seen.add(token)
            result.append((data, label))
            added += 1
            if added == count:
                break
        else:
            raise ValueError(f"insufficient distinct silhouettes for {WORDS[label]}")
    return result
