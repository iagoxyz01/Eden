"""Which moves a painted character needs in a kind of game, and what that kind of game calls them.

A ``Book`` holds this for one genre. The fighting game has none: it uses every move as it is.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from spriteforge.fighter.clips import Clip

Role = Literal["hero", "enemy", "boss"]
Clips = Mapping[str, Clip]
SPECIALS = {"hero": 3, "enemy": 1, "boss": 4}  # moves that only this character has


@dataclass(frozen=True)
class Book:
    own: Clips  # clips that only this genre has
    same: dict[str, str]  # name here -> name in the fight
    always: tuple[str, ...]
    hero: tuple[str, ...]  # on top of ``always``
    boss: tuple[str, ...]
    labels: dict[str, tuple[str, str]]
    enemy: tuple[str, ...] = ()
    # clips put together from others, or that depend on the weapon
    made: Callable[[Clips, str | None], dict[str, Clip]] = lambda clips, weapon: {}
    bare: frozenset[str] = frozenset()  # these need both hands empty
    with_item: tuple[str, ...] = ()  # done again with a thing from the floor in the hand
    pickups: tuple[str, ...] = ()  # what a hero picks up when nobody says what
    travel: dict[str, float] = field(default_factory=dict)  # body heights per second
    leap: dict[str, float] = field(default_factory=dict)

    def named(self, clips: Clips) -> dict[str, Clip]:
        return {**clips, **{new: clips[old] for new, old in self.same.items() if old in clips}}


@dataclass(frozen=True)
class Cast:
    """Chooses and names the clips of one character, after its weapon has changed them."""

    book: Book
    role: Role = "hero"
    special: tuple[str, ...] = ()  # moves that make this character different, the wished ones first

    def __call__(self, clips: Clips, weapon: str | None) -> dict[str, Clip]:
        known = {**self.book.named(clips), **self.book.made(clips, weapon)}
        more = {"hero": self.book.hero, "boss": self.book.boss, "enemy": self.book.enemy}[self.role]
        wanted = list(dict.fromkeys([*self.book.always, *more]))
        shown = [known[n] for n in wanted if n in known]
        wanted += [n for n in dict.fromkeys(self.special)
                   if n in clips and n not in wanted and clips[n] not in shown
                   ][:SPECIALS[self.role]]
        return {n: known[n] for n in wanted if n in known and not (weapon and n in self.book.bare)}


@dataclass(frozen=True)
class Picked:
    """The few moves with a thing from the floor: ``walk_cano`` walks with an iron pipe."""

    book: Book

    def __call__(self, clips: Clips, weapon: str | None) -> dict[str, Clip]:
        known = self.book.named(clips)
        return {f"{n}_{weapon}": known[n] for n in self.book.with_item}


def special_moves(
    clips: Clips, extra: Collection[str], named: Iterable[str], armed: Sequence[str],
) -> tuple[str, ...]:
    """Moves with a name of their own, then those of the weapon, then those of the body."""
    return (*(n for n in named if n in clips), *armed, *(n for n in clips if n in extra))
