"""The kinds of game, besides the fight, whose characters can be painted."""

from __future__ import annotations

from spriteforge.fighter import brawl, turns
from spriteforge.fighter.gear import GEAR
from spriteforge.fighter.roles import Book

BOOKS: dict[str, Book] = {"briga_de_rua": brawl.BOOK, "rpg_turnos": turns.BOOK}
PAINTED = ("luta", *BOOKS)
LABELS = {name: label for book in BOOKS.values() for name, label in book.labels.items()}
TRAVEL = {name: speed for book in BOOKS.values() for name, speed in book.travel.items()}
LEAP = {name: height for book in BOOKS.values() for name, height in book.leap.items()}


def item_of(move: str) -> tuple[str, str]:
    """``walk_pe_de_cabra`` -> the move and the thing in the hand; without one the second is empty."""
    for item in sorted(GEAR, key=len, reverse=True):
        if GEAR[item].weapon and move.endswith(f"_{item}"):
            return move.removesuffix(f"_{item}"), item
    return move, ""
