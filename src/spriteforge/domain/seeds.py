"""Seed derivation based on SHA-256, stable across processes and platforms."""

from __future__ import annotations

import hashlib

MAX_SEED = 2**32 - 1


def derive_seed(
    root_seed: int, character_id: str, animation: str = "", direction: str = "",
    frame_index: int = 0,
) -> int:
    payload = "\x1f".join([str(root_seed), character_id, animation, direction, str(frame_index)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:4], "big")
