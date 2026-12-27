"""The chain hangs, trails and stretches."""

import numpy as np
import pytest

from spriteforge.fighter import links

HAND, LONG, FLOOR = (200.0, 200.0), 100.0, 390.0


def test_a_chain_flies_out_straight_when_it_hits() -> None:
    line = links.path(HAND, 0, LONG, links.FLIES, FLOOR)
    assert line[-1][0] - HAND[0] > 0.95 * LONG
    assert abs(line[-1][1] - HAND[1]) < 0.12 * LONG


@pytest.mark.parametrize("angle", [30, 150, 90, -60, 200])
def test_it_falls_when_nothing_pulls_it(angle: float) -> None:
    trailing = links.path(HAND, angle, LONG, links.TRAILS, FLOOR)
    assert trailing[-1][1] > trailing[30][1]  # y grows downwards
    resting = links.path(HAND, angle, LONG, links.HANGS, FLOOR)
    assert resting[:, 1].min() >= HAND[1] - 1
    assert 0.4 * LONG < resting[:, 1].max() - HAND[1] < 0.6 * LONG


def test_it_lies_on_the_floor_and_does_not_sink() -> None:
    line = links.path(HAND, -90, LONG, links.TRAILS, HAND[1] + 30)
    assert line[:, 1].max() <= HAND[1] + 30


def test_the_links_have_as_much_metal_stretched_as_folded() -> None:
    drawn = [np.asarray(links.draw((400, 400), links.path(HAND, 0, LONG, taut, FLOOR), 200.0))
             for taut in (links.HANGS, links.TRAILS, links.FLIES)]
    solid = [int((picture[..., 3] > 128).sum()) for picture in drawn]
    assert min(solid) > 0.75 * max(solid)
