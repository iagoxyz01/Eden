"""Bend a painted pose: in-between drawings, and arms that go where a weapon needs them.

A drawing is taken apart into its body and its two arms. Each piece follows its own bones, so a pose
can move part of the way towards the next one, and an arm of one pose can hang on the body of another.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageFilter

from spriteforge.fighter.assemble import AIRBORNE, MADE_OF, Drawing, layered
from spriteforge.fighter.clips import Hold, Reach, Step
from spriteforge.fighter.hybrid import (
    PARTS,
    Part,
    bare_scraps,
    cut_part,
    enclosed,
    largest,
    near_side,
    part_map,
    turned_head,
    without_arms,
)
from spriteforge.fighter.keyposes import TURNED
from spriteforge.fighter.masks import closed, grow, shrink
from spriteforge.fighter.pairs import LowerPair, lower_pair
from spriteforge.fighter.physique import PHYSIQUES, Physique
from spriteforge.render.raster import Vec
from spriteforge.storage.images import Rgba
from spriteforge.validation.defects import pieces as islands

NEAR, FAR = PARTS.index("arm_near") + 1, PARTS.index("arm_far") + 1
HEAD = PARTS.index("head") + 1
# Poses with arms that nothing covers, from straight to folded.
_NEAR_ARMS = ("strong_2", "hit_high", "spin_1", "kick_end", "idle", "backdash", "taunt")
_FAR_ARMS = ("jab", "hit_high", "backdash", "idle")
_FINGERS = "hit_high"  # the pose of a person whose fingers close as if around a handle
_TEAR = 30.0  # degrees that a drawn leg can turn
_LIFTED = 0.02  # above this, in body heights, a knee is drawn over the belly
_CREASE = 9.0  # degrees that a drawn chest can lean before the clothes tear at the waist
_LEAN = 0.1  # how far a shoulder goes with its arm, in body heights
_FIST = 0.03  # from a wrist to the middle of its fist
_HAND = 0.06  # from a wrist to the knuckles
_SWAY = 0.05  # joints that move less than this take the whole drawing along, uncut
_NO_HAND, _FIST_DRAWN = 12, 0.12  # what a missing hand counts for, and the share that must show
_MOSTLY = 0.88  # of a borrowed arm stays when it is cleaned
_HALF_HIDDEN = 80.0  # an arm with so much of it missing is not used, see ``_gap``
_CRUMBS = 0.0025  # the most that bits floating beside a body cover, in squares of its height
OPEN_FACE = {"pesado": "run2"}  # in his stance a fist lies on the mouth
_COVERED = 0.15  # the share of a head behind an arm from which the head of the stance replaces it
_FAR_LIGHT = 0.78  # the far side lies in the shade
_TIP = 28.0  # degrees between a forearm and the short blade in its fist
_CLAWS = "upper_2"  # the same for creatures
# The poses that give parts to the others.
LENDERS = frozenset({*_NEAR_ARMS, *_FAR_ARMS, _FINGERS, _CLAWS})

# Legs that cover each other cannot unfold far.
FOLDED = {"crouch", "jump_top", "tuck", "guard_low", "rise", "upper_1", "low_jab", "low_kick", "sweep",
          "air_punch", "air_kick", "lying", "fall_1"}


@dataclass
class Layer:
    """Premultiplied pixels, and where their top left corner lies in the picture of the pose."""

    pixels: np.ndarray
    x: int
    y: int
    body: bool = False


@dataclass
class Pieces:
    body: Rgba
    near: Rgba
    far: Rgba
    head: Rgba


class Bone(NamedTuple):
    start: Vec
    end: Vec
    radius: float


class Puppet:
    """All the poses of one fighter, ready to be bent."""

    def __init__(self, drawings: Mapping[str, Drawing], physique: Physique,
                 parts: Mapping[Part, str] | None = None,
                 pieces: dict[str, Pieces] | None = None) -> None:
        self.drawings = drawings
        self.physique = physique
        near, far = ((parts or {}).get(part, physique.name) for part in PARTS[1:3])
        self.twins = near == far  # both arms come from the same kind of body
        # With a lent near arm, the far one is often half hidden in the pose; the fighter had a full one.
        unmixed = {pose: d.unmixed for pose, d in drawings.items() if d.unmixed is not None}
        self.own: Puppet | None = None
        if not self.twins and len(unmixed) == len(drawings) and unmixed.keys() >= LENDERS:
            self.own = Puppet(unmixed, physique)
        self.matched = self.twins or self.own is not None  # the far arm has a hand of its own kind
        self.grip = _CLAWS if PHYSIQUES[near].creature else _FINGERS
        # what is strapped to the far forearm, from the skeleton, the ground point and the scale
        self.shield: Callable[[Mapping[str, Vec], tuple[float, float], float], Layer] | None = None
        self._gaps: dict[tuple[str, bool], float] = {}
        self._hand: tuple[Rgba, Vec, float, Vec] | None = None
        self._heads: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._pieces: dict[str, Pieces] = {} if pieces is None else pieces

    def pieces(self, pose: str) -> Pieces:
        if pose not in self._pieces:
            stood = self.drawings[pose]
            drawing, pack = _painted(stood), stood.pack
            if pack:
                drawing = replace(pack.without, ground=drawing.ground)
            labels = part_map(drawing, self.physique)
            face = None
            if pose not in TURNED:
                h, w = drawing.image.shape[:2]
                face = turned_head(_painted(self._open_face()), self.physique, drawing.joints,
                                   drawing.ground, drawing.scale, (w, h))
                if self.physique.creature and face is not None:  # their own mane or snout is better
                    behind = (face[..., 3] > 128) & np.isin(labels, (NEAR, FAR))
                    if behind.sum() < _COVERED * (face[..., 3] > 128).sum():
                        face = None
            body = without_arms(drawing, self.physique, face)
            halo = _halo(drawing, labels)
            body[halo] = drawing.image[halo]
            body = _without_crumbs(body, _CRUMBS * drawing.scale**2)
            if drawing.under_arms is not None:
                cloth, (x, y) = drawing.under_arms
                below = Image.fromarray(body)
                below.alpha_composite(Image.fromarray(cloth), (
                    round(stood.ground[0] - x), round(stood.ground[1] - y)))
                body = np.array(below)
            skull = labels == HEAD
            if not self.physique.creature:  # a slit that a fist left beside the chin is painted now
                skull |= closed(skull, 11) & (drawing.image[..., 3] < 100) & (body[..., 3] > 200)
            head = _without_crumbs(cut_part(body, skull), _CRUMBS * drawing.scale**2)
            if pack:
                body = layered(pack.under, body, pack.over)
            solid = drawing.image[..., 3] > 0  # the parts go on over the empty background
            arms = [(labels == part) & solid for part in (NEAR, FAR)]
            arms[0] |= bare_scraps(drawing, self.physique, labels) & self._by_near_arm(drawing)
            if drawing.stuff is not None:  # a scrap of the jacket does not move with the arm
                scraps = np.isin(drawing.stuff, [MADE_OF.index(m) for m in ("cloth", "belt", "hair")])
                if not self.physique.creature:  # nor does a chin that a fist is guarding
                    scraps |= _chin(drawing)
                arms = [mask & ~scraps for mask in arms]
            near, far = (_whole(cut_part(drawing.image, largest(mask))) for mask in arms)
            self._pieces[pose] = Pieces(body, near, far, head)
        return self._pieces[pose]

    def _open_face(self) -> Drawing:
        """A pose where no fist hides the mouth."""
        return self.drawings.get(OPEN_FACE.get(self.physique.name, "idle"), self.drawings["idle"])

    @staticmethod
    def _by_near_arm(drawing: Drawing) -> np.ndarray:
        """The pixels around the near upper arm, without the nape."""
        side = near_side(drawing.joints)
        far = _from_line(drawing, drawing.joints[f"shoulder_{side}"], drawing.joints[f"elbow_{side}"])
        nape = _from_line(drawing, drawing.joints["neck"], _ear(drawing.joints))
        return np.asarray((far < 0.1 * drawing.scale) & (far < nape))

    # --- in-between drawings ----------------------------------------------------------
    def between(self, first: str, second: str, t: float) -> dict[str, Vec]:
        """The skeleton part of the way between two poses. Limbs turn instead of shrinking."""
        a, b = self.drawings[first].joints, self.drawings[second].joints
        hips = _mix(_hips(a), _hips(b), t)
        neck = hips + _swing(a["neck"] - _hips(a), b["neck"] - _hips(b), t)
        out = {"neck": neck}
        for side in "rl":
            for root, here, names in ((a["neck"], neck, ("shoulder", "elbow", "wrist")),
                                      (_hips(a), hips, ("hip", "knee", "ankle"))):
                old = b["neck"] if names[0] == "shoulder" else _hips(b)
                top, middle, end = (f"{n}_{side}" for n in names)
                out[top] = here + _mix(a[top] - root, b[top] - old, t)
                upper, lower = _fold([a[n] for n in (top, middle, end)],
                                     [b[n] for n in (top, middle, end)], t)
                out[middle] = out[top] + upper
                out[end] = out[middle] + lower
        out["nose"] = neck + _swing(a["nose"] - a["neck"], b["nose"] - b["neck"], t)
        out["ear_r"] = out["nose"] + _swing(_ear(a) - a["nose"], _ear(b) - b["nose"], t)
        return out

    def draw(self, step: Step, weapon: Weapon | None = None, extra: bool = False) -> Drawing:
        """The drawing of one step, in-between ones too. ``extra`` adds a second pair of arms."""
        pair = lower_pair(step, weapon is not None) if extra else None
        if not step.into:
            joints = self.drawings[step.pose].joints
            if step.hold:
                return self.armed(step.pose, joints, step.hold, weapon, pair)
            if pair or self.shield:
                return self.bend(step.pose, joints, pair)
            return self.drawings[step.pose]
        first, second, t = step.pose, step.into, step.share
        turn = 0.5 + 0.24 * ((second in FOLDED) - (first in FOLDED))
        pose = first if t < turn else second  # the one that bends better
        if pose == "sweep":  # its far arm is out of sight, so it can not come back up
            pose = first if pose == second else second
        if self.physique.name == "gigante" and {first, second} == {"crouch", "upper_1"}:
            pose = "crouch"  # in the other one an arm hides a knee that was never painted
        joints = self.between(first, second, t)
        spread = _turned(self.drawings[pose].joints, joints)
        spread *= max(self.physique.body.bulk, 1)  # thick thighs tear sooner
        if spread > 1:  # legs that cross would tear, so they stay closer to the drawing
            near = t / spread if pose == first else 1 - (1 - t) / spread
            joints = self.between(first, second, near)
        if not any(step.ends):
            made = self.bend(pose, joints, pair)
            return made if {first, second} & AIRBORNE else self._standing(made)
        a, b = step.ends
        a = a or _as_held(self.drawings[first].joints, self.physique, b)
        b = b or _as_held(self.drawings[second].joints, self.physique, a)
        made = self.armed(pose, joints, a.towards(b, t), weapon, pair)
        return made if {first, second} & AIRBORNE else self._standing(made)

    @staticmethod
    def _standing(drawing: Drawing) -> Drawing:
        """Bent legs may end below the floor: the fighter is lifted until the lower foot stands on it."""
        x, y = drawing.ground
        ankles = [drawing.joints[f"ankle_{s}"] for s in "rl"]
        low = 0.0
        for ankle in ankles:
            at = round(x + ankle[0] * drawing.scale)
            r = round(0.06 * drawing.scale)
            band = drawing.image[max(round(y - ankle[1] * drawing.scale), 0):, max(at - r, 0):at + r, 3]
            rows = np.nonzero((band > 128).sum(1) > 3)[0]
            if len(rows):
                low = max(low, round(y - ankle[1] * drawing.scale) + rows[-1] + 1 - y)
        return replace(drawing, ground=(x, y + min(low, 0.12 * drawing.scale))) if low > 1 else drawing

    def bend(self, pose: str, joints: dict[str, Vec], pair: LowerPair | None = None) -> Drawing:
        """A pose moved onto another skeleton."""
        old = self.drawings[pose].joints
        side = near_side(old)
        other = "l" if side == "r" else "r"
        moved = max(float(np.hypot(*(v - old[k])[:2])) for k, v in joints.items())
        if not pair and not self.shield and moved < _SWAY:
            return self._finish([self._body(pose, joints, whole=True)], pose, joints, pair)
        body = self._body(pose, joints)
        layers = [self._limb(pose, joints, other, body), body, self._limb(pose, joints, side, body)]
        return self._finish(layers, pose, joints, pair)

    def armed(self, pose: str, joints: dict[str, Vec], hold: Hold, weapon: Weapon | None,
              pair: LowerPair | None = None) -> Drawing:
        """A pose with its arms somewhere else, and with the fingers closed over a handle."""
        drawing = self.drawings[pose]
        ground, scale = drawing.ground, drawing.scale
        near = near_side(joints)
        far = "l" if near == "r" else "r"
        joints = _leaning(joints, hold.lean, hold.look)
        half = self.physique.body.arm_length / 2
        _drawn_back(joints, near, hold.near, self.physique.body.bulk)
        _aim(joints, near, half, hold.near)
        bow = weapon.bow if weapon else None
        if bow and weapon and hold.two is not None:
            hold = replace(hold, two=_within_reach(joints, far, half, joints[f"wrist_{near}"], hold,
                                                   weapon.length))
        elif weapon and hold.two is not None and not hold.behind:
            # the near arm bends until the far hand gets there too
            way = np.array([math.cos(math.radians(hold.blade)), math.sin(math.radians(hold.blade))])
            for less in np.arange(0.04, 0.33, 0.04):
                goal = joints[f"wrist_{near}"][:2] + way * (hold.two * weapon.length + _FIST)
                if np.hypot(*(goal - joints[f"shoulder_{far}"][:2])) < 2 * half + _LEAN:
                    break
                _aim(joints, near, half, Reach(hold.near.angle, max(hold.near.reach - less, 0.4)))

        def fist(side: str, light: float) -> tuple[Layer, Vec]:
            elbow, wrist = _spots(ground, scale, [joints[f"{n}_{side}"] for n in ("elbow", "wrist")])
            arm = math.degrees(math.atan2(elbow[1] - wrist[1], wrist[0] - elbow[0]))
            # an empty hand follows its arm
            grips = weapon and ((side == near and not bow) or hold.two is not None)
            across = 90 if bow else 0  # a bow stands upright in the fist
            owner = self if side == near else self.own or self
            return owner.hand(wrist, _wrist(arm, hold.blade + across) if grips else arm, light)

        def height(spot: Vec) -> Vec:
            return np.asarray((spot - np.array(ground)) * np.array([1, -1]) / scale)

        free = {k: joints[k] for k in (f"shoulder_{far}", f"elbow_{far}", f"wrist_{far}")}
        hand, middle = fist(near, 1.0)
        way = np.array([math.cos(math.radians(hold.blade)), math.sin(math.radians(hold.blade))])
        held = height(middle)
        both = weapon is not None and hold.two is not None
        helper = None
        if weapon and hold.two is not None:
            goal = held + way * hold.two * weapon.length
            way_there = goal - joints[f"shoulder_{far}"][:2]
            short = float(np.hypot(*way_there)) - 2 * half
            if short > 0:  # the back turns, and the shoulder comes with the arm
                lean = way_there / np.hypot(*way_there) * min(short + 0.01, _LEAN)
                joints[f"shoulder_{far}"] = joints[f"shoulder_{far}"] + np.array([*lean, 0.0])
            _reach(joints, far, half, goal)
            for _ in range(2):  # the fist lies beyond the wrist
                _, spot = fist(far, _FAR_LIGHT)
                _reach(joints, far, half, joints[f"wrist_{far}"][:2] + goal - height(spot))
            helper, spot = fist(far, _FAR_LIGHT)
            if float(np.hypot(*(height(spot) - goal))) > 0.08:  # too far away: it lets go
                both, helper = False, None
                joints.update(free)
        second = None
        if weapon and bow and not both:  # it stays in the hand that carries it
            _aim(joints, far, half, hold.far or _reach_of(joints, far, half))
            elbow, wrist = _spots(ground, scale, [joints[f"{n}_{far}"] for n in ("elbow", "wrist")])
            arm = math.degrees(math.atan2(elbow[1] - wrist[1], wrist[0] - elbow[0]))
            helper, spot = (self.own or self).hand(wrist, _wrist(arm, hold.blade + 90), _FAR_LIGHT)
            second = bow((float(spot[0]), float(spot[1])), hold.blade, scale, 0, False)
        elif weapon and weapon.pair:
            _aim(joints, far, half, hold.far or _reach_of(joints, far, half))
            elbow, wrist = _spots(ground, scale, [joints[f"{n}_{far}"] for n in ("elbow", "wrist")])
            arm = math.degrees(math.atan2(elbow[1] - wrist[1], wrist[0] - elbow[0]))
            way_back = math.cos(math.radians(arm)) < 0
            # forwards along the arm, with the point of a blade raised
            tip = arm if weapon.muzzle is not None else arm + (-_TIP if way_back else _TIP)
            helper, spot = (self.own or self).hand(wrist, _wrist(arm, tip), _FAR_LIGHT)
            second = weapon.draw((float(spot[0]), float(spot[1])), tip, scale)
            second.pixels[..., :3] *= _FAR_LIGHT
            _lay_shaft(joints, "l", height(spot), tip, weapon)
            if weapon.muzzle is not None:
                along = np.array([math.cos(math.radians(tip)), math.sin(math.radians(tip))])
                over = np.array([-along[1], along[0]]) * (1 if along[0] >= 0 else -1)
                end = height(spot) + along * weapon.length * weapon.beyond + over * weapon.muzzle
                joints["blade_l"] = np.array([*end, 0.0])
                joints["aim_l"] = np.array([*(end + along * 0.1), 0.0])
        elif not helper and hold.far:
            _aim(joints, far, half, hold.far)
            helper, _ = fist(far, _FAR_LIGHT)
        body = self._body(pose, joints)
        if helper:
            layers = [self._joined(joints, far, False, ground, scale, not self.matched, body)]
        else:
            layers = [self._limb(pose, joints, far, body)]
        layers[0] = _before_back(layers[0], body, joints, far)
        if second:
            layers.insert(0, second)
        if helper and not both and self.matched:
            layers.append(helper)
        layers.append(body)
        if weapon and bow:
            grip = height(spot)
            if both and hold.two is not None:
                pull = float(np.hypot(*(grip - held)))
                aimed = math.degrees(math.atan2(*(grip - held)[::-1])) if pull > 0.05 else hold.blade
                layers.append(bow((float(middle[0]), float(middle[1])), aimed, scale, pull, hold.nocked))
                way = np.array([math.cos(math.radians(aimed)), math.sin(math.radians(aimed))])
            joints["blade_r"] = joints["bow_r"] = np.array([*(grip + way * 0.03), 0.0])
            joints["aim_r"] = np.array([*(grip + way * 0.13), 0.0])
        elif weapon:
            blade = weapon.draw((float(middle[0]), float(middle[1])), hold.blade, scale)
            layers.insert(0 if hold.behind else len(layers), blade)
            _lay_shaft(joints, "r", held, hold.blade, weapon)
            tip = held + way * weapon.length * weapon.beyond
            if weapon.muzzle is not None:
                over = np.array([-way[1], way[0]]) * (1 if way[0] >= 0 else -1)  # it is mirrored
                tip = tip + over * weapon.muzzle
                joints["aim_r"] = np.array([*(tip + way * 0.1), 0.0])
                if weapon.bolt:
                    joints["bow_r"] = np.array([*tip, 0.0])
            joints["blade_r"] = np.array([*tip, 0.0])
            if not hold.behind and way[0] < -0.17 and way[1] > 0:  # carried on the shoulder
                layers.append(self._body(pose, joints, head=True))  # the face stays in sight
        if helper and both:
            layers.append(helper if self.matched else layers.pop(0 if not hold.behind else 1))
        layers += [self.arm(joints, near, True, ground, scale), hand]
        if joints[f"elbow_{near}"][0] < joints[f"shoulder_{near}"][0] - half * 0.5:
            layers.append(self._body(pose, joints, head=True))  # drawn back, it passes behind the chin
        return self._finish(layers, pose, joints, pair)

    def _finish(
        self, layers: list[Layer], pose: str, joints: dict[str, Vec], pair: LowerPair | None,
    ) -> Drawing:
        """Lay the layers over each other, with a second pair of arms below the first if asked."""
        drawing = self.drawings[pose]
        body = next(i for i, layer in enumerate(layers) if layer.body)
        ys, xs = np.nonzero(layers[body].pixels[::8, ::8, 3] > 128)
        centre = (float(xs.mean()) * 8 + layers[body].x, float(ys.mean()) * 8 + layers[body].y)
        if pair:
            spine = joints["neck"] - _hips(joints)
            near = near_side(joints)
            half = self.physique.body.arm_length / 2
            tilt = math.degrees(math.atan2(spine[1], spine[0])) - 90
            for side, rest in (("l" if near == "r" else "r", Reach(-14, .82)), (near, Reach(-38, .74))):
                lower = dict(joints)
                names = [f"{n}_{side}" for n in ("shoulder", "elbow", "wrist")]
                lower[names[0]] = joints[names[0]] - spine * 0.24
                way = joints[names[2]] - joints[names[0]]
                angle = (math.degrees(math.atan2(way[1], way[0])) - 32 - tilt - rest.angle + 180) % 360
                upper = Reach(rest.angle + tilt + angle - 180,
                              min(float(np.hypot(*way[:2])) / (2 * half), .98))
                own = Reach(rest.angle + tilt, rest.reach).towards(upper, pair.follow)
                first, second = (ends[side != near] if ends else own
                                 for ends in (pair.first, pair.second))
                _aim(lower, side, half, first.towards(second, pair.share))
                own_hand = side != near and not self.twins  # the arm of another animal
                limbs = [self.arm(lower, side, side == near, drawing.ground, drawing.scale, own_hand,
                                  tidy=True)]
                if not own_hand:
                    elbow, wrist = _spots(drawing.ground, drawing.scale, [lower[n] for n in names[1:]])
                    turn = math.degrees(math.atan2(elbow[1] - wrist[1], wrist[0] - elbow[0]))
                    limbs.append(self.hand(wrist, turn, 1.0 if side == near else _FAR_LIGHT)[0])
                at = body + 1 if side == near else 0
                layers[at:at] = limbs
                body += len(limbs) if side != near else 0
        if self.shield:  # over the far arm, and behind the body and what the near hand holds
            layers.insert(body, self.shield(joints, drawing.ground, drawing.scale))
        return _flat(layers, drawing, joints, centre)

    def _limb(self, pose: str, joints: Mapping[str, Vec], side: str, body: Layer) -> Layer:
        """An arm of the pose itself, or one that fits better."""
        drawing = self.drawings[pose]
        names = [f"{n}_{side}" for n in ("shoulder", "elbow", "wrist")]
        old, new = [drawing.joints[n] for n in names], [joints[n] for n in names]
        near = near_side(drawing.joints) == side
        strain = _strain(old, new)
        torn = self._gap(pose, near) > _HALF_HIDDEN and strain > 12  # what covered it moves away
        if not torn and strain <= 45:
            art = self.pieces(pose).near if near else self.pieces(pose).far
            own = chain(art, _spots(drawing.ground, drawing.scale, old),
                        _spots(drawing.ground, drawing.scale, new))
            if _touches(own, body, drawing.scale):
                return own
        return self._joined(joints, side, near, drawing.ground, drawing.scale, True, body)

    def _joined(self, joints: Mapping[str, Vec], side: str, near: bool, ground: tuple[float, float],
                scale: float, hand: bool, body: Layer) -> Layer:
        """An arm of another pose. Its shoulder moves in until it meets the body."""
        first = None
        for closer in (0.0, 0.03, 0.06, 0.09):
            moved = dict(joints)
            way = joints["neck"] - joints[f"shoulder_{side}"]
            way = way / max(float(np.hypot(*way[:2])), 1e-6)
            moved[f"shoulder_{side}"] = joints[f"shoulder_{side}"] + way * closer
            layer = self.arm(moved, side, near, ground, scale, hand)
            if _touches(layer, body, scale):
                return layer
            first = first or layer
        assert first
        return first

    def _body(self, pose: str, joints: Mapping[str, Vec], head: bool = False,
              whole: bool = False) -> Layer:
        """The body without its arms, or its head. Every pixel follows the bones close to it."""
        drawing, pieces = self.drawings[pose], self.pieces(pose)
        art = pieces.head if head else drawing.image if whole else pieces.body
        old, new = _bones(drawing.joints, self.physique), _bones(joints, self.physique)
        if all(np.allclose(a.start, b.start, atol=1e-4) and np.allclose(a.end, b.end, atol=1e-4)
               for a, b in zip(old, new, strict=True)):
            pre = art.astype(np.float32)
            pre[..., :3] *= pre[..., 3:] / 255
            return Layer(pre, 0, 0, not head)
        if not head and (kicked := self._kicked(pose)) is not None:
            # a foot at the chin does not pull the jaw along when it leaves
            apart, legs = kicked
            others = [i for i in range(len(old)) if i != 1]  # all bones but the one of the head
            rest, face = (
                self._bent(np.where(shown[..., None], art, 0).astype(np.uint8), drawing,
                           [old[i] for i in bones], [new[i] for i in bones])
                for shown, bones in ((~grow(apart, 5) | legs, others),
                                     (grow(apart, 13) & ~legs, [0, 1])))
            covered = 1 - face.pixels[..., 3:] / 255
            return Layer(rest.pixels * covered + face.pixels, rest.x, rest.y, True)
        return replace(self._bent(art, drawing, old, new), body=not head)

    def _kicked(self, pose: str) -> tuple[np.ndarray, np.ndarray] | None:
        """The head and the legs of a pose where a foot touches the face."""
        if pose not in self._heads:
            drawing = self.drawings[pose]
            labels, solid = part_map(drawing, self.physique), drawing.image[..., 3] > 100
            face, legs = (solid & (labels == PARTS.index(n) + 1) for n in ("head", "legs"))
            self._heads[pose] = (face, legs) if (grow(face, 5) & legs).any() else None
        return self._heads[pose]

    @staticmethod
    def _bent(art: Rgba, drawing: Drawing, old: list[Bone], new: list[Bone]) -> Layer:
        """A picture whose every pixel follows the bones close to it."""
        origin, scale, step, pad = drawing.ground, drawing.scale, 6, 72  # a coarse grid is enough
        size = (art.shape[1] + 2 * pad, art.shape[0] + 2 * pad)
        y, x = np.mgrid[0:size[1] + step:step, 0:size[0] + step:step].astype(np.float32) - pad
        px, py = (x - origin[0]) / scale, (origin[1] - y) / scale
        total = np.zeros_like(px)
        sx, sy = np.zeros_like(px), np.zeros_like(px)
        for a, b in zip(old, new, strict=True):
            way = b.end - b.start
            length = max(float(np.hypot(*way)), 1e-4)
            u = way / length
            along = (px - b.start[0]) * u[0] + (py - b.start[1]) * u[1]
            across = -(px - b.start[0]) * u[1] + (py - b.start[1]) * u[0]
            out = np.maximum(np.maximum(-along, along - length), 0)
            far = np.maximum(np.hypot(out, across) / b.radius, 0.15)
            weight = far ** -4
            back = a.end - a.start
            before = max(float(np.hypot(*back)), 1e-4)
            v = back / before
            share = np.clip(along / length, 0, 1) * before + np.where(
                along < 0, along, np.maximum(along - length, 0))
            sx += weight * (a.start[0] + share * v[0] - across * v[1])
            sy += weight * (a.start[1] + share * v[1] + across * v[0])
            total += weight
        sx, sy = origin[0] + sx / total * scale, origin[1] - sy / total * scale
        full = [np.asarray(Image.fromarray(m).transform(
            size, Image.Transform.AFFINE, (1 / step, 0, 0.5 - 0.5 / step, 0, 1 / step, 0.5 - 0.5 / step),
            Image.Resampling.BILINEAR)) for m in (sx, sy)]
        return Layer(sample(art, full[0], full[1]), -pad, -pad)

    # --- arms of other poses ----------------------------------------------------------
    def arm(self, joints: Mapping[str, Vec], side: str, near: bool, ground: tuple[float, float],
            scale: float, hand: bool = False, tidy: bool = False) -> Layer:
        """An arm from the pose whose elbow is bent the most alike, with or without a hand."""
        if not near and self.own is not None:
            return self.own.arm(joints, side, near, ground, scale, hand, tidy)
        goal = [joints[f"{n}_{side}"] for n in ("shoulder", "elbow", "wrist")]
        bend = _bend(goal)

        def bones(pose: str) -> list[Vec]:
            at = self.drawings[pose].joints
            own = near_side(at) if near else "l" if near_side(at) == "r" else "r"
            return [at[f"{n}_{own}"] for n in ("shoulder", "elbow", "wrist")]

        want = float(np.hypot(*(goal[2] - goal[1])[:2]))

        def short(arm: list[Vec]) -> float:  # it would not reach the hand
            return 300 * max(0.8 - float(np.hypot(*(arm[2] - arm[1])[:2])) / max(want, 1e-4), 0)

        lit = near or not self.twins
        if not near and self.twins:  # the near arm is never half hidden, so it plays the far one too
            near = True
        best = min(_NEAR_ARMS if near else _FAR_ARMS,
                   key=lambda p: _strain(bones(p), goal) + self._gap(p, near) + short(bones(p)))
        drawing = self.drawings[best]
        art = self.pieces(best).near if near else self.pieces(best).far
        source = _spots(drawing.ground, drawing.scale, bones(best))
        source[2] = _drawn_wrist(art, source[1], source[2], drawing.scale)
        art = _slim(art, source, 0.075 * self.physique.body.bulk * drawing.scale)
        if tidy or self.twins:
            clean = _without_slivers(art, round(0.014 * drawing.scale))
            # the bones of a skeleton are as thin as a scrap
            if tidy or (clean[..., 3] > 128).sum() > _MOSTLY * (art[..., 3] > 128).sum():
                art = clean
        if not hand or self.twins:
            art = _cut_beyond(art, source, 0.012 * drawing.scale)
        art[~largest(art[..., 3] > 60)] = 0  # what was cut off along the way does not fly beside it
        spots = _spots(ground, scale, goal)
        layer = chain(art, source, spots, flip=bend * _bend(bones(best)) < 0)
        if hand and self.twins:  # drawn hands lie before a chin or a chest; this one is always whole
            way = spots[2] - spots[1]
            fist, _ = self.hand(spots[2], math.degrees(math.atan2(-way[1], way[0])))
            layer = _over(layer, fist)
        if not lit:
            layer.pixels[..., :3] *= _FAR_LIGHT
        return layer

    def _gap(self, pose: str, near: bool) -> float:
        """How far an arm is from whole: parts that something covered, and bits of a head or belly."""
        if (pose, near) not in self._gaps:
            drawing = self.drawings[pose]
            side = near_side(drawing.joints)
            side = side if near else "l" if side == "r" else "r"
            shoulder, elbow, wrist = _spots(drawing.ground, drawing.scale, [
                drawing.joints[f"{n}_{side}"] for n in ("shoulder", "elbow", "wrist")])
            art = self.pieces(pose).near if near else self.pieces(pose).far
            missing = 0
            for a, b, sides in ((shoulder, elbow, (0.0,)), (elbow, wrist, (-0.018, 0.0, 0.018))):
                across = np.array([a[1] - b[1], b[0] - a[0]]) / max(float(np.hypot(*(b - a))), 1e-6)
                for off in sides:
                    line = a + (b - a) * np.linspace(0, 0.9, 20)[:, None] + across * off * drawing.scale
                    x, y = np.round(line).astype(int).T
                    inside = (y >= 0) & (y < art.shape[0]) & (x >= 0) & (x < art.shape[1])
                    drawn = np.zeros(20, bool)
                    drawn[inside] = art[y[inside], x[inside], 3] > 128
                    missing += int((~drawn).sum())
                    if b is elbow:  # without its shoulder an arm floats beside the body
                        missing += 4 * int((~drawn[:6]).sum())
                    elif not off:  # and the hand floats beside an arm that ends too soon
                        missing += 6 * int((~drawn[14:]).sum())
            knuckles = wrist + (wrist - elbow) / max(float(np.hypot(*(wrist - elbow))), 1e-6) * (
                0.5 * _HAND * drawing.scale)
            x, y = np.round(knuckles).astype(int)
            r = round(0.5 * _HAND * drawing.scale)
            fist = art[max(y - r, 0):max(y + r, 0), max(x - r, 0):max(x + r, 0), 3] > 128
            if fist.sum() < _FIST_DRAWN * (2 * r) ** 2:  # the other arm or the chin took the hand
                missing += _NO_HAND
            strange = 0.0
            if self.physique.creature:  # one hide all over; people have sleeves and bandages
                hide = art[::4, ::4][art[::4, ::4, 3] > 200][:, :3].astype(float)
                hide = hide[hide.max(1) > 70]
                tone = hide / (hide.sum(1, keepdims=True) + 1)
                if len(tone):
                    strange = float((np.abs(tone - np.median(tone, 0)).max(1) > 0.09).mean())
            self._gaps[pose, near] = 8.0 * missing + 250 * strange
        return self._gaps[pose, near]

    def hand(self, at: Vec, angle: float, light: float = 1.0) -> tuple[Layer, Vec]:
        """A closed hand whose wrist lies at ``at``, and the middle of its fist."""
        if self._hand is None:
            drawing = self.drawings[self.grip]
            side = near_side(drawing.joints)
            elbow, wrist = _spots(drawing.ground, drawing.scale,
                                  [drawing.joints[f"{n}_{side}"] for n in ("elbow", "wrist")])
            near = self.pieces(self.grip).near
            wrist = _drawn_wrist(near, elbow, wrist, drawing.scale)
            self._hand = _only_hand(near, elbow, wrist, 0.02 * drawing.scale)
        art, wrist, heading, middle = self._hand
        turn = heading - math.radians(angle)  # y points down in a picture
        c, s = math.cos(turn), math.sin(turn)
        rotation = np.array([[c, -s], [s, c]])
        inverse = rotation.T
        start = wrist - inverse @ at
        reach = round(float(np.hypot(*art.shape[:2])))
        x0, y0 = int(at[0]) - reach, int(at[1]) - reach
        y, x = np.mgrid[y0:y0 + 2 * reach, x0:x0 + 2 * reach].astype(np.float32)
        pixels = sample(art, inverse[0, 0] * x + inverse[0, 1] * y + start[0],
                        inverse[1, 0] * x + inverse[1, 1] * y + start[1])
        pixels[..., :3] *= light
        return Layer(pixels, x0, y0), at + rotation @ (middle - wrist)


class Weapon(NamedTuple):
    length: float  # body heights
    beyond: float  # the share of it that lies in front of the hand
    draw: Callable[[tuple[float, float], float, float], Layer]
    pair: bool = False  # the far hand has one too
    muzzle: float | None = None  # of a gun: how far its barrel lies above the hand, in body heights
    # a bow has another shape in every hold: hand on the string, direction, scale, pull, arrow on it
    bow: Callable[[tuple[float, float], float, float, float, bool], Layer] | None = None
    bolt: bool = False  # a crossbow: what leaves the muzzle is an arrow, without fire


def _lay_shaft(joints: dict[str, Vec], side: str, held: Vec, angle: float, weapon: Weapon) -> None:
    """Both ends of a weapon, so that nothing bends it later."""
    way = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))]) * weapon.length
    joints[f"shaft_{side}"] = np.array([*(held - way * (1 - weapon.beyond)), 0.0])
    joints[f"point_{side}"] = np.array([*(held + way * weapon.beyond), 0.0])


def _as_held(joints: Mapping[str, Vec], physique: Physique, other: Hold | None) -> Hold:
    """The arms of a drawing in the terms of a hold, so that they can move to one."""
    near = near_side(joints)

    def reach(side: str, goal: Reach | None) -> Reach:
        way = joints[f"wrist_{side}"][:2] - joints[f"shoulder_{side}"][:2]
        angle = math.degrees(math.atan2(way[1], way[0]))
        angle = angle - 360 if angle > 165 else angle
        if goal:
            angle += 360 * round((goal.angle - angle) / 360)
        return Reach(angle, min(float(np.hypot(*way)) / physique.body.arm_length, 0.98))

    far = "l" if near == "r" else "r"
    return Hold(reach(near, other.near if other else None), other.blade if other else 0,
                far=reach(far, other.far) if other and other.far else None)


def _reach_of(joints: Mapping[str, Vec], side: str, half: float) -> Reach:
    """Where an arm already is, in the terms of a hold."""
    way = joints[f"wrist_{side}"][:2] - joints[f"shoulder_{side}"][:2]
    return Reach(math.degrees(math.atan2(way[1], way[0])),
                 min(float(np.hypot(*way)) / (2 * half), 0.98))


def _leaning(joints: Mapping[str, Vec], degrees: float, look: float = 0) -> dict[str, Vec]:
    """The same pose with the back bent forwards from the hips. The head keeps looking ahead."""
    out = dict(joints)
    if not degrees and not look:
        return out
    base = _hips(joints)

    def turn(way: Vec, by: float) -> Vec:
        a = -math.radians(by)
        return np.array([way[0] * math.cos(a) - way[1] * math.sin(a),
                         way[0] * math.sin(a) + way[1] * math.cos(a), way[2]])

    for k, v in joints.items():
        if k.startswith(("shoulder", "elbow", "wrist")) or k == "neck":
            out[k] = base + turn(v - base, degrees)
    for k, v in joints.items():
        if k.startswith(("nose", "eye", "ear")):
            out[k] = out["neck"] + turn(v - joints["neck"], degrees * 0.35 - look)
    return out


def _halo(drawing: Drawing, labels: np.ndarray) -> np.ndarray:
    """What floats over a head on purpose: a piece of it that touches nothing and has a hole."""
    solid = drawing.image[..., 3] > 0
    marks, sizes = islands(solid)
    out = np.zeros_like(solid)
    if len(sizes) < 2:
        return out
    for i in np.flatnonzero((sizes > _CRUMBS * drawing.scale**2) & (sizes < sizes.max())):
        one = marks == i + 1
        if (labels[one] == HEAD).mean() > 0.6 and enclosed(one).any():
            out |= one
    return out


def _without_crumbs(body: Rgba, most: float) -> Rgba:
    """The body without the small bits that float beside it: what is left of an arm that is gone."""
    small = np.asarray(Image.fromarray(body[..., 3]).reduce(3)) > 8
    marks, sizes = islands(small)
    if len(sizes) < 2:
        return body
    crumb = np.concatenate([[False], (sizes * 9 < most) & (sizes < sizes.max())])[marks]
    gone = crumb.repeat(3, 0).repeat(3, 1)[: body.shape[0], : body.shape[1]]
    out = body.copy()
    out[gone] = 0
    return out


def _aim(joints: dict[str, Vec], side: str, half: float, goal: Reach) -> None:
    way = math.radians(goal.angle)
    _reach(joints, side, half, joints[f"shoulder_{side}"][:2] + np.array(
        [math.cos(way), math.sin(way)]) * goal.reach * 2 * half, goal.elbow)


def _drawn_back(joints: dict[str, Vec], side: str, goal: Reach, bulk: float) -> None:
    """An arm drawn back takes its shoulder along, or the upper arm would lie across the chest."""
    ahead = float(joints[f"shoulder_{side}"][0] - joints["neck"][0])
    back = min(max(-1.5 * math.cos(math.radians(goal.angle)), 0.0), 1.0)
    if 0 < ahead < 0.12 and joints["nose"][0] > _ear(joints)[0]:  # not of a back that is turned
        joints[f"shoulder_{side}"] = joints[f"shoulder_{side}"] - np.array(
            [back * (ahead + 0.035 * bulk), 0.0, 0.0])


def _within_reach(
    joints: Mapping[str, Vec], far: str, half: float, hand: Vec, hold: Hold, length: float,
) -> float:
    """How far a bow can stand from the hand on its string, in arrow lengths, for the other arm."""
    assert hold.two is not None
    way = np.array([math.cos(math.radians(hold.blade)), math.sin(math.radians(hold.blade))])
    for two in np.arange(hold.two, 0.15, -0.03):
        goal = hand[:2] + way * (two * length + _FIST)
        if np.hypot(*(goal - joints[f"shoulder_{far}"][:2])) < 2 * half + _LEAN:
            return float(two)
    return min(hold.two, 0.2)


def _reach(
    joints: dict[str, Vec], side: str, half: float, goal: Vec, bend: float = -1,
) -> None:
    """Bend an arm so that its wrist gets to a point, with the elbow below, or above it with 1."""
    shoulder = joints[f"shoulder_{side}"]
    way = goal - shoulder[:2]
    far = min(max(float(np.hypot(*way)), 0.2 * half), 1.98 * half)
    angle = math.atan2(way[1], way[0])
    open_by = math.acos(far / (2 * half))
    depth = shoulder[2]
    along = np.array([math.cos(angle), math.sin(angle)])
    up = np.array([-along[1], along[0]])
    wrist = shoulder[:2] + along * far
    elbow = shoulder[:2] + along * far / 2 + up * bend * half * math.sin(open_by)
    joints[f"elbow_{side}"] = np.array([*elbow, depth])
    joints[f"wrist_{side}"] = np.array([*wrist, depth])


def _wrist(arm: float, blade: float) -> float:
    """The direction of a hand that holds a handle: across it, as far as a wrist can turn."""
    turns = [(blade + square - arm + 180) % 360 - 180 for square in (90, -90)]
    return arm + max(-50.0, min(50.0, min(turns, key=abs)))


# --- bones -------------------------------------------------------------------------------------
def _before_back(arm: Layer, body: Layer, joints: Mapping[str, Vec], side: str) -> Layer:
    """The far arm without what shows behind the back, when it reaches forwards from its shoulder."""
    neck, hips = joints["neck"][:2], _hips(joints)[:2]
    up = (neck - hips) / max(float(np.hypot(*(neck - hips))), 1e-6)
    way = 1 if joints["nose"][0] >= joints["neck"][0] else -1
    ahead = np.array([up[1], -up[0]]) * way
    bones = ("wrist",) if up[0] * way < -0.3 else ("elbow", "wrist")  # leaning back, the chest hides it
    if min(float((joints[f"{n}_{side}"][:2] - hips) @ ahead) for n in bones) < 0:
        return arm
    h, w = arm.pixels.shape[:2]
    rows, first = np.arange(h) + arm.y - body.y, arm.x - body.x
    there = (rows >= 0) & (rows < body.pixels.shape[0])
    solid = np.zeros((h, body.pixels.shape[1]), np.float32)
    solid[there] = body.pixels[rows[there], :, 3] / 255
    line = solid if way > 0 else solid[:, ::-1]
    behind = np.maximum.accumulate(line, 1)  # how much of the body there is up to here, from the back
    behind[line.max(1) < 0.5] = 1  # beside no body, such as a raised fist
    behind = behind if way > 0 else behind[:, ::-1]
    keep = behind[:, np.clip(np.arange(w) + first, 0, solid.shape[1] - 1)]
    return replace(arm, pixels=arm.pixels * keep[..., None])


def _hips(joints: Mapping[str, Vec]) -> Vec:
    return np.asarray((joints["hip_r"] + joints["hip_l"]) / 2)


def _ear(joints: Mapping[str, Vec]) -> Vec:
    ears = [joints[k] for k in ("ear_r", "ear_l") if k in joints]
    return np.asarray(sum(ears) / len(ears))


def _mix(a: Vec, b: Vec, t: float) -> Vec:
    return np.asarray(a + (b - a) * t)


def _swing(a: Vec, b: Vec, t: float) -> Vec:
    """Turn one bone into another along the shorter way."""
    start, end = (math.atan2(float(v[1]), float(v[0])) for v in (a, b))
    turn = (end - start + math.pi) % (2 * math.pi) - math.pi
    long = float(np.hypot(*a[:2])) * (1 - t) + float(np.hypot(*b[:2])) * t
    angle = start + turn * t
    return np.array([long * math.cos(angle), long * math.sin(angle), a[2] + (b[2] - a[2]) * t])


def _fold(a: Sequence[Vec], b: Sequence[Vec], t: float) -> tuple[Vec, Vec]:
    """Both bones of a limb on the way from one pose to another. A limb swings past the front."""
    out: list[Vec] = []
    turns = []
    for limb in (a, b):
        upper = limb[1] - limb[0]
        angle = math.degrees(math.atan2(upper[1], upper[0]))
        turns.append((angle - 360 if angle > 165 else angle, _bend(limb)))
    (up_a, bend_a), (up_b, bend_b) = turns
    if abs(bend_b - bend_a) > 180:
        bend_b += math.copysign(360, bend_a - bend_b)
    angle = up_a + (up_b - up_a) * t
    for i, turn in ((0, 0.0), (1, bend_a + (bend_b - bend_a) * t)):
        one, two = a[i + 1] - a[i], b[i + 1] - b[i]
        long = float(np.hypot(*one[:2])) * (1 - t) + float(np.hypot(*two[:2])) * t
        way = math.radians(angle + turn)
        out.append(np.array([long * math.cos(way), long * math.sin(way),
                             one[2] + (two[2] - one[2]) * t]))
    return out[0], out[1]


def _turned(a: Mapping[str, Vec], b: Mapping[str, Vec]) -> float:
    """How far the legs and the chest turn between two skeletons; above 1 the drawing would tear."""
    bones = [(f"{start}_{side}", f"{end}_{side}", _TEAR)
             for start, end in (("hip", "knee"), ("knee", "ankle")) for side in "rl"]
    worst = 0.0
    for start, end, most in (*bones, ("hip_r", "neck", _CREASE), ("hip_l", "neck", _CREASE)):
        one, two = (j[end] - j[start] for j in (a, b))
        turn = math.degrees(math.atan2(two[1], two[0]) - math.atan2(one[1], one[0]))
        if start[:3] == "hip" and end != "neck" and max(one[1], two[1]) > _LIFTED:
            most = most * 0.45  # a thigh drawn over the belly takes the shirt along
        worst = max(worst, abs((turn + 180) % 360 - 180) / most)
    return worst


def _strain(old: Sequence[Vec], new: Sequence[Vec]) -> float:
    """How much a drawn arm must be bent and stretched to fit other bones."""
    out = abs(abs(_bend(old)) - abs(_bend(new)))
    for i in (0, 1):
        long = [max(float(np.hypot(*(limb[i + 1] - limb[i])[:2])), 0.02) for limb in (old, new)]
        out += 70 * abs(math.log(long[1] / long[0]))
    return out


def _bend(arm: Sequence[Vec]) -> float:
    """How far an elbow is bent, in degrees. Positive when the forearm turns up from the front."""
    upper, fore = arm[1] - arm[0], arm[2] - arm[1]
    turn = math.degrees(math.atan2(fore[1], fore[0]) - math.atan2(upper[1], upper[0]))
    return (turn + 180) % 360 - 180


def _painted(drawing: Drawing) -> Drawing:
    """A drawing with its joints where they were painted, before its soles met the ground."""
    x, y = drawing.ground
    return replace(drawing, ground=(x, y - drawing.sunk), sunk=0.0)


def _bones(joints: Mapping[str, Vec], physique: Physique) -> list[Bone]:
    """The bones of the body without its arms. A planted foot keeps flat on the floor."""
    at = {k: np.asarray(v[:2], np.float64) for k, v in joints.items()}
    hips, bulk = _hips(joints)[:2], physique.body.bulk
    head = _ear(joints)[:2]
    face = at["nose"] - head
    face = face / max(float(np.hypot(*face)), 1e-6)
    out = [Bone(hips, at["neck"], .085 * bulk),
           Bone(head - face * 0.03, at["nose"] + face * (physique.snout + 0.01), .075)]
    for side in "rl":
        hip, knee, ankle = (at[f"{j}_{side}"] for j in ("hip", "knee", "ankle"))
        shin = (ankle - knee) / max(float(np.hypot(*(ankle - knee))), 1e-6)
        lifted = min(max((ankle[1] - 0.06) / 0.08, 0.0), 1.0)
        toes = np.array([1.0, 0.0]) * (1 - lifted) + np.array([-shin[1], shin[0]]) * lifted
        toes = toes / max(float(np.hypot(*toes)), 1e-6)
        sole = ankle + (np.array([0.0, -1.0]) * (1 - lifted) + shin * lifted) * 0.035
        out += [Bone(hip, knee, .06 * bulk), Bone(knee, ankle, .05 * bulk),
                Bone(sole, sole + toes * 0.09, .05 * max(bulk, 1))]
    return out


def _spots(ground: tuple[float, float], scale: float, points: Sequence[Vec]) -> list[Vec]:
    return [np.array([ground[0] + float(p[0]) * scale, ground[1] - float(p[1]) * scale])
            for p in points]


# --- pixels ------------------------------------------------------------------------------------
def sample(art: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Premultiplied pixels of ``art`` at any spot, smooth between them and empty outside."""
    h, w = art.shape[:2]
    out = np.zeros((*x.shape, 4), np.float32)
    inside = (x > -1) & (y > -1) & (x < w) & (y < h)
    if not inside.any():
        return out
    pad = np.zeros((h + 2, w + 2, 4), np.float32)
    pad[1:-1, 1:-1] = art
    pad[..., :3] *= pad[..., 3:] / 255
    fx, fy = x[inside] + 1, y[inside] + 1
    # a spot just inside the edge can round up to the edge itself
    ix, iy = np.minimum(fx.astype(np.intp), w), np.minimum(fy.astype(np.intp), h)
    tx, ty = (fx - ix)[:, None], (fy - iy)[:, None]
    flat, row = pad.reshape(-1, 4), w + 2
    at = iy * row + ix
    out[inside] = ((flat[at] * (1 - tx) + flat[at + 1] * tx) * (1 - ty)
                   + (flat[at + row] * (1 - tx) + flat[at + row + 1] * tx) * ty)
    return out


def chain(art: Rgba, old: Sequence[Vec], new: Sequence[Vec], flip: bool = False) -> Layer:
    """Bend a drawn arm. The seam at the elbow is spread over the width of the arm."""
    reach = 0.55 * float(np.hypot(*(old[1] - old[0]))) + 8
    x0, y0 = (int(v - reach) for v in np.min(new, 0))
    x1, y1 = (int(v + reach) for v in np.max(new, 0))
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    found, ways = [], []
    for (a, b), (c, d) in ((old[:2], new[:2]), (old[1:], new[1:])):
        before, after = float(np.hypot(*(b - a))), float(np.hypot(*(d - c)))
        v, u = (b - a) / max(before, 1e-4), (d - c) / max(after, 1e-4)
        side = -1.0 if flip else 1.0
        along = (x - c[0]) * u[0] + (y - c[1]) * u[1]
        across = (-(x - c[0]) * u[1] + (y - c[1]) * u[0]) * side
        ratio = min(max(before / max(after, 1e-4), 0.6), 1.5)
        along = np.where((along > 0) & (along < after), along * before / max(after, 1e-4), np.where(
            along <= 0, along, before + (along - after))) if 0.6 < ratio < 1.5 else along * ratio
        found.append((a[0] + along * v[0] - across * v[1], a[1] + along * v[1] + across * v[0]))
        ways.append(u)
    middle = ways[0] + ways[1]
    long = float(np.hypot(*middle))
    middle = middle / long if long > 0.2 else ways[1]
    soft = 0.09 * float(np.hypot(*(old[1] - old[0]))) + 6
    share = np.clip(((x - new[1][0]) * middle[0] + (y - new[1][1]) * middle[1]) / soft * 0.5 + 0.5, 0, 1)
    share = share * share * (3 - 2 * share)
    made = sample(art, found[0][0] * (1 - share) + found[1][0] * share,
                  found[0][1] * (1 - share) + found[1][1] * share)
    seen = made[..., 3] > 60
    arm = largest(seen)
    made[(seen & ~arm) | ~grow(arm, 5)] = 0  # an arm that unfolds shows bits of itself twice
    return Layer(made, x0, y0)


def _over(below: Layer, above: Layer) -> Layer:
    """Two layers as one."""
    x0, y0 = min(below.x, above.x), min(below.y, above.y)
    x1 = max(layer.x + layer.pixels.shape[1] for layer in (below, above))
    y1 = max(layer.y + layer.pixels.shape[0] for layer in (below, above))
    out = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    for layer in (below, above):
        h, w = layer.pixels.shape[:2]
        spot = out[layer.y - y0:layer.y - y0 + h, layer.x - x0:layer.x - x0 + w]
        spot *= 1 - layer.pixels[..., 3:] / 255
        spot += layer.pixels
    return Layer(out, x0, y0)


def _from_line(drawing: Drawing, start: Vec, end: Vec) -> np.ndarray:
    """How far every pixel is from a line between two joints."""
    a, b = _spots(drawing.ground, drawing.scale, [start, end])
    y, x = np.mgrid[: drawing.image.shape[0], : drawing.image.shape[1]]
    way = b - a
    share = np.clip(((x - a[0]) * way[0] + (y - a[1]) * way[1]) / max(float(way @ way), 1.0), 0, 1)
    return np.asarray(np.hypot(x - a[0] - share * way[0], y - a[1] - share * way[1]))


def _chin(drawing: Drawing) -> np.ndarray:
    """The pixels that are closer to the mouth than to a hand, and not on a raised arm."""
    y, x = np.mgrid[: drawing.image.shape[0], : drawing.image.shape[1]]
    at = _spots(drawing.ground, drawing.scale,
                [drawing.joints[n] for n in ("nose", "wrist_r", "wrist_l", "elbow_r", "elbow_l")])
    mouth, right, left, *elbows = at
    hands = [w + (w - e) * 0.3 for w, e in zip((right, left), elbows, strict=True)]
    nose = np.hypot(x - mouth[0], y - mouth[1] - 0.02 * drawing.scale)
    near = np.minimum(*(np.hypot(x - h[0], y - h[1]) for h in hands))
    side = near_side(drawing.joints)
    shoulder, elbow, wrist = (drawing.joints[f"{n}_{side}"] for n in ("shoulder", "elbow", "wrist"))
    if wrist[1] > drawing.joints["nose"][1] + 0.1:
        near = np.minimum(near, _from_line(drawing, shoulder, elbow))
        near = np.minimum(near, _from_line(drawing, elbow, wrist))
    return np.asarray((nose < 0.07 * drawing.scale) & (near > 0.045 * drawing.scale))


def _whole(limb: Rgba) -> Rgba:
    """A limb without specks that only a thread of ink held."""
    solid = np.asarray(Image.fromarray(limb[..., 3]).filter(ImageFilter.BoxBlur(2))) > 150
    core = np.asarray(Image.fromarray(largest(solid)).convert("L").filter(ImageFilter.BoxBlur(4))) > 0
    out = limb.copy()
    out[~core] = 0
    out[~largest(out[..., 3] > 90)] = 0
    return out


def _touches(limb: Layer, body: Layer, scale: float) -> bool:
    """Whether a limb overlaps the body enough to look as if it grew there."""
    x0, y0 = max(limb.x, body.x), max(limb.y, body.y)
    x1 = min(limb.x + limb.pixels.shape[1], body.x + body.pixels.shape[1])
    y1 = min(limb.y + limb.pixels.shape[0], body.y + body.pixels.shape[0])
    if x1 <= x0 or y1 <= y0:
        return False
    one, two = (layer.pixels[y0 - layer.y:y1 - layer.y, x0 - layer.x:x1 - layer.x, 3] > 128
                for layer in (limb, body))
    return int((one & two).sum()) > (0.02 * scale) ** 2


def _without_slivers(art: Rgba, radius: int) -> Rgba:
    """An arm without the thin scraps of a neighbour that were cut out along with it."""
    solid = shrink(art[..., 3] > 128, 2 * radius + 1)
    out = art.copy()
    out[~grow(solid, 2 * radius + 5)] = 0
    return out


def _slim(art: Rgba, arm: Sequence[Vec], radius: float) -> Rgba:
    """An arm without the bits of a back or a chest that came along with its shoulder."""
    y, x = np.mgrid[0:art.shape[0], 0:art.shape[1]].astype(np.float32)
    beyond = arm[2] + (arm[2] - arm[1]) * 0.5  # the hand
    far = np.full(art.shape[:2], np.inf)
    for a, b in ((arm[0], arm[1]), (arm[1], beyond)):
        way = b - a
        share = np.clip(((x - a[0]) * way[0] + (y - a[1]) * way[1]) / max(float(way @ way), 1.0), 0, 1)
        far = np.minimum(far, np.hypot(x - a[0] - share * way[0], y - a[1] - share * way[1]))
    out = art.copy()
    out[..., 3] = (out[..., 3] * np.clip(radius - far, 0, 1)).round()
    return out


def _drawn_wrist(art: Rgba, elbow: Vec, wrist: Vec, scale: float) -> Vec:
    """Where the wrist was painted: a fist before the end of the arm, not always at the joint."""
    way = (wrist - elbow) / max(float(np.hypot(*(wrist - elbow))), 1e-6)
    y, x = np.nonzero(art[..., 3] > 128)
    along = (x - wrist[0]) * way[0] + (y - wrist[1]) * way[1]
    aside = np.abs((y - wrist[1]) * way[0] - (x - wrist[0]) * way[1])
    along = along[aside < 0.05 * scale]
    if not len(along):
        return wrist
    return np.asarray(wrist + way * np.clip(along.max() - _HAND * scale, -0.04 * scale, 0.04 * scale))


def _cut_beyond(art: Rgba, arm: Sequence[Vec], before: float) -> Rgba:
    """An arm that ends a little before its wrist."""
    way = (arm[2] - arm[1]) / max(float(np.hypot(*(arm[2] - arm[1]))), 1e-6)
    y, x = np.mgrid[0:art.shape[0], 0:art.shape[1]].astype(np.float32)
    along = (x - arm[2][0]) * way[0] + (y - arm[2][1]) * way[1] + before
    out = art.copy()
    out[..., 3] = (out[..., 3] * np.clip(1 - along / 2, 0, 1)).round()
    # Of a fist that is turned up, a corner lies before the wrist: only what is as wide as the arm stays.
    length = float(np.hypot(*(arm[2] - arm[1])))
    aside = (y - arm[2][1]) * way[0] - (x - arm[2][0]) * way[1]
    narrow = (along < -0.2 * length) & (along > -0.32 * length) & (art[..., 3] > 128)
    if narrow.sum() > 30:
        low, high = np.quantile(aside[narrow], (0.01, 0.99))
        out[(along > -0.2 * length) & ((aside < low - 2) | (aside > high + 2))] = 0
    return out


def _only_hand(arm: Rgba, elbow: Vec, wrist: Vec, before: float) -> tuple[Rgba, Vec, float, Vec]:
    """The hand cut from an arm: its picture, its wrist, its direction and the middle of its fist."""
    way = (wrist - elbow) / max(float(np.hypot(*(wrist - elbow))), 1e-6)
    y, x = np.mgrid[0:arm.shape[0], 0:arm.shape[1]].astype(np.float32)
    along = (x - wrist[0]) * way[0] + (y - wrist[1]) * way[1]
    out = arm.copy()
    out[..., 3] = (out[..., 3] * np.clip((along + before) / 3, 0, 1)).round()
    out[~largest(out[..., 3] > 60)] = 0  # not the scraps around it
    ys, xs = np.nonzero(out[..., 3] > 60)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    fist = (out[..., 3] > 128) & (along > before * 0.6)
    middle = np.array([float(x[fist].mean()), float(y[fist].mean())])
    corner = np.array([x0, y0], np.float64)
    return (out[y0:y1, x0:x1], wrist - corner, math.atan2(-way[1], way[0]), middle - corner)


def _flat(layers: Sequence[Layer], drawing: Drawing, joints: dict[str, Vec],
          centre: tuple[float, float]) -> Drawing:
    """Lay the layers over each other, from the back to the front."""
    x0, y0 = min(p.x for p in layers), min(p.y for p in layers)
    x1 = max(p.x + p.pixels.shape[1] for p in layers)
    y1 = max(p.y + p.pixels.shape[0] for p in layers)
    canvas = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    for layer in layers:
        top = layer.pixels
        h, w = top.shape[:2]
        under = canvas[layer.y - y0:layer.y - y0 + h, layer.x - x0:layer.x - x0 + w]
        under *= 1 - top[..., 3:] / 255
        under += top
    solid = canvas[..., 3] > 0.5
    rows, cols = np.nonzero(solid.any(1))[0], np.nonzero(solid.any(0))[0]
    top_, left = int(rows[0]), int(cols[0])
    canvas = canvas[top_:int(rows[-1]) + 1, left:int(cols[-1]) + 1]
    alpha = canvas[..., 3:]
    canvas[..., :3] *= 255 / np.maximum(alpha, 0.5)
    return Drawing(
        (canvas.clip(0, 255) + 0.5).astype(np.uint8),
        (drawing.ground[0] - x0 - left, drawing.ground[1] - y0 - top_), drawing.scale, joints,
        centre=(centre[0] - x0 - left, centre[1] - y0 - top_))
