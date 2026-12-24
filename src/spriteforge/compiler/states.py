"""A playable state machine built from the clips that a character really has."""

from __future__ import annotations

from spriteforge.contracts.models import State, StateMachine, Transition

Table = list[tuple[str, tuple[str, ...]]]
# state condition -> clips that can answer it, best first
HELD: Table = [("input_forward", ("fight_forward", "walk", "run")), ("input_back", ("fight_back",)),
        ("input_down", ("fight_crouch", "crouch")), ("input_block", ("block_high", "block"))]
PRESSED: Table = [
    ("input_up", ("fight_jump", "jump")), ("input_dash", ("fight_dash", "dash", "roll")),
    ("input_backdash", ("fight_backdash",)), ("input_light_punch", ("light_punch",)),
    ("input_medium_punch", ("medium_punch", "attack", "combo_1")),
    ("input_heavy_punch", ("heavy_punch", "smash", "combo_3")),
    ("input_medium_kick", ("medium_kick",)), ("input_heavy_kick", ("heavy_kick",)),
    ("input_grab", ("grab",)), ("input_special_01", ("special_projectile", "cast", "shoot")),
    ("input_special_02", ("special_uppercut",)), ("input_special_03", ("special_spin_kick",)),
    ("input_ultimate", ("super_combo", "super_beam")),
    ("input_transform", ("transform",)), ("input_taunt", ("taunt",)),
]
CROUCHED: Table = [
            ("input_light_punch", ("crouch_light_punch",)),
            ("input_heavy_punch", ("crouch_heavy_punch",)),
            ("input_light_kick", ("crouch_light_kick",)), ("input_heavy_kick", ("sweep",)),
            ("input_block", ("block_low",))]
AIR: Table = [("input_light_punch", ("air_punch",)), ("input_light_kick", ("air_kick",))]
HURT: Table = [("hit_light", ("hit_high", "hurt")), ("hit_heavy", ("knockdown", "hit_heavy", "hurt")),
        ("thrown", ("thrown",)),
        ("health_empty", ("ko", "death")),
        ("time_over", ("defeat",))]
JUMPS = ("fight_jump", "fight_jump_forward", "fight_jump_back", "jump")
CHAIN = {"knockdown": "get_up", "thrown": "get_up", "fight_crouch": "fight_crouch_idle",
         "hit_air": "knockdown", "crouch": "crouch"}
FINAL = {"ko", "death", "defeat"}


def build(character_id: str, clips: dict[str, str], loops: set[str]) -> StateMachine:
    """``clips`` maps a clip name to its animation id; ``loops`` are the ones that repeat."""

    def choose(options: tuple[str, ...]) -> str | None:
        return next((o for o in options if o in clips), None)

    idle = choose(("fight_idle", "idle")) or next(iter(clips))
    crouch = choose(("fight_crouch_idle", "fight_crouch", "crouch"))
    held = {name: cond for cond, options in HELD if (name := choose(options))}

    def to(table: Table) -> list[Transition]:
        return [Transition(to=name, condition=cond) for cond, options in table
                if (name := choose(options))]

    states = {}
    for name, animation in clips.items():
        after: list[Transition] = []
        if name == idle or (name in held and "crouch" not in name and "block" not in name):
            after += [t for t in [*to(PRESSED), *to(HELD)] if t.to != name]
        if name in (crouch, "fight_crouch"):
            after += [*to(CROUCHED), Transition(to=idle, condition="release_down")]
        elif name in held and name != idle:
            after.append(Transition(to=idle, condition=held[name].replace("input", "release")))
        if name in JUMPS:
            after += to(AIR)
        if name not in FINAL:
            after += [t for t in to(HURT) if t.to != name]
            if name not in loops and name != idle:
                following = CHAIN.get(name)
                if following == name or following not in clips:
                    following = idle
                after.append(Transition(to=following, condition="animation_finished"))
            elif name != idle and not any(t.to == idle for t in after):
                after.append(Transition(to=idle, condition="animation_cancelled"))
        states[name] = State(animation=animation, transitions=after)
    return StateMachine(stable_id=f"{character_id}:states", initial=idle, states=states)
