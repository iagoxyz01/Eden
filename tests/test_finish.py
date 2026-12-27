"""The last pass over a painted frame, and the larger frames of ``definition="hd"``."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spriteforge.config import Settings
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import DEFAULT_MATERIALS, read_colors
from spriteforge.engine import SpriteForge
from spriteforge.fighter import armour, boxing, gear, heads, jewels, kimono, kit, puppet
from spriteforge.fighter.assemble import MADE_OF
from spriteforge.fighter.clips import moves_of
from spriteforge.fighter.finish import finish
from spriteforge.fighter.gear import timed
from spriteforge.fighter.hybrid import largest, without_arms
from spriteforge.fighter.physique import PHYSIQUES
from spriteforge.validation.defects import pieces

UNIT = 400.0
COLOURS = {"skin": "#e0a070", "hair": "#402010", "cloth": "#ffffff", "cape": "#c02020",
           "pants": "#2050c0"}


def _figure(shift: int = 0) -> Image.Image:
    picture = Image.new("RGBA", (300, 300))
    ImageDraw.Draw(picture).rounded_rectangle((80 + shift, 40, 200 + shift, 260), 40, (200, 90, 60, 255))
    return picture


def test_the_contour_is_dark_and_the_inside_keeps_its_colour() -> None:
    made = np.asarray(finish(_figure(), UNIT)).astype(int)
    assert abs(made[150, 140, :3] - (200, 90, 60)).max() < 25
    row = made[150][made[150, :, 3] > 200]
    for side in (row[:4], row[-4:]):
        assert side[:, :3].max(1).min() < 130
    assert made[150, 60, 3] == made[150, 230, 3] == 0


def test_a_figure_that_moves_keeps_every_pixel() -> None:
    """Otherwise light and lines would shimmer from frame to frame."""
    still, moved = (np.asarray(finish(_figure(by), UNIT)) for by in (0, 20))
    assert np.array_equal(still[:, 40:240], moved[:, 60:260])


def test_an_empty_frame_stays_empty() -> None:
    assert finish(Image.new("RGBA", (40, 40)), UNIT).getbbox() is None


@pytest.mark.parametrize("prompt", ["cavaleiro com armadura dourada e espada", "golem gigante de pedra"])
def test_hd_frames_are_larger_and_fit(tmp_path, prompt: str) -> None:
    forge = SpriteForge(Settings(home=tmp_path))
    takes = [forge.fighter_take(GenerationRequest(
        task="fighter", prompt=prompt, backend="kit", seed=1, definition=which), only=["fight_idle"])
        for which in ("normal", "hd")]
    small, large = takes
    assert large.tall == pytest.approx(1.5 * small.tall, abs=1)
    assert max(large.frames[0].image.shape[:2]) <= 1024
    assert len(large.frames) == len(small.frames)


def test_a_boxer_wears_gloves_that_replace_the_fists() -> None:
    assert boxing.asked("lutador de boxe") and boxing.asked("boxeadora de luvas azuis")
    assert not boxing.asked("boxeador sem luvas") and not boxing.asked("ninja de luvas vermelhas")
    bare = kit.paint(COLOURS, "atletico", {}, None, ["idle"])["idle"]
    worn = boxing.wear({"idle": bare}, boxing.RED, "atletico")["idle"]
    red = (worn.image[..., 0] > 150) & (worn.image[..., 1] < 80) & (worn.image[..., 3] > 200)
    assert red.sum() > 1500
    shift = np.subtract(worn.ground, bare.ground)
    assert (shift >= 0).all() and worn.stuff.shape == worn.limbs.shape == worn.image.shape[:2]


def test_a_breastplate_goes_on_behind_an_arm_in_its_own_metal() -> None:
    bare = kit.paint(COLOURS, "atletico", {}, "#2050c0", ["idle"])["idle"]
    plated = armour.wear({"idle": bare}, "#e0b030", "atletico")["idle"]
    body = without_arms(plated, PHYSIQUES["atletico"])
    up, side, _ = armour.chest_frame(plated)
    chest = (up > 0.35) & (up < 0.7) & (np.abs(side) < 0.03) & (body[..., 3] > 200)
    red, blue = body[chest][:, 0].astype(int), body[chest][:, 2].astype(int)
    assert (red > blue).mean() > 0.9  # gold everywhere, not a mix with the blue trousers


def test_a_wolf_reaches_its_high_kick_without_a_torn_drawing_between() -> None:
    clips = timed(moves_of("lobo"), [], PHYSIQUES["lobo"], kit.poses_of("lobo", {}))
    steps = [s for clip in clips.values() for s in clip.steps]
    assert any(s.pose == "high_kick" for s in steps)
    assert not any(s.into and "high_kick" in (s.pose, s.into) for s in steps)
    person = timed(moves_of("atletico"), [], PHYSIQUES["atletico"], kit.poses_of("atletico", {}))
    assert any(s.into == "high_kick" for s in person["heavy_kick"].steps)


def test_an_arm_that_unfolds_shows_no_part_of_itself_twice():
    art = Image.new("RGBA", (240, 240))
    draw = ImageDraw.Draw(art)
    draw.line([(60, 60), (60, 160)], fill=(200, 150, 90, 255), width=36)
    draw.line([(60, 160), (100, 60)], fill=(200, 150, 90, 255), width=36)
    old = [np.array(p, float) for p in ((60, 60), (60, 160), (100, 60))]
    new = [np.array(p, float) for p in ((60, 60), (130, 130), (180, 190))]
    solid = puppet.chain(np.array(art), old, new).pixels[..., 3] > 60
    assert solid.sum() > 3000
    assert not (solid & ~largest(solid)).any()


def test_a_weapon_takes_the_colour_that_the_text_gives_it():
    gold = (224, 172, 53)
    before, after = gear.art_of("katana"), gear.art_of("katana", colour="#e0ac35")
    changed = (before != after).any(-1)
    share = changed.sum() / (before[..., 3] > 0).sum()
    assert 0.2 < share < 0.95  # the blade, not the ink
    tone = np.median(after[changed][:, :3].astype(float), 0)
    assert np.abs(tone / tone.max() - np.array(gold) / max(gold)).max() < 0.2
    assert np.array_equal(before[..., 3], after[..., 3])


def test_a_kimono_has_sleeves_unless_the_text_takes_them_off():
    assert kimono.asked("karateca de quimono branco")
    assert kimono.asked("samurai in a blue kimono")
    assert not kimono.asked("lutador de quimono sem mangas")
    assert not kimono.asked("lutador de jaqueta azul")


@pytest.mark.parametrize("body", ["atletico", "feminino", "pesado"])
def test_kimono_sleeves_cover_the_arm_and_leave_the_hand(body):
    colours = {**DEFAULT_MATERIALS, "cloth": "#2050c0"}
    drawings = kit.paint(colours, body, poses=["idle", "jab", "fierce_2"])
    dressed = kimono.wear({p: drawings[p] for p in ("idle", "jab", "fierce_2")}, colours["cloth"], body)
    for pose, drawing in dressed.items():
        before, at = drawings[pose], drawing.joints
        near = puppet.near_side(at)
        x, y = (at[f"elbow_{near}"][:2] * 0.6 + at[f"shoulder_{near}"][:2] * 0.4) * drawing.scale
        x, y = round(drawing.ground[0] + x), round(drawing.ground[1] - y)
        upper = drawing.image[y - 3:y + 4, x - 3:x + 4].reshape(-1, 4).mean(0)
        assert upper[2] > upper[0] + 25, (pose, upper)  # blue cloth and no more skin
        skin = drawing.stuff == MADE_OF.index("skin")
        hand = skin & (drawing.image[..., 0] > drawing.image[..., 2] + 25.0)
        assert hand.sum() > 0.06 * (before.stuff == MADE_OF.index("skin")).sum(), pose


def test_the_fat_and_the_tall_fighter_can_be_bald():
    for body, text in (("pesado", "monge gordo careca"), ("alto", "lutador alto careca")):
        assert heads.chosen(body, text) == "careca"
        drawings = kit.paint(DEFAULT_MATERIALS, body, poses=["idle"], head="careca")
        head = drawings["idle"].limbs == heads.HEAD
        hair = head & (drawings["idle"].stuff == MADE_OF.index("hair"))
        assert hair.sum() < 0.06 * head.sum()  # brows at most


def test_a_shirt_has_no_window_where_the_arm_was():
    drawings = kit.paint(DEFAULT_MATERIALS, "pesado", poses=["idle"])
    body = without_arms(drawings["idle"], PHYSIQUES["pesado"])
    solid = np.pad(body[..., 3] > 128, 1)
    marks, sizes = pieces(~solid)
    assert np.delete(sizes, marks[0, 0] - 1).max(initial=0) < 150


def test_jewels_take_their_colour_and_stay_on_the_ear():
    text = "lutadora de brincos vermelhos, pulseiras e roupa azul"
    assert jewels.asked(text, read_colors(text)[0]) == {
        "earrings": read_colors(text)[0]["earrings"], "bracelets": jewels.GOLD}
    assert jewels.asked("lutadora sem brincos", {}) == {}
    poses = ["idle", "walk1", "jab", "high_kick", "guard"]
    for body in ("atletico", "feminino", "pesado", "alto"):
        drawings = kit.paint(DEFAULT_MATERIALS, body, poses=poses)
        dressed = jewels.wear({p: drawings[p] for p in poses}, {"earrings": "#20e020"}, body)
        for pose, drawing in dressed.items():
            rgb = drawing.image[..., :3].astype(int)
            assert (rgb[..., 1] > rgb[..., 0] + 80).sum() > 15, (body, pose)


def test_shoes_have_a_shape_and_keep_their_colour() -> None:
    from spriteforge.fighter import clothes

    for body in ("atletico", "feminino", "pesado", "alto"):
        drawings = kit.paint(DEFAULT_MATERIALS, body, poses=("idle", "crouch", "side_kick"))
        for colour in ("#f0f0f4", "#5a3a26"):
            dressed = clothes.wear(drawings, {"shoes": colour})
            for pose, before in drawings.items():
                after = dressed[pose].image.astype(int)
                new = np.any(after != before.image, axis=-1) & (after[..., 3] > 0)
                assert new.sum() > 200, (body, pose)
                if colour == "#f0f0f4":  # white shoes are white, grey or ink, never another colour
                    spread = after[new][:, :3].max(1) - after[new][:, :3].min(1)
                    # only its thin rim may blend into the trousers
                    assert (spread < 40).mean() > 0.99, (body, pose)


def test_who_asks_for_boots_gets_the_trousers_tucked_in(tmp_path) -> None:
    from spriteforge.fighter import footwear

    assert footwear.tall("guerreiro de botas marrons", "")
    assert footwear.tall("soldado", "farda")
    assert not footwear.tall("soldado de tênis branco", "farda")
    assert not footwear.tall("executivo de sapatos pretos", "terno")
    forge = SpriteForge(Settings(home=tmp_path))
    low, high = (forge.fighter_take(GenerationRequest(
        task="fighter", prompt=f"lutador de calça azul, {shoe} marrons", backend="kit", seed=1),
        only=["fight_idle"]) for shoe in ("sapatos", "botas"))

    def blue(shot) -> int:
        image = shot.image.astype(int)
        return int(((image[..., 2] > image[..., 0] + 25) & (image[..., 3] > 0)).sum())

    assert blue(high.frames[0]) < 0.92 * blue(low.frames[0])


def test_a_kneeling_leg_keeps_its_trousers_over_the_boot() -> None:
    from spriteforge.fighter import kit, shorts

    colours = {"skin": "#e0b088", "hair": "#302030", "cloth": "#208030", "cape": "#2020a0"}
    drawings = kit.paint(colours, "atletico", poses=["idle", "crouch", "run2"])
    worn = shorts.tall_boots(drawings, "#6b4020", "atletico")
    assert worn["crouch"] is drawings["crouch"]
    for pose in ("idle", "run2"):  # a lifted foot in a run shows its boot like the other one
        assert (worn[pose].image != drawings[pose].image).any(), pose


def test_a_sash_nobody_chose_is_seen_against_the_clothes(tmp_path) -> None:
    forge = SpriteForge(Settings(home=tmp_path))
    for prompt, same in (("samurai de quimono vermelho", False),
                         ("lutador de roupa vermelha e faixa vermelha", True)):
        spec = forge.fighter_take(GenerationRequest(
            task="fighter", prompt=prompt, backend="kit", seed=3), only=["fight_idle"]).spec
        looks = spec.appearance.materials
        assert (looks["cape"] == looks["cloth"]) is same, prompt
