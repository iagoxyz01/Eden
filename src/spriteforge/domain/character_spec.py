from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from spriteforge.domain.base import SAFE_ID, SpecModel, sha256_json
from spriteforge.domain.palette_spec import PaletteSpec
from spriteforge.domain.view_spec import ViewSpec

Style = Literal["pixel_art", "flat", "anime", "painted"]
RigKind = Literal[
    "humanoid", "slime", "ghost", "bat", "quadruped", "cow", "pig", "sheep", "horse", "chicken",
    "spider", "crab", "snake", "eye", "plant", "golem", "dragon", "mushroom", "shell", "turret",
    "drone", "fish", "mecha", "battleship", "hydra", "treant", "scorpion",
    "bear", "cat", "lion", "tiger", "elephant", "rat", "deer", "rabbit", "frog", "penguin",
    "camel", "unicorn", "gorilla", "monkey", "crocodile", "owl", "eagle", "phoenix", "bee", "ant",
    "snowman", "pumpkin", "goat", "donkey", "duck", "turkey", "octopus",
    "boar", "bull", "hedgehog", "dog", "squirrel", "peacock", "butterfly", "caterpillar", "mimic",
    "rhino", "hippo", "giraffe", "zebra", "capybara", "jaguar", "panda", "triceratops", "trex",
    "kangaroo", "snail", "flamingo", "elemental",
    "armadillo", "raccoon", "skunk", "otter", "koala", "sloth", "anteater", "lizard", "chameleon",
    "ostrich", "toucan", "dragonfly", "whale", "dolphin", "jellyfish", "starfish", "seahorse", "seal",
    "griffin", "cerberus", "chimera", "worm", "genie",
    "tank", "helicopter", "catapult", "ballista", "beetle", "ladybug", "spiderbot",
    "fire_snake", "fire_mule",
    "pegasus", "manticore", "basilisk", "banshee", "wraith", "cactus", "grimoire", "living_blade",
    "gel_cube",
    "llama", "moose", "hyena", "hamster", "walrus", "eel", "lobster", "mantis", "leech", "centipede",
    "badger", "beaver", "platypus", "ferret", "tapir", "lemur", "bison", "antelope", "lynx",
    "panther", "axolotl", "stegosaurus", "ankylosaurus", "brachiosaurus", "spinosaurus",
    "pterodactyl", "swan", "wader", "songbird", "hummingbird", "pelican", "dodo", "fly",
    "mosquito", "firefly", "cockroach", "grasshopper", "ray", "puffer", "narwhal",
    "sphinx", "stalker", "wyvern", "sea_serpent", "naga", "brain", "flying_skull", "virus", "germ",
    "wisp", "storm_cloud", "giant_hand", "shade", "tentacle", "cocoon", "living_carrot",
    "living_potato", "living_tomato", "living_egg", "living_bomb", "living_rock", "owlbear",
    "winged_pig", "long_dragon", "squid", "clownfish",
]
Hair = Literal[
    "none", "short", "long", "spiky", "ponytail", "topknot", "mohawk", "afro", "bun", "twintails",
    "braid", "snakes", "flame", "crystal",
]
Outfit = Literal["tunic", "armor", "robe", "bare", "gi", "shirt", "dress", "coat", "overalls", "skirt",
                 "fishtail", "swimsuit", "tank_top"]
Face = Literal["human", "bull", "lizard", "wolf", "cat", "pig", "bird", "robot", "alien", "cyclops",
               "bear", "rabbit", "lion", "mouse", "tiger", "jaguar", "crocodile", "fish",
               "frog", "turtle"]
Extra = Literal["glasses", "eyepatch", "mask", "scarf", "gas_mask", "tie", "apron", "stripes",
                "parrot", "headless", "headphones", "peg_leg", "one_arm",
                "one_leg", "back_feet", "fins", "top", "pipe", "obi", "shawl", "shorts", "sandals",
                "tutu", "crutches", "shell", "fox_tails", "veil", "jetpack", "air_tank",
                "ghillie", "cyborg", "torn_cape", "torn", "skull_staff",
                "enchanted", "crawl"]
Headgear = Literal[
    "none", "helmet", "wizard_hat", "hood", "crown", "horns", "straw_hat", "headband", "cap",
    "cowboy_hat", "pirate_hat", "bandana", "kabuto", "viking_helmet", "chef_hat", "goggles",
    "space_helmet", "police_cap", "nurse_cap", "antlers", "feathers", "beanie", "jester_hat",
    "top_hat", "cangaceiro_hat",
]
Weapon = Literal[
    "none", "sword", "axe", "hammer", "dagger", "spear", "staff", "bow", "pickaxe", "pistol", "rifle",
    "katana", "greatsword", "scythe", "mace", "trident", "club",
    "laser_sword", "scepter", "broom", "hoe", "fishing_rod", "watering_can", "lute",
    "bat", "pipe", "wrench", "crowbar", "bottle", "racket", "flamethrower",
    "bazooka", "chainsaw", "halberd", "nunchaku", "frying_pan", "arm_cannon",
    "golf_club", "hockey_stick", "hose", "crossbow", "arm_blade", "whip", "slingshot", "rolling_pin",
]
OffHand = Literal[
    "none", "shield", "torch", "book", "sword", "dagger", "pistol", "lantern", "basket",
    "teddy", "flowers", "sack", "ball", "surfboard", "basketball", "case", "bucket", "potion",
    "grenade", "skull", "mug", "hook", "umbrella", "balloon", "kite", "flag", "tray", "magnifier",
    "camera",
    "paintbrush", "bread", "syringe", "harp", "microphone", "phone", "ice_cream", "drum", "gift", "hen",
    "gourd", "volleyball", "football", "fish", "cane", "wand", "violin", "accordion", "lollipop",
    "pizza", "scissors", "dog", "net", "notebook", "riot_shield", "bell", "carrot",
]
Mount = Literal["none", "horse", "wolf", "centaur", "broom", "bicycle", "motorcycle", "wheelchair",
                "skateboard"]


class BodyProportions(SpecModel):
    """Fractions of total height, fixed for the lifetime of a character."""

    head: float = Field(default=0.40, ge=0.12, le=0.6)
    legs: float = Field(default=0.26, ge=0.1, le=0.55)
    shoulder_width: float = Field(default=0.30, ge=0.1, le=0.6)
    arm_length: float = Field(default=0.27, ge=0.1, le=0.6)
    limb_radius: float = Field(default=0.050, ge=0.015, le=0.12)
    bulk: float = Field(default=1.0, ge=0.5, le=1.8)
    height: float = Field(default=1.0, ge=0.3, le=1.4)
    belly: float = Field(default=0, ge=0, le=1.2)
    # Long weapons are drawn shorter rather than making a small canvas shrink the whole body.
    weapon_length: float = Field(default=1.0, ge=0.4, le=1.0)


class Equipment(SpecModel):
    """Each item is rendered as its own layer, so it can be swapped or masked alone."""

    weapon: Weapon = "none"
    off_hand: OffHand = "none"
    headgear: Headgear = "none"
    cape: bool = False
    backpack: bool = False
    mount: Mount = "none"


class Appearance(SpecModel):
    rig: RigKind = "humanoid"
    hair: Hair = "short"
    beard: bool = False
    pointy_ears: bool = False
    tail: bool = False
    skeletal: bool = False
    outfit: Outfit = "tunic"
    face: Face = Field(default="human", description="Head of an animal on a human body")
    wings: Literal["none", "feather", "bat", "butterfly"] = "none"
    extras: list[Extra] = Field(default_factory=list, max_length=4)
    materials: dict[str, str] = Field(default_factory=dict, description="material -> base hex")


class SilhouetteConstraints(SpecModel):
    """Limits checked by the validators. ``None`` means measured but not enforced."""

    min_area_ratio: float = Field(default=0.02, ge=0, le=1)
    max_area_ratio: float = Field(default=0.85, ge=0, le=1)


class Anchor(SpecModel):
    x: float
    y: float


class CharacterSpec(SpecModel):
    """The persistent identity of a character; every asset is derived from it."""

    schema_version: Literal["spriteforge.character.v1"] = "spriteforge.character.v1"
    id: str = Field(pattern=SAFE_ID)
    version: int = Field(default=1, ge=1)
    prompt: str = Field(default="", max_length=2000)
    negative_prompt: str = Field(
        default="blurry, text, watermark, extra limbs, cropped, photo", max_length=2000
    )
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    backend: str = "procedural"
    model_id: str | None = None
    model_revision: str | None = None
    genre: str | None = Field(default=None, max_length=40, description="Game genre it was sized for")
    style: Style = "pixel_art"
    width: int = Field(default=64, ge=16, le=1024)
    height: int = Field(default=64, ge=16, le=1024)
    palette: PaletteSpec = Field(default_factory=PaletteSpec)
    body: BodyProportions = Field(default_factory=BodyProportions)
    appearance: Appearance = Field(default_factory=Appearance)
    equipment: Equipment = Field(default_factory=Equipment)
    silhouette: SilhouetteConstraints = Field(default_factory=SilhouetteConstraints)
    view: ViewSpec = Field(default_factory=ViewSpec)
    pivot: tuple[int, int] | None = Field(default=None, description="Ground point, in pixels")
    anchors: dict[str, Anchor] = Field(
        default_factory=dict, description="Idle pose anchors for the first direction"
    )
    body_scale: float = Field(default=0.66, gt=0.1, le=0.95, description="Height / canvas")
    bbox_policy: Literal["fixed_canvas"] = "fixed_canvas"
    alpha_policy: Literal["binary", "continuous"] = "binary"
    painted: str | None = Field(default=None, max_length=40, description=(
        "A painted figure of ``spriteforge.overworld`` instead of the modelled body"))
    painted_head: str | None = Field(default=None, max_length=40, description=(
        "Another painted figure whose head this one wears"))
    lora_paths: list[str] = Field(default_factory=list, max_length=4)
    reference_hashes: list[str] = Field(default_factory=list)

    @field_validator("lora_paths")
    @classmethod
    def _safetensors_only(cls, value: list[str]) -> list[str]:
        if any(not v.endswith(".safetensors") for v in value):
            raise ValueError("LoRA files must be .safetensors (pickle formats are refused)")
        return value

    @property
    def pivot_point(self) -> tuple[int, int]:
        if self.pivot:
            return self.pivot
        # A tilted camera shows swings and falls below the feet, so it needs room there.
        return self.width // 2, round(self.height * (0.90 if self.view.kind == "side" else 0.78))

    @property
    def is_asymmetric(self) -> bool:
        """True when mirroring a direction would swap hands or flip an item."""
        e = self.equipment
        return self.appearance.rig == "humanoid" and (
            e.weapon != "none" or e.off_hand != "none"
        )

    def identity_hash(self) -> str:
        return sha256_json(self)
