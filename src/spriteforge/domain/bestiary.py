"""Words for animals and monsters, read before those of ``prompt``: words, body, size and colours."""

from __future__ import annotations

# Food and things come alive only when the text says so.
_ALIVE = (
    r"(?: \w+)? (?:viv[oa]s?|monstr[oa]s?|assassin[oa]s?|zangad[oa]s?|com (?:pernas|bracos|olhos|rosto)|"
    r"inimig[oa]s?|malvad[oa]s?|furios[oa]s?)"
)
_LIVING = r"(?:living|angry|evil|killer|walking) "

BESTIARY: list[tuple[str, str, float, dict[str, str]]] = [
    # --- one animal in the body of another
    (r"(?:cobras?|serpentes?) de (?:tres|3) cabecas|three.headed snakes?", "hydra", 1.05, {
        "skin": "#5f9e45", "hair": "#37694a", "belly": "#ead98f", "eye": "#c33025"}),
    (r"ursos?.corujas?|owl ?bears?", "owlbear", 1.12, {
        "skin": "#7a543c", "hair": "#54382c", "belly": "#d8b98c", "gold": "#f4b83a",
        "boots": "#3f3440"}),
    (r"(?:porc[oa]s?|porquinhos?) (?:voador(?:es|as?)?|alad[oa]s?|com asas)|(?:flying|winged) pigs?",
     "winged_pig", 0.92, {
        "skin": "#eea6a2", "hair": "#d97f86", "belly": "#f6c1b6", "boots": "#8f5458",
        "wing": "#f6f2f4"}),
    (r"drag(?:ao|oes) (?:chines(?:es)?|orienta(?:l|is)|japones(?:es)?|asiaticos?|celestia(?:l|is))|"
     r"(?:chinese|eastern|japanese) dragons?|shenlongs?|serpentes? celestia(?:l|is)",
     "long_dragon", 1.2, {
        "skin": "#2f9a6a", "hair": "#d8483a", "belly": "#f0dc94", "gold": "#f2be3e", "eye": "#c8242a"}),
    (r"tartarugas? drag(?:ao|oes)|dragon turtles?", "shell", 1.2, {
        "skin": "#7a9a3c", "cloth": "#7a4a34"}),
    (r"diabos? da tasmania|tasmanian devils?", "badger", 0.98, {
        "skin": "#34303c", "hair": "#28242f", "belly": "#e8e0dc", "wing": "#3c3846"}),
    (r"lulas?(?: gigantes?)?|squids?", "squid", 1.05, {
        "skin": "#d8705c", "hair": "#a8463f", "belly": "#f6c8b4", "eye": "#241c33"}),
    (r"krakens?", "octopus", 1.3, {
        "skin": "#a83a48", "hair": "#6e2440", "belly": "#f0b9a4", "eye": "#241c33"}),
    (r"peixes?.palhacos?|clown ?fish(?:es)?", "clownfish", 0.95, {
        "skin": "#ee7a2a", "belly": "#f6a050"}),
    (r"piranhas?", "fish", 0.95, {"skin": "#5f7088", "belly": "#d8443a"}),
    # --- cats and dogs
    (r"panteras?(?: negras?)?|(?:black )?panthers?|onca preta", "panther", 1.0, {
        "skin": "#3b3850", "hair": "#262338", "belly": "#4d4a66", "eye": "#f0d23a"}),
    (r"sucuaranas?|oncas? pardas?|pumas?|cougars?|mountain lions?|leoas?|lioness(?:es)?",
     "panther", 1.0, {"skin": "#cf9a5e", "hair": "#7a4f34", "belly": "#f2dfc0"}),
    (r"linces?|lynx(?:es)?|bobcats?", "lynx", 0.98, {
        "skin": "#c49a6c", "hair": "#4a3830", "belly": "#f2e8d8", "eye": "#4f7a2e"}),
    (r"jaguatiricas?|gatos?.do.mato|gato maracaja|ocelots?", "jaguar", 0.88, {
        "skin": "#e0b468", "hair": "#4a3028", "belly": "#f8ecd4"}),
    (r"coiotes?|coyotes?", "quadruped", 0.95, {"skin": "#b08a62", "belly": "#e8d6b8"}),
    (r"chaca(?:l|is)|jackals?", "quadruped", 0.95, {"skin": "#8a6a4a", "belly": "#d9b98c"}),
    # --- small ones
    (r"texugos?|badgers?", "badger", 0.95, {
        "skin": "#3a3744", "hair": "#2c2936", "belly": "#f0eeea", "wing": "#8b8a96"}),
    (r"castor(?:es)?|beavers?", "beaver", 0.92, {
        "skin": "#8a5632", "hair": "#5b4038", "belly": "#c08a58", "boots": "#463230",
        "gold": "#f0a83a"}),
    (r"ornitorrincos?|platypus(?:es)?", "platypus", 0.92, {
        "skin": "#7a5238", "hair": "#5c3c2c", "belly": "#c49a70", "gold": "#e09a3a",
        "boots": "#b87630"}),
    (r"fur(?:ao|oes)|doninhas?|ferrets?|weasels?", "ferret", 0.92, {
        "skin": "#d8c09a", "hair": "#5c4238", "belly": "#f4ead6"}),
    (r"suricat[oa]s?|mangustos?|meerkats?|mongoos(?:e|es)", "ferret", 0.92, {
        "skin": "#c49a64", "hair": "#6a4a34", "belly": "#f0dcb8"}),
    (r"antas?|tapirs?", "tapir", 1.05, {"skin": "#5a4e54", "hair": "#403840", "belly": "#a89a94"}),
    (r"lemur(?:e|es|s)?", "lemur", 0.95, {
        "skin": "#a4a0a8", "hair": "#34313f", "belly": "#f2f0ec", "gold": "#f0a02e"}),
    (r"axolot(?:e|es|ls?)", "axolotl", 0.92, {
        "skin": "#f4b8c4", "hair": "#e0688c", "belly": "#fbdde0"}),
    (r"quatis?|coatis?", "raccoon", 0.95, {"skin": "#a06a42", "hair": "#4a3430", "belly": "#e8cfa8"}),
    (r"tanukis?", "raccoon", 0.98, {"skin": "#a07850", "hair": "#4c3a34", "belly": "#ecd8b4"}),
    (r"pandas?.vermelhos?|red pandas?", "raccoon", 0.95, {
        "skin": "#c8582c", "hair": "#4a2a28", "belly": "#f6e6d0"}),
    (r"camundongos?|mice", "rat", 0.8, {"skin": "#b8b0ba", "hair": "#8d8492", "belly": "#f0c4c0"}),
    (r"orangotangos?|orangutans?", "gorilla", 1.05, {
        "skin": "#c8642c", "hair": "#a04a20", "belly": "#8a6054"}),
    # --- grazers
    (r"bisoes|bisao|bisontes?|iaques?|yaks?|bisons?", "bison", 1.15, {
        "skin": "#8a5a3a", "hair": "#4c3228", "belly": "#a5806a", "bone": "#d8ccb0"}),
    (r"bufal[oa]s?|buffalo(?:es)?|gnus?|wildebeests?", "bison", 1.12, {
        "skin": "#5d5662", "hair": "#393544", "belly": "#8f8890", "bone": "#cfc6b4"}),
    (r"antilopes?|gazelas?|impalas?|antelopes?|gazelles?", "antelope", 1.05, {
        "skin": "#c98a4e", "hair": "#5a3a2c", "belly": "#f6ead6", "bone": "#7a6656"}),
    # --- dinosaurs
    (r"e?stegossauros?|estegosauros?|stegosaurus(?:es)?", "stegosaurus", 1.18, {
        "skin": "#5f8f7a", "hair": "#c8663a", "belly": "#d8d8a4", "gold": "#f0b04a"}),
    (r"anquilossauros?|ankylosaurus(?:es)?", "ankylosaurus", 1.12, {
        "skin": "#a08a58", "hair": "#7a5c3e", "belly": "#d9cba0", "gold": "#c8a868"}),
    (r"braquiossauros?|brontossauros?|dinossauros? (?:de )?pescoco (?:longo|comprido)|pescocudos?|"
     r"diplodocos?|brachiosaurus|brontosaurus", "brachiosaurus", 1.25, {
        "skin": "#7391a8", "hair": "#516b88", "belly": "#cfd8c8"}),
    (r"espinossauros?|spinosaurus", "spinosaurus", 1.18, {
        "skin": "#4f8088", "hair": "#c8503a", "belly": "#d9d2a0", "gold": "#e08a48", "eye": "#f0b82a"}),
    (r"ptero(?:dactilos?|dactyls?|ssauros?|saurs?)|pteranodonte?s?", "pterodactyl", 1.05, {
        "skin": "#b07a4c", "hair": "#c8483a", "belly": "#ecd8b0", "wing": "#d09a68",
        "gold": "#e8b85a"}),
    # --- birds
    (r"cisnes? negros?|black swans?", "swan", 1.0, {
        "skin": "#3f3c50", "hair": "#2d2a3c", "belly": "#55526a", "wing": "#2f2c40",
        "gold": "#d8443a"}),
    (r"cisnes?|swans?", "swan", 1.0, {
        "skin": "#f4f4f8", "hair": "#cfd2e0", "belly": "#e6e8f0", "wing": "#d9dcea",
        "gold": "#ee8a30"}),
    (r"cegonhas?|storks?|jaburus?|tuiuius?", "wader", 1.05, {
        "skin": "#f4f2ee", "hair": "#f4f2ee", "belly": "#f4f2ee", "wing": "#34313f",
        "gold": "#e0502e"}),
    (r"garcas?(?: brancas?)?|grous?|herons?|egrets?|cranes?", "wader", 1.05, {
        "skin": "#8d9cb4", "hair": "#3a4058", "belly": "#f0f0f2", "wing": "#5f6c88",
        "gold": "#e8a83a"}),
    (r"beija.?flor(?:es)?|colibris?|hummingbirds?", "hummingbird", 0.92, {
        "skin": "#2f9e6a", "hair": "#2a5f8a", "belly": "#e0ecd8", "wing": "#a8d4d0", "gape": "#d8366a",
        "eye": "#2a2433"}),
    (r"bem.te.vis?|canarios?|canary|canaries", "songbird", 0.95, {
        "skin": "#a8803f", "hair": "#6e5234", "belly": "#f6d23a", "wing": "#8a6638",
        "gold": "#4a4450"}),
    (r"sabias?|robins?|tico.ticos?", "songbird", 0.95, {
        "skin": "#7a6250", "hair": "#66503f", "belly": "#e0803a", "wing": "#5c4a3e",
        "gold": "#e8b83a"}),
    (r"pardal|pardais|passarinhos?|andorinhas?|sparrows?|codornas?|quails?|swallows?",
     "songbird", 0.95, {
        "skin": "#a8744a", "hair": "#7a4a30", "belly": "#efe2cc", "wing": "#6e4632",
        "gold": "#c8963a"}),
    (r"cardea(?:l|is)|cardinals?", "songbird", 0.95, {
        "skin": "#c8382f", "hair": "#b02c2c", "belly": "#e0604a", "wing": "#8f2a30",
        "gold": "#eeb04a"}),
    (r"quero.queros?|lapwings?", "wader", 0.95, {
        "skin": "#9a8f8a", "hair": "#2f2c3a", "belly": "#e9e6e2", "wing": "#3c3947",
        "gold": "#d8504a"}),
    (r"gaivotas?|albatroz(?:es)?|seagulls?|gulls?", "eagle", 0.92, {
        "skin": "#f2f2f4", "hair": "#f6f6f8", "belly": "#ffffff", "wing": "#a4b0c4",
        "gold": "#f0a83a"}),
    (r"maritacas?|periquitos?|maracanas?|parakeets?", "eagle", 0.88, {
        "skin": "#4fa840", "hair": "#5cb84a", "belly": "#b8d84a", "wing": "#2f8040",
        "gold": "#e8d8b0"}),
    (r"pelicanos?|pelicans?", "pelican", 1.0, {
        "skin": "#f2efe9", "hair": "#d9d2c8", "belly": "#f2a84a", "wing": "#5c5866",
        "gold": "#e8883a"}),
    (r"dodos?", "dodo", 0.98, {
        "skin": "#8d8fa4", "hair": "#c4bcb8", "belly": "#c8c8d4", "wing": "#e4e2e6", "gold": "#d8b05a",
        "boots": "#4c4450"}),
    # --- snakes and fish
    (r"sucuris?|anacondas?", "snake", 1.08, {
        "skin": "#6f7a3c", "hair": "#3a4228", "belly": "#e0d08a", "eye": "#c33025"}),
    (r"jiboias?|pitons?|pythons?|boa constrictors?", "snake", 1.0, {
        "skin": "#b88a58", "hair": "#6a4430", "belly": "#efdcb4", "eye": "#2a2433"}),
    (r"cobras? cora(?:l|is)|coral snakes?", "snake", 0.88, {
        "skin": "#d8402e", "hair": "#2c2836", "belly": "#f4ecd8", "eye": "#f0eee8"}),
    (r"(?:ar)?raias?(?: manta)?|manta(?: rays?)|sting ?rays?", "ray", 1.02, {
        "skin": "#4a6f9a", "hair": "#8fc0dc", "belly": "#e8eef2"}),
    (r"baiacus?|puffer ?fish(?:es)?|blow ?fish", "puffer", 0.95, {
        "skin": "#e0b04a", "hair": "#8a5c34", "belly": "#f8f2e2", "gold": "#e88a3a"}),
    (r"narva(?:l|is)|narwhals?", "narwhal", 1.05, {
        "skin": "#8ba0b8", "hair": "#566a86", "belly": "#e8eef2", "gold": "#d8b878"}),
    # --- insects
    (r"mosquitos?|pernilongos?|mosquito(?:es)?", "mosquito", 0.95, {
        "skin": "#6c6274", "hair": "#4a4254", "belly": "#c8bccc", "wing": "#d8e4ec", "eye": "#b8342e",
        "gape": "#a83a3a"}),
    (r"mosc(?:as?|oes|ao)|varejeiras?|house ?fl(?:y|ies)|giant fl(?:y|ies)", "fly", 0.95, {
        "skin": "#4a6a62", "hair": "#332f3e", "belly": "#7a9a8a", "wing": "#d4e6ee", "eye": "#c03a2e"}),
    (r"vaga.?lumes?|pirilampos?|fire.?fl(?:y|ies)", "firefly", 0.95, {
        "skin": "#6a4a3a", "hair": "#3c3444", "belly": "#5c4a50", "wing": "#d8ecd8", "gape": "#c8503a",
        "glow": "#d8f04a"}),
    (r"(?:^|(?<=uma ))baratas?|baratas?(?= (?:gigantes?|voador|monstr|assassin))|"
     r"cockroach(?:es)?|roach(?:es)?", "cockroach", 0.95, {
        "skin": "#96502c", "hair": "#54302a", "belly": "#c88a58", "gold": "#d8a05c"}),
    (r"gafanhotos?|esperancas? verdes?|grasshoppers?|locusts?", "grasshopper", 0.95, {
        "skin": "#76b03e", "hair": "#4a7a34", "belly": "#d4dc86", "wing": "#a4cc6a", "eye": "#8a2f34"}),
    (r"grilos?|crickets?", "grasshopper", 0.92, {
        "skin": "#6a4a34", "hair": "#3f2f2c", "belly": "#a8805a", "wing": "#8a6644", "eye": "#241c33"}),
    (r"cupi(?:m|ns)|termites?", "ant", 0.92, {"skin": "#e8cfa0", "hair": "#a8683a", "eye": "#241c33"}),
    (r"percevejos?|barbeiros? insetos?|stink ?bugs?", "beetle", 0.9, {
        "skin": "#7a9a3a", "hair": "#4a5c30", "belly": "#b8cc6a"}),
    (r"carrapatos?|pulgas?|ticks?|fleas?", "beetle", 0.85, {
        "skin": "#8a3f38", "hair": "#4a2a30", "belly": "#c8786a"}),
    (r"larvas?|maggots?|grubs?", "caterpillar", 0.95, {
        "skin": "#ecdcb4", "hair": "#d8b888", "belly": "#b8845c", "gold": "#8a5a3c"}),
    (r"casulos?|cris[ae]lidas?|cocoons?", "cocoon", 1.0, {
        "skin": "#b8a884", "hair": "#8c7a5c", "belly": "#ece4d0", "glow": "#a8f05a"}),
    (r"parasitas?|parasites?", "leech", 0.98, {
        "skin": "#a8486a", "hair": "#6e2c50", "belly": "#e8a4a8", "gold": "#f0c84a"}),
    # --- legends
    (r"wyverns?|wiverns?|serpes?|dragoes bipedes?|dragao bipede", "wyvern", 1.15, {
        "skin": "#4f7a5c", "hair": "#c0833a", "belly": "#d8d09a", "wing": "#3f5f58", "eye": "#ffd84a"}),
    (r"leviatas?|leviathans?|serpentes? marinhas?|serpentes? d[eo] mar|sea serpents?|"
     r"monstros? d(?:o|a) (?:mar|lago)|dragao marinho", "sea_serpent", 1.2, {
        "skin": "#2f7a92", "hair": "#2a4a7c", "belly": "#bfe0cc", "gold": "#e8b04a", "eye": "#ffe27a"}),
    (r"esfinges?|sphinx(?:es)?", "sphinx", 1.12, {
        "skin": "#d8a860", "hair": "#8a5c3a", "belly": "#f0d8a0", "gold": "#f0c04a", "cloth": "#2f62b0",
        "wing": "#e8d8b0"}),
    (r"nagas?|lamias?|gorgonas? serpente|mulher(?:es)? (?:cobra|serpente)|homem (?:cobra|serpente)|"
     r"homens? cobra|snake (?:women|woman|man|men)", "naga", 1.12, {
        "skin": "#3f9a72", "hair": "#256650", "belly": "#e0b088", "cloth": "#8a3a78", "gold": "#f0bc3a",
        "eye": "#c8342a"}),
    (r"xenomorfos?|alien(?:igena)?s? (?:predador(?:es)?|cacador(?:es)?|besta)|xenomorphs?|alien beasts?",
     "stalker", 1.08, {"skin": "#3c4458", "hair": "#6f7f98", "belly": "#8a94a4", "gape": "#a83a5a"}),
    (r"sombras? (?:vivas?|assassinas?|sinistras?|monstros?)|bichos?.papa(?:o|oes)|living shadows?|"
     r"boogeym[ae]n|shades?", "shade", 1.08, {"skin": "#3a2f58", "hair": "#5a4a86", "glow": "#ffe25a"}),
    (r"fogos?.fatuos?|will.o.(?:the.)?wisps?|chamas? vivas?|fogo vivo|living flames?", "wisp", 0.95, {
        "skin": "#3a86e0", "hair": "#6fd0f4", "belly": "#e8fbff", "eye": "#1f2a5a"}),
    (r"genios?(?!\w| (?:d[oae]|louc|mal|maluc))", "genie", 1.05, {
        "skin": "#4a86d8", "hair": "#8fc4f2", "belly": "#cfe6fa", "cloth": "#c8404e",
        "gold": "#e8b53a"}),
    # --- germs, loose parts and weather
    (r"cerebros?(?: (?:flutuantes?|gigantes?|voador(?:es)?|alienigenas?|viv[oa]s?))?|"
     r"(?:floating |giant )?brains?", "brain", 1.0, {
        "skin": "#e8929e", "hair": "#b8506e", "belly": "#f6b8b8", "glow": "#8ae8f4"}),
    (r"(?:caveiras?|cranios?) (?:voador(?:as?|es)|flutuantes?|flamejantes?|de fogo|em chamas)|"
     r"(?:flying|floating|flaming) skulls?", "flying_skull", 0.98, {
        "skin": "#ece6d4", "belly": "#cfc6ae", "bone": "#fbf8ee", "glow": "#ff5a2e"}),
    (r"virus|coronavirus", "virus", 0.98, {"skin": "#5fae58", "hair": "#3a7a50", "gold": "#e0483a"}),
    (r"bacterias?|germes?|microbios?|bacterium|germs?", "germ", 0.98, {
        "skin": "#58a8c8", "hair": "#3a6fa0", "belly": "#a8e0e8"}),
    (r"amebas?|amoebas?|bolhas? (?:viv|monstr|assassin)\w+|the blob", "slime", 1.0, {
        "skin": "#8ac8b8"}),
    (r"nuve(?:m|ns) (?:com raiva|zangadas?|vivas?|de (?:raios?|tempestade)|monstros?|carregadas?|"
     r"malvadas?|furiosas?)|(?:angry|storm|thunder) ?clouds?", "storm_cloud", 1.0, {
        "skin": "#a8b0c8", "hair": "#6c7492", "glow": "#ffe04a", "water": "#6cc3ee"}),
    (r"tentaculos?(?: gigantes?)?|tentacles?", "tentacle", 1.08, {
        "skin": "#8a4a94", "hair": "#5f2f74", "belly": "#f0b4c4", "wood": "#7c7484",
        "boots": "#5a5464"}),
    (r"(?:mao|maos|luva|luvas) (?:gigantes?|flutuantes?|vivas?|voador(?:as?|es)|monstros?)|"
     r"(?:giant|floating) hands?|master hand", "giant_hand", 1.05, {
        "skin": "#ece8f0", "belly": "#c4bcd4", "cloth": "#7a3a8c", "gold": "#e8b43a",
        "glow": "#e0483a"}),
    # --- things with legs
    (rf"(?:pedras?|rochas?|pedregulhos?){_ALIVE}|{_LIVING}(?:rocks?|stones?|boulders?)",
     "living_rock", 1.0, {
        "skin": "#8b90a0", "belly": "#a6abb8", "hair": "#6a9a48", "boots": "#5c6070",
        "pants": "#6c7080"}),
    (rf"cenouras?{_ALIVE}|{_LIVING}carrots?", "living_carrot", 1.0, {
        "skin": "#ec8030", "hair": "#c0602a", "leaf": "#4fa044", "pants": "#a85428", "boots": "#6a4030",
        "gloves": "#f4e8d4"}),
    (rf"batatas?{_ALIVE}|{_LIVING}potato(?:es)?", "living_potato", 1.0, {
        "skin": "#cf9f5c", "hair": "#8f6438", "leaf": "#6fae48", "pants": "#8f6438", "boots": "#5a4034",
        "gloves": "#f4e8d4"}),
    (rf"(?:tomates?|macas?){_ALIVE}|{_LIVING}(?:tomato(?:es)?|apples?)", "living_tomato", 1.0, {
        "skin": "#d8382e", "leaf": "#4a9a40", "pants": "#8a2c30", "boots": "#4a3034",
        "gloves": "#f4e8d4"}),
    (rf"ovos?{_ALIVE}|{_LIVING}eggs?|eggs? with legs", "living_egg", 0.98, {
        "skin": "#f4ecd8", "hair": "#a88f70", "belly": "#8ac078", "pants": "#e89a3a",
        "boots": "#d8822e"}),
    (rf"bombas?{_ALIVE}|{_LIVING}bombs?|bombs? with legs", "living_bomb", 0.98, {
        "skin": "#3c3f58", "hair": "#6a6f88", "belly": "#9aa0bc", "wood": "#d8b478", "pants": "#c88a3a",
        "boots": "#d8702e", "gloves": "#f0ece4"}),
    (r"(?:caixas?|baus?) mimic[oa]s?|caixa monstro", "mimic", 1.0, {
        "skin": "#a8743f", "gape": "#4a1830", "gold": "#c8ccd8", "eye": "#ffd84a", "blush": "#d8486a"}),
    (r"minhoc(?:ao|oes)", "worm", 1.1, {
        "skin": "#c87a6a", "hair": "#9a5450", "belly": "#f0b8a4", "gape": "#8a2440", "wood": "#7a5638",
        "gold": "#e2b05a", "glow": "#ffd84a"}),
    (r"pirarucus?|arapaimas?", "fish", 1.1, {"skin": "#8a5a50"}),
]
