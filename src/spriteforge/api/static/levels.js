// Playable levels: choose the game, the place and who plays, then play here or take the file away.
import { api, el, say } from "./lib.js";

let last = { genre: "plataforma", scene: "", who: "", hero: "", foes: "", boss: "", seed: 1 };
let address = "";

const select = (label, options, value) => {
  const box = el("select", {}, options.map(([key, text]) => el("option", { value: key }, text)));
  box.value = options.some(([key]) => key === value) ? value : options[0][0];
  return [box, el("label", {}, label, box)];
};

async function page(url) {
  const response = await fetch(url);
  if (response.ok) return response.blob();
  const { detail } = await response.json().catch(() => ({}));
  throw new Error(typeof detail === "string" ? detail : `O servidor respondeu ${response.status}`);
}

export async function levels(view) {
  const [{ games, scenes, flights }, characters] = await Promise.all([api("/levels"), api("/characters")]);
  const [game, gameLabel] = select("Jogo", games.map((g) => [g.genre, g.title]), last.genre);
  const [place, placeLabel] = select("Lugar", [["", "O que o texto disser"]], "");
  const [who, whoLabel] = select("Quem joga", [["", "Pelo texto"], ...characters.map((c) => [c.character_id, c.name || "Sem nome"])], last.who);
  const hero = el("textarea", { rows: 3, maxLength: 2000, value: last.hero });
  const heroLabel = el("label", {}, "Descreva quem joga", hero);
  const foes = el("input", { maxLength: 400, value: last.foes, placeholder: "lobo, corvo, aranha" });
  const boss = el("input", { maxLength: 200, value: last.boss, placeholder: "dragão azul" });
  const bossLabel = el("label", {}, "Chefe (opcional)", boss);
  const seed = el("input", { type: "number", min: 0, max: 4294967295, value: last.seed });
  const dice = el("button", { type: "button" }, "Sortear caminho");
  const make = el("button.primary", {}, "Montar fase");
  const status = el("p.soft", { role: "status" }, "A fase aparece aqui, pronta para jogar.");
  const stage = el("section", { style: "display:grid;gap:12px", "aria-label": "Fase" }, status);

  const fit = () => {
    const now = games.find((g) => g.genre === game.value);
    const spots = now.scenes ? scenes : flights, kept = place.value || last.scene;
    place.replaceChildren(...[["", "O que o texto disser"], ...spots.map((s) => [s.name, s.label])].map(([key, text]) => el("option", { value: key }, text)));
    place.value = spots.some((s) => s.name === kept) ? kept : "";
    whoLabel.hidden = !now.scenes;
    bossLabel.hidden = !now.boss;
    heroLabel.hidden = Boolean(now.scenes && who.value);
    hero.placeholder = now.genre === "rpg_turnos" ? "mago de barba branca; ninja com katana; arqueira elfa" : now.scenes ? "raposa ninja com katana no deserto" : "submarino amarelo";
  };
  game.onchange = who.onchange = fit;
  fit();
  dice.onclick = () => { seed.value = 2 + Math.floor(Math.random() * 9998); };

  const form = el("form", {}, gameLabel, placeLabel, whoLabel, heroLabel,
    el("label", {}, "Inimigos, separados por vírgula (opcional)", foes), bossLabel,
    el("label", {}, "Caminho (número)", seed), el("div.bar", {}, make, dice));
  form.onsubmit = async (e) => {
    e.preventDefault();
    const { scenes: places, boss: bossy } = games.find((g) => g.genre === game.value);
    last = { genre: game.value, scene: place.value, who: who.value, hero: hero.value, foes: foes.value, boss: boss.value, seed: seed.value || 1 };
    const query = new URLSearchParams({ seed: last.seed });
    if (last.scene) query.set("scene", last.scene);
    if (last.foes.trim()) query.set("foes", last.foes.trim());
    if (bossy && last.boss.trim()) query.set("boss", last.boss.trim());
    let url = `/v1/genres/${last.genre}/level.html?`;
    if (places && last.who) {
      query.set("genre", last.genre);
      url = `/v1/characters/${encodeURIComponent(last.who)}/level.html?`;
    } else if (last.hero.trim()) query.set("hero", last.hero.trim());
    make.disabled = true;
    stage.replaceChildren(status);
    status.textContent = "Desenhando a fase. Leva alguns segundos.";
    try {
      const file = await page(url + query);
      if (address) URL.revokeObjectURL(address);
      address = URL.createObjectURL(file);
      const frame = el("iframe", { src: address, title: "Fase jogável", allow: "autoplay; fullscreen",
        style: `width:100%;aspect-ratio:${last.genre === "rpg_turnos" ? 1.05 : 1.5};min-height:${last.genre === "rpg_turnos" ? 640 : 360}px;border:1px solid var(--seam);display:block` });
      frame.onload = () => frame.focus();
      stage.replaceChildren(frame, el("div.bar", {},
        el("a.button", { href: address, download: `fase-${last.genre}.html` }, "Baixar a fase"),
        el("a.button", { href: url.replace("level.html", "level.zip") + query, download: `fase-${last.genre}.zip` }, "Baixar para o seu motor"),
        el("a.button", { href: address, target: "_blank", rel: "noopener" }, "Abrir em outra aba"),
        el("span.soft", {}, "A fase funciona sem internet. O pacote para o motor traz as imagens e o mapa em JSON.")));
    } catch (error) {
      status.textContent = "A fase não foi montada.";
      say(error.message, true);
    } finally { make.disabled = false; }
  };
  view.replaceChildren(el("h1", {}, "Fases"),
    el("p.soft", {}, "Um jogo pequeno em pixel art, visto de lado, com o seu personagem. No RPG de turnos, separe até três heróis com ponto e vírgula."),
    el("div.two.left", {}, form, stage));
}
