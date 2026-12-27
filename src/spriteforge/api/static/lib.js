// Small helpers shared by every screen.
export const $ = (selector, root = document) => root.querySelector(selector);

// el("button.primary", { onclick }, "Text", child) builds one element.
export function el(kind, props = {}, ...children) {
  const [tag, ...classes] = kind.split(".");
  const node = document.createElement(tag);
  if (classes.length) node.className = classes.join(" ");
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "style") node.style.cssText = value;
    else if (key.startsWith("aria-") || key.startsWith("data-") || key === "role" || key === "for") {
      node.setAttribute(key, value);
    } else node[key] = value;
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

async function answer(response) {
  const data = await response.json().catch(() => ({}));
  if (response.ok) return data;
  const detail = Array.isArray(data.detail)
    ? data.detail.map((d) => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ") : data.detail;
  const error = new Error(detail || `O servidor respondeu ${response.status}`);
  error.status = response.status;
  throw error;
}

export async function api(path, body, method) {
  const options = body === undefined ? { method: method || "GET" } : {
    method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  return answer(await fetch(path.startsWith("/api/") ? path : "/v1" + path, options));
}

export async function send(path, file) {
  const body = new FormData();
  body.append("file", file);
  return answer(await fetch("/v1" + path, { method: "POST", body }));
}

// Wait for a job. The progress bar in the side rail shows it from any screen.
export async function follow(job, tell = () => {}) {
  while (!job.finished_at) {
    tell(job);
    await new Promise((done) => setTimeout(done, 300));
    job = await api(`/jobs/${job.id}`);
  }
  if (job.status !== "succeeded") throw new Error(job.error || "A tarefa foi cancelada");
  return job;
}

export const picture = (url) => new Promise((done, fail) => {
  const image = new Image();
  image.onload = () => done(image);
  image.onerror = () => fail(new Error(`Não consegui abrir ${url}`));
  image.src = url;
});

export const fileUrl = (asset, path) => `/v1/assets/${asset}/files/${path}`;

let timer = 0;
export function say(text, bad = false) {
  const box = $("#toast");
  box.textContent = text;
  box.className = bad ? "bad" : "";
  box.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => { box.hidden = true; }, bad ? 9000 : 4000);
}

const LABELS = {
  katana: "Katana", greatsword: "Espadão", scythe: "Foice", mace: "Maça", trident: "Tridente", club: "Porrete",
  bat: "Taco de beisebol", pipe: "Cano de ferro", wrench: "Chave inglesa", crowbar: "Pé de cabra", bottle: "Garrafa quebrada",
  cowboy_hat: "Chapéu de cowboy", pirate_hat: "Chapéu de pirata", bandana: "Bandana", kabuto: "Kabuto",
  viking_helmet: "Elmo viking", chef_hat: "Chapéu de cozinheiro", goggles: "Óculos de aviador",
  laser_sword: "Espada de laser", scepter: "Cetro", broom: "Vassoura", hoe: "Enxada", fishing_rod: "Vara de pescar",
  watering_can: "Regador", lute: "Alaúde", lantern: "Lanterna", basket: "Cesta", teddy: "Ursinho", flowers: "Flores",
  sack: "Saco", ball: "Bola", surfboard: "Prancha", basketball: "Bola de basquete", case: "Maleta",
  bucket: "Balde", potion: "Poção", grenade: "Granada", skull: "Caveira", mug: "Caneca",
  bazooka: "Bazuca", chainsaw: "Motosserra", nunchaku: "Nunchaku", frying_pan: "Frigideira", arm_cannon: "Canhão no braço", hook: "Gancho", halberd: "Alabarda", racket: "Raquete", flamethrower: "Lança-chamas", space_helmet: "Capacete espacial",
  police_cap: "Quepe", nurse_cap: "Touca de enfermeira", antlers: "Galhada", feathers: "Cocar", beanie: "Gorro",
  pistol: "Pistola", rifle: "Fuzil", headband: "Faixa", cap: "Boné",
  grass: "Grama", dirt: "Terra", stone: "Pedra", water: "Água", sand: "Areia", lava: "Lava",
  snow: "Neve", wood: "Madeira", brick: "Tijolo", none: "Nada", sword: "Espada", axe: "Machado",
  hammer: "Martelo", dagger: "Adaga", spear: "Lança", staff: "Cajado", bow: "Arco",
  pickaxe: "Picareta", shield: "Escudo", torch: "Tocha", book: "Livro", helmet: "Elmo",
  wizard_hat: "Chapéu de mago", hood: "Capuz", crown: "Coroa", horns: "Chifres",
  straw_hat: "Chapéu de palha", S: "frente", N: "costas", E: "direita", W: "esquerda",
  SE: "frente-direita", SW: "frente-esquerda", NE: "costas-direita", NW: "costas-esquerda",
  // attributes of a character
  species: "Espécie", hair: "Cabelo", face: "Rosto", skin: "Pele", eyes: "Olhos", outfit: "Roupa",
  headgear: "Cabeça", accessories: "Acessórios", weapon: "Arma", off_hand: "Mão livre",
  body_type: "Corpo", height_heads: "Altura em cabeças", palette: "Paleta",
  gender_presentation: "Gênero", age_range: "Idade", name: "Nome", personality: "Personalidade",
  origin: "Origem", archetype: "Classe", combat_style: "Estilo de luta", abilities: "Habilidades",
  powers: "Poderes", moves: "Golpes",
  // parts of a package
  identity_card: "Ficha de identidade", thumbnails: "Miniaturas", audio_hooks: "Sons", portrait: "Retrato", model_sheet: "Model sheet",
  sprites: "Sprites", hitboxes: "Áreas de acerto", hurtboxes: "Áreas do corpo",
  combat_data: "Dados de combate", vfx: "Efeitos", state_machine: "Estados", impact: "Impacto",
  projectile: "Projétil", trail: "Rastro",
};
export const learn = (more) => Object.assign(LABELS, more);
export const name = (key) => LABELS[key] || String(key).replaceAll("_", " ");

/** Body, height and borrowed parts of a painted fighter. Empty choices leave it to the text. */
export function physiquePicker({ physiques, gear, overworld }) {
  const usable = physiques.filter((p) => p.ready);
  const list = (first) => el("select", {}, new Option(first, ""),
    el("optgroup", { label: "Pessoas" }, usable.filter((p) => !p.creature).map((p) => new Option(p.label, p.name))),
    el("optgroup", { label: "Criaturas" }, usable.filter((p) => p.creature).map((p) => new Option(p.label, p.name))));
  const body = list("Pelo texto");
  const height = el("select", {}, new Option("Do corpo", ""),
    ...[["Muito baixo", 0.7], ["Baixo", 0.85], ["Médio", 1], ["Alto", 1.12], ["Muito alto", 1.25], ["Gigante", 1.4]]
      .map(([label, value]) => new Option(label, value)));
  const head = el("select");
  const fill = () => {
    const own = usable.find((p) => p.name === body.value)?.heads || [];
    const kept = head.value;
    head.replaceChildren(new Option("Pelo texto", ""), new Option("Do corpo", "own"), ...own.map((h) => new Option(h.label, h.name)));
    head.value = [...head.options].some((o) => o.value === kept) ? kept : "";
  };
  body.addEventListener("change", fill);
  fill();
  const definition = el("select", {}, new Option("HD, mais detalhe", "hd"), new Option("Normal, mais rápida", "normal"));
  const parts = [["head", "Cabeça"], ["arm_near", "Braço da frente"], ["arm_far", "Braço de trás"], ["legs", "Pernas"]]
    .map(([key, label]) => [key, label, list("Do corpo")]);
  const wear = [["weapon", "Arma"], ["wing", "Asas"], ["tail", "Cauda"], ["arms", "Braços"]]
    .map(([kind, label]) => [label, gear.filter((g) => g.kind === kind)]).filter(([, all]) => all.length)
    .map(([label, all]) => [label, el("select", {}, new Option("Pelo texto", ""), new Option("Sem", "-"),
      all.map((g) => new Option(g.label, g.name)))]);
  const { figures = [], heads = [] } = overworld || {};
  const figure = el("select", {}, new Option("Pelo texto", ""), figures.map((f) => new Option(f.label, f.name)));
  const face = el("select", {}, new Option("Pelo texto", ""), new Option("Do personagem", "own"), heads.map((h) => new Option(h.label, h.name)));
  figure.addEventListener("change", () => {
    face.disabled = Boolean(figures.find((f) => f.name === figure.value)?.creature);
    if (face.disabled) face.value = "";
  });
  let above = false;
  return {
    /** The figures seen from above have bodies and heads of their own; the weapon and the definition are the same. */
    fromAbove(on) {
      above = on;
      for (const field of [figure, face]) {
        field.closest("label").hidden = !on;
        if (!on) field.value = "";
      }
      for (const field of [body, height, head, ...parts.map((p) => p[2]), ...wear.slice(1).map((w) => w[1])]) {
        field.closest("label").hidden = on;
        if (on) field.value = "";
      }
      parts[0][2].closest("details").hidden = on;
    },
    fields: [
      el("div.row", {}, wear.map(([label, select]) => el("label", {}, label, select))),
      el("div.row", {}, el("label", {}, "Corpo", body), el("label", {}, "Altura", height), el("label", {}, "Cabelo", head),
        el("label", { hidden: true }, "Personagem", figure), el("label", { hidden: true }, "Cabeça", face),
        el("label", {}, "Definição", definition)),
      el("details", {}, el("summary", {}, "Misturar partes"),
        el("div.row", {}, parts.map(([, label, select]) => el("label", {}, label, select))))],
    values: () => ({
      physique: (above ? figure : body).value || null, stature: height.value ? Number(height.value) : null,
      head_style: (above ? face : head).value || null, definition: definition.value,
      gear: wear.some(([, s]) => s.value) ? wear.map(([, s]) => s.value).filter((v) => v && v !== "-") : null,
      parts: Object.fromEntries(parts.filter(([, , s]) => s.value).map(([key, , s]) => [key, s.value])),
    }),
  };
}

// Onion skin: the frame before in red and the frame after in blue.
export const [BEFORE, AFTER] = ["#ff4a3d", "#3d9bff"];
const inks = new Map();
export function shadow(image, x, y, w, h, tint) {
  const key = [image.src, x, y, w, h, tint].join();
  if (inks.has(key)) return inks.get(key);
  const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const pen = canvas.getContext("2d");
  pen.drawImage(image, x, y, w, h, 0, 0, w, h);
  pen.globalCompositeOperation = "source-atop";
  pen.globalAlpha = 0.6;
  pen.fillStyle = tint;
  pen.fillRect(0, 0, w, h);
  if (inks.size > 80) inks.clear();
  inks.set(key, canvas);
  return canvas;
}
