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
