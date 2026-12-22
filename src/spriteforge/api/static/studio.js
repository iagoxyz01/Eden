"use strict";
const $ = (s, root = document) => root.querySelector(s);
const NAMES = {
  idle: "Parado", walk: "Andar", run: "Correr", attack: "Atacar", hurt: "Ferido", death: "Morrer",
  grass: "Grama", dirt: "Terra", stone: "Pedra", water: "Água", sand: "Areia", lava: "Lava",
  snow: "Neve", wood: "Madeira", brick: "Tijolo", none: "Nada", sword: "Espada", axe: "Machado",
  hammer: "Martelo", dagger: "Adaga", spear: "Lança", staff: "Cajado", bow: "Arco",
  pickaxe: "Picareta", shield: "Escudo", torch: "Tocha", book: "Livro", helmet: "Elmo",
  wizard_hat: "Chapéu de mago", hood: "Capuz", crown: "Coroa", horns: "Chifres",
  straw_hat: "Chapéu de palha", S: "frente", N: "costas", E: "direita", W: "esquerda",
  SE: "frente-direita", SW: "frente-esquerda", NE: "costas-direita", NW: "costas-esquerda",
};
const name = (key) => NAMES[key] || key;
const state = { asset: null, images: new Map(), frames: [], playing: true, index: 0, due: 0, view: 0 };

async function api(path, body, method) {
  const options = body === undefined ? { method: method || "GET" } : {
    method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const response = await fetch("/api/v1" + path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ") : data.detail;
    throw new Error(detail || `O servidor respondeu ${response.status}`);
  }
  return data;
}

function options(select, values, chosen) {
  select.replaceChildren(...values.map((v) => new Option(name(v), v, false, v === chosen)));
}

function busy(on) {
  document.querySelectorAll(".primary, #equip").forEach((b) => { b.disabled = on; });
  $("#job").hidden = !on;
}

async function guarded(work) {
  $("#error").hidden = true;
  $("#job progress").value = 0;
  $("#job span").textContent = "Preparando";
  busy(true);
  try {
    await work();
  } catch (error) {
    $("#error").textContent = error.message;
    $("#error").hidden = false;
  } finally {
    busy(false);
  }
}

async function runJob(request) {
  let job = await api("/jobs", { backend: $("#backend").value, ...request });
  while (job.status === "queued" || job.status === "running") {
    $("#job progress").value = job.progress;
    $("#job span").textContent = job.message || "Na fila";
    await new Promise((done) => setTimeout(done, 250));
    job = await api(`/jobs/${job.id}`);
  }
  if (job.status !== "succeeded") throw new Error(job.error || "A geração foi cancelada");
  await show(job.asset_id);
  await loadGallery();
}

const fileUrl = (id, path) => `/api/v1/assets/${id}/files/${path}`;

async function show(id) {
  const view = ++state.view;
  const meta = await api(`/assets/${id}`);
  const loaded = await Promise.all(meta.frames.map((f) => new Promise((done, fail) => {
    const image = new Image();
    image.onload = () => done([f.name, image]);
    image.onerror = () => fail(new Error(`Não consegui abrir ${f.name}`));
    image.src = fileUrl(id, `frames/${f.name}.png`);
  })));
  if (view !== state.view) return; // a newer click won
  state.asset = meta;
  state.images = new Map(loaded);
  $("#empty").hidden = true;
  $("#viewer").hidden = false;
  $("#title").textContent = meta.prompt || meta.name;
  $("#zip").href = `/api/v1/assets/${id}/zip`;
  $("#sheet").src = fileUrl(id, `${meta.name}.png`);
  $("#notes").replaceChildren(...meta.warnings.map((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    return li;
  }));
  const clips = new Map();
  for (const f of meta.frames) {
    const key = meta.tileset || f.animation === "static" ? f.name : `${f.animation}|${f.direction || ""}`;
    if (!clips.has(key)) clips.set(key, []);
    clips.get(key).push(f);
  }
  state.clips = clips;
  $("#clip").replaceChildren(...[...clips.keys()].map((key) => {
    const [animation, direction] = key.split("|");
    return new Option(direction ? `${name(animation)}, ${name(direction)}` : name(animation), key);
  }));
  if (meta.task === "background") $("#clip").value = [...clips.keys()].at(-1);
  selectClip();
  showSheet(Boolean(meta.tileset));
  const rows = (meta.validation?.metrics || []).map((m) => {
    const tr = document.createElement("tr");
    const verdict = m.passed === null ? "medido" : m.passed ? "aprovado" : "reprovado";
    for (const text of [m.name.replaceAll("_", " "), String(m.value), verdict]) {
      tr.insertCell().textContent = text;
    }
    return tr;
  });
  $("#metrics tbody").replaceChildren(...rows);
  $("#equipment").hidden = true;
  if (meta.character_id) {
    const spec = await api(`/characters/${meta.character_id}`);
    if (view !== state.view || spec.appearance.rig !== "humanoid") return;
    for (const slot of ["weapon", "off_hand", "headgear"]) {
      options($(`#equipment [name=${slot}]`), state.capabilities.equipment[slot], spec.equipment[slot]);
    }
    for (const slot of ["cape", "backpack"]) $(`#equipment [name=${slot}]`).checked = spec.equipment[slot];
    $("#equipment").hidden = false;
  }
}

function selectClip() {
  state.frames = state.clips.get($("#clip").value) || [];
  state.index = 0;
  state.due = 0;
  $("#play").hidden = state.frames.length < 2;
  draw();
}

function draw() {
  const frame = state.frames[state.index];
  if (!frame) return;
  const canvas = $("#canvas");
  const room = $("#screen");
  const fit = Math.min((room.clientWidth - 24) / frame.w, (room.clientHeight - 24) / frame.h);
  const zoom = fit >= 1 ? Math.floor(fit) : fit;
  canvas.width = frame.w;
  canvas.height = frame.h;
  canvas.style.width = `${frame.w * zoom}px`;
  canvas.getContext("2d").drawImage(state.images.get(frame.name), 0, 0);
}

function tick(now) {
  if (state.playing && state.frames.length > 1 && now >= state.due) {
    if (state.due) state.index = (state.index + 1) % state.frames.length;
    const frame = state.frames[state.index];
    const rest = !frame.loop && state.index === state.frames.length - 1 ? 500 : 0;
    state.due = now + frame.duration_ms + rest;
    draw();
  }
  requestAnimationFrame(tick);
}

function showSheet(on) {
  $("#sheet").hidden = !on;
  $("#canvas").hidden = on;
  $("#toggle").textContent = on ? "Ver quadro" : "Ver folha";
  if (!on) draw();
}

async function loadGallery() {
  const assets = await api("/assets?limit=40");
  $("#gallery").replaceChildren(...assets.map((a) => {
    const button = document.createElement("button");
    const image = document.createElement("img");
    const label = document.createElement("span");
    const first = a.files.find((f) => f.startsWith("preview_")) || `${a.name}.png`;
    image.src = fileUrl(a.asset_id, first);
    image.loading = "lazy";
    image.alt = "";
    label.textContent = a.name.replaceAll("_", " ");
    button.title = label.textContent;
    button.append(image, label);
    button.onclick = () => guarded(() => show(a.asset_id));
    return button;
  }));
}

$("#character").onsubmit = (event) => {
  event.preventDefault();
  const form = event.target;
  guarded(async () => {
    const animations = [...form.querySelectorAll("[name=animation]:checked")].map((c) => c.value);
    if (!animations.length) throw new Error("Escolha pelo menos uma animação");
    const size = Number(form.size.value);
    const prompt = form.prompt.value.trim();
    const slug = prompt.normalize("NFD").replace(/[^\w ]/g, "").toLowerCase().trim().replace(/\W+/g, "_");
    const id = `${slug.replace(/^_+/, "").slice(0, 40) || "personagem"}_${Date.now().toString(36)}`;
    const { character } = await api("/characters", {
      prompt, id, width: size, height: size, view: form.view.value, style: form.style.value,
      directions: form.eight.checked ? ["S", "SE", "E", "NE", "N", "NW", "W", "SW"] : null,
      backend: $("#backend").value,
    });
    await runJob({ task: "character_animation", character_id: character.id, animations });
  });
};

$("#item").onsubmit = (event) => {
  event.preventDefault();
  const form = event.target;
  guarded(() => runJob({
    task: form.task.value, prompt: form.prompt.value, width: Number(form.width.value),
    height: Number(form.height.value), seed: Number(form.seed.value),
  }));
};

$("#item").task.onchange = (event) => {
  const form = $("#item");
  const presets = {
    object: [64, 64, "baú de madeira"], vfx: [64, 64, "explosão"], ui: [64, 28, "botão azul"],
    background: [320, 180, "floresta ao entardecer"],
  };
  const [width, height, example] = presets[event.target.value];
  form.width.value = width;
  form.height.value = height;
  form.prompt.placeholder = example;
};

$("#tiles").onsubmit = (event) => {
  event.preventDefault();
  const form = event.target;
  const { material, base } = { material: form.material.value, base: form.base.value };
  const size = Number(form.tile_size.value);
  const seed = Number(form.seed.value);
  guarded(() => runJob({
    task: "tileset", width: size, height: size, seed, prompt: `${name(material)} sobre ${name(base)}`,
    tileset: {
      name: `${material}_${base}`, material, base, layout: form.layout.value, tile_size: size, seed,
    },
  }));
};

$("#equip").onclick = () => guarded(async () => {
  const box = $("#equipment");
  const old = state.asset;
  const before = (await api(`/characters/${old.character_id}`)).equipment;
  const equipment = {
    weapon: $("[name=weapon]", box).value, off_hand: $("[name=off_hand]", box).value,
    headgear: $("[name=headgear]", box).value, cape: $("[name=cape]", box).checked,
    backpack: $("[name=backpack]", box).checked,
  };
  if (JSON.stringify(before) === JSON.stringify(equipment)) throw new Error("Nada mudou no equipamento");
  await api(`/characters/${old.character_id}/equipment`, { equipment }, "PUT");
  // Hair and arms can move when an item changes, so whole frames are redone.
  const made = await api("/regenerate", { asset_id: old.asset_id, frames: ["all"], region: "frame" });
  await show(made.asset_id);
  await loadGallery();
});

document.querySelectorAll("[role=tab]").forEach((tab) => {
  tab.onclick = () => {
    document.querySelectorAll("[role=tab]").forEach((t) => {
      t.setAttribute("aria-selected", String(t === tab));
      $(`#${t.dataset.tab}`).hidden = t !== tab;
    });
  };
});
$("#clip").onchange = () => { showSheet(false); selectClip(); };
$("#play").onclick = () => {
  state.playing = !state.playing;
  $("#play").textContent = state.playing ? "Pausar" : "Tocar";
};
$("#toggle").onclick = () => showSheet($("#sheet").hidden);
window.addEventListener("resize", draw);

(async () => {
  try {
    const caps = await api("/capabilities");
    state.capabilities = caps;
    options($("#tiles").material, caps.materials, "grass");
    options($("#tiles").base, caps.materials, "dirt");
    const wanted = new Set(["idle", "walk", "attack"]);
    $("#animations").append(...caps.animations.map((a) => {
      const label = document.createElement("label");
      const box = document.createElement("input");
      Object.assign(box, { type: "checkbox", name: "animation", value: a, checked: wanted.has(a) });
      label.className = "check";
      label.append(box, name(a));
      return label;
    }));
    const ready = caps.backends.filter((b) => b.ready && b.name !== "mock");
    $("#backend").replaceChildren(
      new Option("Automático", "auto"),
      ...ready.map((b) => new Option(b.neural ? `${b.name} (neural)` : "Sem GPU", b.name)));
    $("#engine").textContent = ready.some((b) => b.neural)
      ? "Modelos neurais disponíveis neste computador" : "Rodando sem placa de vídeo";
    await loadGallery();
  } catch (error) {
    $("#engine").textContent = `Sem conexão com o servidor: ${error.message}`;
  }
})();
requestAnimationFrame(tick);
