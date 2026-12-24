import { $, AFTER, api, BEFORE, el, fileUrl, learn, name, physiquePicker, shadow } from "./lib.js";

let bodyPicker;
const state = { asset: null, images: new Map(), frames: [], playing: true, index: 0, due: 0, view: 0 };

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
    $("#job span").textContent = (state.part || "") + (job.message || "Na fila");
    await new Promise((done) => setTimeout(done, 250));
    job = await api(`/jobs/${job.id}`);
  }
  if (job.status !== "succeeded") throw new Error(job.error || "A geração foi cancelada");
  await show(job.asset_id);
  await loadGallery();
  return job.asset_id;
}

async function runAll(requests) {
  state.made = [];
  for (const [i, request] of requests.entries()) {
    state.part = requests.length > 1 ? `${i + 1} de ${requests.length}: ` : "";
    state.made.push(await runJob({ ...request, backend: $("#backend").value }));
  }
  state.part = "";
}

const genreOf = (form) => state.capabilities.genres.find((g) => g.name === form.genre.value);

function countMoves() {
  const all = [...document.querySelectorAll("[name=animation]")];
  $("#count").textContent = `(${all.filter((c) => c.checked).length} escolhidas)`;
}

function applyBackend() {
  $("#body").hidden = !["anime", "kit"].includes($("#backend").value);
}

function applyGenre() {
  const form = $("#character");
  const genre = genreOf(form);
  const items = Boolean(genre && !genre.animations.length); // racing and space games
  const wanted = new Set(genre ? genre.animations : ["idle", "walk", "attack"]);
  for (const box of form.querySelectorAll("[name=animation]")) box.checked = wanted.has(box.value);
  $("#moves").open = !genre;
  $("#moves").hidden = items;
  form.eight.parentElement.hidden = items;
  form.prompt.required = !items;
  form.prompt.parentElement.hidden = items;
  form.view.value = genre ? genre.view : "topdown";
  form.size.value = String(genre ? genre.size : 64);
  form.view.closest(".row").hidden = items;
  $("#extras").hidden = !genre || items;
  form.extras.checked = Boolean(genre);
  $("#extras span").textContent = genre ? `Criar também ${genre.extras} itens, efeitos e cenário` : "";
  form.prompt.placeholder = genre && genre.example ? genre.example : "cavaleiro com capa vermelha e machado";
  $("#character .primary").textContent = items ? `Criar pacote (${genre.extras} itens)`
    : genre ? "Criar pacote do jogo" : "Criar personagem";
  countMoves();
}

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
  $("#arena").hidden = meta.task !== "character_animation";
  $("#arena").href = `/v1/assets/${id}/play`;
  $("#zip").href = `/v1/assets/${id}/zip`;
  $("#sheet").src = fileUrl(id, `${meta.name}.png`);
  $("#notes").replaceChildren(...meta.warnings.map((text) => {
    const li = document.createElement("li");
    li.textContent = text.replace(/\b[a-z]+(_[a-z0-9]+)+\b/g, name);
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
    for (const text of [METRICS[m.name] || m.name.replaceAll("_", " "), String(m.value), verdict]) {
      tr.insertCell().textContent = text;
    }
    return tr;
  });
  $("#metrics tbody").replaceChildren(...rows);
  const painted = ["anime", "kit"].includes(meta.backend) && meta.task === "character_animation";
  $("#heal").hidden = $("#heal-note").hidden = !painted;
  $("#heal-all").disabled = !meta.validation?.failed_frames?.length;
  $("#equipment").hidden = true;
  if (meta.character_id) {
    const spec = await api(`/api/v1/characters/${meta.character_id}`);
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
  state.clock = 0;
  for (const id of ["play", "back", "forth", "onion"]) $(`#${id}`).hidden = state.frames.length < 2;
  if (moving()) $("#play").hidden = false;
  $("#boxes").hidden = !state.frames.some((f) => f.hurtbox);
  draw();
}

/** Whether the whole painted scene is shown, whose layers can move past each other. */
const moving = () => state.asset?.scene && state.frames[0]?.name === "cena";

function drawScene(pen, width, height) {
  const seconds = state.clock / 1000;
  const camera = seconds * height * 0.12;
  for (const layer of state.asset.scene.layers) {
    const image = state.images.get(layer.frame);
    const [sx, sy] = layer.scroll_px_per_second;
    const wrap = (value, size) => ((value % size) + size) % size;
    const left = -wrap(camera * layer.parallax - sx * seconds, image.width);
    const top = layer.repeat_y ? wrap(sy * seconds, image.height) - image.height : 0;
    for (let y = top; y < height; y += image.height) {
      for (let x = left; x < width; x += image.width) pen.drawImage(image, Math.round(x), Math.round(y));
    }
  }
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
  const pen = canvas.getContext("2d");
  if (moving() && state.clock) {
    drawScene(pen, frame.w, frame.h);
    $("#which").textContent = "A câmera anda e cada camada se move no seu ritmo";
    return;
  }
  if ($("#onion input").checked) {
    const { frames, index } = state;
    for (const [by, tint] of [[-1, BEFORE], [1, AFTER]]) {
      const other = frames[frame.loop ? (index + by + frames.length) % frames.length : index + by];
      if (!other) continue;
      pen.globalAlpha = 0.45;
      pen.drawImage(shadow(state.images.get(other.name), 0, 0, frame.w, frame.h, tint), 0, 0);
      pen.globalAlpha = 1;
    }
  }
  pen.drawImage(state.images.get(frame.name), 0, 0);
  const defects = Object.keys(DEFECTS).filter((key) => key in (frame.metrics || {})).map((key) => DEFECTS[key]);
  $("#which").textContent = `Quadro ${state.index + 1} de ${state.frames.length}${defects.length ? `. Confira: ${defects.join(", ")}` : ""}`;
  if (!$("#boxes input").checked) return;
  for (const [box, colour] of [[frame.hurtbox, "#2f6bff"], [frame.hitbox, "#ff2f2f"]]) {
    if (!box) continue;
    pen.strokeStyle = colour;
    pen.strokeRect(box[0] + 0.5, box[1] + 0.5, box[2] - box[0] - 1, box[3] - box[1] - 1);
  }
}

function tick(now) {
  if (moving() && state.playing && !$("#canvas").hidden) {
    state.clock += Math.min(now - (state.last || now), 100);
    draw();
  }
  state.last = now;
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
    const first = a.files.find((f) => f.startsWith("preview_"))
      || a.files.find((f) => f === "frames/cena.png") || `${a.name}.png`;
    image.src = fileUrl(a.asset_id, first);
    image.loading = "lazy";
    image.alt = "";
    label.textContent = a.name.replaceAll("_", " ");
    button.title = label.textContent;
    button.append(image, label);
    button.dataset.id = a.asset_id;
    button.onclick = () => (state.picking ? pick(button) : guarded(() => show(a.asset_id)));
    return button;
  }));
  $("#select").hidden = !assets.length;
  if (!assets.length || state.picking) picking(false);
}

const picked = () => [...document.querySelectorAll("#gallery [aria-pressed=true]")];

function pick(button, on = button.getAttribute("aria-pressed") !== "true") {
  button.setAttribute("aria-pressed", String(on));
  const count = picked().length;
  $("#remove").disabled = !count;
  $("#remove").textContent = count ? `Apagar ${count}` : "Apagar";
}

function picking(on) {
  state.picking = on;
  $("#select").textContent = on ? "Cancelar" : "Selecionar";
  $("#select").setAttribute("aria-pressed", String(on));
  $("#all").hidden = $("#remove").hidden = !on;
  for (const button of $("#gallery").children) {
    if (on) pick(button, false);
    else button.removeAttribute("aria-pressed");
  }
}

async function remove(ids) {
  const gone = [];
  try {
    for (const id of ids) {
      await api(`/assets/${id}`, undefined, "DELETE");
      gone.push(id);
    }
  } finally {
    state.gone = gone;
    $("#undo").hidden = !gone.length;
    $("#undo span").textContent = gone.length === 1 ? "1 item apagado." : `${gone.length} itens apagados.`;
    if (state.asset && gone.includes(state.asset.asset_id)) {
      state.view++;
      state.asset = null;
      state.frames = [];
      $("#viewer").hidden = true;
      $("#empty").hidden = false;
    }
    await loadGallery();
  }
}

$("#character").onsubmit = (event) => {
  event.preventDefault();
  const form = event.target;
  guarded(async () => {
    const genre = genreOf(form);
    const seed = Date.now() % 100000;
    const jobs = genre && form.extras.checked
      ? await api(`/genres/${genre.name}/requests?seed=${seed}`) : [];
    if (genre && !genre.animations.length) {
      await runAll(jobs);
      await show(state.made[0]);
      return;
    }
    if (["anime", "kit"].includes($("#backend").value)) {
      if (!genre || genre.name !== "luta") throw new Error("Este motor cria lutadores: escolha o tipo de jogo Luta");
      await runAll([{ task: "fighter", prompt: form.prompt.value.trim(), seed, talents: $("#talents").value.trim(),
        ...bodyPicker.values() }]);
      return;
    }
    const animations = [...form.querySelectorAll("[name=animation]:checked")].map((c) => c.value);
    if (!animations.length) throw new Error("Escolha pelo menos uma animação");
    const size = Number(form.size.value);
    const prompt = form.prompt.value.trim();
    const slug = prompt.normalize("NFD").replace(/[^\w ]/g, "").toLowerCase().trim().replace(/\W+/g, "_");
    const id = `${slug.replace(/^_+/, "").slice(0, 40) || "personagem"}_${Date.now().toString(36)}`;
    const { character } = await api("/api/v1/characters", {
      prompt, id, width: size, height: size, view: form.view.value, style: form.style.value,
      directions: form.eight.checked ? ["S", "SE", "E", "NE", "N", "NW", "W", "SW"]
        : genre && genre.view === form.view.value ? genre.directions : null,
      backend: $("#backend").value, genre: genre ? genre.name : null,
    });
    await runAll([{ task: "character_animation", character_id: character.id, animations },
      ...jobs.map((job) => ({ ...job, style: form.style.value }))]);
    if (jobs.length) await show(state.made[0]);
  });
};

$("#item").onsubmit = (event) => {
  event.preventDefault();
  const form = event.target;
  guarded(() => runJob({
    task: form.task.value, prompt: form.prompt.value, width: Number(form.width.value),
    height: Number(form.height.value), seed: Number(form.seed.value), style: form.style.value,
    ...(form.task.value === "object" ? { view: "side" } : {}),
  }));
};

const ITEMS = { // size in pixel art, size in the other styles, examples
  object: [[64, 64], [256, 256], ["baú de madeira", "carro azul", "espada verde", "plataforma de grama", "ícone de poção roxa"]],
  vfx: [[64, 64], [256, 256], ["explosão", "bola de fogo", "portal roxo", "espinhos de gelo", "raio"]],
  ui: [[64, 28], [192, 84], ["botão azul", "barra de vida", "painel"]],
  background: [[320, 180], [960, 540], ["floresta ao entardecer", "cidade à noite com chuva e carro azul", "caverna com baú", "castelo com barril", "templo japonês com pétalas", "vulcão", "vila à noite", "fundo do mar com baú"]],
};
function applyItem() {
  const form = $("#item");
  const [small, large, examples] = ITEMS[form.task.value];
  [form.width.value, form.height.value] = form.style.value === "pixel_art" ? small : large;
  form.prompt.placeholder = examples[0];
  $("#ideas").replaceChildren(...examples.map((text) => el("button", {
    type: "button", onclick: () => { form.prompt.value = text; } }, text)));
}
$("#item").task.onchange = $("#item").style.onchange = applyItem;
applyItem();

$("#tiles").onsubmit = (event) => {
  event.preventDefault();
  const form = event.target;
  const { material, base } = { material: form.material.value, base: form.base.value };
  const size = Number(form.tile_size.value);
  const seed = Number(form.seed.value);
  guarded(() => runJob({
    task: "tileset", width: size, height: size, seed, style: form.style.value, view: form.view.value, prompt: `${name(material)} sobre ${name(base)}`,
    tileset: {
      name: `${material}_${base}`, material, base, layout: form.layout.value, tile_size: size, seed,
    },
  }));
};

const DEFECTS = { loose_part: "pedaço solto", strange_colour: "mancha de cor", size_pop: "tamanho pula", missing_limb: "mão ausente" };
const METRICS = {
  alpha_leakage: "Pixels meio transparentes", palette_violation_rate: "Cores fora da paleta",
  palette_coverage: "Uso da paleta", clipped_pixels: "Pixels cortados na borda",
  identity_similarity: "Mesmas cores em todos os quadros", silhouette_area_out_of_range: "Tamanho fora do normal",
  loose_part_frames: "Quadros com pedaço solto", strange_colour_frames: "Quadros com mancha de cor",
  size_pop_frames: "Quadros em que o tamanho pula", silhouette_iou: "Menor semelhança entre quadros vizinhos",
  edge_churn: "Contorno que muda", bbox_jitter: "Tremor do corpo", foot_contact_jitter: "Tremor dos pés",
  frame_area_variance: "Variação do volume", loop_closure_error: "Emenda do ciclo", pivot_jitter: "Tremor do pivô",
};

async function heal(frames) {
  const [clip, index] = [$("#clip").value, state.index];
  const made = await api("/regenerate", { asset_id: state.asset.asset_id, frames, region: "frame" });
  await show(made.asset_id);
  $("#clip").value = clip;
  selectClip();
  state.index = index;
  draw();
  await loadGallery();
}
$("#heal-one").onclick = () => guarded(() => heal([state.frames[state.index].name]));
$("#heal-all").onclick = () => guarded(() => heal(state.asset.validation.failed_frames));

$("#equip").onclick = () => guarded(async () => {
  const box = $("#equipment");
  const old = state.asset;
  const before = (await api(`/api/v1/characters/${old.character_id}`)).equipment;
  const equipment = {
    weapon: $("[name=weapon]", box).value, off_hand: $("[name=off_hand]", box).value,
    headgear: $("[name=headgear]", box).value, cape: $("[name=cape]", box).checked,
    backpack: $("[name=backpack]", box).checked,
  };
  if (JSON.stringify(before) === JSON.stringify(equipment)) throw new Error("Nada mudou no equipamento");
  await api(`/api/v1/characters/${old.character_id}/equipment`, { equipment }, "PUT");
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
$("#import input").onchange = (event) => guarded(async () => {
  const body = new FormData();
  body.append("file", event.target.files[0]);
  event.target.value = "";
  const response = await fetch("/v1/assets/import", { method: "POST", body });
  const made = await response.json();
  if (!response.ok) throw new Error(`Não consegui importar: ${made.detail}`);
  await loadGallery();
  await show(made.asset_id);
});
$("#delete").onclick = () => guarded(() => remove([state.asset.asset_id]));
$("#select").onclick = () => picking(!state.picking);
$("#all").onclick = () => [...$("#gallery").children].forEach((b) => pick(b, true));
$("#remove").onclick = () => guarded(() => remove(picked().map((b) => b.dataset.id)));
$("#undo button").onclick = () => guarded(async () => {
  for (const id of [...state.gone].reverse()) await api(`/assets/${id}/restore`, undefined, "POST");
  $("#undo").hidden = true;
  await loadGallery();
});
$("#boxes input").onchange = draw;
$("#clip").onchange = () => { showSheet(false); selectClip(); };
function playing(on) {
  state.playing = on;
  $("#play").textContent = on ? "Pausar" : "Tocar";
}
for (const [id, by] of [["back", -1], ["forth", 1]]) {
  $(`#${id}`).onclick = () => {
    playing(false);
    state.index = (state.index + by + state.frames.length) % state.frames.length;
    draw();
  };
}
$("#onion input").onchange = draw;
$("#play").onclick = () => playing(!state.playing);
$("#toggle").onclick = () => showSheet($("#sheet").hidden);
window.addEventListener("resize", draw);

(async () => {
  try {
    const caps = await api("/capabilities");
    state.capabilities = caps;
    options($("#tiles").material, caps.materials, "grass");
    options($("#tiles").base, caps.materials, "dirt");
    learn(Object.fromEntries(caps.animation_info.map((a) => [a.name, a.label])));
    for (const category of new Set(caps.animation_info.map((a) => a.category))) {
      const group = document.createElement("fieldset");
      const legend = document.createElement("legend");
      legend.textContent = category;
      group.append(legend, ...caps.animation_info.filter((a) => a.category === category).map((a) => {
        const label = document.createElement("label");
        const box = document.createElement("input");
        Object.assign(box, { type: "checkbox", name: "animation", value: a.name });
        label.className = "check";
        label.append(box, a.label);
        return label;
      }));
      $("#animations").append(group);
    }
    $("#animations").onchange = countMoves;
    $("#character").genre.replaceChildren(
      new Option("Livre (eu escolho tudo)", ""), ...caps.genres.map((g) => new Option(g.title, g.name)));
    $("#character").genre.onchange = applyGenre;
    applyGenre();
    const ready = caps.backends.filter((b) => b.ready && b.name !== "mock");
    $("#backend").replaceChildren(
      new Option("Automático", "auto"),
      ...ready.map((b) => new Option(b.neural ? `${b.name} (neural)` : b.name === "kit" ? "Lutador anime pronto" : "Desenho por código", b.name)));
    bodyPicker = physiquePicker(caps);
    $("#body").replaceChildren(
      el("label", {}, "Poderes, estilo de luta e golpes", el("textarea", { id: "talents", rows: 3, maxLength: 4000,
        placeholder: "Estilo de luta: muay thai. Poderes: fogo. Golpes: Bola de Fogo, Joelhada do Tigre" })),
      ...bodyPicker.fields);
    $("#backend").onchange = applyBackend;
    applyBackend();
    $("#engine").textContent = ready.some((b) => b.neural)
      ? "Modelos neurais disponíveis neste computador" : "Rodando sem placa de vídeo";
    await loadGallery();
  } catch (error) {
    $("#engine").textContent = `Sem conexão com o servidor: ${error.message}`;
  }
})();
requestAnimationFrame(tick);
