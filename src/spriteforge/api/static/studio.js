import { $, AFTER, api, BEFORE, el, fileUrl, learn, name, physiquePicker, shadow } from "./lib.js";

let bodyPicker;
const state = { asset: null, images: new Map(), frames: [], playing: true, index: 0, due: 0, view: 0, assets: [], selected: new Set(), busy: false };
const TYPES = { character_animation: "Personagem animado", character_sprite: "Personagem", model_sheet: "Model sheet", fighter: "Lutador", object: "Objeto / arma", vfx: "Efeito", ui: "Interface", tileset: "Tileset", background: "Cenário" };
const VIEWS = { side: "Lateral", topdown: "Superior", isometric: "Isométrica", overhead: "Aérea" };
// The vehicles that the race track takes (SIZES in race.py).
const RIDES = /(?<!\p{L})(carros?|viaturas?|t[aá]xis?|karts?|motos?|motocicletas?|[oô]nibus|caminh(ão|ao|ões|oes)|ambul[aâ]ncias?|trator(es)?|tanques?|jipes?|kombis?|vans?|furg(ão|ões|ao|oes)|picapes?|limusines?|convers[ií]ve(l|is)|bug(gy|ies|ue)|monster truck|jeeps?|guinchos?|blindados?|rolo compressor|carrinho de golfe)(?!\p{L})/iu;
const isCharacter = (task) => ["character_animation", "character_sprite", "model_sheet", "fighter"].includes(task);
const fighterBackend = (backend) => ["anime", "kit"].includes(backend);

function options(select, values, chosen) {
  select.replaceChildren(...values.map((v) => new Option(name(v), v, false, v === chosen)));
}

function busy(on) {
  state.busy = on;
  for (const form of document.querySelectorAll("#workshop form")) form.inert = on;
  for (const tab of document.querySelectorAll("#workshop [role=tab]")) tab.disabled = on;
  document.querySelectorAll("#workshop .primary, #equip, #backend, #delete, #heal-one, #heal-all").forEach(b => { b.disabled = on; });
  if (!on) $("#heal-all").disabled = !state.asset?.validation?.failed_frames?.length;
  updateSelection();
  $("#job").hidden = !on;
}

function errorOf(error) {
  $("#error").textContent = error.message;
  $("#error").hidden = false;
}

async function guarded(work) {
  if (state.busy) return;
  $("#error").hidden = true;
  $("#job progress").value = 0;
  $("#job-percent").textContent = "0%";
  $("#job span").textContent = "Preparando";
  state.cancelled = false;
  busy(true);
  try {
    await work();
  } catch (error) {
    errorOf(error);
  } finally {
    state.currentJob = null;
    $("#cancel-job").hidden = true;
    busy(false);
  }
}

async function runJob(request) {
  let job = await api("/jobs", { backend: $("#backend").value, ...request });
  state.currentJob = job.id;
  $("#cancel-job").hidden = !["queued", "running"].includes(job.status);
  $("#cancel-job").disabled = state.cancelled;
  while (job.status === "queued" || job.status === "running") {
    $("#job progress").value = job.progress || 0;
    $("#job-percent").textContent = Math.round((job.progress || 0) * 100) + "%";
    $("#job span").textContent = (state.part || "") + (job.message || "Na fila");
    await new Promise(done => setTimeout(done, 300));
    job = await api("/jobs/" + job.id);
  }
  state.currentJob = null;
  $("#cancel-job").hidden = true;
  if (job.status !== "succeeded") throw new Error(job.error || "A geração foi cancelada");
  $("#job progress").value = 1;
  $("#job-percent").textContent = "100%";
  $("#job span").textContent = "Asset pronto";
  return job.asset_id;
}

async function runAll(requests) {
  state.made = [];
  try {
    for (const [i, request] of requests.entries()) {
      if (state.cancelled) break;
      state.part = requests.length > 1 ? (i + 1) + " de " + requests.length + ": " : "";
      state.made.push(await runJob(request));
    }
  } finally {
    state.part = "";
    if (state.made.length) await Promise.all([show(state.made[0]), loadGallery()]);
  }
}

$("#cancel-job").onclick = async () => {
  if (!state.currentJob) return;
  state.cancelled = true;
  $("#cancel-job").disabled = true;
  try {
    await api("/jobs/" + state.currentJob + "/cancel", {}, "POST");
  } catch (error) {
    errorOf(error);
  }
};

const genreOf = (form) => state.capabilities.genres.find((g) => g.name === form.genre.value);

function countMoves() {
  const all = [...document.querySelectorAll("[name=animation]")];
  $("#count").textContent = `(${all.filter((c) => c.checked).length} escolhidas)`;
}

const paintedGenres = () => state.capabilities.genres.filter((g) => g.painted).map((g) => g.title).join(", ");

function applyBackend() {
  if (!state.capabilities) return;
  const form = $("#character");
  const genre = genreOf(form);
  const allowed = !form.hidden && Boolean(genre?.painted);
  const select = $("#backend");
  for (const opt of select.options) opt.disabled = fighterBackend(opt.value) && !allowed;
  if (fighterBackend(select.value) && !allowed) select.value = "auto";
  const fighter = allowed && fighterBackend(select.value);
  $("#body").hidden = !fighter;
  if ($("#role")) $("#role").parentElement.hidden = genre?.name === "luta";
  bodyPicker?.fromAbove(genre?.view === "topdown");
  if ($("#cast")) $("#cast").hidden = !genre?.painted || genre.name === "luta";
  $("#preview-mode").hidden = fighter || Boolean(genre && !genre.animations.length) ||
    !state.capabilities.backends.some(b => b.name === "procedural" && b.ready);
  $("#character-style").hidden = fighter;
  form.view.closest(".row").hidden = fighter || form.hidden || Boolean(genre && !genre.animations.length);
  $("#moves").hidden = fighter || Boolean(genre && !genre.animations.length);
  form.eight.parentElement.hidden = fighter || Boolean(genre && !genre.animations.length);
  $("#backend-help").textContent = fighter ? "Personagem anime pintado: movimentos e resolução definidos pelo motor; extras usam modo automático."
    : allowed ? "Escolha Kit/Anime para personagens pintados; os demais motores usam a configuração acima."
      : `Kit/Anime pinta personagens de: ${paintedGenres()}. Para outros jogos, use um motor geral.`;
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
  $("#extras span").textContent = genre ? `Criar também ${genre.extras} itens, efeitos e cenário`
    + (genre.foes?.length ? `, e ${genre.foes.length} personagens: ${genre.foes.join(", ")}` : "")
    + (genre.boss ? `. Chefe: ${genre.boss}` : "") : "";
  form.prompt.placeholder = genre && genre.example ? genre.example : "cavaleiro com capa vermelha e machado";
  $("#character .primary").textContent = items ? `Criar pacote (${genre.extras} itens)`
    : genre ? "Criar pacote do jogo" : "Criar personagem";
  $("#genre-info").textContent = genre ? (VIEWS[genre.view] || genre.view) + " · " + genre.animations.length + " animações · " + genre.extras + " extras" : "Defina a vista, o estilo e as animações livremente.";
  countMoves();
  applyBackend();
}

async function show(id) {
  const view = ++state.view;
  const meta = await api(`/assets/${id}`);
  if (view !== state.view) return;
  if (!meta.frames?.length) throw new Error("Este asset não contém quadros para visualizar.");
  state.asset = meta;
  state.images = new Map();
  state.frames = [];
  $("#empty").hidden = true;
  $("#viewer").hidden = false;
  $("#title").textContent = meta.prompt || meta.name;
  $("#asset-type").textContent = TYPES[meta.task] || name(meta.task);
  $("#asset-meta").textContent = meta.width + " × " + meta.height + " px · " + meta.frames.length + " quadros · " + name(meta.style);
  const verdict = $("#asset-verdict");
  verdict.dataset.status = meta.validation ? meta.validation.passed ? "pass" : "fail" : "unknown";
  verdict.textContent = meta.validation ? meta.validation.passed ? "Validação aprovada" : "Requer revisão" : "Sem validação";
  $("#asset-id").textContent = meta.asset_id;
  $("#asset-id").title = meta.asset_id;
  const facts = [["Motor", meta.backend], ["Modelo", meta.model], ["Seed", meta.seed],
    ["Estilo", name(meta.style)], ["Vista solicitada", VIEWS[meta.request?.view] || "—"],
    ["Licença do modelo", meta.model_license], ["Quadros sinalizados", meta.validation ? meta.validation.failed_frames?.length || 0 : "—"],
    ["Avisos", meta.warnings?.length || 0]];
  $("#asset-facts").replaceChildren(...facts.map(([label, value]) =>
    el("div", {}, el("dt", {}, label), el("dd", {}, String(value ?? "—")))));
  const palette = $("#asset-palette");
  palette.hidden = !meta.palette?.length;
  palette.replaceChildren(el("span", {}, "Paleta · " + (meta.palette?.length || 0) + " cores"),
    ...(meta.palette || []).slice(0, 64).map(colour => el("i", { title: colour, style: /^#[0-9a-f]{6}$/i.test(colour) ? "background:" + colour : "" })));
  $("#arena").hidden = meta.task !== "character_animation";
  $("#arena").href = "/v1/assets/" + id + "/play";
  $("#level").hidden = $("#arena").hidden || !meta.character_id;
  $("#level").href = "/v1/characters/" + meta.character_id + "/level.html";
  $("#level").textContent = "Jogar uma fase ↗";
  if (meta.task === "object" && RIDES.test(meta.request?.prompt)) {
    $("#level").hidden = false;
    $("#level").href = "/v1/genres/corrida/level.html?hero=" + encodeURIComponent(meta.request.prompt);
    $("#level").textContent = "Dirigir na pista ↗";
  }
  $("#zip").href = "/v1/assets/" + id + "/zip";
  $("#toggle").hidden = meta.request?.output?.spritesheet === false;
  $("#sheet").removeAttribute("src");
  $("#canvas").style.imageRendering = meta.style === "pixel_art" ? "pixelated" : "auto";
  $("#sheet").style.imageRendering = $("#canvas").style.imageRendering;
  $("#repeat-toggle").hidden = !meta.tileset;
  $("#repeat-toggle input").checked = false;
  $("#onion input").checked = false;
  $("#boxes input").checked = false;
  $("#pivot-toggle input").checked = false;
  $("#backdrop").value = "checker";
  $("#screen").dataset.backdrop = "checker";
  playing(!matchMedia("(prefers-reduced-motion: reduce)").matches);
  for (const button of $("#gallery").children) button.dataset.current = String(button.dataset.id === id);
  $("#notes").replaceChildren(...(meta.warnings || []).map((text) => {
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
  showSheet(false);
  selectClip();
  const rows = (meta.validation?.metrics || []).map((m) => {
    const tr = document.createElement("tr");
    const verdict = m.passed == null ? "medido" : m.passed ? "aprovado" : "reprovado";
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
    const spec = await api(`/api/v1/characters/${meta.character_id}`).catch(() => null);
    if (view !== state.view || spec?.appearance?.rig !== "humanoid") return;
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
  const animated = state.frames.length > 1;
  for (const id of ["play", "back", "forth", "onion"]) $("#" + id).hidden = !animated;
  if (moving()) $("#play").hidden = false;
  $("#boxes").hidden = !state.frames.some(f => f.hurtbox || f.hitbox);
  $("#effects-toggle").hidden = !state.frames.some(f => f.effects?.length);
  $("#scrubber").max = Math.max(0, state.frames.length - 1);
  $("#scrubber").disabled = !animated;
  $("#clip-duration").textContent = state.frames.length + " quadros · " + state.frames.reduce((n, f) => n + f.duration_ms, 0) + " ms";
  $("#frame-strip").replaceChildren(...state.frames.map((frame, i) =>
    el("button", { type: "button", title: frame.name + " · " + frame.duration_ms + " ms",
      "data-phase": frame.phase || "", "data-defect": String(isDefect(frame)), "aria-pressed": "false",
      onclick: () => seek(i) }, String(i + 1), el("small", {}, frame.duration_ms + "ms"))));
  draw();
}

function isDefect(frame) {
  return Boolean(state.asset?.validation?.failed_frames?.includes(frame.name) ||
    Object.keys(DEFECTS).some(key => key in (frame.metrics || {})));
}

function seek(index) {
  if (!state.frames.length) return;
  playing(false);
  state.index = Math.min(Math.max(0, index), state.frames.length - 1);
  state.due = 0;
  showSheet(false);
  // Scroll the strip only; do not pull the whole page away from the viewport.
  const button = $("#frame-strip").children[state.index];
  if (button) {
    const strip = $("#frame-strip");
    if (button.offsetLeft < strip.scrollLeft) strip.scrollLeft = button.offsetLeft;
    else if (button.offsetLeft + button.offsetWidth > strip.scrollLeft + strip.clientWidth)
      strip.scrollLeft = button.offsetLeft + button.offsetWidth - strip.clientWidth;
  }
}

const moving = () => state.asset?.scene && state.frames[0]?.name === "cena";
const framePath = frame => "frames/" + frame.name + ".png";

// Demand-load a few frames rather than decoding hundreds of PNGs before first paint.
// Bound the cache and ignore callbacks from an earlier asset.
function imageAt(path) {
  const images = state.images;
  let entry = images.get(path);
  if (entry) {
    images.delete(path);
    images.set(path, entry);
    return entry;
  }
  const image = new Image();
  entry = { image, status: "loading" };
  images.set(path, entry);
  while (images.size > 64) {
    const oldest = [...images].find(([, item]) => item.status !== "loading");
    if (!oldest) break;
    images.delete(oldest[0]);
  }
  image.onload = () => {
    entry.status = "ready";
    if (state.images === images) draw();
  };
  image.onerror = () => {
    entry.status = "error";
    if (state.images === images) draw();
  };
  image.src = fileUrl(state.asset.asset_id, path);
  return entry;
}

function readyImage(path) {
  const item = imageAt(path);
  return item.status === "ready" ? item.image : null;
}

function loading(text = "") {
  const node = $("#preview-loading");
  node.hidden = !text;
  node.textContent = text;
}

function drawScene(pen, width, height) {
  const seconds = state.clock / 1000;
  const camera = seconds * height * 0.12;
  const layers = state.asset.scene.layers.map(layer => [layer, readyImage("frames/" + layer.frame + ".png")]);
  if (layers.some(([, image]) => !image)) return false;
  for (const [layer, image] of layers) {
    const [sx, sy] = layer.scroll_px_per_second;
    const wrap = (value, size) => ((value % size) + size) % size;
    const left = -wrap(camera * layer.parallax - sx * seconds, image.width);
    const top = layer.repeat_y ? wrap(sy * seconds, image.height) - image.height : 0;
    for (let y = top; y < height; y += image.height) {
      for (let x = left; x < width; x += image.width) pen.drawImage(image, Math.round(x), Math.round(y));
    }
  }
  return true;
}

function draw() {
  const frame = state.frames[state.index];
  const canvas = $("#canvas");
  const room = $("#screen");
  if (!frame || canvas.hidden || $("#workshop").hidden || !room.clientWidth) return;
  const repeat = state.asset.tileset && $("#repeat-toggle input").checked ? 3 : 1;
  const width = frame.w * repeat, height = frame.h * repeat;
  const fit = Math.max(.05, Math.min((room.clientWidth - 24) / width, (room.clientHeight - 24) / height));
  const zoom = $("#zoom").value === "fit" ? (state.asset.style === "pixel_art" && fit >= 1 ? Math.floor(fit) : fit)
    : Number($("#zoom").value);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  canvas.style.width = width * zoom + "px";
  canvas.style.height = height * zoom + "px";
  $("#frame-size").textContent = frame.w + " × " + frame.h + " px · " + Math.round(zoom * 100) + "%";
  $("#scrubber").value = state.index;
  const buttons = $("#frame-strip").children;
  if (state.marked !== buttons[state.index]) {
    state.marked?.setAttribute("aria-pressed", "false");
    state.marked = buttons[state.index];
    state.marked?.setAttribute("aria-pressed", "true");
  }
  $("#frame-download").href = fileUrl(state.asset.asset_id, framePath(frame));
  $("#frame-download").download = frame.name + ".png";
  const defects = Object.keys(DEFECTS).filter(key => key in (frame.metrics || {})).map(key => DEFECTS[key]);
  $("#which").textContent = "Quadro " + (state.index + 1) + "/" + state.frames.length + " · " + frame.duration_ms + " ms"
    + (isDefect(frame) ? " · Revisar" : "") + (defects.length ? ": " + defects.join(", ") : "");
  const pen = canvas.getContext("2d");
  pen.clearRect(0, 0, width, height);
  pen.imageSmoothingEnabled = state.asset.style !== "pixel_art";
  const entry = imageAt(framePath(frame));
  if (entry.status !== "ready") {
    loading(entry.status === "error" ? "Não foi possível carregar este quadro." : "Carregando quadro…");
    return;
  }
  loading();
  if (moving() && state.clock && drawScene(pen, frame.w, frame.h)) {
    $("#which").textContent = "Parallax · camadas em movimento";
    return;
  }
  if ($("#onion input").checked && repeat === 1) {
    for (const [by, tint] of [[-1, BEFORE], [1, AFTER]]) {
      const other = state.frames[frame.loop ? (state.index + by + state.frames.length) % state.frames.length : state.index + by];
      if (!other) continue;
      const image = readyImage(framePath(other));
      if (!image) continue;
      pen.globalAlpha = 0.4;
      pen.drawImage(shadow(image, 0, 0, frame.w, frame.h, tint), 0, 0);
      pen.globalAlpha = 1;
    }
  }
  const effects = $("#effects-toggle input").checked ? frame.effects || [] : [];
  const paintEffects = behind => {
    for (const effect of effects.filter(e => e.behind === behind)) {
      const image = readyImage(effect.image);
      if (image) pen.drawImage(image, effect.x, effect.y, effect.w, effect.h);
    }
  };
  paintEffects(true);
  for (let y = 0; y < repeat; y++) for (let x = 0; x < repeat; x++)
    pen.drawImage(entry.image, x * frame.w, y * frame.h);
  paintEffects(false);
  if ($("#boxes input").checked && repeat === 1) {
    for (const [box, colour] of [[frame.hurtbox, "#2f9bff"], [frame.hitbox, "#ff4b5d"]]) {
      if (!box) continue;
      pen.strokeStyle = colour;
      pen.strokeRect(box[0] + .5, box[1] + .5, box[2] - box[0] - 1, box[3] - box[1] - 1);
    }
  }
  if ($("#pivot-toggle input").checked && frame.pivot && repeat === 1) {
    const [x, y] = frame.pivot, size = Math.max(3, 8 / zoom);
    pen.strokeStyle = "#f9cc58";
    pen.lineWidth = Math.max(1, 1 / zoom);
    pen.beginPath();
    pen.moveTo(x - size, y); pen.lineTo(x + size, y);
    pen.moveTo(x, y - size); pen.lineTo(x, y + size); pen.stroke();
  }
  // Warm only the next two frames of this clip, not the entire asset.
  if (state.playing && state.frames.length > 1) for (let offset = 1; offset <= 2; offset++) {
    imageAt(framePath(state.frames[(state.index + offset) % state.frames.length]));
  }
}

function tick(now) {
  const visible = !$("#workshop").hidden && !$("#canvas").hidden && !$("#viewer").hidden;
  const delta = Math.min(now - (state.last || now), 100);
  state.last = now;
  if (visible && state.playing) {
    const rate = Number($("#speed").value);
    if (moving()) { state.clock += delta * rate; draw(); }
    if (state.frames.length > 1 && now >= state.due) {
      const next = state.due ? (state.index + 1) % state.frames.length : state.index;
      const frame = state.frames[next];
      const entry = imageAt(framePath(frame));
      if (entry.status !== "loading") {
        state.index = next;
        const rest = !frame.loop && next === state.frames.length - 1 ? 500 : 0;
        state.due = now + (frame.duration_ms + rest) / rate;
        draw();
      }
    }
  }
  requestAnimationFrame(tick);
}

function showSheet(on) {
  if (on && $("#toggle").hidden) on = false;
  $("#sheet").hidden = !on;
  $("#canvas").hidden = on;
  $("#toggle").textContent = on ? "Ver quadro" : "Ver folha";
  if (on && state.asset) {
    loading("Carregando folha…");
    const sheet = $("#sheet");
    sheet.onload = () => { if (!sheet.hidden) loading(); };
    sheet.onerror = () => { if (!sheet.hidden) loading("Folha indisponível para este asset."); };
    if (!sheet.getAttribute("src")) sheet.src = fileUrl(state.asset.asset_id, state.asset.name + ".png");
    else if (sheet.complete) loading(sheet.naturalWidth ? "" : "Folha indisponível para este asset.");
  } else { loading(); draw(); }
}

async function loadGallery() {
  state.assets = await api("/assets?limit=500&compact=true");
  state.selected = new Set([...state.selected].filter(id => state.assets.some(a => a.asset_id === id)));
  renderGallery();
}

function renderGallery() {
  const term = $("#gallery-search").value.trim().toLocaleLowerCase("pt-BR");
  const type = $("#gallery-type").value;
  const assets = state.assets.filter(a => (!type || (type === "character" ? isCharacter(a.task) : a.task === type))
    && (!term || a.name.replaceAll("_", " ").toLocaleLowerCase("pt-BR").includes(term)));
  $("#gallery-count").textContent = assets.length + "/" + state.assets.length;
  $("#gallery-empty").hidden = Boolean(assets.length);
  $("#gallery").replaceChildren(...assets.map(a => {
    const files = a.files || [];
    const first = a.thumbnail || files.find(f => f === "frames/cena.png") ||
      files.find(f => f.startsWith("frames/") && f.endsWith(".png")) ||
      files.find(f => f.startsWith("preview_")) || a.name + ".png";
    const title = a.name.replaceAll("_", " ");
    const button = el("button", { type: "button", title, "data-id": a.asset_id,
      "data-current": String(state.asset?.asset_id === a.asset_id) },
      el("img", { src: fileUrl(a.asset_id, first), loading: "lazy", alt: "" }),
      el("span", {}, title), el("small", {}, (TYPES[a.task] || name(a.task)) + (a.passed === false ? " · Revisar" : "")));
    if (state.picking) button.setAttribute("aria-pressed", String(state.selected.has(a.asset_id)));
    button.onclick = () => {
      if (state.busy) return;
      if (state.picking) pick(button);
      else {
        $("#error").hidden = true;
        show(a.asset_id).catch(errorOf);
      }
    };
    return button;
  }));
  $("#select").hidden = !state.assets.length;
  updateSelection();
}

const picked = () => [...state.selected];

function updateSelection() {
  const count = state.selected.size;
  $("#remove").disabled = state.busy || !count;
  $("#remove").textContent = count ? "Apagar " + count : "Apagar";
}

function pick(button, on = button.getAttribute("aria-pressed") !== "true") {
  button.setAttribute("aria-pressed", String(on));
  if (on) state.selected.add(button.dataset.id);
  else state.selected.delete(button.dataset.id);
  updateSelection();
}

function picking(on) {
  state.picking = on;
  state.selected.clear();
  $("#select").textContent = on ? "Cancelar" : "Selecionar";
  $("#select").setAttribute("aria-pressed", String(on));
  $("#all").hidden = $("#remove").hidden = !on;
  renderGallery();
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
      state.images = new Map();
      state.frames = [];
      $("#viewer").hidden = true;
      $("#empty").hidden = false;
    }
    await loadGallery();
  }
}

/** Varied enemies and a boss, with the character of the description in front when there is one. */
const makeCast = () => guarded(async () => {
  const form = $("#character"), genre = genreOf(form), hero = form.prompt.value.trim();
  const seed = form.seed.value === "" ? Date.now() % 4294967296 : Number(form.seed.value);
  const cast = await api(`/genres/${genre.name}/cast?size=${Number($("#cast-size").value) || 6}&seed=${seed}`);
  await runAll([...(hero ? [{ task: "fighter", prompt: hero, seed, genre: genre.name, role: "hero", backend: "kit" }] : []),
    ...cast.map((member) => member.request)]);
  if (state.made.length > 1) { // the page that is played gets everybody
    $("#arena").href = `/v1/assets/${state.made[0]}/play?${state.made.slice(1).map((id) => `com=${id}`).join("&")}`;
  }
});

$("#character").onsubmit = (event) => {
  event.preventDefault();
  const form = event.target;
  guarded(async () => {
    const genre = genreOf(form);
    const seed = form.seed.value === "" ? Date.now() % 4294967296 : Number(form.seed.value);
    const preview = event.submitter?.id === "quick-preview" && !$("#preview-mode").hidden;
    const backend = preview ? "procedural" : $("#backend").value;
    const jobs = !preview && genre && (form.extras.checked || !genre.animations.length)
      ? await api(`/genres/${genre.name}/requests?seed=${seed}`) : [];
    if (genre && !genre.animations.length) {
      await runAll(jobs.map(job => ({ ...job, style: form.style.value, backend })));
      return;
    }
    if (["anime", "kit"].includes($("#backend").value)) {
      if (!genre?.painted) throw new Error(`Este motor pinta personagens de: ${paintedGenres()}`);
      await runAll([{ task: "fighter", prompt: form.prompt.value.trim(), seed, talents: $("#talents").value.trim(),
        genre: genre.name, role: genre.name === "luta" ? "hero" : $("#role").value,
        ...bodyPicker.values() }, ...jobs.map(job => ({ ...job, style: "anime", backend: "auto" }))]);
      return;
    }
    const animations = [...form.querySelectorAll("[name=animation]:checked")].map((c) => c.value);
    if (!animations.length) throw new Error("Escolha pelo menos uma animação");
    const size = preview ? Math.min(Number(form.size.value), 64) : Number(form.size.value);
    const directions = genre?.view === form.view.value ? genre.directions : null;
    const first = directions?.[0] || ({ side: "E", isometric: "SE" })[form.view.value] || "S";
    if (preview) form.seed.value = String(seed);
    const prompt = form.prompt.value.trim();
    const slug = prompt.normalize("NFD").replace(/[^\w ]/g, "").toLowerCase().trim().replace(/\W+/g, "_");
    const id = `${slug.replace(/^_+/, "").slice(0, 40) || "personagem"}_${Date.now().toString(36)}`;
    const { character } = await api("/api/v1/characters", {
      prompt, id, width: size, height: size, view: form.view.value, style: form.style.value, seed,
      directions: preview ? [first] : form.eight.checked ? ["S", "SE", "E", "NE", "N", "NW", "W", "SW"] : directions,
      backend, genre: genre ? genre.name : null,
    });
    const others = [];
    const cast = !preview && genre && form.extras.checked
      ? [...(genre.foes || []).map((foe) => [foe, size]), ...(genre.boss ? [[genre.boss, Math.min(size * 2, 1024)]] : [])]
      : [];
    for (const [enemy, side] of cast) {
      const made = await api("/api/v1/characters", {
        prompt: enemy, id: `${id.slice(0, 40)}_${enemy.normalize("NFD").replace(/[^\w ]/g, "").replace(/\W+/g, "_")}`, width: side, height: side,
        view: form.view.value, style: form.style.value, seed, directions, backend,
      });
      others.push({ task: "character_animation", character_id: made.character.id, backend, view: form.view.value,
        animations: ["idle", "walk", "attack", "hurt", "death"] });
    }
    await runAll([{ task: "character_animation", character_id: character.id, backend, view: form.view.value,
      animations: preview ? animations.slice(0, 1) : animations, profile: preview ? "fast" : "balanced" },
      ...others, ...jobs.map((job) => ({ ...job, style: form.style.value, backend }))]);
  });
};

$("#item").onsubmit = (event) => {
  event.preventDefault();
  const form = event.target;
  guarded(() => runAll([{
    task: form.task.value, prompt: form.prompt.value, width: Number(form.width.value),
    height: Number(form.height.value), seed: Number(form.seed.value), style: form.style.value,
    ...(form.task.value === "object" ? { view: form.view.value,
      directions: form.directions.value === "8" ? ["S","SE","E","NE","N","NW","W","SW"]
        : form.directions.value === "4" ? ["S","E","N","W"] : null } : {}),
  }]));
};

const ITEMS = { // size in pixel art, size in the other styles, examples
  object: [[64, 64], [256, 256], ["baú de madeira", "carro azul", "nave verde", "plataforma de grama", "peitoral dourado", "ícone de poção roxa"]],
  vfx: [[64, 64], [256, 256], ["explosão", "bola de fogo", "portal roxo", "espinhos de gelo", "raio"]],
  ui: [[64, 28], [192, 84], ["botão azul jogar", "barra de vida", "barra de mana", "painel", "caixa de diálogo", "ícone de elmo azul"]],
  background: [[320, 180], [960, 540], ["floresta ao entardecer", "cidade à noite com chuva e carro azul", "caverna com baú", "castelo com barril", "templo japonês com pétalas", "vulcão", "vila à noite", "fundo do mar com baú"]],
};
function applyItem() {
  const form = $("#item");
  $("#object-view").hidden = form.task.value !== "object";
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
  guarded(() => runAll([{
    task: "tileset", width: size, height: size, seed, style: form.style.value, view: form.view.value, prompt: `${name(material)} sobre ${name(base)}`,
    tileset: {
      name: `${material}_${base}`, material, base, layout: form.layout.value, tile_size: size, seed,
    },
  }]));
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
  if (state.clips.has(clip)) $("#clip").value = clip;
  selectClip();
  seek(index);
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
    applyBackend();
  };
});
$("#import input").onchange = (event) => guarded(async () => {
  if (!event.target.files[0]) return;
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
$("#remove").onclick = () => guarded(() => remove(picked()));
$("#undo button").onclick = () => guarded(async () => {
  for (const id of [...state.gone].reverse()) await api(`/assets/${id}/restore`, undefined, "POST");
  $("#undo").hidden = true;
  await loadGallery();
});
$("#boxes input").onchange = draw;
$("#clip").onchange = () => { showSheet(false); selectClip(); };
function playing(on) {
  state.playing = on;
  state.due = 0;
  $("#play").textContent = on ? "Pausar" : "Tocar";
}
for (const [id, by] of [["back", -1], ["forth", 1]]) {
  $(`#${id}`).onclick = () => {
    seek((state.index + by + state.frames.length) % state.frames.length);
  };
}
$("#onion input").onchange = draw;
$("#play").onclick = () => playing(!state.playing);
$("#toggle").onclick = () => showSheet($("#sheet").hidden);
$("#backdrop").onchange = () => { $("#screen").dataset.backdrop = $("#backdrop").value; };
$("#zoom").onchange = draw;
$("#speed").onchange = () => { state.due = 0; };
$("#pivot-toggle input").onchange = draw;
$("#effects-toggle input").onchange = draw;
$("#repeat-toggle input").onchange = () => showSheet(false);
$("#scrubber").oninput = event => seek(Number(event.target.value));
function filterGallery() {
  state.selected.clear();
  renderGallery();
}
$("#gallery-search").oninput = $("#gallery-type").onchange = filterGallery;
$("#refresh-gallery").onclick = () => loadGallery().catch(errorOf);
$("#empty-library").onclick = () => $("#library-heading").scrollIntoView({ block: "start" });
$("#canvas").onkeydown = event => {
  if (event.key === " " && !$("#play").hidden) playing(!state.playing);
  else if (event.key === "ArrowLeft" && state.frames.length > 1) seek(state.index - 1);
  else if (event.key === "ArrowRight" && state.frames.length > 1) seek(state.index + 1);
  else return;
  event.preventDefault();
};
window.addEventListener("resize", draw);

(async () => {
  try {
    const caps = await api("/capabilities");
    state.capabilities = caps;
    $("#genre-count").textContent = caps.genres.length + " gêneros";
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
    $("#character").genre.onchange = () => {
      applyGenre();
      // The painted characters are the best that this computer can make, so their games begin with them.
      const engine = $("#backend");
      if (genreOf($("#character"))?.painted && engine.value === "auto" && [...engine.options].some((o) => o.value === "kit")) {
        engine.value = "kit";
        applyBackend();
      }
    };
    applyGenre();
    const ready = caps.backends.filter((b) => b.ready && b.name !== "mock");
    $("#backend").replaceChildren(
      new Option("Automático", "auto"),
      ...ready.map((b) => new Option(b.neural ? `${b.name} (neural)` : b.name === "kit" ? "Personagem anime pronto" : "Desenho por código", b.name)));
    bodyPicker = physiquePicker(caps);
    $("#body").replaceChildren(
      el("label", {}, "Papel no jogo", el("select", { id: "role" }, new Option("Herói", "hero"),
        new Option("Inimigo comum", "enemy"), new Option("Chefe", "boss"))),
      el("label", {}, "Poderes, estilo de luta e golpes", el("textarea", { id: "talents", rows: 3, maxLength: 4000,
        placeholder: "Estilo de luta: muay thai. Poderes: fogo. Golpes: Bola de Fogo, Joelhada do Tigre" })),
      ...bodyPicker.fields,
      el("div.row", { id: "cast" }, el("label", {}, "Quantos personagens no elenco",
        el("input", { id: "cast-size", type: "number", min: 1, max: 24, value: 6 })),
        el("button", { id: "make-cast", type: "button", onclick: makeCast }, "Criar elenco variado com chefe")));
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
