"use strict";
const $ = (id) => document.getElementById(id);
const IDEAS = [
  "Samurai de armadura vermelha com katana e poder de fogo",
  "Corpo de leão, um braço de gorila e o outro de crocodilo",
  "Ninja mulher de capa azul com poder de gelo",
  "Gigante barbudo de colete marrom com martelo de guerra",
  "Velho mestre baixinho de kimono branco e bastão",
  "Lutador de sumô de short azul com poder de raio",
  "Cavaleiro de armadura prateada com espada e capa vermelha",
  "Crocodilo de calça verde com lança",
];
const FIRST = ["fight_idle", "fight_forward", "heavy_punch"]; // made without asking
const ROOM = 40e6; // pixels of finished sheets to keep, so that an old phone does not run out of memory
const MOON = "#741824";

const clips = new Map(); // move -> {notes, sheet, frames, seconds, box}
let character = "", moves = [], current = "", index = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let waiting = [], working = null, ready = false, broken = false, since = 0, job = 0;

// --- the worker -----------------------------------------------------------------------------
const worker = new Worker("worker.js");
worker.onerror = () => fail("O gerador não abriu neste navegador. Atualize o navegador ou tente no Chrome.");
worker.onmessage = ({ data }) => {
  if (data.kind === "progress") {
    if (working) busy(data.text);
    else { $("engine").textContent = data.text; $("load").value = data.share; }
  } else if (data.kind === "ready") {
    ready = true;
    $("load").hidden = true;
    $("engine").textContent = "Gerador pronto";
    $("make").disabled = false;
    pump();
  } else if (data.kind === "broken") {
    fail(`O gerador não abriu: ${data.text}`);
  } else if (working && data.id === working.id) {
    const done = working;
    working = null;
    if (done.prompt === character) data.kind === "made" ? arrived(data, done) : refused(data.text, done);
    pump();
  }
};

function fail(text) {
  broken = true;
  $("load").hidden = true;
  $("engine").textContent = text;
}

function pump() {
  if (!ready || working || !waiting.length) return void (working || busy(""));
  const move = waiting.shift();
  working = { id: ++job, move, prompt: character };
  busy("Desenhando");
  worker.postMessage({ id: job, prompt: character, moves: [move] });
  mark();
}

function busy(text) {
  $("busy").hidden = !text;
  const name = working && label(working.move);
  $("busy").textContent = text && name ? `${name}: ${text.toLowerCase()}` : text;
}

function refused(text, done) {
  if (!clips.size) { // nothing of this character can be drawn
    waiting = [];
    $("caption").textContent = `Não deu para criar: ${text}`;
  }
  $("said").replaceChildren(item(`${label(done.move)}: ${text}`));
  $("read").hidden = false;
  mark();
}

function arrived({ notes, pixels, seconds }, { move }) {
  const [width, height] = notes.size;
  const sheet = Object.assign(document.createElement("canvas"), { width, height });
  sheet.getContext("2d").putImageData(new ImageData(pixels, width, height), 0, 0);
  keep(move, notes, sheet, seconds);
  if (moves.length !== notes.moves.length) list(notes.moves);
  $("said").replaceChildren(...notes.said.map(item));
  $("read").hidden = !notes.said.length;
  $("engine").textContent = `Último golpe: ${Math.round(seconds)} s`;
  if (move === FIRST[0] || move === wanted) show(move);
  mark();
}

function keep(move, notes, sheet, seconds = 0) {
  const box = [0, 0, 0, 0]; // how far the fighter reaches around its feet
  for (const f of notes.frames) {
    box[0] = Math.min(box[0], -f.pivot[0]); box[1] = Math.min(box[1], -f.pivot[1]);
    box[2] = Math.max(box[2], f.w - f.pivot[0]); box[3] = Math.max(box[3], f.h - f.pivot[1]);
  }
  clips.set(move, { notes, sheet, frames: notes.frames, seconds, box });
  let held = [...clips.values()].reduce((sum, c) => sum + c.sheet.width * c.sheet.height, 0);
  for (const [old, clip] of clips) {
    if (held <= ROOM) break;
    if (old === move || old === current || old === FIRST[0]) continue;
    held -= clip.sheet.width * clip.sheet.height;
    clip.sheet.width = 0;
    clips.delete(old);
  }
}

// --- characters and moves -------------------------------------------------------------------
let wanted = "";

function create(prompt) {
  character = prompt;
  clips.clear();
  moves = [];
  waiting = [...FIRST];
  wanted = current = "";
  $("moves").replaceChildren();
  $("frames").replaceChildren();
  $("read").hidden = true;
  $("caption").textContent = prompt;
  $("view").classList.add("empty");
  save();
  pump();
  $("view").scrollIntoView({ behavior: "smooth", block: "start" });
}

function ask(move) {
  wanted = move;
  if (clips.has(move)) return show(move);
  if (working?.move !== move) waiting = [move, ...waiting.filter((m) => m !== move)];
  pump();
  mark();
}

const label = (move) => moves.find((m) => m.name === move)?.label
  || { fight_idle: "Guarda", fight_forward: "Avançar em guarda", heavy_punch: "Soco forte" }[move] || move;

function list(found) {
  moves = found;
  const groups = new Map();
  for (const move of moves) {
    const group = move.group.replace(/^Luta: /, "");
    groups.set(group, [...(groups.get(group) || []), move]);
  }
  const own = (name) => /personagem|próprios|arma/.test(name); // what makes this fighter special comes first
  const sorted = [...groups].sort(([a], [b]) => own(b) - own(a));
  $("moves").replaceChildren(...sorted.map(([group, those], i) => {
    const box = document.createElement("details");
    box.open = own(group) || i < 2;
    const title = document.createElement("summary");
    title.textContent = `${group[0].toUpperCase()}${group.slice(1)} (${those.length})`;
    const grid = document.createElement("div");
    grid.append(...those.map((move) => {
      const button = document.createElement("button");
      button.textContent = move.label;
      button.dataset.move = move.name;
      button.onclick = () => ask(move.name);
      return button;
    }));
    box.append(title, grid);
    return box;
  }));
}

function mark() {
  for (const button of document.querySelectorAll("#moves button")) {
    const move = button.dataset.move;
    button.dataset.state = clips.has(move) ? "ready" : waiting.includes(move) || working?.move === move ? "waiting" : "";
    button.setAttribute("aria-current", move === current);
  }
}

function item(text) {
  const line = document.createElement("li");
  line.textContent = text;
  return line;
}

function show(move) {
  current = move;
  index = since = 0;
  $("view").classList.remove("empty");
  const clip = clips.get(move);
  const long = clip.frames.reduce((sum, f) => sum + f.ms, 0) / 1000;
  $("caption").textContent = `${label(move)}, ${clip.frames.length} quadros, ${long.toFixed(1).replace(".", ",")} s`;
  $("frames").replaceChildren(...clip.frames.map((frame, i) => {
    const button = document.createElement("button");
    button.setAttribute("aria-label", `Quadro ${i + 1}`);
    if (frame.phase) button.dataset.phase = frame.phase;
    const small = Object.assign(document.createElement("canvas"), { width: 168, height: 200 });
    const zoom = Math.min(160 / frame.w, 192 / frame.h);
    const pen = small.getContext("2d");
    pen.imageSmoothingQuality = "high";
    pen.drawImage(clip.sheet, frame.x, frame.y, frame.w, frame.h,
      84 - frame.w * zoom / 2, 196 - frame.h * zoom, frame.w * zoom, frame.h * zoom);
    button.append(small);
    button.onclick = () => { play(false); step(i - index); };
    return button;
  }));
  mark();
  step(0);
}

// --- the stage ------------------------------------------------------------------------------
const stage = $("stage"), pen = stage.getContext("2d");
let onion = false, boxes = false, plain = false, last = 0;

function step(by) {
  const clip = clips.get(current);
  if (!clip) return;
  index = (index + by + clip.frames.length) % clip.frames.length;
  since = 0;
  [...$("frames").children].forEach((b, i) => b.setAttribute("aria-current", !playing && i === index));
  draw();
}

function scene(w, h, floor) {
  if (plain) {
    pen.fillStyle = "#e9e4dc";
    pen.fillRect(0, 0, w, h);
    pen.fillStyle = "#cfc7bb";
    pen.fillRect(0, floor, w, h - floor);
    return;
  }
  pen.fillStyle = "#1a1016";
  pen.fillRect(0, 0, w, h);
  const r = Math.min(w * 0.46, h * 0.46);
  pen.fillStyle = MOON;
  pen.beginPath();
  pen.arc(w / 2, floor - r * 0.86, r, 0, 7);
  pen.fill();
  pen.fillStyle = "#0c0b0d";
  const wide = Math.max(w / 7, 54); // a row of pointed arches, open in the middle
  for (let side = -1; side < 2; side += 2) {
    for (let x = r * 1.03; x < w; x += wide * 1.25) {
      const left = w / 2 + side * x - (side < 0 ? wide : 0), top = floor - h * 0.62;
      pen.fillRect(left, top, wide, floor - top);
      pen.beginPath();
      pen.moveTo(left, top + 1);
      pen.quadraticCurveTo(left + wide * 0.1, top - wide * 0.7, left + wide / 2, top - wide * 1.3);
      pen.quadraticCurveTo(left + wide * 0.9, top - wide * 0.7, left + wide, top + 1);
      pen.fill();
    }
  }
  pen.fillStyle = "#241a21";
  pen.fillRect(0, floor, w, h - floor);
  pen.fillStyle = "#4d222b";
  pen.fillRect(0, floor, w, 2);
}

function draw() {
  const dpr = Math.min(devicePixelRatio || 1, 2), w = stage.clientWidth, h = stage.clientHeight;
  if (stage.width !== Math.round(w * dpr) || stage.height !== Math.round(h * dpr)) {
    stage.width = Math.round(w * dpr);
    stage.height = Math.round(h * dpr);
  }
  pen.setTransform(dpr, 0, 0, dpr, 0, 0);
  pen.imageSmoothingQuality = "high";
  const floor = h * 0.88;
  scene(w, h, floor);
  const clip = clips.get(current);
  if (!clip) return;
  const [left, top, right, low] = clip.box;
  const zoom = Math.min(h * 0.62 / clip.notes.body, (w - 16) / (right - left), (floor - 40) / -top);
  // The feet stay in the middle, unless a long weapon would leave the screen.
  const x = Math.min(Math.max(w / 2 - 14 * zoom, 8 - left * zoom), w - 8 - right * zoom);
  const y = floor + Math.min(12, h - floor - low * zoom - 2);
  const at = (i, alpha) => {
    const f = clip.frames[(i + clip.frames.length) % clip.frames.length];
    pen.globalAlpha = alpha;
    pen.drawImage(clip.sheet, f.x, f.y, f.w, f.h, x - f.pivot[0] * zoom, y - f.pivot[1] * zoom, f.w * zoom, f.h * zoom);
    pen.globalAlpha = 1;
    return f;
  };
  pen.fillStyle = "#0006";
  pen.beginPath();
  pen.ellipse(x, y, clip.notes.body * zoom * 0.3, 7, 0, 0, 7);
  pen.fill();
  if (onion) { at(index - 1, 0.3); at(index + 1, 0.2); }
  const frame = at(index, 1);
  if (boxes) {
    for (const [box, colour] of [[frame.hurtbox, "#58b4ff"], [frame.hitbox, "#ffd23f"]]) {
      if (!box) continue;
      pen.strokeStyle = colour;
      pen.lineWidth = 2;
      pen.strokeRect(x + (box[0] - frame.pivot[0]) * zoom, y + (box[1] - frame.pivot[1]) * zoom,
        (box[2] - box[0]) * zoom, (box[3] - box[1]) * zoom);
    }
  }
}

function tick(now) {
  const clip = clips.get(current);
  if (clip && playing) {
    since += Math.min(now - last, 100) * Number($("speed").value);
    const end = index === clip.frames.length - 1 && !clip.frames[index].loop;
    const hold = clip.frames[index].ms + (end ? 450 : 0); // a blow rests before it starts again
    if (since >= hold) {
      const rest = since - hold;
      step(1);
      since = Math.min(rest, 60);
    }
  }
  last = now;
  requestAnimationFrame(tick);
}

function play(on) {
  playing = on;
  $("play").setAttribute("aria-label", on ? "Pausar" : "Tocar");
  $("play").querySelector("path").setAttribute("d", on ? "M7 5v14M17 5v14" : "M7 5l12 7-12 7z");
  step(0);
}

$("play").onclick = () => play(!playing);
$("back").onclick = () => { play(false); step(-1); };
$("next").onclick = () => { play(false); step(1); };
const flip = (id, set) => ($(id).onclick = () => {
  const on = $(id).getAttribute("aria-pressed") !== "true";
  $(id).setAttribute("aria-pressed", on);
  set(on);
  draw();
});
flip("onion", (on) => (onion = on));
flip("boxes", (on) => (boxes = on));
flip("plain", (on) => { plain = on; $("view").classList.toggle("light", on); });

// --- the form -------------------------------------------------------------------------------
function save() {
  try { localStorage.setItem("eden.prompt", $("prompt").value); } catch { /* private mode */ }
}
$("prompt").oninput = save;
$("make").onclick = () => {
  const prompt = $("prompt").value.trim();
  if (prompt && !broken) { $("prompt").blur(); create(prompt); } else $("prompt").focus();
};
$("ideas").append(...IDEAS.map((text) => {
  const button = document.createElement("button");
  button.textContent = text;
  button.onclick = () => { $("prompt").value = text; save(); };
  return button;
}));

// --- downloads, where the page may offer them -------------------------------------------------
async function offer() {
  const downloads = await window.claude?.use?.("downloads");
  if (!downloads) return;
  $("save").hidden = false;
  const give = (id, ending, data) => ($(id).onclick = async () => {
    const clip = clips.get(current);
    if (!clip) return;
    try { await downloads.save({ filename: `${current}.${ending}`, data: await data(clip) }); } catch { /* declined */ }
  });
  give("png", "png", (clip) => new Promise((done) => clip.sheet.toBlob(done, "image/png")));
  give("json", "json", (clip) => new Blob([JSON.stringify({ ...clip.notes, image: `${current}.png` }, null, 1)], { type: "application/json" }));
}

// --- something to look at while the generator loads ---------------------------------------------
async function example() {
  const notes = await (await fetch("data/exemplo.json")).json();
  const image = new Image();
  image.src = "data/exemplo.webp";
  await image.decode();
  if (character) return;
  keep("fight_idle", notes, image);
  show("fight_idle");
  $("caption").textContent = `Exemplo feito pela IA: ${notes.prompt}`;
}

try { $("prompt").value = localStorage.getItem("eden.prompt") || ""; } catch { /* private mode */ }
$("prompt").value ||= IDEAS[0];
new ResizeObserver(draw).observe(stage);
play(playing);
example().catch(() => {});
offer().catch(() => {});
requestAnimationFrame(tick);
