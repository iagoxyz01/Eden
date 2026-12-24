"use strict";
const FIRST = ["fight_idle", "fight_forward", "heavy_punch"]; // made without asking
const ROOM = 40e6; // pixels of sheets to keep open; the others wait as PNG, so that an old phone has memory
const SHELF = 24; // characters in the gallery

const clips = new Map(); // move -> {notes, frames, box, sheet, png, small}
let character = "", moves = [], current = "", wanted = "", waiting = [], working = null, ready = false, job = 0, everything = false;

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
  $("load").hidden = true;
  $("make").disabled = true;
  $("engine").textContent = text;
}

function pump() {
  if (ready && !working && waiting.length) {
    const move = waiting.shift();
    working = { id: ++job, move, prompt: character };
    worker.postMessage({ id: job, prompt: character, moves: [move] });
    busy("Desenhando");
  } else if (!working) {
    everything = false;
    busy("");
  }
  mark();
}

function busy(text) {
  $("busy").hidden = !text;
  if (!text) return;
  const left = waiting.length ? `. Na fila: ${waiting.length}` : "";
  $("busy").textContent = `${label(working.move)}: ${text.toLowerCase()}${left}`;
}

function refused(text, { move }) {
  if (!clips.size) { // nothing of this character can be drawn
    waiting = [];
    $("title").textContent = `Não deu para criar: ${text}`;
  }
  said([`${label(move)}: ${text}`]);
}

function arrived({ notes, pixels, seconds }, { move }) {
  const [width, height] = notes.size;
  const sheet = make("canvas", { width, height });
  sheet.getContext("2d").putImageData(new ImageData(pixels, width, height), 0, 0);
  const clip = keep(move, notes, sheet);
  if (moves.length !== notes.moves.length) list(notes.moves);
  said(notes.said);
  $("engine").textContent = `Gerador pronto. Último golpe em ${Math.round(seconds)} s`;
  if (move === FIRST[0]) shelve(clip);
  if (move === wanted || (move === FIRST[0] && !wanted)) show(move);
}

const said = (all) => {
  const lines = all.map((line) => { // the page has no other generator to recommend
    const [, body, more = ""] = /^Lutador que vem pronto \(([^)]+)\)[^.]*\.(?: (Cabeça: [^.]+\.))?/.exec(line) || [];
    return body ? `Corpo: ${body}. ${more}`.trim() : line;
  });
  $("said").replaceChildren(...lines.map((textContent) => make("li", { textContent })));
  $("read").hidden = !lines.length;
};

function keep(move, notes, sheet) {
  const box = [0, 0, 0, 0]; // how far the fighter reaches around its feet
  for (const f of notes.frames) {
    box[0] = Math.min(box[0], -f.pivot[0]); box[1] = Math.min(box[1], -f.pivot[1]);
    box[2] = Math.max(box[2], f.w - f.pivot[0]); box[3] = Math.max(box[3], f.h - f.pivot[1]);
  }
  const clip = { notes, sheet, frames: notes.frames, box };
  const best = Math.max(0, clip.frames.findIndex((f) => f.phase === "active")); // the frame that says it all
  clip.small = Stage.small(clip, best, 76, 88);
  clips.set(move, clip);
  tidy();
  return clip;
}

const png = (sheet) => new Promise((done) => sheet.toBlob(done, "image/png"));

/** Closes the oldest sheets that are not on stage. */
async function tidy() {
  let held = [...clips.values()].reduce((sum, { sheet }) => sum + (sheet ? sheet.width * sheet.height : 0), 0);
  for (const [move, clip] of clips) {
    if (held <= ROOM) break;
    if (!clip.sheet || clip.closing || move === current) continue;
    held -= clip.sheet.width * clip.sheet.height;
    clip.closing = true;
    clip.png ||= await png(clip.sheet);
    clip.closing = false;
    if (move === current || !clip.png) continue;
    clip.sheet.width = 0;
    clip.sheet = null;
  }
}

async function opened(clip) {
  if (clip.sheet) return;
  const image = await createImageBitmap(clip.png);
  const sheet = make("canvas", { width: image.width, height: image.height });
  sheet.getContext("2d").drawImage(image, 0, 0);
  clip.sheet = sheet;
}

// --- characters and moves -------------------------------------------------------------------
function create(prompt) {
  character = prompt;
  clips.clear();
  moves = [];
  waiting = [...FIRST];
  everything = false;
  wanted = current = "";
  $("moves").replaceChildren();
  $("empty").hidden = false;
  said([]);
  Stage.clear();
  $("title").textContent = prompt;
  view("studio");
  pump();
}

function ask(move) {
  wanted = move;
  if (clips.has(move)) show(move);
  else {
    if (working?.move !== move) waiting = [move, ...waiting.filter((m) => m !== move)];
    pump();
    if (working) busy("Desenhando");
  }
  view("studio");
}

const label = (move) => moves.find((m) => m.name === move)?.label
  || { fight_idle: "Guarda", fight_forward: "Avançar em guarda", heavy_punch: "Soco forte" }[move] || move;

async function show(move) {
  const clip = clips.get(move);
  current = move;
  await opened(clip);
  if (current !== move || clips.get(move) !== clip) return;
  Stage.show(label(move), clip);
  mark();
}

function list(found) {
  moves = found;
  $("empty").hidden = true;
  const groups = new Map();
  for (const move of moves) {
    const group = move.group.replace(/^Luta: /, "");
    groups.set(group, [...(groups.get(group) || []), move]);
  }
  const own = (name) => /personagem|próprios|arma/.test(name); // what makes this fighter special comes first
  const sorted = [...groups].sort(([a], [b]) => own(b) - own(a));
  $("moves").replaceChildren(...sorted.map(([group, those], i) => {
    const box = make("details", { open: own(group) || i < 2 || those.some((m) => FIRST.includes(m.name)) });
    box.append(make("summary", { textContent: `${group[0].toUpperCase()}${group.slice(1)} (${those.length})` }),
      make("div", {}, ...those.map((move) => {
        const button = make("button", { onclick: () => ask(move.name) }, make("canvas", { width: 76, height: 88 }), move.label);
        button.dataset.move = move.name;
        return button;
      })));
    return box;
  }));
  search();
}

function mark() {
  for (const button of document.querySelectorAll("#moves button")) {
    const { move } = button.dataset, clip = clips.get(move);
    button.dataset.state = clip ? "ready" : waiting.includes(move) || working?.move === move ? "waiting" : "";
    button.setAttribute("aria-current", move === current);
    if (clip && button.firstChild !== clip.small) button.firstChild.replaceWith(clip.small);
  }
  $("count").textContent = moves.length ? `${clips.size} de ${moves.length}` : "";
  $("every").disabled = !moves.length || clips.size === moves.length;
  $("every").textContent = everything ? "Parar" : "Gerar todos";
}

$("every").onclick = () => {
  everything = !everything;
  waiting = everything ? moves.map((m) => m.name).filter((m) => !clips.has(m) && working?.move !== m) : [];
  pump();
};

const plain = (text) => text.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "");
function search() {
  const words = plain($("find").value.trim());
  for (const box of $("moves").children) {
    let any = false;
    for (const button of box.lastChild.children) any = !(button.hidden = !plain(button.textContent).includes(words)) || any;
    box.hidden = !any;
    if (words && any) box.open = true;
  }
}
$("find").oninput = search;

// --- the gallery ----------------------------------------------------------------------------
let shelf = note("eden.gallery", []);

function shelve(clip) {
  shelf = [{ prompt: character, picture: Stage.small(clip, 0, 168, 196).toDataURL("image/webp", 0.8) },
    ...shelf.filter((one) => one.prompt !== character)].slice(0, SHELF);
  while (!keepNote("eden.gallery", shelf) && shelf.length > 1) shelf.pop(); // no room left
  gallery();
}

function gallery() {
  $("none").hidden = shelf.length > 0;
  $("made").replaceChildren(...shelf.map((one) => {
    const open = make("button", { className: "open", onclick: () => ready && create(one.prompt) }, make("img", { src: one.picture, alt: "" }), one.prompt);
    const gone = make("button", { className: "gone", title: "Tirar da galeria", innerHTML: '<svg viewBox="0 0 24 24"><path d="M5 5l14 14M19 5 5 19"/></svg>' });
    gone.setAttribute("aria-label", `Tirar da galeria: ${one.prompt}`);
    gone.onclick = () => { shelf = shelf.filter((x) => x !== one); keepNote("eden.gallery", shelf); gallery(); };
    return make("div", { className: "one" }, open, gone);
  }));
}

$("make").onclick = () => {
  const prompt = Forge.prompt();
  if (prompt) create(prompt); else $("prompt").focus();
};

// --- one bench at a time, on a phone ----------------------------------------------------------
function view(name) {
  document.body.dataset.view = name;
  for (const button of $("views").children) button.setAttribute("aria-current", button.dataset.to === name);
}
for (const button of $("views").children) button.onclick = () => view(button.dataset.to);

// --- downloads, where the page may offer them -------------------------------------------------
async function offer() {
  const downloads = await window.claude?.use?.("downloads");
  if (!downloads) return;
  $("save").hidden = false;
  const give = (id, name, data) => ($(id).onclick = async () => {
    if (!clips.size) return;
    $("saved").textContent = "Preparando";
    try {
      await downloads.save({ filename: name(), data: await data() });
      $("saved").textContent = "Arquivo entregue";
    } catch (error) {
      $("saved").textContent = error.code === "declined" ? "" : "Não deu para baixar aqui. Tente abrir a página no navegador.";
    }
  });
  const sheet = async (clip) => clip.png || png(clip.sheet);
  const data = (move, clip) => JSON.stringify({ ...clip.notes, image: `${move}.png` }, null, 1);
  give("png", () => `${current}.png`, () => sheet(clips.get(current)));
  give("json", () => `${current}.json`, () => data(current, clips.get(current)));
  give("all", () => "personagem.zip", async () => {
    const files = [];
    for (const [move, clip] of clips) {
      files.push({ path: `${move}.png`, bytes: new Uint8Array(await (await sheet(clip)).arrayBuffer()) },
        { path: `${move}.json`, bytes: new TextEncoder().encode(data(move, clip)) });
    }
    return zip(files);
  });
}

// --- something to look at while the generator loads ---------------------------------------------
async function example() {
  const notes = await (await fetch("data/exemplo.json")).json();
  const image = new Image();
  image.src = "data/exemplo.webp";
  await image.decode();
  if (character) return;
  keep(FIRST[0], notes, image);
  await show(FIRST[0]);
  $("title").textContent = "Exemplo feito pela IA";
  $("facts").textContent = notes.prompt;
}

view("studio");
gallery();
mark();
fetch("data/opcoes.json").then((answer) => answer.json()).then(Forge.load)
  .then(example).catch(() => {});
offer().catch(() => {});
