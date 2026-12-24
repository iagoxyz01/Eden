"use strict";
// The stage and its timeline. A clip is {notes, frames, sheet, box}; app.js makes them.
const $ = (id) => document.getElementById(id);
const make = (tag, more = {}, ...inside) => {
  const it = Object.assign(document.createElement(tag), more);
  it.append(...inside);
  return it;
};
const PHASES = { startup: "Preparo", active: "Ativo", recovery: "Recuperação" };
const FLAT = { claro: ["#e9e4dc", "#cfc7bb"], neutro: ["#3a363d", "#29262c"] };
const LINE = 0.8; // where characters stand in a painted place, as a share of its height

const Stage = (() => {
  const stage = $("stage"), pen = stage.getContext("2d");
  let clip = null, index = 0, since = 0, last = 0, long = 1;
  let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  let onion = false, boxes = false, turned = false, near = 1, pan = [0, 0], place = null, flat = "neutro";

  function step(by) {
    if (!clip) return;
    index = (index + by + clip.frames.length) % clip.frames.length;
    since = 0;
    [...$("frames").children].forEach((b, i) => b.setAttribute("aria-current", i === index));
    if (!playing) $("frames").children[index]?.scrollIntoView({ block: "nearest", inline: "nearest" });
    draw();
  }

  function scene(w, h, floor) {
    if (!place) {
      [pen.fillStyle] = FLAT[flat];
      pen.fillRect(0, 0, w, h);
      pen.fillStyle = FLAT[flat][1];
      pen.fillRect(0, floor, w, h - floor);
      return;
    }
    const { width, height } = place;
    const zoom = Math.max(w / width, floor / (LINE * height), (h - floor) / ((1 - LINE) * height));
    pen.drawImage(place, (w - width * zoom) / 2, floor - LINE * height * zoom, width * zoom, height * zoom);
    const shade = pen.createRadialGradient(w / 2, h * 0.55, h * 0.3, w / 2, h * 0.55, Math.max(w, h) * 0.75);
    shade.addColorStop(0, "#0c0b0d33");
    shade.addColorStop(1, "#0c0b0dcc");
    pen.fillStyle = shade;
    pen.fillRect(0, 0, w, h);
  }

  function draw() {
    const dpr = Math.min(devicePixelRatio || 1, 2), w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return; // another part of the page is open
    if (stage.width !== Math.round(w * dpr) || stage.height !== Math.round(h * dpr)) {
      stage.width = Math.round(w * dpr);
      stage.height = Math.round(h * dpr);
    }
    pen.setTransform(dpr, 0, 0, dpr, 0, 0);
    pen.imageSmoothingQuality = "high";
    const floor = h * 0.86;
    pen.save();
    if (near > 1) { // closer to the middle of the body, and wherever a hand drags it
      pen.translate(w / 2 + pan[0], h / 2 + pan[1]);
      pen.scale(near, near);
      pen.translate(-w / 2, -h * 0.6);
    }
    scene(w, h, floor);
    if (clip) fighter(w, h, floor);
    pen.restore();
    const at = clip ? clip.frames.slice(0, index).reduce((sum, f) => sum + f.ms, 0) + Math.min(since, clip.frames[index].ms) : 0;
    $("head").style.left = `${100 * at / long}%`;
  }

  function fighter(w, h, floor) {
    const [left, top, right, low] = clip.box;
    const zoom = Math.min(h * 0.64 / clip.notes.body, (w - 16) / (right - left), (floor - 30) / -top);
    // The feet stay in the middle, unless a long weapon would leave the screen.
    const x = Math.min(Math.max(w / 2 - 14 * zoom, 8 - left * zoom), w - 8 - right * zoom);
    const y = floor + Math.min(h * 0.04, h - floor - low * zoom - 2);
    pen.save();
    if (turned) { pen.translate(w, 0); pen.scale(-1, 1); }
    pen.fillStyle = "#0007";
    pen.beginPath();
    pen.ellipse(x, y, clip.notes.body * zoom * 0.3, h * 0.014, 0, 0, 7);
    pen.fill();
    const at = (i, alpha) => {
      const f = clip.frames[(i + clip.frames.length) % clip.frames.length];
      pen.globalAlpha = alpha;
      pen.drawImage(clip.sheet, f.x, f.y, f.w, f.h, x - f.pivot[0] * zoom, y - f.pivot[1] * zoom, f.w * zoom, f.h * zoom);
      pen.globalAlpha = 1;
      return f;
    };
    if (onion) { at(index - 1, 0.35); at(index + 1, 0.22); }
    const frame = at(index, 1);
    if (boxes) {
      for (const [box, colour] of [[frame.hurtbox, "#58b4ff"], [frame.hitbox, "#ffd23f"]]) {
        if (!box) continue;
        const spot = [x + (box[0] - frame.pivot[0]) * zoom, y + (box[1] - frame.pivot[1]) * zoom, (box[2] - box[0]) * zoom, (box[3] - box[1]) * zoom];
        pen.fillStyle = `${colour}30`;
        pen.fillRect(...spot);
        pen.strokeStyle = colour;
        pen.lineWidth = 2 / near;
        pen.strokeRect(...spot);
      }
    }
    pen.restore();
  }

  function tick(now) {
    if (clip && playing) {
      since += Math.min(now - last, 100) * Number($("speed").value);
      const end = index === clip.frames.length - 1 && !clip.frames[index].loop;
      const hold = clip.frames[index].ms + (end ? 450 : 0); // a blow rests before it starts again
      if (since >= hold) {
        const rest = since - hold;
        step(1);
        since = Math.min(rest, 60);
      } else draw();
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

  /** One frame of a clip, whole, on a small canvas. */
  function small(from, i, width, height) {
    const f = from.frames[i], canvas = make("canvas", { width, height }), pen = canvas.getContext("2d");
    const zoom = Math.min(width * 0.94 / f.w, height * 0.94 / f.h);
    pen.imageSmoothingQuality = "high";
    pen.drawImage(from.sheet, f.x, f.y, f.w, f.h, (width - f.w * zoom) / 2, height * 0.97 - f.h * zoom, f.w * zoom, f.h * zoom);
    return canvas;
  }

  function show(name, next) {
    clip = next;
    index = since = 0;
    long = clip.frames.reduce((sum, f) => sum + f.ms, 0);
    const sixty = (ms) => Math.round(ms * 60 / 1000);
    $("title").textContent = name;
    $("facts").textContent = `${clip.frames.length} quadros, ${(long / 1000).toFixed(2).replace(".", ",")} s${clip.frames[0].loop ? ", repete" : ""}`;
    const spent = Object.keys(PHASES).map((phase) => [phase, clip.frames.filter((f) => f.phase === phase).reduce((sum, f) => sum + f.ms, 0)]);
    const timed = spent.filter(([, ms]) => ms);
    $("phases").replaceChildren(...timed.map(([phase, ms]) => {
      const it = make("b", { textContent: `${PHASES[phase]} ${sixty(ms)}` });
      it.dataset.phase = phase;
      return it;
    }), make("span", { className: "soft", textContent: `${timed.length ? "Total" : "Duração"} ${sixty(long)} quadros a 60 fps` }));
    $("spans").replaceChildren(...clip.frames.map((f) => {
      const it = make("i");
      it.style.flex = `${f.ms} 1 0`;
      if (f.phase) it.dataset.phase = f.phase;
      return it;
    }));
    $("frames").replaceChildren(...clip.frames.map((f, i) => {
      const button = make("button", { title: `Quadro ${i + 1}, ${f.ms} ms` }, small(clip, i, 132, 152));
      button.setAttribute("aria-label", `Quadro ${i + 1}${f.phase ? `, ${PHASES[f.phase]?.toLowerCase() || ""}` : ""}`);
      if (f.phase) button.dataset.phase = f.phase;
      button.onclick = () => { play(false); step(i - index); };
      return button;
    }));
    step(0);
  }

  $("play").onclick = () => play(!playing);
  $("back").onclick = () => { play(false); step(-1); };
  $("next").onclick = () => { play(false); step(1); };
  addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.target.closest("input, textarea, select, button, summary, [role=tablist]")) return;
    const act = { " ": () => play(!playing), ArrowLeft: () => $("back").click(), ArrowRight: () => $("next").click() }[event.key];
    if (act) { event.preventDefault(); act(); }
  });
  const flip = (id, set) => ($(id).onclick = () => {
    const on = $(id).getAttribute("aria-pressed") !== "true";
    $(id).setAttribute("aria-pressed", on);
    set(on);
    draw();
  });
  flip("onion", (on) => (onion = on));
  flip("boxes", (on) => (boxes = on));
  flip("turn", (on) => (turned = on));
  $("zoom").onchange = () => {
    near = Number($("zoom").value);
    pan = [0, 0];
    stage.classList.toggle("near", near > 1);
    draw();
  };
  stage.onpointerdown = (down) => {
    if (near === 1) return;
    const from = [down.clientX - pan[0], down.clientY - pan[1]];
    stage.setPointerCapture(down.pointerId);
    stage.onpointermove = (move) => {
      const most = [stage.clientWidth, stage.clientHeight].map((side) => side * near / 2);
      pan = [move.clientX - from[0], move.clientY - from[1]].map((v, i) => Math.max(-most[i], Math.min(most[i], v)));
      draw();
    };
    stage.onpointerup = stage.onpointercancel = () => (stage.onpointermove = null);
  };
  const bar = $("bar");
  const seek = (event) => {
    if (!clip) return;
    const edge = bar.getBoundingClientRect();
    let ms = Math.max(0, Math.min(0.999, (event.clientX - edge.left) / edge.width)) * long, i = 0;
    while (ms >= clip.frames[i].ms) ms -= clip.frames[i++].ms;
    step(i - index);
  };
  bar.onpointerdown = (event) => { play(false); bar.setPointerCapture(event.pointerId); seek(event); };
  bar.onpointermove = (event) => event.buttons && seek(event);
  $("place").onchange = async () => {
    const wanted = $("place").value;
    keepNote("eden.place", wanted);
    if (FLAT[wanted]) { place = null; flat = wanted; return draw(); }
    const image = new Image();
    image.src = `data/lugar-${wanted}.webp`;
    try { await image.decode(); } catch { return; }
    if ($("place").value === wanted) { place = image; draw(); }
  };
  new ResizeObserver(draw).observe(stage);
  play(playing);
  requestAnimationFrame(tick);
  return { show, small, clear() { clip = null; $("frames").replaceChildren(); $("spans").replaceChildren(); $("phases").replaceChildren(); $("facts").textContent = ""; draw(); } };
})();

// What this device remembers. It may refuse, as in a private window.
function keepNote(name, value) {
  try { localStorage.setItem(name, typeof value === "string" ? value : JSON.stringify(value)); return true; } catch { return false; }
}
function note(name, usual) {
  try {
    const found = localStorage.getItem(name);
    return found === null ? usual : typeof usual === "string" ? found : JSON.parse(found);
  } catch { return usual; }
}
