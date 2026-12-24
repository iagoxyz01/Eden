// Animation lab: plays the compiled package and edits its combat data on one timeline.
import { $, AFTER, api, BEFORE, el, follow, name, picture, say, shadow } from "./lib.js";

const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const DIRECTION = /_(N|S|E|W|NE|NW|SE|SW)$/;
const PHASES = { startup: "Preparo", active: "Ativo", recovery: "Recuperação" };

export class Lab {
  constructor(root, character, { editing = false, groups = {}, changed = () => {} } = {}) {
    Object.assign(this, { root, character, editing, groups, changed });
    this.clips = new Map();
    this.effects = new Map();
    this.tick = 0;
    this.speed = 1;
    this.playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.shown = { boxes: true, effects: true, onion: false };
    this.past = [];
    this.build();
  }

  build() {
    this.list = el("div.clips");
    this.canvas = el("canvas", { tabIndex: 0, "aria-label": "Palco da animação" });
    this.title = el("output");
    this.playButton = el("button", { type: "button", onclick: () => this.toggle() });
    const speed = el("select", { "aria-label": "Velocidade", onchange: () => { this.speed = Number(speed.value); } },
      ...[["1", "Velocidade real"], ["0.5", "Metade"], ["0.25", "Um quarto"]].map(([v, t]) => new Option(t, v)));
    const box = (key, text) => el("label.check", {}, el("input", {
      type: "checkbox", checked: this.shown[key], onchange: (e) => { this.shown[key] = e.target.checked; this.draw(); },
    }), text);
    this.time = el("div.time");
    this.side = el("div.tune", { hidden: !this.editing });
    this.root.replaceChildren(el(`div.lab${this.editing ? ".editing" : ""}`, {}, this.list,
      el("div.bench", {},
        el("div.arena", {}, this.canvas, this.title),
        el("div.bar", {}, this.playButton,
          el("button", { type: "button", onclick: () => this.step(-1), "aria-label": "Quadro anterior" }, "−1"),
          el("button", { type: "button", onclick: () => this.step(1), "aria-label": "Próximo quadro" }, "+1"),
          speed, box("boxes", "Áreas"), box("effects", "Efeitos"), box("onion", "Quadros vizinhos")),
        this.time),
      this.side));
    this.canvas.onkeydown = (e) => {
      if (e.key === " ") this.toggle();
      else if (e.key === "ArrowLeft") this.step(-1);
      else if (e.key === "ArrowRight") this.step(1);
      else return;
      e.preventDefault();
    };
    this.canvas.onpointerdown = (e) => this.grab(e);
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(this.canvas);
    this.toggle(this.playing);
    const loop = (now) => {
      if (!this.root.isConnected) { this.resize.disconnect(); return; }
      this.advance(now);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  file(path) {
    return `/v1/characters/${this.character}/bundle/${path}?v=${this.manifest.content_hash.slice(7, 19)}`;
  }

  async json(path) {
    const response = await fetch(this.file(path));
    if (!response.ok) throw new Error(`Não consegui abrir ${path}`);
    return response.json();
  }

  async load(chosen) {
    this.manifest = await api(`/characters/${this.character}/manifest`);
    this.clips.clear();
    this.effects.clear();
    [this.hits, this.hurts, this.saved] = await Promise.all([
      this.json("physics/hitboxes.json"), this.json("physics/hurtboxes.json"),
      api(`/characters/${this.character}/combat`)]);
    const known = new Set(Object.values(this.groups).flat());
    const all = this.manifest.animations;
    const groups = { ...this.groups, Outras: all.filter((a) => !known.has(a.replace(DIRECTION, "")) && !known.has(a)) };
    const button = (id, kind) => el("button", {
      type: "button", "data-id": id, "aria-pressed": "false", onclick: () => this.open(id, kind),
    }, this.label(id));
    this.list.replaceChildren();
    for (const [title, members] of Object.entries(groups)) {
      const mine = all.filter((a) => members.includes(a) || members.includes(a.replace(DIRECTION, "")));
      if (mine.length) this.list.append(el("h3", {}, title), ...mine.map((a) => button(a, "clip")));
    }
    if (this.manifest.vfx.length && !this.editing) {
      this.list.append(el("h3", {}, "Efeitos"), ...this.manifest.vfx.map((v) => button(v, "vfx")));
    }
    const first = [chosen, "light_punch", "attack", "fight_idle", "idle", all[0]].find((a) => all.includes(a));
    await this.open(first, "clip");
  }

  label(id) {
    const [, direction] = id.match(DIRECTION) || [];
    const base = direction && this.manifest.animations.includes(id) && name(id) === id.replaceAll("_", " ")
      ? `${name(id.replace(DIRECTION, ""))}, ${name(direction)}` : name(id);
    const [, move, kind, count] = id.match(/^(.*)_(slash|streak|aura|trail|glow|beam|ring|dust)(_\d+)?$/) || [];
    return move && this.manifest.vfx.includes(id) ? `${name(move)}: rastro${(count || "").replace("_", " ")}` : base;
  }

  async part(kind, id) {
    const cache = kind === "vfx" ? this.effects : this.clips;
    if (!cache.has(id)) {
      const folder = kind === "vfx" ? `vfx/${id}` : `animations/${id}`;
      cache.set(id, this.json(`${folder}/${kind === "vfx" ? "vfx" : "animation"}.json`).then(async (spec) => {
        const atlas = await this.json(`${folder}/atlas.json`);
        return { spec, pixel: atlas.pixel_art, image: await picture(this.file(`${folder}/${spec.atlas.image}`)) };
      }));
    }
    return cache.get(id);
  }

  async open(id, kind) {
    if (this.dirty?.size && !confirm("Descartar as mudanças que não foram salvas?")) return;
    const part = await this.part(kind, id);
    const { spec } = part;
    this.kind = kind;
    this.id = id;
    this.art = part;
    this.move = id.replace(this.manifest.animations.some((a) => DIRECTION.test(a)) ? DIRECTION : /$^/, "");
    this.model = {
      frames: structuredClone(spec.frames), loop: spec.loop || kind === "vfx",
      hits: structuredClone(this.hits.animations[id] || []),
      hurts: structuredClone(this.hurts.animations[id] || []),
      play: structuredClone(spec.gameplay || null), events: structuredClone(spec.events || []),
      motion: spec.root_motion || [], speed: this.saved[this.move]?.speed ?? null,
    };
    this.dirty = new Set();
    this.past = [];
    this.tick = 0;
    this.chosen = null;
    this.sprites = new Map();
    await Promise.all(this.model.events.filter((e) => ["spawn_vfx", "projectile"].includes(e.type)
      && this.manifest.vfx.includes(e.target)).map(async (e) => this.sprites.set(e.target, await this.part("vfx", e.target))));
    for (const b of this.list.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.id === id));
    this.refresh();
  }

  get length() { return this.model.frames.reduce((sum, f) => sum + f.duration, 0); }

  frameAt(tick, frames = this.model.frames) {
    let start = 0;
    for (const f of frames) {
      if (tick < start + f.duration) return f;
      start += f.duration;
    }
    return frames.at(-1);
  }

  toggle(on = !this.playing) {
    this.playing = on;
    this.playButton.textContent = on ? "Pausar" : "Tocar";
  }

  step(by) {
    this.toggle(false);
    this.tick = (Math.floor(this.tick) + by + this.length) % this.length;
    this.draw();
  }

  advance(now) {
    const passed = Math.min(100, now - (this.last || now));
    this.last = now;
    if (!this.model || !this.playing) return;
    this.tick += passed * 0.06 * this.speed; // the package runs at 60 ticks per second
    const rest = this.model.loop ? 0 : 24;
    if (this.tick >= this.length + rest) this.tick = 0;
    this.draw();
  }

  // --- drawing ---------------------------------------------------------------------------
  place() {
    const pen = this.canvas.getContext("2d");
    const ratio = devicePixelRatio || 1;
    const [w, h] = [this.canvas.clientWidth, this.canvas.clientHeight];
    if (this.canvas.width !== Math.round(w * ratio)) this.canvas.width = Math.round(w * ratio);
    if (this.canvas.height !== Math.round(h * ratio)) this.canvas.height = Math.round(h * ratio);
    const tall = this.kind === "vfx" ? Math.max(...this.model.frames.map((p) => p.region[3])) * 1.5 : this.manifestHeight();
    let zoom = (h * 0.62) / tall;
    if (this.art.pixel) zoom = Math.max(1, Math.round(zoom));
    return { pen, ratio, w, h, zoom, x: w * (this.kind === "vfx" ? 0.5 : 0.42), y: this.kind === "vfx" ? h / 2 : h * 0.86 };
  }

  manifestHeight() {
    const boxes = this.hurts.animations.fight_idle || this.hurts.animations.idle || Object.values(this.hurts.animations)[0] || [];
    return Math.max(16, ...boxes.map((b) => -b.y));
  }

  offset(tick) {
    const list = this.model.motion;
    if (!list.length) return [0, 0];
    for (let i = 1; i < list.length; i++) {
      const [a, b] = [list[i - 1], list[i]];
      if (tick <= b[0]) {
        const t = clamp((tick - a[0]) / (b[0] - a[0]), 0, 1);
        return [a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
      }
    }
    return list.at(-1).slice(1);
  }

  draw() {
    if (!this.model || !this.canvas.clientWidth) return;
    const view = this.view = this.place();
    const { pen, ratio, w, h, zoom } = view;
    const tick = Math.min(Math.floor(this.tick), this.length - 1);
    const [mx, my] = this.offset(tick);
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, w, h);
    pen.imageSmoothingEnabled = !this.art.pixel;
    if (this.kind === "clip") {
      pen.fillStyle = "#0000004d";
      pen.fillRect(0, view.y, w, h - view.y);
      pen.fillStyle = "#ece4d633";
      pen.fillRect(0, view.y, w, 1);
    }
    // Movement on the ground stays inside the stage, as if the camera followed.
    view.ox = view.x + clamp(mx * zoom, -w * 0.25, w * 0.25);
    view.oy = view.y + my * zoom;
    const paint = (part, frame, x, y) => {
      const [sx, sy, sw, sh] = frame.region;
      pen.drawImage(part.image, sx, sy, sw, sh, x - frame.pivot[0] * zoom, y - frame.pivot[1] * zoom, sw * zoom, sh * zoom);
    };
    if (this.shown.onion && this.kind === "clip") {
      const { frames, loop } = this.model;
      const now = frames.indexOf(this.frameAt(tick));
      for (const [by, tint] of [[-1, BEFORE], [1, AFTER]]) {
        const other = frames[loop ? (now + by + frames.length) % frames.length : now + by];
        if (!other) continue;
        const [sx, sy, sw, sh] = other.region;
        pen.globalAlpha = 0.45;
        pen.drawImage(shadow(this.art.image, sx, sy, sw, sh, tint), view.ox - other.pivot[0] * zoom, view.oy - other.pivot[1] * zoom, sw * zoom, sh * zoom);
        pen.globalAlpha = 1;
      }
    }
    const layers = this.shown.effects ? this.model.events.flatMap((e) => {
      const art = this.sprites.get(e.target);
      const age = tick - e.frame;
      if (!art || age < 0 || age >= art.spec.duration_frames) return [];
      return [() => paint(art, this.frameAt(age, art.spec.frames),
        view.ox + (e.position?.[0] || 0) * zoom, view.oy + (e.position?.[1] || 0) * zoom), art.spec.behind];
    }) : [];
    for (let i = 0; i < layers.length; i += 2) if (layers[i + 1]) layers[i]();
    paint(this.art, this.frameAt(tick), view.ox, this.kind === "vfx" ? view.y : view.oy);
    for (let i = 0; i < layers.length; i += 2) if (!layers[i + 1]) layers[i]();
    if (this.shown.boxes) {
      for (const [boxes, line, fill] of [[this.model.hurts, "#7fb4de", "#5d8fb82e"], [this.model.hits, "#ff6b57", "#c3202f55"]]) {
        for (const b of boxes) {
          if (tick < b.start || tick >= b.end) continue;
          const r = [view.ox + b.x * zoom, view.oy + b.y * zoom, b.w * zoom, b.h * zoom];
          pen.fillStyle = fill;
          pen.fillRect(...r);
          pen.strokeStyle = line;
          pen.lineWidth = b === this.chosen ? 3 : 1.5;
          pen.strokeRect(...r);
          if (b === this.chosen && this.editing) {
            pen.fillStyle = "#ece4d6";
            pen.fillRect(r[0] + r[2] - 6, r[1] + r[3] - 6, 12, 12);
          }
        }
      }
    }
    this.title.replaceChildren(this.label(this.id), el("small.num", {}, `quadro ${tick + 1} de ${this.length}`));
    if (this.head) this.head.style.left = `${(100 * (tick + 0.5)) / this.length}%`;
    const now = this.model.frames.indexOf(this.frameAt(tick));
    this.time.querySelectorAll(".cell").forEach((c, i) => c.setAttribute("aria-pressed", String(i === now)));
  }

  // --- timeline --------------------------------------------------------------------------
  refresh() {
    const total = this.length;
    const at = (start, end) => `left:${(100 * start) / total}%;width:${(100 * (end - start)) / total}%`;
    const track = (title, items, kind = "") => el("div.track", {}, title, el(`div.lane${kind}`, {}, items));
    const { play, frames, hits, hurts, events } = this.model;
    const rows = [];
    if (play) {
      let start = 0;
      rows.push(track("Fases", Object.entries(PHASES).map(([key, text]) => {
        const size = play[`${key}_frames`];
        const node = size ? el(`div.span.phase.${key}`, { style: at(start, start + size), title: `${text}: ${size}` },
          size / total > 0.16 ? `${text} ${size}` : String(size)) : null;
        start += size;
        return node;
      })));
    }
    let start = 0;
    rows.push(track("Desenhos", frames.map((f, i) => {
      const from = start;
      start += f.duration;
      return el("button.cell", {
        type: "button", style: at(from, start), title: `Desenho ${i + 1}: ${f.duration} quadros`,
        onclick: () => { this.toggle(false); this.tick = from; this.inspect(); this.draw(); },
      }, String(f.duration));
    }), ".tall"));
    const bars = (boxes, kind) => boxes.map((b) => el(`button.${kind}`, {
      type: "button", style: at(b.start, b.end), title: `${b.id}: ${b.start} a ${b.end}`,
      onclick: () => { this.toggle(false); this.chosen = b; this.tick = b.start; this.inspect(); this.draw(); },
    }));
    if (hits.length) rows.push(track("Acerto", bars(hits, "hit")));
    if (hurts.length) rows.push(track("Corpo", bars(hurts, "hurt")));
    if (play?.cancel_windows.length) {
      rows.push(track("Cancelar", play.cancel_windows.map((c) => el("div.cancel", { style: at(c.start, c.end), title: c.into.join(", ") }))));
    }
    const marks = events.filter((e) => ["spawn_vfx", "sound", "projectile"].includes(e.type));
    if (marks.length) {
      rows.push(track("Eventos", marks.map((e) => el(`div.mark.${e.type === "spawn_vfx" ? "vfx" : e.type}`, {
        style: `left:${(100 * e.frame) / total}%`, title: `${{ spawn_vfx: "Efeito", sound: "Som", projectile: "Projétil" }[e.type]}: ${e.target}, quadro ${e.frame}`,
      }))));
    }
    this.head = el("div.head");
    const over = el("div", { style: "position:absolute;left:78px;right:0;top:0;bottom:0;pointer-events:none" }, this.head);
    const holder = el("div", {}, rows, over);
    holder.onpointerdown = (e) => {
      if (e.target.closest("button")) return;
      const area = over.getBoundingClientRect();
      const seek = (m) => { this.tick = clamp(Math.floor((total * (m.clientX - area.left)) / area.width), 0, total - 1); this.draw(); };
      this.toggle(false);
      seek(e);
      holder.setPointerCapture(e.pointerId);
      holder.onpointermove = seek;
      holder.onpointerup = () => { holder.onpointermove = null; };
    };
    this.time.replaceChildren(holder);
    this.inspect();
    this.draw();
  }

  // --- combat editor ---------------------------------------------------------------------
  change(part, work) {
    this.past.push(JSON.stringify({ model: this.model, dirty: [...this.dirty], chosen: this.chosen?.id }));
    work();
    this.dirty.add(part);
    this.refresh();
  }

  back() {
    const { model, dirty, chosen } = JSON.parse(this.past.pop());
    this.model = model;
    this.dirty = new Set(dirty);
    this.chosen = [...model.hits, ...model.hurts].find((b) => b.id === chosen) || null;
    this.refresh();
  }

  // A drawing got longer or shorter: everything after it moves along.
  retime(index, duration) {
    const { frames, play, hits, hurts, events } = this.model;
    const end = frames.slice(0, index + 1).reduce((s, f) => s + f.duration, 0);
    const by = duration - frames[index].duration;
    const shift = (t) => (t >= end ? t + by : Math.min(t, end + by));
    frames[index].duration = duration;
    for (const b of [...hits, ...hurts, ...(play?.cancel_windows || [])]) {
      b.start = shift(b.start);
      b.end = Math.max(b.start + 1, shift(b.end));
    }
    for (const e of events) e.frame = shift(e.frame);
    if (play) play[`${frames[index].phase || "recovery"}_frames`] += by;
    for (const kind of ["hitboxes", "hurtboxes", "cancel_windows"]) {
      if (this.saved[this.move]?.[kind]) this.dirty.add(kind); // these were set by hand and must follow
    }
  }

  inspect() {
    if (!this.editing || !this.model) return;
    const { play, frames, hits } = this.model;
    const now = this.frameAt(Math.min(Math.floor(this.tick), this.length - 1));
    const index = frames.indexOf(now);
    const number = (text, value, set, props = {}) => el("label", {}, text, el("input", {
      type: "number", value: value ?? "", ...props,
      onchange: (e) => { if (e.target.value !== "" && e.target.checkValidity()) set(Number(e.target.value)); else this.inspect(); },
    }));
    const b = this.chosen;
    const kind = hits.includes(b) ? "hitboxes" : "hurtboxes";
    const single = this.move === this.id; // one box edit would hit every direction otherwise
    this.side.replaceChildren(...[
      play ? el("div.frame-data", {}, Object.entries(PHASES).map(([key, text]) =>
        el(`div.${key}`, {}, el("b", {}, String(play[`${key}_frames`])), text))) : el("p.soft", {}, "Este movimento não acerta ninguém."),
      play && el("div.row", {},
        number("Dano", play.damage, (v) => this.change("damage", () => { play.damage = v; }), { min: 0, max: 1000, step: "any" }),
        number("Pausa no impacto", play.hitstop_frames, (v) => this.change("hitstop_frames", () => { play.hitstop_frames = v; }), { min: 0, max: 60 })),
      number(`Duração do desenho ${index + 1}`, now.duration, (v) => this.change("ticks", () => this.retime(index, v)), { min: 1, max: 240 }),
      number("Avanço (corpos por segundo)", this.model.speed, (v) => this.change("speed", () => { this.model.speed = v; }),
        { min: -10, max: 10, step: 0.1, placeholder: "padrão" }),
      b && single && el("div", { style: "display:grid;gap:10px" }, el("h3", {}, kind === "hitboxes" ? "Área de acerto" : "Área do corpo"),
        el("div.row", {}, number("Começa", b.start, (v) => this.change(kind, () => { b.start = Math.min(v, b.end - 1); }), { min: 0, max: this.length - 1 }),
          number("Termina", b.end, (v) => this.change(kind, () => { b.end = Math.max(v, b.start + 1); }), { min: 1, max: this.length })),
        el("button.danger", { type: "button", onclick: () => this.change(kind, () => {
          const list = kind === "hitboxes" ? this.model.hits : this.model.hurts;
          list.splice(list.indexOf(b), 1);
          this.chosen = null;
        }) }, "Remover área")),
      single ? el("p.soft", {}, "Arraste uma área no palco para mover. O canto claro muda o tamanho.") : null,
      play && single && el("button", { type: "button", onclick: () => this.change("hitboxes", () => {
        const tall = this.manifestHeight();
        const box = { id: `${this.id}_hit_${Date.now() % 100000}`, start: play.startup_frames, end: play.startup_frames + play.active_frames,
          group: 1, x: Math.round(tall * 0.3), y: Math.round(-tall * 0.8), w: Math.round(tall * 0.3), h: Math.round(tall * 0.2) };
        hits.push(box);
        this.chosen = box;
        this.tick = box.start;
        this.toggle(false);
      }) }, "Nova área de acerto"),
      el("div.bar", {},
        el("button.primary", { type: "button", disabled: !this.dirty.size, onclick: (e) => this.save(e.target) }, "Salvar"),
        el("button", { type: "button", disabled: !this.past.length, onclick: () => this.back() }, "Desfazer")),
      this.saved[this.move] ? el("button.plain", { type: "button", onclick: (e) => this.save(e.target, true) }, "Voltar ao padrão") : null,
    ].filter(Boolean));
  }

  grab(event) {
    if (!this.editing || this.kind === "vfx" || this.move !== this.id) return;
    const { zoom, ox, oy } = this.view;
    const area = this.canvas.getBoundingClientRect();
    const at = (e) => [(e.clientX - area.left - ox) / zoom, (e.clientY - area.top - oy) / zoom];
    const [x, y] = at(event);
    const tick = Math.min(Math.floor(this.tick), this.length - 1);
    const live = [...this.model.hits, ...this.model.hurts].filter((b) => tick >= b.start && tick < b.end);
    const near = 9 / zoom;
    const corner = live.find((b) => Math.abs(x - b.x - b.w) < near && Math.abs(y - b.y - b.h) < near);
    const box = corner || live.find((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
    this.toggle(false);
    this.chosen = box || null;
    this.inspect();
    this.draw();
    if (!box) return;
    const before = JSON.stringify({ model: this.model, dirty: [...this.dirty], chosen: box.id });
    const old = { ...box };
    let moved = false;
    this.canvas.setPointerCapture(event.pointerId);
    this.canvas.onpointermove = (e) => {
      const [nx, ny] = at(e);
      if (corner) {
        box.w = Math.max(2, Math.round(old.w + nx - x));
        box.h = Math.max(2, Math.round(old.h + ny - y));
      } else {
        box.x = Math.round(old.x + nx - x);
        box.y = Math.round(old.y + ny - y);
      }
      moved = true;
      this.draw();
    };
    this.canvas.onpointerup = () => {
      this.canvas.onpointermove = this.canvas.onpointerup = null;
      if (!moved) return;
      this.past.push(before);
      this.dirty.add(this.model.hits.includes(box) ? "hitboxes" : "hurtboxes");
      this.inspect();
    };
  }

  async save(button, reset = false) {
    button.disabled = true;
    try {
      const path = `/characters/${this.character}/combat/${this.move}`;
      if (reset) await api(path, undefined, "DELETE");
      else {
        const { frames, play, hits, hurts, speed } = this.model;
        const all = {
          ticks: frames.map((f) => f.duration), damage: play?.damage, hitstop_frames: play?.hitstop_frames,
          hitboxes: hits, hurtboxes: hurts, speed, cancel_windows: play?.cancel_windows,
        };
        const body = { ...this.saved[this.move] };
        for (const key of this.dirty) body[key] = all[key];
        await api(path, body, "PUT");
      }
      const job = await follow(await api(`/characters/${this.character}/compile`, {}));
      this.dirty.clear();
      say(`Salvo no pacote. ${job.result.written} arquivos mudaram.`);
      this.changed();
      await this.load(this.id);
    } catch (error) {
      say(error.message, true);
      button.disabled = false;
    }
  }
}

// The same moment of two versions, and where they differ.
export async function compare(root, animation, before, after) {
  const read = async (asset) => {
    const frames = asset.frames.filter((f) => f.animation === animation && (f.direction || "E") === (asset.frames.find((g) => g.animation === animation).direction || "E"));
    return Promise.all(frames.map((f) => picture(`/v1/assets/${asset.asset_id}/files/frames/${f.name}.png`)));
  };
  const [a, b] = await Promise.all([read(before), read(after)]);
  const [w, h] = [Math.max(a[0].width, b[0].width), Math.max(a[0].height, b[0].height)];
  const screens = ["Anterior", "Novo", "Diferença"].map((text) => {
    const canvas = el(`canvas${w <= 256 ? ".pixel" : ""}`, { width: w, height: h });
    return { canvas, node: el("figure", {}, el("figcaption.soft", {}, text), canvas) };
  });
  const slider = el("input", { type: "range", min: 0, max: Math.max(a.length, b.length) - 1, value: 0, "aria-label": "Desenho" });
  const status = el("p.soft");
  const show = () => {
    const i = Number(slider.value);
    const data = [a, b].map((list, n) => {
      const pen = screens[n].canvas.getContext("2d", { willReadFrequently: true });
      pen.clearRect(0, 0, w, h);
      if (list[i]) pen.drawImage(list[i], 0, 0);
      return pen.getImageData(0, 0, w, h);
    });
    const out = new ImageData(w, h);
    let changed = 0;
    for (let p = 0; p < out.data.length; p += 4) {
      const [x, y] = [data[0].data, data[1].data];
      const gap = Math.abs(x[p] - y[p]) + Math.abs(x[p + 1] - y[p + 1]) + Math.abs(x[p + 2] - y[p + 2]) + Math.abs(x[p + 3] - y[p + 3]);
      const differs = gap > 24;
      changed += differs;
      out.data.set(differs ? [255, 107, 87, 255] : [236, 228, 214, Math.max(x[p + 3], y[p + 3]) / 6], p);
    }
    screens[2].canvas.getContext("2d").putImageData(out, 0, 0);
    status.textContent = changed ? `Desenho ${i + 1}: ${((100 * changed) / (w * h)).toFixed(1)}% dos pixels mudaram.` : `Desenho ${i + 1}: igual nas duas versões.`;
  };
  slider.oninput = show;
  root.replaceChildren(el("div.compare", {}, screens.map((s) => s.node)), slider, status);
  show();
}
