// Anatomy lab: mix parts of the painted bodies, see the skeleton and where the weight falls.
import { api, el, picture, say } from "./lib.js";

const PARTS = [["head", "Cabeça"], ["arm_near", "Braço da frente"], ["arm_far", "Braço de trás"], ["legs", "Pernas"]];
const COLOURS = [["skin", "Pele", "#f3c9a6"], ["hair", "Cabelo", "#e4e4ea"], ["cloth", "Roupa", "#3a68c4"], ["belt", "Faixa", "#c23b3b"]];
const STATES = { steady: "Equilibrado", leaning: "Fora do apoio", airborne: "No ar" };
let kept = null; // the choices survive a visit to another screen

const percent = (x) => `${Math.round(x * 100)}%`;
const metres = (h) => `${(h * 1.78).toFixed(2).replace(".", ",")} m`;

export async function anatomy(view) {
  const { bodies, poses, bones, colours, skins } = await api("/anatomy");
  kept ||= { body: "atletico", pose: "idle", parts: {}, ...Object.fromEntries(COLOURS.map(([k, , c]) => [k, c])) };
  const canvas = el("canvas", { role: "img", "aria-label": "Corpo na pose escolhida" });
  const facts = el("dl.facts");
  const note = el("p.note", { hidden: true });
  const [skeleton, weight] = [["Esqueleto", true], ["Ponto de equilíbrio", true]].map(([text, on]) => {
    const box = el("input", { type: "checkbox", checked: on });
    box.onchange = () => paint();
    return { box, label: el("label.check", {}, box, text) };
  });
  let shown = null;
  let asked = 0;

  const options = (first) => {
    const group = (label, creature) => el("optgroup", { label }, bodies.filter((b) => b.creature === creature).map((b) => new Option(b.label, b.name)));
    return [first && new Option(first, ""), group("Pessoas", false), group("Criaturas", true)];
  };
  const choose = (label, value, children, change) => {
    const select = el("select", {}, children);
    select.value = value;
    select.onchange = () => { change(select.value); load(); };
    return el("label", {}, label, select);
  };

  async function load() {
    const mine = ++asked;
    try {
      const found = await api("/anatomy/pose", kept);
      const image = await picture(found.image);
      if (mine !== asked) return; // a newer choice is on its way
      shown = { ...found, image };
      paint();
      tell();
    } catch (error) {
      say(error.message, true);
    }
  }

  function paint() {
    if (!shown || !canvas.isConnected) return;
    const { image, joints, balance, ground } = shown;
    const ratio = devicePixelRatio || 1;
    const [w, h] = [canvas.clientWidth, canvas.clientHeight];
    Object.assign(canvas, { width: w * ratio, height: h * ratio });
    const pen = canvas.getContext("2d");
    // the same scale for every pose, so a crouch looks lower than a stance
    const zoom = Math.min(h * 0.8 / shown.scale, w * 0.94 / shown.width, h * 0.94 / shown.height);
    const floor = Math.min(h * 0.93, h * 0.97 - (shown.height - ground[1]) * zoom);
    pen.setTransform(ratio * zoom, 0, 0, ratio * zoom, ratio * (w - shown.width * zoom) / 2, ratio * (floor - ground[1] * zoom));
    const px = 1 / zoom;
    pen.fillStyle = "#37313b";
    pen.fillRect(-9999, ground[1], 20000, px);
    pen.globalAlpha = skeleton.box.checked ? 0.5 : 1;
    pen.drawImage(image, 0, 0);
    pen.globalAlpha = 1;
    if (skeleton.box.checked) {
      for (const [colour, width] of [["#0c0b0d", 6], ["", 3]]) {
        for (const [a, b] of bones) {
          const side = a.at(-2) === "_" ? a.at(-1) : b.at(-2) === "_" ? b.at(-1) : "";
          pen.strokeStyle = colour || (side === "" ? "#ece4d6" : side === shown.near ? "#cf9f45" : "#5d8fb8");
          pen.lineWidth = width * px;
          pen.lineCap = "round";
          pen.beginPath();
          pen.moveTo(...joints[a]);
          pen.lineTo(...joints[b]);
          pen.stroke();
        }
      }
      for (const key of new Set(bones.flat())) dot(pen, joints[key], 4.5 * px, "#ece4d6");
    }
    if (weight.box.checked) {
      const [x, y] = balance.centre;
      const colour = { steady: "#7fae6d", leaning: "#ff6b57", airborne: "#6fd3ff" }[balance.state];
      pen.strokeStyle = colour;
      pen.lineWidth = 2 * px;
      pen.setLineDash([6 * px, 5 * px]);
      pen.beginPath();
      pen.moveTo(x, y);
      pen.lineTo(x, ground[1]);
      pen.stroke();
      pen.setLineDash([]);
      if (balance.support) {
        pen.lineWidth = 5 * px;
        pen.beginPath();
        pen.moveTo(balance.support[0], ground[1] + 5 * px);
        pen.lineTo(balance.support[1], ground[1] + 5 * px);
        pen.stroke();
      }
      dot(pen, [x, y], 9 * px, "#0c0b0d");
      dot(pen, [x, y], 6.5 * px, colour);
    }
  }

  function tell() {
    const own = bodies.find((b) => b.name === kept.body);
    const { state, over } = shown.balance;
    const rows = [
      ["Equilíbrio", state === "leaning" ? `${STATES[state]}: o peso passa ${percent(over)} da altura` : STATES[state]],
      ["Altura", metres(own.height)], ["Cabeças de altura", String(own.heads).replace(".", ",")],
      ["Pernas", `${percent(own.legs)} da altura`], ["Braços", `${percent(own.arms)} da altura`],
      ["Ombros", `${percent(own.shoulders)} da altura`], ["Massa", `${own.bulk.toFixed(2).replace(".", ",")} vezes o atlético`]];
    facts.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd.num", {}, v)]));
    const other = shown.stand_in;
    note.hidden = !other;
    note.textContent = other ? "Este corpo ainda não tem o desenho próprio desta pose. Aqui aparece a pose parecida que os golpes usam no lugar." : "";
  }

  const make = el("button.primary", { type: "button" }, "Criar personagem com este corpo");
  make.onclick = async () => {
    make.disabled = true;
    try {
      const spec = await api("/characters", { text: shown.text });
      location.hash = `#/forja/${spec.stable_id}/revisar`;
    } catch (error) {
      say(error.message, true);
    }
    make.disabled = false;
  };
  view.replaceChildren(
    el("h1", {}, "Anatomia"),
    el("div.two.left", {},
      el("section.plate", {},
        choose("Corpo", kept.body, options(), (v) => { kept.body = v; }),
        el("div.row", {}, PARTS.map(([key, label]) => choose(label, kept.parts[key] || "", options("Do corpo"), (v) => {
          if (v) kept.parts[key] = v; else delete kept.parts[key];
        }))),
        choose("Pose", kept.pose, poses.map((p) => new Option(p.label, p.name)), (v) => { kept.pose = v; }),
        el("div.row", {}, COLOURS.map(([key, label]) => {
          const dye = (value) => `border-left:12px solid ${value}`;
          const field = choose(label, kept[key], (key === "skin" ? skins : colours).map((c) => new Option(c.label, c.value)), (v) => {
            kept[key] = v;
            field.lastChild.style.cssText = dye(v);
          });
          field.lastChild.style.cssText = dye(kept[key]);
          return field;
        })), make),
      el("section", { style: "display:grid;gap:14px;min-width:0" },
        el("div.table", {}, canvas),
        el("div.bar", {}, skeleton.label, weight.label), note, facts)));
  const watch = new ResizeObserver(() => { if (canvas.isConnected) paint(); else watch.disconnect(); });
  watch.observe(canvas);
  await load();
}

function dot(pen, [x, y], radius, colour) {
  pen.fillStyle = colour;
  pen.beginPath();
  pen.arc(x, y, radius, 0, Math.PI * 2);
  pen.fill();
}
