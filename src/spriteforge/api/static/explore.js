// Research on a name before any character exists: findings with their sources, chosen by a person.
import { api, el, name, say } from "./lib.js";

const GROUPS = [
  ["Aparência", ["species", "gender_presentation", "age_range", "body_type", "height_heads", "hair", "face", "skin", "eyes"]],
  ["Roupa e equipamento", ["outfit", "headgear", "accessories", "weapon", "off_hand"]],
  ["Luta", ["archetype", "combat_style", "powers", "abilities", "moves"]],
  ["História e personalidade", ["name", "origin", "personality"]],
];
const show = (value) => (Array.isArray(value) ? value.join("; ") : String(value));
const sure = (value) => (value >= 0.8 ? "dado estruturado" : value >= 0.6 ? "página do personagem" : "só uma menção, confira");
let last = null;

function findings(found, out) {
  const proof = Object.fromEntries(found.evidence.map((e) => [e.id, e]));
  const row = (key) => {
    const item = found.attributes[key];
    const from = proof[item.evidence_id];
    return el("label.check", { style: "align-items:start" },
      el("input", { type: "checkbox", value: key, checked: item.confidence >= 0.6 }),
      el("span", {}, el("strong", {}, name(key)), ": ", show(item.value), el("br"),
        el("a.soft", { href: from.url, target: "_blank", rel: "noopener", title: from.text }, from.title),
        el("span.soft", {}, ` · ${sure(item.confidence)}`)));
  };
  const known = Object.keys(found.attributes);
  const groups = GROUPS.map(([title, keys]) => [title, keys.filter((k) => known.includes(k))]).filter(([, keys]) => keys.length);
  const title = el("input", { value: found.query, "aria-label": "Nome do seu personagem", maxlength: 120 });
  const make = el("button.primary", { type: "button" }, "Criar ficha com os marcados");
  make.onclick = async () => {
    const attributes = [...out.querySelectorAll("input[type=checkbox]:checked")].map((b) => b.value);
    if (!attributes.length) return say("Marque o que deseja usar", true);
    make.disabled = true;
    try {
      const spec = await api(`/research/${found.character_id}/character`, { attributes, name: title.value.trim() });
      location.hash = `#/forja/${encodeURIComponent(spec.stable_id)}`;
    } catch (error) { say(error.message, true); }
    make.disabled = false;
  };
  const sources = [...new Map(found.evidence.map((e) => [e.url, e])).values()];
  out.replaceChildren(...found.notes.map((n) => el("p.note", {}, n)),
    ...(groups.length ? [
      el("div.two", {},
        el("div", { style: "display:grid;gap:24px" }, groups.map(([label, keys]) => el("section.plate", {}, el("h2", {}, label), keys.map(row)))),
        el("div", { style: "display:grid;gap:24px;align-content:start" },
          el("section.plate", {}, el("h2", {}, "Virar personagem"),
            el("p.soft", {}, "Nada é desenhado ainda. A ficha abre como rascunho para você revisar e aprovar."),
            el("label", {}, "Nome", title), make),
          el("section.plate", {}, el("h2", {}, "Fontes"),
            sources.map((e) => el("p", {}, el("a", { href: e.url, target: "_blank", rel: "noopener" }, e.title))),
            el("p.soft", {}, "Textos da Wikipedia sob CC BY-SA. Nenhuma imagem é baixada nem usada em treinamento."))))] : []));
}

export async function explore(view) {
  const query = el("input", { type: "search", placeholder: "Nome ou tema, por exemplo Miyamoto Musashi", "aria-label": "O que pesquisar", maxlength: 200, value: last?.query || "" });
  const go = el("button.primary", { type: "submit" }, "Pesquisar");
  const out = el("div", { style: "display:grid;gap:24px" });
  const form = el("form", { style: "display:flex;gap:12px;align-items:stretch" }, query, go);
  form.onsubmit = async (event) => {
    event.preventDefault();
    if (!query.value.trim()) return query.focus();
    go.disabled = true;
    out.replaceChildren(el("p.soft", {}, "Lendo as páginas encontradas."));
    try { last = await api("/research", { query: query.value.trim() }); findings(last, out); } catch (error) { out.replaceChildren(el("p.bad", {}, error.message)); }
    go.disabled = false;
  };
  view.replaceChildren(el("h1", {}, "Pesquisa"),
    el("p.soft", {}, "Aparência, história, poderes e equipamento, cada item com a página de onde saiu."), form, out);
  if (last) findings(last, out);
}
