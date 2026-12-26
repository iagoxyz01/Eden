// The studio: dashboard, characters from card to engine, job queue and settings.
// Every action here is a call to the public /v1 API.
import { $, api, el, fileUrl, follow, learn, name, physiquePicker, say, send } from "./lib.js";
import { Lab, compare } from "./lab.js";
import { anatomy } from "./anatomy.js";
import { explore } from "./explore.js";
import { deliver, integrate } from "./deliver.js";
import { library } from "./library.js";
import { learning } from "./learning.js";
import { levels } from "./levels.js";

const STEPS = [["criar", "Criar"], ["revisar", "Revisar"], ["animar", "Animar"], ["combate", "Combate"], ["exportar", "Exportar"]];
const SOURCES = { card: "Card", user: "Você", web: "Web", inferred: "Dedução", default: "Padrão", prompt: "Descrição" };
const STAGES = {
  queued: "na fila", analyzing: "analisando", completed: "pronto", failed: "falhou", cancelled: "cancelada",
  running: "gerando", succeeded: "pronto", awaiting_approval: "esperando sua revisão",
};
const TASKS = {
  analyze: "Ler Card", research: "Pesquisar na web", compile: "Montar pacote", character_animation: "Animações",
  model_sheet: "Model sheet", fighter: "Lutador anime", vfx: "Efeito", tileset: "Tiles", object: "Objeto",
  ui: "Interface", background: "Cenário",
};
const view = $("#view");
let caps = null;
let contracts = null;

// Run a slow action from a button: the button waits, errors appear in words.
async function act(button, work) {
  button.disabled = true;
  try {
    await work();
  } catch (error) {
    say(error.message, true);
  } finally {
    button.disabled = false;
  }
}

const button = (text, work, kind = "button") => {
  const node = el(kind, { type: "button" }, text);
  node.onclick = () => act(node, () => work(node));
  return node;
};
const bundleUrl = (id, path, version = "") => `/v1/characters/${id}/bundle/${path}?v=${version}`;
const when = (text) => new Date(text).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });

// --- dashboard -------------------------------------------------------------------------------
function cardDrop(use, title = "Solte um Card aqui") {
  const input = el("input", { type: "file", accept: ".png,.jpg,.jpeg,.webp,.pdf,.json,.txt,.md" });
  const zone = el("label.drop", {}, el("strong", {}, title), "ou clique para escolher: PNG, JPG, WEBP, PDF, JSON ou texto", input);
  const run = async (file) => {
    if (!file) return;
    zone.style.pointerEvents = "none";
    $("strong", zone).textContent = `Lendo ${file.name}`;
    try {
      await use(file);
    } catch (error) {
      say(error.message, true);
    }
    zone.style.pointerEvents = "";
    $("strong", zone).textContent = title;
  };
  input.onchange = () => run(input.files[0]);
  zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("over"); };
  zone.ondragleave = () => zone.classList.remove("over");
  zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove("over"); run(e.dataTransfer.files[0]); };
  return zone;
}

async function fromCard(file) {
  const spec = await api("/characters", {});
  try {
    await send(`/characters/${spec.stable_id}/sources`, file);
    await follow(await api(`/characters/${spec.stable_id}/analyze`, {}));
  } catch (error) {
    await api(`/characters/${spec.stable_id}`, undefined, "DELETE").catch(() => {});
    throw error;
  }
  location.hash = `#/forja/${spec.stable_id}/revisar`;
}

function roster(list) {
  if (!list.length) return el("p.soft", {}, "Nenhum personagem ainda. Traga um Card ou escreva uma descrição.");
  return el("div.roster", {}, list.map((c) => {
    const src = c.compiled ? bundleUrl(c.character_id, "thumbnails/portrait.png", c.revision)
      : c.has_card ? `/v1/characters/${c.character_id}/card` : null;
    const image = src && el("img", { src, alt: "", loading: "lazy" });
    if (image) image.onload = () => { if (image.naturalWidth < 200) image.classList.add("pixel"); };
    const title = c.name || "Sem nome";
    const step = c.status === "draft" ? "revisar" : c.compiled ? "animar" : "animar";
    return el("a", { href: `#/forja/${c.character_id}/${step}` }, image || el("span.none", { "aria-hidden": "true" }, title[0]),
      el("span.tag", {}, el("strong", {}, title),
        el("span.soft", {}, c.status === "draft" ? "Esperando revisão" : c.compiled ? "Pacote pronto" : "Aprovado, sem sprites")));
  }));
}

async function dashboard() {
  const [characters, jobs] = await Promise.all([api("/characters"), api("/jobs?limit=6")]);
  const text = el("textarea", { rows: 4, maxLength: 2000, placeholder: "lutador de cabelo branco espetado, quimono azul sem mangas, faixa laranja", "aria-label": "Descrição do personagem" });
  const make = button("Criar pela descrição", async () => {
    if (!text.value.trim()) throw new Error("Escreva como é o personagem");
    const spec = await api("/characters", { text: text.value });
    location.hash = `#/forja/${spec.stable_id}/revisar`;
  }, "button.primary");
  view.replaceChildren(
    el("div.bar", {}, el("h1", {}, "EDEN Studio"), el("a.button.primary.end", { href: "#/oficina" }, "Abrir Sprite Lab")),
    el("div.two", {},
      el("section", { style: "display:grid;gap:16px" }, el("h2", {}, "Seus personagens"), roster(characters.slice(0, 8))),
      el("section.plate", {}, el("h2", {}, "Novo personagem"), cardDrop(fromCard), text, el("div.bar", {}, make))),
    jobs.length ? el("section", { style: "display:grid;gap:8px" }, el("h2", {}, "Últimas tarefas"), jobTable(jobs, characters)) : "");
}

async function characters() {
  const list = await api("/characters");
  view.replaceChildren(el("div.bar", {}, el("h1", {}, "Personagens"), el("a.button.end", { href: "#/" }, "Novo personagem")), roster(list));
}

// --- one character ---------------------------------------------------------------------------
async function character(id, step = "revisar") {
  const [spec, revisions] = await Promise.all([api(`/characters/${id}`), api(`/characters/${id}/revisions`)]);
  const self = { id, spec, revisions, own: revisions.length > 0, reload: () => character(id, step) };
  const body = el("div", { style: "display:grid;gap:24px;min-width:0" });
  const remove = button("Apagar personagem", async () => {
    if (!confirm(`Apagar ${spec.name || id} e todos os sprites? Vai para a lixeira.`)) return;
    await api(`/characters/${id}`, undefined, "DELETE");
    location.hash = "#/forja";
  }, "button.plain.end");
  view.replaceChildren(
    el("header", {}, el("div.bar", {}, el((spec.name || "").length > 28 ? "h1.long" : "h1", {}, (spec.name || "Sem nome").slice(0, 70)), remove),
      el("p.soft", {}, spec.status === "locked" ? `Identidade aprovada, revisão ${spec.revision}` : `Rascunho, revisão ${spec.revision}. Nada é gerado antes de você aprovar.`)),
    el("nav.steps", { "aria-label": "Etapas" }, STEPS.map(([key, text]) =>
      el("a", { href: `#/forja/${id}/${key}`, "aria-current": key === step ? "step" : null }, text))),
    body);
  await ({ criar: stepCreate, revisar: stepReview, animar: stepAnimate, combate: stepCombat, exportar: stepExport }[step] || stepReview)(self, body);
}

function onlyOwn(self, body) {
  if (self.own) return true;
  body.append(el("p.note", {}, "Este personagem foi criado direto na Oficina, sem ficha para revisar. Você pode ver as animações, ajustar o combate e exportar."));
  return false;
}

async function stepCreate(self, body) {
  if (!onlyOwn(self, body)) return;
  const { id, spec } = self;
  const image = spec.sources.some((s) => ["image", "pdf", "character_card"].includes(s.kind))
    ? el("img.card-picture", { src: `/v1/characters/${id}/card?v=${spec.revision}`, alt: "Card enviado" }) : null;
  const texts = spec.evidence.filter((e) => e.source === "card");
  body.append(el("div.two.left", {},
    el("div", { style: "display:grid;gap:14px" }, image || el("p.soft", {}, "Nenhum Card com imagem foi enviado."),
      cardDrop(async (file) => {
        await send(`/characters/${id}/sources`, file);
        await follow(await api(`/characters/${id}/analyze`, {}));
        location.hash = `#/forja/${id}/revisar`;
      }, "Adicionar outro Card")),
    el("section.plate", {}, el("h2", {}, "O que foi lido"),
      texts.length ? el("table", {}, el("tbody", {}, texts.map((e) => el("tr", {}, el("td.soft", {}, e.id), el("td", {}, e.text)))))
        : el("p.soft", {}, spec.prompt || "Ainda não há texto."),
      spec.sources.length ? el("p.soft", {}, `Arquivos: ${spec.sources.map((s) => s.name || s.id).join(", ")}`) : "")));
}

const show = (value) => (Array.isArray(value) ? value.join("; ") : String(value));

function traits(self) {
  const { id, spec } = self;
  const all = { ...spec.identity, ...spec.combat.attributes, ...spec.visual.attributes };
  const held = new Set(spec.visual.locked);
  const evidence = Object.fromEntries(spec.evidence.map((e) => [e.id, e]));
  const change = async (key, value) => {
    const unlock = held.has(key);
    if (unlock && !confirm(`${name(key)} foi aprovado. Mudar assim mesmo? Os sprites que dependem dele precisarão ser refeitos.`)) return self.reload();
    await api(`/characters/${id}`, { attributes: { [key]: value || null }, unlock }, "PATCH");
    return self.reload();
  };
  const rows = contracts.attributes.filter((k) => all[k] && k !== "palette").map((key) => {
    const item = all[key];
    const input = el("input", { value: show(item.value), id: `t_${key}`, disabled: !self.own });
    input.onchange = () => change(key, input.value.trim()).catch((e) => say(e.message, true));
    const from = evidence[item.evidence_id];
    return el(`div.trait${held.has(key) ? ".held" : ""}`, {}, el("label", { for: `t_${key}` }, name(key)), input,
      el("div.source", { title: from ? `"${from.text}"` : "" }, `${SOURCES[item.source] || item.source}, ${Math.round(item.confidence * 100)}%`,
        el("div.meter", {}, el("i", { style: `width:${item.confidence * 100}%` }))),
      el("span.lock", { "aria-pressed": String(held.has(key)), role: "img", "aria-label": held.has(key) ? "Aprovado" : "Livre", title: held.has(key) ? "Aprovado: só muda com confirmação" : "Livre para mudar" }, padlock()));
  });
  const missing = contracts.attributes.filter((k) => !all[k] && k !== "palette");
  const pick = el("select", { "aria-label": "Atributo" }, missing.map((k) => new Option(name(k), k)));
  const value = el("input", { placeholder: "valor", "aria-label": "Valor" });
  return [...rows, self.own && el("div.bar", {}, el("div", { style: "width:170px" }, pick), el("div", { style: "flex:1" }, value),
    button("Adicionar", async () => { if (value.value.trim()) await change(pick.value, value.value.trim()); }))];
}

function padlock() {
  const box = el("span");
  box.innerHTML = '<svg width="16" height="18" viewBox="0 0 16 18" fill="currentColor" aria-hidden="true"><path d="M3 7V5a5 5 0 0 1 10 0v2h2v11H1V7zm2.2 0h5.6V5a2.8 2.8 0 0 0-5.6 0z"/></svg>';
  return box;
}

async function stepReview(self, body) {
  const { id, spec, own } = self;
  onlyOwn(self, body);
  const locked = spec.status === "locked";
  const actions = own && el("div.bar", {},
    locked ? button("Liberar para editar", async () => { await api(`/characters/${id}/unlock`, {}); await self.reload(); })
      : button("Aprovar identidade", async () => {
        await api(`/characters/${id}/approve-spec`, {});
        say("Identidade aprovada. Agora você pode gerar.");
        location.hash = `#/forja/${id}/animar`;
      }, "button.primary"),
    self.revisions.length > 1 && button("Desfazer última mudança", async () => { await api(`/characters/${id}/undo`, {}); await self.reload(); }));
  body.append(el("div.two", {},
    el("section.plate", {}, el("h2", {}, "Ficha"), spec.warnings.map((w) => el("p.note", {}, w)), el("div", {}, traits(self)), actions),
    el("div", { style: "display:grid;gap:24px" },
      el("section.plate", {}, el("h2", {}, "Paleta"), spec.visual.palette.length
        ? el("div.swatches", {}, spec.visual.palette.map((c) => el("i", { style: `background:${c}`, title: c }))) : el("p.soft", {}, "Sem cores definidas.")),
      own && researchPanel(self), own && historyPanel(self)))); 
  if (own) body.append(await sheetPanel(self));
}

function researchPanel(self) {
  const { id } = self;
  const query = el("input", { placeholder: "ex.: samurai do período Sengoku", "aria-label": "Pesquisa" });
  const out = el("div", { style: "display:grid;gap:10px" });
  const list = (found) => {
    const proof = Object.fromEntries(found.evidence.map((e) => [e.id, e]));
    const boxes = Object.entries(found.attributes).map(([key, item]) => {
      const clash = found.conflicts.find((c) => c.attribute === key);
      const from = proof[item.evidence_id];
      return el("label.check", { style: "align-items:start" }, el("input", { type: "checkbox", value: key }),
        el("span", {}, el("strong", {}, `${name(key)}: ${show(item.value)}`),
          clash && el("span.bad", {}, ` (hoje: ${show(clash.current.value)}${clash.locked ? ", aprovado" : ""})`),
          el("br"), el("a.soft", { href: from.url, target: "_blank", rel: "noopener", title: from.text }, from.title)));
    });
    out.replaceChildren(...found.notes.map((n) => el("p.note", {}, n)), ...boxes);
    if (boxes.length) {
      out.append(button("Usar os marcados", async () => {
        const attributes = [...out.querySelectorAll("input:checked")].map((b) => b.value);
        if (!attributes.length) throw new Error("Marque o que deseja usar");
        const held = found.conflicts.some((c) => c.locked && attributes.includes(c.attribute));
        if (held && !confirm("Isso muda atributos já aprovados. Continuar?")) return;
        await api(`/characters/${id}/research/accept`, { attributes, unlock: held });
        await self.reload();
      }));
    }
  };
  return el("section.plate", {}, el("h2", {}, "Pesquisa na web"),
    el("p.soft", {}, "O que for encontrado fica separado da ficha até você escolher."), query,
    el("div.bar", {}, button("Pesquisar", async () => {
      await follow(await api(`/characters/${id}/research`, { query: query.value.trim() }));
      list(await api(`/characters/${id}/research`));
    })), out);
}

function historyPanel(self) {
  const { id, revisions, spec } = self;
  if (revisions.length < 2) return "";
  const pick = el("select", { "aria-label": "Revisão" }, revisions.filter((r) => r !== spec.revision).reverse().map((r) => new Option(`Revisão ${r}`, r)));
  const out = el("p.soft");
  const look = async () => {
    const { changed } = await api(`/characters/${id}/diff?old=${pick.value}&new=${spec.revision}`);
    out.textContent = changed.length ? `Diferente de hoje: ${changed.map(name).join(", ")}.` : "Os atributos são iguais aos de hoje.";
  };
  pick.onchange = () => look().catch((e) => say(e.message, true));
  look().catch(() => {});
  return el("section.plate", {}, el("h2", {}, "Versões"), pick, out, el("div.bar", {}, button("Voltar para esta", async () => {
    await api(`/characters/${id}/undo?revision=${pick.value}`, {});
    await self.reload();
  })));
}

async function sheetPanel(self) {
  const { id, spec } = self;
  const sheets = (await api(`/characters/${id}/assets`)).filter((a) => a.task === "model_sheet");
  const make = button(sheets.length ? "Gerar de novo" : "Gerar model sheet", async () => {
    await follow(await api(`/characters/${id}/model-sheet`, {}));
    await self.reload();
  });
  make.disabled = spec.status !== "locked";
  const figure = (a, text) => el("figure", {}, el("figcaption.soft", {}, text), el("img.sheet.pixel", { src: fileUrl(a.asset_id, `${a.name}.png`), alt: text }));
  return el("section.plate", {}, el("div.bar", {}, el("h2", {}, "Model sheet"), el("span.end"), make),
    sheets.length ? el("div", { style: `display:grid;gap:14px;grid-template-columns:repeat(${Math.min(2, sheets.length)},minmax(0,1fr))` },
      figure(sheets[0], "Atual"), sheets[1] && figure(sheets[1], "Anterior"))
      : el("p.soft", {}, spec.status === "locked" ? "Frente, três quartos, lado e costas do personagem aprovado." : "Aprove a identidade para gerar as vistas do personagem."));
}

// --- animations ------------------------------------------------------------------------------
const groups = () => {
  const out = {};
  for (const a of caps.animation_info) (out[a.category] ||= []).push(a.name);
  return out;
};

function generator(self, done) {
  const games = caps.genres.filter((g) => g.animations.length);
  const neural = caps.backends.find((b) => b.name === "anime");
  const modes = [
    ["CONSISTENT", "Personagem anime", neural?.ready ? "Pinta um desenho novo, pose por pose, com 53 movimentos de luta."
      : `Lutador já pintado, com 53 movimentos, em ${caps.physiques.filter((p) => p.ready).length} corpos que podem ser misturados e nas cores da sua ficha. A roupa é a do corpo; o cabelo pode mudar.`],
    ["PRODUCTION", "Desenho por esqueleto", "Personagens e objetos compatíveis com o motor de rig, em diversos gêneros e estilos."],
    ["FAST", "Prévia", "O mesmo do anterior, com menos passos nos modelos neurais."]];
  const radios = modes.map(([key, title, text]) => el("label.check", { style: "align-items:start" },
    el("input", { type: "radio", name: "mode", value: key, checked: key === "PRODUCTION"}),
    el("span", {}, el("strong", {}, title), el("br"), el("span.soft", {}, text))));
  const genre = el("select", {}, games.map((g) => new Option(g.title, g.name)));
  const style = el("select", {}, [["pixel_art", "Pixel art"], ["anime", "Anime"], ["flat", "Flat"], ["painted", "Pintura"]].map(([v, t]) => new Option(t, v)));
  const size = el("select", {}, new Option("Do jogo", ""), ...[64, 96, 128, 192, 256].map((s) => new Option(`${s} px`, s)));
  const boxes = el("div", { style: "display:grid;gap:12px;max-height:300px;overflow:auto;margin-top:8px" });
  const count = el("span.soft");
  const tell = () => { count.textContent = ` (${boxes.querySelectorAll("input:checked").length})`; };
  const fill = () => {
    const wanted = new Set(games.find((g) => g.name === genre.value).animations);
    boxes.replaceChildren(...Object.entries(groups()).map(([title, members]) => [title, members.filter((m) => wanted.has(m) || genre.value === "luta" && title === "Luta")])
      .filter(([, members]) => members.length).map(([title, members]) => el("fieldset", {}, el("legend", {}, title),
        members.map((m) => el("label.check", {}, el("input", { type: "checkbox", value: m, checked: wanted.has(m) }), name(m))))));
    tell();
  };
  genre.value = games.some((g) => g.name === "luta") ? "luta" : games[0].name;
  genre.onchange = fill;
  boxes.onchange = tell;
  fill();
  const options = el("div", { style: "display:grid;gap:14px" },
    el("div.row", {}, el("label", {}, "Tipo de jogo", genre), el("label", {}, "Estilo", style), el("label", {}, "Tamanho", size)),
    el("details", {}, el("summary", {}, "Animações", count), boxes));
  const picker = physiquePicker(caps);
  const stage = el("select", {}, games.filter((g) => g.painted).map((g) => new Option(g.title, g.name)));
  stage.value = "luta";
  const role = el("select", {}, new Option("Herói", "hero"), new Option("Inimigo comum", "enemy"), new Option("Chefe", "boss"));
  const part = el("label", { hidden: true }, "Papel no jogo", role);
  stage.onchange = () => { part.hidden = stage.value === "luta"; };
  const looks = el("div", { hidden: true, style: "display:grid;gap:12px" },
    el("div.row", {}, el("label", {}, "Jogo do personagem", stage), part), picker.fields);
  for (const radio of radios) radio.onchange = () => {
    options.hidden = $("input", radio).value === "CONSISTENT";
    looks.hidden = !options.hidden;
  };
  const go = button("Gerar animações", async (node) => {
    const animations = [...boxes.querySelectorAll("input:checked")].map((b) => b.value);
    const mode = $("input[name=mode]:checked", node.closest("section")).value;
    if (mode !== "CONSISTENT" && !animations.length) throw new Error("Escolha pelo menos uma animação");
    await follow(await api(`/characters/${self.id}/animations`, {
      animations: mode === "CONSISTENT" ? null : animations, mode,
      genre: mode === "CONSISTENT" ? stage.value : genre.value,
      style: mode === "CONSISTENT" ? "anime" : style.value,
      size: mode === "CONSISTENT" || !size.value ? null : Number(size.value),
      ...(mode === "CONSISTENT" ? { ...picker.values(), role: stage.value === "luta" ? "hero" : role.value } : {}),
    }), (job) => { node.textContent = `${Math.round(job.progress * 100)}% ${job.message || "Na fila"}`; });
    node.textContent = "Montando o pacote";
    await follow(await api(`/characters/${self.id}/compile`, {}));
    await done();
  }, "button.primary");
  go.disabled = self.spec.status !== "locked";
  return el("section.plate", {}, el("h2", {}, "Gerar"),
    self.spec.status !== "locked" && el("p.note", {}, "Aprove a identidade na etapa Revisar antes de gerar."),
    el("div", { style: "display:grid;gap:10px" }, radios),
    looks, options, el("div.bar", {}, go));
}

async function openLab(self, body, options) {
  const place = el("div");
  body.append(place);
  const lab = new Lab(place, self.id, { groups: groups(), ...options });
  await lab.load(sessionStorage.clip);
  place.addEventListener("click", () => { if (lab.kind === "clip") sessionStorage.clip = lab.id; });
  return lab;
}

async function stepAnimate(self, body) {
  const { id } = self;
  const validation = await api(`/characters/${id}/validate`).catch((error) => {
    if (error.status !== 404) throw error;
    return null;
  });
  const ready = validation?.passed === true;
  if (validation && !ready) body.append(el("p.bad", {},
    `Pacote com problemas: ${validation.problems.join("; ")}`));
  const assets = (await api(`/characters/${id}/assets`)).filter((a) => a.task === "character_animation");
  if (!ready && assets.length) {
    body.append(el("p.note", {}, "Há sprites prontos que ainda não estão no pacote. "), el("div.bar", {}, button("Montar pacote", async () => {
      await follow(await api(`/characters/${id}/compile`, {}));
      await self.reload();
    }, "button.primary")));
  }
  if (ready) {
    const lab = await openLab(self, body, {});
    body.append(el("div.bar", {},
      self.own && lab.manifest.recipe.mode !== "CONSISTENT" && button("Refazer esta animação", async (node) => {
        if (lab.kind !== "clip") throw new Error("Escolha uma animação");
        await follow(await api(`/characters/${id}/animations/${lab.move}/regenerate`, {}), (j) => { node.textContent = `Refazendo ${Math.round(j.progress * 100)}%`; });
        await follow(await api(`/characters/${id}/compile`, {}));
        await self.reload();
      }),
      assets[0] && el("a.button", { href: `/v1/assets/${assets[0].asset_id}/play`, target: "_blank", rel: "noopener" }, "Jogar no teclado"),
      ...[["plataforma", "Fase de plataforma"], ["tiro", "Fase de tiro"], ["corrida_infinita", "Corrida sem fim"], ["rpg_turnos", "Batalha por turnos"]].map(([genre, label]) =>
        el("a.button", { href: `/v1/characters/${id}/level.html?genre=${genre}`, target: "_blank", rel: "noopener" }, label))));
    if (assets.length > 1) body.append(comparePanel(assets, lab));
  }
  if (self.own) body.append(generator(self, self.reload));
  else if (!ready && !assets.length) body.append(el("p.soft", {}, "Este personagem ainda não tem animações."));
}

function comparePanel(assets, lab) {
  const out = el("div", { style: "display:grid;gap:12px;margin-top:12px" });
  const run = button("Comparar a animação aberta", async () => {
    const versions = [];
    for (const a of assets) {
      const meta = await api(`/assets/${a.asset_id}`);
      if (meta.frames.some((f) => f.animation === lab.move)) versions.push(meta);
      if (versions.length === 2) break;
    }
    if (versions.length < 2) throw new Error(`${name(lab.move)} só tem uma versão`);
    await compare(out, lab.move, versions[1], versions[0]);
  });
  return el("details", {}, el("summary", {}, "Comparar com a versão anterior"), el("div.bar", { style: "margin-top:10px" }, run), out);
}

async function stepCombat(self, body) {
  try {
    await openLab(self, body, { editing: true });
  } catch (error) {
    if (error.status !== 404) throw error;
    body.replaceChildren(el("p.note", {}, "Gere as animações primeiro. Os dados de combate nascem com elas."));
  }
}

// --- export ----------------------------------------------------------------------------------
async function stepExport(self, body) {
  const { id } = self;
  const manifest = await api(`/characters/${id}/manifest`).catch((e) => { if (e.status !== 404) throw e; return null; });
  const make = button(manifest ? "Montar de novo" : "Montar pacote", async () => {
    const { result } = await follow(await api(`/characters/${id}/compile`, {}));
    say(result.written ? `${result.written} arquivos novos, ${result.kept} mantidos.` : "Nada mudou no pacote.");
    await self.reload();
  }, manifest ? "button" : "button.primary");
  if (!manifest) {
    body.append(el("p.note", {}, "O pacote ainda não foi montado."), el("div.bar", {}, make));
    return;
  }
  const [check, pending] = await Promise.all([
    api(`/characters/${id}/validate`), self.own ? api(`/characters/${id}/pending`) : { changed: [], invalidate: [] }]);
  const size = manifest.files.reduce((sum, f) => sum + f.bytes, 0);
  const engines = contracts.adapters.map((a) => el("article.plate", {}, el("h2", {}, a.title),
    el("p.soft", {}, a.verified),
    el("div", {}, el("a.button", { href: `/v1/characters/${id}/export/${a.name}`, download: "" }, "Baixar .zip"))));
  body.append(
    pending.changed.length ? el("p.note", {}, `A ficha mudou depois do pacote (${pending.changed.map(name).join(", ")}). Refaça: ${pending.invalidate.map(name).join(", ")}.`) : "",
    el("section", { style: "display:grid;gap:14px" }, el("h2", {}, "Levar para a engine"), el("div.engines", {}, engines)),
    el("section.plate", {}, el("div.bar", {}, el("h2", {}, "Pacote"), el("span.end"), make),
      el(check.passed ? "p.good" : "p.bad", {}, check.passed ? "Conferido: contratos, arquivos, áreas, eventos e estados estão certos." : check.problems.join("; ")),
      el("dl.facts", {}, [["Animações", manifest.animations.length], ["Efeitos", manifest.vfx.length],
        ["Arquivos", `${manifest.files.length} (${(size / 2 ** 20).toFixed(1)} MB)`], ["Modelo", manifest.recipe.model],
        ["Semente", manifest.recipe.seed], ["Identificação", manifest.content_hash.slice(0, 23)]].flatMap(([k, v]) => [el("dt", {}, k), el("dd.num", {}, String(v))]))));
}

// --- queue and settings ----------------------------------------------------------------------
function jobTable(jobs, characters) {
  const names = Object.fromEntries(characters.map((c) => [c.character_id, c.name]));
  return el("div.scroll", {}, el("table", {}, el("tbody", {}, jobs.map((job) => {
    const kind = job.request.kind || job.request.task;
    const owner = job.request.character_id;
    const failed = job.status === "failed";
    return el("tr", {}, el("td", {}, TASKS[kind] || name(kind)),
      el("td", {}, owner ? el("a", { href: `#/forja/${owner}/animar` }, (names[owner] || owner).slice(0, 50)) : (job.request.prompt || "").slice(0, 50)),
      el("td", {}, el(failed ? "span.bad" : "span", {}, failed ? job.error : STAGES[job.stage] || STAGES[job.status] || job.stage),
        !job.finished_at && el("progress", { max: 1, value: job.progress })),
      el("td.soft", {}, when(job.created_at)),
      el("td", {}, !job.finished_at ? button("Cancelar", async () => { await api(`/jobs/${job.id}`, undefined, "DELETE"); })
        : ["failed", "cancelled"].includes(job.status) ? button("Tentar de novo", async () => { await api(`/jobs/${job.id}/retry`, {}); }) : null));
  }))));
}

async function queue() {
  const [jobs, characters] = await Promise.all([api("/jobs?limit=60"), api("/characters")]);
  view.replaceChildren(el("h1", {}, "Fila"), jobs.length ? jobTable(jobs, characters) : el("p.soft", {}, "Nenhuma tarefa ainda."));
}

async function settings() {
  const system = await api("/system");
  const rows = caps.backends.filter((b) => b.name !== "mock").map((b) => el("tr", {}, el("td", {}, ({ procedural: "Desenho por código", kit: "Lutador anime pronto" })[b.name] || b.name),
    el(b.ready ? "td.good" : "td.soft", {}, b.ready ? "Pronto" : b.reason || "Não instalado"), el("td.soft", {}, b.neural ? "rede neural" : "sem placa de vídeo")));
  view.replaceChildren(el("h1", {}, "Ajustes"),
    el("div.two", {},
      el("section.plate", {}, el("h2", {}, "Motores de imagem"), el("div.scroll", {}, el("table", {}, el("tbody", {}, rows)))),
      el("section.plate", {}, el("h2", {}, "Este computador"),
        el("dl.facts", {}, [["Processador", `${system.cores} núcleos`], ["Memória", system.memory_gb ? `${system.memory_gb} GB` : "desconhecida"],
          ["Placa de vídeo", system.gpu ? `${system.gpu} (${system.vram_gb} GB)` : "sem CUDA"], ["Disco livre", `${system.disk_free_gb} GB`],
          ["Leitura de Card", system.card_reader ? "pronta" : "instale o extra cards"], ["Perfil", system.profile]].flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])),
        el("p.soft", {}, system.advice))),
    el("section.plate", {}, el("h2", {}, "Para programadores"), el("div.bar", {},
      el("a.button", { href: "/docs", target: "_blank", rel: "noopener" }, "Documentação da API"),
      el("a.button", { href: "/v1/metrics", target: "_blank", rel: "noopener" }, "Métricas"),
      el("a.button", { href: "/v1/contracts", target: "_blank", rel: "noopener" }, "Contratos"))));
}

// --- router ----------------------------------------------------------------------------------
async function route() {
  const [page = "", id, step] = location.hash.replace(/^#\/?/, "").split("/");
  for (const a of document.querySelectorAll("#rail a:not(.brand)")) {
    if (a.hash.replace(/^#\/?/, "") === page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  const workshop = page === "oficina";
  $("#workshop").hidden = !workshop;
  view.hidden = workshop;
  if (workshop) { window.dispatchEvent(new Event("resize")); return; }
  try {
    if (page === "aprendizado") await learning(view);
    else if (page === "forja") await (id ? character(decodeURIComponent(id), step) : characters());
    else await ({ fila: queue, ajustes: settings, anatomia: () => anatomy(view), pesquisa: () => explore(view), acervo: () => library(view), fases: () => levels(view),
      exportar: () => deliver(view, contracts), integracao: () => integrate(view, contracts) }[page] || dashboard)();
  } catch (error) {
    view.replaceChildren(el("h1", {}, "Não deu certo"), el("p.bad", {}, error.message), el("div", {}, el("a.button", { href: "#/" }, "Voltar ao painel")));
  }
}

function listen() {
  const live = new Map();
  const events = new EventSource("/v1/events");
  events.addEventListener("job", (e) => {
    const job = JSON.parse(e.data).data;
    if (job.finished_at) live.delete(job.id);
    else live.set(job.id, job);
    const now = [...live.values()].find((j) => j.status === "running") || [...live.values()][0];
    $("#waiting").hidden = !live.size;
    $("#waiting").textContent = live.size;
    $("#now").hidden = !now;
    if (now) {
      $("#now span").textContent = now.message || "Na fila";
      $("#now progress").value = now.progress;
    }
    if (location.hash === "#/fila" && (job.finished_at || job.status === "queued" || !job.progress)) queue().catch(() => {});
  });
}

(async () => {
  try {
    [caps, contracts] = await Promise.all([api("/capabilities"), api("/contracts")]);
    learn(Object.fromEntries(caps.animation_info.map((a) => [a.name, a.label])));
    listen();
    window.addEventListener("hashchange", route);
    await route();
  } catch (error) {
    view.replaceChildren(el("h1", {}, "Sem conexão"), el("p.bad", {}, error.message));
  }
})();
