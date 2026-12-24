// What leaves the studio: packages for an engine, and how an engine asks for them by itself.
import { api, el, follow, name, say } from "./lib.js";

const TASKS = { character_animation: "Animações", fighter: "Lutador", object: "Objeto", vfx: "Efeito", ui: "Interface", background: "Cenário", tileset: "Tiles", sprite: "Sprite" };
let format = "generic";

const guard = (button, work) => {
  button.onclick = async () => {
    button.disabled = true;
    try { await work(); } catch (error) { say(error.message, true); }
    button.disabled = false;
  };
  return button;
};
const button = (text, work, kind = "button") => guard(el(kind, { type: "button" }, text), work);

export async function deliver(view, { adapters }) {
  const [characters, assets] = await Promise.all([api("/characters"), api("/assets?limit=200")]);
  const again = () => deliver(view, { adapters });
  const compile = async (c) => {
    const { result } = await follow(await api(`/characters/${c.character_id}/compile`, {}));
    const check = await api(`/characters/${c.character_id}/validate`);
    say(check.passed ? `${c.name}: pacote conferido, ${result.written} arquivos novos.` : `${c.name}: ${check.problems.join("; ")}`, !check.passed);
  };
  const picks = el("fieldset", {}, el("legend", {}, "Formato do pacote"), adapters.map((a) => {
    const radio = el("input", { type: "radio", name: "format", value: a.name, checked: a.name === format });
    radio.onchange = () => { format = a.name; again(); };
    return el("label.check", {}, radio, a.title);
  }));
  const drawn = new Set(assets.map((a) => a.character_id).filter(Boolean));
  const rows = characters.map((c) => {
    const id = encodeURIComponent(c.character_id);
    const possible = c.compiled || drawn.has(c.character_id);
    return el("tr", {},
      el("td", {}, el("a", { href: `#/forja/${id}/exportar` }, c.name || c.character_id)),
      el(c.compiled ? "td.good" : "td.soft", {}, c.compiled ? "Pacote montado" : possible ? "Desenhado, falta montar" : "Falta desenhar"),
      el("td", {}, el("div.bar", {},
        c.compiled && el("a.button", { href: `/v1/characters/${id}/export/${format}`, download: "" }, "Baixar .zip"),
        possible ? button(c.compiled ? "Montar de novo" : "Montar", async () => { await compile(c); await again(); })
          : el("a.button", { href: `#/forja/${id}/animar` }, "Desenhar"))));
  });
  const waiting = characters.filter((c) => !c.compiled && drawn.has(c.character_id));
  const others = assets.filter((a) => !a.character_id);
  view.replaceChildren(el("h1", {}, "Exportar"),
    picks, el("p.soft", {}, adapters.find((a) => a.name === format).verified),
    el("section", { style: "display:grid;gap:14px" }, el("h2", {}, "Personagens"),
      rows.length ? el("div.scroll", {}, el("table", {}, el("tbody", {}, rows))) : el("p.soft", {}, "Nenhum personagem ainda."),
      waiting.length > 1 && el("div", {}, button(`Montar os ${waiting.length} que faltam`, async () => {
        for (const c of waiting) await compile(c);
        await again();
      }, "button.primary"))),
    others.length ? el("section", { style: "display:grid;gap:14px" }, el("h2", {}, "Objetos, efeitos e cenários"),
      el("p.soft", {}, "Saem em PNG com o JSON dos quadros, e com os arquivos para Godot e Unity."),
      el("div.scroll", {}, el("table", {}, el("tbody", {}, others.map((a) => el("tr", {}, el("td", {}, (a.name || a.asset_id).slice(0, 70)),
        el("td.soft", {}, TASKS[a.task] || name(a.task)),
        el("td", {}, el("a.button", { href: `/v1/assets/${a.asset_id}/zip`, download: "" }, "Baixar .zip")))))))) : "");
}

const code = (text) => {
  const copy = button("Copiar", async () => { await navigator.clipboard.writeText(text); say("Copiado."); });
  return el("div.code", {}, el("pre", {}, el("code", {}, text)), copy);
};

export async function integrate(view, { adapters, contracts }) {
  const home = location.origin;
  const samples = {
    Python: `from spriteforge.client import SpriteForgeClient

forge = SpriteForgeClient("${home}")
folder = forge.make(
    "lutadora de fogo com espada",       # o personagem, em texto
    "assets/lutadora",                   # onde os arquivos ficam
    adapter="generic",                   # ou ${adapters.filter((a) => a.name !== "generic").map((a) => a.name).join(", ")}
    on_progress=lambda job: print(job["progress"], job["message"]),
)`,
    "C++": `#include "spriteforge.hpp"          // C++17, um arquivo, sem dependências

spriteforge::Client forge("${home}");
auto done = forge.make("lutadora de fogo com espada", "lutadora", "meu-jogo", "adam",
    [](const spriteforge::Json& job) {      // chamado a cada mudança
      std::printf("%3.0f%%\\n", job["progress"].number() * 100);
      return true;                          // false cancela
    });
forge.sync("lutadora", "meu-jogo", "adam"); // depois, traz só o que mudou`,
    HTTP: `curl -X POST ${home}/v1/characters -H "Content-Type: application/json" \\
     -d '{"id": "lutadora", "text": "lutadora de fogo com espada"}'
curl -X POST ${home}/v1/characters/lutadora/approve-spec -H "Content-Type: application/json" -d '{}'
curl -X POST ${home}/v1/characters/lutadora/animations -H "Content-Type: application/json" -d '{"mode": "CONSISTENT"}'
curl ${home}/v1/jobs/ID_DA_TAREFA          # progresso, até "succeeded"
curl -X POST ${home}/v1/characters/lutadora/compile -H "Content-Type: application/json" -d '{}'
curl -o lutadora.zip ${home}/v1/characters/lutadora/export/generic`,
    Terminal: `spriteforge fighter "lutadora de fogo com espada" --backend kit
spriteforge play ID_DO_ASSET
spriteforge asset sync ID_DO_PERSONAGEM --out meu-jogo --engine adam --watch   # importa cada mudança`,
  };
  const shown = el("div", {}, code(samples.Python));
  const tabs = el("div.tabs", { role: "tablist" }, Object.keys(samples).map((key) => {
    const tab = el("button", { type: "button", role: "tab", "aria-selected": String(key === "Python") }, key);
    tab.onclick = () => {
      for (const t of tabs.children) t.setAttribute("aria-selected", String(t === tab));
      shown.replaceChildren(code(samples[key]));
    };
    return tab;
  }));

  const result = el("dl.facts");
  const test = button("Testar a ligação", async () => {
    const lines = [];
    const step = async (label, work) => {
      const start = performance.now();
      let text, good = true;
      try { text = await work(); } catch (error) { text = error.message; good = false; }
      lines.push(el("dt", {}, label), el(good ? "dd.good" : "dd.bad", {}, `${text} (${Math.round(performance.now() - start)} ms)`));
      result.replaceChildren(...lines);
    };
    await step("Servidor", async () => { const h = await api("/health"); return `responde, versão ${h.version}`; });
    await step("Formatos", async () => `${(await api("/contracts")).adapters.length} disponíveis`);
    const ready = (await api("/characters")).find((c) => c.compiled);
    if (!ready) { lines.push(el("dt", {}, "Pacote"), el("dd.soft", {}, "Nenhum montado ainda, monte um em Exportar")); result.replaceChildren(...lines); return; }
    const path = `/characters/${encodeURIComponent(ready.character_id)}`;
    await step("Pacote", async () => { const m = await api(`${path}/manifest`); return `${ready.name}: ${m.animations.length} animações, ${m.files.length} arquivos`; });
    await step("Conferência", async () => { const v = await api(`${path}/validate`); if (!v.passed) throw new Error(v.problems.join("; ")); return "contratos, arquivos, áreas e estados certos"; });
  }, "button.primary");

  const log = el("ol.log", { "aria-live": "polite" }, el("li.soft", {}, "Nenhum aviso desde que esta tela abriu."));
  const stream = new EventSource("/v1/events");
  stream.addEventListener("job", (e) => {
    if (!log.isConnected) { stream.close(); return; }
    const job = JSON.parse(e.data).data;
    if (!log.dataset.live) { log.dataset.live = "1"; log.replaceChildren(); }
    log.prepend(el("li", {}, el("b.num", {}, new Date().toLocaleTimeString("pt-BR")), ` ${job.status} ${Math.round(job.progress * 100)}% ${job.message || ""}`));
    while (log.children.length > 40) log.lastChild.remove();
  });
  window.addEventListener("hashchange", () => stream.close(), { once: true });

  view.replaceChildren(el("h1", {}, "Integração"),
    el("p", {}, "A engine pede um personagem, acompanha o progresso e recebe os arquivos sem abrir esta tela. O endereço é ", el("b", {}, `${home}/v1`), "."),
    el("div.two", {},
      el("div", { style: "display:grid;gap:14px;min-width:0" }, el("h2", {}, "Pedir um personagem"), tabs, shown,
        el("div.bar", {}, el("a.button", { href: "/v1/sdk/python", download: "spriteforge_client.py" }, "Baixar o SDK em Python"),
          el("a.button", { href: "/v1/sdk/cpp", download: "spriteforge.hpp" }, "Baixar o SDK em C++"),
          el("a.button", { href: "/docs", target: "_blank", rel: "noopener" }, "Todas as rotas")),
        el("h2", {}, "Avisos ao vivo"), el("p.soft", {}, "O que a engine recebe em ", el("b", {}, "/v1/events"), " enquanto um personagem é desenhado."), log),
      el("div", { style: "display:grid;gap:18px" },
        el("section.plate", {}, el("h2", {}, "Ligação"), test, result),
        el("section.plate", {}, el("h2", {}, "Formatos"), adapters.map((a) => el("div", {}, el("h3", {}, a.title), el("p.soft", {}, a.verified)))),
        el("section.plate", {}, el("h2", {}, "Contratos"), el("p.soft", {}, "Cada arquivo do pacote segue um destes esquemas JSON."),
          el("ul.links", {}, contracts.map((c) => el("li", {}, el("a", { href: `/v1/contracts/${c}`, target: "_blank", rel: "noopener" }, c))))))));
}
