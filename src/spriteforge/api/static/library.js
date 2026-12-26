// The collection: documents to search, pictures to look at, files allowed for training, and models.
import { api, el, say, send } from "./lib.js";

const PURPOSES = {
  knowledge: ["Consulta", "Textos para pesquisar. Ler um PDF não treina a IA."],
  reference: ["Referência", "Imagens para olhar durante a criação. Não entram em treino."],
  training: ["Treino", "Só o que tem licença que permite treinar entra no conjunto."],
};
const TOPICS = { anatomy: "Anatomia", animation: "Animação", pose: "Poses", sprites: "Folha de sprites", model_sheet: "Model sheet", effects: "Efeitos", engine: "Engine", style: "Estilo", other: "Outro" };
const KINDS = { pdf: "PDF", json: "JSON", text: "Texto", image: "Imagem" };
const LICENSES = { "own-work": "Fiz eu mesmo", commissioned: "Encomendei e paguei" };
let shown = "all";
let chosen = null;

const size = (n) => (n > 1e6 ? `${(n / 1e6).toFixed(1).replace(".", ",")} MB` : `${Math.ceil(n / 1000)} KB`);

export async function library(view) {
  const { items, licenses, models, trained } = await api("/library");
  const again = () => library(view);
  const run = (work) => async () => { try { await work(); } catch (error) { say(error.message, true); } };

  const input = el("input", { type: "file", multiple: true, accept: ".pdf,.png,.jpg,.jpeg,.webp,.json,.txt,.md" });
  const zone = el("label.drop", {}, el("strong", {}, "Solte arquivos aqui"), "PDF, PNG, JPG, WEBP, JSON ou texto, até 100 MB cada", input);
  const take = async (files) => {
    let last = null;
    for (const file of files) {
      zone.firstChild.textContent = `Guardando ${file.name}`;
      try { last = await send("/library", file); } catch (error) { say(`${file.name}: ${error.message}`, true); }
    }
    if (last) chosen = last.id;
    await again();
  };
  input.onchange = () => take(input.files);
  zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("over"); };
  zone.ondragleave = () => zone.classList.remove("over");
  zone.ondrop = (e) => { e.preventDefault(); take(e.dataTransfer.files); };

  const answers = el("div");
  const words = el("input", { type: "search", placeholder: "ex.: centro de gravidade no chute", "aria-label": "Pesquisar nos documentos" });
  const ask = el("form", {}, el("div.bar", {}, el("div", { style: "flex:1" }, words), el("button", {}, "Pesquisar")));
  ask.onsubmit = (e) => {
    e.preventDefault();
    run(async () => {
      const found = await api(`/library/search?q=${encodeURIComponent(words.value)}`);
      answers.replaceChildren(...(found.length ? found.map((f) => el("div.quote", {}, el("p", {}, f.text),
        el("a.soft", { href: `/v1/library/${f.item}/file#page=${f.page}`, target: "_blank", rel: "noopener" }, `${f.title}, página ${f.page}`)))
        : [el("p.soft", {}, "Nenhum documento tem todas essas palavras.")]));
    })();
  };

  const list = items.filter((i) => shown === "all" || i.purpose === shown);
  const tabs = el("div.tabs", { role: "tablist" }, [["all", "Tudo"], ...Object.entries(PURPOSES).map(([k, [t]]) => [k, t])].map(([key, text]) => {
    const count = key === "all" ? items.length : items.filter((i) => i.purpose === key).length;
    const tab = el("button", { type: "button", role: "tab", "aria-selected": String(shown === key) }, `${text} (${count})`);
    tab.onclick = () => { shown = key; again(); };
    return tab;
  }));
  const shelf = el("div.shelf", {}, list.map((item) => {
    const card = el("button", { type: "button", "aria-pressed": String(item.id === chosen) },
      item.kind === "image" ? el("img", { src: `/v1/library/${item.id}/file?small=true`, alt: "", loading: "lazy" }) : el("span.kind", {}, KINDS[item.kind]),
      el("span", {}, item.title));
    card.onclick = () => { chosen = item.id; again(); };
    return card;
  }));
  const ready = items.filter((i) => i.purpose === "training" && !i.problems.length);
  const open = items.find((i) => i.id === chosen);

  view.replaceChildren(
    el("h1", {}, "Acervo"),
    el("div.two", {},
      el("div", { style: "display:grid;gap:18px;min-width:0" }, tabs,
        shown !== "all" && el("p.soft", {}, PURPOSES[shown][1]),
        list.length ? shelf : el("p.soft", {}, "Nada guardado aqui ainda."),
        shown === "training" && ready.length > 0 && el("div", {}, el("a.button", { href: "/v1/library/training-set", download: "" }, `Baixar conjunto de treino (${ready.length})`)),
        el("h2", {}, "Pesquisar nos documentos"), ask, answers),
      el("div", { style: "display:grid;gap:18px" }, zone, open && details(open))),
    el("section", { style: "display:grid;gap:8px" }, el("h2", {}, "Modelos e pesos"),
      el("p.soft", {}, trained.length ? "" : "A rede de silhuetas é treinada localmente no painel Aprendizado. Os desenhos prontos foram pintados com o Animagine XL 4.0, e os modelos abaixo são de outras equipes."),
      el("div.scroll", {}, el("table", {}, el("tbody", {}, models.filter((m) => m.backend !== "mock").map((m) => el("tr", {}, el("td", {}, m.model_id),
        el("td.soft", {}, m.license), el(`td.${m.commercial_use ? "good" : "bad"}`, {}, m.commercial_use ? "Pode em jogo vendido" : "Não usar em jogo vendido"))))))));

  function details(item) {
    const field = (label, node) => el("label", {}, label, node);
    const text = (key) => el("input", { value: item[key], name: key });
    const pick = (key, options) => {
      const select = el("select", { name: key }, options.map(([v, t]) => new Option(t, v)));
      select.value = item[key];
      return select;
    };
    const tick = (key, label) => el("label.check", {}, el("input", { type: "checkbox", name: key, checked: item[key] }), label);
    const form = el("form", {},
      field("Nome", text("title")),
      el("div.row", {}, field("Para que serve", pick("purpose", Object.entries(PURPOSES).map(([k, [t]]) => [k, t]))),
        field("Assunto", pick("topic", Object.entries(TOPICS)))),
      field("De onde veio", text("source")), field("Endereço", text("source_url")), field("Autor", text("author")),
      field("Licença", pick("license", [["", "Não sei"], ...licenses.map((l) => [l, LICENSES[l] || l]), ["all-rights-reserved", "Protegido, de outra empresa"]])),
      field("Texto de crédito", text("attribution")),
      tick("training_allowed", "O autor deixa usar em treino"), tick("reviewed", "Conferi estes dados"),
      field("Anotações", el("textarea", { rows: 3, name: "notes", value: item.notes })),
      item.purpose === "training" && (item.problems.length ? el("p.note", {}, `Fora do conjunto de treino: ${item.problems.join("; ")}.`) : el("p.good", {}, "Pode entrar no conjunto de treino.")),
      el("div.bar", {}, el("button.primary", {}, "Salvar"),
        el("a.button", { href: `/v1/library/${item.id}/file`, target: "_blank", rel: "noopener" }, "Abrir"),
        el("button.plain.danger.end", { type: "button", onclick: run(async () => {
          if (!confirm(`Tirar ${item.title} do acervo? Vai para a lixeira.`)) return;
          await api(`/library/${item.id}`, undefined, "DELETE");
          chosen = null;
          await again();
        }) }, "Apagar")));
    form.onsubmit = (e) => {
      e.preventDefault();
      run(async () => {
        const body = Object.fromEntries([...form.elements].filter((n) => n.name).map((n) => [n.name, n.type === "checkbox" ? n.checked : n.value.trim()]));
        await api(`/library/${item.id}`, body, "PUT");
        say("Salvo.");
        await again();
      })();
    };
    const facts = [KINDS[item.kind], size(item.size), item.width && `${item.width} × ${item.height}`, item.pages && `${item.pages} páginas com texto`].filter(Boolean).join(", ");
    return el("section.plate", {}, el("h2", {}, item.title), el("p.soft", {}, facts),
      item.kind === "pdf" && !item.pages && el("p.note", {}, "Este PDF só tem imagens, por isso a pesquisa não encontra palavras nele."), form);
  }
}
