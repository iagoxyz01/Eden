import { api, el, say, send } from "./lib.js";

const count = score => score.hits.reduce((a, b) => a + b, 0);
const badge = (title, value) => el("div.l-stat", {}, el("small", {}, title), el("strong", {}, value));
const label = num => num ? "v" + num : "Sem modelo";

export async function learning(view) {
  const root = el("section.practice");
  view.replaceChildren(root);
  const rounds = el("select", { id: "learn-rounds", "aria-label": "Rodadas" },
    [1, 2, 3, 4, 5].map(n => new Option(n + (n === 1 ? " rodada" : " rodadas"), n, false, n === 3)));
  const start = el("button.primary", { id: "learn-start" }, "Iniciar treino");
  const cancel = el("button", { id: "learn-stop" }, "Interromper");
  const undo = el("button", { id: "learn-undo" }, "Restaurar anterior");
  const use = el("input", { type: "checkbox", id: "learn-use" });
  const auto = el("input", { type: "checkbox", id: "learn-auto" });
  const progress = el("progress", { max: 1, value: 0, "aria-label": "Progresso do treino" });
  const status = el("p", { role: "status", id: "learn-state" });
  const warning = el("p.bad", { role: "alert" });
  const note = el("p.soft");
  const stats = el("div.l-stats");
  const last = el("section.plate");
  const history = el("div.l-history");
  const file = el("input", { type: "file", accept: ".png,.webp,.jpg,.jpeg", id: "learn-image" });
  const canvas = el("canvas", { width: 16, height: 16, "aria-label": "Silhueta vista pela rede" });
  const guess = el("div", { role: "status", id: "learn-result" }, "Escolha um sprite de corpo inteiro.");
  const test = el("section.plate", {}, el("h2", {}, "Testar uma imagem"),
    el("div.l-test", {}, canvas, guess), el("label", {}, "PNG, WebP ou JPEG", file),
    el("p.soft", {}, "Use fundo transparente ou liso. Este teste não grava a imagem nem a usa para treinar."));
  for (const node of [start, use, auto, undo, rounds]) node.disabled = true;
  cancel.hidden = undo.hidden = true;
  root.append(
    el("div", {}, el("p.l-tag", {}, "EDEN / VISÃO LOCAL"), el("h1", {}, "Aprendizado"),
      el("p.soft", {}, "A Eden desenha exemplos, aprende a reconhecer a forma do corpo e testa cada versão em silhuetas separadas.")),
    stats,
    el("div.two.left", {},
      el("div.l-stack", {},
        el("section.plate", {}, el("h2", {}, "Treino na CPU"),
          el("div.l-controls", {}, rounds, start, cancel), progress, status, warning,
          el("label.check", {}, use, "Sugerir corpo na revisão dos cards"),
          el("label.check", {}, auto, "Treinar automaticamente após 8 resultados distintos"),
          note, undo), test),
      el("div.l-stack", {}, last, el("section.plate", {}, el("h2", {}, "Histórico de treino"), history))),
    el("p.soft", {}, "A rede classifica silhuetas de sprites isolados. O desenho continua a cargo do motor escolhido. O treino só usa exemplos sintéticos da Eden e não envia arquivos para a internet."));
  let busy = false, timer = 0, serial = 0, lastHistory = "";
  function draw(report) {
    const { active, previous, running, blocked, classes, per_class: checks } = report;
    const recent = report.history[0];
    stats.replaceChildren(badge("Modelo em uso", label(active)), badge("Silhuetas na memória", report.samples),
      badge("Rodadas concluídas", recent?.version || 0), badge("Tipos de corpo", classes.length));
    cancel.hidden = !running;
    start.hidden = running;
    for (const control of [start, use, auto, rounds, undo]) control.disabled = busy || running || blocked;
    undo.hidden = !previous;
    undo.textContent = "Restaurar " + label(previous);
    use.checked = report.enabled;
    auto.checked = report.automatic;
    note.textContent = report.automatic
      ? report.seen + " de " + report.trigger + " resultados nesta sessão. A próxima rodada usa novos exemplos sintéticos."
      : "As rodadas priorizam as classes com mais erros ou respostas em branco.";
    progress.value = report.progress;
    status.textContent = report.message + (running ? " · " + Math.round(report.progress * 100) + "%" : "");
    warning.textContent = report.error || "";
    warning.hidden = !report.error;
    const signature = JSON.stringify([active, report.history]);
    if (lastHistory === signature) return;
    lastHistory = signature;
    if (!recent) {
      last.replaceChildren(el("h2", {}, "Primeiro treino"),
        el("p", {}, "Comece com três rodadas. A rede aprende com humanos, slimes, fantasmas, morcegos e quadrúpedes."),
        el("p.soft", {}, "Os objetos servem como contraexemplos. Se a imagem for ambígua, a Eden pode deixar o campo em branco."));
      history.replaceChildren(el("p.soft", {}, "As comparações aparecem após a primeira rodada."));
      return;
    }
    const score = recent.candidate;
    const total = checks * classes.length;
    const summary = count(score) + " de " + total + " personagens reconhecidos";
    last.replaceChildren(el("p.l-tag", {}, "CANDIDATA V" + recent.version + " / VALIDAÇÃO SINTÉTICA"),
      el("h2", {}, summary),
      el("p", { className: recent.accepted ? "good" : "soft" }, recent.reason),
      ...(recent.previous ? [el("p.soft", {}, "Versão em uso antes da rodada · " +
        count(recent.previous) + " acertos nas mesmas imagens.")] : []),
      ...classes.map((name, i) => el("div.l-bar", {},
        el("span", {}, name), el("div.meter", {}, el("i", { style: "width:" + (score.hits[i] * 100 / checks) + "%" })),
        el("span", {}, score.hits[i] + " / " + checks))),
      el("p.soft", {}, score.mistakes + (score.mistakes === 1 ? " erro · " : " erros · ") + score.missed + " sem resposta · " +
        score.false_positives + " de " + checks + " objetos confundidos com personagens"),
      recent.focus.length ? el("p.soft", {}, "Reforço desta rodada em " + recent.focus.join(", ") + ".") : "");
    history.replaceChildren(...report.history.map(r => el("div.l-event", {},
      el("strong", {}, label(r.version)), el("span", {}, count(r.candidate) + "/" + total + " acertos · " + r.samples + " exemplos"),
      el("span", { className: r.accepted ? "good" : "soft", title: r.reason }, r.accepted ? "Adotada" : "Recusada"))));
  }
  async function refresh(path = "", body) {
    const request = ++serial;
    clearTimeout(timer);
    busy = Boolean(path);
    if (busy) for (const node of [start, cancel, undo, auto, use]) node.disabled = true;
    try {
      const report = await api("/learning" + path, body);
      if (request !== serial || !root.isConnected) return;
      busy = false;
      cancel.disabled = false;
      draw(report);
      if (report.running || report.automatic) {
        timer = setTimeout(() => { if (root.isConnected && !view.hidden) refresh(); }, report.running ? 600 : 5000);
      }
    } catch (err) {
      if (!root.isConnected || request !== serial) return;
      busy = false;
      warning.textContent = err.message;
      warning.hidden = false;
      if (path) { say(err.message, true); await refresh(); }
      else status.textContent = "Abra a página novamente para tentar outra vez.";
    }
  }
  start.onclick = () => refresh("/train", { rounds: Number(rounds.value) });
  cancel.onclick = () => refresh("/cancel", {});
  undo.onclick = () => refresh("/rollback", {});
  auto.onchange = use.onchange = () => refresh("/options", { enabled: use.checked, automatic: auto.checked });
  file.onchange = async () => {
    const image = file.files[0];
    if (!image) return;
    file.disabled = true;
    const pen = canvas.getContext("2d");
    pen.clearRect(0, 0, canvas.width, canvas.height);
    try {
      const result = await send("/learning/inspect", image);
      if (result.pixels.length) {
        pen.fillStyle = "#ffca93";
        result.pixels.forEach((a, i) => {
          pen.globalAlpha = a / 255;
          pen.fillRect(i % result.side, Math.floor(i / result.side), 1, 1);
        });
      }
      guess.textContent = !result.version ? "Treine um modelo antes de classificar." :
        result.body ? label(result.version) + " sugere " + result.body + "." : "Sem sugestão segura para esta imagem.";
    } catch (err) { guess.textContent = err.message; }
    finally { file.disabled = false; file.value = ""; }
  };
  await refresh();
}
