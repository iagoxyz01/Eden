"use strict";
// The builder: data/opcoes.json lists only what the generator can draw, and here a choice becomes text.
const Forge = (() => {
  let options = null, step = "", way = "build";
  let chosen = {}; // group -> an id, or a list of them; "outfit.colour" -> the id of a colour

  const group = (id) => options.groups.find((g) => g.id === id);
  const body = () => group("body").options.find((o) => o.id === chosen.body);
  const fits = (option) => (!option.bodies || option.bodies.includes(chosen.body)) && !option.not?.includes(chosen.body);
  const closed = (g) => g.people && body().kind === "beast";
  const offered = (g) => (closed(g) ? [] : g.options.filter(fits));
  const picked = (g) => offered(g).filter((o) => [chosen[g.id]].flat().includes(o.id));

  function words(g) {
    if (closed(g)) return [];
    const paint = options.colours.find((c) => c.id === chosen[`${g.id}.colour`]);
    const those = picked(g);
    if (!g.colour || !paint) return those.map((o) => o.words);
    const what = those.length ? those[0] : g.plain;
    return what ? [what.g ? `${what.words} ${paint[what.g]}` : what.words] : [];
  }

  function text() {
    const all = options.groups.flatMap(words).join(", ");
    return all[0].toUpperCase() + all.slice(1);
  }

  const art = (cell) => {
    const it = make("span", { className: "art" });
    it.style.backgroundPosition = `${-84 * (cell % options.across)}px ${-98 * Math.floor(cell / options.across)}px`;
    it.style.backgroundSize = `${84 * options.across}px auto`;
    return it;
  };

  function toggle(g, id) {
    if (g.many) {
      const had = chosen[g.id] || [];
      chosen[g.id] = had.includes(id) ? had.filter((x) => x !== id) : [...had, id];
    } else if (chosen[g.id] === id && !g.need) delete chosen[g.id];
    else chosen[g.id] = id;
    draw();
  }

  function button(g, option) {
    const it = make("button", { title: option.name });
    if (option.hex) {
      it.append(Object.assign(make("i"), { style: `background:${option.hex}` }));
      it.setAttribute("aria-label", option.name);
    } else {
      if (option.tones) it.append(Object.assign(make("span", { className: "orb" }), {
        style: `background:radial-gradient(circle at 45% 40%, ${[...option.tones].reverse().join(", ")})` }));
      else if (option.cell !== undefined) it.append(art(option.cell));
      it.append(option.name);
    }
    it.setAttribute("aria-pressed", [chosen[g.id]].flat().includes(option.id));
    it.dataset.pick = `${g.id} ${option.id}`;
    it.onclick = () => toggle(g, option.id);
    return it;
  }

  const palette = (g) => {
    const row = make("div", { className: "dots" });
    row.append(...options.colours.map((c) => button({ id: `${g.id}.colour` }, { id: c.id, name: `${g.colour}: ${c.m}`, hex: c.hex })));
    return row;
  };

  function draw() {
    const steps = [...new Set(options.groups.map((g) => g.tab))];
    step ||= steps[0];
    const held = document.activeElement?.dataset.pick;
    $("steps").replaceChildren(...steps.map((name) => {
      const it = make("button", { textContent: name, onclick: () => { step = name; draw(); $("forge").querySelector(".scroll").scrollTop = 0; } });
      it.setAttribute("role", "tab");
      it.setAttribute("aria-selected", name === step);
      it.classList.toggle("used", options.groups.some((g) => g.tab === name && !g.need && words(g).length));
      return it;
    }));
    $("groups").replaceChildren(...options.groups.filter((g) => g.tab === step && (offered(g).length || (g.plain && !closed(g)))).map((g) => {
      const those = offered(g), dots = those[0]?.hex;
      const row = make("div", { className: dots ? "dots" : those[0]?.cell === undefined && !those[0]?.tones ? "picks plain" : "picks" });
      row.append(...those.map((option) => button(g, option)));
      const box = make("section", {}, make("h2", { textContent: g.name }), row);
      if (g.colour && (g.plain || picked(g).length)) box.append(make("h3", { textContent: g.colour }), palette(g));
      return box;
    }));
    if (!$("groups").children.length) $("groups").append(make("p", { className: "soft", textContent: "Este corpo já vem com a cabeça pronta. Escolha outra parte." }));
    if (held) document.querySelector(`[data-pick="${held}"]`)?.focus();
    keepNote("eden.chosen", chosen);
    wish();
  }

  const prompt = () => (way === "write" ? $("prompt").value.trim() : options ? text() : "");
  function wish() {
    $("wish").textContent = way === "build" && options ? prompt() : "";
    $("wish").hidden = way !== "build";
    $("reset").hidden = way === "gallery";
  }

  function open(next) {
    if (next === "write" && way === "build" && options && !$("prompt").value.trim()) $("prompt").value = text();
    way = next;
    for (const name of ["build", "write", "gallery"]) {
      $(name).hidden = name !== way;
      $(`way-${name}`).setAttribute("aria-selected", name === way);
    }
    document.querySelector("#forge footer").hidden = way === "gallery";
    keepNote("eden.way", way);
    wish();
  }

  for (const name of ["build", "write", "gallery"]) $(`way-${name}`).onclick = () => open(name);
  for (const row of [$("ways"), $("steps")]) {
    row.addEventListener("keydown", ({ key }) => { // arrows walk along the tabs
      const by = { ArrowLeft: -1, ArrowRight: 1 }[key], at = [...row.children].indexOf(document.activeElement);
      if (!by || at < 0) return;
      const to = (at + by + row.children.length) % row.children.length;
      row.children[to].click();
      row.children[to].focus();
    });
  }
  $("prompt").value = note("eden.prompt", "");
  $("prompt").oninput = () => keepNote("eden.prompt", $("prompt").value);
  $("reset").onclick = () => {
    if (way === "write") { $("prompt").value = ""; $("prompt").oninput(); $("prompt").focus(); return; }
    chosen = { body: chosen.body };
    draw();
  };

  function load(found) {
    options = found;
    chosen = { body: group("body").options[0].id, ...note("eden.chosen", {}) };
    if (!body()) chosen.body = group("body").options[0].id;
    $("bodies").textContent = group("body").options.map((o) => o.name.toLowerCase()).join(", ");
    $("ideas").replaceChildren(...options.ideas.map((idea) => make("button", {
      onclick: () => { $("prompt").value = idea.words; $("prompt").oninput(); $("prompt").scrollIntoView({ block: "nearest" }); },
    }, art(idea.cell), idea.words)));
    $("place").replaceChildren(...options.places.map((p) => make("option", { value: p.id, textContent: p.name })),
      make("option", { value: "neutro", textContent: "Fundo escuro" }), make("option", { value: "claro", textContent: "Fundo claro" }));
    $("place").value = note("eden.place", options.places[0].id);
    if (!$("place").value) $("place").value = options.places[0].id;
    $("place").onchange();
    draw();
  }
  open(note("eden.way", "build"));
  return { load, prompt };
})();
