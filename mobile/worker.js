// The real generator (src/spriteforge) running in the phone, on Python compiled for browsers.
// scripts/build_mobile.py makes the .json lists that this reads: a file per line, as text or picture.
importScripts("runtime/pyodide.js");

const PACKAGE = "/lib/spriteforge-app";
const encoder = new TextEncoder();
let python, studio;
const tell = (kind, more = {}) => postMessage({ kind, ...more });

async function load(path) {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`o arquivo ${path} não chegou (${answer.status})`);
  return answer;
}

/** The files of a list, as {path, bytes}. */
async function files(path) {
  const folder = path.slice(0, path.lastIndexOf("/") + 1);
  return Promise.all((await (await load(path)).json()).map(async ({ path, text, image, wasm }) => ({
    path,
    bytes: text !== undefined ? encoder.encode(text)
      : image ? Uint8Array.from(atob(image.slice(image.indexOf(",") + 1)), (c) => c.charCodeAt(0))
        : new Uint8Array(await (await load(folder + wasm)).arrayBuffer()),
  })));
}

const place = (list, folder) => {
  for (const { path, bytes } of list) {
    const whole = `${folder}/${path}`;
    python.FS.mkdirTree(whole.slice(0, whole.lastIndexOf("/")));
    python.FS.writeFile(whole, bytes);
  }
};

/** Python wants its own library as one uncompressed ZIP. */
function zip(list) {
  const table = Uint32Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
    return n;
  });
  const parts = [], index = [];
  let at = 0;
  for (const { path, bytes } of list) {
    let crc = -1;
    for (const byte of bytes) crc = table[(crc ^ byte) & 255] ^ (crc >>> 8);
    const name = encoder.encode(path), about = new DataView(new ArrayBuffer(26));
    about.setUint16(0, 20, true); // version, then flags, method, time and date
    about.setUint16(8, 33, true);
    about.setUint32(10, ~crc >>> 0, true);
    about.setUint32(14, bytes.length, true);
    about.setUint32(18, bytes.length, true);
    about.setUint16(22, name.length, true);
    const place = new DataView(new ArrayBuffer(14));
    place.setUint32(10, at, true);
    parts.push(Uint8Array.of(80, 75, 3, 4), about, name, bytes);
    index.push(Uint8Array.of(80, 75, 1, 2, 20, 0), about, place, name);
    at += 30 + name.length + bytes.length;
  }
  const end = new DataView(new ArrayBuffer(18));
  end.setUint16(4, list.length, true);
  end.setUint16(6, list.length, true);
  end.setUint32(8, index.reduce((sum, part) => sum + part.byteLength, 0), true);
  end.setUint32(12, at, true);
  return new Blob([...parts, ...index, Uint8Array.of(80, 75, 5, 6), end]);
}

async function start() {
  tell("progress", { text: "Baixando o gerador", share: 0.15 });
  const [library, packages, app] = [files("runtime/python.json"), files("runtime/packages.json"), files("data/app.json")];
  for (const later of [packages, app]) later.catch(() => {}); // it is reported where it is awaited
  const stdLibURL = URL.createObjectURL(zip(await library));
  tell("progress", { text: "Abrindo o Python do navegador", share: 0.4 });
  python = await loadPyodide({ indexURL: new URL("runtime/", location.href).href, stdLibURL });
  URL.revokeObjectURL(stdLibURL);
  tell("progress", { text: "Preparando as ferramentas de imagem", share: 0.6 });
  place(await packages, PACKAGE);
  place(await app, PACKAGE);
  tell("progress", { text: "Abrindo o gerador", share: 0.9 });
  studio = python.runPython(`
import sys
from pathlib import Path
sys.path.insert(0, "${PACKAGE}")
from spriteforge.backends.base import BackendUnavailable
from spriteforge.browser import NeedsBody, Studio
studio = Studio(Path("/tmp/eden"))

def make(prompt, moves, tell):
    try:
        notes, sheet = studio.make(prompt, moves.to_py(), tell)
    except NeedsBody as missing:
        return missing.body, None, None
    except BackendUnavailable as error:  # it goes on about a model that no phone can run
        return None, str(error).split(";")[0], None
    except ValueError as error:
        return None, str(error), None
    return None, notes, sheet.reshape(-1)
make`);
  tell("ready");
}

async function make({ id, prompt, moves }) {
  const began = performance.now();
  for (;;) {
    const report = (share, text) => tell("progress", { id, text, share });
    const answer = studio(prompt, moves, report);
    const [body, notes, sheet] = answer;
    answer.destroy();
    if (body) {
      tell("progress", { id, text: "Baixando os desenhos deste corpo", share: 0.05 });
      place(await files(`data/${body}.json`), PACKAGE);
      continue;
    }
    if (!sheet) return tell("failed", { id, text: notes });
    const view = sheet.getBuffer("u8clamped");
    const pixels = view.data.slice();
    view.release();
    sheet.destroy();
    return postMessage({ kind: "made", id, notes: JSON.parse(notes), pixels,
      seconds: (performance.now() - began) / 1000 }, [pixels.buffer]);
  }
}

let queue = start().catch((error) => tell("broken", { text: String(error.message || error) }));
onmessage = ({ data }) => {
  queue = queue.then(() => studio && make(data)).catch((error) =>
    tell("failed", { id: data.id, text: String(error.message || error).trim().split("\n").pop() }));
};
