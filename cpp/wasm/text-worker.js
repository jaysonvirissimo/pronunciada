// A worker that runs the text front-end (text-engine.mjs) off the page's main thread.
// In:  {id, text, lang}
// Out: {id, status, body} | {id, error} | {progress: {lang, done, total}} | {starting: true}
import {createTextEngine} from './text-engine.mjs';

const BASE = new URL('text/', self.location.href).href;
let engine = null;

async function read(path) {
  const resp = await fetch(BASE + path, {credentials: 'omit'});
  if (!resp.ok) throw new Error(`${path}: HTTP ${resp.status}`);
  return new Uint8Array(await resp.arrayBuffer());
}

async function start() {
  const {loadPyodide} = await import(BASE + 'pyodide/pyodide.mjs');
  return createTextEngine({read, loadPyodide, indexURL: BASE + 'pyodide/', onProgress: (progress) => self.postMessage({progress})});
}

let queue = Promise.resolve();
self.onmessage = (e) => {
  const {id, text, lang} = e.data;
  queue = queue.then(async () => {
    try {
      if (!engine) {
        self.postMessage({starting: true});
        engine = start();
      }
      const {status, body} = await (await engine).target(text, lang);
      self.postMessage({id, status, body});
    } catch (err) {
      if (engine) engine.catch(() => { engine = null; });
      self.postMessage({id, error: String((err && err.message) || err)});
    }
  });
};
