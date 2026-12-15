// The text front-end in the page: turns a typed sentence into the expected sounds the scorer reads,
// with the same Python code the library runs, inside Pyodide. Nothing is sent anywhere.
//
//   const engine = await createTextEngine({read, loadPyodide, indexURL, onProgress});
//   const {status, body} = await engine.target('Good morning.', 'en');   // as POST /v1/targets answers
//
// read(path) -> Promise<Uint8Array> of a file of the text bundle (scripts/make_text_bundle.py).
// loadPyodide and indexURL: Pyodide's loader and the address of the bundle's pyodide/ folder.
// onProgress({lang, done, total}) is called while a language's files download (bytes).
// A language's files are fetched the first time it is used.

const SETUP = `
import json, os, sys, types
os.environ["PRONUNCIADA_CORS_BY_PROXY"] = "1"
sys.path.insert(0, "/text")
import nani_shim
_ort = types.ModuleType("onnxruntime")
_ort.InferenceSession = nani_shim.InferenceSession
sys.modules.setdefault("onnxruntime", _ort)   # pyopenjtalk-plus asks for it by name
import text_targets_server as _server

def _target(text, lang):
    status, _headers, body = _server.handle("POST", "/v1/targets", {}, json.dumps({"text": text, "lang": lang}).encode())
    return json.dumps([status, body.decode()])

def _release_ja():
    # Open JTalk has read its 103 MB dictionary into memory; the copy in the page's file system is
    # not read again (only a user dictionary would reopen it, and the page loads none).
    import pyopenjtalk
    path = os.path.join(os.path.dirname(pyopenjtalk.__file__), "dictionary", "sys.dic")
    if os.path.exists(path):
        os.remove(path)
`;

export async function createTextEngine({read, loadPyodide, indexURL, onProgress}) {
  const manifest = JSON.parse(new TextDecoder().decode(await read('manifest.json')));
  const py = await loadPyodide({indexURL});
  await py.loadPackage(['numpy'], {messageCallback: () => {}});
  py.unpackArchive(await read('core.zip'), 'zip', {extractDir: '/text'});
  py.runPython(SETUP);
  const target = py.globals.get('_target');
  const loading = new Map();   // lang -> Promise
  let released = false;

  async function load(lang) {
    const entry = manifest.languages[lang];
    if (!entry) throw new Error('unknown language');
    let done = 0;
    const tick = (n) => { done += n; if (onProgress) onProgress({lang, done, total: entry.bytes}); };
    const own = entry.files.filter((f) => !f.startsWith('pyodide/'));
    const bytes = await Promise.all(own.map(async (f) => { const b = await read(f); tick(b.length); return b; }));
    const extra = entry.packages.filter((p) => p !== 'numpy');
    if (extra.length) await py.loadPackage(extra, {messageCallback: () => {}});
    own.forEach((f, i) => {
      if (f.endsWith('.whl')) py.unpackArchive(bytes[i], 'wheel');
      else py.unpackArchive(bytes[i], 'zip', {extractDir: '/text'});
    });
    py.runPython('import importlib; importlib.invalidate_caches()');
  }

  return {
    manifest,
    bytesFor: (lang) => manifest.languages[lang] ? manifest.languages[lang].bytes : 0,
    loaded: (lang) => loading.has(lang),
    async target(text, lang) {
      if (!loading.has(lang)) loading.set(lang, load(lang));
      try {
        await loading.get(lang);
      } catch (e) {
        loading.delete(lang);
        throw e;
      }
      const [status, body] = JSON.parse(target(text, lang));
      if (lang === 'ja' && !released && status === 200) {
        released = true;
        py.runPython('_release_ja()');
      }
      return {status, body: JSON.parse(body)};
    },
  };
}
