// The local page: pick a language, read a sentence, record, see the word and
// sound probabilities. Everything runs in this page. The expected sounds of
// every sample sentence were computed beforehand (sentences.json). A sentence the
// visitor types is turned into its expected sounds in the page too, by the
// library's own text code running in a worker (text-worker.js).

// Where the page gets what it does not carry itself. MODEL_URL: the 52 MB speech model (too large
// for a page asset on some hosts; it may sit on another site, fetched with CORS and no
// credentials). TEXT_WORKER: the worker that turns a typed sentence into its expected sounds on the
// device; it needs the text/ folder (scripts/make_text_bundle.py). TARGETS_URL: a text server that
// does the same (scripts/text_targets_server.py), used only when text/ is absent. With neither,
// there is no typing box.
const MODEL_URL = 'models/model.onnx';
const TEXT_WORKER = 'text-worker.js';
const TEXT_MANIFEST = 'text/manifest.json';
const TARGETS_URL = '';
const MAX_TYPED = 200;
const MAX_RECORD_MS = 30000; // a recording is stopped and scored after this long

const el = (id) => document.getElementById(id);
const CACHE = 'pronunciada-cpp-v1';
const state = {
  data: null, // sentences.json
  lang: null,
  sentence: 0,
  requesting: false, // waiting for the microphone permission dialog
  consented: false, // the visitor agreed to download the model (or it is already kept)
  typed: null, // {text, target} of the visitor's own sentence, for the chosen language
  scorer: null,
  scorerLang: null,
  samples: null, // Float32Array at 16 kHz of the last recording
  recorder: null,
  busy: false, // a language is loading or a recording is being read or scored
  loadMs: null,
  ort: null, // onnxruntime-web, when the threaded build is used
  session: null, // its session of the speech model (shared by all languages)
  triedThreads: false,
  threads: 1,
};

// The threaded build needs SharedArrayBuffer, which browsers give only to a
// cross-origin isolated page. Otherwise, or if anything in it fails, the
// single-thread build is used and nothing is said about it.
async function loadThreadedRuntime(model) {
  if (!self.crossOriginIsolated) return false;
  try {
    const ort = await import('./ort/ort.wasm.min.mjs');
    const threads = Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1));
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
    state.session = await ort.InferenceSession.create(model, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    state.ort = ort;
    state.threads = threads;
    return true;
  } catch (e) {
    state.ort = null;
    state.session = null;
    return false;
  }
}

// The example and sentence picker need no WebAssembly. Load Emscripten
// once, alongside the model, only when someone actually wants to score.
var Module;
let runtime;
function loadRuntime() {
  if (!runtime) {
    runtime = new Promise((resolve, reject) => {
      Module = {locateFile: (path) => path, onRuntimeInitialized: resolve, onAbort: reject};
      const script = document.createElement('script');
      script.src = 'pronunciada-wasm-main.js';
      script.onerror = reject;
      document.head.append(script);
    }).catch((error) => {
      runtime = null;
      throw error;
    });
  }
  return runtime;
}

function status(text, frac) {
  if (el('status').textContent !== text) el('status').textContent = text;
  el('bar').hidden = frac === undefined;
  el('bar').firstElementChild.style.width = frac === undefined ? '0' : Math.round(frac * 100) + '%';
}

function mb(bytes) {
  return (bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0) + ' MB';
}

// A file from the browser's cache, downloaded (with progress) the first time.
async function fetchCached(url, label, total) {
  let cache = null;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch (e) {
    cache = null; // no Cache Storage (private mode, file://): plain download
  }
  const resp = await fetch(url, {mode: 'cors', credentials: 'omit'});
  if (!resp.ok) throw new Error('cannot download ' + url);
  const size = total || Number(resp.headers.get('content-length')) || 0;
  const reader = resp.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    status(`Downloading ${label}: ${mb(got)}${size ? ' of ' + mb(size) : ''}`, size ? got / size : undefined);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  // only the whole file is kept: a sign-in page of a public network also answers 200
  const type = resp.headers.get('content-type') || '';
  const whole = total
    ? got === total
    : Number(resp.headers.get('content-length')) > 1e7 && !/^text\//i.test(type);
  if (cache && whole) {
    try {
      await cache.put(url, new Response(out.slice()));
    } catch (e) {
      // quota: the file is used without keeping it
    }
  }
  return out;
}

// a kept file that could not be used is dropped, so the next load downloads it again
async function forget(url) {
  try {
    await (await caches.open(CACHE)).delete(url);
  } catch (e) {
    // no Cache Storage: nothing was kept
  }
}

async function start() {
  state.data = await (await fetch('sentences.json')).json();
  const langs = el('langs');
  for (const L of state.data.languages) {
    const option = new Option(L.name, L.lang);
    option.lang = L.lang;
    langs.add(option);
  }
  langs.onchange = () => chooseLanguage(langs.value);
  const guess = (navigator.language || 'en').slice(0, 2);
  const first = state.data.languages.find((L) => L.lang === guess) ? guess : 'en';
  // the first visit downloads the model only after a click (phones on mobile data)
  let cached = false;
  try {
    cached = !!(await (await caches.open(CACHE)).match(MODEL_URL));
  } catch (e) {
    cached = false;
  }
  await chooseLanguage(first);
  if (cached) {
    // The site can prepare a hidden preview. Restore a cached model only
    // when the demo is visible, and never race a manual setup click.
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      if (!state.busy && !state.scorer) prepare();
    });
    observer.observe(document.documentElement);
  }
}

function language() {
  return state.data.languages.find((L) => L.lang === state.lang);
}

async function chooseLanguage(lang) {
  if (state.busy || state.recorder) return;
  state.lang = lang;
  el('langs').value = lang;
  state.typed = null;
  state.sentence = 0;
  el('typedtext').value = '';
  el('typedtext').lang = lang;
  typedNote();
  el('facts').hidden = true;
  el('benchStatus').textContent = '';
  changeSentence(0);
  if (state.consented) await prepare();
  else {
    const size = mb(state.data.model_bytes + language().bundle_bytes);
    el('loadtext').textContent = 'Set up scoring · ' + size;
    status('Download the model and language file once to record or open an audio file.');
    setBusy(false);
  }
}

function readyMessage() {
  status(
    navigator.mediaDevices?.getUserMedia && window.MediaRecorder
      ? 'Record up to 30 seconds or open a matching audio file.'
      : 'Recording is unavailable in this browser. Open an audio file instead.'
  );
}

async function prepare() {
  setBusy(true);
  status('Loading…');
  try {
    await loadScorer(state.lang);
    state.consented = true;
    readyMessage();
  } catch (e) {
    status('Could not load the scorer. Check your connection and try again.');
    el('loadtext').textContent = 'Retry download';
  } finally {
    setBusy(false);
  }
}
el('load').onclick = prepare;

async function loadScorer(lang) {
  if (state.scorerLang === lang) return;
  const L = language();
  const bundleUrl = `models/pronunciada-${lang}.bin?v=1.4.0`; // the query keeps a browser from reusing a language file of an earlier build
  const [model] = await Promise.all([
    fetchCached(MODEL_URL, 'the model', state.data.model_bytes),
    loadRuntime(),
  ]);
  const bundle = await fetchCached(bundleUrl, L.name, L.bundle_bytes);
  status('Loading the model…');
  await new Promise((r) => setTimeout(r, 0));
  if (state.scorer) {
    state.scorer.free();
    state.scorer = null;
    state.scorerLang = null;
  }
  const t = performance.now();
  if (!state.triedThreads) {
    state.triedThreads = true;
    await loadThreadedRuntime(model);
  }
  if (state.session) {
    try {
      state.scorer = createThreadedPronunciationScorer(Module, state.ort, state.session, bundle);
    } catch (e) {
      state.scorer = null;
    }
  }
  if (!state.scorer) {
    state.threads = 1;
    try {
      state.scorer = createPronunciationScorer(Module, model, bundle);
    } catch (e) {
      // the speech model is known to be good when the threaded runtime loaded it
      if (!state.session) {
        await forget(MODEL_URL);
        state.triedThreads = false;
      }
      await forget(bundleUrl);
      throw e;
    }
  }
  state.loadMs = performance.now() - t;
  state.scorerLang = lang;
}

// the sentence being read: a ready-made one, or the visitor's own (state.sentence === -1)
function current() {
  return state.sentence === -1 && state.typed ? state.typed : language().sentences[state.sentence];
}

function editSentence(open) {
  el('typed').hidden = !open;
  el('write').setAttribute('aria-expanded', String(open));
  el('write').querySelector('span').textContent = open ? 'Cancel' : 'Write your own';
  typedMessage('');
  if (open) el('typedtext').focus();
  setBusy(state.busy);
}

function changeSentence(k) {
  state.sentence = k;
  const L = language();
  el('number').textContent = k < 0 ? 'Your sentence' : 'Sentence ' + (k + 1) + ' of ' + L.sentences.length;
  el('sentence').textContent = current().text;
  el('sentence').lang = L.lang;
  editSentence(false);
  state.samples = null;
  el('again').hidden = true;
  personal = null;
  if (view && !view.example) showExample();
  el('switch').hidden = true;
  if (state.scorerLang === state.lang) readyMessage();
}

function move(delta) {
  const n = language().sentences.length;
  const choices = Array.from({length: n}, (_, i) => i);
  if (state.typed) choices.push(-1);
  changeSentence(choices[(choices.indexOf(state.sentence) + delta + choices.length) % choices.length]);
}
el('prev').onclick = () => move(-1);
el('next').onclick = () => move(1);
el('write').onclick = () => editSentence(el('typed').hidden);

function typedMessage(text, bad) {
  const m = el('typedmsg');
  m.textContent = text;
  m.classList.toggle('bad', !!bad);
}

// ---- the visitor's own sentence: its sounds are worked out in the page

const reader = {manifest: null, worker: null, calls: new Map(), next: 1, ready: new Set(), onStatus: null};

// what a first sentence in this language still has to download, in bytes (0 once it is loaded)
function readerDownload(lang) {
  const m = reader.manifest;
  if (!m || !m.languages[lang] || reader.ready.has(lang)) return 0;
  return (reader.ready.size ? 0 : m.shared.bytes) + m.languages[lang].bytes;
}

function typedNote() {
  const need = readerDownload(state.lang);
  el('typednote').textContent = !reader.manifest
    ? 'Only this text goes to the server to look up sounds.'
    : need
      ? `Your text stays on this device. The first sentence downloads a text reader (${mb(need)}).`
      : 'Your text stays on this device.';
}

// The sentence's expected sounds from the worker. Throws an Error whose `kind` is 'rejected' (the
// text cannot be used; `message` says why) or 'engine' (the text reader could not run here).
function localTarget(sentence, lang, onStatus) {
  const fail = (kind, message) => Object.assign(new Error(message), {kind});
  if (!reader.worker) {
    const w = new Worker(TEXT_WORKER, {type: 'module'});
    w.onmessage = (e) => {
      const m = e.data;
      if (m.starting) return reader.onStatus && reader.onStatus('Loading the text reader…');
      if (m.progress) {
        return reader.onStatus && reader.onStatus(`Downloading the text reader: ${mb(m.progress.done)} of ${mb(m.progress.total)}`);
      }
      const call = reader.calls.get(m.id);
      if (!call) return undefined;
      reader.calls.delete(m.id);
      if (m.error) return call.reject(fail('engine', m.error));
      if (m.status === 200) {
        reader.ready.add(call.lang);
        return call.resolve(m.body);
      }
      const rejected = m.status >= 400 && m.status < 500;
      return call.reject(fail(rejected ? 'rejected' : 'engine', (m.body && m.body.error) || 'the text could not be read'));
    };
    w.onerror = () => {
      for (const call of reader.calls.values()) call.reject(fail('engine', 'the text reader stopped'));
      reader.calls.clear();
      reader.worker = null;
      w.terminate();
    };
    reader.worker = w;
  }
  reader.onStatus = onStatus;
  return new Promise((resolve, reject) => {
    const id = reader.next++;
    reader.calls.set(id, {resolve, reject, lang});
    reader.worker.postMessage({id, text: sentence, lang});
  });
}

el('write').hidden = !TARGETS_URL;
fetch(TEXT_MANIFEST)
  .then((r) => (r.ok ? r.json() : null))
  .then((m) => {
    if (!m || !m.languages || typeof Worker === 'undefined') return;
    reader.manifest = m;
    el('write').hidden = false;
    typedNote();
  })
  .catch(() => {});
el('typedtext').maxLength = MAX_TYPED;
el('typed').onsubmit = async (e) => {
  e.preventDefault();
  const text = el('typedtext').value.trim();
  if (state.busy || state.recorder) return;
  if (!text) return typedMessage('Enter a sentence first.', true);
  if ([...text].length > MAX_TYPED) {
    typedMessage(`Please keep it under ${MAX_TYPED} characters.`, true);
    return;
  }
  const lang = state.lang;
  setBusy(true);
  typedMessage('Working out the sounds of your sentence…');
  try {
    const target = reader.manifest
      ? await localTarget(text, lang, (m) => typedMessage(m))
      : await requestTarget(TARGETS_URL, text, lang, {
          onSlow: () => typedMessage('Still waiting for the server; the first answer can take a few seconds…'),
        });
    state.typed = {text, target};
    changeSentence(-1);
    el('sentence').focus();
  } catch (err) {
    typedMessage(
      err.kind === 'rejected'
        ? `This sentence cannot be used: ${err.message}.`
        : err.kind === 'engine'
          ? 'The text reader could not run on this device. The sample sentences still work.'
        : err.kind === 'timeout'
          ? 'The server did not answer in time. Please try again; the sample sentences still work.'
          : 'The sentence server could not be reached. The sample sentences still work.',
      true
    );
  } finally {
    setBusy(false);
    typedNote();
  }
};

// One guard for everything that uses the scorer: while a language loads or a recording is read
// or scored (busy), nothing else starts; while the microphone records, only Stop is offered.
function setBusy(busy) {
  state.busy = busy;
  const held = busy || !!state.recorder;
  const ready = !!state.scorer && state.scorerLang === state.lang;
  const editing = !el('typed').hidden;
  for (const id of ['langs', 'prev', 'next', 'write', 'typedtext', 'typedgo', 'load']) el(id).disabled = held;
  el('load').hidden = ready;
  el('record').hidden = el('filelabel').hidden = !ready;
  el('record').disabled =
    busy || editing || !ready || !navigator.mediaDevices?.getUserMedia || !window.MediaRecorder;
  el('filelabel').disabled = held || editing || !ready;
  el('measure').disabled = held || !ready;
  if (!ready) el('benchStatus').textContent = 'Load the model first.';
  else if (el('benchStatus').textContent === 'Load the model first.') el('benchStatus').textContent = '';
  el('again').disabled = held || editing || !state.samples;
  el('switch').disabled = held;
  el('play').disabled = el('hear').disabled = el('seek').disabled = !!state.recorder || state.requesting;
}

el('filelabel').onclick = () => el('file').click();

// Any audio the browser can decode -> mono 16 kHz Float32Array
async function decode(arrayBuffer) {
  const ctx = new OfflineAudioContext(1, 1, 16000);
  const audio = await ctx.decodeAudioData(arrayBuffer);
  if (audio.numberOfChannels === 1) return audio.getChannelData(0).slice();
  const off = new OfflineAudioContext(1, audio.length, 16000);
  const src = off.createBufferSource();
  src.buffer = audio;
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0).slice();
}

// A recording or a file -> state.samples, then the score. A failure leaves the page as it was.
async function readAndScore(getBuffer) {
  setBusy(true);
  try {
    status('Reading audio…');
    const samples = await decode(await getBuffer());
    if (!samples.length) throw new Error('empty recording');

    state.samples = samples;
    personal = null;
    if (view && !view.example) showExample();
    el('switch').hidden = true;
  } catch (e) {
    status('This recording could not be read. Please try again.');
    return;
  } finally {
    setBusy(false);
  }
  score();
}

// Navigation can happen while the browser's microphone prompt is open.
let mediaSession = 0;
function suspendMedia() {
  mediaSession++;
  pause();
  if (state.recorder?.state === 'recording') state.recorder.stop();
}
window.addEventListener('pagehide', suspendMedia);
window.addEventListener('message', (event) => {
  if (event.source === parent && event.origin === 'https://pronunciada.dev' && event.data === 'pause-demo') {
    suspendMedia();
  }
});

async function recordClick() {
  const session = mediaSession;
  if (state.recorder) {
    if (state.recorder.state !== 'inactive') state.recorder.stop();
    return;
  }
  if (state.busy) return;
  pause();
  state.requesting = true;
  let stream;
  setBusy(true);
  try {
    status('Waiting for microphone access…');
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: true},
    });
  } catch (e) {
    state.requesting = false;
    setBusy(false);
    status('The microphone is not available. Allow microphone access, or open an audio file.');
    return;
  }
  state.requesting = false;
  if (session !== mediaSession) {
    stream.getTracks().forEach((t) => t.stop());
    setBusy(false);
    readyMessage();
    return;
  }
  const chunks = [];
  let rec,
    timer,
    limit = null;
  function finishRecording() {
    clearTimeout(limit);
    clearInterval(timer);
    stream.getTracks().forEach((t) => t.stop());
    state.recorder = null;
    el('record').lastElementChild.textContent = 'Record';
    el('record').classList.remove('rec');
  }
  try {
    rec = new MediaRecorder(stream);
    rec.onerror = () => {
      rec.onstop = null;
      finishRecording();
      setBusy(false);
      status('Recording stopped unexpectedly. Please try again.');
    };
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = () => {
      finishRecording();
      if (session !== mediaSession) {
        setBusy(false);
        readyMessage();
        return;
      }
      readAndScore(() => new Blob(chunks).arrayBuffer());
    };
    rec.start();
  } catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    setBusy(false);
    status('This browser cannot record. Please use a file instead.');
    return;
  }
  state.recorder = rec;
  setBusy(false);
  limit = setTimeout(() => {
    if (state.recorder === rec && rec.state !== 'inactive') rec.stop();
  }, MAX_RECORD_MS);
  el('record').lastElementChild.textContent = 'Stop';
  el('record').classList.add('rec');
  const started = performance.now();
  const tick = () => {
    const seconds = Math.min(MAX_RECORD_MS, performance.now() - started) / 1000;
    status('Recording · ' + Math.floor(seconds) + ' / 30 s. Press Stop when finished.', seconds / 30);
  };
  tick();
  timer = setInterval(tick, 250);
}
el('record').onclick = recordClick;

el('file').onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if (state.busy || state.recorder || !el('typed').hidden) {
    e.target.value = ''; // ignored; the same file can be chosen again afterwards
    return;
  }
  e.target.value = '';
  readAndScore(() => f.arrayBuffer());
};

el('again').onclick = () => score();

function pct(p) {
  return Math.round(p * 100) + '%';
}

async function score() {
  if (state.busy || state.recorder || !state.samples) return;
  if (!state.scorer || state.scorerLang !== state.lang) {
    status('Load the model first.');
    return;
  }
  setBusy(true);
  try {
    await scoreNow();
  } catch (e) {
    status('Scoring failed. Please try again.');
  } finally {
    setBusy(false);
  }
}

async function scoreNow() {
  const L = language();
  const s = current();
  status('Scoring…');
  await new Promise((r0) => setTimeout(r0, 0));
  const t = performance.now();
  const r = await state.scorer.score(state.samples, 16000, s.target, 0.5);
  const ms = performance.now() - t;
  el('again').hidden = false;
  if (r.error || !r.words?.length) {
    status(r.error || 'No words detected. Try recording again.');
    return;
  }
  const sec = state.samples.length / 16000;
  status(
    `${sec.toFixed(1)} s of speech scored in ${Math.round(ms)} ms.` +
      (r.warnings.length ? ' ' + r.warnings.join('; ') + '.' : '')
  );
  personal = {result: r, samples: state.samples, lang: L.lang};
  renderResult(r, state.samples, L.lang, false);
  if (matchMedia('(max-width:825px)').matches) {
    el('result-title').focus({preventScroll: true});
    el('result').scrollIntoView({block: 'start'});
  }
}

function renderResult(r, samples, lang, example) {
  pause();
  view = {r, samples, example, position: 0, duration: samples.length / 16000};
  const compare = el('switch');
  compare.hidden =
    !personal ||
    !exampleData ||
    personal.lang !== 'en' ||
    current().text.replace(/[.?!]$/, '') !== exampleData.result.text;
  compare.textContent = example ? 'Back to your result' : 'Compare with example';
  el('result-title').textContent = example ? 'Learner example' : 'Your result';
  el('analysis').hidden = el('total').hidden = false;
  el('exampleStatus').hidden = true;
  el('seek').max = view.duration;
  el('sentprob').textContent = pct(r.prob);
  const sc = el('scores');
  sc.textContent = '';
  if (r.scores) {
    for (const [k, name] of [
      ['accuracy', 'Accuracy'],
      ['fluency', 'Fluency'],
      ['prosodic', 'Prosody'],
      ['total', 'Total'],
    ]) {
      const d = document.createElement('div');
      const b = document.createElement('b');
      b.textContent = (r.scores[k] * 10).toFixed(1);
      d.append(b, name);
      sc.appendChild(d);
    }
  }
  const words = el('words');
  words.textContent = '';
  let weakest = 0;
  r.words.forEach((w, k) => {
    if (w.prob < r.words[weakest].prob) weakest = k;
    const b = document.createElement('button');
    b.className = w.prob < 0.5 ? 'word low' : 'word';
    const t1 = document.createElement('b');
    t1.textContent = w.text;
    t1.lang = lang;
    const t2 = document.createElement('span');
    t2.textContent = pct(w.prob) + (w.omitted ? ' · not said' : '');
    b.append(t1, t2);
    b.setAttribute('aria-label', w.text + ', ' + t2.textContent + ', inspect sounds');
    b.onclick = () => showWord(k);
    words.appendChild(b);
  });
  if (r.words.length) showWord(weakest);
}

let personal, view, exampleData, context, source, frame;
const canvas = el('wave').querySelector('canvas');

async function getExample() {
  try {
    const [info, audio] = await Promise.all([
      fetch('en-learner-1.json').then((r) => r.json()),
      fetch('en-learner-1.mp3').then((r) => r.arrayBuffer()),
    ]);
    exampleData = {result: info.result, samples: await decode(audio)};
    if (!view) showExample();
  } catch {
    el('exampleStatus').textContent = 'Example unavailable. Your own results will appear here.';
  }
}

el('switch').onclick = () => {
  if (!personal) return;
  const index = view.index;
  if (view.example) renderResult(personal.result, personal.samples, personal.lang, false);
  else showExample();
  if (view.r.words[index]) showWord(index);
};

function showExample() {
  if (exampleData) {
    renderResult(exampleData.result, exampleData.samples, 'en', true);
  } else {
    pause();
    view = null;
    el('analysis').hidden = el('total').hidden = true;
    el('result-title').textContent = 'Learner example';
    el('exampleStatus').hidden = false;
  }
}

function showWord(k) {
  if (view.wordOnly) {
    pause();
    view.position = 0;
    view.wordOnly = false;
  }
  view.index = k;
  const w = view.r.words[k];
  [...el('words').children].forEach((b, j) => b.setAttribute('aria-pressed', String(j === k)));
  el('detail').textContent = 'Sounds in “' + w.text + '”';
  el('hear').hidden = w.omitted || !(w.end > w.start);
  const sounds = el('sounds');
  sounds.replaceChildren();
  for (const p of w.phones || []) {
    const cell = document.createElement('div');
    cell.className = p.prob < 0.5 ? 'sound low' : 'sound';
    const group = document.createElement('div');
    const ipa = document.createElement('b');
    ipa.textContent = '/' + p.ipa + '/';
    const score = document.createElement('span');
    score.textContent = pct(p.prob);
    const times = document.createElement('small');
    times.textContent = p.start.toFixed(2) + '–' + p.end.toFixed(2) + ' s';
    group.append(ipa, score);
    cell.append(group, times);
    sounds.append(cell);
  }
  el('hint').textContent = w.omitted
    ? 'This word was not detected.'
    : view.example && w.text === 'float'
      ? 'Listen for the missing /l/ in “float”. Select another word to inspect its sounds.'
      : 'Select a word to see its individual sounds and timing.';
  draw();
}

function draw() {
  if (!view) return;
  const {samples, duration, position} = view;
  const w = view.r.words[view.index];
  const width = canvas.clientWidth,
    height = canvas.clientHeight;
  if (!width || !w) return;
  const cols = Math.floor(width / 4);
  if (view.peaks?.length !== cols) {
    const peaks = new Float32Array(cols);
    let max = 0;
    for (let i = 0; i < samples.length; i++) {
      const j = Math.floor((i * cols) / samples.length);
      peaks[j] = Math.max(peaks[j], Math.abs(samples[i]));
      max = Math.max(max, peaks[j]);
    }
    view.peaks = peaks.map((x) => Math.sqrt(x / (max || 1)));
  }
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * dpr)) canvas.width = Math.round(width * dpr);
  if (canvas.height !== Math.round(height * dpr)) canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.lineCap = 'round';
  ctx.lineWidth = 2.3;
  view.peaks.forEach((a, i) => {
    const x = ((i + 0.5) * width) / cols,
      t = (x / width) * duration;
    const h = Math.max(0.35, a * (height / 2 - 2));
    ctx.strokeStyle = t < position ? '#75c4ff' : t >= w.start && t <= w.end ? '#658bff' : '#f9faff';
    ctx.beginPath();
    ctx.moveTo(x, height / 2 - h);
    ctx.lineTo(x, height / 2 + h);
    ctx.stroke();
  });
  el('seek').value = position;
  el('seek').setAttribute('aria-valuetext', position.toFixed(1) + ' of ' + duration.toFixed(1) + ' seconds');
  el('duration').textContent = (position || duration).toFixed(1) + 's';
}
new ResizeObserver(draw).observe(el('wave'));

function pause() {
  cancelAnimationFrame(frame);
  if (source) {
    source.onended = null;
    source.stop();
    source.disconnect();
    source = null;
  }
  el('play').setAttribute('aria-label', 'Play recording');
  el('play').querySelector('path').setAttribute('d', 'M7 4v16l13-8Z');
}

async function play(wordOnly) {
  if (!view || state.recorder || state.requesting) return;
  pause();
  const session = mediaSession;
  const active = view;
  try {
    context ||= new (window.AudioContext || window.webkitAudioContext)();
    await context.resume();
    if (session !== mediaSession || view !== active || source || state.recorder || state.requesting) return;
    const w = view.r.words[view.index];
    const start = wordOnly
      ? Math.max(0, w.start - 0.06)
      : view.wordOnly || view.position >= view.duration
        ? 0
        : view.position;
    const end = wordOnly ? Math.min(view.duration, w.end + 0.095) : view.duration;
    view.wordOnly = wordOnly;
    if (!view.buffer) {
      view.buffer = context.createBuffer(1, view.samples.length, 16000);
      view.buffer.copyToChannel(view.samples, 0);
    }
    source = context.createBufferSource();
    source.buffer = view.buffer;
    source.connect(context.destination);
    const at = context.currentTime;
    source.onended = () => {
      pause();
      view.position = 0;
      draw();
    };
    source.start(0, start, end - start);
    el('play').setAttribute('aria-label', 'Pause recording');
    el('play').querySelector('path').setAttribute('d', 'M5 4h5v16H5Zm9 0h5v16h-5Z');
    const tick = () => {
      view.position = Math.min(end, start + context.currentTime - at);
      draw();
      frame = requestAnimationFrame(tick);
    };
    tick();
  } catch {
    pause();
    el('hint').textContent = 'Could not play audio. Check your audio output and try again.';
  }
}
el('play').onclick = () => (source ? pause() : play(false));
el('hear').onclick = () => play(true);
let resumeAfterSeek = false;
el('seek').onpointerdown = () => {
  resumeAfterSeek = !!source;
  pause();
};
el('seek').onpointercancel = () => {
  resumeAfterSeek = false;
};
el('seek').onchange = () => {
  if (resumeAfterSeek) play(false);
  resumeAfterSeek = false;
};
el('seek').oninput = () => {
  resumeAfterSeek ||= !!source;
  pause();
  view.position = Number(el('seek').value);
  view.wordOnly = false;
  draw();
};
start().catch(() => status('Could not load the sentences. Reload to try again.'));
getExample();

// ---- "measure this device"

function readWave(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let i = 12,
    bits = 16,
    format = 1;
  while (i + 8 <= bytes.length) {
    const id = String.fromCharCode(bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]);
    const len = v.getUint32(i + 4, true);
    if (id === 'fmt ') {
      format = v.getUint16(i + 8, true);
      bits = v.getUint16(i + 22, true);
    } else if (id === 'data') {
      const n = Math.floor(Math.min(len, bytes.length - i - 8) / (bits / 8));
      const out = new Float32Array(n);
      for (let k = 0; k < n; k++) {
        out[k] = format === 3 ? v.getFloat32(i + 8 + 4 * k, true) : v.getInt16(i + 8 + 2 * k, true) / 32768;
      }
      return out;
    }
    i += 8 + len + (len & 1);
  }
  throw new Error('not a WAVE file');
}

el('measure').onclick = async () => {
  if (state.busy || state.recorder) return;
  setBusy(true);
  try {
    const lang = state.lang;
    el('facts').hidden = true;
    if (!state.scorer || state.scorerLang !== lang) throw new Error('the model is not loaded');
    const wav = readWave(new Uint8Array(await (await fetch(`samples/${lang}.wav`)).arrayBuffer()));
    const target = await (await fetch(`samples/${lang}.target.json`)).text();
    el('benchStatus').textContent = 'Warming up…';
    await new Promise((r) => setTimeout(r, 30));
    await state.scorer.score(wav, 16000, target, 0.5); // warm-up
    const times = [];
    for (let k = 0; k < 5; k++) {
      const t = performance.now();
      const r = await state.scorer.score(wav, 16000, target, 0.5);
      times.push(performance.now() - t);
      if (r.error) throw new Error(r.error);
      el('benchStatus').textContent = `Measuring… ${k + 1} of 5`;
      await new Promise((r2) => setTimeout(r2, 0));
    }
    times.sort((a, b) => a - b);
    const med = times[2];
    const sec = wav.length / 16000;
    const facts = [
      [
        'Time to score it',
        `${Math.round(med)} ms (median of 5; fastest ${Math.round(times[0])}, slowest ${Math.round(times[4])})`,
      ],
      ['Recording', `${sec.toFixed(1)} s, ${language().name}`],
      ['Faster than real time', ((sec * 1000) / med).toFixed(1) + ' ×'],
      ['Loading the model', state.loadMs ? Math.round(state.loadMs) + ' ms' : 'n/a'],
      ['Speech model', state.threads > 1 ? `${state.threads} threads` : 'one thread'],
      [
        'Memory used by the page',
        mb(Module.HEAPU8.buffer.byteLength) + (state.session ? " plus the speech model's runtime" : ''),
      ],
      [
        'Device memory',
        navigator.deviceMemory
          ? `${navigator.deviceMemory} GB (as the browser reports it)`
          : 'not reported by this browser',
      ],
      [
        'Processor threads',
        navigator.hardwareConcurrency ? String(navigator.hardwareConcurrency) : 'not reported',
      ],
      ['Browser', navigator.userAgent],
    ];
    const dl = el('facts');
    dl.textContent = '';
    for (const [k, v] of facts) {
      const dt = document.createElement('dt');
      dt.textContent = k;
      const dd = document.createElement('dd');
      dd.textContent = v;
      dl.append(dt, dd);
    }
    dl.hidden = false;
    el('benchStatus').textContent = 'Complete';
  } catch (e) {
    el('benchStatus').textContent = 'Could not measure. Please try again.';
  } finally {
    setBusy(false);
  }
};
