// Runs the page's text engine (cpp/wasm/text-engine.mjs) in Node on a list of sentences.
//   node scripts/check_text_bundle.mjs <text bundle folder> <pyodide npm folder> <lang> <sentences.json> <out.json>
// out.json: [[status, body], ...]. scripts/check_text_bundle.py runs this and compares with the library.
import {readFileSync, writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {createTextEngine} from '../cpp/wasm/text-engine.mjs';

const [bundle, pyodideDir, lang, inFile, outFile] = process.argv.slice(2);
const {loadPyodide} = await import(pathToFileURL(`${pyodideDir}/pyodide.mjs`).href);
const t0 = performance.now();
const engine = await createTextEngine({
  read: async (path) => new Uint8Array(readFileSync(`${bundle}/${path}`)),
  loadPyodide,
  indexURL: `${bundle}/pyodide/`,
});
const t1 = performance.now();
const sentences = JSON.parse(readFileSync(inFile, 'utf8'));
const out = [];
let first = 0;
for (const text of sentences) {
  const {status, body} = await engine.target(text, lang);
  if (!first) first = performance.now();
  out.push([status, body]);
}
writeFileSync(outFile, JSON.stringify(out));
console.log(`${lang}: start ${((t1 - t0) / 1000).toFixed(1)} s, first sentence ${((first - t1) / 1000).toFixed(1)} s, ${sentences.length} sentences ${((performance.now() - first) / 1000).toFixed(1)} s, memory ${(process.memoryUsage().rss / 1e6).toFixed(0)} MB`);
