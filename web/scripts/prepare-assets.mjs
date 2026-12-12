// Copies the ORT wasm runtimes, sample audio and glossary into public/ (idempotent).
import { cpSync, mkdirSync, existsSync, readFileSync, writeFileSync, readdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const nm = join(root, "node_modules");

const targets = [
  // transformers.js bundles its own onnxruntime-web (dev build); use the asyncify wasm (its default)
  { from: join(nm, "@huggingface/transformers/node_modules/onnxruntime-web/dist"), to: "ort/tjs", re: /^ort-wasm-simd-threaded\.(asyncify|jsep)\.(mjs|wasm)$/ },
  // parakeet.js pins onnxruntime-web 1.24.x; its jsep build is what it loads for WebGPU + WASM
  { from: join(nm, "parakeet.js/node_modules/onnxruntime-web/dist"), to: "ort/pk", re: /^ort-wasm-simd-threaded(\.jsep)?\.(mjs|wasm)$/ },
];
for (const t of targets) {
  if (!existsSync(t.from)) { console.warn("missing", t.from); continue; }
  const out = join(root, "public", t.to);
  mkdirSync(out, { recursive: true });
  for (const f of readdirSync(t.from)) if (t.re.test(f)) cpSync(join(t.from, f), join(out, f));
  console.log("ort ->", t.to, readdirSync(out).join(", "));
}

// public sample audio + glossary
const samples = resolve(root, "..", "samples");
const aud = join(root, "public", "audio");
mkdirSync(aud, { recursive: true });
for (const f of readdirSync(join(samples, "audio"))) cpSync(join(samples, "audio", f), join(aud, f));
cpSync(join(samples, "glossary_words.txt"), join(root, "public", "glossary_words.txt"));
