/// <reference lib="webworker" />
import type { FromWorker, LoadResult, ToWorker, EnvInfo, FileProgress } from "../lib/protocol";
import { byId, type Device, type Lang, type ModelConfig } from "../lib/models";
import { parakeetEntrySize, tjsCachedFileSizes } from "../lib/cache";
import { chunkAudio } from "../lib/chunk";

const ctx = self as unknown as DedicatedWorkerGlobalScope;
const post = (m: FromWorker) => ctx.postMessage(m);

// ---- state of the one model this worker holds ----
let cfg: ModelConfig | undefined;
let device: Device = "webgpu";
let runner: ((audio: Float32Array, lang: Lang | "auto") => Promise<string>) | undefined;
let glossary: Record<Lang, string> | undefined;

async function envInfo(): Promise<EnvInfo> {
  const info: EnvInfo = { crossOriginIsolated: self.crossOriginIsolated, hardwareConcurrency: navigator.hardwareConcurrency, webgpu: !!(navigator as any).gpu };
  try {
    const adapter = await (navigator as any).gpu?.requestAdapter();
    if (adapter) {
      const a = adapter.info ?? {};
      info.adapter = { vendor: a.vendor, architecture: a.architecture, device: a.device, description: a.description, isFallbackAdapter: adapter.isFallbackAdapter };
      info.features = [...adapter.features];
      info.limits = {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      };
    }
  } catch (e) {
    info.adapter = { error: String(e) };
  }
  return info;
}

/**
 * glossary_words.txt (one term per line, sections [names] [de] [en]) -> one prompt per language.
 * Whisper's prompt window is 223 tokens, so terms are added in file order until PROMPT_TOKENS is full.
 */
const PROMPT_TOKENS = 200;
async function loadGlossary(countTokens: (t: string) => number) {
  if (glossary) return glossary;
  const txt = await (await fetch("/glossary_words.txt")).text();
  const sections: Record<string, string[]> = {};
  let cur = "names";
  for (const line of txt.split("\n").map((l) => l.trim())) {
    if (!line || line.startsWith("#")) continue;
    if (/^\[\w+\]$/.test(line)) cur = line.slice(1, -1);
    else (sections[cur] ??= []).push(line);
  }
  const build = (lang: Lang) => {
    const all = [...(sections.names ?? []), ...(sections[lang] ?? [])];
    let n = all.length;
    while (n > 0 && countTokens(` ${all.slice(0, n).join(", ")}.`) > PROMPT_TOKENS) n--;
    console.log(`[glossary] ${lang}: ${n} of ${all.length} terms fit the prompt`);
    return `${all.slice(0, n).join(", ")}.`;
  };
  return (glossary = { en: build("en"), de: build("de") });
}

/** progress aggregation: file -> {loaded,total} */
function makeTracker(id: number) {
  const files = new Map<string, { loaded: number; total: number; network: boolean }>();
  const cb = (p: any) => {
    if (!p) return;
    const file: string | undefined = p.file;
    if (file && (p.status === "progress" || p.status === "download" || p.status === "initiate" || p.status === "done")) {
      const cur = files.get(file) ?? { loaded: 0, total: 0, network: false };
      if (p.status === "progress") {
        cur.loaded = p.loaded ?? cur.loaded;
        cur.total = p.total ?? cur.total;
        cur.network = true;
      }
      files.set(file, cur);
      if (p.status === "progress") post({ type: "progress", id, p: { file, loaded: cur.loaded, total: cur.total } });
    }
  };
  return { files, cb };
}

async function loadTransformersModel(id: number, c: ModelConfig, dev: Device): Promise<{ result: Partial<LoadResult>; seconds: number }> {
  const tjs = await import("@huggingface/transformers");
  const { env } = tjs;
  env.allowLocalModels = false;
  env.useBrowserCache = true;
  const onnx = env.backends.onnx as any;
  onnx.wasm.wasmPaths = { mjs: `${location.origin}/ort/tjs/ort-wasm-simd-threaded.asyncify.mjs`, wasm: `${location.origin}/ort/tjs/ort-wasm-simd-threaded.asyncify.wasm` };
  const dtype = c.dtype![dev]!;
  const tracker = makeTracker(id);
  // progress events also fire for cache hits, so "downloaded" = growth of the cache, not the sum of events
  const before = (await tjsCachedFileSizes(c.repo, [])).reduce((a, s) => a + s.bytes, 0);
  const t0 = performance.now();

  if (c.family === "whisper") {
    const { AutoProcessor, AutoTokenizer, WhisperForConditionalGeneration } = tjs as any;
    const opts = { device: dev, dtype, progress_callback: tracker.cb };
    const [processor, tokenizer, model] = await Promise.all([
      AutoProcessor.from_pretrained(c.repo, { progress_callback: tracker.cb }),
      AutoTokenizer.from_pretrained(c.repo, { progress_callback: tracker.cb }),
      WhisperForConditionalGeneration.from_pretrained(c.repo, opts),
    ]);
    const gl = c.variant === "glossary-prompt" ? await loadGlossary((t) => tokenizer.encode(t, { add_special_tokens: false }).length) : undefined;
    runner = async (audio, lang) => {
      const language = lang === "auto" ? "en" : lang;
      const prefix = `<|startoftranscript|><|${language}|><|transcribe|><|notimestamps|>`;
      const text = gl ? `<|startofprev|> ${gl[language]}${prefix}` : prefix;
      const decoder_input_ids: number[] = tokenizer.encode(text, { add_special_tokens: false }).map(Number);
      const parts: string[] = [];
      for (const chunk of chunkAudio(audio, 30)) {
        const { input_features } = await processor(chunk);
        const out = await model.generate({
          inputs: input_features,
          decoder_input_ids,
          max_new_tokens: Math.min(256, 440 - decoder_input_ids.length),
        });
        const ids: number[] = out.tolist()[0].map(Number).slice(decoder_input_ids.length);
        parts.push(tokenizer.decode(ids, { skip_special_tokens: true }).trim());
      }
      return parts.join(" ").replace(/\s+/g, " ").trim();
    };
  } else if (c.family === "moonshine") {
    const { pipeline } = tjs as any;
    const pipe = await pipeline("automatic-speech-recognition", c.repo, { device: dev, dtype, progress_callback: tracker.cb });
    runner = async (audio) => {
      const parts: string[] = [];
      for (const chunk of chunkAudio(audio, 30)) parts.push(((await pipe(chunk)) as any).text.trim());
      return parts.join(" ").replace(/\s+/g, " ").trim();
    };
  }
  const seconds = (performance.now() - t0) / 1000;
  const names = [...tracker.files.keys()];
  const sizes = await tjsCachedFileSizes(c.repo, []); // all files of this repo in cache
  // keep only the files this dtype config actually uses (json/txt + onnx matching dtype suffix)
  const used = sizes.filter((s) => names.length === 0 || names.includes(s.file) || /\.(json|txt)$/.test(s.file));
  const downloaded = Math.max(0, used.reduce((a, s) => a + s.bytes, 0) - before);
  return {
    seconds,
    result: {
      files: used,
      downloadBytes: used.reduce((a, s) => a + s.bytes, 0),
      downloadedBytes: downloaded,
      runtime: `transformers.js ${(tjs as any).env.version ?? ""} ${dev}`.trim(),
      dtype: typeof dtype === "string" ? dtype : Object.entries(dtype).map(([k, v]) => `${k.replace("_model", "").replace("_merged", "")}=${v}`).join(","),
    },
  };
}

async function loadParakeet(id: number, c: ModelConfig, dev: Device) {
  const pk = await import("parakeet.js");
  const q = c.parakeet![dev]!;
  const progress = new Map<string, { loaded: number; total: number }>();
  const q0 = c.parakeet![dev]!;
  const fileNames = [`encoder-model${q0.encoderQuant === "fp32" ? "" : "." + q0.encoderQuant}.onnx`, `decoder_joint-model${q0.decoderQuant === "fp32" ? "" : "." + q0.decoderQuant}.onnx`, "vocab.txt"];
  let before = 0;
  for (const n of fileNames) before += await parakeetEntrySize(`hf-${c.repo}-main--${n}`);
  const t0 = performance.now();
  const wasmPaths = `${location.origin}/ort/pk/`;
  const got = await pk.getParakeetModel(c.repo, {
    encoderQuant: q.encoderQuant,
    decoderQuant: q.decoderQuant,
    backend: dev === "webgpu" ? "webgpu-hybrid" : "wasm",
    preprocessorBackend: "js",
    progress: (p: FileProgress) => {
      progress.set(p.file, { loaded: p.loaded, total: p.total });
      post({ type: "progress", id, p });
    },
  } as any);
  const tDl = performance.now();
  post({ type: "phase", id, phase: "creating ONNX sessions" });
  const model = await pk.fromUrls({
    ...got.urls,
    filenames: got.filenames,
    backend: dev === "webgpu" ? "webgpu-hybrid" : "wasm",
    preprocessorBackend: "js",
    wasmPaths,
  } as any);
  const seconds = (performance.now() - t0) / 1000;
  runner = async (audio) => {
    const parts: string[] = [];
    for (const chunk of chunkAudio(audio, 60)) {
      const r: any = await model.transcribe(chunk, 16000, { returnTimestamps: false, enableProfiling: false });
      parts.push(String(r.utterance_text ?? "").trim());
    }
    return parts.join(" ").replace(/\s+/g, " ").trim();
  };
  const names = [got.filenames.encoder, got.filenames.decoder, "vocab.txt"];
  const files: { file: string; bytes: number }[] = [];
  for (const n of names) files.push({ file: n, bytes: await parakeetEntrySize(`hf-${c.repo}-main--${n}`) });
  const downloaded = Math.max(0, files.reduce((a, f) => a + f.bytes, 0) - before);
  return {
    seconds,
    downloadSeconds: (tDl - t0) / 1000,
    result: {
      files,
      downloadBytes: files.reduce((a, f) => a + f.bytes, 0),
      downloadedBytes: downloaded,
      runtime: `parakeet.js ${dev === "webgpu" ? "webgpu(encoder)+wasm(decoder)" : "wasm"}`,
      dtype: `encoder=${q.encoderQuant},decoder=${q.decoderQuant}`,
    },
  };
}

async function handleLoad(id: number, modelId: string, dev: Device) {
  const c = byId(modelId);
  if (!c) throw new Error(`unknown model ${modelId}`);
  if (!c.devices.includes(dev)) throw new Error(`${modelId} does not support ${dev}`);
  cfg = c;
  device = dev;
  const env = await envInfo();
  if (dev === "webgpu" && !env.adapter?.vendor && !env.adapter?.architecture && !env.adapter?.description) {
    // No usable adapter: fail loudly instead of silently running on WASM.
    throw new Error("WebGPU requested but navigator.gpu.requestAdapter() returned no adapter");
  }
  const r = c.family === "parakeet" ? await loadParakeet(id, c, dev) : await loadTransformersModel(id, c, dev);
  // warm-up: 2 s of near-silence compiles shaders / allocates buffers; reported separately
  const tw = performance.now();
  const silence = new Float32Array(32000);
  for (let i = 0; i < silence.length; i++) silence[i] = (Math.random() - 0.5) * 1e-3;
  await runner!(silence, c.languages.includes("de") ? "de" : "en").catch(() => "");
  const warmup = (performance.now() - tw) / 1000;
  const result: LoadResult = {
    backend: dev,
    loadSeconds: r.seconds,
    warmupSeconds: warmup,
    downloadBytes: r.result.downloadBytes ?? 0,
    downloadedBytes: r.result.downloadedBytes ?? 0,
    files: r.result.files ?? [],
    runtime: r.result.runtime ?? "",
    dtype: r.result.dtype ?? "",
    env,
  };
  post({ type: "loaded", id, result });
}

ctx.onmessage = async (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  try {
    if (m.type === "load") await handleLoad(m.id, m.opts.modelId, m.opts.device);
    else if (m.type === "transcribe") {
      if (!runner) throw new Error("no model loaded");
      const t0 = performance.now();
      const text = await runner(m.audio, m.lang);
      post({ type: "result", id: m.id, text, seconds: (performance.now() - t0) / 1000 });
    } else if (m.type === "dispose") {
      runner = undefined;
      post({ type: "disposed", id: m.id });
    }
  } catch (err: any) {
    post({ type: "error", id: m.id, message: err?.message ?? String(err), stack: err?.stack });
  }
};
