/**
 * One interface over every STT option we tested, so the UI can switch with one setting:
 *   browser    – transformers.js / parakeet.js in a Web Worker (this project, no server)
 *   backend    – 01-backend-hf FastAPI (mlx-whisper, faster-whisper, parakeet-mlx, ...)
 *   whispercpp – 04-native-whispercpp whisper-server
 *   ollama     – local audio LLM via Ollama (OpenAI-compatible chat + input_audio)
 *   openrouter – cloud audio LLMs via OpenRouter (key stays in the Vite dev server)
 * All servers are reached through the Vite proxy (/api/...), see vite.config.ts.
 */
import type { Lang } from "./models";

export type EngineKind = "browser" | "backend" | "whispercpp" | "ollama" | "openrouter";
export type LangSel = Lang | "auto";

export interface EngineInfo {
  kind: EngineKind;
  label: string;
  where: string; // where the audio goes
  live: { stepSeconds: number; warn?: string }; // live-mode pacing for this engine
}
export const ENGINES: EngineInfo[] = [
  { kind: "browser", label: "Browser (in-page model)", where: "stays in this browser tab", live: { stepSeconds: 0.4 } },
  { kind: "backend", label: "Backend (Python, 01-backend-hf)", where: "local FastAPI server :8010", live: { stepSeconds: 0.4 } },
  { kind: "whispercpp", label: "whisper.cpp server (04)", where: "local whisper-server :8090", live: { stepSeconds: 0.4 } },
  { kind: "ollama", label: "Ollama audio LLM (local)", where: "local Ollama :11434", live: { stepSeconds: 1.2, warn: "LLMs are slower; the preview updates less often." } },
  { kind: "openrouter", label: "OpenRouter audio LLM (cloud)", where: "OpenRouter → model provider (leaves this machine)", live: { stepSeconds: 2.5, warn: "Every preview update is a paid API call." } },
];

export interface RemoteModel { id: string; label: string; note?: string }
export interface Result { text: string; seconds: number; info?: string }

declare const __OPENROUTER_KEY_SET__: boolean;
export const openRouterKeySet = __OPENROUTER_KEY_SET__;

// ---------- audio helpers ----------
export function wavBlob(audio: Float32Array, sr = 16000): Blob {
  const buf = new ArrayBuffer(44 + audio.length * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + audio.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, audio.length * 2, true);
  for (let i = 0; i < audio.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, audio[i])) * 0x7fff, true);
  return new Blob([buf], { type: "audio/wav" });
}
async function wavBase64(audio: Float32Array) {
  const bytes = new Uint8Array(await wavBlob(audio).arrayBuffer());
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

let glossaryCache: Record<string, string> | null = null;
export async function glossary(lang: LangSel, full = false): Promise<string> {
  if (!glossaryCache) {
    const txt = await (await fetch("/glossary_prompt.txt")).text();
    // lines "EN: ...", "DE: ..." (short, fit Whisper's ~223-token prompt) and "LLM: ..." (extra terms, audio LLMs only)
    glossaryCache = Object.fromEntries(txt.split("\n").filter((l) => /^[A-Z]+:/.test(l)).map((l) => [l.slice(0, l.indexOf(":")).toLowerCase(), l.slice(l.indexOf(":") + 1).trim()]));
  }
  const g = glossaryCache;
  const base = lang === "auto" ? `${g.en} ${g.de}` : g[lang] ?? "";
  return full && g.llm ? `${base} ${g.llm}` : base;
}

async function check(r: Response) {
  if (!r.ok) {
    let msg = await r.text().catch(() => "");
    try { const j = JSON.parse(msg); msg = j.detail ?? j.error?.message ?? j.error ?? msg; } catch { /* plain text */ }
    throw new Error(`HTTP ${r.status}: ${String(msg).slice(0, 300)}`);
  }
  return r;
}

// ---------- model lists / health ----------
export async function listModels(kind: EngineKind): Promise<{ models: RemoteModel[]; status: string }> {
  if (kind === "backend") {
    const j = await (await check(await fetch("/api/backend/models"))).json();
    const models = j.models.map((m: any) => ({ id: m.id, label: `${m.model} · ${m.runtime} · ${m.device}`, note: m.prompt_supported ? "" : "no glossary prompt" }));
    const loaded = j.models.find((m: any) => m.id === j.loaded) ?? j.models.find((m: any) => j.loaded_key?.endsWith(m.id));
    return { models, status: `running, loaded now: ${loaded?.model ?? j.loaded}` };
  }
  if (kind === "whispercpp") {
    await check(await fetch("/api/whispercpp/"));
    return { models: [{ id: "server", label: "model chosen when the server was started" }], status: "running" };
  }
  if (kind === "ollama") {
    const tags = await (await check(await fetch("/api/ollama/api/tags"))).json();
    const models: RemoteModel[] = [];
    for (const m of tags.models ?? []) {
      const show = await (await fetch("/api/ollama/api/show", { method: "POST", body: JSON.stringify({ model: m.name }) })).json().catch(() => ({}));
      if ((show.capabilities ?? []).includes("audio")) models.push({ id: m.name, label: `${m.name} (${(m.size / 1e9).toFixed(1)} GB)` });
    }
    return { models, status: models.length ? `running, ${models.length} model(s) with audio input` : "running, but no installed model accepts audio" };
  }
  if (kind === "openrouter") {
    const j = await (await check(await fetch("/api/openrouter/models"))).json();
    const models: RemoteModel[] = (j.data ?? [])
      .filter((m: any) => (m.architecture?.input_modalities ?? []).includes("audio") && !String(m.id).endsWith(":batch"))
      .map((m: any) => {
        const p = Number(m.pricing?.input_audio ?? m.pricing?.audio ?? m.pricing?.prompt ?? 0) * 1e6;
        return { id: m.id, label: `${m.id}${p ? `  ($${p.toFixed(2)}/M audio tok)` : ""}` };
      });
    return { models, status: openRouterKeySet ? `${models.length} models accept audio` : `${models.length} models accept audio – no API key: put OPENROUTER_API_KEY in 03-browser-react/.env.local and restart` };
  }
  return { models: [], status: "" };
}

// ---------- transcription ----------
const llmPrompt = (lang: LangSel, gl: string) =>
  `Transcribe this audio recording word for word${lang === "auto" ? " in the language that is spoken" : ` in ${lang === "de" ? "German" : "English"}`}. ` +
  `Do NOT translate, summarise or answer. Keep numbers and units as spoken (e.g. "1,500 kilograms", "12.5 s"). ` +
  `Output only the transcript text, nothing else. Engineering terms that may occur: ${gl}`;

export async function transcribeRemote(kind: EngineKind, model: string, audio: Float32Array, lang: LangSel, useGlossary: boolean): Promise<Result> {
  const t0 = performance.now();
  const secs = () => (performance.now() - t0) / 1000;
  if (kind === "backend") {
    const f = new FormData();
    f.append("audio", wavBlob(audio), "audio.wav");
    if (lang !== "auto") f.append("language", lang);
    f.append("glossary", String(useGlossary));
    f.append("config", model);
    const j = await (await check(await fetch("/api/backend/transcribe", { method: "POST", body: f }))).json();
    return { text: j.text, seconds: j.seconds, info: j.load_seconds ? `model switched, load ${j.load_seconds} s` : `${j.runtime}` };
  }
  if (kind === "whispercpp") {
    const f = new FormData();
    f.append("file", wavBlob(audio), "audio.wav");
    f.append("response_format", "json");
    f.append("temperature", "0");
    f.append("language", lang);
    if (useGlossary) f.append("prompt", await glossary(lang));
    const j = await (await check(await fetch("/api/whispercpp/inference", { method: "POST", body: f }))).json();
    return { text: String(j.text ?? "").trim(), seconds: secs() };
  }
  if (kind === "ollama" || kind === "openrouter") {
    const body: any = {
      model, temperature: 0, stream: false,
      messages: [{ role: "user", content: [
        { type: "text", text: llmPrompt(lang, useGlossary ? await glossary(lang, true) : "(none given)") },
        { type: "input_audio", input_audio: { data: await wavBase64(audio), format: "wav" } },
      ] }],
    };
    if (kind === "ollama") body.reasoning_effort = "none"; // thinking costs 25-40 s per note
    else body.usage = { include: true };
    const url = kind === "ollama" ? "/api/ollama/v1/chat/completions" : "/api/openrouter/chat/completions";
    const j = await (await check(await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }))).json();
    if (j.error) throw new Error(j.error.message ?? JSON.stringify(j.error));
    const text = String(j.choices?.[0]?.message?.content ?? "").replace(/^["“]|["”]$/g, "").trim();
    const cost = j.usage?.cost != null ? `cost $${Number(j.usage.cost).toFixed(5)}` : undefined;
    return { text, seconds: secs(), info: cost ?? j.model };
  }
  throw new Error(`not a remote engine: ${kind}`);
}
