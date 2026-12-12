import { useEffect, useState } from "react";
import { SttClient } from "./lib/client";
import { loadSharedAudio } from "./lib/audio";
import { cachedBytes, clearModelCaches } from "./lib/cache";
import { byId, noteLang, type Device } from "./lib/models";
import type { LoadResult } from "./lib/protocol";

/**
 * Bench page. Driven from Node/Playwright through window.__bench (see bench/run.mjs),
 * or by hand: /bench?model=whisper-tiny&device=webgpu&notes=EN-A,DE-A&auto=1
 */
declare global { interface Window { __bench: any; __benchResults: any[]; } }

export default function Bench() {
  const [log, setLog] = useState<string[]>([]);
  useEffect(() => {
    const push = (s: string) => setLog((l) => [...l.slice(-200), s]);
    let client: SttClient | null = null;
    window.__benchResults = [];
    window.__bench = {
      ready: true,
      async env() {
        const gpu = (navigator as any).gpu;
        const out: any = { userAgent: navigator.userAgent, crossOriginIsolated: self.crossOriginIsolated, hardwareConcurrency: navigator.hardwareConcurrency, deviceMemory: (navigator as any).deviceMemory, webgpu: !!gpu };
        try {
          const a = await gpu?.requestAdapter();
          if (a) {
            out.adapter = { ...(a.info ? { vendor: a.info.vendor, architecture: a.info.architecture, device: a.info.device, description: a.info.description } : {}), isFallbackAdapter: a.isFallbackAdapter };
            out.features = [...a.features];
            out.shaderF16 = a.features.has("shader-f16");
          }
        } catch (e) { out.adapterError = String(e); }
        return out;
      },
      async clearCaches() { await clearModelCaches(); return cachedBytes(); },
      cachedBytes,
      /** wall = from worker spawn to ready (what a user waits), worker numbers are inside `result` */
      async load(modelId: string, device: Device): Promise<{ wall: number; result: LoadResult }> {
        client?.terminate();
        client = new SttClient();
        const t0 = performance.now();
        let last = 0;
        const result = await client.load({ modelId, device }, {
          onProgress: (p) => { if (performance.now() - last > 1000) { last = performance.now(); push(`${p.file} ${(p.loaded / 1e6).toFixed(0)}/${(p.total / 1e6).toFixed(0)} MB`); } },
          onPhase: push,
        });
        const wall = (performance.now() - t0) / 1000;
        push(`loaded ${modelId} ${device} in ${wall.toFixed(1)}s`);
        return { wall, result };
      },
      async run(noteId: string, modelId: string) {
        if (!client) throw new Error("no model loaded");
        const audio = await loadSharedAudio(noteId);
        const m = byId(modelId)!;
        const lang = m.family === "parakeet" ? "auto" : noteLang(noteId);
        const r = await client.transcribe(audio, lang);
        push(`${noteId}: ${r.seconds.toFixed(2)}s  ${r.text.slice(0, 80)}`);
        return { text: r.text, seconds: r.seconds, audioSeconds: audio.length / 16000, languageHint: lang };
      },
      async dispose() { try { await client?.dispose(); } catch { /* ignore */ } client = null; },
    };

    // manual mode
    const q = new URLSearchParams(location.search);
    if (q.get("auto") === "1" && q.get("model")) {
      (async () => {
        const modelId = q.get("model")!, device = (q.get("device") ?? "webgpu") as Device;
        const notes = (q.get("notes") ?? "EN-A,DE-A").split(",");
        try {
          const { wall, result } = await window.__bench.load(modelId, device);
          window.__benchResults.push({ type: "load", wall, result });
          for (const n of notes) window.__benchResults.push({ type: "run", note: n, ...(await window.__bench.run(n, modelId)) });
        } catch (e: any) { window.__benchResults.push({ type: "error", message: e.message }); }
        window.__benchResults.push({ type: "done" });
      })();
    }
  }, []);
  return <pre id="bench-log" style={{ fontSize: 12 }}>{log.join("\n")}</pre>;
}
