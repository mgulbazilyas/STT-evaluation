import type { FileProgress, FromWorker, LoadOptions, LoadResult, ToWorker } from "./protocol";

type WithoutId<T> = T extends unknown ? Omit<T, "id"> : never;
import type { Lang } from "./models";

/** Promise wrapper around the STT Web Worker. One worker = one loaded model. */
export class SttClient {
  private worker = new Worker(new URL("../worker/stt.worker.ts", import.meta.url), { type: "module" });
  private nextId = 1;
  private pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; onProgress?: (p: FileProgress) => void; onPhase?: (s: string) => void }>();

  constructor() {
    this.worker.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      const p = this.pending.get(m.id);
      if (!p) return;
      if (m.type === "progress") p.onProgress?.(m.p);
      else if (m.type === "phase") p.onPhase?.(m.phase);
      else if (m.type === "error") {
        this.pending.delete(m.id);
        p.reject(new Error(m.message));
      } else {
        this.pending.delete(m.id);
        p.resolve(m);
      }
    };
    this.worker.onerror = (e) => {
      for (const p of this.pending.values()) p.reject(new Error(e.message || "worker crashed"));
      this.pending.clear();
    };
  }

  private call<T>(msg: WithoutId<ToWorker>, hooks: { onProgress?: (p: FileProgress) => void; onPhase?: (s: string) => void } = {}, transfer: Transferable[] = []): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve, reject, ...hooks });
      this.worker.postMessage({ ...msg, id }, transfer);
    });
  }

  async load(opts: LoadOptions, hooks?: { onProgress?: (p: FileProgress) => void; onPhase?: (s: string) => void }): Promise<LoadResult> {
    const m = await this.call<{ result: LoadResult }>({ type: "load", opts }, hooks);
    return m.result;
  }
  async transcribe(audio: Float32Array, lang: Lang | "auto"): Promise<{ text: string; seconds: number }> {
    const copy = audio.slice(); // keep the caller's buffer; the copy is transferred
    return this.call({ type: "transcribe", audio: copy, lang }, {}, [copy.buffer]);
  }
  async dispose() {
    await this.call({ type: "dispose" });
    this.worker.terminate();
  }
  terminate() {
    this.worker.terminate();
  }
}
