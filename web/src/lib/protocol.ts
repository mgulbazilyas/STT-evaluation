import type { Device, Lang } from "./models";

export interface LoadOptions {
  modelId: string;
  device: Device;
}
export interface FileProgress {
  file: string;
  loaded: number;
  total: number;
}
export type ToWorker =
  | { type: "load"; id: number; opts: LoadOptions }
  | { type: "transcribe"; id: number; audio: Float32Array; lang: Lang | "auto" }
  | { type: "dispose"; id: number };

export interface EnvInfo {
  crossOriginIsolated: boolean;
  hardwareConcurrency: number;
  webgpu: boolean;
  adapter?: Record<string, unknown>;
  features?: string[];
  limits?: Record<string, number>;
}
export interface LoadResult {
  backend: Device; // backend actually used
  loadSeconds: number; // download/cache read + session creation, excludes warm-up
  warmupSeconds: number; // first inference on 2 s silence (shader compile etc.)
  downloadBytes: number; // total size of the model files (cold: downloaded, warm: read from cache)
  downloadedBytes: number; // bytes actually fetched over the network in this load (0 when cached)
  files: { file: string; bytes: number }[];
  runtime: string;
  dtype: string;
  env: EnvInfo;
}
export type FromWorker =
  | { type: "progress"; id: number; p: FileProgress; phase?: string }
  | { type: "phase"; id: number; phase: string }
  | { type: "loaded"; id: number; result: LoadResult }
  | { type: "result"; id: number; text: string; seconds: number }
  | { type: "disposed"; id: number }
  | { type: "error"; id: number; message: string; stack?: string };
