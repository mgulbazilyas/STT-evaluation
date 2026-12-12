export type Device = "webgpu" | "wasm";
export type Family = "whisper" | "moonshine" | "parakeet";
export type Lang = "en" | "de";

export interface ModelConfig {
  /** stable id used by the UI, ?model= and ./bench.sh --models */
  id: string;
  label: string;
  family: Family;
  /** Hugging Face repo */
  repo: string;
  variant: "plain" | "glossary-prompt";
  languages: Lang[];
  /** devices the config can run on, and the ones ./bench.sh runs by default */
  devices: Device[];
  defaultDevices: Device[];
  /** transformers.js dtype per device (whisper/moonshine) */
  dtype?: Partial<Record<Device, string | Record<string, string>>>;
  /** parakeet.js quantisation per device */
  parakeet?: Partial<Record<Device, { encoderQuant: "int8" | "fp16" | "fp32"; decoderQuant: "int8" | "fp16" | "fp32" }>>;
  /** approximate download (MB) per device, from the HF file listing; real value is measured at runtime */
  approxMB: Partial<Record<Device, number>>;
  /** included in `./bench.sh` default model set */
  defaultBench: boolean;
  note?: string;
}

const W = (o: Partial<ModelConfig> & Pick<ModelConfig, "id" | "label" | "repo" | "approxMB">): ModelConfig => ({
  family: "whisper",
  variant: "plain",
  languages: ["en", "de"],
  devices: ["webgpu", "wasm"],
  defaultDevices: ["webgpu", "wasm"],
  defaultBench: true,
  ...o,
});

// dtype => file suffix in the HF repo: fp32 "", fp16 "_fp16", q8 "_quantized", q4 "_q4", q4f16 "_q4f16"
const GPU_SMALL = { encoder_model: "fp32", decoder_model_merged: "q4" };
const WASM_Q8 = { encoder_model: "q8", decoder_model_merged: "q8" };

export const MODELS: ModelConfig[] = [
  W({ id: "whisper-tiny", label: "Whisper tiny (multilingual)", repo: "onnx-community/whisper-tiny", dtype: { webgpu: GPU_SMALL, wasm: WASM_Q8 }, approxMB: { webgpu: 33 + 87, wasm: 10 + 31 } }),
  W({ id: "whisper-base", label: "Whisper base (multilingual)", repo: "onnx-community/whisper-base", dtype: { webgpu: GPU_SMALL, wasm: WASM_Q8 }, approxMB: { webgpu: 83 + 124, wasm: 23 + 54 } }),
  W({ id: "whisper-small", label: "Whisper small (multilingual)", repo: "onnx-community/whisper-small", dtype: { webgpu: GPU_SMALL, wasm: WASM_Q8 }, approxMB: { webgpu: 353 + 233, wasm: 92 + 157 } }),
  W({
    id: "whisper-small+glossary",
    label: "Whisper small + glossary prompt",
    repo: "onnx-community/whisper-small",
    variant: "glossary-prompt",
    dtype: { webgpu: GPU_SMALL, wasm: WASM_Q8 },
    approxMB: { webgpu: 353 + 233, wasm: 92 + 157 },
    defaultDevices: ["webgpu"],
    note: "Manual decoder prompt (<|startofprev|> glossary): transformers.js declares prompt_ids but does not implement it.",
  }),
  W({
    id: "whisper-small-fp16",
    label: "Whisper small fp16",
    repo: "onnx-community/whisper-small",
    devices: ["webgpu"],
    defaultDevices: ["webgpu"],
    dtype: { webgpu: { encoder_model: "fp16", decoder_model_merged: "fp16" } },
    approxMB: { webgpu: 177 + 309 },
    defaultBench: false,
  }),
  W({
    id: "whisper-small-fp16+glossary",
    label: "Whisper small fp16 + glossary word list",
    repo: "onnx-community/whisper-small", variant: "glossary-prompt",
    devices: ["webgpu"],
    defaultDevices: ["webgpu"],
    dtype: { webgpu: { encoder_model: "fp16", decoder_model_merged: "fp16" } },
    approxMB: { webgpu: 177 + 309 },
    defaultBench: false,
  }),
  W({
    id: "whisper-large-v3-turbo",
    label: "Whisper large-v3-turbo (q4f16, the ~500 MB model)",
    repo: "onnx-community/whisper-large-v3-turbo",
    devices: ["webgpu", "wasm"],
    defaultDevices: ["webgpu"],
    dtype: { webgpu: { encoder_model: "q4f16", decoder_model_merged: "q4f16" }, wasm: { encoder_model: "q4", decoder_model_merged: "q4" } },
    approxMB: { webgpu: 370 + 194, wasm: 425 + 334 },
    note: "WebGPU is the intended path. WASM is opt-in (--devices wasm): q4 weights, very slow.",
  }),
  W({
    id: "whisper-large-v3-turbo+glossary",
    label: "Whisper large-v3-turbo q4f16 + glossary prompt",
    repo: "onnx-community/whisper-large-v3-turbo",
    variant: "glossary-prompt",
    devices: ["webgpu", "wasm"],
    defaultDevices: ["webgpu"],
    dtype: { webgpu: { encoder_model: "q4f16", decoder_model_merged: "q4f16" }, wasm: { encoder_model: "q4", decoder_model_merged: "q4" } },
    approxMB: { webgpu: 370 + 194, wasm: 425 + 334 },
  }),
  W({
    id: "whisper-large-v3-turbo-fp16",
    label: "Whisper large-v3-turbo (fp16 encoder + q4 decoder, the official demo dtype)",
    repo: "onnx-community/whisper-large-v3-turbo",
    devices: ["webgpu"],
    defaultDevices: ["webgpu"],
    dtype: { webgpu: { encoder_model: "fp16", decoder_model_merged: "q4" } },
    approxMB: { webgpu: 1274 + 334 },
    defaultBench: false,
    note: "Reference for the quality loss of q4f16 vs fp16 encoder. 1.6 GB: not a realistic browser download.",
  }),
  {
    id: "moonshine-base",
    label: "Moonshine base (EN only, speed reference)",
    family: "moonshine",
    repo: "onnx-community/moonshine-base-ONNX",
    variant: "plain",
    languages: ["en"],
    devices: ["webgpu", "wasm"],
    defaultDevices: ["webgpu", "wasm"],
    dtype: { webgpu: { encoder_model: "fp32", decoder_model_merged: "q4" }, wasm: { encoder_model: "q8", decoder_model_merged: "q8" } },
    approxMB: { webgpu: 81 + 73, wasm: 21 + 42 },
    defaultBench: true,
  },
  {
    id: "parakeet-tdt-0.6b-v3",
    label: "Parakeet TDT 0.6B v3 (parakeet.js, 25 languages incl. EN+DE)",
    family: "parakeet",
    repo: "ysdede/parakeet-tdt-0.6b-v3-onnx",
    variant: "plain",
    languages: ["en", "de"],
    devices: ["webgpu", "wasm"],
    defaultDevices: ["webgpu", "wasm"],
    // webgpu: fp16 encoder on WebGPU + int8 decoder on WASM; wasm: int8 everywhere
    parakeet: { webgpu: { encoderQuant: "fp16", decoderQuant: "int8" }, wasm: { encoderQuant: "int8", decoderQuant: "int8" } },
    approxMB: { webgpu: 1239 + 18, wasm: 652 + 18 },
    defaultBench: true,
    note: "int8 encoder is NOT usable on the WebGPU EP (parakeet.js forces fp32 = 2.4 GB), hence fp16 on WebGPU.",
  },
];

export const byId = (id: string) => MODELS.find((m) => m.id === id);
export const NOTE_IDS = ["EN-A", "EN-B", "EN-C", "EN-B-noisy", "EN-C-noisy", "DE-A", "DE-B", "DE-C", "DE-B-noisy", "DE-C-noisy"];
export const noteLang = (noteId: string): Lang => (noteId.startsWith("DE") ? "de" : "en");
