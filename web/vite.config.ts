import { defineConfig, loadEnv, type ProxyOptions } from "vite";
import react from "@vitejs/plugin-react";

// Cross-origin isolation (COOP/COEP) is required for multi-threaded WASM
// (SharedArrayBuffer). Hugging Face serves model files with CORS headers, so
// `require-corp` still lets us fetch them in cors mode.
const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig(({ mode }) => {
  // .env.local may hold OPENROUTER_API_KEY and override the local server URLs.
  const env = { ...process.env, ...loadEnv(mode, process.cwd(), "") };
  const key = env.OPENROUTER_API_KEY ?? "";
  const to = (target: string, prefix: string, headers: Record<string, string> = {}): ProxyOptions => ({
    target, changeOrigin: true, headers, timeout: 900_000, proxyTimeout: 900_000,
    rewrite: (p) => p.replace(prefix, ""),
  });
  // Every engine goes through this same-origin proxy: no CORS setup on the servers,
  // and the OpenRouter key is added here, so it never reaches the browser.
  const proxy = {
    "/api/backend": to(env.BACKEND_URL ?? "http://127.0.0.1:8010", "/api/backend"),
    "/api/whispercpp": to(env.WHISPERCPP_URL ?? "http://127.0.0.1:8090", "/api/whispercpp"),
    "/api/ollama": to(env.OLLAMA_URL ?? "http://127.0.0.1:11434", "/api/ollama"),
    "/api/openrouter": to("https://openrouter.ai/api/v1", "/api/openrouter", key ? { Authorization: `Bearer ${key}`, "X-Title": "STT playground (local test)" } : {}),
  };
  return {
    plugins: [react()],
    define: { __OPENROUTER_KEY_SET__: JSON.stringify(Boolean(key)) },
    server: { port: 5183, strictPort: true, headers: isolationHeaders, proxy },
    preview: { port: 5183, strictPort: true, headers: isolationHeaders, proxy },
    worker: { format: "es" },
    build: { target: "esnext", chunkSizeWarningLimit: 4000 },
    optimizeDeps: { exclude: ["@huggingface/transformers", "parakeet.js", "onnxruntime-web"] },
  };
});
