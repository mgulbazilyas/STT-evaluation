import { useEffect, useMemo, useRef, useState } from "react";
import { MODELS, NOTE_IDS, byId, noteLang, type Device } from "./lib/models";
import { SttClient } from "./lib/client";
import { MicRecorder, loadSharedAudio } from "./lib/audio";
import { cachedBytes, clearModelCaches } from "./lib/cache";
import { DEFAULT_LIVE, LiveSession, type LiveUpdate } from "./lib/live";
import { ENGINES, listModels, openRouterKeySet, transcribeRemote, type EngineKind, type LangSel, type RemoteModel, type Result } from "./lib/engines";
import type { FileProgress, LoadResult } from "./lib/protocol";

const mb = (b: number) => (b / 1e6).toFixed(0) + " MB";

/** Settings survive a page reload. */
function useStored<T>(key: string, init: T) {
  const [v, setV] = useState<T>(() => {
    try { const s = localStorage.getItem("stt." + key); return s ? (JSON.parse(s) as T) : init; } catch { return init; }
  });
  useEffect(() => { localStorage.setItem("stt." + key, JSON.stringify(v)); }, [key, v]);
  return [v, setV] as const;
}

interface Run { engine: string; model: string; input: string; audioSec: number; seconds: number; info?: string; text: string }

export default function App() {
  const [engine, setEngine] = useStored<EngineKind>("engine", "browser");
  const eng = ENGINES.find((e) => e.kind === engine) ?? ENGINES[0];

  // browser engine
  const [modelId, setModelId] = useStored("browserModel", "whisper-large-v3-turbo");
  const model = byId(modelId) ?? byId("whisper-large-v3-turbo")!;
  const [device, setDevice] = useStored<Device>("device", "webgpu");
  const [progress, setProgress] = useState<Record<string, FileProgress>>({});
  const [loaded, setLoaded] = useState<LoadResult | null>(null);
  const [cache, setCache] = useState<{ transformersJs: number; parakeet: number } | null>(null);
  const client = useRef<SttClient | null>(null);

  // remote engines
  const [remoteModels, setRemoteModels] = useState<RemoteModel[]>([]);
  const [remoteModel, setRemoteModel] = useStored<Record<string, string>>("remoteModel", {});
  const [remoteStatus, setRemoteStatus] = useState("");
  const [remoteOk, setRemoteOk] = useState(false);
  const [glossaryOn, setGlossaryOn] = useStored("glossary", true);

  // shared
  const [lang, setLang] = useStored<LangSel>("lang", "en");
  const [storedNote, setNoteId] = useStored("note", NOTE_IDS[0]);
  const noteId = NOTE_IDS.includes(storedNote) ? storedNote : NOTE_IDS[0];
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [status, setStatus] = useState("idle");
  const [last, setLast] = useState<(Result & { audioSec: number }) | null>(null);
  const [text, setText] = useState("");
  const [history, setHistory] = useState<Run[]>([]);
  const [recording, setRecording] = useState(false);
  const mic = useRef(new MicRecorder());
  const live = useRef<LiveSession | null>(null);
  const [liveOn, setLiveOn] = useState(false);
  const [liveU, setLiveU] = useState<LiveUpdate | null>(null);

  useEffect(() => { fetch("/notes.json").then((r) => r.json()).then(setNotes).catch(() => {}); }, []);
  useEffect(() => { void cachedBytes().then(setCache); }, [loaded]);
  useEffect(() => { if (!model.devices.includes(device)) setDevice(model.devices[0]); }, [model, device]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => client.current?.terminate(), []);

  const stored = remoteModel[engine];
  const curRemote = stored && remoteModels.some((m) => m.id === stored) ? stored : remoteModels[0]?.id ?? "";
  const listReq = useRef(0);
  async function refreshRemote(kind = engine) {
    const my = ++listReq.current; // a slower answer for a previous engine must not win
    setRemoteOk(false); setRemoteModels([]); setRemoteStatus(kind === "browser" ? "" : "checking...");
    if (kind === "browser") return;
    try {
      const r = await listModels(kind);
      if (my !== listReq.current) return;
      setRemoteModels(r.models); setRemoteStatus(r.status);
      setRemoteOk(r.models.length > 0 && (kind !== "openrouter" || openRouterKeySet));
    } catch (e: any) {
      if (my !== listReq.current) return;
      setRemoteStatus(`not reachable (${e.message.slice(0, 120)}) – is it running? ./playground.sh starts the local servers`);
    }
  }
  useEffect(() => { void refreshRemote(engine); }, [engine]); // eslint-disable-line react-hooks/exhaustive-deps

  const totalLoaded = useMemo(() => Object.values(progress).reduce((a, p) => a + p.loaded, 0), [progress]);
  const totalSize = useMemo(() => Object.values(progress).reduce((a, p) => a + p.total, 0), [progress]);

  async function loadBrowser() {
    client.current?.terminate();
    client.current = new SttClient();
    setLoaded(null); setProgress({}); setStatus("loading model...");
    try {
      const r = await client.current.load({ modelId: model.id, device }, {
        onProgress: (p) => setProgress((s) => ({ ...s, [p.file]: p })),
        onPhase: setStatus,
      });
      setLoaded(r); setStatus("ready");
    } catch (e: any) { setStatus("error: " + e.message); }
  }
  // a different browser model/device needs a new Load
  useEffect(() => { if (client.current) { client.current.terminate(); client.current = null; setLoaded(null); } }, [modelId, device]);

  const ready = engine === "browser" ? !!loaded : remoteOk && !!curRemote;
  const modelLabel = engine === "browser" ? `${model.id} (${device})` : curRemote + (glossaryOn ? " +glossary" : "");
  const effLang: LangSel = engine === "browser" && model.family === "parakeet" ? "auto" : lang;
  const engineName = eng.label.split(" (")[0];

  /** The one function every input (file, recording, live) goes through. */
  async function transcribe(audio: Float32Array): Promise<Result> {
    if (engine === "browser") {
      if (!client.current) throw new Error("load the browser model first");
      return client.current.transcribe(audio, effLang);
    }
    return transcribeRemote(engine, curRemote, audio, effLang, glossaryOn);
  }

  async function run(audio: Float32Array, input: string) {
    setStatus(`transcribing with ${engineName}...`); setText(""); setLiveU(null);
    try {
      const r = await transcribe(audio);
      const audioSec = audio.length / 16000;
      setText(r.text); setLast({ ...r, audioSec }); setStatus("ready");
      setHistory((h) => [{ engine: engineName, model: modelLabel, input, audioSec, seconds: r.seconds, info: r.info, text: r.text }, ...h]);
    } catch (e: any) { setStatus("error: " + e.message); }
  }

  async function toggleMic() {
    if (!recording) {
      try { await mic.current.start(); setRecording(true); setStatus("recording..."); } catch (e: any) { setStatus("error: " + e.message); }
    } else { setRecording(false); await run(await mic.current.stop(), "microphone"); }
  }

  async function toggleLive() {
    if (!liveOn) {
      live.current = new LiveSession(transcribe, setLiveU, { ...DEFAULT_LIVE, stepSeconds: eng.live.stepSeconds });
      setText(""); setLiveU(null); setLast(null);
      try { await live.current.start(); setLiveOn(true); setStatus("live: listening"); }
      catch (e: any) { setStatus("error: " + e.message); }
    } else {
      setLiveOn(false); setStatus("live: finishing last phrase...");
      const t = await live.current!.stop();
      setText(t); setStatus("ready");
      setHistory((h) => [{ engine: engineName, model: modelLabel, input: "live mic", audioSec: 0, seconds: 0, info: "live", text: t }, ...h]);
    }
  }

  const box: React.CSSProperties = { border: "1px solid #ddd", borderRadius: 8, padding: "10px 14px", marginBottom: 12 };
  const busy = liveOn || recording || status.startsWith("transcribing") || status.startsWith("loading") || status.startsWith("live");
  return (
    <main style={{ fontFamily: "system-ui", maxWidth: 980, margin: "1.2rem auto", padding: "0 1rem" }}>
      <h1 style={{ marginBottom: 4 }}>Speech-to-text playground</h1>
      <p style={{ color: "#555", marginTop: 0 }}>One interface for every option from ticket #181. Pick an engine and a model, then record, go live or run a test note.</p>

      <section style={box}>
        <b>1. Engine</b>{" "}
        <span style={{ display: "inline-flex", gap: 6, flexWrap: "wrap" }}>
          {ENGINES.map((e) => (
            <button key={e.kind} disabled={busy} onClick={() => { if (e.kind !== engine) { setRemoteModels([]); setRemoteOk(false); setRemoteStatus(e.kind === "browser" ? "" : "checking..."); setEngine(e.kind); } }}
              style={{ padding: "4px 10px", borderRadius: 14, border: "1px solid #888", background: engine === e.kind ? "#222" : "#fff", color: engine === e.kind ? "#fff" : "#222" }}>
              {e.label}
            </button>
          ))}
        </span>
        <div style={{ fontSize: 13, color: "#555", marginTop: 6 }}>Audio goes to: <b>{eng.where}</b></div>

        <div style={{ marginTop: 10 }}>
          <b>Model</b>{" "}
          {engine === "browser" ? (
            <>
              <select aria-label="browser model" value={model.id} disabled={busy} onChange={(e) => setModelId(e.target.value)}>
                {MODELS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
              </select>{" "}
              <select aria-label="device" value={device} disabled={busy} onChange={(e) => setDevice(e.target.value as Device)}>
                {model.devices.map((d) => <option key={d}>{d}</option>)}
              </select>{" "}
              <button disabled={busy} onClick={loadBrowser}>{loaded ? "Reload" : "Load"} (~{model.approxMB[device]} MB)</button>{" "}
              <button disabled={busy} onClick={async () => { await clearModelCaches(); setCache(await cachedBytes()); }}>Clear model cache</button>
              <div style={{ fontSize: 13, color: "#555", marginTop: 6 }}>
                {model.note} {cache && <>Cached on disk: {mb(cache.transformersJs + cache.parakeet)}.</>}{" "}
                {loaded && <>Loaded: <b>{loaded.backend}</b>, {mb(loaded.downloadBytes)}, {loaded.loadSeconds.toFixed(1)} s {loaded.downloadedBytes > 0 ? "(downloaded)" : "(from cache)"} + {loaded.warmupSeconds.toFixed(1)} s warm-up.</>}
              </div>
              {status.startsWith("loading") && totalSize > 0 && (
                <div><progress value={totalLoaded} max={totalSize} style={{ width: "100%" }} /> {mb(totalLoaded)} / {mb(totalSize)}</div>
              )}
            </>
          ) : (
            <>
              <select aria-label="remote model" value={curRemote} disabled={busy || !remoteModels.length} style={{ maxWidth: 560 }}
                onChange={(e) => setRemoteModel({ ...remoteModel, [engine]: e.target.value })}>
                {remoteModels.map((m) => <option key={m.id} value={m.id}>{m.label}{m.note ? ` – ${m.note}` : ""}</option>)}
              </select>{" "}
              <button disabled={busy} onClick={() => refreshRemote()}>Refresh</button>{" "}
              <label><input type="checkbox" checked={glossaryOn} onChange={(e) => setGlossaryOn(e.target.checked)} /> glossary prompt</label>
              <div data-testid="remote-status" style={{ fontSize: 13, color: remoteOk ? "#2a6" : "#b50", marginTop: 6 }}>{remoteStatus}</div>
              {engine === "backend" && <div style={{ fontSize: 12, color: "#777" }}>Switching the backend model loads it on the first request (several seconds; first use of a model may download it).</div>}
            </>
          )}
        </div>
      </section>

      <section style={box}>
        <b>2. Audio</b>{" "}
        Language{" "}
        <select aria-label="language" value={effLang} disabled={busy || effLang !== lang} onChange={(e) => setLang(e.target.value as LangSel)}>
          <option>en</option><option>de</option><option>auto</option>
        </select>{" "}
        <button disabled={!ready || liveOn} onClick={toggleMic}>{recording ? "■ Stop and transcribe" : "Record, then transcribe"}</button>{" "}
        <button disabled={!ready || recording} onClick={toggleLive} style={{ fontWeight: 600, color: liveOn ? "#b00" : undefined }}>
          {liveOn ? "■ Stop live" : "● Live transcription"}
        </button>
        {eng.live.warn && <span style={{ fontSize: 12, color: "#b50" }}> {eng.live.warn}</span>}
        <div style={{ marginTop: 8 }}>
          Test note{" "}
          <select aria-label="test note" value={noteId} disabled={busy} onChange={(e) => { setNoteId(e.target.value); setLang(noteLang(e.target.value)); }}>
            {NOTE_IDS.map((n) => <option key={n}>{n}</option>)}
          </select>{" "}
          <button disabled={!ready || busy} onClick={async () => run(await loadSharedAudio(noteId), noteId)}>Transcribe note</button>
          <audio controls src={`/audio/${noteId}.wav`} style={{ verticalAlign: "middle", marginLeft: 8, height: 30 }} />
        </div>
      </section>

      <section style={box}>
        <b>3. Result</b> <span data-testid="status" style={{ color: status.startsWith("error") ? "#b00" : "#555" }}>Status: {status}</span>
        {(liveOn || liveU) && (
          <div style={{ border: "1px solid #ccc", borderRadius: 6, padding: 10, margin: "8px 0", minHeight: 80, fontSize: 18, lineHeight: 1.5 }}>
            <span data-testid="committed">{liveU?.committed}</span>{" "}
            <span data-testid="tentative" style={{ color: "#999", fontStyle: "italic" }}>{liveU?.tentative}</span>
            {liveOn && <span style={{ color: "#b00" }}> ▍</span>}
            <div data-testid="livestats" style={{ fontSize: 12, color: "#666", marginTop: 8, display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
              <span style={{ display: "inline-block", width: 80, height: 6, background: "#eee" }}>
                <span style={{ display: "block", height: 6, width: `${Math.min(100, (liveU?.level ?? 0) * 800)}%`, background: liveU?.speaking ? "#2a2" : "#aaa" }} />
              </span>
              <span>segment {liveU?.segmentSeconds.toFixed(1) ?? "0.0"} s</span>
              {liveU?.lastRun && <span>last update: {liveU.lastRun.seconds.toFixed(2)} s for {liveU.lastRun.audioSeconds.toFixed(1)} s audio</span>}
              <span>{liveU?.runs ?? 0} model calls</span>
              <span>black = final, <i style={{ color: "#999" }}>grey = preview</i></span>
            </div>
          </div>
        )}
        {last && <div style={{ fontSize: 13, margin: "6px 0" }}>{last.seconds.toFixed(2)} s for {last.audioSec.toFixed(1)} s audio (RTF {(last.seconds / last.audioSec).toFixed(2)}){last.info ? ` · ${last.info}` : ""}</div>}
        <textarea readOnly value={text} rows={5} style={{ width: "100%" }} placeholder="Transcript" />
        <button disabled={!text} onClick={() => navigator.clipboard.writeText(text)}>Copy</button>
        {notes[noteId] && <details><summary>Reference text for {noteId}</summary><p>{notes[noteId]}</p></details>}
      </section>

      {history.length > 0 && (
        <section style={box}>
          <b>Runs this session</b> <button onClick={() => setHistory([])} style={{ fontSize: 12 }}>clear</button>
          <table data-testid="history" style={{ width: "100%", fontSize: 13, borderCollapse: "collapse", marginTop: 6 }}>
            <thead><tr style={{ textAlign: "left" }}><th>engine</th><th>model</th><th>input</th><th>time</th><th>transcript</th></tr></thead>
            <tbody>
              {history.map((r, i) => (
                <tr key={i} style={{ borderTop: "1px solid #eee", verticalAlign: "top" }}>
                  <td>{r.engine}</td><td style={{ maxWidth: 200, wordBreak: "break-all" }}>{r.model}</td><td>{r.input}</td>
                  <td>{r.seconds ? `${r.seconds.toFixed(2)} s / ${r.audioSec.toFixed(0)} s` : ""}{r.info ? <div style={{ color: "#777" }}>{r.info}</div> : null}</td>
                  <td>{r.text}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </main>
  );
}
