# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["faster-whisper", "psutil", "jiwer", "playwright"]
# ///
"""Speech-to-text benchmark: Whisper large-v3-turbo vs small, backend (CPU) vs browser, with and without glossary.

    uv run bench.py                 everything
    uv run bench.py --quick         2 samples, fewer setups (smoke test)
    uv run bench.py --only backend  or: --only browser

Samples come from private/ when it holds audio, otherwise from the synthetic samples/ folder.
Writes results/REPORT.md (numbers only, safe to share) and results/raw.json (contains transcripts, keep private).
"""
import argparse, asyncio, functools, http.server, json, platform, re, shutil, statistics, string, subprocess, sys, threading, time, traceback, wave
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
RES, CACHE, DIST = ROOT / "results", ROOT / ".cache", ROOT / "web" / "dist"
PRIVATE = ROOT / "private"
BASE = PRIVATE if any((PRIVATE / "audio").glob("*.wav")) else ROOT / "samples"
GLOSSARY = next(p for p in (BASE / "glossary_words.txt", ROOT / "samples" / "glossary_words.txt") if p.exists())
PORT, MB = 5185, 2**20
lang_of = lambda n: "de" if n.startswith("DE") else "en"


# ---------- samples and scoring ----------
def load_samples():
    ids = sorted(p.stem for p in (BASE / "audio").glob("*.wav"))
    ref = {p.stem: p.read_text(encoding="utf-8").strip() for p in (BASE / "notes").glob("*.txt")}
    gt = json.loads((BASE / "ground_truth.json").read_text(encoding="utf-8"))
    base = lambda n: n.removesuffix("-noisy")
    ids = [n for n in ids if base(n) in ref]
    if not ids:
        sys.exit(f"no samples with reference text in {BASE}")
    return ids, {n: ref[base(n)] for n in ids}, {n: gt.get(base(n), []) for n in ids}


def norm(t):
    t = t.lower().replace("ß", "ss")
    t = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", t)
    t = t.replace(",", " ").translate(str.maketrans("", "", string.punctuation.replace(".", "")))
    return " ".join(re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t).split())


def score(texts, ref, checks):
    import jiwer
    wer = [jiwer.wer(norm(ref[n]), norm(t)) if t.strip() else 1.0 for n, t in texts.items()]
    ok = sum(any(re.search(p, t, re.I) for p in c["any"]) for n, t in texts.items() for c in checks[n])
    return statistics.mean(wer), ok, sum(len(checks[n]) for n in texts)


def read_wav(path):
    import numpy as np
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            sys.exit(f"{path.name}: expected 16 kHz mono 16-bit WAV")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def glossary_prompt(tok, lang):  # same rule as web/src/worker/stt.worker.ts: [names] + [language], max 200 tokens
    sec, cur = {}, "names"
    for line in GLOSSARY.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if re.fullmatch(r"\[\w+\]", line):
            cur = line[1:-1]
        else:
            sec.setdefault(cur, []).append(line)
    words = sec.get("names", []) + sec.get(lang, [])
    n = len(words)
    while n and len(tok.encode(" " + ", ".join(words[:n]) + ".", add_special_tokens=False).ids) > 200:
        n -= 1
    return ", ".join(words[:n]) + "."


# ---------- machine ----------
def system_info():
    cpu, gpus = platform.processor(), []
    try:
        if sys.platform == "win32":
            q = lambda c: subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output=True, text=True, timeout=60).stdout.strip()
            cpu = q("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name") or cpu
            gpus = [g.strip() for g in q("(Get-CimInstance Win32_VideoController).Name").splitlines() if g.strip()]
        elif sys.platform == "darwin":
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            gpus = [cpu + " (integrated)"]
    except Exception as e:
        print("system info incomplete:", e)
    return dict(os=f"{platform.system()} {platform.release()}", cpu=cpu, cores_physical=psutil.cpu_count(False), cores_logical=psutil.cpu_count(),
                ram_gb=round(psutil.virtual_memory().total / 2**30), gpus=gpus)


# ---------- backend ----------
def backend_worker(model, glossary, threads, notes):
    """Runs in its own process, so RAM and CPU belong to this setup only."""
    from faster_whisper import WhisperModel
    me, peak = psutil.Process(), [0]
    def watch():
        while True:
            peak[0] = max(peak[0], me.memory_info().rss)
            time.sleep(0.02)
    threading.Thread(target=watch, daemon=True).start()
    cpu = lambda: sum(me.cpu_times()[:2])
    t = time.perf_counter()
    m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads)
    load = time.perf_counter() - t
    out = dict(load=load, texts={}, audio=0.0, wall=0.0, cpu=0.0)
    for n in notes:
        a, lang = read_wav(BASE / "audio" / f"{n}.wav"), lang_of(n)
        pr = glossary_prompt(m.hf_tokenizer, lang) if glossary else None
        c, t = cpu(), time.perf_counter()
        # VAD skips silent tails (Whisper invents words there); default retries stay on because they stop repetition loops
        segs, _ = m.transcribe(a, language=lang, initial_prompt=pr, beam_size=5, vad_filter=True)
        out["texts"][n] = " ".join(s.text.strip() for s in segs)
        out["wall"] += time.perf_counter() - t
        out["cpu"] += cpu() - c
        out["audio"] += len(a) / 16000
    out["peak"] = peak[0] / MB
    print("RESULT " + json.dumps(out), flush=True)


def run_backend(ids, quick, add):
    from faster_whisper import download_model
    for m in ("large-v3-turbo", "small"):
        print(f"[backend] model {m}: downloading if needed", flush=True)
        download_model(m)
    logical, main = psutil.cpu_count(), min(4, psutil.cpu_count())
    runs = [(m, g, main, ids) for m in ("large-v3-turbo", "small") for g in (False, True)]
    if not quick:
        runs += [(m, False, t, ids[:2]) for m in ("large-v3-turbo", "small") for t in (1, 2, 8) if t <= logical and t != main]
    for m, g, t, notes in runs:
        print(f"[backend] {m}, {t} threads, glossary={g}, {len(notes)} samples ...", flush=True)
        p = subprocess.run([sys.executable, __file__, "--worker", json.dumps([m, g, t, notes])], stdout=subprocess.PIPE, text=True, encoding="utf-8")
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        row = dict(where=f"Backend, {t} CPU threads", kind="backend" if t == main else "threads", model=f"whisper-{m} int8", glossary=g, threads=t)
        add(row | (json.loads(line[7:]) if line else dict(error=f"worker exit code {p.returncode}")))


# ---------- browser ----------
class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = http.server.SimpleHTTPRequestHandler.extensions_map | {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json"}
    def translate_path(self, path):
        path = path.split("?")[0]
        if path.startswith("/audio/"):
            return str(BASE / "audio" / Path(path).name)
        if path == "/glossary_words.txt":
            return str(GLOSSARY)
        f = super().translate_path(path)
        return f if Path(f).is_file() else str(DIST / "index.html")
    def end_headers(self):  # needed for multi-threaded WASM
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()
    def log_message(self, *a):
        pass


def gpu_percent():
    """GPU load of the whole machine, or None when it cannot be read."""
    try:
        if sys.platform == "darwin":
            o = subprocess.check_output(["ioreg", "-r", "-d1", "-c", "IOAccelerator"], text=True)
            return float(re.search(r'"Device Utilization %"=(\d+)', o)[1])
        if shutil.which("nvidia-smi"):
            o = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True)
            return float(o.splitlines()[0])
    except Exception:
        pass
    return None


class Load:
    """CPU, RAM and GPU of one Chromium instance (all its processes) while the block runs."""
    def __init__(self, profile):
        self.tag, self.cpu, self.peak, self.gpu, self.go = str(profile), {}, 0, [], True
    def procs(self):
        roots = []
        for p in psutil.process_iter(["cmdline"]):
            if any(self.tag in a for a in (p.info["cmdline"] or [])):
                roots.append(p)
        all_ = {p.pid: p for p in roots}
        for r in roots:
            try:
                all_ |= {c.pid: c for c in r.children(recursive=True)}
            except psutil.Error:
                pass
        return list(all_.values())
    def tick(self):
        rss = 0
        for p in self.ps:
            try:
                rss += p.memory_info().rss
                c = sum(p.cpu_times()[:2])
                first, _ = self.cpu.get(p.pid, (c, c))
                self.cpu[p.pid] = (first, c)
            except psutil.Error:
                pass
        self.peak = max(self.peak, rss)
    def loop(self):
        while self.go:
            self.tick()
            g = gpu_percent()
            if g is not None:
                self.gpu.append(g)
            time.sleep(0.3)
    def __enter__(self):
        self.ps = self.procs()
        self.tick()
        self.t = time.perf_counter()
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()
        return self
    def __exit__(self, *a):
        self.wall = time.perf_counter() - self.t
        self.go = False
        self.th.join()
        self.tick()
        self.cpu_s = sum(b - a for a, b in self.cpu.values())
    def result(self):
        return dict(cpu=self.cpu_s, cores=self.cpu_s / self.wall, peak=self.peak / MB, gpu=statistics.mean(self.gpu) if self.gpu else None)


async def run_browser(ids, quick, add, info):
    from playwright.async_api import async_playwright
    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(Handler, directory=str(DIST)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url, profile = f"http://localhost:{PORT}", CACHE / "chromium-profile"
    args = ["--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]
    if sys.platform == "darwin":
        args += ["--use-angle=metal"]
    async with async_playwright() as pw:
        def launch(note):
            return pw.chromium.launch_persistent_context(str(profile), channel="chromium", headless=True, permissions=["microphone"],
                ignore_default_args=["--enable-automation"], args=args + [f"--use-file-for-fake-audio-capture={BASE / 'audio' / (note + '.wav')}%noloop"])
        async def bench_page(ctx):
            page = ctx.pages[0] if ctx.pages else await ctx.new_page()
            page.set_default_timeout(0)
            await page.goto(url + "/bench")
            await page.wait_for_function("() => window.__bench?.ready", timeout=60_000)
            return page

        ctx = await launch(ids[0])
        try:
            env = await (await bench_page(ctx)).evaluate("() => window.__bench.env()")
        finally:
            await ctx.close()
        ad = env.get("adapter") or {}
        soft = ad.get("isFallbackAdapter") or re.search(r"swiftshader|basic render|llvmpipe|warp", json.dumps(ad), re.I)
        gpu_ok = bool(ad) and not soft and bool(env.get("shaderF16"))
        info["webgpu"] = (f"yes ({ad.get('vendor')} {ad.get('architecture') or ''} {ad.get('description') or ''})".strip() if gpu_ok
                          else "software only, no real GPU" if soft else "GPU without shader-f16" if ad else "not available")
        print("[browser] WebGPU:", info["webgpu"], flush=True)

        L, S = "whisper-large-v3-turbo", "whisper-small"
        runs = []
        if gpu_ok:
            runs += [(L, "webgpu", ids), (L + "+glossary", "webgpu", ids), (S + "-fp16", "webgpu", ids), (S + "-fp16+glossary", "webgpu", ids)]
        runs += [(S, "wasm", ids), (S + "+glossary", "wasm", ids)]
        if not quick:
            runs += [(L, "wasm", ids[:2])]
        else:
            runs = runs[:1] + [(S, "wasm", ids)] if gpu_ok else runs[:1]
        for model, dev, notes in runs:
            print(f"[browser] {model} on {dev}, {len(notes)} samples ...", flush=True)
            row = dict(where="Browser, " + ("GPU (WebGPU)" if dev == "webgpu" else "CPU only (WASM)"), kind="browser", model=model.removesuffix("+glossary"), glossary=model.endswith("+glossary"))
            ctx = await launch(notes[0])
            try:
                page = await bench_page(ctx)
                lo = await asyncio.wait_for(page.evaluate("([m, d]) => window.__bench.load(m, d)", [model, dev]), 45 * 60)
                r = dict(load=lo["wall"], download=lo["result"]["downloadBytes"] / 1e6, texts={}, audio=0.0, wall=0.0)
                with Load(profile) as m:
                    for n in notes:
                        x = await asyncio.wait_for(page.evaluate("([n, m]) => window.__bench.run(n, m)", [n, model]), 45 * 60)
                        r["texts"][n] = x["text"]; r["wall"] += x["seconds"]; r["audio"] += x["audioSeconds"]
                add(row | r | m.result())
            except Exception as e:
                add(row | dict(error=(str(e) or type(e).__name__).splitlines()[0][:200]))
            finally:
                await ctx.close()

        if not quick:
            note = next((n for n in ids if lang_of(n) == "de"), ids[0])
            for model, dev in ([(L, "webgpu"), (S + "-fp16", "webgpu")] if gpu_ok else []) + [(S, "wasm")]:
                print(f"[live] {model} on {dev}, speaking for {wave_seconds(note):.0f} s ...", flush=True)
                row = dict(where="Live, browser " + ("GPU" if dev == "webgpu" else "CPU only"), kind="live", model=model, glossary=False)
                ctx = await launch(note)
                try:
                    page = ctx.pages[0]
                    await page.goto(url + "/")
                    await page.get_by_role("button", name=re.compile("^Browser")).click()
                    await page.get_by_label("browser model").select_option(model)
                    await page.get_by_label("device").select_option(dev)
                    await page.get_by_role("button", name=re.compile("^(Load|Reload)")).click()
                    async def ready(limit):
                        end = time.time() + limit
                        while time.time() < end:
                            s = await page.get_by_test_id("status").text_content()
                            if "ready" in s: return
                            if "error" in s: raise RuntimeError(s)
                            await asyncio.sleep(0.2)
                        raise TimeoutError("not ready: " + s)
                    await ready(45 * 60)
                    await page.get_by_label("language").select_option(lang_of(note))
                    await page.get_by_role("button", name=re.compile("Live transcription")).click()
                    lag = []
                    with Load(profile) as m:
                        end = time.time() + wave_seconds(note)
                        while time.time() < end:
                            await asyncio.sleep(1)
                            x = re.search(r"last update: ([\d.]+) s", await page.get_by_test_id("livestats").text_content() or "")
                            if x: lag.append(float(x[1]))
                    await page.get_by_role("button", name=re.compile("Stop live")).click()
                    t = time.time()
                    await ready(15 * 60)
                    add(row | m.result() | dict(texts={note: await page.locator("textarea").input_value()}, update=statistics.median(lag) if lag else None, stop=time.time() - t))
                except Exception as e:
                    add(row | dict(error=(str(e) or type(e).__name__).splitlines()[0][:200]))
                finally:
                    await ctx.close()
    srv.shutdown()


def wave_seconds(n):
    with wave.open(str(BASE / "audio" / f"{n}.wav")) as w:
        return w.getnframes() / w.getframerate()


# ---------- report ----------
def report(info, rows, ref, checks, n_ids):
    f = lambda x, d=0, u="": "-" if x is None else f"{x:.{d}f}{u}"
    def base(r):
        w, ok, tot = score(r["texts"], ref, checks)
        return f"{100 * w:.0f}%", f"{ok}/{tot}"
    L = ["# Speech-to-text benchmark", "", f"Date: {datetime.now():%Y-%m-%d %H:%M}", "", "| Machine | |", "| --- | --- |"]
    L += [f"| {k} | {', '.join(v) if isinstance(v, list) else v} |" for k, v in info.items()]
    L += ["", f"Samples: {n_ids} ({'private recordings' if BASE == PRIVATE else 'synthetic voices'}). Time, CPU and real-time factor are per 1 minute of audio.",
          "Faster than real time = time below 60 s. CPU-seconds = how long one CPU core would be busy. RAM = peak of all processes.", ""]
    L += ["## Transcribe after recording", "", "| Where | Model | Glossary | Samples | Word errors | Terms correct | Time | CPU-seconds | Cores used | GPU | RAM | Model load |", "|" + " --- |" * 12]
    for r in rows:
        if r["kind"] == "live": continue
        head = f"| {r['where']} | {r['model']} | {'yes' if r['glossary'] else 'no'} |"
        if r.get("error"):
            L.append(f"{head} - | failed: {r['error'].replace('|', '/')} |" + " |" * 7); continue
        k = 60 / r["audio"]; w, t = base(r)
        L.append(f"{head} {len(r['texts'])} | {w} | {t} | {f(r['wall'] * k, 1, ' s')} | {f(r['cpu'] * k)} | {f(r['cpu'] / r['wall'], 1)} | {f(r.get('gpu'), 0, '%')} | {f(r['peak'] / 1024, 1, ' GB')} | {f(r['load'], 1, ' s')} |")
    live = [r for r in rows if r["kind"] == "live"]
    if live:
        L += ["", "## Live text while speaking", "", "| Where | Model | Word errors | Terms correct | One update takes | Wait after stop | Cores used | GPU | RAM |", "|" + " --- |" * 9]
        for r in live:
            if r.get("error"):
                L.append(f"| {r['where']} | {r['model']} | failed: {r['error'].replace('|', '/')} |" + " |" * 6); continue
            w, t = base(r)
            L.append(f"| {r['where']} | {r['model']} | {w} | {t} | {f(r['update'], 1, ' s')} | {f(r['stop'], 1, ' s')} | {f(r['cores'], 1)} | {f(r.get('gpu'), 0, '%')} | {f(r['peak'] / 1024, 1, ' GB')} |")
    L += ["", "GPU is shown only where it can be read (macOS, NVIDIA). Model load includes the first download in the browser."]
    (RES / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["backend", "browser"])
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return backend_worker(*json.loads(a.worker))
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    RES.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    ids, ref, checks = load_samples()
    if a.quick:
        ids = ids[:2]
    info, rows = system_info(), []
    print(json.dumps(info, indent=1), f"\nsamples: {len(ids)} from {BASE.name}/", flush=True)
    def add(r):  # save after every setup, so an interrupted run still has a report
        rows.append(r)
        (RES / "raw.json").write_text(json.dumps(dict(info=info, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
        report(info, rows, ref, checks, len(ids))
        print("   ->", r.get("error") or (f"{r['wall'] * 60 / r['audio']:.1f} s per minute of audio" if r.get("audio") else "done"), flush=True)
    for name, fn in (("backend", lambda: run_backend(ids, a.quick, add)), ("browser", lambda: asyncio.run(run_browser(ids, a.quick, add, info)))):
        if a.only in (None, name):
            try:
                fn()
            except Exception:
                print(f"[{name}] stopped:"); traceback.print_exc()
    if not rows:
        sys.exit("nothing was measured, see the errors above")
    report(info, rows, ref, checks, len(ids))
    print("\n" + (RES / "REPORT.md").read_text(encoding="utf-8") + f"\nSaved: {RES / 'REPORT.md'}")


if __name__ == "__main__":
    main()
