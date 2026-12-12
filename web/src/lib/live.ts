/**
 * Live transcription on top of the normal (batch) worker.
 *
 * How it works (same idea as the transformers.js realtime Whisper demo):
 * - The mic streams 16 kHz samples into the current "segment".
 * - Whenever at least `stepSeconds` of new audio arrived and the worker is free,
 *   the whole segment is transcribed again. The result is the grey *tentative* text,
 *   which can still change as more context arrives.
 * - When the speaker pauses (`pauseSeconds` of quiet after speech), the segment is
 *   transcribed one last time and the text is *committed* (black, final).
 * - Once a segment is longer than `softSegmentSeconds`, it is also committed at the
 *   latest short gap (`gapSeconds`, e.g. between two sentences), cut in the middle of
 *   the gap, so the next segment starts cleanly on a new phrase. Cutting mid-sentence
 *   makes Whisper drop the half-sentence at the start of the next segment.
 * - `maxSegmentSeconds` is only the last resort (no gap at all): cut at the quietest point.
 * - Pure silence is never sent to the model (Whisper invents "Thank you." on silence).
 */

const SR = 16000;
const FRAME = SR / 10; // 100 ms

export interface LiveOptions {
  stepSeconds: number; // re-run after this much new audio
  pauseSeconds: number; // quiet this long after speech = end of a phrase
  softSegmentSeconds: number; // after this, also cut at shorter gaps (between sentences)
  gapSeconds: number; // the shorter gap
  maxSegmentSeconds: number; // force a commit, cut at the quietest point (Whisper window is 30 s)
}
export const DEFAULT_LIVE: LiveOptions = { stepSeconds: 0.4, pauseSeconds: 0.7, softSegmentSeconds: 6, gapSeconds: 0.25, maxSegmentSeconds: 25 };

export interface LiveUpdate {
  committed: string;
  tentative: string;
  level: number; // 0..1 mic level of the last 100 ms
  speaking: boolean;
  segmentSeconds: number;
  lastRun?: { audioSeconds: number; seconds: number }; // last model call
  runs: number;
}

type Transcribe = (audio: Float32Array) => Promise<{ text: string; seconds: number }>;

const rms = (a: Float32Array, from = 0, to = a.length) => {
  let s = 0;
  for (let i = from; i < to; i++) s += a[i] * a[i];
  return Math.sqrt(s / Math.max(1, to - from));
};

/** Whisper markers for "nothing said", e.g. "[BLANK_AUDIO]", "(music)", "[Musik]". */
const cleanText = (t: string) => t.replace(/\s*[\[(][^\])]*[\])]\s*/g, " ").replace(/\s+/g, " ").trim();

export class LiveSession {
  private ctx?: AudioContext;
  private stream?: MediaStream;
  private node?: AudioWorkletNode;
  private seg = new Float32Array(0);
  private lastRunLen = 0;
  private running = false;
  private loopDone?: Promise<void>;
  private floor = 0.003; // noise floor estimate (RMS)
  private committed = "";
  private tentative = "";
  private level = 0;
  private runs = 0;
  private lastRun?: LiveUpdate["lastRun"];

  constructor(private transcribe: Transcribe, private onUpdate: (u: LiveUpdate) => void, private opts: LiveOptions = DEFAULT_LIVE) {}

  private get threshold() {
    return Math.max(0.006, this.floor * 3);
  }
  private isSpeech(a: Float32Array, from: number, to: number) {
    const thr = this.threshold;
    for (let p = Math.max(0, from); p + FRAME <= to; p += FRAME) if (rms(a, p, p + FRAME) > thr) return true;
    return false;
  }

  private emit() {
    this.onUpdate({
      committed: this.committed,
      tentative: this.tentative,
      level: this.level,
      speaking: this.level > this.threshold,
      segmentSeconds: this.seg.length / SR,
      lastRun: this.lastRun,
      runs: this.runs,
    });
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    this.ctx = new AudioContext({ sampleRate: SR });
    await this.ctx.audioWorklet.addModule("/live-capture-worklet.js");
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "live-capture");
    this.node.port.onmessage = (e: MessageEvent<Float32Array>) => this.push(e.data);
    src.connect(this.node);
    // keep the graph pulling without playing the mic back on the speakers
    const mute = this.ctx.createGain();
    mute.gain.value = 0;
    this.node.connect(mute).connect(this.ctx.destination);
    this.running = true;
    this.loopDone = this.loop();
  }

  private push(block: Float32Array) {
    const r = rms(block);
    this.level = r;
    // noise floor: drops fast, rises slowly
    // (very slow rise, otherwise the floor creeps up during continuous speech)
    this.floor = r < this.floor ? r : Math.min(this.floor + 0.00002, r);
    const next = new Float32Array(this.seg.length + block.length);
    next.set(this.seg);
    next.set(block, this.seg.length);
    this.seg = next;
    this.emit();
  }

  /** Cut position for a forced commit: quietest 100 ms frame in the last 4 s. */
  private quietestCut(n: number) {
    let best = n, bestE = Infinity;
    for (let p = Math.max(SR, n - 4 * SR); p + FRAME <= n; p += FRAME) {
      const e = rms(this.seg, p, p + FRAME);
      if (e < bestE) { bestE = e; best = p + FRAME / 2; }
    }
    return best;
  }

  /**
   * "Quiet" relative to this segment's own speech level: 20 % of the 80th-percentile
   * frame RMS. Pauses between sentences are short and never digitally silent (room
   * noise, mic auto-gain lifts them), so a fixed threshold misses them.
   */
  private quietThreshold(n: number) {
    const r: number[] = [];
    for (let p = 0; p + FRAME <= n; p += FRAME) r.push(rms(this.seg, p, p + FRAME));
    r.sort((a, b) => a - b);
    const p80 = r[Math.floor(r.length * 0.8)] ?? 0;
    return Math.max(this.threshold, 0.2 * p80);
  }

  private pausedAtEnd(n: number) {
    const pause = Math.floor(this.opts.pauseSeconds * SR);
    if (n <= pause) return false;
    const thr = this.quietThreshold(n);
    for (let p = n - pause; p + FRAME <= n; p += FRAME) if (rms(this.seg, p, p + FRAME) > thr) return false;
    return true;
  }

  /** Middle of the latest quiet run of at least `gapSeconds` (50 ms steps) that is followed by speech. */
  private lastGapCut(n: number) {
    const F = SR / 20;
    const minFrames = Math.round(this.opts.gapSeconds * 20);
    const thr = this.quietThreshold(n);
    let quiet = 0, seenSpeech = false;
    for (let p = n - F; p >= 0; p -= F) {
      if (rms(this.seg, p, p + F) <= thr) quiet++;
      else {
        if (seenSpeech && quiet >= minFrames) {
          const cut = p + F + Math.floor((quiet * F) / 2);
          return cut >= 2 * SR ? cut : -1;
        }
        quiet = 0;
        seenSpeech = true;
      }
    }
    return -1;
  }

  private async run(audio: Float32Array) {
    const r = await this.transcribe(audio);
    this.runs++;
    this.lastRun = { audioSeconds: audio.length / SR, seconds: r.seconds };
    return cleanText(r.text);
  }

  private commit(text: string, cutAt: number) {
    if (text) this.committed = (this.committed + " " + text).trim();
    this.tentative = "";
    // samples pushed while the model was running stay in the next segment
    this.seg = this.seg.slice(cutAt);
    this.lastRunLen = 0;
  }

  private async loop() {
    const { stepSeconds, softSegmentSeconds, maxSegmentSeconds } = this.opts;
    while (this.running) {
      const n = this.seg.length;
      if (n < 0.5 * SR || n - this.lastRunLen < stepSeconds * SR) { await sleep(40); continue; }
      if (!this.isSpeech(this.seg, 0, n)) {
        // only silence so far: keep the last 0.5 s (a word may be starting) and wait
        if (n > 2 * SR) this.seg = this.seg.slice(n - SR / 2);
        this.lastRunLen = this.seg.length;
        await sleep(40);
        continue;
      }
      let cutAt = -1;
      let why = "";
      if (this.pausedAtEnd(n)) { cutAt = n; why = "pause"; } // speaker paused
      else if (n >= softSegmentSeconds * SR && (cutAt = this.lastGapCut(n)) > 0) why = "gap"; // sentence break
      else if (n >= maxSegmentSeconds * SR) { cutAt = this.quietestCut(n); why = "forced"; } // no gap at all
      else cutAt = -1;
      this.lastRunLen = n;
      try {
        const text = await this.run(this.seg.slice(0, cutAt > 0 ? cutAt : n));
        if ((globalThis as any).__liveDebug) console.log(`[live] n=${(n / SR).toFixed(2)} cut=${cutAt < 0 ? "-" : (cutAt / SR).toFixed(2) + " " + why} -> ${JSON.stringify(text)}`);
        if (cutAt > 0) this.commit(text, cutAt);
        else this.tentative = text;
      } catch (e) {
        this.tentative = "(error: " + (e as Error).message + ")";
      }
      this.emit();
    }
  }

  /** Stop the mic, transcribe what is left, return the full transcript. */
  async stop(): Promise<string> {
    this.running = false;
    await this.loopDone;
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    await this.ctx?.close();
    if (this.seg.length >= 0.3 * SR && this.isSpeech(this.seg, 0, this.seg.length)) {
      this.commit(await this.run(this.seg), this.seg.length);
    } else this.tentative = "";
    this.level = 0;
    this.emit();
    return this.committed;
  }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
