/**
 * Split audio into pieces of at most `maxSeconds`, cutting at the quietest 100 ms
 * frame within the last 6 s of each window (avoids cutting words in half).
 * Audio shorter than maxSeconds is returned unchanged.
 */
export function chunkAudio(audio: Float32Array, maxSeconds: number, sr = 16000): Float32Array[] {
  const max = Math.floor(maxSeconds * sr);
  if (audio.length <= max) return [audio];
  const frame = sr / 10;
  const out: Float32Array[] = [];
  let start = 0;
  while (audio.length - start > max) {
    const winEnd = start + max;
    const searchFrom = winEnd - 6 * sr;
    let bestPos = winEnd;
    let bestE = Infinity;
    for (let p = Math.max(searchFrom, start + sr); p + frame <= winEnd; p += frame) {
      let e = 0;
      for (let i = p; i < p + frame; i++) e += audio[i] * audio[i];
      if (e < bestE) { bestE = e; bestPos = p + (frame >> 1); }
    }
    out.push(audio.subarray(start, bestPos));
    start = bestPos;
  }
  out.push(audio.subarray(start));
  return out;
}
