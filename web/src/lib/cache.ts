/** Helpers for the two caches used by the libraries: Cache Storage (transformers.js) and IndexedDB (parakeet.js). */
export const TJS_CACHE = "transformers-cache";
const PK_DB = "parakeet-cache-db";

export async function clearModelCaches(): Promise<void> {
  await caches.delete(TJS_CACHE);
  await new Promise<void>((resolve) => {
    const r = indexedDB.deleteDatabase(PK_DB);
    r.onsuccess = r.onerror = r.onblocked = () => resolve();
  });
}

/** Total bytes of all cached model files (both caches). */
export async function cachedBytes(): Promise<{ transformersJs: number; parakeet: number; origin: { usage: number; quota: number } }> {
  let tjs = 0;
  if (await caches.has(TJS_CACHE)) {
    const c = await caches.open(TJS_CACHE);
    for (const req of await c.keys()) {
      const res = await c.match(req);
      const len = Number(res?.headers.get("content-length") ?? 0);
      tjs += len || (res ? (await res.clone().blob()).size : 0);
    }
  }
  let pk = 0;
  try {
    pk = await new Promise<number>((resolve) => {
      const open = indexedDB.open(PK_DB, 1);
      open.onerror = () => resolve(0);
      open.onupgradeneeded = () => { open.transaction?.abort(); resolve(0); };
      open.onsuccess = () => {
        const db = open.result;
        if (!db.objectStoreNames.contains("file-store")) return resolve(0);
        const cur = db.transaction("file-store").objectStore("file-store").openCursor();
        let sum = 0;
        cur.onsuccess = () => {
          const c = cur.result;
          if (c) { sum += (c.value as Blob).size ?? 0; c.continue(); } else resolve(sum);
        };
        cur.onerror = () => resolve(sum);
      };
    });
  } catch { /* ignore */ }
  const est = await navigator.storage.estimate();
  return { transformersJs: tjs, parakeet: pk, origin: { usage: est.usage ?? 0, quota: est.quota ?? 0 } };
}

/** Size of one parakeet.js IndexedDB entry, without reading the blob into memory. */
export async function parakeetEntrySize(key: string): Promise<number> {
  return new Promise<number>((resolve) => {
    const open = indexedDB.open(PK_DB, 1);
    open.onerror = () => resolve(0);
    open.onupgradeneeded = () => { open.transaction?.abort(); resolve(0); };
    open.onsuccess = () => {
      const db = open.result;
      if (!db.objectStoreNames.contains("file-store")) return resolve(0);
      const g = db.transaction("file-store").objectStore("file-store").get(key);
      g.onsuccess = () => resolve((g.result as Blob | undefined)?.size ?? 0);
      g.onerror = () => resolve(0);
    };
  });
}

/** Size of cached transformers.js files whose URL contains `repo` and ends with one of `files`. */
export async function tjsCachedFileSizes(repo: string, files: string[]): Promise<{ file: string; bytes: number }[]> {
  const out: { file: string; bytes: number }[] = [];
  if (!(await caches.has(TJS_CACHE))) return out;
  const c = await caches.open(TJS_CACHE);
  for (const req of await c.keys()) {
    if (!req.url.includes(`/${repo}/`)) continue;
    const name = decodeURIComponent(req.url.split("/resolve/")[1] ?? "").replace(/^[^/]+\//, "");
    if (files.length && !files.includes(name)) continue;
    const res = await c.match(req);
    const len = Number(res?.headers.get("content-length") ?? 0);
    out.push({ file: name, bytes: len || (res ? (await res.clone().blob()).size : 0) });
  }
  return out;
}
