/**
 * Service Worker（static/sw.js）
 *
 * 嚴格遵守規格第 6.5 節：
 * 1. 只快取前端靜態資源（HTML、CSS、JS、agents.json、manifest、圖示）。
 * 2. 絕不快取 `/api/` 與 `/health`，確保辨識、詞庫寫入與健康檢查一律直連伺服器。
 */

const CACHE_NAME = "tw-voice-input-static-v2";

const STATIC_ASSETS = [
  "/",
  "/index.html",
  "/style.css",
  "/app.js",
  "/audio_upload.js",
  "/clipboard.js",
  "/settings.js",
  "/learn.js",
  "/agents.json",
  "/manifest.webmanifest",
  "/icons/icon-192.png",
  "/icons/icon-512.png",
  "/icons/apple-touch-icon.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(STATIC_ASSETS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key !== CACHE_NAME)
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") {
    return;
  }

  const url = new URL(req.url);
  // 絕不快取外部來源、/api/ 與 /health
  if (
    url.origin !== self.location.origin ||
    url.pathname.startsWith("/api/") ||
    url.pathname === "/health"
  ) {
    return;
  }

  // 靜態資源採 Network-First（確保更新 agents.json 或新版程式時立即生效，離線可回退快取）
  event.respondWith(
    fetch(req)
      .then((networkResp) => {
        if (networkResp && networkResp.ok) {
          const cloned = networkResp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, cloned));
        }
        return networkResp;
      })
      .catch(() => caches.match(req))
  );
});
