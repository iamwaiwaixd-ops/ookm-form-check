const SHELL_CACHE = 'ookm-form-check-shell-v1';
const MODEL_CACHE = 'ookm-form-check-mediapipe-v1';

const APP_SHELL = [
  './',
  './index.html',
  './manifest.webmanifest',
  './css/styles.css',
  './js/config.js',
  './js/i18n.js',
  './js/poseEngine.js',
  './js/biomechanics.js',
  './js/overlay.js',
  './js/charts.js',
  './js/exporter.js',
  './js/app.js',
  './assets/icon.svg',
  './assets/icon-192.png',
  './assets/icon-512.png',
];

// Pinned external origins allowed to be cached for full offline operation
function isPinnedMediaPipeAsset(urlStr) {
  return (
    urlStr.startsWith('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/') ||
    urlStr.startsWith('https://storage.googleapis.com/mediapipe-models/pose_landmarker/')
  );
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(SHELL_CACHE)
      .then((cache) => cache.addAll(APP_SHELL))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  const keep = new Set([SHELL_CACHE, MODEL_CACHE]);
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys.filter((key) => !keep.has(key)).map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const reqUrl = event.request.url;

  // Cache-first for immutable pinned MediaPipe WASM/JS/@0.10.18 and /1/*.task models
  if (isPinnedMediaPipeAsset(reqUrl)) {
    event.respondWith(
      caches.open(MODEL_CACHE).then(async (cache) => {
        const cached = await cache.match(event.request);
        if (cached) return cached;
        const response = await fetch(event.request, { mode: 'cors' });
        if (response && response.status === 200) {
          cache.put(event.request, response.clone());
        }
        return response;
      })
    );
    return;
  }

  // Network-first with offline cache fallback for local app shell
  event.respondWith(
    fetch(event.request)
      .then((response) => {
        if (response && response.status === 200 && response.type === 'basic') {
          const copy = response.clone();
          caches.open(SHELL_CACHE).then((cache) => cache.put(event.request, copy));
        }
        return response;
      })
      .catch(() =>
        caches
          .match(event.request)
          .then((cached) => cached || caches.match('./index.html'))
      )
  );
});
