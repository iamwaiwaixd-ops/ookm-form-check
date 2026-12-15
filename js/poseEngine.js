import {
  MEDIAPIPE_BUNDLE_URL,
  MEDIAPIPE_WASM_DIR,
  POSE_MODELS,
  MODEL_CACHE_NAME,
  LM,
  SYMMETRIC_LR_PAIRS,
} from './config.js';

let visionModulePromise = null;
let filesetPromise = null;
const modelBufferCache = new Map(); // modelVariant -> Uint8Array

async function loadVisionModule() {
  if (!visionModulePromise) {
    visionModulePromise = import(MEDIAPIPE_BUNDLE_URL);
  }
  return visionModulePromise;
}

async function getFilesetResolver() {
  if (!filesetPromise) {
    const { FilesetResolver } = await loadVisionModule();
    filesetPromise = FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_DIR);
  }
  return filesetPromise;
}

async function fetchModelBuffer(modelVariant = 'full') {
  const modelInfo = POSE_MODELS[modelVariant] || POSE_MODELS.full;
  if (modelBufferCache.has(modelInfo.id)) {
    return modelBufferCache.get(modelInfo.id);
  }

  // Check Cache Storage first so offline works seamlessly even if SW just installed
  let response = null;
  if ('caches' in window) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      response = await cache.match(modelInfo.url);
      if (!response) {
        const netRes = await fetch(modelInfo.url, { mode: 'cors' });
        if (!netRes.ok) throw new Error(`HTTP ${netRes.status} loading pose model`);
        await cache.put(modelInfo.url, netRes.clone());
        response = netRes;
      }
    } catch (_) {
      response = null;
    }
  }

  if (!response) {
    response = await fetch(modelInfo.url, { mode: 'cors' });
    if (!response.ok) throw new Error(`HTTP ${response.status} loading pose model`);
  }

  const arr = new Uint8Array(await response.arrayBuffer());
  modelBufferCache.set(modelInfo.id, arr);
  return arr;
}

/**
 * Pre-caches pinned MediaPipe JS bundle, WASM binaries, and Pose Landmarker .task model
 * into browser Cache Storage for 100% offline mobile Home Screen usage.
 */
export async function precacheOfflineAssets(modelVariant = 'full', onProgress = null) {
  const modelInfo = POSE_MODELS[modelVariant] || POSE_MODELS.full;
  const urls = [
    MEDIAPIPE_BUNDLE_URL,
    `${MEDIAPIPE_WASM_DIR}/vision_wasm_internal.js`,
    `${MEDIAPIPE_WASM_DIR}/vision_wasm_internal.wasm`,
    `${MEDIAPIPE_WASM_DIR}/vision_wasm_nosimd_internal.js`,
    `${MEDIAPIPE_WASM_DIR}/vision_wasm_nosimd_internal.wasm`,
    modelInfo.url,
  ];

  const cache = 'caches' in window ? await caches.open(MODEL_CACHE_NAME) : null;
  let done = 0;
  for (const url of urls) {
    if (cache) {
      const hit = await cache.match(url);
      if (!hit) {
        const res = await fetch(url, { mode: 'cors' });
        if (res.ok) await cache.put(url, res.clone());
      }
    } else {
      await fetch(url, { mode: 'cors' });
    }
    done += 1;
    if (onProgress) onProgress(done, urls.length);
  }
  await fetchModelBuffer(modelInfo.id);
  return true;
}

export async function isModelCachedOffline(modelVariant = 'full') {
  if (!('caches' in window)) return false;
  try {
    const modelInfo = POSE_MODELS[modelVariant] || POSE_MODELS.full;
    const cache = await caches.open(MODEL_CACHE_NAME);
    const hasModel = Boolean(await cache.match(modelInfo.url));
    const hasWasm = Boolean(await cache.match(`${MEDIAPIPE_WASM_DIR}/vision_wasm_internal.wasm`));
    return hasModel && hasWasm;
  } catch (_) {
    return false;
  }
}

/**
 * Creates a brand-new PoseLandmarker instance from in-memory Uint8Array buffer.
 * Why create a fresh instance before each video run?
 * MediaPipe's VIDEO mode maintains internal temporal ROI/Kalman state across frames.
 * Creating a fresh instance from the cached buffer (<90ms, zero network) guarantees
 * 100% clean initial state at t=0ms so re-running the same video produces identical results.
 */
async function createFreshPoseLandmarker(modelVariant = 'full') {
  const [{ PoseLandmarker }, vision, modelBuffer] = await Promise.all([
    loadVisionModule(),
    getFilesetResolver(),
    fetchModelBuffer(modelVariant),
  ]);

  // Note: pass a copy of Uint8Array in case MediaPipe detaches the underlying buffer
  const makeOpts = (delegate) => ({
    baseOptions: {
      modelAssetBuffer: new Uint8Array(modelBuffer),
      delegate,
    },
    runningMode: 'VIDEO',
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  try {
    return await PoseLandmarker.createFromOptions(vision, makeOpts('GPU'));
  } catch (_) {
    return await PoseLandmarker.createFromOptions(vision, makeOpts('CPU'));
  }
}

function cloneLandmarks(lms) {
  if (!lms) return null;
  return lms.map((p) => ({
    x: p.x,
    y: p.y,
    z: p.z ?? 0,
    visibility: p.visibility ?? 0,
  }));
}

function swapSymmetricPairs(lms) {
  const out = cloneLandmarks(lms);
  for (const [lIdx, rIdx] of SYMMETRIC_LR_PAIRS) {
    const tmp = out[lIdx];
    out[lIdx] = out[rIdx];
    out[rIdx] = tmp;
  }
  return out;
}

/**
 * Enforces anatomical Left (L) vs Right (R) consistency against the known camera plane:
 * - Posterior / Back View ('back', Chest-Supported Row):
 *     Standard rear camera (isMirrored=false): Lifter's Anatomical Left MUST be on Screen-Left (x_L < x_R).
 *     Mirrored selfie camera (isMirrored=true): Lifter's Anatomical Left is on Screen-Right (x_L > x_R).
 * - Anterior / Front View ('front', Seated Overhead Triceps Extension):
 *     Standard rear camera (isMirrored=false): Lifter's Anatomical Left MUST be on Screen-Right (x_L > x_R).
 *     Mirrored selfie camera (isMirrored=true): Lifter's Anatomical Left is on Screen-Left (x_L < x_R).
 * - Sagittal / Side View ('side', Hip Hinge):
 *     Keep raw anatomical labels (unless mirrored, where L and R swap).
 */
export function applyViewpointAnatomicalLock(rawFrames, cameraView, isMirrored = false) {
  let verifiedCount = 0;
  let validPoseFrames = 0;

  const orientedFrames = rawFrames.map((frame) => {
    if (!frame.rawLandmarks) {
      return { ...frame, orientedLandmarks: null, lrSwapped: false };
    }
    validPoseFrames += 1;
    let lms = cloneLandmarks(frame.rawLandmarks);
    let swapped = false;

    if (cameraView === 'back' || cameraView === 'front') {
      const lSh = lms[LM.LEFT_SHOULDER];
      const rSh = lms[LM.RIGHT_SHOULDER];
      const lHip = lms[LM.LEFT_HIP];
      const rHip = lms[LM.RIGHT_HIP];

      // Primary horizontal separator: shoulders, backed up by hips
      let dx = rSh.x - lSh.x; // >0 means L is on screen-left, R is on screen-right
      if (Math.abs(dx) < 0.015 && lHip.visibility > 0.4 && rHip.visibility > 0.4) {
        dx = rHip.x - lHip.x;
      }

      // Expected sign of (x_R - x_L):
      // Back view un-mirrored: L is screen-left -> x_L < x_R -> dx > 0
      // Front view un-mirrored: L is screen-right -> x_L > x_R -> dx < 0
      const expectLeftOnScreenLeft =
        cameraView === 'back' ? !isMirrored : Boolean(isMirrored);

      if (Math.abs(dx) >= 0.005) {
        const actualLeftOnScreenLeft = dx > 0;
        if (actualLeftOnScreenLeft !== expectLeftOnScreenLeft) {
          lms = swapSymmetricPairs(lms);
          swapped = true;
        }
        verifiedCount += 1;
      }
    } else if (cameraView === 'side' && isMirrored) {
      lms = swapSymmetricPairs(lms);
      swapped = true;
      verifiedCount += 1;
    } else {
      verifiedCount += 1;
    }

    return {
      ...frame,
      orientedLandmarks: lms,
      lrSwapped: swapped,
    };
  });

  return {
    frames: orientedFrames,
    verifiedCount,
    validPoseFrames,
  };
}

/**
 * Zero-phase symmetric Gaussian smoothing across frames.
 * - Zero phase lag (bottom/peak timestamps do NOT shift!)
 * - Weights neighboring samples by Gaussian kernel * visibility
 * - Does NOT artificially inflate visibility (occluded landmarks remain below threshold -> '睇唔清')
 */
export function smoothLandmarkFrames(orientedFrames, radius = 2) {
  const n = orientedFrames.length;
  if (n === 0) return [];
  const r = Math.max(0, Math.min(4, Math.round(radius)));
  if (r === 0) {
    return orientedFrames.map((f) => ({
      ...f,
      landmarks: f.orientedLandmarks ? cloneLandmarks(f.orientedLandmarks) : null,
    }));
  }

  // Symmetric Gaussian kernel
  const sigma = Math.max(0.85, r * 0.65);
  const kernel = [];
  for (let k = -r; k <= r; k++) {
    kernel.push(Math.exp(-(k * k) / (2 * sigma * sigma)));
  }

  const MIN_SMOOTH_VIS = 0.22;

  return orientedFrames.map((frame, i) => {
    const center = frame.orientedLandmarks;
    if (!center) {
      return { ...frame, landmarks: null };
    }

    const smoothed = new Array(33);
    for (let lmIdx = 0; lmIdx < 33; lmIdx++) {
      let sumW = 0;
      let sumX = 0;
      let sumY = 0;
      let sumZ = 0;

      for (let k = -r; k <= r; k++) {
        const j = i + k;
        if (j < 0 || j >= n) continue;
        const neighbor = orientedFrames[j].orientedLandmarks;
        if (!neighbor) continue;
        const pt = neighbor[lmIdx];
        if (!pt || pt.visibility < MIN_SMOOTH_VIS) continue;

        const w = kernel[k + r] * (0.25 + 0.75 * pt.visibility);
        sumW += w;
        sumX += w * pt.x;
        sumY += w * pt.y;
        sumZ += w * pt.z;
      }

      const rawPt = center[lmIdx];
      if (sumW > 1e-6) {
        smoothed[lmIdx] = {
          x: sumX / sumW,
          y: sumY / sumW,
          z: sumZ / sumW,
          // Preserve lightly-stabilized median-like visibility without inflating occluded segments
          visibility: rawPt.visibility,
        };
      } else {
        smoothed[lmIdx] = { ...rawPt };
      }
    }

    return {
      ...frame,
      landmarks: smoothed,
    };
  });
}

function seekVideoDeterministic(video, timeSec) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    }, 2500);

    function cleanup() {
      clearTimeout(timer);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
    }

    function onSeeked() {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    }

    function onError(err) {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err || new Error('Video decode error during seek'));
    }

    // If already at exact target and frame data is ready, resolve immediately
    if (Math.abs(video.currentTime - timeSec) < 0.0005 && video.readyState >= 2) {
      cleanup();
      resolve();
      return;
    }

    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
    video.currentTime = timeSec;
  });
}

/**
 * Extracts deterministic fixed-step 33-landmark pose trajectory from a local video Blob URL.
 * - Uses a dedicated hidden decoding <video> + fixed-dimension offscreen <canvas> (max long-edge 640px)
 *   so 1080p/4K smartphone portrait videos process rapidly without main-thread freeze or WebGL OOM.
 * - Strictly monotonic integer timestamps tMs = 1, 1 + round(1000/fps), ... on a brand-new PoseLandmarker.
 */
export async function extractVideoPoseFrames({
  videoUrl,
  fps = 15,
  modelVariant = 'full',
  onModelLoading = null,
  onProgress = null,
  signal = null,
}) {
  if (onModelLoading) onModelLoading();
  const landmarker = await createFreshPoseLandmarker(modelVariant);

  // Dedicated muted video decoder element
  const decoderVideo = document.createElement('video');
  decoderVideo.src = videoUrl;
  decoderVideo.muted = true;
  decoderVideo.playsInline = true;
  decoderVideo.preload = 'auto';

  try {
    await new Promise((resolve, reject) => {
      if (decoderVideo.readyState >= 1 && decoderVideo.duration > 0) {
        resolve();
        return;
      }
      decoderVideo.addEventListener('loadedmetadata', () => resolve(), { once: true });
      decoderVideo.addEventListener(
        'error',
        () => reject(new Error('無法解碼此影片格式，請確認為標準 H.264/HEVC MP4 或 MOV 檔。')),
        { once: true }
      );
    });

    const durationSec = decoderVideo.duration;
    const srcW = decoderVideo.videoWidth || 720;
    const srcH = decoderVideo.videoHeight || 1280;

    if (!Number.isFinite(durationSec) || durationSec <= 0.2) {
      throw new Error('影片長度無效或過短。');
    }

    // Deterministic downscaled canvas dimensions (preserve exact aspect ratio to even integers)
    const MAX_EDGE = 640;
    const scale = Math.min(1, MAX_EDGE / Math.max(srcW, srcH));
    const canvasW = Math.max(2, Math.round((srcW * scale) / 2) * 2);
    const canvasH = Math.max(2, Math.round((srcH * scale) / 2) * 2);

    const workCanvas = document.createElement('canvas');
    workCanvas.width = canvasW;
    workCanvas.height = canvasH;
    const ctx = workCanvas.getContext('2d', { willReadFrequently: false });

    // Build deterministic uniform timestamp schedule
    const safeFps = Math.max(8, Math.min(30, Number(fps) || 15));
    const totalSteps = Math.max(2, Math.floor(durationSec * safeFps));
    const timestampsMs = [];
    let lastMs = 0;
    const maxVideoMs = Math.max(1, Math.floor((durationSec - 0.015) * 1000));

    for (let k = 0; k <= totalSteps; k++) {
      let ms = Math.min(maxVideoMs, Math.round((k * 1000) / safeFps));
      // MediaPipe VIDEO mode requires strictly increasing integer timestamps (> 0)
      const mpMs = Math.max(lastMs + 1, ms + 1);
      if (ms > maxVideoMs && k > 0) break;
      // Avoid duplicate video seek positions at the very end
      if (timestampsMs.length > 0 && ms <= timestampsMs[timestampsMs.length - 1].seekMs) {
        continue;
      }
      timestampsMs.push({ seekMs: ms, mpMs });
      lastMs = mpMs;
    }

    const rawFrames = [];
    const tStartWall = performance.now();

    for (let i = 0; i < timestampsMs.length; i++) {
      if (signal && signal.aborted) {
        throw new DOMException('Analysis cancelled by user', 'AbortError');
      }

      const { seekMs, mpMs } = timestampsMs[i];
      const tSec = seekMs / 1000;

      await seekVideoDeterministic(decoderVideo, tSec);
      ctx.drawImage(decoderVideo, 0, 0, canvasW, canvasH);

      const res = landmarker.detectForVideo(workCanvas, mpMs);
      const pose2d = res && res.landmarks && res.landmarks.length > 0 ? cloneLandmarks(res.landmarks[0]) : null;

      rawFrames.push({
        index: i,
        tSec,
        tMs: seekMs,
        rawLandmarks: pose2d,
      });

      if (onProgress) {
        const done = i + 1;
        const total = timestampsMs.length;
        const elapsedSec = (performance.now() - tStartWall) / 1000;
        const rate = done / Math.max(0.05, elapsedSec);
        const etaSec = Math.max(0, Math.round((total - done) / rate));
        onProgress({
          done,
          total,
          pct: Math.round((done / total) * 100),
          etaSec,
          tSec,
          landmarks: pose2d,
        });
      }

      // Yield to UI event loop every frame so progress UI & Cancel button stay completely responsive
      await new Promise((r) => setTimeout(r, 0));
    }

    return {
      videoWidth: srcW,
      videoHeight: srcH,
      analysisWidth: canvasW,
      analysisHeight: canvasH,
      durationSec,
      fps: safeFps,
      modelVariant,
      rawFrames,
    };
  } finally {
    try {
      landmarker.close();
    } catch (_) {
      // ignore
    }
    decoderVideo.removeAttribute('src');
    decoderVideo.load();
  }
}
