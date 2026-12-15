// Pinned MediaPipe Tasks Vision version (NEVER use @latest)
export const TASKS_VISION_VERSION = '0.10.18';
export const MEDIAPIPE_CDN_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VISION_VERSION}`;
export const MEDIAPIPE_BUNDLE_URL = `${MEDIAPIPE_CDN_BASE}/vision_bundle.mjs`;
export const MEDIAPIPE_WASM_DIR = `${MEDIAPIPE_CDN_BASE}/wasm`;

// Pinned model asset URLs (version /1/, NOT /latest/)
export const POSE_MODELS = {
  full: {
    id: 'full',
    url: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
    approxSizeMB: 9.4,
  },
  lite: {
    id: 'lite',
    url: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
    approxSizeMB: 5.8,
  },
};

export const MODEL_CACHE_NAME = 'ookm-form-check-mediapipe-v1';
export const SETTINGS_STORAGE_KEY = 'ookm_form_check_settings_v1';

// 33 BlazePose Landmark Indices
export const LM = {
  NOSE: 0,
  LEFT_EYE_INNER: 1,
  LEFT_EYE: 2,
  LEFT_EYE_OUTER: 3,
  RIGHT_EYE_INNER: 4,
  RIGHT_EYE: 5,
  RIGHT_EYE_OUTER: 6,
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  MOUTH_LEFT: 9,
  MOUTH_RIGHT: 10,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_PINKY: 17,
  RIGHT_PINKY: 18,
  LEFT_INDEX: 19,
  RIGHT_INDEX: 20,
  LEFT_THUMB: 21,
  RIGHT_THUMB: 22,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
  LEFT_HEEL: 29,
  RIGHT_HEEL: 30,
  LEFT_FOOT_INDEX: 31,
  RIGHT_FOOT_INDEX: 32,
};

// Symmetric anatomical Left <-> Right pairs for viewpoint orientation lock
export const SYMMETRIC_LR_PAIRS = [
  [1, 4],
  [2, 5],
  [3, 6],
  [7, 8],
  [9, 10],
  [11, 12],
  [13, 14],
  [15, 16],
  [17, 18],
  [19, 20],
  [21, 22],
  [23, 24],
  [25, 26],
  [27, 28],
  [29, 30],
  [31, 32],
];

// Color-coded skeleton connections: 'L' = Anatomical Left (Cyan), 'R' = Anatomical Right (Orange), 'C' = Center
export const POSE_CONNECTIONS = [
  [11, 12, 'C'],
  [23, 24, 'C'],
  [11, 23, 'L'],
  [12, 24, 'R'],
  [11, 13, 'L'],
  [13, 15, 'L'],
  [15, 17, 'L'],
  [15, 19, 'L'],
  [15, 21, 'L'],
  [12, 14, 'R'],
  [14, 16, 'R'],
  [16, 18, 'R'],
  [16, 20, 'R'],
  [16, 22, 'R'],
  [23, 25, 'L'],
  [25, 27, 'L'],
  [27, 29, 'L'],
  [27, 31, 'L'],
  [29, 31, 'L'],
  [24, 26, 'R'],
  [26, 28, 'R'],
  [28, 30, 'R'],
  [28, 32, 'R'],
  [30, 32, 'R'],
  [7, 11, 'L'],
  [8, 12, 'R'],
  [0, 7, 'L'],
  [0, 8, 'R'],
];

export const EXERCISES = {
  hip_hinge: {
    id: 'hip_hinge',
    cameraView: 'side', // 側面機位
    repPolarity: 'top_down_top', // Starts upright -> hinges down -> returns upright
  },
  row: {
    id: 'row',
    cameraView: 'back', // 背面機位
    repPolarity: 'bottom_up_bottom', // Starts extended -> pulls back -> lowers extended
  },
  triceps: {
    id: 'triceps',
    cameraView: 'front', // 正面機位
    repPolarity: 'top_down_top', // Extended overhead -> lowers behind head -> extends overhead
  },
};

export const INTENTS = ['standard', 'lengthened', 'stability'];

export function getDefaultSettings() {
  return {
    modelVariant: 'full', // 'full' | 'lite'
    analysisFps: 15, // Deterministic fixed-step Hz (12 | 15 | 20 | 24)
    visibilityThreshold: 0.50, // Landmarks below this mark metric as 睇唔清
    smoothingRadius: 2, // Symmetric zero-phase Gaussian half-window in frames

    hip_hinge: {
      maxHipSwaySdPct: 2.0, // 髖中點軌跡浮動 SD (% 軀幹長) 上限
      maxCrossRepHipDriftPct: 3.2, // 全組落底髖位前後漂移 SD (% 軀幹長)
      maxKneeDriftDeg: 6.0, // 逐 rep 膝角變化上限 (°)
      maxSetKneeSdDeg: 4.5, // 全組落底膝角標準差上限 (°)
      maxSetHipSdDeg: 5.0, // 全組落底髖角標準差上限 (°)
      minHipShiftPct: 16.0, // 最小髖後移幅度 (% 軀幹長)
      targetBottomHipMaxDeg: 112.0, // 落底髖角上限 (°，越大代表落得越淺)
      minLockoutHipDeg: 160.0, // 頂端鎖定髖角下限 (°)
      minEccentricSec: 1.0, // 最短離心控制秒數 (s)
    },

    row: {
      maxTrapAsymPct: 3.5, // 左右上斜方代償代理差值上限 (% 肩寬)
      maxTrapSinglePct: 10.5, // 單側上斜方代償代理上限 (% 肩寬)
      maxRetractAsymPct: 6.5, // 左右肩後收/後拉幅度差上限 (% 肩寬)
      minRetractProxyPct: 16.0, // 單側最小後拉幅度代理 (% 肩寬)
      maxTrunkSwayPct: 2.6, // 軀幹搖晃量 SD 上限 (% 肩寬)
      minEccentricSec: 0.8, // 最短離心放回秒數 (s)
    },

    triceps: {
      maxBottomElbowDeg: 68.0, // 落底肘角上限 (°，越小越深，超過代表落底深度不足)
      maxBottomLossDeg: 7.5, // 後段相對前段落底深度流失上限 (°)
      minTopElbowDeg: 150.0, // 標準全幅度頂端鎖定肘角下限 (°)
      maxTopLossDeg: 14.0, // 標準全幅度頂端流失上限 (°；拉長端優先時不扣分)
      maxElbowFlareDeg: 32.0, // 雙肘外張角上限 (°，偏離垂直向外角度)
      maxElbowHeightDiffPct: 5.0, // 左右肘高度差上限 (% 肩寬)
      minBottomPauseSec: 0.25, // 拉長端優先建議最短底部停留秒數 (s)
      minEccentricSec: 0.8, // 最短離心控制秒數 (s)
    },
  };
}

export function loadSettings() {
  const defaults = getDefaultSettings();
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw);
    return {
      ...defaults,
      ...parsed,
      hip_hinge: { ...defaults.hip_hinge, ...(parsed.hip_hinge || {}) },
      row: { ...defaults.row, ...(parsed.row || {}) },
      triceps: { ...defaults.triceps, ...(parsed.triceps || {}) },
    };
  } catch (_) {
    return defaults;
  }
}

export function saveSettings(settings) {
  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
  } catch (_) {
    // Ignore quota errors in private browsing
  }
}
