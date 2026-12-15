import {
  EXERCISES,
  TASKS_VISION_VERSION,
  getDefaultSettings,
  loadSettings,
  saveSettings,
} from './config.js';
import { t } from './i18n.js';
import {
  extractVideoPoseFrames,
  applyViewpointAnatomicalLock,
  smoothLandmarkFrames,
  precacheOfflineAssets,
  isModelCachedOffline,
} from './poseEngine.js';
import {
  computeClipFrameFeatures,
  autoSegmentReps,
  evaluateWorkoutSet,
  normalizeRepBoundaries,
} from './biomechanics.js';
import { renderPoseOverlay } from './overlay.js';
import {
  renderSignalTimeline,
  updateTimelinePlayhead,
  renderOverviewTrendCharts,
} from './charts.js';
import { exportAnalysisJSON, exportAnalysisCSV } from './exporter.js';

// ---------- Application State ----------
const state = {
  lang: 'zh-Hant',
  activeTab: 'analyze',
  exerciseId: 'hip_hinge',
  intent: 'standard',
  isMirrored: false,
  settings: loadSettings(),

  videoFile: null,
  videoUrl: null,
  playbackRates: [1.0, 0.5, 0.25, 1.5],
  playbackRateIdx: 0,

  abortController: null,
  isAnalyzing: false,

  // Extracted raw pose session (independent of intent/thresholds/mirror so re-eval is instant!)
  rawSession: null, // { fileName, videoWidth, videoHeight, durationSec, fps, modelVariant, rawFrames }
  processedFrames: null,
  lrLockStats: null,
  clipFeatures: null,

  autoBoundaries: [],
  repBoundaries: [],
  isManualBoundaries: false,
  selectedRepIdx: 0,
  isEditingReps: false,

  evaluation: null,
  deferredInstallPrompt: null,
};

// ---------- DOM References ----------
const dom = {
  offlineBadge: document.getElementById('offlineBadge'),
  btnCacheModel: document.getElementById('btnCacheModel'),
  btnInstall: document.getElementById('btnInstall'),
  btnLang: document.getElementById('btnLang'),
  modeTabs: document.querySelectorAll('.mode-tab'),

  viewAnalyze: document.getElementById('viewAnalyze'),
  viewSettings: document.getElementById('viewSettings'),
  viewGuide: document.getElementById('viewGuide'),

  exerciseSelect: document.getElementById('exerciseSelect'),
  cameraPlaneBadge: document.getElementById('cameraPlaneBadge'),
  intentBtns: document.querySelectorAll('.intent-btn'),
  intentDescText: document.getElementById('intentDescText'),
  mirrorCheckbox: document.getElementById('mirrorCheckbox'),
  mirrorHintText: document.getElementById('mirrorHintText'),

  videoFileInput: document.getElementById('videoFileInput'),
  fileMetaBar: document.getElementById('fileMetaBar'),
  btnAnalyze: document.getElementById('btnAnalyze'),
  btnCancelAnalyze: document.getElementById('btnCancelAnalyze'),
  progressBox: document.getElementById('progressBox'),
  progressFill: document.getElementById('progressFill'),
  progressText: document.getElementById('progressText'),

  videoStageWrap: document.getElementById('videoStageWrap'),
  mainVideo: document.getElementById('mainVideo'),
  overlayCanvas: document.getElementById('overlayCanvas'),
  videoEmptyHint: document.getElementById('videoEmptyHint'),

  btnPlayPause: document.getElementById('btnPlayPause'),
  btnSpeed: document.getElementById('btnSpeed'),
  chkLoopRep: document.getElementById('chkLoopRep'),
  timeReadout: document.getElementById('timeReadout'),

  chkShowSkeleton: document.getElementById('chkShowSkeleton'),
  chkShowLR: document.getElementById('chkShowLR'),
  chkShowAngles: document.getElementById('chkShowAngles'),
  chkShowTrail: document.getElementById('chkShowTrail'),
  wrapToggleTrail: document.getElementById('wrapToggleTrail'),

  manualRepBadge: document.getElementById('manualRepBadge'),
  btnToggleRepEdit: document.getElementById('btnToggleRepEdit'),
  btnResetAutoReps: document.getElementById('btnResetAutoReps'),
  signalLabelLine: document.getElementById('signalLabelLine'),
  timelineSvg: document.getElementById('timelineSvg'),

  repEditorPanel: document.getElementById('repEditorPanel'),
  editingRepTitle: document.getElementById('editingRepTitle'),
  lblRepTurn: document.getElementById('lblRepTurn'),
  inpRepStart: document.getElementById('inpRepStart'),
  inpRepTurn: document.getElementById('inpRepTurn'),
  inpRepEnd: document.getElementById('inpRepEnd'),
  btnSetStartPlayhead: document.getElementById('btnSetStartPlayhead'),
  btnSetTurnPlayhead: document.getElementById('btnSetTurnPlayhead'),
  btnSetEndPlayhead: document.getElementById('btnSetEndPlayhead'),
  btnAddRepAtPlayhead: document.getElementById('btnAddRepAtPlayhead'),
  btnSplitRepAtPlayhead: document.getElementById('btnSplitRepAtPlayhead'),
  btnMergeNextRep: document.getElementById('btnMergeNextRep'),
  btnDeleteRep: document.getElementById('btnDeleteRep'),

  btnExportJson: document.getElementById('btnExportJson'),
  btnExportCsv: document.getElementById('btnExportCsv'),
  kpiTotalReps: document.getElementById('kpiTotalReps'),
  kpiIntent: document.getElementById('kpiIntent'),
  kpiScore: document.getElementById('kpiScore'),
  kpiExtraLabel: document.getElementById('kpiExtraLabel'),
  kpiExtraVal: document.getElementById('kpiExtraVal'),
  lrVerifyBanner: document.getElementById('lrVerifyBanner'),
  proxyDisclaimerBox: document.getElementById('proxyDisclaimerBox'),
  cuesList: document.getElementById('cuesList'),
  trendChartsContainer: document.getElementById('trendChartsContainer'),
  repTableHead: document.getElementById('repTableHead'),
  repTableBody: document.getElementById('repTableBody'),

  // Settings
  btnResetDefaults: document.getElementById('btnResetDefaults'),
  setModelVariant: document.getElementById('setModelVariant'),
  setAnalysisFps: document.getElementById('setAnalysisFps'),
  setVisThreshold: document.getElementById('setVisThreshold'),
  setSmoothRadius: document.getElementById('setSmoothRadius'),
  settingsGridHinge: document.getElementById('settingsGridHinge'),
  settingsGridRow: document.getElementById('settingsGridRow'),
  settingsGridTri: document.getElementById('settingsGridTri'),

  guideContentWrap: document.getElementById('guideContentWrap'),
};

// ---------- Threshold Settings Metadata ----------
const THRESHOLD_FIELDS = {
  hip_hinge: [
    { key: 'maxHipSwaySdPct', labelKey: 'th_maxHipSwaySdPct', step: 0.1, min: 0.5, max: 10 },
    { key: 'maxCrossRepHipDriftPct', labelKey: 'th_maxCrossRepHipDriftPct', step: 0.2, min: 0.5, max: 15 },
    { key: 'maxKneeDriftDeg', labelKey: 'th_maxKneeDriftDeg', step: 0.5, min: 1, max: 25 },
    { key: 'maxSetKneeSdDeg', labelKey: 'th_maxSetKneeSdDeg', step: 0.5, min: 1, max: 20 },
    { key: 'maxSetHipSdDeg', labelKey: 'th_maxSetHipSdDeg', step: 0.5, min: 1, max: 20 },
    { key: 'minHipShiftPct', labelKey: 'th_minHipShiftPct', step: 1, min: 5, max: 45 },
    { key: 'targetBottomHipMaxDeg', labelKey: 'th_targetBottomHipMaxDeg', step: 1, min: 70, max: 145 },
    { key: 'minLockoutHipDeg', labelKey: 'th_minLockoutHipDeg', step: 1, min: 135, max: 178 },
    { key: 'minEccentricSec', labelKey: 'th_hingeMinEcc', step: 0.1, min: 0.3, max: 5 },
  ],
  row: [
    { key: 'maxTrapAsymPct', labelKey: 'th_maxTrapAsymPct', step: 0.5, min: 1, max: 20 },
    { key: 'maxTrapSinglePct', labelKey: 'th_maxTrapSinglePct', step: 0.5, min: 2, max: 30 },
    { key: 'maxRetractAsymPct', labelKey: 'th_maxRetractAsymPct', step: 0.5, min: 1, max: 25 },
    { key: 'minRetractProxyPct', labelKey: 'th_minRetractProxyPct', step: 1, min: 5, max: 50 },
    { key: 'maxTrunkSwayPct', labelKey: 'th_maxTrunkSwayPct', step: 0.2, min: 0.5, max: 15 },
    { key: 'minEccentricSec', labelKey: 'th_rowMinEcc', step: 0.1, min: 0.3, max: 5 },
  ],
  triceps: [
    { key: 'maxBottomElbowDeg', labelKey: 'th_maxBottomElbowDeg', step: 1, min: 35, max: 100 },
    { key: 'maxBottomLossDeg', labelKey: 'th_maxBottomLossDeg', step: 0.5, min: 2, max: 25 },
    { key: 'minTopElbowDeg', labelKey: 'th_minTopElbowDeg', step: 1, min: 115, max: 175 },
    { key: 'maxTopLossDeg', labelKey: 'th_maxTopLossDeg', step: 1, min: 4, max: 45 },
    { key: 'maxElbowFlareDeg', labelKey: 'th_maxElbowFlareDeg', step: 1, min: 10, max: 70 },
    { key: 'maxElbowHeightDiffPct', labelKey: 'th_maxElbowHeightDiffPct', step: 0.5, min: 1, max: 20 },
    { key: 'minBottomPauseSec', labelKey: 'th_minBottomPauseSec', step: 0.05, min: 0, max: 3 },
    { key: 'minEccentricSec', labelKey: 'th_triMinEcc', step: 0.1, min: 0.3, max: 5 },
  ],
};

// ---------- Translation & Static UI Refresh ----------

function applyI18n() {
  document.documentElement.lang = state.lang;
  dom.btnLang.textContent = state.lang === 'zh-Hant' ? 'EN' : '繁中';

  document.querySelectorAll('[data-i18n]').forEach((el) => {
    const key = el.getAttribute('data-i18n');
    // Keep dynamic button state labels accurate
    if (el === dom.btnAnalyze && state.rawSession) {
      el.textContent = t(state.lang, 'reanalyzeBtn');
      return;
    }
    if (el === dom.btnToggleRepEdit) {
      el.textContent = t(state.lang, state.isEditingReps ? 'doneEditRepsBtn' : 'editRepsBtn');
      return;
    }
    el.textContent = t(state.lang, key);
  });

  updateExerciseContextLabels();
  buildSettingsInputs();
  renderGuideContent();
  refreshOfflineModelBadge();

  if (state.evaluation) {
    renderAllAnalysisOutputs();
  }
}

function updateExerciseContextLabels() {
  const ex = EXERCISES[state.exerciseId];
  dom.cameraPlaneBadge.textContent = t(state.lang, `cameraBadge_${ex.cameraView}`);
  dom.mirrorHintText.textContent = t(state.lang, `mirrorHint_${ex.cameraView}`);
  dom.intentDescText.textContent = t(state.lang, `intent_${state.intent}_desc`);

  dom.wrapToggleTrail.hidden = state.exerciseId !== 'hip_hinge';

  const discKey =
    state.exerciseId === 'row'
      ? 'proxyDisclaimerRow'
      : state.exerciseId === 'triceps'
      ? 'proxyDisclaimerTriceps'
      : 'proxyDisclaimerHinge';
  dom.proxyDisclaimerBox.textContent = t(state.lang, discKey);

  const turnKey =
    ex.repPolarity === 'top_down_top'
      ? 'repPeakLbl_top_down_top'
      : 'repPeakLbl_bottom_up_bottom';
  dom.lblRepTurn.setAttribute('data-i18n', turnKey);
  dom.lblRepTurn.textContent = t(state.lang, turnKey);
}

// ---------- Re-processing & Evaluation Pipeline ----------

function recomputeFromRawSession({ resetBoundaries = false } = {}) {
  if (!state.rawSession) return;
  const ex = EXERCISES[state.exerciseId];

  // 1) Viewpoint-Consistent Anatomical Left/Right Lock
  const locked = applyViewpointAnatomicalLock(
    state.rawSession.rawFrames,
    ex.cameraView,
    state.isMirrored
  );
  state.lrLockStats = {
    verifiedCount: locked.verifiedCount,
    validPoseFrames: locked.validPoseFrames,
  };

  // 2) Zero-phase Gaussian smoothing
  state.processedFrames = smoothLandmarkFrames(locked.frames, state.settings.smoothingRadius);

  // 3) Exercise-specific continuous biomechanical features
  state.clipFeatures = computeClipFrameFeatures(
    state.processedFrames,
    state.exerciseId,
    state.rawSession.videoWidth,
    state.rawSession.videoHeight
  );

  // 4) Auto rep segmentation (unless keeping manual edits)
  state.autoBoundaries = autoSegmentReps(state.processedFrames, state.clipFeatures);
  if (resetBoundaries || !state.isManualBoundaries) {
    state.repBoundaries = state.autoBoundaries.map((b) => ({ ...b }));
    state.isManualBoundaries = false;
    state.selectedRepIdx = 0;
  } else {
    state.repBoundaries = normalizeRepBoundaries(
      state.repBoundaries,
      state.processedFrames,
      state.clipFeatures
    );
    state.selectedRepIdx = Math.min(
      state.selectedRepIdx,
      Math.max(0, state.repBoundaries.length - 1)
    );
  }

  evaluateCurrentReps();
}

function evaluateCurrentReps() {
  if (!state.processedFrames || !state.clipFeatures) return;
  state.evaluation = evaluateWorkoutSet({
    frames: state.processedFrames,
    clipFeatures: state.clipFeatures,
    repBoundaries: state.repBoundaries,
    intent: state.intent,
    settings: state.settings,
  });
  // Sync normalized boundaries back
  state.repBoundaries = state.evaluation.reps.map((r) => ({
    startFrame: r.startFrame,
    turnFrame: r.turnFrame,
    endFrame: r.endFrame,
    startSec: r.startSec,
    turnSec: r.turnSec,
    endSec: r.endSec,
  }));
  if (state.selectedRepIdx >= state.repBoundaries.length) {
    state.selectedRepIdx = Math.max(0, state.repBoundaries.length - 1);
  }
  renderAllAnalysisOutputs();
  drawCurrentOverlayFrame();
}

// ---------- Rendering Results (Timeline, KPIs, Cues, Charts, Table) ----------

function fmtVal(v, digits = 1) {
  if (v === null || v === undefined || !Number.isFinite(v)) {
    return `<span class="tag-occluded">${t(state.lang, 'occludedTag')}</span>`;
  }
  return Number(v).toFixed(digits);
}

function fmtSigned(v, digits = 1) {
  if (v === null || v === undefined || !Number.isFinite(v)) {
    return `<span class="tag-occluded">${t(state.lang, 'occludedTag')}</span>`;
  }
  const n = Number(v);
  return `${n > 0 ? '+' : ''}${n.toFixed(digits)}`;
}

function renderAllAnalysisOutputs() {
  const ev = state.evaluation;
  if (!ev) return;

  dom.btnToggleRepEdit.disabled = false;
  dom.btnExportJson.disabled = false;
  dom.btnExportCsv.disabled = false;
  dom.manualRepBadge.hidden = !state.isManualBoundaries;
  dom.btnResetAutoReps.hidden = !state.isManualBoundaries;

  dom.signalLabelLine.textContent =
    state.lang === 'en' ? state.clipFeatures.signalLabelEn : state.clipFeatures.signalLabelZh;

  // 1) Interactive Timeline SVG
  renderSignalTimeline({
    svgEl: dom.timelineSvg,
    frames: state.processedFrames,
    clipFeatures: state.clipFeatures,
    reps: ev.reps,
    selectedRepIndex: state.selectedRepIdx,
    currentTimeSec: dom.mainVideo.currentTime || 0,
    onSeekTime: (sec) => {
      dom.mainVideo.currentTime = sec;
      drawCurrentOverlayFrame();
    },
    onSelectRep: (idx) => {
      selectRep(idx, true);
    },
  });

  syncRepEditorInputs();

  // 2) Summary KPIs
  dom.kpiTotalReps.textContent = String(ev.reps.length);
  dom.kpiIntent.textContent = t(state.lang, `intent_${ev.intent}`);
  dom.kpiScore.textContent = ev.setScore !== null ? `${ev.setScore} / 100` : '—';

  if (ev.exerciseId === 'hip_hinge') {
    dom.kpiExtraLabel.textContent = t(state.lang, 'nearSideDetected');
    const sideStr =
      ev.summaryStats.trackedSide === 'L'
        ? t(state.lang, 'sideLeft')
        : t(state.lang, 'sideRight');
    dom.kpiExtraVal.textContent = `${sideStr} · ${t(state.lang, 'occludedTag')}: ${ev.occludedCount}`;
  } else {
    dom.kpiExtraLabel.textContent = t(state.lang, 'occludedCount');
    dom.kpiExtraVal.textContent = String(ev.occludedCount);
  }

  if (state.lrLockStats && state.lrLockStats.validPoseFrames > 0) {
    dom.lrVerifyBanner.hidden = false;
    dom.lrVerifyBanner.textContent = t(state.lang, 'lrLockedNote', {
      count: state.lrLockStats.verifiedCount,
      total: state.lrLockStats.validPoseFrames,
    });
  }

  // 3) Rule Cues List
  dom.cuesList.innerHTML = '';
  if (ev.cues.length === 0) {
    const li = document.createElement('li');
    li.className = 'cue-item info';
    li.textContent = t(state.lang, 'noIssuesCue');
    dom.cuesList.appendChild(li);
  } else {
    for (const c of ev.cues) {
      const li = document.createElement('li');
      li.className = `cue-item ${c.severity === 'info' ? 'info' : 'warn'}`;
      const badgeText =
        c.rep === 'ALL'
          ? state.lang === 'en'
            ? 'SET'
            : '全組'
          : `Rep ${c.rep}`;
      li.innerHTML = `<span class="cue-badge">${badgeText}</span>${
        state.lang === 'en' ? c.en : c.zh
      }`;
      dom.cuesList.appendChild(li);
    }
  }

  // 4) Overview Trend Charts
  renderOverviewTrendCharts({
    containerEl: dom.trendChartsContainer,
    evaluation: ev,
    settings: state.settings,
    lang: state.lang,
  });

  // 5) Rep-by-Rep Metrics Table
  renderRepTable(ev);
}

function renderRepTable(ev) {
  const L = state.lang;
  dom.repTableHead.innerHTML = '';
  dom.repTableBody.innerHTML = '';

  const trHead = document.createElement('tr');
  let cols = [];

  if (ev.exerciseId === 'hip_hinge') {
    cols = [
      { label: t(L, 'colRep') },
      { label: t(L, 'colTime') },
      { label: t(L, 'colHipBot') },
      { label: t(L, 'colHipTop') },
      { label: t(L, 'colKneeBot') },
      { label: t(L, 'colKneeDelta') },
      { label: t(L, 'colTrunkMax') },
      { label: t(L, 'colHipShift') },
      { label: t(L, 'colHipSway') },
      { label: t(L, 'colEccCon') },
      { label: t(L, 'colScore') },
    ];
  } else if (ev.exerciseId === 'row') {
    // Left and Right strictly separated with visual Cyan (L) vs Orange (R) column headers!
    cols = [
      { label: t(L, 'colRep') },
      { label: t(L, 'colTime') },
      { label: t(L, 'colTrapL'), cls: 'col-left' },
      { label: t(L, 'colTrapR'), cls: 'col-right' },
      { label: t(L, 'colTrapDiff') },
      { label: t(L, 'colEarShRawLR') },
      { label: t(L, 'colRetractL'), cls: 'col-left' },
      { label: t(L, 'colRetractR'), cls: 'col-right' },
      { label: t(L, 'colTrunkSway') },
      { label: t(L, 'colRowTempo') },
      { label: t(L, 'colScore') },
    ];
  } else {
    cols = [
      { label: t(L, 'colRep') },
      { label: t(L, 'colTime') },
      { label: t(L, 'colTriBottom') },
      { label: t(L, 'colTriTop') },
      { label: t(L, 'colTriRom') },
      { label: t(L, 'colFlare') },
      { label: t(L, 'colElbowHeightDiff') },
      { label: t(L, 'colBottomPause') },
      { label: t(L, 'colTriTempo') },
      { label: t(L, 'colScore') },
    ];
  }

  for (const c of cols) {
    const th = document.createElement('th');
    th.textContent = c.label;
    if (c.cls) th.className = c.cls;
    trHead.appendChild(th);
  }
  dom.repTableHead.appendChild(trHead);

  ev.reps.forEach((r, idx) => {
    const tr = document.createElement('tr');
    if (idx === state.selectedRepIdx) tr.classList.add('selected');
    tr.addEventListener('click', () => selectRep(idx, true));

    const timeRange = `${r.startSec.toFixed(1)}–${r.endSec.toFixed(1)}`;
    const flagSet = new Set(r.flags || []);

    if (ev.exerciseId === 'hip_hinge') {
      tr.innerHTML = `
        <td><strong>#${r.repNumber}</strong></td>
        <td>${timeRange}</td>
        <td class="${flagSet.has('shallow_hinge') ? 'cell-warn' : ''}">${fmtVal(r.hipBottomDeg, 1)}</td>
        <td class="${flagSet.has('incomplete_lockout') ? 'cell-warn' : ''}">${fmtVal(r.hipTopDeg, 1)}</td>
        <td>${fmtVal(r.kneeBottomDeg, 1)}</td>
        <td class="${flagSet.has('knee_drift') ? 'cell-warn' : ''}">${r.repNumber === 1 ? '—' : fmtSigned(r.kneeDeltaDeg, 1)}</td>
        <td>${fmtVal(r.trunkMaxDeg, 1)}</td>
        <td class="${flagSet.has('shallow_shift') ? 'cell-warn' : ''}">${fmtVal(r.hipShiftPct, 1)}</td>
        <td class="${flagSet.has('sway') ? 'cell-warn' : ''}">${fmtVal(r.hipSwaySdPct, 2)}</td>
        <td>${r.eccSec.toFixed(2)} / ${r.pauseSec.toFixed(2)} / ${r.conSec.toFixed(2)}</td>
        <td><strong>${r.score}</strong></td>
      `;
    } else if (ev.exerciseId === 'row') {
      const earPair = `${fmtVal(r.earShDistLPct, 1)} / ${fmtVal(r.earShDistRPct, 1)}`;
      tr.innerHTML = `
        <td><strong>#${r.repNumber}</strong></td>
        <td>${timeRange}</td>
        <td class="cell-left">${fmtVal(r.trapProxyLPct, 1)}</td>
        <td class="cell-right">${fmtVal(r.trapProxyRPct, 1)}</td>
        <td class="${flagSet.has('trap_asym') ? 'cell-warn' : ''}">${fmtSigned(r.trapDiffLRPct, 1)}</td>
        <td>${earPair}</td>
        <td class="cell-left">${fmtVal(r.retractProxyLPct, 1)}</td>
        <td class="cell-right">${fmtVal(r.retractProxyRPct, 1)}</td>
        <td class="${flagSet.has('trunk_sway') ? 'cell-warn' : ''}">${fmtVal(r.trunkSwayPct, 2)}</td>
        <td>${r.conSec.toFixed(2)} / ${r.peakPauseSec.toFixed(2)} / ${r.eccSec.toFixed(2)}</td>
        <td><strong>${r.score}</strong></td>
      `;
    } else {
      tr.innerHTML = `
        <td><strong>#${r.repNumber}</strong></td>
        <td>${timeRange}</td>
        <td class="${flagSet.has('shallow_bottom') ? 'cell-warn' : ''}">${fmtVal(r.bottomElbowDeg, 1)}</td>
        <td class="${flagSet.has('short_top') ? 'cell-warn' : ''}">${fmtVal(r.topElbowDeg, 1)}</td>
        <td>${fmtVal(r.romElbowDeg, 1)}</td>
        <td class="${flagSet.has('flare') ? 'cell-warn' : ''}">${fmtVal(r.elbowFlareDeg, 1)}</td>
        <td class="${flagSet.has('elbow_asym') ? 'cell-warn' : ''}">${fmtSigned(r.elbowHeightDiffLRPct, 1)}</td>
        <td>${r.bottomPauseSec.toFixed(2)}</td>
        <td>${r.eccSec.toFixed(2)} / ${r.bottomPauseSec.toFixed(2)} / ${r.conSec.toFixed(2)}</td>
        <td><strong>${r.score}</strong></td>
      `;
    }

    dom.repTableBody.appendChild(tr);
  });
}

function selectRep(idx, seekToStart = false) {
  if (!state.repBoundaries || idx < 0 || idx >= state.repBoundaries.length) return;
  state.selectedRepIdx = idx;
  const rep = state.repBoundaries[idx];
  if (seekToStart && dom.mainVideo.src) {
    dom.mainVideo.currentTime = rep.startSec;
  }
  renderAllAnalysisOutputs();
  drawCurrentOverlayFrame();
}

// ---------- Manual Rep Boundary Editor ----------

function syncRepEditorInputs() {
  if (!state.isEditingReps) {
    dom.repEditorPanel.hidden = true;
    return;
  }
  dom.repEditorPanel.hidden = false;
  const rep = state.repBoundaries[state.selectedRepIdx];
  const inputsWrap = document.getElementById('repEditorInputsWrap');
  if (!rep) {
    dom.editingRepTitle.textContent = state.lang === 'en' ? 'No Reps' : '目前無 Rep';
    inputsWrap.hidden = true;
    dom.btnMergeNextRep.disabled = true;
    dom.btnDeleteRep.disabled = true;
    return;
  }
  inputsWrap.hidden = false;
  dom.editingRepTitle.textContent = `Rep ${state.selectedRepIdx + 1} (${rep.startSec.toFixed(2)}s – ${rep.endSec.toFixed(2)}s)`;
  dom.inpRepStart.value = rep.startSec.toFixed(2);
  dom.inpRepTurn.value = rep.turnSec.toFixed(2);
  dom.inpRepEnd.value = rep.endSec.toFixed(2);
  dom.btnMergeNextRep.disabled = state.selectedRepIdx >= state.repBoundaries.length - 1;
  dom.btnDeleteRep.disabled = false;
}

function updateSelectedRepBoundary(field, newSec) {
  const rep = state.repBoundaries[state.selectedRepIdx];
  if (!rep || !Number.isFinite(newSec)) return;
  const updated = {
    startSec: rep.startSec,
    turnSec: rep.turnSec,
    endSec: rep.endSec,
  };
  if (field === 'start') updated.startSec = Math.max(0, Math.min(newSec, updated.turnSec - 0.12));
  if (field === 'turn') {
    updated.turnSec = Math.max(updated.startSec + 0.12, Math.min(newSec, updated.endSec - 0.12));
  }
  if (field === 'end') {
    const dur = state.rawSession?.durationSec || 9999;
    updated.endSec = Math.min(dur, Math.max(newSec, updated.turnSec + 0.12));
  }

  state.repBoundaries[state.selectedRepIdx] = updated;
  state.isManualBoundaries = true;
  dom.mainVideo.currentTime = newSec;
  evaluateCurrentReps();
}

// ---------- Video Upload & Deterministic Analysis ----------

function handleVideoFileChosen(file) {
  if (!file) return;
  if (state.videoUrl) {
    URL.revokeObjectURL(state.videoUrl);
  }
  state.videoFile = file;
  state.videoUrl = URL.createObjectURL(file);
  state.rawSession = null;
  state.evaluation = null;
  state.isManualBoundaries = false;

  dom.videoStageWrap.classList.remove('is-empty');
  dom.mainVideo.src = state.videoUrl;
  dom.mainVideo.load();
  dom.videoEmptyHint.hidden = true;
  dom.btnAnalyze.disabled = false;
  dom.btnAnalyze.textContent = t(state.lang, 'analyzeBtn');
  dom.btnPlayPause.disabled = false;
  dom.btnSpeed.disabled = false;

  const mb = (file.size / (1024 * 1024)).toFixed(1);
  dom.fileMetaBar.hidden = false;
  dom.fileMetaBar.textContent = `${file.name} (${mb} MB)`;

  dom.mainVideo.onloadedmetadata = () => {
    const vw = dom.mainVideo.videoWidth;
    const vh = dom.mainVideo.videoHeight;
    const dur = dom.mainVideo.duration || 0;
    dom.videoStageWrap.classList.toggle('landscape', vw > vh);
    if (vw > 0 && vh > 0) {
      dom.videoStageWrap.style.aspectRatio = `${vw} / ${vh}`;
    }
    dom.fileMetaBar.textContent = `${file.name} · ${vw}×${vh} · ${dur.toFixed(1)}s · ${mb} MB`;
    dom.timeReadout.textContent = `0.00 / ${dur.toFixed(2)}s`;
    const ctx = dom.overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, dom.overlayCanvas.width, dom.overlayCanvas.height);
    // Force mobile Safari / WebView to decode & paint the initial video frame instead of showing black
    if (dur > 0.01 && dom.mainVideo.currentTime === 0) {
      dom.mainVideo.currentTime = 0.001;
    }
  };
}

async function runFullAnalysis() {
  if (!state.videoUrl || state.isAnalyzing) return;
  state.isAnalyzing = true;
  state.abortController = new AbortController();

  dom.mainVideo.pause();
  dom.btnAnalyze.disabled = true;
  dom.btnCancelAnalyze.hidden = false;
  dom.progressBox.hidden = false;
  dom.progressFill.style.width = '2%';
  dom.progressText.textContent = t(state.lang, 'loadingModelStatus');

  try {
    const result = await extractVideoPoseFrames({
      videoUrl: state.videoUrl,
      fps: state.settings.analysisFps,
      modelVariant: state.settings.modelVariant,
      signal: state.abortController.signal,
      onModelLoading: () => {
        dom.progressText.textContent = t(state.lang, 'loadingModelStatus');
      },
      onProgress: ({ done, total, pct, etaSec, tSec, landmarks }) => {
        dom.progressFill.style.width = `${pct}%`;
        dom.progressText.textContent = t(state.lang, 'analyzingStatus', {
          done,
          total,
          pct,
          eta: etaSec,
        });
        // Live visual feedback on main video stage every 4 frames without slowing decode
        if (done % 4 === 0 || done === total) {
          dom.mainVideo.currentTime = tSec;
          if (landmarks) {
            renderPoseOverlay({
              canvas: dom.overlayCanvas,
              videoEl: dom.mainVideo,
              frames: [{ tSec, landmarks }],
              clipFeatures: null,
              currentTimeSec: tSec,
              visThreshold: state.settings.visibilityThreshold,
              options: getOverlayOptions(),
              lang: state.lang,
            });
          }
        }
      },
    });

    state.rawSession = {
      fileName: state.videoFile?.name || 'video.mp4',
      isMirrored: state.isMirrored,
      ...result,
    };

    recomputeFromRawSession({ resetBoundaries: true });
    dom.btnAnalyze.textContent = t(state.lang, 'reanalyzeBtn');
    refreshOfflineModelBadge();

    if (state.repBoundaries.length > 0) {
      dom.mainVideo.currentTime = state.repBoundaries[0].startSec;
    } else {
      dom.mainVideo.currentTime = 0;
    }
  } catch (err) {
    if (err?.name !== 'AbortError') {
      alert(err?.message || String(err));
    }
  } finally {
    state.isAnalyzing = false;
    state.abortController = null;
    dom.btnAnalyze.disabled = !state.videoUrl;
    dom.btnCancelAnalyze.hidden = true;
    dom.progressBox.hidden = true;
  }
}

// ---------- Playback & Live 60fps Overlay Loop ----------

function getOverlayOptions() {
  return {
    showSkeleton: dom.chkShowSkeleton.checked,
    showLRLabels: dom.chkShowLR.checked,
    showAngles: dom.chkShowAngles.checked,
    showTrail: dom.chkShowTrail.checked,
  };
}

function drawCurrentOverlayFrame() {
  const cur = dom.mainVideo.currentTime || 0;
  const dur = dom.mainVideo.duration || 0;
  dom.timeReadout.textContent = `${cur.toFixed(2)} / ${dur.toFixed(2)}s`;

  if (state.processedFrames) {
    renderPoseOverlay({
      canvas: dom.overlayCanvas,
      videoEl: dom.mainVideo,
      frames: state.processedFrames,
      clipFeatures: state.clipFeatures,
      currentTimeSec: cur,
      visThreshold: state.settings.visibilityThreshold,
      options: getOverlayOptions(),
      lang: state.lang,
    });
    updateTimelinePlayhead(dom.timelineSvg, state.processedFrames, cur);
  }
}

function startPlaybackRafLoop() {
  function tick() {
    if (!dom.mainVideo.paused && !dom.mainVideo.ended) {
      // Optional Loop Selected Rep
      if (dom.chkLoopRep.checked && state.repBoundaries[state.selectedRepIdx]) {
        const rep = state.repBoundaries[state.selectedRepIdx];
        if (dom.mainVideo.currentTime >= rep.endSec || dom.mainVideo.currentTime < rep.startSec - 0.1) {
          dom.mainVideo.currentTime = rep.startSec;
        }
      }
      drawCurrentOverlayFrame();
      requestAnimationFrame(tick);
    }
  }
  requestAnimationFrame(tick);
}

// ---------- Settings Tab Builder ----------

function buildSettingsInputs() {
  dom.setModelVariant.value = state.settings.modelVariant;
  dom.setAnalysisFps.value = String(state.settings.analysisFps);
  dom.setVisThreshold.value = state.settings.visibilityThreshold;
  dom.setSmoothRadius.value = state.settings.smoothingRadius;

  const mapGrids = [
    ['hip_hinge', dom.settingsGridHinge],
    ['row', dom.settingsGridRow],
    ['triceps', dom.settingsGridTri],
  ];

  for (const [exId, container] of mapGrids) {
    container.innerHTML = '';
    for (const field of THRESHOLD_FIELDS[exId]) {
      const wrap = document.createElement('div');
      const lbl = document.createElement('label');
      lbl.className = 'field-label';
      lbl.textContent = t(state.lang, field.labelKey);

      const inp = document.createElement('input');
      inp.type = 'number';
      inp.className = 'num-input';
      inp.step = String(field.step);
      inp.min = String(field.min);
      inp.max = String(field.max);
      inp.value = state.settings[exId][field.key];

      inp.addEventListener('change', () => {
        const val = Number(inp.value);
        if (!Number.isFinite(val)) return;
        state.settings[exId][field.key] = val;
        saveSettings(state.settings);
        if (state.evaluation && state.exerciseId === exId) {
          evaluateCurrentReps();
        }
      });

      wrap.appendChild(lbl);
      wrap.appendChild(inp);
      container.appendChild(wrap);
    }
  }
}

// ---------- Guide & Honest Biomechanical Limitations Content ----------

function renderGuideContent() {
  if (state.lang === 'en') {
    dom.guideContentWrap.innerHTML = `
      <h2>Measurement Architecture, Honest Limitations & 3-Clip Verification Steps</h2>
      <p><strong>Core Design Principle:</strong> Measurement First · Coaching Rules Second · Zero LLM Hallucinated Grading. Pinned engine: <code>@mediapipe/tasks-vision@${TASKS_VISION_VERSION}</code> (model release <code>/1/</code>).</p>

      <h3>1. How Each Acceptance Clip Is Verified</h3>
      <ol>
        <li><strong>Clip A — Side-View Hip Hinge / RDL (Student):</strong>
          Select <em>Hip Hinge / Romanian Deadlift (Side View)</em> and either <em>Standard Full ROM</em> or <em>Stability Priority</em>. Run analysis. Check:
          <ul>
            <li>Per-rep <strong>Hip Midpoint Path Sway SD (% Torso)</strong> and set-wide <strong>Bottom Hip A-P Drift SD</strong> highlight trajectory floating across the set.</li>
            <li>Set-wide <strong>Bottom Knee SD</strong>, <strong>Bottom Hip SD</strong>, and per-rep <strong>Knee Δ vs Prev (°)</strong> explicitly flag rep-to-rep angle inconsistency rather than praising early reps.</li>
          </ul>
        </li>
        <li><strong>Clip B — Posterior-View Chest-Supported Row (Coach):</strong>
          Select <em>Chest-Supported Row (Posterior / Back View)</em>. Ensure <em>Mirrored Selfie Video</em> is OFF for normal rear-camera footage (verify on the video overlay that cyan <code>L (Left)</code> sits on your left shoulder on screen-left, and orange <code>R (Right)</code> sits on your right shoulder on screen-right). Run analysis. Check:
          <ul>
            <li><strong>Left (L) Upper-Trap Proxy (%)</strong> and <strong>Right (R) Upper-Trap Proxy (%)</strong> are displayed in separate columns and separate trend lines.</li>
            <li>When the left shoulder elevates closer to the left ear, <strong>Left (L) Upper-Trap Proxy &gt; Right (R) Upper-Trap Proxy</strong> (<code>L−R Diff &gt; 0</code>), never inverted.</li>
          </ul>
        </li>
        <li><strong>Clip C — Front-View Seated Overhead Triceps Extension Machine (Coach):</strong>
          Select <em>Seated Overhead Triceps Extension Machine (Front View)</em> and choose <strong>Lengthened-Biased Priority</strong>. Run analysis. Check:
          <ul>
            <li>Late-set shortened top extension (lower <em>Top Elbow °</em>) receives <strong>0 penalty</strong> and triggers an affirmative <em>Intent Aligned</em> note rather than an error.</li>
            <li><strong>Bottom Elbow (°)</strong> stays consistently low across reps, confirming bottom stretch depth is maintained.</li>
            <li>Rep count matches true reps: bottom pauses and grip adjustments are filtered out by topological prominence; machine entry/exit with elbows below shoulders is gated out.</li>
          </ul>
        </li>
        <li><strong>Re-run Determinism Check:</strong> Click <em>Re-run Full Analysis</em> on the same clip — uniform fixed-step timestamps and fresh tracker initialization produce identical rep counts and metrics.</li>
      </ol>

      <h3>2. Honest Biomechanical Limitations (What 2D Monocular Pose Cannot Do)</h3>
      <ul>
        <li><strong>Upper-Trap & Scapular Retraction Are 2D Geometric Proxies:</strong> Rear-camera 2D pose cannot measure intramuscular EMG activation (%) or true 3D scapular medial-border translation onto the ribcage (because pulling shoulders toward a rear camera slightly increases perspective scale while 3D retraction narrows width). Therefore, ear-to-shoulder shortening (%) and unilateral elbow-to-shoulder pull excursion (%) are explicitly labeled as geometric proxies.</li>
        <li><strong>Head / Hair / Barbell Plate Occlusion:</strong> Long hair covering ears in back view, barbell plates hiding ankles/knees in side view, or wrists passing behind the head in front-view triceps extension reduce landmark confidence. Rather than guessing, any metric below the visibility threshold is marked <strong>Low Vis</strong>.</li>
        <li><strong>Camera Angle Sensitivity:</strong> Out-of-plane camera rotation (&gt;15° oblique off true side/back/front view) introduces 2D projective angle bias. Keep the phone stationary and aligned with the target plane.</li>
        <li><strong>No Uncalibrated m/s Velocity or Medical Claims:</strong> Without a physical scale reference in the plane of motion, pixel-per-second cannot be honestly converted to m/s. Only phase durations (seconds) and body-normalized proportions (%) are reported, and no injury/safety diagnoses are ever made.</li>
      </ul>
    `;
  } else {
    dom.guideContentWrap.innerHTML = `
      <h2>量度原理、誠實限制聲明與三條片驗收步驟</h2>
      <p><strong>核心設計原則：</strong>量度行先 · 教練規則第二 · 唔畀大模型單獨打分。固定引擎版本：<code>@mediapipe/tasks-vision@${TASKS_VISION_VERSION}</code>（模型固定 <code>/1/</code> 版本，不使用 <code>@latest</code>）。</p>

      <h3>一、用你三條測試片逐條驗收嘅步驟</h3>
      <ol>
        <li><strong>片 A（側面 Hip Hinge / RDL，學生）：</strong>
          揀選「<em>Hip Hinge / Romanian Deadlift（側面機位）</em>」，訓練意圖揀「標準全幅度」或「穩定性優先」，載入片 A 撳「開始逐格量度分析」：
          <ul>
            <li>檢查摘要提示與趨勢圖：系統會先檢驗<strong>全組落底髖位前後漂移 SD</strong>、<strong>全組落底膝角 SD</strong> 同<strong>全組落底髖角 SD</strong>，再逐下標出超出門檻嘅<strong>髖軌跡浮動 SD (%軀幹)</strong> 同<strong>膝角逐 Rep 變化 (°)</strong>，唔會因為頭一兩下角度正常就漏報全程重心浮動與動作未熟習。</li>
            <li>打開「髖中點軌跡線」重播影片，可直接喺畫面睇到離心同向心髖部軌跡有冇重疊定係前後飄移。</li>
          </ul>
        </li>
        <li><strong>片 B（背面 Chest-Supported Row，教練本人）：</strong>
          揀選「<em>Chest-Supported Row（背面機位）</em>」：
          <ul>
            <li>確認「前鏡頭鏡像影片」保持<strong>關閉</strong>（一般後鏡頭背面拍攝：畫面左方＝你嘅身體左肩 <code>L 左</code> 青藍色標記，畫面右方＝身體右肩 <code>R 右</code> 橙色標記；系統已內置背面機位解剖左右鎖定，防止 MediaPipe 因睇唔到正面五官而掉轉左右）。</li>
            <li>檢查明細表與雙線趨勢圖：<strong>左 (L) 上斜方代償代理 (%)</strong> 同 <strong>右 (R) 上斜方代償代理 (%)</strong> 完全獨立分欄顯示；當左肩向耳方向聳起較多，左耳肩距較短，<strong>左邊代償代理數值會高過右邊（左右差 L−R 為正數 +%）</strong>，絕不調轉。</li>
          </ul>
        </li>
        <li><strong>片 C（正面 Seated Overhead Triceps Extension Machine，教練本人）：</strong>
          揀選「<em>Seated Overhead Triceps Extension Machine（正面機位）</em>」，訓練意圖揀「<strong>拉長端優先</strong>」：
          <ul>
            <li>檢查提示區：後段力竭頂端伸展角縮短時，系統<strong>唔會標成錯誤、唔扣分</strong>，並會顯示青綠色「策略符合（不扣分）」觀察提示。</li>
            <li>檢查趨勢圖上下包絡線與明細表「落底肘角 (°)」：可一眼睇到下線（落底深度）全程維持平穩達標，而上線（頂端角度）喺後段下降。</li>
            <li>檢查總 Rep 數與「底部停留 (s)」：底部拉長停頓同微調握法只計入停留秒數，唔會誤當成新 Rep；入機／出機雙肘放低過肩嘅片段亦已自動排除。</li>
          </ul>
        </li>
        <li><strong>重跑一致性與遮擋驗收：</strong>同一條片再撳一次「重跑完整分析（驗證一致性）」，由於採用固定時間網格取樣同每次全新初始化追蹤器狀態，Rep 數同各項數值會一致；被槓片、頭髮或頭部遮擋低過能見度門檻嘅部位會標示為「<strong>睇唔清</strong>」。</li>
      </ol>

      <h3>二、誠實量度限制（邊度做唔到或唔可靠，老實講明）</h3>
      <ul>
        <li><strong>上斜方代償與肩胛後收均屬 2D 幾何代理指標（Proxy），並非直接量度：</strong>
          單鏡頭 2D 影片冇辦法量度肌肉啟動百分比（EMG %），亦量唔到肩胛骨內側緣喺胸廓上嘅真實 3D 滑動毫米數（尤其背面拍攝時，向後拉近鏡頭會產生輕微透視放大，抵消部分水平內收像素）。因此本工具明確以「耳至肩距離縮短量」及「單側肩肘相對收縮位移」作為視覺代理指標，亦會受頭部側傾影響。</li>
        <li><strong>正面過頭三頭肌屈肘嘅深度投影限制：</strong>
          正面機位下前臂向鏡頭前後擺動屬於深度軸運動；純 2D 三點夾角喺 90° 附近會出現投影跳變。本工具採用「上臂軸向長度投影三角還原」計算連續肘角，對比較同一組內各 Rep 嘅落底深度維持度同頂端縮短趨勢非常穩定，但絕對角度數值仍會受上臂前後傾角影響（約 ±5°–10° 系統投影偏差）。</li>
        <li><strong>機位歪斜與遮擋：</strong>
          若拍攝角度偏離正側／正背／正前方超過約 15°、鏡頭中途移動、多人同時入鏡、或長髮完全遮蓋雙耳／大槓片遮住膝踝，關節點信心度會下降並標示為「睇唔清」。</li>
        <li><strong>唔做未校準物理速度同醫療判斷：</strong>
          未擺放已知長度比例尺校準前，絕不偽造 m/s 槓速；亦絕不輸出「安全／危險」或受傷風險診斷。</li>
      </ul>
    `;
  }
}

// ---------- Service Worker, Offline Model Cache & Install Events ----------

async function refreshOfflineModelBadge() {
  const isCached = await isModelCachedOffline(state.settings.modelVariant);
  dom.offlineBadge.hidden = !('serviceWorker' in navigator);
  if (isCached) {
    dom.btnCacheModel.classList.add('cached');
    dom.btnCacheModel.textContent = t(state.lang, 'modelCached');
  } else {
    dom.btnCacheModel.classList.remove('cached');
    dom.btnCacheModel.textContent = t(state.lang, 'cacheModelBtn');
  }
}

function bindEvents() {
  // Language switch
  dom.btnLang.addEventListener('click', () => {
    state.lang = state.lang === 'zh-Hant' ? 'en' : 'zh-Hant';
    applyI18n();
  });

  // Top navigation tabs
  dom.modeTabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = btn.getAttribute('data-tab');
      state.activeTab = tab;
      dom.modeTabs.forEach((b) => b.classList.toggle('active', b === btn));
      dom.viewAnalyze.hidden = tab !== 'analyze';
      dom.viewSettings.hidden = tab !== 'settings';
      dom.viewGuide.hidden = tab !== 'guide';
    });
  });

  // Pre-cache MediaPipe WASM & Pose model for offline usage
  dom.btnCacheModel.addEventListener('click', async () => {
    dom.btnCacheModel.disabled = true;
    dom.btnCacheModel.textContent = t(state.lang, 'cachingModel');
    try {
      await precacheOfflineAssets(state.settings.modelVariant, (done, total) => {
        dom.btnCacheModel.textContent = `${t(state.lang, 'cachingModel')} (${done}/${total})`;
      });
      await refreshOfflineModelBadge();
    } catch (err) {
      alert(
        state.lang === 'en'
          ? `Offline model cache failed: ${err.message}`
          : `下載離線模型失敗，請確認網絡連線：${err.message}`
      );
      await refreshOfflineModelBadge();
    } finally {
      dom.btnCacheModel.disabled = false;
    }
  });

  // Install PWA prompt
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    state.deferredInstallPrompt = e;
    dom.btnInstall.hidden = false;
  });
  dom.btnInstall.addEventListener('click', async () => {
    if (!state.deferredInstallPrompt) return;
    state.deferredInstallPrompt.prompt();
    await state.deferredInstallPrompt.userChoice;
    state.deferredInstallPrompt = null;
    dom.btnInstall.hidden = true;
  });

  // Exercise template change
  dom.exerciseSelect.addEventListener('change', () => {
    state.exerciseId = dom.exerciseSelect.value;
    updateExerciseContextLabels();
    if (state.rawSession) {
      recomputeFromRawSession({ resetBoundaries: true });
    }
  });

  // Training intent change (instant re-evaluation!)
  dom.intentBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.intent = btn.getAttribute('data-intent');
      dom.intentBtns.forEach((b) => b.classList.toggle('active', b === btn));
      updateExerciseContextLabels();
      if (state.rawSession) {
        evaluateCurrentReps();
      }
    });
  });

  // Mirror toggle (instant re-orientation!)
  dom.mirrorCheckbox.addEventListener('change', () => {
    state.isMirrored = dom.mirrorCheckbox.checked;
    if (state.rawSession) {
      state.rawSession.isMirrored = state.isMirrored;
      recomputeFromRawSession({ resetBoundaries: false });
    }
  });

  // Video file input
  dom.videoFileInput.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) handleVideoFileChosen(file);
  });

  // Run / Cancel analysis
  dom.btnAnalyze.addEventListener('click', runFullAnalysis);
  dom.btnCancelAnalyze.addEventListener('click', () => {
    if (state.abortController) state.abortController.abort();
  });

  // Video playback & overlay toggles
  dom.btnPlayPause.addEventListener('click', () => {
    if (dom.mainVideo.paused) {
      dom.mainVideo.play();
    } else {
      dom.mainVideo.pause();
    }
  });
  dom.mainVideo.addEventListener('play', startPlaybackRafLoop);
  dom.mainVideo.addEventListener('timeupdate', drawCurrentOverlayFrame);
  dom.mainVideo.addEventListener('seeked', drawCurrentOverlayFrame);
  window.addEventListener('resize', drawCurrentOverlayFrame);
  if ('ResizeObserver' in window) {
    new ResizeObserver(() => drawCurrentOverlayFrame()).observe(dom.videoStageWrap);
  }

  dom.btnSpeed.addEventListener('click', () => {
    state.playbackRateIdx = (state.playbackRateIdx + 1) % state.playbackRates.length;
    const rate = state.playbackRates[state.playbackRateIdx];
    dom.mainVideo.playbackRate = rate;
    dom.btnSpeed.textContent = `${rate.toFixed(rate === 0.25 ? 2 : 1)}x`;
  });

  [dom.chkShowSkeleton, dom.chkShowLR, dom.chkShowAngles, dom.chkShowTrail].forEach((chk) => {
    chk.addEventListener('change', drawCurrentOverlayFrame);
  });

  // Manual Rep Boundary Editor events
  dom.btnToggleRepEdit.addEventListener('click', () => {
    state.isEditingReps = !state.isEditingReps;
    dom.btnToggleRepEdit.textContent = t(
      state.lang,
      state.isEditingReps ? 'doneEditRepsBtn' : 'editRepsBtn'
    );
    syncRepEditorInputs();
  });

  dom.btnResetAutoReps.addEventListener('click', () => {
    state.repBoundaries = state.autoBoundaries.map((b) => ({ ...b }));
    state.isManualBoundaries = false;
    state.selectedRepIdx = 0;
    evaluateCurrentReps();
  });

  document.querySelectorAll('.btn-step').forEach((btn) => {
    btn.addEventListener('click', () => {
      const field = btn.getAttribute('data-bound');
      const delta = Number(btn.getAttribute('data-delta'));
      const rep = state.repBoundaries[state.selectedRepIdx];
      if (!rep) return;
      const base = field === 'start' ? rep.startSec : field === 'turn' ? rep.turnSec : rep.endSec;
      updateSelectedRepBoundary(field, Number((base + delta).toFixed(2)));
    });
  });

  dom.inpRepStart.addEventListener('change', () =>
    updateSelectedRepBoundary('start', Number(dom.inpRepStart.value))
  );
  dom.inpRepTurn.addEventListener('change', () =>
    updateSelectedRepBoundary('turn', Number(dom.inpRepTurn.value))
  );
  dom.inpRepEnd.addEventListener('change', () =>
    updateSelectedRepBoundary('end', Number(dom.inpRepEnd.value))
  );

  dom.btnSetStartPlayhead.addEventListener('click', () =>
    updateSelectedRepBoundary('start', dom.mainVideo.currentTime)
  );
  dom.btnSetTurnPlayhead.addEventListener('click', () =>
    updateSelectedRepBoundary('turn', dom.mainVideo.currentTime)
  );
  dom.btnSetEndPlayhead.addEventListener('click', () =>
    updateSelectedRepBoundary('end', dom.mainVideo.currentTime)
  );

  dom.btnAddRepAtPlayhead.addEventListener('click', () => {
    if (!state.rawSession) return;
    const cur = dom.mainVideo.currentTime || 0;
    const dur = state.rawSession.durationSec;
    const s = Math.max(0, cur - 1.2);
    const e = Math.min(dur, Math.max(s + 0.8, cur + 1.2));
    state.repBoundaries.push({
      startSec: s,
      turnSec: (s + e) * 0.5,
      endSec: e,
    });
    state.isManualBoundaries = true;
    evaluateCurrentReps();
    state.selectedRepIdx = state.repBoundaries.findIndex((r) => Math.abs(r.startSec - s) < 0.25);
    if (state.selectedRepIdx < 0) state.selectedRepIdx = state.repBoundaries.length - 1;
    renderAllAnalysisOutputs();
  });

  dom.btnSplitRepAtPlayhead.addEventListener('click', () => {
    const rep = state.repBoundaries[state.selectedRepIdx];
    if (!rep) return;
    const cur = dom.mainVideo.currentTime;
    const mid =
      cur > rep.startSec + 0.4 && cur < rep.endSec - 0.4
        ? cur
        : (rep.startSec + rep.endSec) * 0.5;
    if (mid - rep.startSec < 0.35 || rep.endSec - mid < 0.35) return;
    const r1 = { startSec: rep.startSec, endSec: mid };
    const r2 = { startSec: mid, endSec: rep.endSec };
    state.repBoundaries.splice(state.selectedRepIdx, 1, r1, r2);
    state.isManualBoundaries = true;
    evaluateCurrentReps();
  });

  dom.btnMergeNextRep.addEventListener('click', () => {
    const idx = state.selectedRepIdx;
    if (idx < 0 || idx >= state.repBoundaries.length - 1) return;
    const curRep = state.repBoundaries[idx];
    const nextRep = state.repBoundaries[idx + 1];
    state.repBoundaries.splice(idx, 2, {
      startSec: curRep.startSec,
      endSec: nextRep.endSec,
    });
    state.isManualBoundaries = true;
    evaluateCurrentReps();
  });

  dom.btnDeleteRep.addEventListener('click', () => {
    if (state.repBoundaries.length === 0) return;
    state.repBoundaries.splice(state.selectedRepIdx, 1);
    state.selectedRepIdx = Math.max(0, state.selectedRepIdx - 1);
    state.isManualBoundaries = true;
    evaluateCurrentReps();
  });

  // Export JSON & CSV
  dom.btnExportJson.addEventListener('click', () => {
    exportAnalysisJSON({
      sessionMeta: state.rawSession,
      evaluation: state.evaluation,
      settings: state.settings,
      isManualBoundaries: state.isManualBoundaries,
    });
  });

  dom.btnExportCsv.addEventListener('click', () => {
    exportAnalysisCSV({
      sessionMeta: state.rawSession,
      evaluation: state.evaluation,
      lang: state.lang,
    });
  });

  // Global Engine Settings
  dom.setModelVariant.addEventListener('change', () => {
    state.settings.modelVariant = dom.setModelVariant.value;
    saveSettings(state.settings);
    refreshOfflineModelBadge();
  });
  dom.setAnalysisFps.addEventListener('change', () => {
    state.settings.analysisFps = Number(dom.setAnalysisFps.value) || 15;
    saveSettings(state.settings);
  });
  dom.setVisThreshold.addEventListener('change', () => {
    const v = Math.max(0.25, Math.min(0.85, Number(dom.setVisThreshold.value) || 0.5));
    state.settings.visibilityThreshold = v;
    dom.setVisThreshold.value = v;
    saveSettings(state.settings);
    if (state.evaluation) evaluateCurrentReps();
  });
  dom.setSmoothRadius.addEventListener('change', () => {
    const r = Math.max(0, Math.min(4, Math.round(Number(dom.setSmoothRadius.value) || 2)));
    state.settings.smoothingRadius = r;
    dom.setSmoothRadius.value = r;
    saveSettings(state.settings);
    if (state.rawSession) recomputeFromRawSession({ resetBoundaries: false });
  });

  dom.btnResetDefaults.addEventListener('click', () => {
    state.settings = getDefaultSettings();
    saveSettings(state.settings);
    buildSettingsInputs();
    if (state.rawSession) recomputeFromRawSession({ resetBoundaries: false });
  });
}

function registerServiceWorker() {
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker
        .register('./sw.js')
        .then(() => refreshOfflineModelBadge())
        .catch(() => {});
    });
  }
}

// ---------- Boot ----------
bindEvents();
applyI18n();
registerServiceWorker();
