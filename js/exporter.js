import { TASKS_VISION_VERSION } from './config.js';

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function fmtCell(v, digits = 2, occludedLabel = '睇唔清') {
  if (v === null || v === undefined || !Number.isFinite(v)) return occludedLabel;
  return Number(v).toFixed(digits);
}

function csvEscape(val) {
  const s = String(val ?? '');
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replaceAll('"', '""')}"`;
  }
  return s;
}

export function exportAnalysisJSON({ sessionMeta, evaluation, settings, isManualBoundaries }) {
  if (!evaluation) return;
  const payload = {
    schema: 'ookm-form-check-v1',
    exportedAt: new Date().toISOString(),
    privacyNote: 'Metrics only — source video stays strictly on local device and is never included.',
    engine: {
      mediapipeTasksVisionVersion: TASKS_VISION_VERSION,
      modelVariant: sessionMeta?.modelVariant || settings.modelVariant,
      analysisFps: sessionMeta?.fps || settings.analysisFps,
      visibilityThreshold: settings.visibilityThreshold,
      smoothingRadiusFrames: settings.smoothingRadius,
    },
    videoMeta: {
      fileName: sessionMeta?.fileName || 'local_video.mp4',
      durationSec: Number((sessionMeta?.durationSec || 0).toFixed(2)),
      resolution: `${sessionMeta?.videoWidth || 0}x${sessionMeta?.videoHeight || 0}`,
      isMirroredSelfie: Boolean(sessionMeta?.isMirrored),
    },
    exercise: evaluation.exerciseId,
    trainingIntent: evaluation.intent,
    manualRepBoundariesEdited: Boolean(isManualBoundaries),
    activeThresholds: settings[evaluation.exerciseId],
    summary: {
      totalReps: evaluation.reps.length,
      setRuleScore: evaluation.setScore,
      occludedMetricCells: evaluation.occludedCount,
      ...evaluation.summaryStats,
    },
    cues: evaluation.cues,
    reps: evaluation.reps,
  };

  const baseName = (sessionMeta?.fileName || 'form-check').replace(/\.[^.]+$/, '');
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  triggerDownload(blob, `ookm-${evaluation.exerciseId}-${baseName}.json`);
}

export function exportAnalysisCSV({ sessionMeta, evaluation, lang = 'zh-Hant' }) {
  if (!evaluation) return;
  const en = lang === 'en';
  const occ = en ? 'Low_Vis' : '睇唔清';
  const rows = [];

  if (evaluation.exerciseId === 'hip_hinge') {
    rows.push(
      en
        ? [
            'Rep',
            'Start_s',
            'Bottom_s',
            'End_s',
            'Bottom_Hip_deg',
            'Top_Hip_deg',
            'Bottom_Knee_deg',
            'Knee_Delta_deg',
            'Max_Trunk_Tilt_deg',
            'Hip_Back_Shift_pctTorso',
            'Hip_Path_Sway_SD_pctTorso',
            'Eccentric_s',
            'Bottom_Pause_s',
            'Concentric_s',
            'Rule_Score',
          ]
        : [
            'Rep',
            '起點_s',
            '落底_s',
            '終點_s',
            '落底髖角_度',
            '頂端髖角_度',
            '落底膝角_度',
            '膝角逐Rep變化_度',
            '最大軀幹傾角_度',
            '髖後移幅度_%軀幹長',
            '髖中點軌跡浮動SD_%軀幹長',
            '離心時間_s',
            '底部停留_s',
            '向心時間_s',
            '規則評分',
          ]
    );
    for (const r of evaluation.reps) {
      rows.push([
        r.repNumber,
        r.startSec.toFixed(2),
        r.turnSec.toFixed(2),
        r.endSec.toFixed(2),
        fmtCell(r.hipBottomDeg, 1, occ),
        fmtCell(r.hipTopDeg, 1, occ),
        fmtCell(r.kneeBottomDeg, 1, occ),
        r.repNumber === 1 ? '—' : fmtCell(r.kneeDeltaDeg, 1, occ),
        fmtCell(r.trunkMaxDeg, 1, occ),
        fmtCell(r.hipShiftPct, 1, occ),
        fmtCell(r.hipSwaySdPct, 2, occ),
        r.eccSec.toFixed(2),
        r.pauseSec.toFixed(2),
        r.conSec.toFixed(2),
        r.score,
      ]);
    }
  } else if (evaluation.exerciseId === 'row') {
    rows.push(
      en
        ? [
            'Rep',
            'Start_s',
            'Peak_s',
            'End_s',
            'Left_UpperTrap_Proxy_pct',
            'Right_UpperTrap_Proxy_pct',
            'LR_Trap_Diff_pct',
            'Left_EarShoulder_Dist_pct',
            'Right_EarShoulder_Dist_pct',
            'Left_Retraction_Proxy_pct',
            'Right_Retraction_Proxy_pct',
            'Trunk_Sway_SD_pct',
            'Concentric_s',
            'Peak_Hold_s',
            'Eccentric_s',
            'Rule_Score',
          ]
        : [
            'Rep',
            '起點_s',
            '頂峰_s',
            '終點_s',
            '左L_上斜方代償代理_%',
            '右R_上斜方代償代理_%',
            '左右肩高代償差_L減R_%',
            '左L_耳至肩距離_%',
            '右R_耳至肩距離_%',
            '左L_肩胛後收代理_%',
            '右R_肩胛後收代理_%',
            '軀幹搖晃SD_%',
            '向心時間_s',
            '頂峰停留_s',
            '離心時間_s',
            '規則評分',
          ]
    );
    for (const r of evaluation.reps) {
      rows.push([
        r.repNumber,
        r.startSec.toFixed(2),
        r.turnSec.toFixed(2),
        r.endSec.toFixed(2),
        fmtCell(r.trapProxyLPct, 1, occ),
        fmtCell(r.trapProxyRPct, 1, occ),
        fmtCell(r.trapDiffLRPct, 1, occ),
        fmtCell(r.earShDistLPct, 1, occ),
        fmtCell(r.earShDistRPct, 1, occ),
        fmtCell(r.retractProxyLPct, 1, occ),
        fmtCell(r.retractProxyRPct, 1, occ),
        fmtCell(r.trunkSwayPct, 2, occ),
        r.conSec.toFixed(2),
        r.peakPauseSec.toFixed(2),
        r.eccSec.toFixed(2),
        r.score,
      ]);
    }
  } else {
    rows.push(
      en
        ? [
            'Rep',
            'Start_s',
            'Bottom_s',
            'End_s',
            'Bottom_Elbow_deg',
            'Top_Elbow_deg',
            'Elbow_ROM_deg',
            'Elbow_Flare_deg',
            'LR_Elbow_Height_Diff_pct',
            'Bottom_Pause_s',
            'Eccentric_s',
            'Concentric_s',
            'Rule_Score',
          ]
        : [
            'Rep',
            '起點_s',
            '落底_s',
            '終點_s',
            '落底肘角_度',
            '頂端肘角_度',
            '肘角總幅度_度',
            '雙肘外張角_度',
            '左右肘高度差_L減R_%',
            '底部停留_s',
            '離心時間_s',
            '向心時間_s',
            '規則評分',
          ]
    );
    for (const r of evaluation.reps) {
      rows.push([
        r.repNumber,
        r.startSec.toFixed(2),
        r.turnSec.toFixed(2),
        r.endSec.toFixed(2),
        fmtCell(r.bottomElbowDeg, 1, occ),
        fmtCell(r.topElbowDeg, 1, occ),
        fmtCell(r.romElbowDeg, 1, occ),
        fmtCell(r.elbowFlareDeg, 1, occ),
        fmtCell(r.elbowHeightDiffLRPct, 1, occ),
        r.bottomPauseSec.toFixed(2),
        r.eccSec.toFixed(2),
        r.conSec.toFixed(2),
        r.score,
      ]);
    }
  }

  const csvBody = '\uFEFF' + rows.map((row) => row.map(csvEscape).join(',')).join('\r\n');
  const baseName = (sessionMeta?.fileName || 'form-check').replace(/\.[^.]+$/, '');
  const blob = new Blob([csvBody], { type: 'text/csv;charset=utf-8' });
  triggerDownload(blob, `ookm-${evaluation.exerciseId}-${baseName}.csv`);
}
