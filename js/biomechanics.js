import { LM, EXERCISES } from './config.js';

// ---------- Math & Geometry Helpers ----------

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function median(arr) {
  const valid = arr.filter((v) => Number.isFinite(v)).slice().sort((a, b) => a - b);
  if (valid.length === 0) return null;
  const mid = Math.floor(valid.length / 2);
  return valid.length % 2 === 1 ? valid[mid] : 0.5 * (valid[mid - 1] + valid[mid]);
}

export function quantile(arr, q) {
  const valid = arr.filter((v) => Number.isFinite(v)).slice().sort((a, b) => a - b);
  if (valid.length === 0) return null;
  const pos = clamp(q, 0, 1) * (valid.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return valid[lo];
  return valid[lo] + (pos - lo) * (valid[hi] - valid[lo]);
}

export function mean(arr) {
  const valid = arr.filter((v) => Number.isFinite(v));
  if (valid.length === 0) return null;
  return valid.reduce((s, v) => s + v, 0) / valid.length;
}

export function stdDev(arr) {
  const valid = arr.filter((v) => Number.isFinite(v));
  if (valid.length < 2) return 0;
  const m = mean(valid);
  const variance = valid.reduce((s, v) => s + (v - m) * (v - m), 0) / valid.length;
  return Math.sqrt(variance);
}

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Included angle ABC (in degrees, [0, 180]) in isotropic pixel coordinates.
 */
export function angle3PtDeg(a, b, c) {
  const ux = a.x - b.x;
  const uy = a.y - b.y;
  const vx = c.x - b.x;
  const vy = c.y - b.y;
  const nu = Math.hypot(ux, uy);
  const nv = Math.hypot(vx, vy);
  if (nu < 1e-6 || nv < 1e-6) return null;
  const cos = clamp((ux * vx + uy * vy) / (nu * nv), -1, 1);
  return (Math.acos(cos) * 180) / Math.PI;
}

/**
 * Angle (in degrees, [0, 180]) between vector (from -> to) and straight upward vertical (0, -1).
 */
function angleFromUpVerticalDeg(fromPt, toPt) {
  const dx = toPt.x - fromPt.x;
  const dy = toPt.y - fromPt.y; // y points downward
  const n = Math.hypot(dx, dy);
  if (n < 1e-6) return null;
  // dot with (0, -1) is -dy
  const cos = clamp(-dy / n, -1, 1);
  return (Math.acos(cos) * 180) / Math.PI;
}

function toPx(lms, idx, W, H) {
  const p = lms[idx];
  return {
    x: p.x * W,
    y: p.y * H,
    z: p.z ?? 0,
    vis: p.visibility ?? 0,
  };
}

function avgVis(frames, iStart, iEnd, lmIndices) {
  let sum = 0;
  let count = 0;
  for (let i = iStart; i <= iEnd; i++) {
    const lms = frames[i]?.landmarks;
    if (!lms) continue;
    let frameMin = 1;
    for (const idx of lmIndices) {
      frameMin = Math.min(frameMin, lms[idx]?.visibility ?? 0);
    }
    sum += frameMin;
    count += 1;
  }
  return count > 0 ? sum / count : 0;
}

function pointWindowVisOk(frames, centerIdx, halfWin, lmIndices, visTh) {
  const i0 = Math.max(0, centerIdx - halfWin);
  const i1 = Math.min(frames.length - 1, centerIdx + halfWin);
  return avgVis(frames, i0, i1, lmIndices) >= visTh;
}

// Fill short gaps (<= maxGap frames) in a 1D signal strictly for state-machine segmentation continuity
function interpolateShortGaps(series, maxGap = 8) {
  const out = series.slice();
  const n = out.length;
  let i = 0;
  while (i < n) {
    if (Number.isFinite(out[i])) {
      i++;
      continue;
    }
    const gapStart = i;
    while (i < n && !Number.isFinite(out[i])) i++;
    const gapEnd = i - 1;
    const gapLen = gapEnd - gapStart + 1;
    const leftVal = gapStart > 0 ? out[gapStart - 1] : null;
    const rightVal = i < n ? out[i] : null;
    if (gapLen <= maxGap && Number.isFinite(leftVal) && Number.isFinite(rightVal)) {
      for (let k = 0; k < gapLen; k++) {
        const alpha = (k + 1) / (gapLen + 1);
        out[gapStart + k] = leftVal + alpha * (rightVal - leftVal);
      }
    } else if (Number.isFinite(leftVal) && gapLen <= 3) {
      for (let k = 0; k < gapLen; k++) out[gapStart + k] = leftVal;
    } else if (Number.isFinite(rightVal) && gapLen <= 3) {
      for (let k = 0; k < gapLen; k++) out[gapStart + k] = rightVal;
    }
  }
  return out;
}

function smooth1D(series, radius = 2) {
  const n = series.length;
  const out = new Array(n).fill(null);
  for (let i = 0; i < n; i++) {
    let sw = 0;
    let sv = 0;
    for (let k = -radius; k <= radius; k++) {
      const j = i + k;
      if (j < 0 || j >= n || !Number.isFinite(series[j])) continue;
      const w = radius + 1 - Math.abs(k);
      sw += w;
      sv += w * series[j];
    }
    out[i] = sw > 0 ? sv / sw : series[i];
  }
  return out;
}

// ---------- Frame-Level Biomechanical Feature Extraction ----------

export function computeClipFrameFeatures(frames, exerciseId, W, H) {
  if (exerciseId === 'hip_hinge') {
    return computeHipHingeFrameFeatures(frames, W, H);
  }
  if (exerciseId === 'row') {
    return computeRowFrameFeatures(frames, W, H);
  }
  return computeTricepsFrameFeatures(frames, W, H);
}

/**
 * 1) HIP HINGE / RDL (Side View)
 */
function computeHipHingeFrameFeatures(frames, W, H) {
  // Detect near-camera limb (Left vs Right) by median visibility across clip
  const leftVisList = [];
  const rightVisList = [];
  for (const f of frames) {
    if (!f.landmarks) continue;
    const l = f.landmarks;
    leftVisList.push(
      (l[LM.LEFT_SHOULDER].visibility +
        l[LM.LEFT_HIP].visibility +
        l[LM.LEFT_KNEE].visibility +
        l[LM.LEFT_ANKLE].visibility) /
        4
    );
    rightVisList.push(
      (l[LM.RIGHT_SHOULDER].visibility +
        l[LM.RIGHT_HIP].visibility +
        l[LM.RIGHT_KNEE].visibility +
        l[LM.RIGHT_ANKLE].visibility) /
        4
    );
  }
  const medL = median(leftVisList) ?? 0;
  const medR = median(rightVisList) ?? 0;
  const trackedSide = medL >= medR ? 'L' : 'R';

  const IDX =
    trackedSide === 'L'
      ? {
          SH: LM.LEFT_SHOULDER,
          HIP: LM.LEFT_HIP,
          KNEE: LM.LEFT_KNEE,
          ANKLE: LM.LEFT_ANKLE,
        }
      : {
          SH: LM.RIGHT_SHOULDER,
          HIP: LM.RIGHT_HIP,
          KNEE: LM.RIGHT_KNEE,
          ANKLE: LM.RIGHT_ANKLE,
        };

  // Compute reference torso length (in isotropic pixels)
  const torsoLengths = [];
  const hingeLeanSigns = [];
  const perFrame = frames.map((f) => {
    if (!f.landmarks) return null;
    const sh = toPx(f.landmarks, IDX.SH, W, H);
    const hip = toPx(f.landmarks, IDX.HIP, W, H);
    const knee = toPx(f.landmarks, IDX.KNEE, W, H);
    const ankle = toPx(f.landmarks, IDX.ANKLE, W, H);

    const lHip = toPx(f.landmarks, LM.LEFT_HIP, W, H);
    const rHip = toPx(f.landmarks, LM.RIGHT_HIP, W, H);
    const wL = Math.max(0.05, lHip.vis);
    const wR = Math.max(0.05, rHip.vis);
    const hipMid = {
      x: (lHip.x * wL + rHip.x * wR) / (wL + wR),
      y: (lHip.y * wL + rHip.y * wR) / (wL + wR),
      vis: Math.max(lHip.vis, rHip.vis),
    };

    const torsoLen = dist2D(sh, hip);
    if (sh.vis > 0.45 && hip.vis > 0.45 && torsoLen > 15) {
      torsoLengths.push(torsoLen);
    }

    const hipAngle = angle3PtDeg(sh, hip, knee);
    const kneeAngle = angle3PtDeg(hip, knee, ankle);
    const trunkTilt = angleFromUpVerticalDeg(hip, sh);

    if (trunkTilt !== null && trunkTilt > 22 && sh.vis > 0.4 && hip.vis > 0.4) {
      hingeLeanSigns.push(sh.x - hip.x);
    }

    return {
      sh,
      hip,
      knee,
      ankle,
      hipMid,
      hipAngle,
      kneeAngle,
      trunkTilt,
    };
  });

  const torsoRefPx = median(torsoLengths) || 0.28 * H;
  // Anterior horizontal direction (+1 if facing screen-right, -1 if facing screen-left)
  const medLeanDx = median(hingeLeanSigns) ?? 1;
  const anteriorSign = medLeanDx >= 0 ? 1 : -1;

  // Primary continuous signal: Hip angle (degrees, ~175 standing, ~85 bottom)
  // Fallback to (180 - trunkTilt) if knee drops below 0.30 visibility
  const rawSignal = perFrame.map((pf) => {
    if (!pf) return null;
    if (pf.knee.vis >= 0.3 && Number.isFinite(pf.hipAngle)) {
      return pf.hipAngle;
    }
    if (Number.isFinite(pf.trunkTilt)) {
      return 180 - pf.trunkTilt;
    }
    return null;
  });

  const signal = smooth1D(interpolateShortGaps(rawSignal, 8), 2);

  return {
    exerciseId: 'hip_hinge',
    trackedSide,
    landmarkIndices: IDX,
    refScalePx: torsoRefPx,
    anteriorSign,
    perFrame,
    primarySignal: signal,
    signalLabelZh: '主訊號：髖角 (°)',
    signalLabelEn: 'Primary Signal: Hip Angle (°)',
    signalUnit: '°',
  };
}

/**
 * 2) CHEST-SUPPORTED ROW (Posterior / Back View)
 */
function computeRowFrameFeatures(frames, W, H) {
  const shWidths = [];
  const prelim = frames.map((f) => {
    if (!f.landmarks) return null;
    const lEar = toPx(f.landmarks, LM.LEFT_EAR, W, H);
    const rEar = toPx(f.landmarks, LM.RIGHT_EAR, W, H);
    const lSh = toPx(f.landmarks, LM.LEFT_SHOULDER, W, H);
    const rSh = toPx(f.landmarks, LM.RIGHT_SHOULDER, W, H);
    const lEl = toPx(f.landmarks, LM.LEFT_ELBOW, W, H);
    const rEl = toPx(f.landmarks, LM.RIGHT_ELBOW, W, H);
    const lWr = toPx(f.landmarks, LM.LEFT_WRIST, W, H);
    const rWr = toPx(f.landmarks, LM.RIGHT_WRIST, W, H);
    const lHip = toPx(f.landmarks, LM.LEFT_HIP, W, H);
    const rHip = toPx(f.landmarks, LM.RIGHT_HIP, W, H);
    const nose = toPx(f.landmarks, LM.NOSE, W, H);

    const shW = dist2D(lSh, rSh);
    if (lSh.vis > 0.45 && rSh.vis > 0.45 && shW > 15) {
      shWidths.push(shW);
    }

    const elbowAngleL = lWr.vis >= 0.35 ? angle3PtDeg(lSh, lEl, lWr) : null;
    const elbowAngleR = rWr.vis >= 0.35 ? angle3PtDeg(rSh, rEl, rWr) : null;

    return {
      lEar,
      rEar,
      lSh,
      rSh,
      lEl,
      rEl,
      lWr,
      rWr,
      lHip,
      rHip,
      nose,
      elbowAngleL,
      elbowAngleR,
    };
  });

  // Single clip-wide constant normalization denominator (pixels) -> zero Left vs Right denominator bias!
  const shRefPx = median(shWidths) || 0.26 * W;

  const earDistLSeries = [];
  const earDistRSeries = [];

  const perFrame = prelim.map((p) => {
    if (!p) return null;
    // Normalized ear-to-shoulder distance (% of clip median shoulder width)
    const earShLPct = (dist2D(p.lEar, p.lSh) / shRefPx) * 100;
    const earShRPct = (dist2D(p.rEar, p.rSh) / shRefPx) * 100;

    if (p.lEar.vis >= 0.38 && p.lSh.vis >= 0.45) earDistLSeries.push(earShLPct);
    if (p.rEar.vis >= 0.38 && p.rSh.vis >= 0.45) earDistRSeries.push(earShRPct);

    // Direct vertical shoulder height diff (L - R, % shoulder width; positive = Left shoulder physically higher on screen)
    const shHeightDiffLRPct = ((p.rSh.y - p.lSh.y) / shRefPx) * 100;

    // Relative elbow vectors normalized by shRefPx (% shoulder width)
    const relElL = {
      x: ((p.lEl.x - p.lSh.x) / shRefPx) * 100,
      y: ((p.lEl.y - p.lSh.y) / shRefPx) * 100,
    };
    const relElR = {
      x: ((p.rEl.x - p.rSh.x) / shRefPx) * 100,
      y: ((p.rEl.y - p.rSh.y) / shRefPx) * 100,
    };

    // Trunk centerline reference for trunk sway (use hips+head/shoulders midline)
    const midSh = { x: 0.5 * (p.lSh.x + p.rSh.x), y: 0.5 * (p.lSh.y + p.rSh.y) };
    const hasHips = p.lHip.vis >= 0.4 && p.rHip.vis >= 0.4;
    const midHip = hasHips
      ? { x: 0.5 * (p.lHip.x + p.rHip.x), y: 0.5 * (p.lHip.y + p.rHip.y) }
      : null;
    const headRef =
      p.lEar.vis >= 0.35 && p.rEar.vis >= 0.35
        ? { x: 0.5 * (p.lEar.x + p.rEar.x), y: 0.5 * (p.lEar.y + p.rEar.y) }
        : p.nose;

    return {
      ...p,
      earShLPct,
      earShRPct,
      shHeightDiffLRPct,
      relElL,
      relElR,
      midSh,
      midHip,
      headRef,
    };
  });

  // Symmetric relaxed stretched ear-to-shoulder baseline constant across both sides
  const q80L = quantile(earDistLSeries, 0.80);
  const q80R = quantile(earDistRSeries, 0.80);
  const earRefBasePct =
    Number.isFinite(q80L) && Number.isFinite(q80R)
      ? Math.max(q80L, q80R)
      : q80L ?? q80R ?? 55;

  // Build universal 1D pull excursion signal s_row(t) (% shoulder width, higher = more pulled/retracted)
  // Works even when wrists are completely occluded behind the chest pad!
  const validIdx = [];
  const feat4 = [];
  for (let i = 0; i < perFrame.length; i++) {
    const pf = perFrame[i];
    if (!pf || pf.lSh.vis < 0.35 || pf.rSh.vis < 0.35 || pf.lEl.vis < 0.3 || pf.rEl.vis < 0.3) {
      continue;
    }
    validIdx.push(i);
    // Symmetric pull coordinates: (-relElL.x = left abduction, -relElL.y = left cranial lift, +relElR.x = right abduction, -relElR.y = right cranial lift)
    feat4.push([-pf.relElL.x, -pf.relElL.y, pf.relElR.x, -pf.relElR.y]);
  }

  const rawSignal = new Array(perFrame.length).fill(null);
  if (feat4.length >= 4) {
    // Mean-center 4D relative elbow trajectory and extract 1st principal axis via deterministic power iteration
    const mean4 = [0, 0, 0, 0];
    for (const v of feat4) {
      for (let d = 0; d < 4; d++) mean4[d] += v[d] / feat4.length;
    }
    const centered = feat4.map((v) => v.map((val, d) => val - mean4[d]));

    // Fixed deterministic seed vector pointing toward abduction + elevation
    let axis = [0.5, 0.5, 0.5, 0.5];
    for (let iter = 0; iter < 18; iter++) {
      const next = [0, 0, 0, 0];
      for (const row of centered) {
        const dot = row[0] * axis[0] + row[1] * axis[1] + row[2] * axis[2] + row[3] * axis[3];
        for (let d = 0; d < 4; d++) next[d] += dot * row[d];
      }
      const norm = Math.hypot(...next);
      if (norm < 1e-6) break;
      axis = next.map((x) => x / norm);
    }

    const proj = centered.map(
      (row) => row[0] * axis[0] + row[1] * axis[1] + row[2] * axis[2] + row[3] * axis[3]
    );

    // Determine exact sign so Peak Pull is ALWAYS positive (+) and Stretched Bottom is baseline (0):
    // Priority 1: correlate with elbow flexion (180 - avgElbowAngle) when wrists are visible
    let corrFlex = 0;
    let flexCount = 0;
    const flexVals = [];
    const projForFlex = [];
    for (let k = 0; k < validIdx.length; k++) {
      const pf = perFrame[validIdx[k]];
      const angles = [pf.elbowAngleL, pf.elbowAngleR].filter((a) => Number.isFinite(a));
      if (angles.length > 0) {
        flexVals.push(180 - mean(angles));
        projForFlex.push(proj[k]);
        flexCount++;
      }
    }
    if (flexCount >= Math.max(8, 0.25 * validIdx.length) && stdDev(flexVals) > 6) {
      const mf = mean(flexVals);
      const mp = mean(projForFlex);
      for (let k = 0; k < flexVals.length; k++) {
        corrFlex += (flexVals[k] - mf) * (projForFlex[k] - mp);
      }
    }

    let flipSign = 1;
    if (Math.abs(corrFlex) > 10) {
      flipSign = corrFlex >= 0 ? 1 : -1;
    } else {
      // Priority 2: start/end rest frames of a row set sit at stretched bottom (arms extended into machine),
      // so excursions move away from the resting start/end + lower-dwell baseline!
      const edgeCount = Math.max(2, Math.floor(proj.length * 0.10));
      const edgeSamples = [...proj.slice(0, edgeCount), ...proj.slice(proj.length - edgeCount)];
      const edgeMed = median(edgeSamples) ?? 0;
      const midMed = median(proj) ?? 0;
      const q90 = quantile(proj, 0.90) ?? 0;
      const q10 = quantile(proj, 0.10) ?? 0;
      // Check if edge rest sits closer to q10 or q90
      if (Math.abs(edgeMed - q90) < Math.abs(edgeMed - q10) - 1.5) {
        flipSign = -1;
      } else if (Math.abs(edgeMed - midMed) < 1.0) {
        // Fallback: align positively with abduction + cranial lift [1, 0.7, 1, 0.7]
        const dotUpOut = axis[0] + 0.7 * axis[1] + axis[2] + 0.7 * axis[3];
        flipSign = dotUpOut >= 0 ? 1 : -1;
      }
    }

    const orientedProj = proj.map((v) => v * flipSign);
    const baseFloor = quantile(orientedProj, 0.08) ?? 0;
    for (let k = 0; k < validIdx.length; k++) {
      rawSignal[validIdx[k]] = Math.max(0, orientedProj[k] - baseFloor);
    }
  }

  const signal = smooth1D(interpolateShortGaps(rawSignal, 8), 2);

  return {
    exerciseId: 'row',
    trackedSide: 'LR',
    refScalePx: shRefPx,
    earRefBasePct,
    perFrame,
    primarySignal: signal,
    signalLabelZh: '主訊號：雙側向心後拉行程代理 (%)',
    signalLabelEn: 'Primary Signal: Bilateral Row Pull Excursion (%)',
    signalUnit: '%',
  };
}

/**
 * 3) SEATED OVERHEAD TRICEPS EXTENSION MACHINE (Anterior / Front View)
 */
function computeTricepsFrameFeatures(frames, W, H) {
  const shWidths = [];
  const upperArmL = [];
  const upperArmR = [];
  const foreArm2DL = [];
  const foreArm2DR = [];

  const prelim = frames.map((f) => {
    if (!f.landmarks) return null;
    const lSh = toPx(f.landmarks, LM.LEFT_SHOULDER, W, H);
    const rSh = toPx(f.landmarks, LM.RIGHT_SHOULDER, W, H);
    const lEl = toPx(f.landmarks, LM.LEFT_ELBOW, W, H);
    const rEl = toPx(f.landmarks, LM.RIGHT_ELBOW, W, H);
    const lWr = toPx(f.landmarks, LM.LEFT_WRIST, W, H);
    const rWr = toPx(f.landmarks, LM.RIGHT_WRIST, W, H);

    if (lSh.vis > 0.45 && rSh.vis > 0.45) {
      const sw = dist2D(lSh, rSh);
      if (sw > 15) shWidths.push(sw);
    }

    // Check if elbows are raised into overhead working posture (exclude machine entry/exit with arms down in lap)
    const lLen = dist2D(lSh, lEl);
    const rLen = dist2D(rSh, rEl);
    const isOverheadL = lEl.y <= lSh.y + 0.25 * Math.max(20, lLen);
    const isOverheadR = rEl.y <= rSh.y + 0.25 * Math.max(20, rLen);

    if (lSh.vis > 0.45 && lEl.vis > 0.45 && isOverheadL && lLen > 12) {
      upperArmL.push(lLen);
      if (lWr.vis > 0.45) foreArm2DL.push(dist2D(lEl, lWr));
    }
    if (rSh.vis > 0.45 && rEl.vis > 0.45 && isOverheadR && rLen > 12) {
      upperArmR.push(rLen);
      if (rWr.vis > 0.45) foreArm2DR.push(dist2D(rEl, rWr));
    }

    return { lSh, rSh, lEl, rEl, lWr, rWr, isOverheadL, isOverheadR };
  });

  const shRefPx = median(shWidths) || 0.24 * W;
  const refUpperLPx = median(upperArmL) || 0.85 * shRefPx;
  const refUpperRPx = median(upperArmR) || 0.85 * shRefPx;

  // Anatomical forearm reference length for axial foreshortening reconstruction
  const refForeLPx = Math.max(
    quantile(foreArm2DL, 0.96) || 0,
    0.88 * refUpperLPx
  );
  const refForeRPx = Math.max(
    quantile(foreArm2DR, 0.96) || 0,
    0.88 * refUpperRPx
  );

  function reconstructOverheadElbowDeg(sh, el, wr, refForePx) {
    const ux = el.x - sh.x;
    const uy = el.y - sh.y;
    const uLen = Math.hypot(ux, uy);
    if (uLen < 1e-5) return null;
    const wx = wr.x - el.x;
    const wy = wr.y - el.y;
    // Axial projection of forearm onto upper-arm extension vector (S -> E)
    const pParallel = (wx * ux + wy * uy) / uLen;
    const cosVal = clamp(pParallel / Math.max(10, refForePx), -0.985, 0.992);
    return 180 - (Math.acos(cosVal) * 180) / Math.PI;
  }

  const perFrame = prelim.map((p) => {
    if (!p) return null;
    const isOverhead = p.isOverheadL || p.isOverheadR;
    const elbowDegL = p.isOverheadL
      ? reconstructOverheadElbowDeg(p.lSh, p.lEl, p.lWr, refForeLPx)
      : null;
    const elbowDegR = p.isOverheadR
      ? reconstructOverheadElbowDeg(p.rSh, p.rEl, p.rWr, refForeRPx)
      : null;

    // Outward flare angle away from upward vertical (0, -1)
    const flareL = p.isOverheadL ? angleFromUpVerticalDeg(p.lSh, p.lEl) : null;
    const flareR = p.isOverheadR ? angleFromUpVerticalDeg(p.rSh, p.rEl) : null;

    // Left - Right elbow height difference (% shoulder width; positive = Left elbow higher)
    const elbowHeightDiffLRPct = ((p.rEl.y - p.lEl.y) / shRefPx) * 100;

    return {
      ...p,
      isOverhead,
      elbowDegL,
      elbowDegR,
      flareL,
      flareR,
      elbowHeightDiffLRPct,
    };
  });

  // Visibility-weighted bilateral primary elbow angle signal (only during overhead posture)
  const rawSignal = perFrame.map((pf) => {
    if (!pf || !pf.isOverhead) return null;
    const wL = pf.isOverheadL && Number.isFinite(pf.elbowDegL) ? Math.max(0.05, pf.lWr.vis * pf.lEl.vis) : 0;
    const wR = pf.isOverheadR && Number.isFinite(pf.elbowDegR) ? Math.max(0.05, pf.rWr.vis * pf.rEl.vis) : 0;
    if (wL + wR < 0.08) return null;
    return ((pf.elbowDegL ?? 0) * wL + (pf.elbowDegR ?? 0) * wR) / (wL + wR);
  });

  const signal = smooth1D(interpolateShortGaps(rawSignal, 8), 2);

  return {
    exerciseId: 'triceps',
    trackedSide: 'LR',
    refScalePx: shRefPx,
    perFrame,
    primarySignal: signal,
    signalLabelZh: '主訊號：肘關節伸展角 (°)',
    signalLabelEn: 'Primary Signal: Elbow Extension Angle (°)',
    signalUnit: '°',
  };
}

// ---------- Topological Prominence Rep Segmentation State Machine ----------

/**
 * Finds alternating turning points (peaks & troughs) separated by >= minProminence.
 * Immune to bottom pauses, micro-bounces, and grip adjustments (< minProminence),
 * while accurately capturing late-set lengthened partials (which drop to bottom and press >= minProminence).
 */
function findAlternatingExtrema(signal, minProminence) {
  const extrema = []; // { index, val, type: 'max' | 'min' }
  let candMaxIdx = -1;
  let candMaxVal = -Infinity;
  let candMinIdx = -1;
  let candMinVal = Infinity;
  let mode = null; // 'find_min' (after confirming a max) | 'find_max' (after confirming a min)

  for (let i = 0; i < signal.length; i++) {
    const v = signal[i];
    if (!Number.isFinite(v)) continue;

    if (mode === null) {
      if (v > candMaxVal) {
        candMaxVal = v;
        candMaxIdx = i;
      }
      if (v < candMinVal) {
        candMinVal = v;
        candMinIdx = i;
      }
      if (candMaxVal - v >= minProminence && candMaxIdx < i) {
        extrema.push({ index: candMaxIdx, val: candMaxVal, type: 'max' });
        candMinVal = v;
        candMinIdx = i;
        mode = 'find_min';
      } else if (v - candMinVal >= minProminence && candMinIdx < i) {
        extrema.push({ index: candMinIdx, val: candMinVal, type: 'min' });
        candMaxVal = v;
        candMaxIdx = i;
        mode = 'find_max';
      }
    } else if (mode === 'find_min') {
      if (v < candMinVal) {
        candMinVal = v;
        candMinIdx = i;
      } else if (v - candMinVal >= minProminence) {
        extrema.push({ index: candMinIdx, val: candMinVal, type: 'min' });
        candMaxVal = v;
        candMaxIdx = i;
        mode = 'find_max';
      }
    } else if (mode === 'find_max') {
      if (v > candMaxVal) {
        candMaxVal = v;
        candMaxIdx = i;
      } else if (candMaxVal - v >= minProminence) {
        extrema.push({ index: candMaxIdx, val: candMaxVal, type: 'max' });
        candMinVal = v;
        candMinIdx = i;
        mode = 'find_min';
      }
    }
  }

  // Append final trailing extremum if it completes the final phase significantly
  if (mode === 'find_min' && candMinIdx >= 0 && extrema.length > 0) {
    const last = extrema[extrema.length - 1];
    if (last.type === 'max' && last.val - candMinVal >= minProminence * 0.85) {
      extrema.push({ index: candMinIdx, val: candMinVal, type: 'min' });
    }
  } else if (mode === 'find_max' && candMaxIdx >= 0 && extrema.length > 0) {
    const last = extrema[extrema.length - 1];
    if (last.type === 'min' && candMaxVal - last.val >= minProminence * 0.85) {
      extrema.push({ index: candMaxIdx, val: candMaxVal, type: 'max' });
    }
  }

  return extrema;
}

/**
 * Trims idle standing/setup plateau before rep start and after rep end
 * so standing still for 4s before Rep 1 isn't counted as a 4s eccentric.
 */
function trimPlateauStart(signal, iPeak, iTurn) {
  const vPeak = signal[iPeak];
  const vTurn = signal[iTurn];
  if (!Number.isFinite(vPeak) || !Number.isFinite(vTurn)) return iPeak;
  const amp = Math.abs(vPeak - vTurn);
  // Move forward from iPeak while signal is still within 8% of vPeak (quiet setup plateau)
  const leaveThreshold = 0.08 * amp;
  let start = iPeak;
  for (let i = iPeak; i < iTurn; i++) {
    if (!Number.isFinite(signal[i])) continue;
    if (Math.abs(signal[i] - vPeak) <= leaveThreshold) {
      start = i;
    } else {
      break;
    }
  }
  return start;
}

function trimPlateauEnd(signal, iTurn, iEndPeak) {
  const vEnd = signal[iEndPeak];
  const vTurn = signal[iTurn];
  if (!Number.isFinite(vEnd) || !Number.isFinite(vTurn)) return iEndPeak;
  const amp = Math.abs(vEnd - vTurn);
  const arriveThreshold = 0.08 * amp;
  let end = iEndPeak;
  for (let i = iEndPeak; i > iTurn; i--) {
    if (!Number.isFinite(signal[i])) continue;
    if (Math.abs(signal[i] - vEnd) <= arriveThreshold) {
      end = i;
    } else {
      break;
    }
  }
  return end;
}

export function autoSegmentReps(frames, clipFeatures) {
  const { exerciseId, primarySignal: sig } = clipFeatures;
  const polarity = EXERCISES[exerciseId].repPolarity; // 'top_down_top' | 'bottom_up_bottom'

  const q92 = quantile(sig, 0.92);
  const q08 = quantile(sig, 0.08);
  if (!Number.isFinite(q92) || !Number.isFinite(q08)) return [];
  const workingSpan = Math.max(0, q92 - q08);

  let minProm = 20;
  if (exerciseId === 'hip_hinge') {
    if (workingSpan < 18) return [];
    minProm = Math.max(20, 0.30 * workingSpan);
  } else if (exerciseId === 'triceps') {
    if (workingSpan < 20) return [];
    // Allows late-set lengthened partials (~35-55 deg excursion) while rejecting <22 deg bottom pauses
    minProm = Math.max(22, 0.25 * workingSpan);
  } else {
    // row (% shoulder width)
    if (workingSpan < 7.0) return [];
    minProm = Math.max(6.5, 0.28 * workingSpan);
  }

  // Split signal into contiguous active segments (important for triceps overhead gating!)
  const segments = [];
  let segStart = null;
  for (let i = 0; i < sig.length; i++) {
    if (Number.isFinite(sig[i])) {
      if (segStart === null) segStart = i;
    } else if (segStart !== null) {
      if (i - segStart >= 6) segments.push([segStart, i - 1]);
      segStart = null;
    }
  }
  if (segStart !== null && sig.length - segStart >= 6) {
    segments.push([segStart, sig.length - 1]);
  }

  const rawReps = [];

  for (const [s0, s1] of segments) {
    const subSig = sig.slice(s0, s1 + 1);
    const localExtrema = findAlternatingExtrema(subSig, minProm).map((e) => ({
      index: e.index + s0,
      val: e.val,
      type: e.type,
    }));

    // Ensure leading & trailing anchor points of the active segment can serve as start/end boundary
    if (localExtrema.length > 0) {
      const first = localExtrema[0];
      if (polarity === 'top_down_top' && first.type === 'min' && first.index > s0 + 1) {
        // Find max before first min inside [s0..first.index]
        let bestIdx = s0;
        let bestVal = -Infinity;
        for (let k = s0; k < first.index; k++) {
          if (Number.isFinite(sig[k]) && sig[k] > bestVal) {
            bestVal = sig[k];
            bestIdx = k;
          }
        }
        if (bestVal - first.val >= minProm * 0.75) {
          localExtrema.unshift({ index: bestIdx, val: bestVal, type: 'max' });
        }
      } else if (polarity === 'bottom_up_bottom' && first.type === 'max' && first.index > s0 + 1) {
        let bestIdx = s0;
        let bestVal = Infinity;
        for (let k = s0; k < first.index; k++) {
          if (Number.isFinite(sig[k]) && sig[k] < bestVal) {
            bestVal = sig[k];
            bestIdx = k;
          }
        }
        if (first.val - bestVal >= minProm * 0.75) {
          localExtrema.unshift({ index: bestIdx, val: bestVal, type: 'min' });
        }
      }

      const last = localExtrema[localExtrema.length - 1];
      if (polarity === 'top_down_top' && last.type === 'min' && last.index < s1 - 1) {
        let bestIdx = s1;
        let bestVal = -Infinity;
        for (let k = last.index + 1; k <= s1; k++) {
          if (Number.isFinite(sig[k]) && sig[k] > bestVal) {
            bestVal = sig[k];
            bestIdx = k;
          }
        }
        if (bestVal - last.val >= minProm * 0.70) {
          localExtrema.push({ index: bestIdx, val: bestVal, type: 'max' });
        }
      } else if (polarity === 'bottom_up_bottom' && last.type === 'max' && last.index < s1 - 1) {
        let bestIdx = s1;
        let bestVal = Infinity;
        for (let k = last.index + 1; k <= s1; k++) {
          if (Number.isFinite(sig[k]) && sig[k] < bestVal) {
            bestVal = sig[k];
            bestIdx = k;
          }
        }
        if (last.val - bestVal >= minProm * 0.70) {
          localExtrema.push({ index: bestIdx, val: bestVal, type: 'min' });
        }
      }
    }

    const startType = polarity === 'top_down_top' ? 'max' : 'min';
    const turnType = polarity === 'top_down_top' ? 'min' : 'max';

    for (let k = 0; k + 2 < localExtrema.length; k++) {
      const eStart = localExtrema[k];
      const eTurn = localExtrema[k + 1];
      const eEnd = localExtrema[k + 2];
      if (eStart.type !== startType || eTurn.type !== turnType || eEnd.type !== startType) {
        continue;
      }

      // Trim idle plateau at start (and end if there is a long pause between reps)
      const iStart = trimPlateauStart(sig, eStart.index, eTurn.index);
      const iEnd = trimPlateauEnd(sig, eTurn.index, eEnd.index);
      const iTurn = eTurn.index;

      const tStart = frames[iStart].tSec;
      const tTurn = frames[iTurn].tSec;
      const tEnd = frames[iEnd].tSec;
      const dur = tEnd - tStart;
      const p1 = tTurn - tStart;
      const p2 = tEnd - tTurn;

      // Reject unrealistic micro-jitters (< 0.60s total or < 0.18s single phase)
      if (dur < 0.60 || p1 < 0.18 || p2 < 0.18) continue;

      rawReps.push({
        startFrame: iStart,
        turnFrame: iTurn,
        endFrame: iEnd,
        startSec: Number(tStart.toFixed(2)),
        turnSec: Number(tTurn.toFixed(2)),
        endSec: Number(tEnd.toFixed(2)),
      });
    }
  }

  return rawReps;
}

// Helper to snap manual timestamp edits back to frame indices cleanly
export function normalizeRepBoundaries(boundaries, frames, clipFeatures) {
  if (!frames || frames.length < 3) return [];
  const polarity = EXERCISES[clipFeatures.exerciseId].repPolarity;
  const sig = clipFeatures.primarySignal;

  function secToFrame(sec) {
    let best = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < frames.length; i++) {
      const d = Math.abs(frames[i].tSec - sec);
      if (d < bestDiff) {
        bestDiff = d;
        best = i;
      }
    }
    return best;
  }

  return boundaries
    .map((b) => {
      let iStart = Number.isInteger(b.startFrame) ? b.startFrame : secToFrame(b.startSec);
      let iEnd = Number.isInteger(b.endFrame) ? b.endFrame : secToFrame(b.endSec);
      iStart = clamp(iStart, 0, frames.length - 3);
      iEnd = clamp(iEnd, iStart + 2, frames.length - 1);

      let iTurn = Number.isInteger(b.turnFrame) ? b.turnFrame : secToFrame(b.turnSec);
      if (!Number.isFinite(b.turnSec) && !Number.isInteger(b.turnFrame)) {
        // Auto-locate true extremum inside [iStart+1 .. iEnd-1]
        iTurn = Math.floor((iStart + iEnd) / 2);
        let bestV = polarity === 'top_down_top' ? Infinity : -Infinity;
        for (let k = iStart + 1; k < iEnd; k++) {
          if (!Number.isFinite(sig[k])) continue;
          if (
            (polarity === 'top_down_top' && sig[k] < bestV) ||
            (polarity === 'bottom_up_bottom' && sig[k] > bestV)
          ) {
            bestV = sig[k];
            iTurn = k;
          }
        }
      }
      iTurn = clamp(iTurn, iStart + 1, iEnd - 1);

      return {
        startFrame: iStart,
        turnFrame: iTurn,
        endFrame: iEnd,
        startSec: Number(frames[iStart].tSec.toFixed(2)),
        turnSec: Number(frames[iTurn].tSec.toFixed(2)),
        endSec: Number(frames[iEnd].tSec.toFixed(2)),
      };
    })
    .sort((a, b) => a.startFrame - b.startFrame);
}

// ---------- Per-Rep Metrics & Rule-Based Intent Evaluation ----------

function computeDwellWindow(frames, sig, iStart, iTurn, iEnd, polarity) {
  const vTurn = sig[iTurn];
  const vStart = sig[iStart];
  const vEnd = sig[iEnd];
  if (!Number.isFinite(vTurn)) {
    return { dwellStart: iTurn, dwellEnd: iTurn, dwellSec: 0 };
  }
  const amp = Math.max(
    Math.abs((vStart ?? vTurn) - vTurn),
    Math.abs((vEnd ?? vTurn) - vTurn),
    1
  );
  const band = Math.max(polarity === 'top_down_top' ? 6.5 : 1.8, 0.12 * amp);

  let d0 = iTurn;
  while (d0 > iStart && Number.isFinite(sig[d0 - 1]) && Math.abs(sig[d0 - 1] - vTurn) <= band) {
    d0--;
  }
  let d1 = iTurn;
  while (d1 < iEnd && Number.isFinite(sig[d1 + 1]) && Math.abs(sig[d1 + 1] - vTurn) <= band) {
    d1++;
  }
  const dwellSec = Math.max(0, frames[d1].tSec - frames[d0].tSec);
  return { dwellStart: d0, dwellEnd: d1, dwellSec };
}

export function evaluateWorkoutSet({
  frames,
  clipFeatures,
  repBoundaries,
  intent = 'standard',
  settings,
}) {
  const normBounds = normalizeRepBoundaries(repBoundaries, frames, clipFeatures);
  const { exerciseId } = clipFeatures;

  if (exerciseId === 'hip_hinge') {
    return evaluateHipHingeSet(frames, clipFeatures, normBounds, intent, settings);
  }
  if (exerciseId === 'row') {
    return evaluateRowSet(frames, clipFeatures, normBounds, intent, settings);
  }
  return evaluateTricepsSet(frames, clipFeatures, normBounds, intent, settings);
}

// ==================== 1. HIP HINGE EVALUATION ====================

function evaluateHipHingeSet(frames, cf, bounds, intent, settings) {
  const thBase = settings.hip_hinge;
  const visTh = settings.visibilityThreshold;
  const { landmarkIndices: IDX, refScalePx: L, anteriorSign, perFrame, primarySignal: sig } = cf;

  // Intent modifiers
  const swayLimit =
    intent === 'stability' ? Number((thBase.maxHipSwaySdPct * 0.80).toFixed(2)) : thBase.maxHipSwaySdPct;
  const crossDriftLimit =
    intent === 'stability'
      ? Number((thBase.maxCrossRepHipDriftPct * 0.80).toFixed(2))
      : thBase.maxCrossRepHipDriftPct;
  const kneeDriftLimit =
    intent === 'stability' ? Number((thBase.maxKneeDriftDeg * 0.80).toFixed(1)) : thBase.maxKneeDriftDeg;
  const setKneeSdLimit =
    intent === 'stability' ? Number((thBase.maxSetKneeSdDeg * 0.80).toFixed(1)) : thBase.maxSetKneeSdDeg;
  const setHipSdLimit =
    intent === 'stability' ? Number((thBase.maxSetHipSdDeg * 0.80).toFixed(1)) : thBase.maxSetHipSdDeg;

  let occludedCount = 0;
  const reps = [];

  for (let r = 0; r < bounds.length; r++) {
    const b = bounds[r];
    const { dwellStart, dwellEnd, dwellSec } = computeDwellWindow(
      frames,
      sig,
      b.startFrame,
      b.turnFrame,
      b.endFrame,
      'top_down_top'
    );

    const hipVisOk = pointWindowVisOk(frames, b.turnFrame, 1, [IDX.SH, IDX.HIP, IDX.KNEE], visTh);
    const hipTopVisOk = pointWindowVisOk(frames, b.endFrame, 1, [IDX.SH, IDX.HIP, IDX.KNEE], visTh);
    const kneeVisOk = pointWindowVisOk(frames, b.turnFrame, 1, [IDX.HIP, IDX.KNEE, IDX.ANKLE], visTh);
    const trunkVisOk = pointWindowVisOk(frames, b.turnFrame, 1, [IDX.SH, IDX.HIP], visTh);
    const midHipVisOk = avgVis(frames, b.startFrame, b.endFrame, [IDX.HIP]) >= visTh;

    // Sample 3-frame median around bottom/top for noise resilience
    const botIdxRange = [Math.max(b.startFrame, b.turnFrame - 1), b.turnFrame, Math.min(b.endFrame, b.turnFrame + 1)];
    const topIdxRange = [Math.max(b.turnFrame, b.endFrame - 1), b.endFrame];

    const hipBottomDeg = hipVisOk
      ? median(botIdxRange.map((i) => perFrame[i]?.hipAngle))
      : (occludedCount++, null);
    const hipTopDeg = hipTopVisOk
      ? Math.max(...topIdxRange.map((i) => perFrame[i]?.hipAngle).filter(Number.isFinite))
      : (occludedCount++, null);
    const kneeBottomDeg = kneeVisOk
      ? median(botIdxRange.map((i) => perFrame[i]?.kneeAngle))
      : (occludedCount++, null);
    const trunkMaxDeg = trunkVisOk
      ? Math.max(...botIdxRange.map((i) => perFrame[i]?.trunkTilt).filter(Number.isFinite))
      : (occludedCount++, null);

    // Posterior hip shift (% torso length)
    let hipShiftPct = null;
    let hipBottomXPct = null;
    if (midHipVisOk && perFrame[b.startFrame] && perFrame[b.turnFrame]) {
      const xStart = perFrame[b.startFrame].hipMid.x;
      const xBot = median(botIdxRange.map((i) => perFrame[i]?.hipMid.x));
      hipShiftPct = ((xBot - xStart) * (-anteriorSign) / L) * 100;
      hipBottomXPct = (xBot * (-anteriorSign) / L) * 100;
    } else {
      occludedCount++;
    }

    // Hip Midpoint Trajectory Sway SD (% torso length):
    // Coupled hinge regression residual SD (captures eccentric-vs-concentric hysteresis loops, forward knee/weight shifts & floating)
    let hipSwaySdPct = null;
    if (midHipVisOk) {
      const pts = [];
      for (let i = b.startFrame; i <= b.endFrame; i++) {
        const pf = perFrame[i];
        if (pf && Number.isFinite(pf.trunkTilt)) {
          pts.push({ phi: pf.trunkTilt, x: pf.hipMid.x, y: pf.hipMid.y });
        }
      }
      if (pts.length >= 4) {
        const mPhi = mean(pts.map((p) => p.phi));
        const mX = mean(pts.map((p) => p.x));
        const mY = mean(pts.map((p) => p.y));
        let varPhi = 0;
        let covX = 0;
        let covY = 0;
        for (const p of pts) {
          const dp = p.phi - mPhi;
          varPhi += dp * dp;
          covX += dp * (p.x - mX);
          covY += dp * (p.y - mY);
        }
        const slopeX = varPhi > 1e-4 ? covX / varPhi : 0;
        const slopeY = varPhi > 1e-4 ? covY / varPhi : 0;
        const resX = pts.map((p) => p.x - (mX + slopeX * (p.phi - mPhi)));
        const resY = pts.map((p) => p.y - (mY + slopeY * (p.phi - mPhi)));
        const sd2D = Math.hypot(stdDev(resX), stdDev(resY));
        hipSwaySdPct = (sd2D / L) * 100;
      }
    } else {
      occludedCount++;
    }

    const prevKnee = r > 0 ? reps[r - 1].kneeBottomDeg : null;
    const kneeDeltaDeg =
      Number.isFinite(kneeBottomDeg) && Number.isFinite(prevKnee) ? kneeBottomDeg - prevKnee : null;

    const eccSec = Math.max(0.1, frames[dwellStart].tSec - frames[b.startFrame].tSec);
    const conSec = Math.max(0.1, frames[b.endFrame].tSec - frames[dwellEnd].tSec);

    reps.push({
      repNumber: r + 1,
      ...b,
      hipBottomDeg,
      hipTopDeg,
      kneeBottomDeg,
      kneeDeltaDeg,
      trunkMaxDeg,
      hipShiftPct,
      hipBottomXPct,
      hipSwaySdPct,
      eccSec,
      pauseSec: dwellSec,
      conSec,
      score: 100,
      flags: [],
    });
  }

  // Whole-set consistency statistics (critical for catching student full-set instability even if Rep 1 looked okay!)
  const validKneeBots = reps.map((r) => r.kneeBottomDeg).filter(Number.isFinite);
  const validHipBots = reps.map((r) => r.hipBottomDeg).filter(Number.isFinite);
  const validHipBotX = reps.map((r) => r.hipBottomXPct).filter(Number.isFinite);

  const setKneeSdDeg = stdDev(validKneeBots);
  const setHipSdDeg = stdDev(validHipBots);
  const crossRepHipDriftPct = stdDev(validHipBotX);
  const kneeRangeDeg =
    validKneeBots.length >= 2 ? Math.max(...validKneeBots) - Math.min(...validKneeBots) : 0;
  const hipRangeDeg =
    validHipBots.length >= 2 ? Math.max(...validHipBots) - Math.min(...validHipBots) : 0;

  const cues = [];

  // Set-wide stability & consistency rules FIRST (so early 'good' reps never mask full-set instability!)
  if (reps.length >= 2 && crossRepHipDriftPct > crossDriftLimit) {
    cues.push({
      severity: 'warn',
      rep: 'ALL',
      metricKey: 'crossRepHipDrift',
      zh: `全組 Rep 1–${reps.length} 落底髖部前後位置漂移標準差達 ${crossRepHipDriftPct.toFixed(1)}% 軀幹長（超出門檻 ${crossDriftLimit.toFixed(1)}%）：顯示全程重心前後浮動，下肢支撐基準點未穩定。`,
      en: `Set-wide (Reps 1–${reps.length}) bottom hip A-P position drift SD is ${crossRepHipDriftPct.toFixed(1)}% torso (exceeds threshold ${crossDriftLimit.toFixed(1)}%): indicates center-of-mass floating across reps.`,
    });
  }

  if (reps.length >= 2 && setKneeSdDeg > setKneeSdLimit) {
    cues.push({
      severity: 'warn',
      rep: 'ALL',
      metricKey: 'setKneeSd',
      zh: `全組 Rep 1–${reps.length} 落底膝角唔一致，介乎 ${Math.min(...validKneeBots).toFixed(1)}°–${Math.max(...validKneeBots).toFixed(1)}°（極差 ${kneeRangeDeg.toFixed(1)}°，標準差 ${setKneeSdDeg.toFixed(1)}° > 門檻 ${setKneeSdLimit.toFixed(1)}°）：屈膝與屈髖比例逐下浮動，力學張力未穩定。`,
      en: `Set-wide (Reps 1–${reps.length}) bottom knee angle varies from ${Math.min(...validKneeBots).toFixed(1)}° to ${Math.max(...validKneeBots).toFixed(1)}° (SD ${setKneeSdDeg.toFixed(1)}° > threshold ${setKneeSdLimit.toFixed(1)}°): inconsistent knee-hip coordination across the set.`,
    });
  }

  if (reps.length >= 2 && setHipSdDeg > setHipSdLimit) {
    cues.push({
      severity: 'warn',
      rep: 'ALL',
      metricKey: 'setHipSd',
      zh: `全組 Rep 1–${reps.length} 落底髖角介乎 ${Math.min(...validHipBots).toFixed(1)}°–${Math.max(...validHipBots).toFixed(1)}°（極差 ${hipRangeDeg.toFixed(1)}°，標準差 ${setHipSdDeg.toFixed(1)}° > 門檻 ${setHipSdLimit.toFixed(1)}°）：每下落底深度不一致。`,
      en: `Set-wide (Reps 1–${reps.length}) bottom hip angle spans ${Math.min(...validHipBots).toFixed(1)}°–${Math.max(...validHipBots).toFixed(1)}° (SD ${setHipSdDeg.toFixed(1)}° > threshold ${setHipSdLimit.toFixed(1)}°): inconsistent hinge depth rep-to-rep.`,
    });
  }

  // Per-rep evaluation
  for (const rep of reps) {
    let deduction = 0;
    const wStab = intent === 'stability' ? 1.45 : 1.0;

    if (Number.isFinite(rep.hipSwaySdPct) && rep.hipSwaySdPct > swayLimit) {
      deduction += Math.min(28, (rep.hipSwaySdPct - swayLimit) * 7.5 * wStab);
      rep.flags.push('sway');
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'hipSwaySdPct',
        zh: `Rep ${rep.repNumber} 髖部中點軌跡浮動 SD 為 ${rep.hipSwaySdPct.toFixed(2)}% 軀幹長（超出門檻 ${swayLimit.toFixed(2)}%）：離心與向心軌跡偏離，重心出現前後／上下浮動。`,
        en: `Rep ${rep.repNumber} Hip Midpoint Path Sway SD is ${rep.hipSwaySdPct.toFixed(2)}% torso (exceeds ${swayLimit.toFixed(2)}%): eccentric/concentric path hysteresis and center-of-mass fluctuation.`,
      });
    }

    if (Number.isFinite(rep.kneeDeltaDeg) && Math.abs(rep.kneeDeltaDeg) > kneeDriftLimit) {
      deduction += Math.min(20, (Math.abs(rep.kneeDeltaDeg) - kneeDriftLimit) * 2.5 * wStab);
      rep.flags.push('knee_drift');
      const dirZh = rep.kneeDeltaDeg < 0 ? '屈膝增多' : '膝蓋伸直增多';
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'kneeDeltaDeg',
        zh: `Rep ${rep.repNumber} 落底膝角為 ${rep.kneeBottomDeg.toFixed(1)}°，較上一 Rep 變化 ${rep.kneeDeltaDeg > 0 ? '+' : ''}${rep.kneeDeltaDeg.toFixed(1)}°（${dirZh}，超出門檻 ±${kneeDriftLimit.toFixed(1)}°）。`,
        en: `Rep ${rep.repNumber} bottom knee angle is ${rep.kneeBottomDeg.toFixed(1)}°, shifting ${rep.kneeDeltaDeg > 0 ? '+' : ''}${rep.kneeDeltaDeg.toFixed(1)}° vs previous rep (exceeds ±${kneeDriftLimit.toFixed(1)}°).`,
      });
    }

    if (intent !== 'stability') {
      if (Number.isFinite(rep.hipShiftPct) && rep.hipShiftPct < thBase.minHipShiftPct) {
        deduction += Math.min(18, (thBase.minHipShiftPct - rep.hipShiftPct) * 1.4);
        rep.flags.push('shallow_shift');
        cues.push({
          severity: 'warn',
          rep: rep.repNumber,
          metricKey: 'hipShiftPct',
          zh: `Rep ${rep.repNumber} 髖後移幅度僅 ${rep.hipShiftPct.toFixed(1)}% 軀幹長（低於門檻 ${thBase.minHipShiftPct.toFixed(1)}%）：向後推髖幅度不足。`,
          en: `Rep ${rep.repNumber} posterior hip shift is ${rep.hipShiftPct.toFixed(1)}% torso (below threshold ${thBase.minHipShiftPct.toFixed(1)}%).`,
        });
      }

      if (Number.isFinite(rep.hipBottomDeg) && rep.hipBottomDeg > thBase.targetBottomHipMaxDeg) {
        const wLen = intent === 'lengthened' ? 1.35 : 1.0;
        deduction += Math.min(20, (rep.hipBottomDeg - thBase.targetBottomHipMaxDeg) * 1.2 * wLen);
        rep.flags.push('shallow_hinge');
        cues.push({
          severity: 'warn',
          rep: rep.repNumber,
          metricKey: 'hipBottomDeg',
          zh: `Rep ${rep.repNumber} 落底髖角為 ${rep.hipBottomDeg.toFixed(1)}°（高於上限門檻 ${thBase.targetBottomHipMaxDeg.toFixed(1)}°）：落底屈髖深度偏淺。`,
          en: `Rep ${rep.repNumber} bottom hip angle is ${rep.hipBottomDeg.toFixed(1)}° (above max threshold ${thBase.targetBottomHipMaxDeg.toFixed(1)}°): shallow hinge depth.`,
        });
      }
    }

    // Lockout check: skipped under 'lengthened' intent ("容許力竭時縮短頂端 range，唔扣分")
    if (Number.isFinite(rep.hipTopDeg) && rep.hipTopDeg < thBase.minLockoutHipDeg) {
      if (intent === 'lengthened') {
        cues.push({
          severity: 'info',
          rep: rep.repNumber,
          metricKey: 'hipTopDeg',
          zh: `Rep ${rep.repNumber} 頂端髖角為 ${rep.hipTopDeg.toFixed(1)}°（低於全鎖定 ${thBase.minLockoutHipDeg.toFixed(1)}°）：因已揀選「拉長端優先」，保留底部張力而縮短頂端幅度不扣分。`,
          en: `Rep ${rep.repNumber} top hip angle is ${rep.hipTopDeg.toFixed(1)}° (< ${thBase.minLockoutHipDeg.toFixed(1)}°): allowed with 0 penalty under Lengthened-Biased intent.`,
        });
      } else if (intent === 'standard') {
        deduction += Math.min(15, (thBase.minLockoutHipDeg - rep.hipTopDeg) * 1.0);
        rep.flags.push('incomplete_lockout');
        cues.push({
          severity: 'warn',
          rep: rep.repNumber,
          metricKey: 'hipTopDeg',
          zh: `Rep ${rep.repNumber} 頂端髖角為 ${rep.hipTopDeg.toFixed(1)}°（低於「標準全幅度」鎖定門檻 ${thBase.minLockoutHipDeg.toFixed(1)}°）。`,
          en: `Rep ${rep.repNumber} top hip angle is ${rep.hipTopDeg.toFixed(1)}° (below Standard Full ROM lockout threshold ${thBase.minLockoutHipDeg.toFixed(1)}°).`,
        });
      }
    }

    if (rep.eccSec < thBase.minEccentricSec) {
      deduction += 8;
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'eccSec',
        zh: `Rep ${rep.repNumber} 離心下放時間僅 ${rep.eccSec.toFixed(2)}s（短於門檻 ${thBase.minEccentricSec.toFixed(2)}s）。`,
        en: `Rep ${rep.repNumber} eccentric duration is ${rep.eccSec.toFixed(2)}s (below threshold ${thBase.minEccentricSec.toFixed(2)}s).`,
      });
    }

    // Also penalize whole-set inconsistency slightly onto set score so an erratic set never scores 95
    const setInconsistencyPenalty =
      (setKneeSdDeg > setKneeSdLimit ? Math.min(12, (setKneeSdDeg - setKneeSdLimit) * 2.2) : 0) +
      (setHipSdDeg > setHipSdLimit ? Math.min(10, (setHipSdDeg - setHipSdLimit) * 1.8) : 0) +
      (crossRepHipDriftPct > crossDriftLimit
        ? Math.min(12, (crossRepHipDriftPct - crossDriftLimit) * 2.5)
        : 0);

    rep.score = Math.round(clamp(100 - deduction - 0.5 * setInconsistencyPenalty, 0, 100));
  }

  const setScore = reps.length > 0 ? Math.round(mean(reps.map((r) => r.score))) : null;

  return {
    exerciseId: 'hip_hinge',
    intent,
    reps,
    cues,
    setScore,
    occludedCount,
    summaryStats: {
      trackedSide: cf.trackedSide,
      setKneeSdDeg,
      setHipSdDeg,
      crossRepHipDriftPct,
    },
  };
}

// ==================== 2. CHEST-SUPPORTED ROW EVALUATION ====================

function evaluateRowSet(frames, cf, bounds, intent, settings) {
  const thBase = settings.row;
  const visTh = settings.visibilityThreshold;
  const { earRefBasePct, refScalePx: S, perFrame, primarySignal: sig } = cf;

  const trapAsymLimit =
    intent === 'stability' ? Number((thBase.maxTrapAsymPct * 0.80).toFixed(2)) : thBase.maxTrapAsymPct;
  const trunkSwayLimit =
    intent === 'stability' ? Number((thBase.maxTrunkSwayPct * 0.80).toFixed(2)) : thBase.maxTrunkSwayPct;

  let occludedCount = 0;
  const reps = [];

  for (let r = 0; r < bounds.length; r++) {
    const b = bounds[r];
    const { dwellStart, dwellEnd, dwellSec } = computeDwellWindow(
      frames,
      sig,
      b.startFrame,
      b.turnFrame,
      b.endFrame,
      'bottom_up_bottom'
    );

    const topRange = [
      Math.max(b.startFrame, b.turnFrame - 1),
      b.turnFrame,
      Math.min(b.endFrame, b.turnFrame + 1),
    ];

    const visEarL = pointWindowVisOk(frames, b.turnFrame, 1, [LM.LEFT_EAR, LM.LEFT_SHOULDER], visTh);
    const visEarR = pointWindowVisOk(frames, b.turnFrame, 1, [LM.RIGHT_EAR, LM.RIGHT_SHOULDER], visTh);
    const visArmL =
      pointWindowVisOk(frames, b.startFrame, 1, [LM.LEFT_SHOULDER, LM.LEFT_ELBOW], visTh) &&
      pointWindowVisOk(frames, b.turnFrame, 1, [LM.LEFT_SHOULDER, LM.LEFT_ELBOW], visTh);
    const visArmR =
      pointWindowVisOk(frames, b.startFrame, 1, [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW], visTh) &&
      pointWindowVisOk(frames, b.turnFrame, 1, [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW], visTh);
    const visShoulders = pointWindowVisOk(frames, b.turnFrame, 1, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER], visTh);

    const earShDistLPct = visEarL
      ? median(topRange.map((i) => perFrame[i]?.earShLPct))
      : (occludedCount++, null);
    const earShDistRPct = visEarR
      ? median(topRange.map((i) => perFrame[i]?.earShRPct))
      : (occludedCount++, null);

    // Upper-Trap Compensation Proxy (%): earRefBasePct - earShDist (higher = shoulder elevated closer to ear!)
    const trapProxyLPct = Number.isFinite(earShDistLPct)
      ? Math.max(0, earRefBasePct - earShDistLPct)
      : null;
    const trapProxyRPct = Number.isFinite(earShDistRPct)
      ? Math.max(0, earRefBasePct - earShDistRPct)
      : null;

    // Signed L - R difference: >0 means LEFT upper-trap proxy is HIGHER than RIGHT!
    let trapDiffLRPct = null;
    if (Number.isFinite(trapProxyLPct) && Number.isFinite(trapProxyRPct)) {
      trapDiffLRPct = trapProxyLPct - trapProxyRPct;
    } else if (visShoulders) {
      // Fallback direct vertical shoulder height diff (L - R) if one ear is occluded
      trapDiffLRPct = median(topRange.map((i) => perFrame[i]?.shHeightDiffLRPct));
    }

    const shHeightDiffLRPct = visShoulders
      ? median(topRange.map((i) => perFrame[i]?.shHeightDiffLRPct))
      : null;

    // Separate Left and Right Scapular Retraction / Pull Excursion Proxy (%)
    let retractProxyLPct = null;
    if (visArmL && perFrame[b.startFrame]) {
      const botL = perFrame[b.startFrame].relElL;
      const topLx = median(topRange.map((i) => perFrame[i]?.relElL.x));
      const topLy = median(topRange.map((i) => perFrame[i]?.relElL.y));
      retractProxyLPct = Math.hypot(topLx - botL.x, topLy - botL.y);
    } else {
      occludedCount++;
    }

    let retractProxyRPct = null;
    if (visArmR && perFrame[b.startFrame]) {
      const botR = perFrame[b.startFrame].relElR;
      const topRx = median(topRange.map((i) => perFrame[i]?.relElR.x));
      const topRy = median(topRange.map((i) => perFrame[i]?.relElR.y));
      retractProxyRPct = Math.hypot(topRx - botR.x, topRy - botR.y);
    } else {
      occludedCount++;
    }

    // Trunk sway SD (% shoulder width): lateral spine sway + vertical torso heave
    let trunkSwayPct = null;
    if (avgVis(frames, b.startFrame, b.endFrame, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER]) >= visTh) {
      const latX = [];
      const heaveY = [];
      for (let i = b.startFrame; i <= b.endFrame; i++) {
        const pf = perFrame[i];
        if (!pf) continue;
        latX.push((pf.midSh.x / S) * 100);
        if (pf.midHip) {
          heaveY.push((pf.midHip.y / S) * 100);
        } else if (pf.headRef && pf.headRef.vis >= 0.35) {
          heaveY.push((pf.headRef.y / S) * 100);
        }
      }
      trunkSwayPct = Math.hypot(stdDev(latX), heaveY.length >= 3 ? stdDev(heaveY) : 0);
    } else {
      occludedCount++;
    }

    const conSec = Math.max(0.1, frames[dwellStart].tSec - frames[b.startFrame].tSec);
    const eccSec = Math.max(0.1, frames[b.endFrame].tSec - frames[dwellEnd].tSec);

    reps.push({
      repNumber: r + 1,
      ...b,
      trapProxyLPct,
      trapProxyRPct,
      trapDiffLRPct,
      shHeightDiffLRPct,
      earShDistLPct,
      earShDistRPct,
      retractProxyLPct,
      retractProxyRPct,
      trunkSwayPct,
      conSec,
      peakPauseSec: dwellSec,
      eccSec,
      score: 100,
      flags: [],
    });
  }

  const cues = [];

  // Set-wide Left vs Right Upper-Trap dominance summary if consistent across majority of reps
  const validTrapDiffs = reps.map((r) => r.trapDiffLRPct).filter(Number.isFinite);
  if (validTrapDiffs.length >= 2) {
    const meanDiff = mean(validTrapDiffs);
    const meanL = mean(reps.map((r) => r.trapProxyLPct).filter(Number.isFinite));
    const meanR = mean(reps.map((r) => r.trapProxyRPct).filter(Number.isFinite));
    if (Math.abs(meanDiff) > trapAsymLimit) {
      const highSideZh = meanDiff > 0 ? '左側 (L)' : '右側 (R)';
      const lowSideZh = meanDiff > 0 ? '右側 (R)' : '左側 (L)';
      const highSideEn = meanDiff > 0 ? 'Left (L)' : 'Right (R)';
      const lowSideEn = meanDiff > 0 ? 'Right (R)' : 'Left (L)';
      const valStrZh =
        Number.isFinite(meanL) && Number.isFinite(meanR)
          ? `左 L 平均 ${meanL.toFixed(1)}% vs 右 R 平均 ${meanR.toFixed(1)}%（差值 ${meanDiff > 0 ? '+' : ''}${meanDiff.toFixed(1)}%）`
          : `左右肩高差平均 ${meanDiff > 0 ? '+' : ''}${meanDiff.toFixed(1)}%`;
      cues.push({
        severity: 'warn',
        rep: 'ALL',
        metricKey: 'trapDiffSet',
        zh: `全組背面機位平均顯示：${highSideZh} 肩高／上斜方代償代理指標持續高過 ${lowSideZh} — ${valStrZh}，超出對稱門檻 ±${trapAsymLimit.toFixed(1)}%（註：屬耳至肩幾何代理指標）。`,
        en: `Set-wide Posterior View: ${highSideEn} shoulder elevation / upper-trap compensation proxy is consistently higher than ${lowSideEn} (L−R avg ${meanDiff > 0 ? '+' : ''}${meanDiff.toFixed(1)}%, threshold ±${trapAsymLimit.toFixed(1)}%; geometric proxy).`,
      });
    }
  }

  for (const rep of reps) {
    let deduction = 0;

    if (Number.isFinite(rep.trapDiffLRPct) && Math.abs(rep.trapDiffLRPct) > trapAsymLimit) {
      deduction += Math.min(25, (Math.abs(rep.trapDiffLRPct) - trapAsymLimit) * 3.0);
      rep.flags.push('trap_asym');
      const highZh = rep.trapDiffLRPct > 0 ? '左邊 (L)' : '右邊 (R)';
      const lowZh = rep.trapDiffLRPct > 0 ? '右邊 (R)' : '左邊 (L)';
      const highEn = rep.trapDiffLRPct > 0 ? 'Left (L)' : 'Right (R)';
      const detailZh =
        Number.isFinite(rep.trapProxyLPct) && Number.isFinite(rep.trapProxyRPct)
          ? `左 ${rep.trapProxyLPct.toFixed(1)}%（耳肩距 ${rep.earShDistLPct.toFixed(1)}%）vs 右 ${rep.trapProxyRPct.toFixed(1)}%（耳肩距 ${rep.earShDistRPct.toFixed(1)}%）`
          : `左右肩高差 ${rep.trapDiffLRPct > 0 ? '+' : ''}${rep.trapDiffLRPct.toFixed(1)}%`;
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'trapDiffLRPct',
        zh: `Rep ${rep.repNumber} ${highZh}上斜方代償代理指標高過${lowZh}：${detailZh}，差值 ${rep.trapDiffLRPct > 0 ? '+' : ''}${rep.trapDiffLRPct.toFixed(1)}% 超出門檻 ±${trapAsymLimit.toFixed(1)}%。`,
        en: `Rep ${rep.repNumber} ${highEn} upper-trap compensation proxy exceeds opposite side (L−R = ${rep.trapDiffLRPct > 0 ? '+' : ''}${rep.trapDiffLRPct.toFixed(1)}%, threshold ±${trapAsymLimit.toFixed(1)}%).`,
      });
    }

    // Unilateral excessive shrug check (separate L & R)
    if (Number.isFinite(rep.trapProxyLPct) && rep.trapProxyLPct > thBase.maxTrapSinglePct) {
      deduction += Math.min(14, (rep.trapProxyLPct - thBase.maxTrapSinglePct) * 1.8);
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'trapProxyLPct',
        zh: `Rep ${rep.repNumber} 左側 (L) 上斜方代償代理達 ${rep.trapProxyLPct.toFixed(1)}%（超出單側上限 ${thBase.maxTrapSinglePct.toFixed(1)}%）。`,
        en: `Rep ${rep.repNumber} Left (L) upper-trap proxy reached ${rep.trapProxyLPct.toFixed(1)}% (exceeds ${thBase.maxTrapSinglePct.toFixed(1)}%).`,
      });
    }
    if (Number.isFinite(rep.trapProxyRPct) && rep.trapProxyRPct > thBase.maxTrapSinglePct) {
      deduction += Math.min(14, (rep.trapProxyRPct - thBase.maxTrapSinglePct) * 1.8);
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'trapProxyRPct',
        zh: `Rep ${rep.repNumber} 右側 (R) 上斜方代償代理達 ${rep.trapProxyRPct.toFixed(1)}%（超出單側上限 ${thBase.maxTrapSinglePct.toFixed(1)}%）。`,
        en: `Rep ${rep.repNumber} Right (R) upper-trap proxy reached ${rep.trapProxyRPct.toFixed(1)}% (exceeds ${thBase.maxTrapSinglePct.toFixed(1)}%).`,
      });
    }

    // Retraction / pull asymmetry
    if (Number.isFinite(rep.retractProxyLPct) && Number.isFinite(rep.retractProxyRPct)) {
      const retDiff = rep.retractProxyLPct - rep.retractProxyRPct;
      if (Math.abs(retDiff) > thBase.maxRetractAsymPct) {
        deduction += Math.min(16, (Math.abs(retDiff) - thBase.maxRetractAsymPct) * 1.8);
        rep.flags.push('retract_asym');
        cues.push({
          severity: 'warn',
          rep: rep.repNumber,
          metricKey: 'retractAsym',
          zh: `Rep ${rep.repNumber} 左右肩胛後收／後拉幅度代理不對稱：左 ${rep.retractProxyLPct.toFixed(1)}% vs 右 ${rep.retractProxyRPct.toFixed(1)}%（差值 ${retDiff > 0 ? '+' : ''}${retDiff.toFixed(1)}%，門檻 ±${thBase.maxRetractAsymPct.toFixed(1)}%）。`,
          en: `Rep ${rep.repNumber} L/R retraction pull proxy asymmetry: L ${rep.retractProxyLPct.toFixed(1)}% vs R ${rep.retractProxyRPct.toFixed(1)}% (diff ${retDiff > 0 ? '+' : ''}${retDiff.toFixed(1)}%, threshold ±${thBase.maxRetractAsymPct.toFixed(1)}%).`,
        });
      }

      // Peak contraction range check: under 'lengthened' intent, top-end range reduction near failure is NOT penalized!
      const minSide = Math.min(rep.retractProxyLPct, rep.retractProxyRPct);
      if (minSide < thBase.minRetractProxyPct) {
        if (intent === 'lengthened') {
          cues.push({
            severity: 'info',
            rep: rep.repNumber,
            metricKey: 'retractLenInfo',
            zh: `Rep ${rep.repNumber} 頂峰後拉幅度代理縮短（左 ${rep.retractProxyLPct.toFixed(1)}% / 右 ${rep.retractProxyRPct.toFixed(1)}%）：符合「拉長端優先」容許後段縮短頂端行程，不扣分。`,
            en: `Rep ${rep.repNumber} shortened peak pull range (L ${rep.retractProxyLPct.toFixed(1)}% / R ${rep.retractProxyRPct.toFixed(1)}%): allowed with 0 penalty under Lengthened-Biased intent.`,
          });
        } else if (intent === 'standard') {
          deduction += Math.min(16, (thBase.minRetractProxyPct - minSide) * 1.5);
          cues.push({
            severity: 'warn',
            rep: rep.repNumber,
            metricKey: 'retractShort',
            zh: `Rep ${rep.repNumber} 肩後收／後拉幅度代理低於「標準全幅度」門檻 ${thBase.minRetractProxyPct.toFixed(1)}%（左 ${rep.retractProxyLPct.toFixed(1)}% / 右 ${rep.retractProxyRPct.toFixed(1)}%）。`,
            en: `Rep ${rep.repNumber} retraction pull proxy below Standard Full ROM threshold ${thBase.minRetractProxyPct.toFixed(1)}% (L ${rep.retractProxyLPct.toFixed(1)}% / R ${rep.retractProxyRPct.toFixed(1)}%).`,
          });
        }
      }
    }

    if (Number.isFinite(rep.trunkSwayPct) && rep.trunkSwayPct > trunkSwayLimit) {
      const wStab = intent === 'stability' ? 1.45 : 1.0;
      deduction += Math.min(22, (rep.trunkSwayPct - trunkSwayLimit) * 5.0 * wStab);
      rep.flags.push('trunk_sway');
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'trunkSwayPct',
        zh: `Rep ${rep.repNumber} 軀幹搖晃量 SD 為 ${rep.trunkSwayPct.toFixed(2)}%（超出門檻 ${trunkSwayLimit.toFixed(2)}%）。`,
        en: `Rep ${rep.repNumber} Trunk Sway SD is ${rep.trunkSwayPct.toFixed(2)}% (exceeds threshold ${trunkSwayLimit.toFixed(2)}%).`,
      });
    }

    if (rep.eccSec < thBase.minEccentricSec) {
      deduction += 8;
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'eccSec',
        zh: `Rep ${rep.repNumber} 離心放回時間僅 ${rep.eccSec.toFixed(2)}s（短於門檻 ${thBase.minEccentricSec.toFixed(2)}s）。`,
        en: `Rep ${rep.repNumber} eccentric duration is ${rep.eccSec.toFixed(2)}s (below ${thBase.minEccentricSec.toFixed(2)}s).`,
      });
    }

    rep.score = Math.round(clamp(100 - deduction, 0, 100));
  }

  const setScore = reps.length > 0 ? Math.round(mean(reps.map((r) => r.score))) : null;

  return {
    exerciseId: 'row',
    intent,
    reps,
    cues,
    setScore,
    occludedCount,
    summaryStats: {
      meanTrapL: mean(reps.map((r) => r.trapProxyLPct).filter(Number.isFinite)),
      meanTrapR: mean(reps.map((r) => r.trapProxyRPct).filter(Number.isFinite)),
      meanTrapDiffLR: mean(validTrapDiffs),
    },
  };
}

// ==================== 3. TRICEPS EXTENSION EVALUATION ====================

function evaluateTricepsSet(frames, cf, bounds, intent, settings) {
  const thBase = settings.triceps;
  const visTh = settings.visibilityThreshold;
  const { perFrame, primarySignal: sig } = cf;

  const flareLimit =
    intent === 'stability' ? Number((thBase.maxElbowFlareDeg * 0.85).toFixed(1)) : thBase.maxElbowFlareDeg;
  const heightDiffLimit =
    intent === 'stability'
      ? Number((thBase.maxElbowHeightDiffPct * 0.80).toFixed(1))
      : thBase.maxElbowHeightDiffPct;

  let occludedCount = 0;
  const reps = [];

  for (let r = 0; r < bounds.length; r++) {
    const b = bounds[r];
    const { dwellStart, dwellEnd, dwellSec } = computeDwellWindow(
      frames,
      sig,
      b.startFrame,
      b.turnFrame,
      b.endFrame,
      'top_down_top'
    );

    const botArmLVis = pointWindowVisOk(
      frames,
      b.turnFrame,
      1,
      [LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST],
      visTh
    );
    const botArmRVis = pointWindowVisOk(
      frames,
      b.turnFrame,
      1,
      [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, LM.RIGHT_WRIST],
      visTh
    );
    const topArmLVis = pointWindowVisOk(
      frames,
      b.endFrame,
      1,
      [LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST],
      visTh
    );
    const topArmRVis = pointWindowVisOk(
      frames,
      b.endFrame,
      1,
      [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, LM.RIGHT_WRIST],
      visTh
    );
    const elbowsVis = avgVis(
      frames,
      b.startFrame,
      b.endFrame,
      [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW]
    ) >= visTh;

    const botWindow = [
      Math.max(b.startFrame, b.turnFrame - 1),
      b.turnFrame,
      Math.min(b.endFrame, b.turnFrame + 1),
    ];
    const topWindow = [
      Math.max(b.turnFrame, b.endFrame - 2),
      Math.max(b.turnFrame, b.endFrame - 1),
      b.endFrame,
    ];

    let bottomElbowDeg = null;
    if (botArmLVis || botArmRVis) {
      const vals = [];
      for (const i of botWindow) {
        const pf = perFrame[i];
        if (!pf) continue;
        const sideVals = [];
        if (botArmLVis && Number.isFinite(pf.elbowDegL)) sideVals.push(pf.elbowDegL);
        if (botArmRVis && Number.isFinite(pf.elbowDegR)) sideVals.push(pf.elbowDegR);
        if (sideVals.length > 0) vals.push(mean(sideVals));
      }
      bottomElbowDeg = vals.length > 0 ? Math.min(...vals) : null;
    } else {
      occludedCount++;
    }

    let topElbowDeg = null;
    if (topArmLVis || topArmRVis) {
      const vals = [];
      for (const i of topWindow) {
        const pf = perFrame[i];
        if (!pf) continue;
        const sideVals = [];
        if (topArmLVis && Number.isFinite(pf.elbowDegL)) sideVals.push(pf.elbowDegL);
        if (topArmRVis && Number.isFinite(pf.elbowDegR)) sideVals.push(pf.elbowDegR);
        if (sideVals.length > 0) vals.push(mean(sideVals));
      }
      topElbowDeg = vals.length > 0 ? Math.max(...vals) : null;
    } else {
      occludedCount++;
    }

    const romElbowDeg =
      Number.isFinite(topElbowDeg) && Number.isFinite(bottomElbowDeg)
        ? Math.max(0, topElbowDeg - bottomElbowDeg)
        : null;

    let elbowFlareDeg = null;
    let elbowHeightDiffLRPct = null;
    if (elbowsVis) {
      const flares = [];
      const hDiffs = [];
      for (let i = b.startFrame; i <= b.endFrame; i++) {
        const pf = perFrame[i];
        if (!pf) continue;
        const fBoth = [pf.flareL, pf.flareR].filter(Number.isFinite);
        if (fBoth.length > 0) flares.push(mean(fBoth));
        if (Number.isFinite(pf.elbowHeightDiffLRPct)) hDiffs.push(pf.elbowHeightDiffLRPct);
      }
      elbowFlareDeg = median(flares);
      elbowHeightDiffLRPct = median(hDiffs);
    } else {
      occludedCount += 2;
    }

    const eccSec = Math.max(0.1, frames[dwellStart].tSec - frames[b.startFrame].tSec);
    const conSec = Math.max(0.1, frames[b.endFrame].tSec - frames[dwellEnd].tSec);

    reps.push({
      repNumber: r + 1,
      ...b,
      bottomElbowDeg,
      topElbowDeg,
      romElbowDeg,
      elbowFlareDeg,
      elbowHeightDiffLRPct,
      bottomPauseSec: dwellSec,
      eccSec,
      conSec,
      score: 100,
      flags: [],
    });
  }

  // Establish early-set baseline (first 2 valid reps) to detect late-set top shortening vs bottom depth maintenance!
  const earlyBots = reps.slice(0, 2).map((r) => r.bottomElbowDeg).filter(Number.isFinite);
  const earlyTops = reps.slice(0, 2).map((r) => r.topElbowDeg).filter(Number.isFinite);
  const baseBottomDeg = earlyBots.length > 0 ? mean(earlyBots) : null;
  const baseTopDeg = earlyTops.length > 0 ? Math.max(...earlyTops) : null;

  const cues = [];
  const lengthenedPartialReps = [];
  let bottomMaintainedCount = 0;

  for (const rep of reps) {
    let deduction = 0;

    // 1) Bottom Stretch Depth Evaluation (CRITICAL under 'lengthened' & 'standard'!)
    const bottomLoss =
      Number.isFinite(rep.bottomElbowDeg) && Number.isFinite(baseBottomDeg)
        ? rep.bottomElbowDeg - baseBottomDeg
        : 0;
    const isBottomTooShallow =
      Number.isFinite(rep.bottomElbowDeg) &&
      (rep.bottomElbowDeg > thBase.maxBottomElbowDeg || bottomLoss > thBase.maxBottomLossDeg);

    if (isBottomTooShallow) {
      if (intent !== 'stability') {
        const wLen = intent === 'lengthened' ? 1.55 : 1.0;
        const overAbs = Math.max(0, rep.bottomElbowDeg - thBase.maxBottomElbowDeg);
        const overLoss = Math.max(0, bottomLoss - thBase.maxBottomLossDeg);
        deduction += Math.min(32, (overAbs * 1.4 + overLoss * 2.0) * wLen + 6);
        rep.flags.push('shallow_bottom');
        cues.push({
          severity: 'warn',
          rep: rep.repNumber,
          metricKey: 'bottomElbowDeg',
          zh:
            rep.bottomElbowDeg > thBase.maxBottomElbowDeg
              ? `Rep ${rep.repNumber} 落底肘角為 ${rep.bottomElbowDeg.toFixed(1)}°（高於深度門檻 ${thBase.maxBottomElbowDeg.toFixed(1)}°，角度越大代表落得越淺）：拉長端落底深度不足。`
              : `Rep ${rep.repNumber} 落底肘角變淺至 ${rep.bottomElbowDeg.toFixed(1)}°，較前段基準 (${baseBottomDeg.toFixed(1)}°) 流失 +${bottomLoss.toFixed(1)}°（超出上限 ${thBase.maxBottomLossDeg.toFixed(1)}°）。`,
          en:
            rep.bottomElbowDeg > thBase.maxBottomElbowDeg
              ? `Rep ${rep.repNumber} bottom elbow angle is ${rep.bottomElbowDeg.toFixed(1)}° (exceeds stretch threshold ${thBase.maxBottomElbowDeg.toFixed(1)}°): insufficient stretched bottom depth.`
              : `Rep ${rep.repNumber} bottom stretch lost +${bottomLoss.toFixed(1)}° vs early-set baseline (${baseBottomDeg.toFixed(1)}° -> ${rep.bottomElbowDeg.toFixed(1)}°, limit ${thBase.maxBottomLossDeg.toFixed(1)}°).`,
        });
      }
    } else if (Number.isFinite(rep.bottomElbowDeg)) {
      bottomMaintainedCount += 1;
    }

    // 2) Top / Shortened Range Evaluation (INTENT-DEPENDENT!)
    const topDrop =
      Number.isFinite(rep.topElbowDeg) && Number.isFinite(baseTopDeg)
        ? baseTopDeg - rep.topElbowDeg
        : 0;
    const isTopShortened =
      Number.isFinite(rep.topElbowDeg) &&
      (rep.topElbowDeg < thBase.minTopElbowDeg || topDrop > thBase.maxTopLossDeg);

    if (isTopShortened) {
      if (intent === 'lengthened') {
        // CRITICAL ACCEPTANCE POINT FOR CLIP C:
        // Under '拉長端優先', shortened top range near failure gets ZERO deduction and is NEVER flagged as an error!
        lengthenedPartialReps.push(rep);
      } else if (intent === 'standard') {
        const deficit = Math.max(
          0,
          thBase.minTopElbowDeg - rep.topElbowDeg,
          topDrop - thBase.maxTopLossDeg
        );
        deduction += Math.min(22, deficit * 1.0 + 5);
        rep.flags.push('short_top');
        cues.push({
          severity: 'warn',
          rep: rep.repNumber,
          metricKey: 'topElbowDeg',
          zh: `Rep ${rep.repNumber} 頂端肘角為 ${rep.topElbowDeg.toFixed(1)}°（低於「標準全幅度」鎖定門檻 ${thBase.minTopElbowDeg.toFixed(1)}°${Number.isFinite(baseTopDeg) ? `，較前段頂端 ${baseTopDeg.toFixed(1)}° 縮短 ${topDrop.toFixed(1)}°` : ''}）。`,
          en: `Rep ${rep.repNumber} top elbow angle is ${rep.topElbowDeg.toFixed(1)}° (below Standard Full ROM threshold ${thBase.minTopElbowDeg.toFixed(1)}°).`,
        });
      }
    }

    // 3) Bottom Pause check (highlighted under 'lengthened')
    if (intent === 'lengthened' && rep.bottomPauseSec < thBase.minBottomPauseSec) {
      deduction += 6;
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'bottomPauseSec',
        zh: `Rep ${rep.repNumber} 底部停留時間僅 ${rep.bottomPauseSec.toFixed(2)}s（低於「拉長端優先」門檻 ${thBase.minBottomPauseSec.toFixed(2)}s）。`,
        en: `Rep ${rep.repNumber} bottom stretch pause is ${rep.bottomPauseSec.toFixed(2)}s (below Lengthened Priority threshold ${thBase.minBottomPauseSec.toFixed(2)}s).`,
      });
    }

    // 4) Elbow Flare & Left-Right Height Asymmetry
    if (Number.isFinite(rep.elbowFlareDeg) && rep.elbowFlareDeg > flareLimit) {
      const wStab = intent === 'stability' ? 1.4 : 1.0;
      deduction += Math.min(18, (rep.elbowFlareDeg - flareLimit) * 1.2 * wStab);
      rep.flags.push('flare');
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'elbowFlareDeg',
        zh: `Rep ${rep.repNumber} 雙肘外張角達 ${rep.elbowFlareDeg.toFixed(1)}°（超出門檻 ${flareLimit.toFixed(1)}°）。`,
        en: `Rep ${rep.repNumber} bilateral elbow flare angle is ${rep.elbowFlareDeg.toFixed(1)}° (exceeds ${flareLimit.toFixed(1)}°).`,
      });
    }

    if (
      Number.isFinite(rep.elbowHeightDiffLRPct) &&
      Math.abs(rep.elbowHeightDiffLRPct) > heightDiffLimit
    ) {
      const wStab = intent === 'stability' ? 1.4 : 1.0;
      deduction += Math.min(18, (Math.abs(rep.elbowHeightDiffLRPct) - heightDiffLimit) * 2.2 * wStab);
      rep.flags.push('elbow_asym');
      const highSide = rep.elbowHeightDiffLRPct > 0 ? '左肘 (L) 高於右肘 (R)' : '右肘 (R) 高於左肘 (L)';
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'elbowHeightDiffLRPct',
        zh: `Rep ${rep.repNumber} 左右肘高度差為 ${rep.elbowHeightDiffLRPct > 0 ? '+' : ''}${rep.elbowHeightDiffLRPct.toFixed(1)}%（${highSide}，超出門檻 ±${heightDiffLimit.toFixed(1)}%）。`,
        en: `Rep ${rep.repNumber} L−R elbow height difference is ${rep.elbowHeightDiffLRPct > 0 ? '+' : ''}${rep.elbowHeightDiffLRPct.toFixed(1)}% (exceeds ±${heightDiffLimit.toFixed(1)}%).`,
      });
    }

    if (rep.eccSec < thBase.minEccentricSec) {
      deduction += 7;
      cues.push({
        severity: 'warn',
        rep: rep.repNumber,
        metricKey: 'eccSec',
        zh: `Rep ${rep.repNumber} 離心下放時間僅 ${rep.eccSec.toFixed(2)}s（短於門檻 ${thBase.minEccentricSec.toFixed(2)}s）。`,
        en: `Rep ${rep.repNumber} eccentric duration is ${rep.eccSec.toFixed(2)}s (below ${thBase.minEccentricSec.toFixed(2)}s).`,
      });
    }

    rep.score = Math.round(clamp(100 - deduction, 0, 100));
  }

  // Emit explicit affirmative 'Intent-Aligned' observation for Clip C when Lengthened-Biased intent is active!
  if (intent === 'lengthened' && reps.length > 0) {
    const validBots = reps.map((r) => r.bottomElbowDeg).filter(Number.isFinite);
    const botMin = validBots.length > 0 ? Math.min(...validBots) : null;
    const botMax = validBots.length > 0 ? Math.max(...validBots) : null;

    if (lengthenedPartialReps.length > 0) {
      const repNums = lengthenedPartialReps.map((r) => r.repNumber).join(', ');
      const minPartialTop = Math.min(...lengthenedPartialReps.map((r) => r.topElbowDeg));
      cues.unshift({
        severity: 'info',
        rep: repNums,
        metricKey: 'lengthenedStrategyAligned',
        zh: `策略符合（不扣分）：Rep ${repNums} 頂端伸展角縮短至最低 ${minPartialTop.toFixed(1)}°${Number.isFinite(baseTopDeg) ? `（前段頂端 ${baseTopDeg.toFixed(1)}°）` : ''}，同時全組落底肘角維持 ${botMin !== null ? `${botMin.toFixed(1)}°–${botMax.toFixed(1)}°` : '穩定'}（${bottomMaintainedCount}/${reps.length} 下達標）——完全符合「拉長端優先」力竭半程策略，頂端幅度縮短不標錯、不扣分。`,
        en: `Intent Aligned (0 Penalty): Reps ${repNums} reduced top extension down to ${minPartialTop.toFixed(1)}° while bottom stretch depth stayed maintained at ${botMin !== null ? `${botMin.toFixed(1)}°–${botMax.toFixed(1)}°` : 'target'} (${bottomMaintainedCount}/${reps.length} reps met depth) — matches Lengthened-Biased strategy.`,
      });
    } else if (bottomMaintainedCount === reps.length && validBots.length > 0) {
      cues.unshift({
        severity: 'info',
        rep: 'ALL',
        metricKey: 'bottomDepthMaintained',
        zh: `拉長端深度達標：全組 Rep 1–${reps.length} 落底肘角維持喺 ${botMin.toFixed(1)}°–${botMax.toFixed(1)}°（均深於門檻 ${thBase.maxBottomElbowDeg.toFixed(1)}°）。`,
        en: `Lengthened Depth Maintained: All Reps 1–${reps.length} achieved bottom elbow stretch between ${botMin.toFixed(1)}°–${botMax.toFixed(1)}° (deeper than ${thBase.maxBottomElbowDeg.toFixed(1)}° threshold).`,
      });
    }
  }

  const setScore = reps.length > 0 ? Math.round(mean(reps.map((r) => r.score))) : null;

  return {
    exerciseId: 'triceps',
    intent,
    reps,
    cues,
    setScore,
    occludedCount,
    summaryStats: {
      baseBottomDeg,
      baseTopDeg,
      bottomMaintainedCount,
      lengthenedPartialCount: lengthenedPartialReps.length,
    },
  };
}
